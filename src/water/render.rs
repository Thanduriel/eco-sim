//! GPU-side water *rendering*: the heightfield-displaced water surface plane
//! (`WaterSurfaceMaterial`, samples the per-cell `[surface, depth, coverage, flow_speed]`
//! stream and composites screen-space refraction into an opaque PBR-lit result) and the
//! SPH particle sprites (`ParticleMaterial`, reads the live sim position buffer through a
//! `ShaderBuffer` mirrored GPU-side every frame). Both are fully GPU-side: the sim
//! publishes its cubecl buffers into `gpu::FieldVisGpuData`, render-world systems copy
//! them GPU-side, and the shaders sample the results directly.

//! Water surface rendering (screen-space refraction + physically based reflection).
//!
//! The sim publishes an `Rgba32Float` texture of per-cell
//! `[surface_height, depth, coverage, flow_speed]` (`water::surface_to_texels` /
//! `swe::physics::swe_to_texels_kernel`), which the render world copies GPU-side into
//! [`terrain::TerrainAssets::water_surface_image`] (or the SWE surface image) every frame
//! (`gpu::copy_field_vis_to_texture`). The vertex shader looks up the surface height at
//! each world position (manual bicubic — `Rgba32Float` is not linearly filterable) and
//! lifts the vertex (one vertex per texel, so the mesh follows the texture exactly).
//!
//! The fragment shader is a transmissive material (`reads_view_transmission_texture`):
//! Bevy renders it in the `Transmissive3d` pass after the opaque scene and depth prepass,
//! copies the opaque main target into `view_transmission_texture`, and binds the camera's
//! environment cubemap and depth prepass. The shader:
//! - refracts the screen-space background using Snell's law against the detailed normal,
//!   rejecting foreground samples through the depth prepass and falling back to the
//!   unrefracted background near the screen edge / foreground;
//! - applies spectral Beer-Lambert absorption and sky-lit in-scattering by water depth;
//! - adds a Schlick-Fresnel environment reflection and physically-based GGX sun glint
//!   (both in HDR physical units, attenuated by the atmosphere LUT when available);
//! - perturbs the shading normal with a procedurally generated tileable detail texture
//!   (two scrolling layers, advected by SWE flow speed) plus large-swell sines;
//! - projects animated caustics and flow/shore foam using the same detail texture;
//! - composites everything in-shader and outputs an opaque result (no double blending of
//!   the bed through the water's alpha), feathering only the shoreline contact line.
//!
//! No CPU round-trips: the sim runs on the same wgpu device, the copy is GPU-only and the
//! material samples the resulting texture directly.

use bevy::{
    pbr::{Material, MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::{
        mesh::MeshVertexBufferLayoutRef,
        render_resource::{
            AsBindGroup, CompareFunction, RenderPipelineDescriptor, ShaderType,
            SpecializedMeshPipelineError,
        },
    },
    shader::ShaderRef,
};

use crate::{gpu, parameters, terrain};
use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::image::{Image, ImageSampler, ImageSamplerDescriptor};
use bevy::light::NotShadowCaster;
use bevy::render::mesh::{Indices, MeshVertexAttribute};
use bevy::render::render_resource::{
    Extent3d, PrimitiveTopology, TextureDimension, TextureFormat, VertexFormat,
};
use bevy::render::storage::ShaderBuffer;

/// Handle created in [`setup_water_surface`], kept for the uniform-refresh system.
#[derive(Resource, Default)]
pub struct WaterSurfaceAssets {
    pub material: Handle<WaterSurfaceMaterial>,
}

const WATER_SURFACE_SHADER_PATH: &str = "shaders/water_surface.wesl";

/// Material uniform. Must match the `WaterSurfaceUniform` struct in `water_surface.wesl`
/// (128 bytes, 16-byte aligned — WGSL uniform layout requires the struct padding; a
/// `vec3` aligns to 16, so `sky_tint` starts at offset 48 and the trailing scalars end
/// at 128).
#[derive(Clone, Copy, Default, Debug, ShaderType)]
pub struct WaterSurfaceUniform {
    /// Domain center (x, z): the vertex shader converts world position to texture UV
    /// `(world_pos.xz - center + size/2) / size`.
    pub center: Vec2,
    /// Domain extent (world units, square).
    pub world_size: f32,
    /// Surface texture resolution along one axis (texels).
    pub surface_size: f32,
    /// Water depth (m) at which the body color saturates to "deep".
    pub depth_scale: f32,
    /// Water depth (m) over which the surface fades into the shoreline.
    pub edge_band: f32,
    /// Minimum body in-scattering opacity (thin film).
    pub base_alpha: f32,
    /// Maximum body in-scattering opacity (deep water).
    pub deep_alpha: f32,
    /// Fresnel reflection strength (0 = off; 1 = physical Schlick F0 = 0.02).
    pub fresnel_strength: f32,
    /// Sun-glint strength (GGX specular on the shaded normal).
    pub specular_strength: f32,
    /// Fallback reflection tint when no environment map is available.
    pub sky_tint: Vec3,
    /// Specular tightness (converted to GGX roughness `sqrt(2 / (power + 2))`).
    pub specular_power: f32,
    /// Large-swell slope amplitude (normal-only perturbation; 0 = glass flat).
    pub wave_amplitude: f32,
    /// Large-swell wavelength (m).
    pub wave_size: f32,
    /// Large-swell phase speed (m/s).
    pub wave_speed: f32,
    /// Shore/rim foam strength (0 = off).
    pub foam_strength: f32,
    /// Shore/rim foam depth band (m): foam spans depth [0, band].
    pub foam_band: f32,
    /// Beer-Lambert absorption scale (larger = murkier / stronger red absorption).
    pub absorption: f32,
    /// Sky/ambient body in-scattering strength.
    pub scattering: f32,
    /// Screen-space refraction thickness scale (0 = off).
    pub refraction: f32,
    /// Detail-normal slope strength.
    pub detail_strength: f32,
    /// World size (m) of one detail-texture tile.
    pub detail_scale: f32,
    /// Detail-texture scroll speed.
    pub detail_speed: f32,
    /// Caustic network strength on the refracted bed.
    pub caustics: f32,
    /// Flow-speed foam strength (uses SWE flow speed in texel `.w`).
    pub flow_foam: f32,
    /// Foam/caustic noise contrast threshold.
    pub foam_noise: f32,
    /// Vertical world-space feather (m) for the soft terrain intersection against the
    /// depth prepass (see the shader's `shore_softness`).
    pub shore_softness: f32,
}

#[derive(Asset, AsBindGroup, TypePath, Clone, Debug)]
pub struct WaterSurfaceMaterial {
    #[uniform(0)]
    pub uniform: WaterSurfaceUniform,
    #[texture(1)]
    #[sampler(2)]
    /// `[surface_height, depth, coverage, flow_speed]` texels (Rgba32Float,
    /// nearest-sampled manually in the shader).
    pub surface_texture: Handle<Image>,
    #[texture(3)]
    #[sampler(4)]
    /// Procedural tileable detail map: RG = normal xy, B = foam noise, A = caustics.
    pub detail_texture: Handle<Image>,
}

impl Material for WaterSurfaceMaterial {
    fn vertex_shader() -> ShaderRef {
        WATER_SURFACE_SHADER_PATH.into()
    }

    fn fragment_shader() -> ShaderRef {
        WATER_SURFACE_SHADER_PATH.into()
    }

    /// Render in Bevy's `Transmissive3d` pass: the camera's opaque scene is copied into
    /// `view_transmission_texture` before this draws, and the depth prepass + environment
    /// map bindings are made available to the shader. The shader composites refraction,
    /// absorption, reflection and foam itself and outputs an opaque pixel.
    fn reads_view_transmission_texture(&self) -> bool {
        true
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }

    /// Keep the hardware depth test (reverse-Z `GreaterEqual`) and write depth: the
    /// displaced water heightfield can fold over itself in screen space at grazing
    /// angles, and without depth testing the later-rasterized far/shore triangles
    /// overwrite nearer water in primitive order — producing cell/mesh-shaped patches.
    /// Writing depth also resolves self-overlap between water triangles within the
    /// transmissive pass. The fragment shader still performs the soft shoreline fade
    /// against the depth prepass (`shore_softness`) on the water side of the contact.
    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        if let Some(depth_stencil) = descriptor.depth_stencil.as_mut() {
            depth_stencil.depth_compare = Some(CompareFunction::GreaterEqual);
            depth_stencil.depth_write_enabled = Some(true);
        }
        Ok(())
    }
}

/// Builds the tileable procedural water detail map (`Rgba8Unorm`, linear space):
/// - R/G: xy of the detail height-field normal (decoded as `rg * 2 - 1`),
/// - B: contrasty foam noise in [0, 1],
/// - A: caustic network pattern in [0, 1].
///
/// Every frequency uses an integer lattice period, so the texture wraps seamlessly under
/// Repeat sampling. Generated once at startup (256x256, a few ms).
pub fn build_water_detail_image() -> Image {
    const N: usize = 256;
    const TAU: f32 = std::f32::consts::TAU;

    fn hash_u32(mut x: u32) -> u32 {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^ (x >> 16)
    }
    fn hash01(x: i32, y: i32, seed: u32, period: i32) -> f32 {
        let px = x.rem_euclid(period) as u32;
        let py = y.rem_euclid(period) as u32;
        let h = hash_u32(
            px.wrapping_mul(0x9e37_79b9)
                .wrapping_add(py.wrapping_mul(0x85eb_ca6b))
                .wrapping_add(seed.wrapping_mul(0xc2b2_ae35))
                .wrapping_add(seed.rotate_left(13)),
        );
        (h & 0x00ff_ffff) as f32 / 16_777_216.0
    }
    fn gradient_noise(x: f32, y: f32, period: i32, seed: u32) -> f32 {
        let xi = x.floor() as i32;
        let yi = y.floor() as i32;
        let fx = x - xi as f32;
        let fy = y - yi as f32;
        let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        let dot_grad = |ix: i32, iy: i32, dx: f32, dy: f32| {
            let a = hash01(ix, iy, seed, period) * TAU;
            a.cos() * dx + a.sin() * dy
        };
        let ux = fade(fx);
        let uy = fade(fy);
        let n00 = dot_grad(xi, yi, fx, fy);
        let n10 = dot_grad(xi + 1, yi, fx - 1.0, fy);
        let n01 = dot_grad(xi, yi + 1, fx, fy - 1.0);
        let n11 = dot_grad(xi + 1, yi + 1, fx - 1.0, fy - 1.0);
        let nx0 = n00 + (n10 - n00) * ux;
        let nx1 = n01 + (n11 - n01) * ux;
        (nx0 + (nx1 - nx0) * uy) * 1.4
    }
    fn fbm(u: f32, v: f32, base_period: i32, octaves: u32, seed: u32) -> f32 {
        let mut sum = 0.0f32;
        let mut norm = 0.0f32;
        let mut amp = 0.5f32;
        let mut period = base_period;
        for o in 0..octaves {
            sum += amp
                * gradient_noise(
                    u * period as f32,
                    v * period as f32,
                    period,
                    seed.wrapping_add(o.wrapping_mul(97)),
                );
            norm += amp;
            amp *= 0.5;
            period *= 2;
        }
        sum / norm
    }
    fn worley(u: f32, v: f32, period: i32, seed: u32) -> (f32, f32) {
        let x = u * period as f32;
        let y = v * period as f32;
        let ci = x.floor() as i32;
        let cj = y.floor() as i32;
        let mut f1 = f32::MAX;
        let mut f2 = f32::MAX;
        for oy in -1..=1 {
            for ox in -1..=1 {
                let cx = ci + ox;
                let cy = cj + oy;
                let jx = hash01(cx, cy, seed, period);
                let jy = hash01(cx, cy, seed.wrapping_add(0x51ed), period);
                let dx = cx as f32 + jx - x;
                let dy = cy as f32 + jy - y;
                let d = (dx * dx + dy * dy).sqrt();
                if d < f1 {
                    f2 = f1;
                    f1 = d;
                } else if d < f2 {
                    f2 = d;
                }
            }
        }
        (f1, f2)
    }

    let mut heights = vec![0.0f32; N * N];
    let mut raw_grad = vec![[0.0f32; 2]; N * N];
    let mut foam = vec![0.0f32; N * N];
    let mut caustic = vec![0.0f32; N * N];
    for y in 0..N {
        for x in 0..N {
            let u = x as f32 / N as f32;
            let v = y as f32 / N as f32;
            let h = fbm(u, v, 4, 5, 11);
            heights[y * N + x] = h;
            // Contrasty patch noise for breaking up foam (patches around 0.5).
            let f = fbm(u, v, 8, 4, 211);
            let ridged = 1.0 - (2.0 * f).abs().clamp(0.0, 1.0);
            foam[y * N + x] = (0.55 * (0.5 + 0.5 * f) + 0.45 * ridged).clamp(0.0, 1.0);
            // Worley cell walls read as a caustic network when sharpened.
            let (f1, f2) = worley(u, v, 8, 307);
            let wall = (1.0 - ((f2 - f1) / 0.55).clamp(0.0, 1.0)).powf(2.2);
            let (g1, g2) = worley(u + 0.13, v + 0.07, 13, 401);
            let wall2 = (1.0 - ((g2 - g1) / 0.45).clamp(0.0, 1.0)).powf(3.0);
            caustic[y * N + x] = (wall * 0.7 + wall2 * 0.5).clamp(0.0, 1.0);
        }
    }
    let mut max_grad = 0.0001f32;
    for y in 0..N {
        for x in 0..N {
            let xm = (x + N - 1) % N;
            let xp = (x + 1) % N;
            let ym = (y + N - 1) % N;
            let yp = (y + 1) % N;
            let dhdx = (heights[y * N + xp] - heights[y * N + xm]) * 0.5 * N as f32;
            let dhdy = (heights[yp * N + x] - heights[ym * N + x]) * 0.5 * N as f32;
            let gx = -dhdx;
            let gy = -dhdy;
            raw_grad[y * N + x] = [gx, gy];
            max_grad = max_grad.max(gx.abs()).max(gy.abs());
        }
    }
    let grad_scale = 0.9 / max_grad;
    let mut data = Vec::with_capacity(N * N * 4);
    for y in 0..N {
        for x in 0..N {
            let [gx, gy] = raw_grad[y * N + x];
            let nx = (0.5 + 0.5 * gx * grad_scale).clamp(0.0, 1.0);
            let ny = (0.5 + 0.5 * gy * grad_scale).clamp(0.0, 1.0);
            data.extend_from_slice(&[
                (nx * 255.0 + 0.5) as u8,
                (ny * 255.0 + 0.5) as u8,
                (foam[y * N + x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (caustic[y * N + x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            ]);
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: N as u32,
            height: N as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD,
    );
    let mut sampler = ImageSamplerDescriptor::linear();
    sampler.address_mode_u = bevy::image::ImageAddressMode::Repeat;
    sampler.address_mode_v = bevy::image::ImageAddressMode::Repeat;
    image.sampler = ImageSampler::Descriptor(sampler);
    image
}

/// Spawns the water surface plane (after `terrain::setup_terrain`: needs the
/// `water_surface_image` handle from `TerrainAssets`).
pub fn setup_water_surface(
    mut commands: Commands,
    terrain_assets: Res<terrain::TerrainAssets>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<WaterSurfaceMaterial>>,
    params: Res<parameters::GeneralParameters>,
    world: Res<crate::domain::WorldConfig>,
) {
    // 257x257 vertices (0.25 m cells, one quad per 0.25 m sim texel): the shader lifts
    // each vertex to the surface height, so the rendered surface follows the texture
    // exactly — the old 128x128 grid (0.5 m quads, 2x coarser than the data) left
    // piecewise-planar "drapes" at the shorelines where an empty-cell vertex dived to
    // y=0 over half a meter (the visible quad borders).
    let mesh: Mesh = Plane3d::default()
        .mesh()
        .size(world.size_f32(), world.size_f32())
        .subdivisions(255)
        .into();

    let s = &params.water.surface;
    let material = materials.add(WaterSurfaceMaterial {
        uniform: WaterSurfaceUniform {
            center: world.center(),
            world_size: world.size_f32(),
            surface_size: 256.0,
            depth_scale: s.depth_scale,
            edge_band: s.edge_band,
            base_alpha: s.base_alpha,
            deep_alpha: s.deep_alpha,
            fresnel_strength: s.fresnel,
            specular_strength: s.specular,
            specular_power: s.spec_power,
            sky_tint: Vec3::new(0.44, 0.58, 0.74),
            wave_amplitude: s.wave_amplitude,
            wave_size: s.wave_size,
            wave_speed: s.wave_speed,
            foam_strength: s.foam,
            foam_band: s.foam_band,
            absorption: s.absorption,
            scattering: s.scattering,
            refraction: s.refraction,
            detail_strength: s.detail_strength,
            detail_scale: s.detail_scale,
            detail_speed: s.detail_speed,
            caustics: s.caustics,
            flow_foam: s.flow_foam,
            foam_noise: s.foam_noise,
            shore_softness: s.shore_softness,
        },
        surface_texture: terrain_assets.water_surface_image.clone(),
        detail_texture: terrain_assets.water_detail_image.clone(),
    });

    commands.spawn((
        Mesh3d(meshes.add(mesh)),
        MeshMaterial3d(material.clone()),
        // Same placement as the terrain mesh (the plane is centered on the origin).
        Transform::from_xyz(world.center().x, 0.0, world.center().y),
        // CRITICAL: the plane spans the whole domain at y=0 and must NOT cast shadows —
        // as a default shadow-caster it occluded the sun and put the ENTIRE terrain
        // below y=0 in shadow ("darkened basins with a uniform, y=0 height everywhere",
        // static, from the start). Note: an empty surface texture makes the plane
        // invisible in those regions, yet the mesh still shadow-casts — the fix is
        // only here, not in the shader.
        NotShadowCaster,
    ));
    commands.insert_resource(WaterSurfaceAssets { material });
}

/// Copies the F4 surface tunables into the uniform, returning whether anything changed.
/// Shared by the SPH surface material and the SWE preview surface (separate materials,
/// same shader).
pub fn sync_surface_uniform(
    u: &mut WaterSurfaceUniform,
    wp: &parameters::WaterParameters,
    foam_scale: f32,
) -> bool {
    let s = &wp.surface;
    let target_foam = s.foam * foam_scale;
    let changed = u.depth_scale != s.depth_scale
        || u.edge_band != s.edge_band
        || u.base_alpha != s.base_alpha
        || u.deep_alpha != s.deep_alpha
        || u.fresnel_strength != s.fresnel
        || u.specular_strength != s.specular
        || u.specular_power != s.spec_power
        || u.wave_amplitude != s.wave_amplitude
        || u.wave_size != s.wave_size
        || u.wave_speed != s.wave_speed
        || u.foam_strength != target_foam
        || u.foam_band != s.foam_band
        || u.absorption != s.absorption
        || u.scattering != s.scattering
        || u.refraction != s.refraction
        || u.detail_strength != s.detail_strength
        || u.detail_scale != s.detail_scale
        || u.detail_speed != s.detail_speed
        || u.caustics != s.caustics
        || u.flow_foam != s.flow_foam
        || u.foam_noise != s.foam_noise
        || u.shore_softness != s.shore_softness;
    if changed {
        u.depth_scale = s.depth_scale;
        u.edge_band = s.edge_band;
        u.base_alpha = s.base_alpha;
        u.deep_alpha = s.deep_alpha;
        u.fresnel_strength = s.fresnel;
        u.specular_strength = s.specular;
        u.specular_power = s.spec_power;
        u.wave_amplitude = s.wave_amplitude;
        u.wave_size = s.wave_size;
        u.wave_speed = s.wave_speed;
        u.foam_strength = target_foam;
        u.foam_band = s.foam_band;
        u.absorption = s.absorption;
        u.scattering = s.scattering;
        u.refraction = s.refraction;
        u.detail_strength = s.detail_strength;
        u.detail_scale = s.detail_scale;
        u.detail_speed = s.detail_speed;
        u.caustics = s.caustics;
        u.flow_foam = s.flow_foam;
        u.foam_noise = s.foam_noise;
        u.shore_softness = s.shore_softness;
    }
    changed
}

/// Refreshes the material uniform when the F4 tunables change. Mutating a render asset
/// marks it modified; Bevy re-extracts it and the bind group is rebuilt next frame.
pub fn update_water_surface_uniform(
    params: Res<parameters::GeneralParameters>,
    assets: Res<WaterSurfaceAssets>,
    mut materials: ResMut<Assets<WaterSurfaceMaterial>>,
) {
    let Some(mut material) = materials.get_mut(&assets.material) else {
        return;
    };
    sync_surface_uniform(&mut material.uniform, &params.water, 1.0);
}

// ---------------------------------------------------------------------------
// Phase 4: SPH particle sprites
// ---------------------------------------------------------------------------
//
// The sim publishes its current position buffer (`[x, y, z, 0]` per particle) into
// `gpu::FieldVisGpuData::particles`; a render-world system mirrors it GPU-side into the
// `ShaderBuffer` asset bound by [`ParticleMaterial`] (`gpu::copy_particles_to_shader_buffer`,
// `copy_buffer_to_buffer` — no CPU round-trips). The mesh is a `num * 4`-vertex quad
// list built once (quad and corner decoded from `vertex_index`), and the vertex shader
// reads the *live* position from the storage buffer and billboards the quad (camera
// right/up from the `View` uniform). Benefits: exact particle positions for debugging,
// and (with the soft round sprite + blending) a spray look.

const PARTICLE_SHADER_PATH: &str = "shaders/particles.wesl";

/// Per-vertex particle index (same value for all 4 corners of a quad). The shader must
/// NOT decode the particle index from `vertex_index`: on backends that fold
/// `base_vertex` into `vertex_index` (Vulkan), the merged-buffer draw offsets the raw
/// index by a non-multiple-of-4, so `vertex_index / 4` assigns a quad's two triangles
/// to DIFFERENT particles (the sliver-triangle "beam" artifact). Attributes are fetched
/// through the same (index + base_vertex) transform, so they are always correct.
const PARTICLE_IDX: MeshVertexAttribute =
    MeshVertexAttribute::new("particle_idx", 55555, VertexFormat::Float32);

/// Uniform for `particles.wesl` (16 bytes, 16-byte aligned).
#[derive(Clone, Copy, Default, Debug, ShaderType)]
pub struct ParticleUniform {
    /// World diameter of the sprites (m).
    pub size: f32,
    /// Alpha of the sprites (0 = hidden).
    pub alpha: f32,
    /// Live particle count: the mesh is built at full capacity (the stream brush appends
    /// particles at runtime), and quads past this count are pushed outside the clip volume.
    pub count: f32,
    _pad: f32,
}

#[derive(Asset, AsBindGroup, TypePath, Clone, Debug)]
pub struct ParticleMaterial {
    #[uniform(0)]
    pub uniform: ParticleUniform,
    /// Live mirrored particle positions (`array<vec4<f32>>`, one per particle).
    #[storage(1, read_only)]
    pub particles: Handle<ShaderBuffer>,
}

impl Material for ParticleMaterial {
    fn vertex_shader() -> ShaderRef {
        PARTICLE_SHADER_PATH.into()
    }

    fn fragment_shader() -> ShaderRef {
        PARTICLE_SHADER_PATH.into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }

    /// The default mesh pipeline only carries the well-known attributes (position,
    /// normal, UVs, ...) at their fixed locations. This shader also reads the custom
    /// per-vertex `particle_idx` attribute, so the vertex buffer layout must be replaced
    /// with one that includes it (Bevy's documented pattern for custom attributes).
    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
            PARTICLE_IDX.at_shader_location(3),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        Ok(())
    }
}

/// Handle created in [`setup_particles`], kept for the uniform-refresh system.
#[derive(Resource, Default)]
pub struct ParticleAssets {
    pub material: Handle<ParticleMaterial>,
}

/// Spawns the particle sprite layer. Mirrors `water::setup_water`'s capacity math
/// (max of `max_particles` and the initial blob count) so the storage buffer and the
/// quad mesh always match the sim's allocation: the stream brush grows `num` up to the
/// capacity without re-uploading anything, and the shader discards quads past the live
/// count (`ParticleUniform::count`).
pub fn setup_particles(
    mut commands: Commands,
    params: Res<parameters::GeneralParameters>,
    world: Res<crate::domain::WorldConfig>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ParticleMaterial>>,
    mut shader_buffers: ResMut<Assets<ShaderBuffer>>,
    mut field_vis_gpu: ResMut<gpu::FieldVisGpuData>,
) {
    let wp = &params.water;
    let s = wp.simulation.particle_spacing;
    let (nx, ny, nz) = (
        (world.blob_size[0] / s).ceil() as usize,
        (world.blob_size[1] / s).ceil() as usize,
        (world.blob_size[2] / s).ceil() as usize,
    );
    let blob_num = nx * ny * nz;
    // Do NOT early-return when the initial blob is empty (e.g. a zero blob_size
    // dimension): the particle sprite layer must still exist so the stream brush can
    // append particles at runtime, and `update_particle_uniform` expects ParticleAssets.
    let capacity = world.max_particles.max(blob_num).max(1);

    // Quad list: 4 vertices per particle. The particle index is carried as a
    // per-vertex ATTRIBUTE (same value for all 4 corners of a quad), and the corner
    // offset comes from the per-vertex `position` attribute. The shader therefore does
    // NOT decode anything from `vertex_index` — on Vulkan (and other backends that fold
    // `base_vertex` into `vertex_index`), `vertex_index` is the raw index PLUS the
    // mesh's offset in Bevy's merged vertex buffer — an offset that is not a multiple of
    // 4. Decoding `quad = vertex_index / 4` then made quad q's second triangle
    // (indices 4q, 4q+2, 4q+3) decode to DIFFERENT particles: every quad rendered one
    // half-quad at its own particle + a sliver triangle BETWEEN TWO PARTICLES, chaining
    // along the buffer order into the long thin "beam" ribbons. Attributes are fetched
    // through the same (index + base_vertex) transform, so they are always correct.
    let corners: [[f32; 3]; 4] = [
        [-0.5, -0.5, 0.0],
        [0.5, -0.5, 0.0],
        [0.5, 0.5, 0.0],
        [-0.5, 0.5, 0.0],
    ];
    let corner_uvs: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut positions = Vec::with_capacity(capacity * 4);
    let mut normals = Vec::with_capacity(capacity * 4);
    let mut uvs = Vec::with_capacity(capacity * 4);
    let mut particle_idx = Vec::with_capacity(capacity * 4);
    for q in 0..capacity {
        for c in 0..4 {
            positions.push(corners[c]);
            normals.push([0.0, 1.0, 0.0]);
            uvs.push(corner_uvs[c]);
            particle_idx.push(q as f32);
        }
    }
    let mut indices = Vec::with_capacity(capacity * 6);
    for q in 0..capacity {
        let b = (q * 4) as u32;
        indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(PARTICLE_IDX, particle_idx);
    mesh.insert_indices(Indices::U32(indices));

    // The storage buffer the sim buffer is mirrored into every frame. Zero-initialized:
    // a frame where the copy hasn't run yet just draws off-screen/at the origin, and the
    // shader skips particles inside the terrain only by depth-testing (they're at y=0
    // initially, hidden under the terrain dome).
    let storage = shader_buffers.add(ShaderBuffer::new(
        vec![[0.0f32; 4]; capacity],
        RenderAssetUsages::default(),
    ));

    let material = materials.add(ParticleMaterial {
        uniform: ParticleUniform {
            size: wp.particles.size,
            alpha: if wp.particles.enabled { wp.particles.alpha } else { 0.0 },
            count: blob_num as f32,
            ..default()
        },
        particles: storage.clone(),
    });

    commands.spawn((
        Mesh3d(meshes.add(mesh)),
        MeshMaterial3d(material.clone()),
        // Positions are displaced by the shader, so the CPU AABB (the unit quad at the
        // origin) is meaningless — never frustum-cull the sprite layer.
        NoFrustumCulling,
        // Invisible-without-this lesson: an always-present mesh must not shadow-cast.
        NotShadowCaster,
        Transform::from_xyz(world.center().x, 0.0, world.center().y),
    ));
    commands.insert_resource(ParticleAssets { material });

    field_vis_gpu.particles.storage = storage;
    field_vis_gpu.particles.count = blob_num as u32;
}

/// Refreshes the material uniform when the F4 tunables change (size / alpha / visibility)
/// or the stream brush grows the live particle count.
pub fn update_particle_uniform(
    params: Res<parameters::GeneralParameters>,
    assets: Res<ParticleAssets>,
    mut materials: ResMut<Assets<ParticleMaterial>>,
    particles: Option<Res<super::physics::WaterParticles>>,
) {
    let Some(mut material) = materials.get_mut(&assets.material) else {
        return;
    };
    let wp = &params.water;
    let want_size = if wp.particles.enabled { wp.particles.size } else { 0.0 };
    let want_alpha = if wp.particles.enabled { wp.particles.alpha } else { 0.0 };
    let want_count = particles.as_ref().map_or(0.0, |p| p.num as f32);
    if material.uniform.size == want_size
        && material.uniform.alpha == want_alpha
        && material.uniform.count == want_count
    {
        return;
    }
    material.uniform.size = want_size;
    material.uniform.alpha = want_alpha;
    material.uniform.count = want_count;
}

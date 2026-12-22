//! Shared GPU-side water-surface rendering (screen-space refraction + physically based
//! reflection), used by both the SPH water plane and the SWE preview plane.
//!
//! The sims publish an `Rgba32Float` texture of per-cell
//! `[surface_height, depth, coverage, flow_speed]` (`water::sph::physics::surface_to_texels` /
//! `water::swe::physics::swe_to_texels_kernel`), which the render world copies GPU-side into
//! [`crate::terrain::TerrainAssets::water_surface_image`] (or the SWE surface image) every frame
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
//! The SPH-specific surface plane setup and particle sprites live in
//! `water::sph::render`; the SWE preview plane setup lives in `water::swe`.
//! No CPU round-trips: the sims run on the same wgpu device, the copy is GPU-only and the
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

use crate::parameters;
use bevy::asset::RenderAssetUsages;
use bevy::image::{Image, ImageSampler, ImageSamplerDescriptor};
use bevy::light::NotShadowCaster;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

const WATER_SURFACE_SHADER_PATH: &str = "shaders/water_surface.wesl";

/// Material uniform. Must match the `WaterSurfaceUniform` struct in `water_surface.wesl`
/// (128 bytes, 16-byte aligned — WGSL uniform layout requires the struct padding; a
/// `vec3` aligns to 16, so `sky_tint` starts at offset 48 and the trailing scalars end
/// at 128).
#[derive(Clone, Copy, Default, Debug, PartialEq, ShaderType)]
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

/// Fallback reflection tint when no environment map is available.
const SKY_TINT: Vec3 = Vec3::new(0.44, 0.58, 0.74);

impl WaterSurfaceUniform {
    /// Builds the uniform from the domain geometry and the F4 surface tunables.
    /// `foam_scale` scales the configured shore-foam strength (1 for SPH; 0 for the SWE
    /// preview, whose broad shallow films would otherwise render as white slabs).
    pub fn from_surface_params(
        center: Vec2,
        world_size: f32,
        surface_size: f32,
        surface: &parameters::WaterSurfaceParameters,
        foam_scale: f32,
    ) -> Self {
        Self {
            center,
            world_size,
            surface_size,
            depth_scale: surface.depth_scale,
            edge_band: surface.edge_band,
            base_alpha: surface.base_alpha,
            deep_alpha: surface.deep_alpha,
            fresnel_strength: surface.fresnel,
            specular_strength: surface.specular,
            specular_power: surface.spec_power,
            sky_tint: SKY_TINT,
            wave_amplitude: surface.wave_amplitude,
            wave_size: surface.wave_size,
            wave_speed: surface.wave_speed,
            foam_strength: surface.foam * foam_scale,
            foam_band: surface.foam_band,
            absorption: surface.absorption,
            scattering: surface.scattering,
            refraction: surface.refraction,
            detail_strength: surface.detail_strength,
            detail_scale: surface.detail_scale,
            detail_speed: surface.detail_speed,
            caustics: surface.caustics,
            flow_foam: surface.flow_foam,
            foam_noise: surface.foam_noise,
            shore_softness: surface.shore_softness,
        }
    }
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

/// Allocates an empty `Rgba32Float` surface-stream texture (one texel per sim cell).
pub fn build_surface_image(width: u32, height: u32) -> Image {
    let mut image = Image::new_uninit(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba32Float,
        RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD,
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::nearest());
    image
}

/// Spawns a displaced water-surface plane driven by [`WaterSurfaceMaterial`] (the plane
/// mesh is centered on the domain; `subdivisions` quads per side — one vertex per sim
/// texel) and returns its entity and material handle.
///
/// CRITICAL: the plane spans the whole domain and must NOT cast shadows — as a default
/// shadow-caster it occluded the sun and put the ENTIRE terrain below y=0 in shadow
/// ("darkened basins with a uniform, y=0 height everywhere", static, from the start).
/// Note: an empty surface texture makes the plane invisible in those regions, yet the
/// mesh still shadow-casts — the fix is only here, not in the shader.
#[allow(clippy::too_many_arguments)]
pub fn spawn_surface_plane(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<WaterSurfaceMaterial>,
    uniform: WaterSurfaceUniform,
    surface_texture: Handle<Image>,
    detail_texture: Handle<Image>,
    center: Vec2,
    world_size: f32,
    subdivisions: u32,
    visibility: Visibility,
) -> (Entity, Handle<WaterSurfaceMaterial>) {
    let mesh: Mesh = Plane3d::default()
        .mesh()
        .size(world_size, world_size)
        .subdivisions(subdivisions.max(1))
        .into();
    let material = materials.add(WaterSurfaceMaterial {
        uniform,
        surface_texture,
        detail_texture,
    });
    let entity = commands
        .spawn((
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(material.clone()),
            // Same placement as the terrain mesh (the plane is centered on the origin).
            Transform::from_xyz(center.x, 0.0, center.y),
            NotShadowCaster,
            visibility,
        ))
        .id();
    (entity, material)
}

/// Copies the F4 surface tunables into the uniform, returning whether anything changed.
/// Shared by the SPH surface material and the SWE preview surface (separate materials,
/// same shader).
pub fn sync_surface_uniform(
    u: &mut WaterSurfaceUniform,
    wp: &parameters::WaterParameters,
    foam_scale: f32,
) -> bool {
    let next = WaterSurfaceUniform::from_surface_params(
        u.center,
        u.world_size,
        u.surface_size,
        &wp.surface,
        foam_scale,
    );
    if next == *u {
        false
    } else {
        *u = next;
        true
    }
}

/// Refreshes a surface material's uniform from the shared F4 surface tunables. Mutating a
/// render asset marks it modified; Bevy re-extracts it and the bind group is rebuilt next
/// frame only when a value actually changed.
pub fn refresh_surface_uniform(
    materials: &mut Assets<WaterSurfaceMaterial>,
    handle: &Handle<WaterSurfaceMaterial>,
    wp: &parameters::WaterParameters,
    foam_scale: f32,
) {
    let Some(mut material) = materials.get_mut(handle) else {
        return;
    };
    sync_surface_uniform(&mut material.uniform, wp, foam_scale);
}

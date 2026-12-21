//! GPU-side water *rendering*: the heightfield-displaced translucent surface plane
//! (`WaterSurfaceMaterial`, samples the per-cell `[surface, depth, 0, 0]` stream) and the
//! SPH particle sprites (`ParticleMaterial`, reads the live sim position buffer through a
//! `ShaderBuffer` mirrored GPU-side every frame). Both are fully GPU-side: the sim
//! publishes its cubecl buffers into `gpu::FieldVisGpuData`, render-world systems copy
//! them GPU-side, and the shaders sample the results directly.

//! Phase 3: water surface rendering.
//!
//! The sim publishes a 256x256 `Rgba32Float` texture of per-cell
//! `[surface_height, depth, 0, 0]` (`water::surface_to_texels`), which the render world
//! copies GPU-side into [`terrain::TerrainAssets::water_surface_image`] every frame
//! (`gpu::copy_field_vis_to_texture`). This module renders it as a displaced, translucent
//! plane: the vertex shader looks up the surface height at each world position (manual
//! bilinear — `Rgba32Float` is not linearly filterable) and lifts the vertex (one
//! vertex per texel, so the mesh follows the texture exactly); the fragment shader
//! re-samples per-pixel, deriving a smooth analytic normal from the bilinear gradient,
//! and colors the water by depth (presence-based shoreline fade, deep-water tint).
//!
//! No CPU round-trips: the sim runs on the same wgpu device, the copy is GPU-only and the
//! material samples the resulting texture directly.

use bevy::{
    pbr::{Material, MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::{
        mesh::MeshVertexBufferLayoutRef,
        render_resource::{
            AsBindGroup, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError,
        },
    },
    shader::ShaderRef,
};

use crate::{gpu, parameters, terrain};
use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::light::NotShadowCaster;
use bevy::render::mesh::{Indices, MeshVertexAttribute};
use bevy::render::render_resource::{PrimitiveTopology, VertexFormat};
use bevy::render::storage::ShaderBuffer;

/// Handle created in [`setup_water_surface`], kept for the uniform-refresh system.
#[derive(Resource, Default)]
pub struct WaterSurfaceAssets {
    pub material: Handle<WaterSurfaceMaterial>,
}

const WATER_SURFACE_SHADER_PATH: &str = "shaders/water_surface.wesl";

/// Material uniform. Must match the `WaterSurfaceUniform` struct in `water_surface.wesl`
/// (96 bytes, 16-byte aligned — WGSL uniform layout requires the struct padding; a
/// `vec3` aligns to 16, so `sky_tint` starts at offset 32+16=48).
#[derive(Clone, Copy, Default, Debug, ShaderType)]
pub struct WaterSurfaceUniform {
    /// Domain center (x, z): the vertex shader converts world position to texture UV
    /// `(world_pos.xz - center + size/2) / size`.
    pub center: Vec2,
    /// Domain extent (world units, square).
    pub world_size: f32,
    /// Surface texture resolution along one axis (texels).
    pub surface_size: f32,
    /// Water depth (m) at which the surface color saturates to "deep".
    pub depth_scale: f32,
    /// Water depth (m) over which the surface alpha fades in at the shoreline.
    pub edge_band: f32,
    /// Alpha of a thin water film (minimum pool alpha).
    pub base_alpha: f32,
    /// Alpha of the deepest water (target at `depth_scale`).
    pub deep_alpha: f32,
    /// Fresnel sky-tint strength (0 = off; blend toward `sky_tint` at grazing angles).
    pub fresnel_strength: f32,
    /// Sun-glint strength (Blinn-Phong on the shaded normal).
    pub specular_strength: f32,
    /// Reflection tint at grazing angles (soft steel-sky).
    pub sky_tint: Vec3,
    /// Specular exponent (higher = tighter glint).
    pub specular_power: f32,
    /// Ripple slope amplitude (normal-only perturbation; 0 = glass flat).
    pub wave_amplitude: f32,
    /// Ripple wavelength (m).
    pub wave_size: f32,
    /// Ripple phase speed (m/s).
    pub wave_speed: f32,
    /// Rim-foam strength (0 = off).
    pub foam_strength: f32,
    /// Rim-foam depth band (m): foam spans depth [0, band].
    pub foam_band: f32,
}

#[derive(Asset, AsBindGroup, TypePath, Clone, Debug)]
pub struct WaterSurfaceMaterial {
    #[uniform(0)]
    pub uniform: WaterSurfaceUniform,
    #[texture(1)]
    #[sampler(2)]
    /// `[surface_height, depth, 0, 0]` texels (Rgba32Float, nearest-sampled manually in
    /// the shader).
    pub surface_texture: Handle<Image>,
}

impl Material for WaterSurfaceMaterial {
    fn vertex_shader() -> ShaderRef {
        WATER_SURFACE_SHADER_PATH.into()
    }

    fn fragment_shader() -> ShaderRef {
        WATER_SURFACE_SHADER_PATH.into()
    }

    /// Transparent pass, no depth writes (see `AlphaMode::Blend` semantics in Bevy).
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }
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

    let material = materials.add(WaterSurfaceMaterial {
        uniform: WaterSurfaceUniform {
            center: world.center(),
            world_size: world.size_f32(),
            surface_size: 256.0,
            depth_scale: params.water.surface.depth_scale,
            edge_band: params.water.surface.edge_band,
            base_alpha: params.water.surface.base_alpha,
            deep_alpha: params.water.surface.deep_alpha,
            fresnel_strength: params.water.surface.fresnel,
            specular_strength: params.water.surface.specular,
            specular_power: params.water.surface.spec_power,
            sky_tint: Vec3::new(0.44, 0.58, 0.74),
            wave_amplitude: params.water.surface.wave_amplitude,
            wave_size: params.water.surface.wave_size,
            wave_speed: params.water.surface.wave_speed,
            foam_strength: params.water.surface.foam,
            foam_band: params.water.surface.foam_band,
            ..default()
        },
        surface_texture: terrain_assets.water_surface_image.clone(),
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
        || u.foam_band != s.foam_band;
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

//! SPH-specific water rendering: the SPH surface plane (spawned on the shared
//! `water::surface` material with the fixed 256x256 sim grid) and the camera-facing
//! particle sprites (`ParticleMaterial`, reads the live sim position buffer through a
//! `ShaderBuffer` mirrored GPU-side every frame). Both are fully GPU-side: the sim
//! publishes its cubecl buffers into `gpu::FieldVisGpuData`, render-world systems copy
//! them GPU-side, and the shaders sample the results directly.

use bevy::{
    pbr::{Material, MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::{
        mesh::{Indices, MeshVertexBufferLayoutRef, MeshVertexAttribute},
        render_resource::{
            AsBindGroup, PrimitiveTopology, RenderPipelineDescriptor, ShaderType,
            SpecializedMeshPipelineError, VertexFormat,
        },
        storage::ShaderBuffer,
    },
    shader::ShaderRef,
};

use crate::{gpu, parameters, terrain};
use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::light::NotShadowCaster;

use crate::water::surface::{
    refresh_surface_uniform, spawn_surface_plane, WaterSurfaceMaterial, WaterSurfaceUniform,
};

/// Handle created in [`setup_water_surface`], kept for the uniform-refresh system.
#[derive(Resource, Default)]
pub struct WaterSurfaceAssets {
    pub material: Handle<WaterSurfaceMaterial>,
}

/// Spawns the SPH water surface plane (after `terrain::setup_terrain`: needs the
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
    let uniform = WaterSurfaceUniform::from_surface_params(
        world.center(),
        world.size_f32(),
        256.0,
        &params.water.surface,
        1.0,
    );
    let (_, material) = spawn_surface_plane(
        &mut commands,
        &mut meshes,
        &mut materials,
        uniform,
        terrain_assets.water_surface_image.clone(),
        terrain_assets.water_detail_image.clone(),
        world.center(),
        world.size_f32(),
        255,
        Visibility::default(),
    );
    commands.insert_resource(WaterSurfaceAssets { material });
}

/// Refreshes the SPH surface material uniform when the F4 tunables change.
pub fn update_water_surface_uniform(
    params: Res<parameters::GeneralParameters>,
    assets: Res<WaterSurfaceAssets>,
    mut materials: ResMut<Assets<WaterSurfaceMaterial>>,
) {
    refresh_surface_uniform(&mut materials, &assets.material, &params.water, 1.0);
}

// ---------------------------------------------------------------------------
// Phase 4: SPH particle sprites
// ---------------------------------------------------------------------------
//
// The sim publishes its current position buffer (`[x, y, z, 0]` per particle) into
// `gpu::FieldVisGpuData::particles`; a render-world system mirrors it GPU-side into the
// `ShaderBuffer` asset bound by [`ParticleMaterial`] (`gpu::copy_particles_to_shader_buffer`,
// `copy_buffer_to_buffer` — no CPU round-trips). The mesh is a `num * 4`-vertex quad
// list built once (particle index per-vertex attribute, corner from `position.xy`), and
// the vertex shader reads the *live* position from the storage buffer and billboards the
// quad (camera right/up from the `View` uniform). Benefits: exact particle positions for
// debugging, and (with the soft round sprite + blending) a spray look.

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

/// Spawns the particle sprite layer. Mirrors `sph::physics::setup_water`'s capacity math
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

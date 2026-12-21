use bevy::{
    asset::RenderAssetUsages,
    mesh::Indices,
    pbr::{ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::render_resource::{AsBindGroup, PrimitiveTopology},
    shader::ShaderRef,
};
use serde::{Deserialize, Serialize};

#[derive(Resource, Clone, egui_probe::EguiProbe, Serialize, Deserialize)]
#[serde(default)]
pub struct GrassParameters {
    /// Organism lifetime in game-seconds before it dies (age = accumulated delta).
    #[egui_probe(range = 1.0..=600.0 by 5.0)]
    pub max_age: f32,
    /// Radius (m) of the circle in which a new organism spawns around a seed.
    #[egui_probe(range = 0.0..=10.0 by 0.1)]
    pub spawn_radius: f32,
    /// Maximum random tilt (radians) of a spawned blade away from vertical.
    #[egui_probe(range = 0.0..=3.14159265 by 0.01)]
    pub orientation_max_angle: f32,
    /// Depth (m) below the terrain surface at which a spawn ray is grounded.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub below_surface_depth: f32,
    /// Land area (m²) claimed per organism per second of growth.
    #[egui_probe(range = 0.0..=5.0 by 0.01)]
    pub surface_area: f32,
    /// Soil saturation consumed per organism per game-second (one unit = a full column
    /// bucket `cell_area * soil_depth * soil_porosity`).
    #[egui_probe(range = 0.0..=1.0 by 0.001)]
    pub water_usage: f32,
    /// Time (s) for new plants until they start propagating
    #[egui_probe(range = 0.0..=120.0 by 1.0)]
    pub min_propagation_age: f32,
    /// Probability (1/tick) for propagation
    #[egui_probe(range = 0.0..=1.0 by 0.001)]
    pub propagation_propability: f32,
    /// Maximum moisture ratio for propagation target and stress
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub max_moisture: f32,
    /// Water related stress accumulation speed [1/s]
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub water_stress_factor: f32,
}

impl Default for GrassParameters {
    fn default() -> Self {
        GrassParameters {
            max_age: 60.0,
            spawn_radius: 1.0,
            orientation_max_angle: 0.25,
            below_surface_depth: 0.08,
            surface_area: 0.25,
            water_usage: 0.01,
            min_propagation_age: 2.0,
            propagation_propability: 0.01,
            max_moisture: 0.9,
            water_stress_factor: 0.5,
        }
    }
}

#[derive(Resource, Default)]
pub struct GrassAssets {
    pub mesh: Handle<Mesh>,
    pub material: Handle<GrassMaterial>,
}

pub fn create_grass_mesh(segments: usize, base_width: f32) -> Mesh {
    let num_vertices = 2 * segments + 1;
    let width_2 = base_width / 2.0;
    const TIP_START: f32 = 0.7;
    let width_mod_fn = |h: f32| {
        if h < TIP_START {
            1.0
        } else {
            1.0 - (h - TIP_START) / (1.0 - TIP_START)
        }
    };
    let mut positions = Vec::with_capacity(num_vertices);
    // rectangular segments
    for i in 0..segments {
        let height = i as f32 / segments as f32;
        let w = width_2 * width_mod_fn(height);
        positions.push([-w, height, 0.0]);
        positions.push([w, height, 0.0]);
    }
    // tip
    positions.push([0.0, 1.0, 0.0]);

    // flat normals
    let normals = vec![[0.0, 0.0, 1.0]; num_vertices];

    // triangles
    let mut triangles = Vec::with_capacity((num_vertices - 2) * 3);
    let top_idx = (num_vertices - 1) as u32;
    for i in (0..top_idx - 3).step_by(2) {
        triangles.extend([i, i + 1, i + 2]);
        triangles.extend([i + 2, i + 1, i + 3]);
    }

    // tip
    triangles.extend([top_idx - 2, top_idx - 1, top_idx]);

    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_indices(Indices::U32(triangles))
}

const SHADER_ASSET_PATH: &str = "shaders/grass.wesl";

#[derive(AsBindGroup, Asset, TypePath, Default, Debug, Clone)]
pub struct GrassMaterialExtension {}

impl MaterialExtension for GrassMaterialExtension {
    fn vertex_shader() -> ShaderRef {
        SHADER_ASSET_PATH.into()
    }

    /* fn deferred_vertex_shader() -> ShaderRef {
        SHADER_ASSET_PATH.into()
    }*/

    fn prepass_vertex_shader() -> ShaderRef {
        SHADER_ASSET_PATH.into()
    }

    fn enable_prepass() -> bool {
        true
    }

    fn enable_shadows() -> bool {
        true
    }
}

pub type GrassMaterial = ExtendedMaterial<StandardMaterial, GrassMaterialExtension>;

pub fn create_grass_material() -> GrassMaterial {
    ExtendedMaterial {
        base: StandardMaterial {
            base_color: Color::srgb(0.357, 0.400, 0.224),
            alpha_mode: AlphaMode::Opaque,
            double_sided: true,
            ior: 1.5,
            perceptual_roughness: 0.6,
            reflectance: 0.302,
            diffuse_transmission: 0.25,
            cull_mode: None,
            ..default()
        },
        extension: GrassMaterialExtension {},
    }
}

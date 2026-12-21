use bevy::asset::RenderAssetUsages;
use bevy::color::{Color, Mix};
use bevy::image::{
    Image, ImageAddressMode, ImageLoaderSettings, ImageSampler, ImageSamplerDescriptor,
};
use bevy::mesh::VertexAttributeValues;
use bevy::pbr::{ExtendedMaterial, MaterialExtension};
use bevy::prelude::*;
use bevy::render::render_resource::{
    AsBindGroup, Extent3d, Face, ShaderType, TextureDimension, TextureFormat,
};
use bevy::shader::ShaderRef;
use bevy::tasks::{ComputeTaskPool, ParallelSliceMut};

use crate::{color_map, domain, gpu};
use noise::utils::{NoiseMap, NoiseMapBuilder};

#[derive(Component)]
pub struct Terrain {
    pub height_map: domain::Field<f32>,
}

#[derive(Resource, Default)]
pub struct TerrainAssets {
    pub terrain_material: Handle<TerrainMaterial>,
    /// `Rgba8Unorm` texture holding the value of the currently visualized field (in the red
    /// channel).
    pub field_vis_image: Handle<Image>,
    /// Colormap LUT (256 x 1, linear) sampled by the field visualization shader.
    pub color_lut_image: Handle<Image>,
    /// Rgba32Float texture holding the per-cell water surface stream
    /// `[surface_height, depth, coverage, flow_speed]` (water rendering; GPU-only copies).
    pub water_surface_image: Handle<Image>,
    /// Tileable procedural water detail map (RG normal, B foam, A caustics).
    pub water_detail_image: Handle<Image>,
}

/// Whether a field is defined on grid *vertices* (point values, interpolated smoothly
/// between neighbors) or per *cell* (one constant value per cell, shaded flat).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum FieldKind {
    /// Value at grid point `i` lives at world position `i * h
    #[default]
    Vertex,
    /// One value per cell
    #[allow(dead_code)]
    Cell,
}

#[derive(Default, PartialEq, Eq, Copy, Clone, Debug)]
pub enum FieldType {
    #[default]
    None,
    VegDensity,   // [0,1] - CPU-resident
    SoilMoisture, // [0, ∞) - GPU-resident (diffusion output)
    WaterHeight,  // [0,1] - GPU-resident (particle splat, normalized)
}

impl FieldType {
    // mapping of
    pub fn kind(self) -> FieldKind {
        match self {
            FieldType::None
            | FieldType::VegDensity
            | FieldType::SoilMoisture
            | FieldType::WaterHeight => FieldKind::Vertex,
        }
    }
}

#[derive(Resource, Default)]
pub struct FieldVisState {
    pub field_type: FieldType,
}

/// GPU representation of the field-visualization parameters.
#[derive(Clone, Copy, Default, Debug, ShaderType)]
#[repr(C)]
pub struct FieldVisUniform {
    /// 0 = ground, 1 = field overlay (fragment shader mixes on this).
    pub weight: f32,
    /// Value range mapped onto the colormap.
    pub min: f32,
    pub max: f32,
    /// Field resolution along one axis (texel count).
    pub field_size: f32,
    /// World size of the domain along one axis (see `domain::SIZE`).
    pub domain_size: f32,
    /// Half-texel shift used to align grid points with texel centers (0.0 for cell fields).
    pub half_texel: f32,
    /// `FieldKind` as `u32` (0 = Vertex, 1 = Cell).
    pub kind: u32,
    // Padding to keep the uniform at a 16-byte multiple.
    _pad: u32,
}

#[derive(Asset, AsBindGroup, TypePath, Clone, Debug, Default)]
pub struct FieldVisExtension {
    #[uniform(100)]
    pub uniform: FieldVisUniform,
    #[texture(101)]
    #[sampler(102)]
    pub field_texture: Option<Handle<Image>>,
    #[texture(103)]
    #[sampler(104)]
    pub color_lut: Option<Handle<Image>>,
}

pub type TerrainMaterial = ExtendedMaterial<StandardMaterial, FieldVisExtension>;

impl MaterialExtension for FieldVisExtension {
    fn fragment_shader() -> ShaderRef {
        "shaders/field_vis.wesl".into()
    }

    fn deferred_fragment_shader() -> ShaderRef {
        "shaders/field_vis.wesl".into()
    }
}

#[derive(Component)]
pub struct Surface {
    pub veg_density: domain::Field<f32>,
    pub soil_moisture: domain::Field<f32>,
}

fn get_terrain_height(noise_map: &NoiseMap, x: usize, y: usize) -> f32 {
    2.5 * noise_map.get_value(x, y) as f32
}

//const COLOR_BEDROCK: Color = Color::linear_rgb(87. / 255., 105. / 255., 95. / 255.);
//const COLOR_SAND: Color = Color::linear_rgb(194. / 255., 178. / 255., 128. / 255.);
const BOUNDARY_WIDTH: f32 = 0.1;
const BOUNDARY_POS: f32 = -0.2;

impl Terrain {
    #[allow(dead_code)]
    pub fn new(subdivisions: i32) -> Self {
        let size = 1usize << (domain::SIZE_POW.x as i32 + subdivisions) as usize;
        Self::new_world(size, size, domain::SIZE_F32)
    }

    /// Generates the terrain at an explicit resolution (cells per side) over an explicit
    /// world extent. Noise bounds are expressed in world units (`extent / 32`), so a
    /// larger map keeps the same feature frequency across the domain.
    pub fn new_world(cells_x: usize, cells_y: usize, world_size: Vec2) -> Self {
        let mut height_map = domain::Field::from_cells(
            glam::usizevec2(cells_x, cells_y),
            world_size,
            0.0,
        );

        //let fbm = noise::Fbm::<noise::Fbm<noise::Perlin>>::default();
        let noise_fn = noise::HybridMulti::<noise::Perlin>::default();

        let noise_map: NoiseMap = noise::utils::PlaneMapBuilder::new(noise_fn)
            .set_size(height_map.size.x, height_map.size.y)
            .set_x_bounds(0.0, world_size.x as f64 / 32.0) // bounds just determine the frequency
            .set_y_bounds(0.0, world_size.y as f64 / 32.0)
            .build();

        for y in 0..height_map.size.y {
            for x in 0..height_map.size.x {
                height_map[[x, y]] = get_terrain_height(&noise_map, x, y);
            }
        }

        Terrain {
            height_map: height_map,
        }
    }
}

fn get_terrain_color(height: f32) -> Color {
    const BOUNDARY_START: f32 = BOUNDARY_POS - BOUNDARY_WIDTH;
    let t = (height - BOUNDARY_START).clamp(0.0, 1.0);
    //COLOR_SAND.mix(&COLOR_BEDROCK, t)
    Color::linear_rgb(0.75, 0.75, 0.75).mix(&Color::WHITE, t)
}

#[allow(dead_code)]
pub fn reset_terrain_color(mesh: &mut Mesh) {
    let mut color_attr = mesh.remove_attribute(Mesh::ATTRIBUTE_COLOR).unwrap();
    let VertexAttributeValues::Float32x4(ref mut col_attr_vec) = color_attr else {
        panic!("Unexpected vertex format, expected Float32x4");
    };

    let pos_attr = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap();
    let VertexAttributeValues::Float32x3(pos_attr_vec) = pos_attr else {
        panic!("Unexpected vertex format, expected Float32x3");
    };

    for (pos, col) in pos_attr_vec.iter().zip(col_attr_vec.iter_mut()) {
        *col = get_terrain_color(pos[1]).to_linear().to_f32_array();
    }

    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, color_attr);
}

// Set the color at each vertex to the one in field.
// If no range is provided, min and max values of the field are used.
#[allow(dead_code)]
pub fn set_terrain_color(mesh: &mut Mesh, field: &domain::Field<f32>, range: Option<(f32, f32)>) {
    let mut color_attr = mesh.remove_attribute(Mesh::ATTRIBUTE_COLOR).unwrap();
    let VertexAttributeValues::Float32x4(ref mut col_attr_vec) = color_attr else {
        panic!("Unexpected vertex format, expected Float32x4");
    };

    let pos_attr = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap();
    let VertexAttributeValues::Float32x3(pos_attr_vec) = pos_attr else {
        panic!("Unexpected vertex format, expected Float32x3");
    };

    let (min, max) = if let Some(min_max) = range {
        min_max
    } else {
        field.compute_min_max()
    };
    let cmap = color_map::ColorMap::new(min, max, color_map::ColorScheme::Incandescent);

    let task_pool = ComputeTaskPool::get();
    // Creating significantly more tasks than the available threads leads to more consistent timings.
    // todo: investigate again when there is more simulation work
    let chunk_size = 2048;
    col_attr_vec.par_chunk_map_mut(task_pool, chunk_size, |index, chunk| {
        let mut idx = index * chunk_size;
        for col in chunk {
            let pos = pos_attr_vec[idx];
            let pos_domain = Vec2::new(pos[0] + domain::CENTER.x, pos[2] + domain::CENTER.y);
            *col = cmap
                .get_color(field.get_bilinear(pos_domain))
                .to_f32_array();
            idx += 1;
        }
    });

    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, color_attr);
}

pub fn generate_terrain_mesh(height_map: &domain::Field<f32>) -> Mesh {
    let num_vertices: usize = (height_map.size.x + 2) * (height_map.size.y + 2);
    let center = height_map.world_size * 0.5;
    //let mut uvs: Vec<[f32;2]> = Vec::with_capacity(num_vertices);
    let mut vertex_colors: Vec<[f32; 4]> = Vec::with_capacity(num_vertices);
    let mut mesh: Mesh = Plane3d::default()
        .mesh()
        .size(height_map.world_size.x, height_map.world_size.y)
        .subdivisions((height_map.size.x - 1) as u32)
        .into();
    // get positions
    let pos_attr = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION).unwrap();
    let VertexAttributeValues::Float32x3(pos_attr_vec) = pos_attr else {
        panic!("Unexpected vertex format, expected Float32x3");
    };

    // modify y with height sampling
    for pos in pos_attr_vec.iter_mut() {
        let pos_domain = Vec2::new(pos[0] + center.x, pos[2] + center.y);
        let h = height_map.get_bilinear(pos_domain);
        pos[1] = h;

        vertex_colors.push(get_terrain_color(h).to_linear().to_f32_array());
    }

    //mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vertex_colors);

    let _ = mesh.generate_tangents();

    mesh
}

// Sets the image to represent the field. The Image is resized if the sizes don't match.
// If no range is provided, min and max values of the field are used.
#[allow(dead_code)]
pub fn set_image_from_field(
    image: &mut Image,
    field: &domain::Field<f32>,
    range: Option<(f32, f32)>,
) {
    let field_size = UVec2::new(field.size.x as u32, field.size.y as u32);
    if image.size() != field_size {
        image.resize(Extent3d {
            width: field_size.x,
            height: field_size.y,
            depth_or_array_layers: 1,
        });
    }

    let (min, max) = if let Some(min_max) = range {
        min_max
    } else {
        field.compute_min_max()
    };
    let cmap = color_map::ColorMap::new(min, max, color_map::ColorScheme::Incandescent);

    const BYTES_PER_PIXEL: usize = 4;

    if let Some(data) = &mut image.data {
        let task_pool = ComputeTaskPool::get();
        // Creating significantly more tasks than the available threads leads to more consistent timings.
        // todo: investigate again when there is more simulation work
        //let chunk_size = field.num_elem() / task_pool.thread_num() * BYTES_PER_PIXEL;
        let chunk_size = 2048 * BYTES_PER_PIXEL;
        data.par_chunk_map_mut(task_pool, chunk_size, |index, chunk| {
            let mut idx = index * chunk_size / BYTES_PER_PIXEL;
            let (sub_chunks, []) = chunk.as_chunks_mut::<BYTES_PER_PIXEL>() else {
                unreachable!()
            };
            for bytes in sub_chunks {
                let color = cmap.get_color(field[idx]).to_u8_array();
                *bytes = color;
                idx += 1;
            }
        });
    }

    /*   if let Some(data) = &mut image.data {
        for y in 0..field.size.y {
            for x in 0..field.size.x {
                let offset = (x + y * field.size.x) * BYTES_PER_PIXEL;
                let color = cmap
                    .get_color(field[[x, y]])
                    .to_u8_array();
                data[offset..offset+4].copy_from_slice(&color);
            }
        }
    }*/

    // for some reason this variant is much faster in (single threaded)
    /*   for y in 0..field_size.y {
        for x in 0..field_size.x {
            image
                .set_color_at(
                    x,
                    y,
                    Color::LinearRgba(
                        cmap.get_color(field[[x as usize, y as usize]]),
                    ),
                )
                .unwrap();
        }
    }*/
}

pub fn setup_terrain(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<TerrainMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut terrain_assets: ResMut<TerrainAssets>,
    asset_server: Res<AssetServer>,
    world: Res<domain::WorldConfig>,
) {
    let repeated = |settings: &mut ImageLoaderSettings| {
        settings.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
            address_mode_u: ImageAddressMode::Repeat,
            address_mode_v: ImageAddressMode::Repeat,
            ..default()
        });
    };
    let disable_srgb = |settings: &mut ImageLoaderSettings| {
        settings.is_srgb = false;
        settings.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
            address_mode_u: ImageAddressMode::Repeat,
            address_mode_v: ImageAddressMode::Repeat,
            ..default()
        });
    };

    // ground base material (also the base of `TerrainMaterial`)
    let ground_material = StandardMaterial {
        base_color_texture: Some(
            asset_server
                .load_builder()
                .with_settings(repeated)
                .load("textures/ground/PX_Soil_Ground_24_albedo.jpg"),
        ),
        normal_map_texture: Some(
            asset_server
                .load_builder()
                .with_settings(disable_srgb)
                .load("textures/ground/PX_Soil_Ground_24_normal.jpg"),
        ),
        /*    metallic_roughness_texture: Some(asset_server.load_with_settings(
            "textures/ground/PX_Soil_Ground_24_roughness.jpg",
            disable_srgb,
        )),*/
        occlusion_texture: Some(
            asset_server
                .load_builder()
                .with_settings(disable_srgb)
                .load("textures/ground/PX_Soil_Ground_24_ao.jpg"),
        ),
        //   alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        ior: 1.45,
        perceptual_roughness: 0.7294,
        reflectance: 0.1, // in the blender material specular ior is set to 0.5 but his may be a different property
        // texture is designed for 2m x 2m but the checkerboard is very visible so we do 4x4 instead
        uv_transform: bevy::math::Affine2::from_scale(world.world_size() * 0.25),
        cull_mode: Some(Face::Back),
        ..default()
    };

    let terrain_cells = world.cells_for(world.terrain_cell_size);
    let terrain = Terrain::new_world(terrain_cells, terrain_cells, world.world_size());

    // (debug) visualize fields.
    // The active field is stored as `R32Float` texels (`[value]`, value in the red
    // channel), matching what the cubecl prep kernel (`gpu::field_values_to_texels`)
    // writes, so the sim output can be moved into this texture with a GPU-only
    // `copy_buffer_to_texture`. (The field-vis shader samples only `.r` via
    // `textureLoad`, so a single-channel format carries everything; only the water
    // surface texture needs the extra channels.) Sampling happens via `textureLoad` +
    // manual bilinear in the shader: `R32Float` is not linearly filterable without the
    // `float32-filterable` feature (one bad binding would break the whole material).
    let mut field_vis_image = Image::new_uninit(
        Extent3d {
            width: terrain.height_map.size.x as u32,
            height: terrain.height_map.size.y as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::R32Float,
        RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD,
    );
    field_vis_image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::nearest());
    terrain_assets.field_vis_image = images.add(field_vis_image);

    // Phase 3: water surface texture (256x256 = the splat cell grid; 0.25 m cells).
    let mut water_surface_image = Image::new_uninit(
        Extent3d {
            width: 256,
            height: 256,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba32Float,
        RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD,
    );
    water_surface_image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::nearest());
    terrain_assets.water_surface_image = images.add(water_surface_image);

    // Procedural tileable water detail map (normal xy / foam noise / caustics).
    terrain_assets.water_detail_image =
        images.add(crate::water::render::build_water_detail_image());

    // Colormap LUT sampled by the shader (linear space to match `color_map::ColorMap`).
    terrain_assets.color_lut_image = images.add(build_field_color_lut());

    let terrain_material = TerrainMaterial {
        base: ground_material,
        extension: FieldVisExtension {
            uniform: FieldVisUniform {
                weight: 0.0,
                min: 0.0,
                max: 1.0,
                field_size: terrain.height_map.size.x as f32,
                domain_size: world.size_f32(),
                half_texel: 0.5 / terrain.height_map.size.x as f32,
                ..default()
            },
            field_texture: Some(terrain_assets.field_vis_image.clone()),
            color_lut: Some(terrain_assets.color_lut_image.clone()),
        },
    };
    terrain_assets.terrain_material = materials.add(terrain_material);

    let veg_cells = world.cells_for(world.veg_cell_size);
    let soil_cells = world.cells_for(world.soil_cell_size);
    commands.spawn((
        Mesh3d(meshes.add(generate_terrain_mesh(&terrain.height_map))),
        MeshMaterial3d(terrain_assets.terrain_material.clone()),
        Transform::from_xyz(world.center().x, 0.0, world.center().y),
        terrain,
        Surface {
            veg_density: domain::Field::from_cells(
                glam::usizevec2(veg_cells, veg_cells),
                world.world_size(),
                0.0,
            ),
            soil_moisture: domain::Field::from_cells(
                glam::usizevec2(soil_cells, soil_cells),
                world.world_size(),
                0.5,
            ),
        },
    ));
}

/// Builds the 256 x 1 linear-space colormap LUT used by the field visualization shader.
fn build_field_color_lut() -> Image {
    const LUT_SIZE: u32 = 256;
    let cmap = color_map::ColorMap::new(0.0, 1.0, color_map::ColorScheme::Incandescent);
    let mut data = Vec::with_capacity((LUT_SIZE * 4) as usize);
    for i in 0..LUT_SIZE {
        let t = i as f32 / (LUT_SIZE - 1) as f32;
        data.extend_from_slice(&cmap.get_color(t).to_u8_array());
    }

    let mut image = Image::new_fill(
        Extent3d {
            width: LUT_SIZE,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[0u8; 4],
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD,
    );
    image.data = Some(data);
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::linear());
    image
}

/// Returns the field that the given visualization type displays, if any.
#[allow(dead_code)]
fn visible_field(field_type: FieldType, surface: &Surface) -> Option<&domain::Field<f32>> {
    match field_type {
        FieldType::None | FieldType::WaterHeight => None,
        FieldType::VegDensity => Some(&surface.veg_density),
        FieldType::SoilMoisture => Some(&surface.soil_moisture),
    }
}

/// Writes the field values into the `R32Float` texture (value in the red channel,
/// one f32 per texel), resizing it if the field's resolution changed. Used for
/// CPU-resident fields; GPU-resident fields are written to the same texture by the
/// render-world `copy_buffer_to_texture` path instead.
fn write_field_to_image(image: &mut Image, field: &domain::Field<f32>) {
    let n = field.size.x as u32;
    let extent = Extent3d {
        width: n,
        height: n,
        depth_or_array_layers: 1,
    };
    if image.size() != UVec2::new(n, n) {
        image.resize(extent);
    }
    if image.data.is_none() {
        image.data = Some(vec![0u8; (n * n) as usize * core::mem::size_of::<f32>()]);
    }
    let Some(data) = image.data.as_mut() else {
        return;
    };
    for (dst, &v) in data.chunks_exact_mut(4).zip(field.buffer.iter()) {
        let v = v.clamp(0.0, 1.0);
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

/// Applies the current visualization mode to the terrain material and field texture. This is
/// the single place that configures the field image; it is invoked by [`field_vis_refresh_system`]
/// whenever the selected field changes or the simulation mutates [`Surface`].
///
/// * CPU-resident fields (currently `VegDensity`) are written here via
///   [`write_field_to_image`].
/// * GPU-resident fields (`SoilMoisture` diffusion output, `WaterHeight` particle splat)
///   skip the CPU write: [`gpu::FieldVisGpuData`] is marked active and the render-world
///   copy system uploads the sim buffer into the texture every frame.
fn configure_field_vis(
    state: &FieldVisState,
    terrain_assets: &TerrainAssets,
    materials: &mut Assets<TerrainMaterial>,
    images: &mut Assets<Image>,
    surface: &Surface,
    field_vis_gpu: Option<&mut gpu::FieldVisGpuData>,
) {
    if state.field_type == FieldType::None {
        // Hide the overlay but leave the texture resized/buffered as-is. Cheap and rare.
        if let Some(mut mat) = materials.get_mut(&terrain_assets.terrain_material) {
            mat.extension.uniform.weight = 0.0;
        }
        if let Some(gpu) = field_vis_gpu {
            gpu.active = false;
        }
        return;
    }

    let kind = state.field_type.kind();
    let (n, cpu_write, source) = match state.field_type {
        FieldType::VegDensity => (surface.veg_density.size.x as f32, true, gpu::FieldVisSource::Soil),
        FieldType::SoilMoisture => {
            let w = field_vis_gpu
                .as_ref()
                .map(|g| g.soil.width.max(1))
                .unwrap_or(256);
            (w as f32, false, gpu::FieldVisSource::Soil)
        }
        FieldType::WaterHeight => {
            let w = field_vis_gpu
                .as_ref()
                .map(|g| g.water.width.max(1))
                .unwrap_or(256);
            (w as f32, false, gpu::FieldVisSource::Water)
        }
        FieldType::None => unreachable!(),
    };

    if let Some(mut image) = images.get_mut(&terrain_assets.field_vis_image) {
        let size = n as u32;
        if image.size() != UVec2::new(size, size) {
            image.resize(Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            });
        }
        // The shader resamples with `textureLoad` + manual bilinear interpolation, so the
        // sampler is never used for fields; keep it nearest (R32Float is not filterable
        // without the `float32-filterable` feature).
        image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::nearest());
        if cpu_write {
            write_field_to_image(&mut image, &surface.veg_density);
        }
        // GPU-resident fields are left untouched on the CPU: the sim buffer is copied
        // into the texture on the GPU every frame.
    }

    if let Some(mut mat) = materials.get_mut(&terrain_assets.terrain_material) {
        let u = &mut mat.extension.uniform;
        u.weight = 1.0;
        u.min = 0.0;
        u.max = 1.0;
        u.field_size = n;
        u.domain_size = surface.veg_density.world_size.x;
        u.half_texel = match kind {
            FieldKind::Vertex => 0.5 / n,
            FieldKind::Cell => 0.0,
        };
        u.kind = kind as u32;
    }

    if let Some(gpu) = field_vis_gpu {
        gpu.active = !cpu_write;
        gpu.source = source;
    }
}

/// It refreshes when either:
///   * the selected field changed, or
///   * the simulation mutated `Surface` (change detection, so we skip idle frames and don't
///     re-upload on every `FixedUpdate` tick, which can run several times per frame at high
///     game speed).
/// It feeds Bevy's main-world -> render-world `RenderAsset<Image>` extraction for
/// CPU-resident fields; GPU-resident fields are published via [`gpu::FieldVisGpuData`] and
/// copied into the texture in the render world.
pub fn field_vis_refresh_system(
    surface_query: Query<Ref<Surface>>,
    state: Res<FieldVisState>,
    terrain_assets: Res<TerrainAssets>,
    mut materials: ResMut<Assets<TerrainMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut field_vis_gpu: Option<ResMut<gpu::FieldVisGpuData>>,
    mut last_field_type: Local<Option<FieldType>>,
) {
    let Ok(surface) = surface_query.single() else {
        return;
    };

    // user selected another field or current field values changed
    let field_type_changed = *last_field_type != Some(state.field_type);
    if !field_type_changed && !surface.is_changed() {
        return;
    }
    *last_field_type = Some(state.field_type);

    configure_field_vis(
        &state,
        &terrain_assets,
        &mut materials,
        &mut images,
        &surface,
        field_vis_gpu.as_deref_mut(),
    );
}

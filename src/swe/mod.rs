//! Shallow-water continuum solver (finite volume, well-balanced SWE).
//!
//! The pure solver/kernels live in [`physics`]; this file wires it into Bevy: startup
//! buffers from the terrain heightmap, the `FixedUpdate` step (same fixed 60 Hz tick as
//! the rest of the sim, with auto-scaled inner substeps), and a GPU-only preview surface
//! plane (reusing the water-surface shader/material, with its own texture at the SWE grid
//! resolution).
//!
//! Grid resolution and world extent are runtime values ([`domain::WorldConfig`]) — the
//! solver has no hardcoded 256/64 m coupling.

pub mod physics;

#[cfg(test)]
mod tests;

use bevy::asset::RenderAssetUsages;
use bevy::image::{Image, ImageSampler, ImageSamplerDescriptor};
use bevy::light::NotShadowCaster;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use cubecl::prelude::{Client, CubeElement};


use crate::domain;
use crate::gpu;
use crate::parameters;
use crate::terrain;
use crate::water::render::{WaterSurfaceMaterial, WaterSurfaceUniform};

use physics::{SweState, H_DRY, RENDER_MIN_DEPTH};

/// Inner runtime state of the SWE solver (buffers + ping-pong parity).
pub struct SweRuntime {
    pub nx: usize,
    pub ny: usize,
    pub dx: f32,
    /// Conservative max wave/flow speed estimate (from the initial pool depth) used
    /// to derive the CFL-limited substep count without a per-tick GPU readback.
    pub speed_estimate: f32,
    pub a: SweState,
    pub b: SweState,
    pub bed: cubecl::server::Handle,
    pub texels: cubecl::server::Handle,
    pub current_is_b: bool,
    /// Conservative upper bound on the maximum wet depth in the grid, used to raise
    /// the CFL substep estimate after manual brush injections (host has no per-tick
    /// depth readback). Initialized from the startup pool's maximum depth.
    pub max_depth_bound: f32,
}

#[derive(Resource, Default)]
pub struct SweGpu {
    pub grid: Option<SweRuntime>,
}

#[derive(Resource, Default)]
struct SweRenderAssets {
    material: Handle<WaterSurfaceMaterial>,
}

#[derive(Component)]
struct SweSurfacePlane;

/// Bevy wiring for the SWE preview (startup buffers + surface material/uniform refresh).
pub struct SwePlugin;

impl Plugin for SwePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SweGpu>()
            .init_resource::<SweRenderAssets>()
            .add_systems(
                Startup,
                setup_swe
                    .after(gpu::setup_gpu_context)
                    .after(terrain::setup_terrain),
            )
            .add_systems(
                Update,
                (update_swe_surface_uniform, update_swe_visibility),
            );
    }
}

fn bytes(data: &[f32]) -> cubecl::bytes::Bytes {
    cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(data).to_vec())
}

fn upload(client: &Client, data: &[f32]) -> cubecl::server::Handle {
    let handle = client.empty(data.len() * core::mem::size_of::<f32>());
    client.write(&handle, bytes(data));
    handle
}

fn gpu_buffer_of(client: &Client, handle: &cubecl::server::Handle) -> (cubecl::wgpu::wgpu::Buffer, u64) {
    let managed = client
        .get_resource::<cubecl::wgpu::WgpuServer<cubecl::wgpu::AutoCompiler>>(handle.clone())
        .expect("cubecl buffer should still be alive");
    let resource = managed.resource();
    (resource.buffer.clone(), resource.offset)
}

/// Startup: build the SWE grid from the terrain heightmap, seed a preview pool, upload
/// the bed, and create the preview surface texture/plane.
pub fn setup_swe(
    mut commands: Commands,
    gpu_context: Res<gpu::GpuContext>,
    terrain_query: Query<&terrain::Terrain>,
    terrain_assets: Res<terrain::TerrainAssets>,
    world: Res<domain::WorldConfig>,
    params: Res<parameters::GeneralParameters>,
    mut field_vis_gpu: ResMut<gpu::FieldVisGpuData>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<WaterSurfaceMaterial>>,
    mut swe_gpu: ResMut<SweGpu>,
) {
    let Ok(terrain) = terrain_query.single() else {
        return;
    };
    let client = &gpu_context.client;

    let nx = world.swe_resolution.max(1);
    let ny = nx;
    let world_size = world.size_f32();
    let dx = world_size / nx as f32;
    let n = nx * ny;

    // Bed elevation at cell centres, sampled bilinearly from the terrain heightmap.
    let mut bed = vec![0.0f32; n];
    for j in 0..ny {
        for i in 0..nx {
            let x = (i as f32 + 0.5) * dx;
            let z = (j as f32 + 0.5) * dx;
            bed[i + j * nx] = terrain.height_map.get_bilinear(Vec2::new(x, z));
        }
    }

    // Preview pool: a flat-topped block over the same footprint as the SPH blob, seeded
    // above the local terrain maximum so it starts as a calm lake-at-rest slab.
    let center = world.center();
    let half_x = world.blob_size[0] * 0.5;
    let half_z = world.blob_size[2] * 0.5;
    let mut local_max = f32::MIN;
    for j in 0..ny {
        for i in 0..nx {
            let x = (i as f32 + 0.5) * dx;
            let z = (j as f32 + 0.5) * dx;
            if (x - center.x).abs() <= half_x && (z - center.y).abs() <= half_z {
                local_max = local_max.max(bed[i + j * nx]);
            }
        }
    }
    if !local_max.is_finite() {
        local_max = 0.0;
    }
    let eta = local_max + world.swe_initial_depth.max(0.0);
    let mut h = vec![0.0f32; n];
    for j in 0..ny {
        for i in 0..nx {
            let x = (i as f32 + 0.5) * dx;
            let z = (j as f32 + 0.5) * dx;
            if (x - center.x).abs() <= half_x && (z - center.y).abs() <= half_z {
                h[i + j * nx] = (eta - bed[i + j * nx]).max(0.0);
            }
        }
    }
    let h_max = h.iter().copied().fold(0.0f32, f32::max);
    // Shallow-water dam-break/front speeds reach ~2c; keep a safety margin over that
    // so the actual CFL stays inside `max_cfl` for the preview's initial pool.
    let speed_estimate = (3.0_f32 * (physics::GRAVITY * h_max.max(0.05)).sqrt()).max(1.0);
    let zeros = vec![0.0f32; n];

    let a = SweState {
        h: upload(client, &h),
        hu: upload(client, &zeros),
        hv: upload(client, &zeros),
    };
    let b = SweState {
        h: upload(client, &zeros),
        hu: upload(client, &zeros),
        hv: upload(client, &zeros),
    };
    let bed_handle = upload(client, &bed);
    let texels = client.empty(n * 4 * core::mem::size_of::<f32>());

    // Populate the render stream once so the plane is valid before the first tick.
    physics::launch_swe_to_texels(client, &a, &bed_handle, &texels, nx, ny, RENDER_MIN_DEPTH);
    let (texel_buf, texel_off) = gpu_buffer_of(client, &texels);
    field_vis_gpu.swe_surface.buffer = Some(texel_buf);
    field_vis_gpu.swe_surface.offset = texel_off;
    field_vis_gpu.swe_surface.width = nx as u32;
    field_vis_gpu.swe_surface.height = ny as u32;

    // SWE preview surface texture (Rgba32Float, SWE grid resolution) and plane.
    let mut image = Image::new_uninit(
        Extent3d {
            width: nx as u32,
            height: ny as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba32Float,
        RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD,
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::nearest());
    let surface_image = images.add(image);
    field_vis_gpu.swe_surface_image = surface_image.clone();

    let subdiv = nx.saturating_sub(1).min(511) as u32;
    let mesh: Mesh = Plane3d::default()
        .mesh()
        .size(world_size, world_size)
        .subdivisions(subdiv.max(1))
        .into();
    let ws = &params.water.surface;
    let material = materials.add(WaterSurfaceMaterial {
        uniform: WaterSurfaceUniform {
            center,
            world_size,
            surface_size: nx as f32,
            depth_scale: ws.depth_scale,
            edge_band: ws.edge_band,
            base_alpha: ws.base_alpha,
            deep_alpha: ws.deep_alpha,
            fresnel_strength: ws.fresnel,
            specular_strength: ws.specular,
            specular_power: ws.spec_power,
            sky_tint: Vec3::new(0.44, 0.58, 0.74),
            wave_amplitude: ws.wave_amplitude,
            wave_size: ws.wave_size,
            wave_speed: ws.wave_speed,
            // SWE floods broad shallow films; the shared depth-band rim foam would
            // render every thin region as an opaque white slab. Keep the SWE preview
            // foam-free (foam_scale 0 in the sync too); flow speed still drives detail
            // advection and caustics. Set `sync_surface_uniform(..., 1.0)` / raise foam
            // to enable it.
            foam_strength: 0.0,
            foam_band: ws.foam_band,
            absorption: ws.absorption,
            scattering: ws.scattering,
            refraction: ws.refraction,
            detail_strength: ws.detail_strength,
            detail_scale: ws.detail_scale,
            detail_speed: ws.detail_speed,
            caustics: ws.caustics,
            flow_foam: ws.flow_foam,
            foam_noise: ws.foam_noise,
            shore_softness: ws.shore_softness,
        },
        surface_texture: surface_image,
        detail_texture: terrain_assets.water_detail_image.clone(),
    });
    commands.spawn((
        Mesh3d(meshes.add(mesh)),
        MeshMaterial3d(material.clone()),
        Transform::from_xyz(center.x, 0.0, center.y),
        NotShadowCaster,
        SweSurfacePlane,
        Visibility::Hidden,
    ));
    commands.insert_resource(SweRenderAssets { material });

    swe_gpu.grid = Some(SweRuntime {
        nx,
        ny,
        dx,
        speed_estimate,
        a,
        b,
        bed: bed_handle,
        texels,
        current_is_b: false,
        max_depth_bound: h_max.max(0.05),
    });
}

/// Manual stream brush for the SWE field (called from `player_inputs`): adds
/// `depth_add` (m) uniformly to every cell centre within `radius` (m) of `point`
/// on the live parity. Water enters at rest: momentum is untouched and newly
/// wetted dry cells stay at zero discharge. Also raises the conservative CFL speed
/// estimate so a deep manual pour triggers the substep scaling (no GPU readback).
pub fn add_water(
    client: &Client,
    swe_gpu: &mut SweGpu,
    point: Vec2,
    radius: f32,
    depth_add: f32,
) {
    let Some(grid) = swe_gpu.grid.as_mut() else {
        return;
    };
    if !point.is_finite()
        || !radius.is_finite()
        || !depth_add.is_finite()
        || radius <= 0.0
        || depth_add <= 0.0
    {
        return;
    }
    let current = if grid.current_is_b {
        &grid.b
    } else {
        &grid.a
    };
    physics::launch_swe_add_water(
        client,
        current,
        grid.nx,
        grid.ny,
        grid.dx,
        point.x,
        point.y,
        radius,
        depth_add,
        H_DRY,
    );
    grid.max_depth_bound += depth_add;
    let speed = (3.0_f32 * (physics::GRAVITY * grid.max_depth_bound).sqrt()).max(1.0);
    if speed > grid.speed_estimate {
        grid.speed_estimate = speed;
    }
}

/// `FixedUpdate` SWE step: explicit substepped finite-volume update, optional soil
/// absorption (same rate/availability law and soil snapshot/deposit buffers as SPH), then
/// publish the surface texels for the renderer. No CPU readbacks. Runs on the same fixed
/// tick as the rest of the simulation; the substep count is derived from the configurable
/// max CFL (`swe.max_cfl`, hard-capped by `swe.max_substeps`).
pub fn run_swe(
    params: Res<parameters::GeneralParameters>,
    gpu_context: Res<gpu::GpuContext>,
    world: Res<domain::WorldConfig>,
    mut swe_gpu: ResMut<SweGpu>,
    mut soil_gpu: ResMut<crate::diffusion::SoilGpu>,
    mut field_vis_gpu: ResMut<gpu::FieldVisGpuData>,
    mut warmup: Local<u32>,
) {
    if !params.water.is_active || !params.water.swe.enabled {
        return;
    }
    // Don't flood the queue while the renderer is still configuring its surfaces (same
    // grace window as `run_water`).
    if *warmup < 120 {
        *warmup += 1;
        return;
    }
    let Some(grid) = swe_gpu.grid.as_mut() else {
        return;
    };
    let client = &gpu_context.client;
    let wp = &params.water;
    let dt_tick = 1.0 / parameters::PHYSICS_TICKS_PER_SEC;
    let n_sub = physics::substeps_for_cfl(
        dt_tick,
        grid.dx,
        grid.speed_estimate,
        wp.swe.max_cfl,
        wp.swe.max_substeps,
    );
    let dt = dt_tick / n_sub as f32;

    for _ in 0..n_sub {
        let (src, dst) = if grid.current_is_b {
            (grid.b.clone(), grid.a.clone())
        } else {
            (grid.a.clone(), grid.b.clone())
        };
        physics::launch_swe_step(
            client,
            &src,
            &dst,
            &grid.bed,
            grid.nx,
            grid.ny,
            grid.dx,
            dt,
            physics::GRAVITY,
            wp.swe.manning,
            H_DRY,
            false,
        );
        grid.current_is_b = !grid.current_is_b;
    }

    let current = if grid.current_is_b { &grid.b } else { &grid.a };

    // Soil absorption: once per physics tick (not per substep), so the exponential
    // wetting rate does not depend on the auto-scaled substep count. Every wet SWE cell
    // is in contact with the bed; the fraction reads the uploaded soil INPUT snapshot
    // and atomically deposits the removed water volume into the diffused OUTPUT buffer
    // (shared with SPH absorption; `finalize_soil` reads both back in one sync).
    if wp.absorption.enabled && gpu_context.supports_f32_atomics {
        let ground = &params.ground;
        if let Some(bufs) = soil_gpu.buffers.as_mut() {
            if bufs.prepared
                && bufs.size_x == bufs.size_y
                && ground.soil_depth > 0.0
                && ground.soil_porosity > 0.0
            {
                physics::launch_swe_absorb(
                    client,
                    current,
                    &bufs.input,
                    &bufs.output,
                    grid.nx,
                    grid.ny,
                    grid.dx,
                    bufs.size_x,
                    bufs.h,
                    ground.soil_depth,
                    ground.soil_porosity,
                    world.size_f32(),
                    wp.absorption.rate,
                    wp.absorption.curve,
                    1.0 / parameters::PHYSICS_TICKS_PER_SEC as f32,
                    H_DRY,
                );
            }
        }
    }

    physics::launch_swe_to_texels(
        client,
        current,
        &grid.bed,
        &grid.texels,
        grid.nx,
        grid.ny,
        RENDER_MIN_DEPTH,
    );
    let (buf, off) = gpu_buffer_of(client, &grid.texels);
    field_vis_gpu.swe_surface.buffer = Some(buf);
    field_vis_gpu.swe_surface.offset = off;
    field_vis_gpu.swe_surface.width = grid.nx as u32;
    field_vis_gpu.swe_surface.height = grid.ny as u32;
}

fn update_swe_surface_uniform(
    params: Res<parameters::GeneralParameters>,
    assets: Res<SweRenderAssets>,
    mut materials: ResMut<Assets<WaterSurfaceMaterial>>,
) {
    let Some(mut material) = materials.get_mut(&assets.material) else {
        return;
    };
    crate::water::render::sync_surface_uniform(&mut material.uniform, &params.water, 0.0);
}

fn update_swe_visibility(
    params: Res<parameters::GeneralParameters>,
    mut query: Query<&mut Visibility, With<SweSurfacePlane>>,
) {
    let want = params.water.is_active && params.water.swe.enabled && params.water.swe.preview;
    let target = if want { Visibility::Visible } else { Visibility::Hidden };
    for mut visibility in &mut query {
        if *visibility != target {
            *visibility = target;
        }
    }
}

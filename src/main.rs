use bevy::camera;
use bevy::dev_tools::fps_overlay::{FpsOverlayConfig, FpsOverlayPlugin, FrameTimeGraphConfig};
use bevy::light;
use bevy::pbr;
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use bevy_prng::WyRand;
use bevy_rand::prelude::*;
use std::f32::consts::PI;

use bevy_egui::{
    EguiPlugin, EguiPrimaryContextPass,
    input::{egui_wants_any_keyboard_input, egui_wants_any_pointer_input},
};

use crate::camera_controller::*;
use crate::grass::{GrassAssets, create_grass_material, create_grass_mesh};
use crate::terrain::*;

mod camera_controller;
mod color_map;
mod config;
mod diffusion;
mod domain;
mod grass;
mod gpu;
mod hud;
mod organism;
mod parameters;
mod player_inputs;
mod terrain;
#[cfg(test)]
mod test_util;
mod water;


/// Caps the fixed-timestep catch-up: bevy's default `max_delta` (250 ms = 15 fixed
/// ticks) lets an over-budget sim fall into the FixedUpdate death spiral — if the tick
/// cost exceeds the 60 Hz budget (e.g. water at the full `max_particles` buffer:
/// 17.9 ms/tick vs 16.67 ms), any slow frame seeds a backlog, each frame then runs
/// 15 ticks (268 ms + render), and the frame rate locks at ~3 fps forever. The cap
/// (100 ms = 6 ticks) does NOT change the physics step (dt stays fixed; fixed-step
/// consistency holds), it only bounds how much backlog can run per frame: the sim goes
/// into controlled slow-motion under overload instead of freezing, and recovers when
/// the load drops. See bevy_time's `Virtual::max_delta` docs (the death-spiral section).
pub fn cap_fixed_catchup(mut time: ResMut<Time<bevy::time::Virtual>>) {
    time.set_max_delta(std::time::Duration::from_millis(100));
}

fn main() {
    let config::AppConfig { startup, runtime } =
        config::AppConfig::load_or_default(config::CONFIG_PATH);
    App::new()
        .insert_resource(GlobalAmbientLight::NONE)
        .add_plugins(DefaultPlugins)
        .insert_resource(startup)
        .add_plugins(water::WaterPlugin)
        .add_plugins(EguiPlugin::default())
        .add_plugins(CameraControllerPlugin)
        .add_plugins(EntropyPlugin::<WyRand>::default())
        .add_plugins(FpsOverlayPlugin {
            config: FpsOverlayConfig {
                text_config: TextFont {
                    font_size: FontSize::Px(24.0),
                    ..Default::default()
                },
                // We can also set the refresh interval for the FPS counter
                refresh_interval: core::time::Duration::from_millis(100),
                enabled: true,
                frame_time_graph_config: FrameTimeGraphConfig {
                    enabled: true,
                    // The minimum acceptable fps
                    min_fps: 15.0,
                    // The target fps
                    target_fps: 60.0,
                },
                ..Default::default()
            },
        })
        .insert_resource(grass::GrassAssets::default())
        .add_plugins(MaterialPlugin::<grass::GrassMaterial>::default())
        .add_plugins(MaterialPlugin::<TerrainMaterial>::default())

        .insert_resource(Time::<Fixed>::from_hz(
            parameters::PHYSICS_TICKS_PER_SEC as f64,
        ))
        .insert_resource(terrain::FieldVisState::default())
        .insert_resource(gpu::FieldVisGpuData::default())
        .insert_resource(diffusion::SoilGpu::default())
        .insert_resource(runtime)
        .insert_resource(terrain::TerrainAssets::default())
        .insert_resource(player_inputs::PickingMode::default())
        .add_systems(EguiPrimaryContextPass, parameters::parameter_ui_system)
        .add_systems(Startup, setup)
        .add_systems(Startup, (gpu::setup_gpu_context, terrain::setup_terrain).chain())
        .add_systems(Update, day_night_cycle)
        .add_systems(
            Update,
            player_inputs::picking_system.run_if(
                not(egui_wants_any_keyboard_input).and_then(not(egui_wants_any_pointer_input)),
            ),
        )
        .add_systems(
            Update,
            (
                player_inputs::water_stream_system,
                player_inputs::swe_stream_system,
            )
                .run_if(
                    not(egui_wants_any_keyboard_input)
                        .and_then(not(egui_wants_any_pointer_input)),
                ),
        )
        .add_systems(Update, player_inputs::vis_fields_system)
        .add_systems(Update, terrain::field_vis_refresh_system)
        .add_systems(Update, terrain::soil_visual_refresh_system)
        .add_systems(Update, hud::hud_system)
        .add_systems(Startup, cap_fixed_catchup)
        .add_systems(Update, player_inputs::general_actions_system)
        // One ordered soil/water tick:
        //   CPU soil + organism edits -> upload/diffuse to GPU output -> SWE tick +
        //   absorption, SPH tick + absorption + survivor compaction (atomic deposits
        //   into the same output) -> one readback of soil + survivor count -> publish
        //   particle/surface streams.
        // Organisms run first so their uptake is part of the snapshot and so they see
        // the previous tick's soil output (the existing one-tick CPU-authoritative lag).
        .add_systems(
            FixedUpdate,
            (
                organism::update_organisms_system,
                organism::propagate_organisms_system,
                diffusion::prepare_soil,
                water::swe::run_swe,
                water::sph::run_water,
                diffusion::finalize_soil,
                water::sph::publish_water,
            )
                .chain(),
        )

        .run();
}

/// set scene
fn setup(
    mut commands: Commands,
    world: Res<domain::WorldConfig>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut ext_materials: ResMut<Assets<grass::GrassMaterial>>,
    mut grass_assets: ResMut<grass::GrassAssets>,
    mut scattering_mediums: ResMut<Assets<light::atmosphere::ScatteringMedium>>,
) {
    grass_assets.mesh = meshes.add(create_grass_mesh(4, 0.15));
    grass_assets.material = ext_materials.add(create_grass_material());

    // point light
    commands.spawn((
        PointLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(world.center().x, 2.0, world.center().y),
    ));

    // sun
    commands.spawn((
        DirectionalLight {
            illuminance: light_consts::lux::RAW_SUNLIGHT,
            shadow_maps_enabled: true,
            ..default()
        },
        light::VolumetricLight,
        Transform {
            translation: Vec3::new(0.0, 0.0, 0.0),
            rotation: Quat::from_rotation_x(-PI / 4.),
            ..default()
        },
        light::CascadeShadowConfigBuilder { ..default() }.build(),
    ));

    // atmosphere
    commands.spawn(light::Atmosphere::earth(
        scattering_mediums.add(light::atmosphere::ScatteringMedium::default()),
    ));

    // camera
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(world.center().x, 4.5, world.center().y)
            .looking_at(Vec3::ZERO, Vec3::Y),
        CameraController::default(),
        Msaa::Off,
        // Water refraction reads the opaque scene's depth prepass and the screen-space
        // transmission texture (opaque color copied before the Transmissive3d pass).
        bevy::core_pipeline::prepass::DepthPrepass,
        pbr::ScreenSpaceTransmission::default(),
        pbr::ScreenSpaceAmbientOcclusion {
            quality_level: pbr::ScreenSpaceAmbientOcclusionQualityLevel::Low,
            radius: 0.5 * 1.457,
            constant_object_thickness: 4.0,
        },
        // Can be adjusted to change the scene scale and rendering quality
        pbr::AtmosphereSettings::default(),
        // The directional light illuminance used in this scene
        // (the one recommended for use with this feature) is
        // quite bright, so raising the exposure compensation helps
        // bring the scene to a nicer brightness range.
        camera::Exposure { ev100: 13.0 },
        bevy::core_pipeline::tonemapping::Tonemapping::Linear,
        // Bloom gives the sun a much more natural look.
        Bloom::NATURAL,
        // Enables the atmosphere to drive reflections and ambient lighting (IBL) for this view
        light::AtmosphereEnvironmentMapLight::default(),
        light::VolumetricFog {
            ambient_intensity: 0.0,
            ..default()
        },
    ));

    // spawn the fog volume
    /*   commands.spawn((
        light::FogVolume::default(),
        Transform::from_scale(Vec3::new(10.0, 1.0, 10.0)).with_translation(Vec3::Y * 0.5),
    ));*/

    // game speed indicator
    commands.spawn((
        Text::new("game speed: 0.0"),
        TextLayout::justify(Justify::Right),
        Node {
            position_type: PositionType::Relative,
            bottom: px(5),
            left: px(5),
            align_self: AlignSelf::End,
            ..default()
        },
        hud::GameSpeedLabel::default(),
    ));
}

fn day_night_cycle(
    mut suns: Query<&mut Transform, With<DirectionalLight>>,
    time: Res<Time>,
    params: Res<parameters::GeneralParameters>,
) {
    if params.sun.is_moving {
        suns.iter_mut().for_each(|mut tf| {
            tf.rotate_x(-time.delta_secs() * 2.0 * PI / params.sun.day_duration)
        });
    }
}



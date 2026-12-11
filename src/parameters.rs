use bevy::prelude::*;
use bevy_egui::egui::Align2;
use bevy_egui::{EguiContexts, egui};
use egui_probe::{EguiProbe, Probe};

use crate::grass;

#[derive(EguiProbe, Clone)]
pub struct GameSpeedParameters {
    /// FPS below which the virtual speed is halved (auto-throttle).
    #[egui_probe(range = 1.0..=240.0 by 1.0)]
    pub auto_slow_fps: f32,
    /// Lower bound of the ArrowUp/ArrowDown speed multiplier.
    #[egui_probe(range = 0.03125..=8.0 by 0.0625)]
    pub min_speed: f32,
    /// Upper bound of the ArrowUp/ArrowDown speed multiplier.
    #[egui_probe(range = 1.0..=1024.0 by 8.0)]
    pub max_speed: f32,
}

pub const PHYSICS_TICKS_PER_SEC: f32 = 60.0;

impl Default for GameSpeedParameters {
    fn default() -> Self {
        GameSpeedParameters {
            auto_slow_fps: 15.0,
            min_speed: 0.125,
            max_speed: 64.0,
        }
    }
}

#[derive(EguiProbe, Clone)]
pub struct SunParameters {
    /// Seconds of real time per simulated day (only used when `is_moving`).
    #[egui_probe(range = 1.0..=86400.0 by 10.0)]
    pub day_duration: f32,
    pub is_moving: bool,
}

impl Default for SunParameters {
    fn default() -> Self {
        SunParameters {
            day_duration: 120.0,
            is_moving: false,
        }
    }
}

#[derive(EguiProbe, Clone, Copy)]
pub enum BoundaryCondition {
    Dirichlet(f32),
    Closed,
}

#[derive(EguiProbe, Clone)]
pub struct DiffusionParameters {
    #[egui_probe(range = 0.0..=2.0 by 0.001)]
    pub diffusivity: f32,
    pub bc: BoundaryCondition,
    pub is_active: bool,
}

#[derive(EguiProbe, Clone)]
pub struct GroundParameters {
    pub soil_water: DiffusionParameters,
}

impl Default for GroundParameters {
    fn default() -> Self {
        GroundParameters {
            soil_water: DiffusionParameters {
                diffusivity: 0.01,
                bc: BoundaryCondition::Dirichlet(0.5),
                is_active: true,
            },
        }
    }
}

#[derive(EguiProbe, Clone)]
pub struct WaterParameters {
    pub is_active: bool,
    /// Inner integration steps per physics tick (constant, keeps the fixed timestep).
    #[egui_probe(range = 1..=16 by 1)]
    pub substeps: u32,
    /// Initial particle spacing (smaller = more particles).
    #[egui_probe(range = 0.1..=0.5 by 0.01)]
    pub particle_spacing: f32,
    /// Initial water block extents (x, y, z) placed at the world center.
    pub blob_size: [f32; 3],
    /// Particle count per splat cell that maps to full color in the F5 overlay.
    ///
    /// The field-vis LUT (Incandescent in `color_map.rs`) is inverted: 0 = white,
    /// 1 = deep red. Seeded particles pack up to ~4 per 0.25 m splat cell, so the
    /// scale must be that magnitude for the blob to use the colored part of the LUT.
    #[egui_probe(range = 0.5..=16.0 by 0.1)]
    pub debug_count_scale: f32,
    /// Tangential damping on terrain contact (smooth the dambreak settling).
    #[egui_probe(range = 0.0..=20.0 by 0.1)]
    pub terrain_friction: f32,
    /// SPH: rest density ρ0 (kg/m³).
    #[egui_probe(range = 100.0..=2000.0 by 10.0)]
    pub fluid_density: f32,
    /// SPH: reference sound speed c0 (m/s); the Tait exponent gamma is implied by
    /// `p = B((rho/rho0)^gamma - 1)` with `B = rho0 c0^2 / gamma`.
    /// Calibrated with the analytic battery: c0 = 40 (c0 = 20 amplifies the drop-slam
    /// of the initial blob into an eruption on rugged terrain).
    #[egui_probe(range = 5.0..=200.0 by 1.0)]
    pub sound_speed: f32,
    /// SPH: velocity smoothing used inside the half-step integrator (stabilizes the
    /// slosh; 0 = plain WCSPH). Test-validated value 0.2.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub xsph: f32,
    /// SPH: Akinci-style pair cohesion strength (0 = off). Surface-tension-like: holds
    /// thin sheets together and beads the pour — the bulk cancels by symmetry (only
    /// free surfaces and films see the imbalance), so it does NOT change the pressure
    /// balance but stops a 1-2 layer film from spreading into an inert granular skin.
    #[egui_probe(range = 0.0..=0.1 by 0.001)]
    pub cohesion_strength: f32,
    /// SPH: curvature-normalized surface tension (0 = off). The per-cell heightfield
    /// curvature (air interface) pulls the surface skin toward the curvature center —
    /// ZERO on flat surfaces (a flat pool's kappa is exactly 0), which is the property
    /// pair cohesion lacks and the reason strong cohesion makes flat pools breathe.
    /// Tension is the leveller/bead-holder; cohesion is the film-holder. F4-tunable.
    #[egui_probe(range = 0.0..=4.0 by 0.01)]
    pub tension_strength: f32,
    /// SPH: curvature gate for the pair cohesion (1/m; 0 = off). Cohesion pairs engage
    /// only when EITHER particle sits in a surface cell whose heightfield kappa exceeds
    /// this threshold — the film rim/beads get the strong contraction, the flat interior
    /// is left alone (the fix for the strong-cohesion breathing, an in-plane interior
    /// creep that vertical kappa-tension cannot damp; see `film_pooling_diagnostic`).
    #[egui_probe(range = 0.0..=16.0 by 0.05)]
    pub cohesion_curvature_gate: f32,
    /// SPH: delta-SPH density diffusion coefficient (0 = off). Test-validated 0.0.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub diffusion: f32,
    /// SPH: Tait exponent gamma.
    #[egui_probe(range = 1.0..=12.0 by 0.1)]
    pub gamma: f32,
    /// SPH: Monaghan artificial viscosity coefficient alpha.
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub viscosity_alpha: f32,
    /// SPH: density clamp (`rho >= stiffness_clamp * rho0`) to limit negative pressure.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub stiffness_clamp: f32,
    /// SPH: smoothing length as a multiple of the particle spacing (`h = ratio * spacing`).
    #[egui_probe(range = 1.0..=3.0 by 0.01)]
    pub smoothing_ratio: f32,
    /// Grid extent in y used for the neighbor cells (particles above this are clamped
    /// into the top grid layer; the grid spans `max_particle_height + 2h`).
    #[egui_probe(range = 2.0..=64.0 by 0.5)]
    pub max_particle_height: f32,
    /// Total SPH particle budget: the initial blob plus every particle added with the
    /// stream brush (picking mode `3`, hold right mouse). All per-particle GPU buffers
    /// are allocated at this capacity at startup; the stream is clamped at it.
    #[egui_probe(range = 1024..=65536 by 1024)]
    pub max_particles: usize,
    /// Stream brush: particles emitted per second while the right mouse button is held
    /// (the fractional remainder carries between frames).
    #[egui_probe(range = 0.0..=1024.0 by 8.0)]
    pub spawn_flow: f32,
    /// Stream brush: height (m) above the terrain raycast point at which new particles
    /// are born (constant offset, independent of the surface slope).
    #[egui_probe(range = 0.0..=5.0 by 0.05)]
    pub spawn_height_offset: f32,
    /// Stream brush: horizontal jitter radius (m) around the raycast point (random;
    /// keeps the pour from stacking streams of particles on exactly one lattice point).
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub spawn_radius: f32,
    /// Phase 3 rendering: water depth (m) at which the surface color saturates to "deep".
    #[egui_probe(range = 0.5..=10.0 by 0.1)]
    pub surface_depth_scale: f32,
    /// Phase 3 rendering: water depth (m) over which the surface alpha fades in at the
    /// shoreline (0 = hard edge; keep small, the ramp keeps the boundary soft).
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub surface_edge_band: f32,
    /// Phase 3 rendering: alpha of a thin (1-2 layer) water film — the minimum a settled
    /// pool renders at, so shallow pools stay visible instead of fading out.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub surface_base_alpha: f32,
    /// Phase 3 rendering: alpha of the deepest water (saturated at `surface_depth_scale`).
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub surface_deep_alpha: f32,
    /// Phase 3 rendering: per-tick temporal blend of the surface stream (0 = none; 0.5 =
    /// the atomic-max cell jumps average out over ~2-3 ticks, killing the shimmer).
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub surface_smooth: f32,
    /// Phase 3 effects: fresnel sky-tint strength (0 = off; blend toward the sky
    /// reflection tint at grazing angles — "calm realistic", 0.22 default: strong
    /// enough to read as a sheen, not a white wash).
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub surface_fresnel: f32,
    /// Phase 3 effects: sun-glint strength (Blinn-Phong specular on the shaded normal).
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub surface_specular: f32,
    /// Phase 3 effects: specular exponent (higher = tighter, brighter glint).
    #[egui_probe(range = 1.0..=512.0 by 1.0)]
    pub surface_spec_power: f32,
    /// Phase 3 effects: ripple slope amplitude (normal-only perturbation — the geometry
    /// stays on the sim surface; thin films stay flat via the depth gate).
    #[egui_probe(range = 0.0..=1.0 by 0.005)]
    pub surface_wave_amplitude: f32,
    /// Phase 3 effects: ripple wavelength (m).
    #[egui_probe(range = 0.1..=20.0 by 0.1)]
    pub surface_wave_size: f32,
    /// Phase 3 effects: ripple phase speed (m/s; slow drift for calm water).
    #[egui_probe(range = 0.0..=10.0 by 0.05)]
    pub surface_wave_speed: f32,
    /// Phase 3 effects: rim-foam strength (0 = off).
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub surface_foam: f32,
    /// Phase 3 effects: rim-foam depth band (m; foam spans depth [0, band]).
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub surface_foam_band: f32,
    /// Phase 4: render the SPH particles themselves (billboard sprites; debugging + spray).
    pub particle_vis: bool,
    /// World diameter of the particle sprites (m; spacing is 0.25, so 0.3 slightly overlaps).
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub particle_size: f32,
    /// Alpha of the particle sprites (1.0 = solid; lower = glassy spray).
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub particle_alpha: f32,
}

impl Default for WaterParameters {
    fn default() -> Self {
        WaterParameters {
            is_active: true,
            substeps: 4,
            particle_spacing: 0.20,
            blob_size: [8.0, 2.0, 8.0],
            debug_count_scale: 2.0,
            terrain_friction: 3.0,
            fluid_density: 1000.0,
            sound_speed: 40.0,
            gamma: 7.0,
            viscosity_alpha: 0.3,
            xsph: 0.2,
            cohesion_strength: 0.02,
            tension_strength: 0.5,
            cohesion_curvature_gate: 1.0,
            diffusion: 0.0,
            stiffness_clamp: 0.1,
            smoothing_ratio: 1.3,
            max_particle_height: 8.0,
            max_particles: 32768,
            spawn_flow: 64.0,
            spawn_height_offset: 1.0,
            spawn_radius: 0.2,
            surface_depth_scale: 4.0,
            surface_edge_band: 0.1,
            surface_base_alpha: 0.30,
            surface_deep_alpha: 0.85,
            surface_smooth: 0.5,
            surface_fresnel: 0.22,
            surface_specular: 0.6,
            surface_spec_power: 96.0,
            surface_wave_amplitude: 0.05,
            surface_wave_size: 3.0,
            surface_wave_speed: 1.2,
            surface_foam: 0.75,
            surface_foam_band: 0.6,
            particle_vis: true,
            // Sprite diameter in units of the rest spacing: 1.2x at 0.25/0.3, kept at
            // the same ratio for the 0.20 m default (F4-tunable).
            particle_size: 0.24,
            particle_alpha: 0.9,
        }
    }
}

#[derive(Resource, EguiProbe, Clone, Default)]
pub struct GeneralParameters {
    pub game_speed: GameSpeedParameters,
    pub sun: SunParameters,
    pub grass: grass::GrassParameters,
    pub ground: GroundParameters,
    pub water: WaterParameters,
}

#[derive(Default)]
pub struct ParameterUiConfig {
    is_visible: bool,
    /// Staging buffer for the probe UI. While a field's text editor has focus (the
    /// user is typing), keystrokes land in `scratch` but are NOT copied into the live
    /// `GeneralParameters` resource, so half-typed values (a bare `1` while typing
    /// `1.5`, a transient `0.`) never reach the sim. On Enter / focus loss (or F4
    /// closing the panel) the whole scratch is committed at once. Dragging a value
    /// still applies live, because dragging never gives the text editor focus.
    scratch: Option<GeneralParameters>,
}

pub fn parameter_ui_system(
    mut contexts: EguiContexts,
    mut ui_config: Local<ParameterUiConfig>,
    key_input: Res<ButtonInput<KeyCode>>,
    mut general_params: ResMut<GeneralParameters>,
) -> Result {
    if key_input.just_pressed(KeyCode::F4) {
        ui_config.is_visible = !ui_config.is_visible;
        if ui_config.is_visible {
            // Re-seed the staging buffer from the live resource when (re)opening.
            ui_config.scratch = Some(general_params.clone());
        } else if let Some(scratch) = &ui_config.scratch {
            // Commit pending edits when the panel is closed with F4.
            *general_params = scratch.clone();
        }
    }

    if ui_config.is_visible {
        let ctx = contexts.ctx_mut()?;
        let scratch = ui_config.scratch.get_or_insert_with(|| general_params.clone());

        egui::Window::new("Parameters")
            .default_open(true)
            .auto_sized()
            //.max_size([300.0, 200.0])
            .anchor(Align2::RIGHT_TOP, egui::vec2(5.0, 5.0))
            .vscroll(true)
            .show(ctx, |ui| {
                Probe::new(&mut *scratch).show(ui);
            });

        // Deferred commit: apply the staging buffer only when no field text editor
        // has focus (i.e. the user finished typing, either with Enter or by clicking
        // away). See `scratch` above for the rationale.
        if !ctx.text_edit_focused() {
            *general_params = scratch.clone();
        }
    }

    Ok(())
}

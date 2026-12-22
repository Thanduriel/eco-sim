use bevy::prelude::*;
use bevy_egui::egui::Align2;
use bevy_egui::{EguiContexts, egui};
use egui_probe::{EguiProbe, Probe};
use serde::{Deserialize, Serialize};

use crate::grass;

#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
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

#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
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

#[derive(EguiProbe, Clone, Copy, Serialize, Deserialize)]
pub enum BoundaryCondition {
    Dirichlet(f32),
    Closed,
}

#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DiffusionParameters {
    #[egui_probe(range = 0.0..=2.0 by 0.001)]
    pub diffusivity: f32,
    pub bc: BoundaryCondition,
    pub is_active: bool,
}

impl Default for DiffusionParameters {
    fn default() -> Self {
        Self {
            diffusivity: 0.01,
            bc: BoundaryCondition::Dirichlet(0.5),
            is_active: true,
        }
    }
}

/// PBR render tunables for moist soil on the terrain material. Wet soil darkens (water
/// filling pores reduces internal scattering), shifts slightly warm, loses roughness
/// (surface films), gains a clearcoat water-film specular layer, flattens its micro
/// normal detail, and forms glossy slope-gated puddles near saturation.
#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SoilVisualParameters {
    /// Overall strength of the wet-soil effect (0 = dry terrain appearance).
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub strength: f32,
    /// Soil saturation (0..1) mapped to the dry look.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub dry_ref: f32,
    /// Soil saturation (0..1) mapped to the fully wet look.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub wet_ref: f32,
    /// Exponent of the saturation -> wetness curve (1 = linear).
    #[egui_probe(range = 0.25..=4.0 by 0.05)]
    pub curve: f32,
    /// Maximum albedo darkening at full wetness (0.55 = albedo drops to 45%).
    #[egui_probe(range = 0.0..=0.9 by 0.01)]
    pub darkening: f32,
    /// Warm/brown shift at full wetness (0 = neutral darkening).
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub tint_amount: f32,
    /// Perceptual roughness target at full wetness.
    #[egui_probe(range = 0.03..=1.0 by 0.01)]
    pub wet_roughness: f32,
    /// Procedural micro-noise variation of roughness/wetness.
    #[egui_probe(range = 0.0..=0.5 by 0.01)]
    pub roughness_noise: f32,
    /// Clearcoat (water film) strength at full wetness.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub clearcoat: f32,
    /// Clearcoat perceptual roughness for the damp film.
    #[egui_probe(range = 0.02..=0.6 by 0.01)]
    pub clearcoat_roughness: f32,
    /// Saturation threshold above which standing-water puddles form.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub puddle_threshold: f32,
    /// Softness of the puddle threshold transition in saturation units.
    #[egui_probe(range = 0.005..=0.5 by 0.005)]
    pub puddle_softness: f32,
    /// Procedural noise added to the puddle threshold (breaks up the isoline).
    #[egui_probe(range = 0.0..=0.5 by 0.01)]
    pub puddle_noise: f32,
    /// Maximum terrain slope `1 - normal.y` for puddles (0 = flat ground only).
    #[egui_probe(range = 0.005..=1.0 by 0.005)]
    pub puddle_max_slope: f32,
    /// Perceptual roughness of standing-water puddles (glossy).
    #[egui_probe(range = 0.02..=0.5 by 0.01)]
    pub puddle_roughness: f32,
    /// How strongly wetness flattens the normal-map detail toward the geometric normal.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub normal_flatten: f32,
    /// Procedural noise spatial frequency (cycles per metre).
    #[egui_probe(range = 0.05..=20.0 by 0.05)]
    pub noise_scale: f32,
    /// Strength of procedural micro-variation in wetness/roughness.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub noise_amount: f32,
}

impl Default for SoilVisualParameters {
    fn default() -> Self {
        Self {
            strength: 1.0,
            dry_ref: 0.15,
            wet_ref: 0.95,
            curve: 1.0,
            darkening: 0.55,
            tint_amount: 0.35,
            wet_roughness: 0.55,
            roughness_noise: 0.12,
            clearcoat: 0.20,
            clearcoat_roughness: 0.35,
            puddle_threshold: 0.82,
            puddle_softness: 0.06,
            puddle_noise: 0.06,
            puddle_max_slope: 0.18,
            puddle_roughness: 0.18,
            normal_flatten: 0.50,
            noise_scale: 1.5,
            noise_amount: 0.45,
        }
    }
}

#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GroundParameters {
    pub soil_water: DiffusionParameters,
    /// Effective depth (m) of the soil water reservoir represented by each 2D column.
    /// The soil-moisture field stores saturation in [0, 1]; one unit of saturation over
    /// one cell is `cell_area * soil_depth * soil_porosity` cubic metres of water.
    #[egui_probe(range = 0.1..=20.0 by 0.1)]
    pub soil_depth: f32,
    /// Soil porosity (m³ water / m³ soil at saturation); must be > 0.
    #[egui_probe(range = 0.05..=0.8 by 0.01)]
    pub soil_porosity: f32,
    /// Wet-soil PBR appearance tunables (F4).
    #[egui_probe(name = "Soil Visual")]
    pub visual: SoilVisualParameters,
}

impl Default for GroundParameters {
    fn default() -> Self {
        GroundParameters {
            soil_water: DiffusionParameters::default(),
            soil_depth: 2.0,
            soil_porosity: 0.4,
            visual: SoilVisualParameters::default(),
        }
    }
}

#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WaterSimulationParameters {
    /// Inner integration steps per physics tick (constant, keeps the fixed timestep).
    #[egui_probe(range = 1..=16 by 1)]
    pub substeps: u32,
    /// Initial particle spacing (smaller = more particles).
    #[egui_probe(range = 0.1..=0.5 by 0.01)]
    pub particle_spacing: f32,
    /// Tangential damping on terrain contact (smooth the dambreak settling).
    #[egui_probe(range = 0.0..=20.0 by 0.1)]
    pub terrain_friction: f32,
}

impl Default for WaterSimulationParameters {
    fn default() -> Self {
        Self {
            substeps: 4,
            particle_spacing: 0.20,
            terrain_friction: 3.0,
        }
    }
}

#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WaterSphParameters {
    /// SPH: rest density ρ0 (kg/m³).
    #[egui_probe(range = 100.0..=2000.0 by 10.0)]
    pub fluid_density: f32,
    /// SPH: reference sound speed c0 (m/s); the Tait exponent gamma is implied by
    /// `p = B((rho/rho0)^gamma - 1)` with `B = rho0 c0^2 / gamma`.
    /// Calibrated with the analytic battery: c0 = 40 (c0 = 20 amplifies the drop-slam
    /// of the initial blob into an eruption on rugged terrain).
    #[egui_probe(range = 5.0..=200.0 by 1.0)]
    pub sound_speed: f32,
    /// SPH: Tait exponent gamma.
    #[egui_probe(range = 1.0..=12.0 by 0.1)]
    pub gamma: f32,
    /// SPH: Monaghan artificial viscosity coefficient alpha.
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub viscosity_alpha: f32,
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
    /// SPH: density clamp (`rho >= stiffness_clamp * rho0`) to limit negative pressure.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub stiffness_clamp: f32,
    /// SPH: smoothing length as a multiple of the particle spacing (`h = ratio * spacing`).
    #[egui_probe(range = 1.0..=3.0 by 0.01)]
    pub smoothing_ratio: f32,
}

impl Default for WaterSphParameters {
    fn default() -> Self {
        Self {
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
        }
    }
}

#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WaterAbsorptionParameters {
    /// Absorb water from both the SPH particles and the shallow-water (SWE) field into
    /// the soil-moisture field.
    pub enabled: bool,
    /// Absorption rate (1/s) at full dry-soil availability. SPH uses it as the per-tick
    /// absorption probability `1 - exp(-rate * availability / 60)` for particles in
    /// ground contact; SWE removes the fraction
    /// `1 - exp(-rate * availability / 60)` of each wet cell's depth per tick.
    /// `availability = clamp(1 - saturation, 0, 1)^curve` is sampled from the
    /// start-of-tick soil snapshot in both cases.
    #[egui_probe(range = 0.0..=10.0 by 0.01)]
    pub rate: f32,
    /// Exponent of the dry-soil availability curve (1 = linear in saturation deficit).
    #[egui_probe(range = 0.25..=4.0 by 0.05)]
    pub curve: f32,
    /// SPH-only ground-contact distance in particle spacings. A particle is in contact
    /// when its distance above the bilinear terrain is at most this many spacings.
    /// SWE water is depth-averaged on the bed, so all wet cells are in contact.
    #[egui_probe(range = 0.05..=2.0 by 0.05)]
    pub contact_band: f32,
}

impl Default for WaterAbsorptionParameters {
    fn default() -> Self {
        Self {
            enabled: true,
            rate: 0.5,
            curve: 1.0,
            contact_band: 0.5,
        }
    }
}

#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WaterSpawnParameters {
    /// Stream brush: particles emitted per second while the right mouse button is held
    /// (the fractional remainder carries between frames).
    #[egui_probe(range = 0.0..=1024.0 by 8.0)]
    pub flow: f32,
    /// Stream brush: height (m) above the terrain raycast point at which new particles
    /// are born (constant offset, independent of the surface slope).
    #[egui_probe(range = 0.0..=5.0 by 0.05)]
    pub height_offset: f32,
    /// Stream brush: horizontal jitter radius (m) around the raycast point (random;
    /// keeps the pour from stacking streams of particles on exactly one lattice point).
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub radius: f32,
}

impl Default for WaterSpawnParameters {
    fn default() -> Self {
        Self {
            flow: 64.0,
            height_offset: 1.0,
            radius: 0.2,
        }
    }
}

#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WaterSurfaceParameters {
    /// Water depth (m) at which the surface color saturates to "deep".
    #[egui_probe(range = 0.5..=10.0 by 0.1)]
    pub depth_scale: f32,
    /// Water depth (m) over which the surface alpha fades in at the shoreline (0 = hard
    /// edge; keep small, the ramp keeps the boundary soft).
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub edge_band: f32,
    /// Alpha of a thin (1-2 layer) water film — the minimum a settled pool renders at,
    /// so shallow pools stay visible instead of fading out.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub base_alpha: f32,
    /// Alpha of the deepest water (saturated at `depth_scale`).
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub deep_alpha: f32,
    /// Per-tick temporal blend of the surface stream (0 = none; 0.5 = the atomic-max
    /// cell jumps average out over ~2-3 ticks, killing the shimmer).
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub smooth: f32,
    /// Fresnel reflection strength (0 = off; 1 = physical Schlick F0 = 0.02 for water).
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub fresnel: f32,
    /// Sun-glint strength (physical GGX specular on the shaded normal).
    #[egui_probe(range = 0.0..=4.0 by 0.01)]
    pub specular: f32,
    /// Specular tightness (higher = tighter, brighter sun glint; converted to a GGX
    /// roughness `sqrt(2 / (spec_power + 2))`).
    #[egui_probe(range = 1.0..=2048.0 by 1.0)]
    pub spec_power: f32,
    /// Large-swell slope amplitude (normal-only perturbation — the geometry stays on the
    /// sim surface; thin films stay flat via the depth gate).
    #[egui_probe(range = 0.0..=1.0 by 0.005)]
    pub wave_amplitude: f32,
    /// Large-swell wavelength (m).
    #[egui_probe(range = 0.1..=20.0 by 0.1)]
    pub wave_size: f32,
    /// Large-swell phase speed (m/s; slow drift for calm water).
    #[egui_probe(range = 0.0..=10.0 by 0.05)]
    pub wave_speed: f32,
    /// Shore/rim foam strength (0 = off).
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub foam: f32,
    /// Shore/rim foam depth band (m; foam spans depth [0, band]).
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub foam_band: f32,
    /// How strongly water absorbs light with depth (Beer-Lambert extinction; larger =
    /// clearer-to-murkier transition and stronger red absorption -> turquoise).
    #[egui_probe(range = 0.0..=5.0 by 0.01)]
    pub absorption: f32,
    /// Ambient/sky in-scattering strength of the water body (how milky/turquoise deep
    /// water reads instead of just darkened refraction).
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub scattering: f32,
    /// Screen-space refraction thickness scale (0 = no refraction; 0.3 = apparent
    /// thickness 0.3 * depth). Uses Snell's law against the detailed normal and falls
    /// back to the unrefracted scene at foreground / screen-edge hits.
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub refraction: f32,
    /// Procedural detail-normal slope strength (dual scrolling wave texture).
    #[egui_probe(range = 0.0..=1.0 by 0.005)]
    pub detail_strength: f32,
    /// World size (m) of one detail-texture tile.
    #[egui_probe(range = 0.25..=20.0 by 0.05)]
    pub detail_scale: f32,
    /// Detail-texture scroll speed (tiles/s for the primary drift).
    #[egui_probe(range = 0.0..=4.0 by 0.01)]
    pub detail_speed: f32,
    /// Animated caustic network strength projected onto the refracted bed.
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub caustics: f32,
    /// Flow-speed foam strength (SWE exports flow speed in the stream's w channel).
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub flow_foam: f32,
    /// Noise threshold/contrast for breaking up foam and caustic patterns.
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub foam_noise: f32,
    /// Vertical world-space feather (m) for the soft shoreline intersection against the
    /// terrain depth prepass. On the water side of the contact (clearance from 0 to
    /// -this distance) the water fades smoothly to zero presence, hiding the geometric
    /// contact line without extra resolution (0 = hard clip).
    #[egui_probe(range = 0.0..=0.5 by 0.005)]
    pub shore_softness: f32,
}

impl Default for WaterSurfaceParameters {
    fn default() -> Self {
        Self {
            depth_scale: 4.0,
            edge_band: 0.06,
            base_alpha: 0.18,
            deep_alpha: 0.80,
            smooth: 0.5,
            fresnel: 1.0,
            specular: 1.0,
            spec_power: 256.0,
            wave_amplitude: 0.035,
            wave_size: 3.0,
            wave_speed: 1.2,
            foam: 0.75,
            foam_band: 0.5,
            absorption: 0.8,
            scattering: 0.3,
            refraction: 0.6,
            detail_strength: 0.22,
            detail_scale: 2.5,
            detail_speed: 0.22,
            caustics: 0.45,
            flow_foam: 0.3,
            foam_noise: 0.55,
            shore_softness: 0.08,
        }
    }
}

#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WaterParticleParameters {
    /// Render the SPH particles themselves (billboard sprites; debugging + spray).
    pub enabled: bool,
    /// World diameter of the particle sprites (m; spacing is 0.25, so 0.3 slightly overlaps).
    #[egui_probe(range = 0.0..=2.0 by 0.01)]
    pub size: f32,
    /// Alpha of the particle sprites (1.0 = solid; lower = glassy spray).
    #[egui_probe(range = 0.0..=1.0 by 0.01)]
    pub alpha: f32,
}

impl Default for WaterParticleParameters {
    fn default() -> Self {
        Self {
            enabled: true,
            // Sprite diameter kept at the same ratio to the 0.20 m default spacing.
            size: 0.24,
            alpha: 0.9,
        }
    }
}

#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WaterDebugParameters {
    /// Particle count per splat cell that maps to full color in the F5 overlay.
    ///
    /// The field-vis LUT (Incandescent in `color_map.rs`) is inverted: 0 = white,
    /// 1 = deep red. Seeded particles pack up to ~4 per 0.25 m splat cell, so the
    /// scale must be that magnitude for the blob to use the colored part of the LUT.
    #[egui_probe(range = 0.5..=16.0 by 0.1)]
    pub count_scale: f32,
}

impl Default for WaterDebugParameters {
    fn default() -> Self {
        Self { count_scale: 2.0 }
    }
}

#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SweParameters {
    /// Run the finite-volume shallow-water solver (standalone preview for now).
    pub enabled: bool,
    /// Manning bed-friction coefficient n (s/m^(1/3)).
    #[egui_probe(range = 0.0..=0.5 by 0.001)]
    pub manning: f32,
    /// Maximum admissible CFL number `dt * max_speed / dx` for the explicit substeps.
    /// The substep count is derived from this and the cell size every tick.
    #[egui_probe(range = 0.05..=0.5 by 0.01)]
    pub max_cfl: f32,
    /// Hard cap on inner substeps per 60 Hz physics tick (overload safety net).
    #[egui_probe(range = 1..=64 by 1)]
    pub max_substeps: u32,
    /// Render the SWE surface plane (preview; the SPH water stays separate).
    pub preview: bool,
    /// SWE stream brush (key 4 + hold right mouse): depth (m) added per second to
    /// every cell whose centre lies inside the brush disc. The flow is volumetric
    /// (the cell count scales with resolution), analogous to the SPH particle brush.
    #[egui_probe(range = 0.0..=10.0 by 0.05)]
    pub spawn_rate: f32,
    /// SWE stream brush: disc radius (m) around the terrain raycast point.
    #[egui_probe(range = 0.05..=5.0 by 0.05)]
    pub spawn_radius: f32,
}

impl Default for SweParameters {
    fn default() -> Self {
        Self {
            enabled: true,
            manning: 0.03,
            max_cfl: 0.45,
            max_substeps: 64,
            preview: true,
            spawn_rate: 0.5,
            spawn_radius: 0.5,
        }
    }
}

#[derive(EguiProbe, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WaterParameters {
    pub is_active: bool,
    #[egui_probe(name = "Simulation")]
    pub simulation: WaterSimulationParameters,
    #[egui_probe(name = "SPH")]
    pub sph: WaterSphParameters,
    #[egui_probe(name = "Shallow Water")]
    pub swe: SweParameters,
    #[egui_probe(name = "Absorption")]
    pub absorption: WaterAbsorptionParameters,
    #[egui_probe(name = "Spawning")]
    pub spawn: WaterSpawnParameters,
    #[egui_probe(name = "Surface Rendering")]
    pub surface: WaterSurfaceParameters,
    #[egui_probe(name = "Particle Rendering")]
    pub particles: WaterParticleParameters,
    #[egui_probe(name = "Debug")]
    pub debug: WaterDebugParameters,
}

impl Default for WaterParameters {
    fn default() -> Self {
        Self {
            is_active: true,
            simulation: WaterSimulationParameters::default(),
            sph: WaterSphParameters::default(),
            swe: SweParameters::default(),
            absorption: WaterAbsorptionParameters::default(),
            spawn: WaterSpawnParameters::default(),
            surface: WaterSurfaceParameters::default(),
            particles: WaterParticleParameters::default(),
            debug: WaterDebugParameters::default(),
        }
    }
}

#[derive(Resource, EguiProbe, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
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

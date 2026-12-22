//! Water simulation and rendering, split by water model:
//! - [`sph`]: the SPH numerical core (kernels, uniform-grid neighbor search,
//!   `setup_water`/`run_water`), its surface plane and particle sprites, and the analytic
//!   + GPU test battery.
//! - [`swe`]: the finite-volume shallow-water solver (kernels, test battery, Bevy wiring
//!   for the SWE grid + preview surface).
//! - [`surface`]: the shared GPU-side water-surface material, uniform, detail map and
//!   surface-plane spawn helper, used by both models.
//!
//! [`WaterPlugin`] wires all of it into Bevy.

pub mod sph;
pub mod surface;
pub mod swe;

use bevy::prelude::*;

use crate::gpu;

/// Registers the water simulation + rendering: the cubecl SPH/SWE sim loops
/// (`FixedUpdate`), the surface/particle materials and their uniform-refresh systems
/// (`Update`), and the render-world copy systems (surface textures + particle storage
/// buffer + field-vis overlay) through [`gpu::GpuRenderCopyPlugin`].
pub struct WaterPlugin;

impl Plugin for WaterPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            gpu::GpuRenderCopyPlugin,
            MaterialPlugin::<surface::WaterSurfaceMaterial>::default(),
            MaterialPlugin::<sph::ParticleMaterial>::default(),
        ))
        .init_resource::<swe::SweGpu>()
        .init_resource::<swe::SweRenderAssets>()
        .add_systems(
            Startup,
            (
                sph::setup_water,
                sph::setup_water_surface,
                sph::setup_particles,
                swe::setup_swe,
            )
                // The sims need the terrain entity and the cubecl client; the surface
                // planes and the particle layer need the assets the setups create.
                .chain()
                .after(gpu::setup_gpu_context)
                .after(crate::terrain::setup_terrain),
        )
        .add_systems(
            Update,
            (
                sph::update_water_surface_uniform,
                sph::update_particle_uniform,
                swe::update_swe_surface_uniform,
                swe::update_swe_visibility,
            ),
        );
        // The FixedUpdate water/soil chain is wired in `main.rs` so diffusion, water
        // absorption/compaction and the single soil readback have a fixed order.
    }
}

//! SPH water solver (weakly compressible) and its rendering.
//!
//! [`physics`] holds the numerical kernels, GPU state and `FixedUpdate` systems;
//! [`render`] holds the SPH surface plane and particle sprite setup/update systems.
//! Shared water-surface material/uniform/plane helpers live in [`super::surface`]; the
//! analytic test battery is in [`tests`].

pub mod physics;
pub mod render;

#[cfg(test)]
mod tests;

pub use physics::{WaterParticles, append_particles, publish_water, run_water, setup_water};
pub use render::{
    ParticleMaterial, setup_particles, setup_water_surface, update_particle_uniform,
    update_water_surface_uniform,
};

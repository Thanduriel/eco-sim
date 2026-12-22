//! Startup configuration loaded from `config.ron`.
//!
//! The file is split into two explicit sections:
//! - `startup`: [`WorldConfig`] — world extent, grid/field resolutions and the initial
//!   water-body footprint. These are consumed when the terrain/GPU buffers are created
//!   in `Startup`, so they are fixed for the lifetime of the process.
//! - `runtime`: [`GeneralParameters`] — live physics/render tunables, editable in the F4
//!   panel while the app runs.
//!
//! Every struct uses `#[serde(default)]`, so a partial config file only needs to list
//! the fields that differ from the defaults.

use std::path::Path;

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::domain::WorldConfig;
use crate::parameters::GeneralParameters;

/// Default config file path (relative to the working directory / repo root).
pub const CONFIG_PATH: &str = "config.ron";

#[derive(Resource, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    /// Startup-only settings (applied before terrain/GPU initialization).
    pub startup: WorldConfig,
    /// Runtime-tunable settings (F4 panel).
    pub runtime: GeneralParameters,
}

impl AppConfig {
    /// Parses a RON config file and normalizes its startup section.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|err| format!("failed to read config {}: {err}", path.display()))?;
        let mut config: Self = ron::from_str(&text)
            .map_err(|err| format!("failed to parse config {}: {err}", path.display()))?;
        config.startup = config.startup.normalized();
        Ok(config)
    }

    /// Loads `path`, falling back to defaults (with a warning) when it does not exist.
    /// Malformed config files panic with the parse/read error instead of being silently
    /// ignored.
    pub fn load_or_default(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref();
        if !path.exists() {
            eprintln!(
                "config {} not found; using built-in defaults",
                path.display()
            );
            return Self::default();
        }
        Self::from_file(path).unwrap_or_else(|err| panic!("{err}"))
    }

    /// Serializes the config to pretty-printed RON (handy for regenerating `config.ron`).
    #[allow(dead_code)]
    pub fn to_ron(&self) -> Result<String, ron::Error> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_roundtrips() {
        let text = AppConfig::default().to_ron().unwrap();
        let parsed: AppConfig = ron::from_str(&text).unwrap();
        assert_eq!(parsed.startup.size_m, 64);
        assert_eq!(parsed.startup.swe_resolution, 512);
        assert_eq!(parsed.startup.blob_size, [8.0, 2.0, 8.0]);
        assert_eq!(parsed.startup.max_particles, 32768);
        assert_eq!(parsed.startup.max_particle_height, 8.0);
        assert_eq!(parsed.startup.swe_initial_depth, 1.0);
        assert_eq!(parsed.startup.initial_soil_moisture, 0.1);
        assert_eq!(parsed.runtime.water.swe.max_cfl, 0.45);
        assert_eq!(parsed.runtime.water.simulation.particle_spacing, 0.20);
    }

    #[test]
    fn partial_config_uses_defaults() {
        let parsed: AppConfig = ron::from_str("(runtime: (sun: (is_moving: true)))").unwrap();
        assert!(parsed.runtime.sun.is_moving);
        assert_eq!(parsed.runtime.sun.day_duration, 120.0);
        assert_eq!(parsed.startup.size_m, 64);
        assert_eq!(parsed.startup.blob_size, [8.0, 2.0, 8.0]);
        assert_eq!(parsed.runtime.water.swe.max_cfl, 0.45);
    }

    #[test]
    fn startup_values_are_normalized() {
        let parsed: AppConfig = ron::from_str(
            "(startup: (size_m: 4, swe_resolution: 17, terrain_cell_size: 0.0, blob_size: (4.0, 1.0, 6.0), max_particles: 0))",
        )
        .unwrap();
        let world = parsed.startup.normalized();
        assert_eq!(world.size_m, 16);
        assert_eq!(world.swe_resolution, 32);
        assert_eq!(
            world.terrain_cell_size,
            WorldConfig::default().terrain_cell_size
        );
        assert_eq!(world.blob_size, [4.0, 1.0, 6.0]);
        assert_eq!(world.max_particles, 1);
    }

    #[test]
    fn repo_config_file_parses() {
        let text = include_str!("../config.ron");
        let parsed: AppConfig = ron::from_str(text).unwrap();
        assert_eq!(parsed.startup.size_m, 64);
        assert_eq!(parsed.runtime.water.swe.max_cfl, 0.45);
    }
}

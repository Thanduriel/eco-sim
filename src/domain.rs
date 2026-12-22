use bevy::math::FloatPow;
use bevy::prelude::*;
use glam::{USizeVec2, usizevec2};
use num_traits::{Bounded, NumAssign};
use serde::{Deserialize, Serialize};
use std::ops::{Add, Index, IndexMut, Mul};

// The world size is always a power of two to simplify interpolation between different resolution meshes.
pub const SIZE_POW: USizeVec2 = USizeVec2 { x: 6, y: 6 };
// fixed world size
pub const SIZE: USizeVec2 = USizeVec2 {
    x: 1 << (SIZE_POW.x),
    y: 1 << (SIZE_POW.y),
};
// same size buf as float
pub const SIZE_F32: Vec2 = Vec2 {
    x: SIZE.x as f32,
    y: SIZE.y as f32,
};
// center of the world
pub const HALF_SIZE: USizeVec2 = USizeVec2 {
    x: SIZE.x >> 1,
    y: SIZE.y >> 1,
};
// center of the world as f32
pub const CENTER: Vec2 = Vec2 {
    x: HALF_SIZE.x as f32,
    y: HALF_SIZE.y as f32,
};

// limits of the world as a rectangle
#[allow(dead_code)]
pub const BOUNDS: Rect = Rect {
    min: Vec2 { x: 0.0, y: 0.0 },
    max: Vec2 {
        x: SIZE.x as f32,
        y: SIZE.y as f32,
    },
};

/// Startup-only world/grid configuration (loaded from the `startup` section of
/// `config.ron`). The compile-time `SIZE`/`CENTER` constants above are the 64 m defaults
/// (kept for tests and as a fallback); the app reads [`WorldConfig`] so map extent,
/// grid resolutions and the initial water-body footprint can be chosen at startup
/// without recompiling.
#[derive(Resource, Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldConfig {
    /// World side length in metres (square domain).
    pub size_m: usize,
    /// Shallow-water / surface grid resolution along one axis (cells per side).
    pub swe_resolution: usize,
    /// Terrain heightmap cell size (m).
    pub terrain_cell_size: f32,
    /// Vegetation-density field cell size (m).
    pub veg_cell_size: f32,
    /// Soil-moisture field cell size (m).
    pub soil_cell_size: f32,
    /// Initial SPH water block extents (x, y, z) in metres, placed at the world centre.
    /// Also defines the footprint of the SWE preview pool. Startup-only: seeded once by
    /// `setup_water` / `setup_swe`.
    pub blob_size: [f32; 3],
    /// Total SPH particle budget: the initial blob plus every particle added with the
    /// stream brush. All per-particle GPU buffers are allocated at this capacity at
    /// startup; the stream is clamped at it.
    pub max_particles: usize,
    /// Neighbor-grid ceiling in y (particles above this are clamped into the top grid
    /// layer; the grid spans `max_particle_height + 2h`). Allocated at startup.
    pub max_particle_height: f32,
    /// Depth (m) of the initial SWE pool above the local terrain maximum at setup.
    pub swe_initial_depth: f32,
    /// Initial soil-moisture saturation in `[0, 1]` (seeds the soil field and the wet-soil
    /// render texture at startup).
    pub initial_soil_moisture: f32,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            size_m: SIZE.x,
            swe_resolution: 512,
            terrain_cell_size: 0.125,
            veg_cell_size: 0.125,
            soil_cell_size: 0.25,
            blob_size: [8.0, 2.0, 8.0],
            max_particles: 32768,
            max_particle_height: 8.0,
            swe_initial_depth: 1.0,
            initial_soil_moisture: 0.1,
        }
    }
}

impl WorldConfig {
    /// Clamps deserialized startup values to sane ranges. Grid sizes are rounded to a
    /// multiple of 16 (the kernel launch tile); invalid cell sizes fall back to their
    /// defaults.
    pub fn normalized(mut self) -> Self {
        let defaults = Self::default();
        self.size_m = self.size_m.max(16);
        let swe = self.swe_resolution.clamp(16, 4096);
        self.swe_resolution = swe.div_ceil(16) * 16;
        let cell = |v: f32, fallback: f32| {
            if v.is_finite() && v >= 0.02 {
                v
            } else {
                fallback
            }
        };
        self.terrain_cell_size = cell(self.terrain_cell_size, defaults.terrain_cell_size);
        self.veg_cell_size = cell(self.veg_cell_size, defaults.veg_cell_size);
        self.soil_cell_size = cell(self.soil_cell_size, defaults.soil_cell_size);
        for (b, d) in self.blob_size.iter_mut().zip(defaults.blob_size) {
            *b = if b.is_finite() { b.max(0.0) } else { d };
        }
        self.max_particles = self.max_particles.max(1);
        self.max_particle_height =
            if self.max_particle_height.is_finite() && self.max_particle_height > 0.0 {
                self.max_particle_height
            } else {
                defaults.max_particle_height
            };
        self.swe_initial_depth = if self.swe_initial_depth.is_finite() {
            self.swe_initial_depth.max(0.0)
        } else {
            defaults.swe_initial_depth
        };
        self.initial_soil_moisture = if self.initial_soil_moisture.is_finite() {
            self.initial_soil_moisture.clamp(0.0, 1.0)
        } else {
            defaults.initial_soil_moisture
        };
        self
    }

    pub fn size_f32(&self) -> f32 {
        self.size_m as f32
    }

    pub fn world_size(&self) -> Vec2 {
        Vec2::splat(self.size_f32())
    }

    pub fn center(&self) -> Vec2 {
        Vec2::splat(self.size_f32() * 0.5)
    }

    #[allow(dead_code)]
    pub fn bounds(&self) -> Rect {
        Rect::from_corners(Vec2::ZERO, self.world_size())
    }

    /// Number of cells along one axis for a requested cell size (at least 1). Rounded
    /// up to a multiple of 32 so the tiled GPU kernels (soil diffusion launches
    /// `cells / 32` blocks) cover the whole field with no remainder.
    pub fn cells_for(&self, cell_size: f32) -> usize {
        let n = ((self.size_f32() / cell_size).round() as usize).max(1);
        n.div_ceil(32) * 32
    }
}

// Generic field defined on the whole domain
pub struct Field<T> {
    pub buffer: Vec<T>,
    pub h: f32,         // grid spacing
    pub idx_scale: f32, // factor to go from world coordinates to internal coordinates
    pub size: USizeVec2,
    /// Physical extent of the field (metres). The default constructors use the 64 m
    /// compile-time world; `from_cells` carries a runtime extent.
    pub world_size: Vec2,
}

impl<T: Default + Copy + NumAssign> Field<T> {
    // @param subdivisions Number of subdivisions of the domain to get the resolution of this field. A negative number instead coarsens the grid.
    #[allow(dead_code)]
    pub fn new(subdivisions: i32, initial_val: T) -> Self {
        let size = USizeVec2::new(
            1 << (SIZE_POW.x as i32 + subdivisions) as usize,
            1 << (SIZE_POW.y as i32 + subdivisions) as usize,
        );
        Self::from_cells(size, SIZE_F32, initial_val)
    }

    /// Field with an explicit cell count and physical extent (used with [`WorldConfig`]).
    pub fn from_cells(size: USizeVec2, world_size: Vec2, initial_val: T) -> Self {
        assert!(size.x > 0 && size.y > 0 && world_size.x > 0.0 && world_size.y > 0.0);
        Field {
            buffer: vec![initial_val; size.x * size.y],
            h: world_size.x / size.x as f32,
            idx_scale: size.x as f32 / world_size.x,
            size,
            world_size,
        }
    }

    fn clamp_index(&self, idx: USizeVec2) -> USizeVec2 {
        idx.clamp(USizeVec2::ZERO, self.size - USizeVec2::ONE)
    }

    fn flat_index(&self, idx: USizeVec2) -> usize {
        idx.x + idx.y * self.size.x
    }

    /*fn flat_index(&self, idx : [usize; 2]) -> usize {
        idx[0] + idx[1] * self.size.x
    }*/

    #[allow(dead_code)]
    pub fn get_nearest(&self, pos: Vec2) -> T {
        let idx = self.clamp_index((pos * self.idx_scale).round().as_usizevec2());
        self.buffer[self.flat_index(idx)]
    }

    // flat size
    #[allow(dead_code)]
    pub fn num_elem(&self) -> usize {
        self.buffer.len()
    }
}

impl<T: Default + Copy + NumAssign + Mul<f32, Output = T> + Add<T, Output = T>> Field<T> {
    pub fn get_bilinear(&self, pos: Vec2) -> T {
        let pos_scaled = pos * self.idx_scale;
        let t = pos_scaled.fract();
        let lower_idx = self.clamp_index(pos_scaled.floor().as_usizevec2());
        let upper_idx = self.clamp_index(pos_scaled.ceil().as_usizevec2());
        let v00 = self.buffer[self.flat_index(lower_idx)];
        let v10 = self.buffer[self.flat_index(usizevec2(upper_idx.x, lower_idx.y))];
        let v01 = self.buffer[self.flat_index(usizevec2(lower_idx.x, upper_idx.y))];
        let v11 = self.buffer[self.flat_index(upper_idx)];

        // interpolate along x
        let v0 = v00 * (1.0 - t.x) + v10 * t.x;
        let v1 = v01 * (1.0 - t.x) + v11 * t.x;

        // interpolate along y
        return v0 * (1.0 - t.y) + v1 * t.y;
    }
}

impl<T: Copy + Bounded + std::cmp::PartialOrd> Field<T> {
    pub fn compute_min_max(&self) -> (T, T) {
        let min = self.buffer.iter().fold(T::max_value(), |a, &b| {
            match PartialOrd::partial_cmp(&a, &b) {
                None => a,
                Some(std::cmp::Ordering::Less) => a,
                Some(_) => b,
            }
        });
        let max = self.buffer.iter().fold(T::min_value(), |a, &b| {
            match PartialOrd::partial_cmp(&a, &b) {
                None => a,
                Some(std::cmp::Ordering::Less) => b,
                Some(_) => a,
            }
        });
        (min, max)
    }
}

impl<T: Default + Copy + NumAssign + Mul<f32, Output = T>> Field<T> {
    pub fn add_kernel(&mut self, pos: Vec2, radius: f32, value: T) {
        let pos_local = pos * Vec2::splat(self.idx_scale);
        let r_local = radius * self.idx_scale;
        let min_pos_local = pos_local - Vec2::splat(r_local);
        let max_pos_local = pos_local + Vec2::splat(r_local);
        // ceil instead of floor because the contribution at the min_idx is always 0
        let min_idx = self.clamp_index(min_pos_local.ceil().as_usizevec2());
        // upper bound is size (inclusive) because the loop is exclusive
        let max_idx = max_pos_local
            .ceil()
            .as_usizevec2()
            .clamp(USizeVec2::ZERO, self.size);

        let r_sq = r_local.squared();
        for iy in min_idx.y..max_idx.y {
            for ix in min_idx.x..max_idx.x {
                let d_sq = pos_local.distance_squared(vec2(ix as f32, iy as f32));
                if d_sq < r_sq {
                    let flat_idx = self.flat_index(USizeVec2::new(ix, iy));
                    self.buffer[flat_idx] += value * (1.0 - d_sq / r_sq);
                }
            }
        }
    }
}

impl<T: Default + Copy + NumAssign + Mul<f32, Output = T>> Field<T> {
    pub fn add_volume(&mut self, pos: Vec2, value: T) {
        let idx = self.clamp_index((pos * self.idx_scale).round().as_usizevec2());
        let flat_idx = self.flat_index(idx);
        self.buffer[flat_idx] += value; // / h;
    }
}

impl<T: Default + Copy + NumAssign> Index<[usize; 2]> for Field<T> {
    type Output = T;

    fn index(&self, index: [usize; 2]) -> &T {
        &self.buffer[self.flat_index(index.into())]
    }
}

impl<T: Default + Copy + NumAssign> IndexMut<[usize; 2]> for Field<T> {
    fn index_mut(&mut self, index: [usize; 2]) -> &mut T {
        let flat_idx = self.flat_index(index.into());
        &mut self.buffer[flat_idx]
    }
}

impl<T: Default + Copy + NumAssign> Index<usize> for Field<T> {
    type Output = T;

    fn index(&self, idx: usize) -> &T {
        &self.buffer[idx]
    }
}

impl<T: Default + Copy + NumAssign> IndexMut<usize> for Field<T> {
    fn index_mut(&mut self, idx: usize) -> &mut T {
        &mut self.buffer[idx]
    }
}

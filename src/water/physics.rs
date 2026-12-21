//! Numerical core of the water simulation: weakly-compressible SPH hydrodynamics
//! (kernels, uniform-grid neighbor search, `run_water`). Rendering lives in
//! `render.rs`, the analytic test battery in `tests.rs`, the Bevy wiring in `mod.rs`.
//!
//! Physics per substep (velocity-Verlet, constant inner step `dt`):
//!   1. build the uniform neighbor grid  (count -> prefix -> scatter, integer atomics)
//!   2. density & pressure   (summation density, Tait EoS, clamp at `stiffness_clamp * rho0`)
//!   3. accelerations        (Monaghan pressure gradient + artificial viscosity)
//!   4. v^{n+1/2} = v^n + (a^n - g) dt/2 ; x^{n+1} = x^n + v^{n+1/2} dt (+ walls/terrain)
//!   5. re-evaluate forces at x^{n+1} ; v^{n+1} = v^{n+1/2} + (a^{n+1} - g) dt/2
//!
//! All state stays on the GPU via cubecl on Bevy's device (see `gpu.rs`).
//!
//! Neighbor search: the *physics* kernels take a `NeighborSearch` `#[comptime]` argument
//! (each variant is a separately compiled kernel). Production runs `UniformGridSorted`
//! (cell lists built with integer atomics: zero -> count -> prefix -> scatter, then the
//! cell-order sort `grid_reorder`); `Dense` (all-pairs) remains the CPU-runtime test path
//! (the cubecl CPU runtime has no atomics). The scatter must atomically claim slots
//! against a *zeroed* counter array — the count pass leaves the counters at the per-cell
//! totals, so the scatter re-zeros them first (see `build_grid`).
//! `grid_cell_lists_are_consistent_on_gpu` pins the count/prefix/scatter invariant on
//! the GPU.

use bevy::prelude::*;
use cubecl::prelude::*;
use cubecl::server::Handle;

use std::sync::atomic::AtomicBool;

use crate::gpu;
use crate::parameters;
use crate::terrain;

/// Boundary model of the domain. Kernels receive it as a `#[comptime]` argument
/// (cubecl kernel arguments must be plain values, so the enum is the host-side spelling
/// of those codes) — the boundary never changes at runtime, and the comptime value folds
/// the per-launch `if` dispatch out of the compiled kernel. `Hash` is required for the
/// comptime cache key.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(u32)]
#[allow(dead_code)] // FullPeriodic/PeriodicXZFloor are constructed by the analytic tests
pub enum BoundaryMode {
    /// Closed box: four walls + terrain, no wraparound (production).
    #[default]
    Closed = 0,
    /// Fully periodic: all three axes wrap, no walls/terrain.
    FullPeriodic = 1,
    /// x/z wrap + hard floor at y = 0 (laterally infinite slab).
    PeriodicXZFloor = 2,
}

/// Neighbor search strategy. The density/force sweep kernels receive it as a
/// `#[comptime]` argument — each variant is a separately compiled kernel specialization
/// (the comptime value is part of the kernel's cache key), which is what the old numeric
/// `use_grid` flag used to select at runtime (Dense=0 / Grid=1 / GridSorted=2). `Hash` is
/// required for the comptime cache key; `#[derive_cube_comptime]` (cubecl's helper for
/// exactly this) would add the same derives.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(u32)]
pub enum NeighborSearch {
    /// Dense all-pairs loop. Kept for the CPU test runtime, which has no atomics.
    #[default]
    Dense = 0,
    /// Uniform grid built with integer atomics; the cell list carries the indirection
    /// (`pos[list[k]]` — unsorted data).
    UniformGrid = 1,
    /// Uniform grid on cell-order-sorted data (`grid_reorder`): the cell list is the
    /// identity, so the sweeps read slot `k` directly — the sorted-data specialization
    /// of the same search. `sph_tick` sorts after every grid build when this is set.
    UniformGridSorted = 2,
}

/// Analytic half-space density correction at solid boundaries (1/0 in the old naming;
/// the kernel used to be called `floor_ghosts` for a ghost-particle scheme that was
/// since replaced — the parameter activates the current correction, not ghosts).
/// Passed to `compute_density` as a `#[comptime]` argument: the correction is fixed per
/// launch, so its branch is baked out of the specialized kernel. `Hash` is required for
/// the comptime cache key.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(u32)]
pub enum BoundaryCorrection {
    #[default]
    Off = 0,
    On = 1,
}

/// Compute workgroup size used for every launch (matches the 1-D `CubeDim`).
pub(super) const LAUNCH_DIM: u32 = 64;

/// SPH fluid + integration parameters for one force pass / substep. The kernels were
/// getting ~25 positional arguments; this groups the physics constants (derived once per
/// tick from `WaterParameters`, or per test from the Rig's calibrated values). `dt` stays
/// a separate argument (it is a timestep, not a fluid property).
#[derive(Clone, Copy)]
pub struct SphParams {
    /// Smoothing length h (m).
    pub h: f32,
    /// h².
    pub h2: f32,
    /// Cubic-spline normalization 1/(π h³).
    pub sigma: f32,
    /// Particle mass (kg).
    pub mass: f32,
    /// Rest density ρ₀ (kg/m³).
    pub rho0: f32,
    /// EoS clamp: minimum density fraction (1.0 = no tension, < 1 allows bounded
    /// tension so a free surface can hold itself).
    pub rho_min_frac: f32,
    /// Tait EoS stiffness B = ρ₀ c₀² / γ (Pa).
    pub b: f32,
    /// Tait isentropic exponent γ.
    pub gamma: f32,
    /// Monaghan artificial viscosity coefficient α.
    pub alpha: f32,
    /// Reference sound speed c₀ (m/s).
    pub speed_of_sound: f32,
    /// Neighbor search strategy.
    pub neighbor: NeighborSearch,
    /// Domain box side length (m).
    pub domain: f32,
    /// External gravity (m/s², y-down in the integrator).
    pub gravity: f32,
    /// Tangential damping on terrain contact.
    pub friction: f32,
    /// Boundary model of the domain.
    pub boundary: BoundaryMode,
    /// Analytic half-space density correction at solid boundaries.
    pub correction: BoundaryCorrection,
    /// XSPH velocity-smoothing coefficient (0 = off).
    pub xsph: f32,
    /// Akinci-style pair cohesion strength (0 = off). Surface-tension-like: holds thin
    /// sheets together (free surfaces see an imbalance; the bulk cancels by symmetry).
    /// Prevents a 1-2 layer film from spreading into an inert granular skin (see
    /// `film_pooling_diagnostic`); tunes the droplet/beading look.
    pub cohesion: f32,
    /// Curvature-normalized surface tension (heightfield kappa; 0 = off). Pulls the
    /// interface skin toward the curvature center; ZERO on flat surfaces (the kappa of
    /// a flat pool is exactly 0) — the property pair cohesion lacks, which is why
    /// strong cohesion made flat pools breathe. The per-cell vector stream is produced
    /// by `surface_curvature` (once per tick) and applied per-particle in
    /// `compute_force` (no pair work at all).
    pub tension: f32,
    /// Curvature gate for the pair cohesion (m^-1; 0 = off): cohesion pairs engage only
    /// when EITHER particle sits in a surface cell whose heightfield kappa exceeds the
    /// threshold (`cache[p+3]`, written by `compute_density` from the one-tick-old
    /// curvature stream). The film rim/beads (kappa 2-30) get the strong contraction,
    /// the flat interior (kappa ~0.02) is left alone — this is the mechanical fix for
    /// the breathing the strong-cohesion rows show (an in-plane interior creep the
    /// vertical kappa-tension cannot damp; `film_pooling_diagnostic`).
    pub cohesion_gate: f32,
    /// delta-SPH density diffusion coefficient δ (0 = off).
    pub diffusion: f32,
}

impl SphParams {
    /// The 0.25 m spacing's smoothing length (h_ref for the cohesion normalization).
    pub const F32_H_REF_025: f32 = 0.25 * 1.3;

    /// Production pipeline: derives the SPH constants from the F4 tunables. The neighbor
    /// search, boundary model and correction are the production choices (the analytic
    /// tests configure these explicitly).
    pub fn from_water_parameters(
        wp: &parameters::WaterParameters,
        spacing: f32,
        domain: f32,
    ) -> Self {
        let h = spacing * wp.sph.smoothing_ratio;
        Self {
            h,
            h2: h * h,
            sigma: 1.0 / (core::f32::consts::PI * h * h * h),
            mass: wp.sph.fluid_density * spacing * spacing * spacing,
            rho0: wp.sph.fluid_density,
            rho_min_frac: 1.0,
            b: wp.sph.fluid_density * wp.sph.sound_speed * wp.sph.sound_speed / wp.sph.gamma,
            gamma: wp.sph.gamma,
            alpha: wp.sph.viscosity_alpha,
            speed_of_sound: wp.sph.sound_speed,
            // Production: uniform grid (integer atomics) + cell-order sort, so the
            // density/force sweeps read coalesced memory (the comptime `GridSorted`
            // kernel omits the list indirection load).
            neighbor: NeighborSearch::UniformGridSorted,
            domain,
            gravity: 9.81,
            friction: wp.simulation.terrain_friction,
            boundary: BoundaryMode::Closed,
            correction: BoundaryCorrection::On,
            xsph: wp.sph.xsph,
            // The pair-cohesion force (beta * m^2 * dW/dr, the GRADIENT form — the W/r
            // form was retired, see AGENTS.md) at a fixed smoothing ratio scales as
            // spacing^2: m ~ s^3 and dW/dr ~ 1/h^4 = 1/(ratio·s)^4, so m^2·dW/dr ~ s^2.
            // The same raw beta is therefore (s_ref/s)^2 weaker/stronger off the
            // calibration spacing — the 0.5 m drop-slam reference exploded at 49 m/s
            // with NO normalization. Normalize by (h_ref/h)^2 so `cohesion_strength`
            // stays calibrated at the 0.25 m spacing / h = 0.325 (the
            // `film_pooling_diagnostic` map: 0.005 -> calm 234 m^2/1.09 layers,
            // 0.02 -> breathing 215.6 m^2/1.19 layers, 0.08 -> violent 68.9 m^2/3.72).
            // NOTE: (h_ref/h)^3 (the old W/r form's scaling) overshoots by (s_ref/s) —
            // at 0.2 m it would run 25% hotter than the calibration.
            cohesion: wp.sph.cohesion_strength * (Self::F32_H_REF_025 / h).powi(2),
            tension: wp.sph.tension_strength,
            cohesion_gate: wp.sph.cohesion_curvature_gate,
            diffusion: wp.sph.diffusion,
        }
    }
}

/// Persistent GPU water state (double-buffered for ping-pong between steps).
#[derive(Resource)]
pub struct WaterParticles {
    /// Live particle count (the initial blob, grown by the stream brush, reduced by
    /// soil absorption).
    pub num: usize,
    /// Monotonic allocator for the stable particle id stored in `pos.w`. It must NOT be
    /// derived from `num`: absorption shrinks `num`, and reusing those numbers would
    /// duplicate ids of surviving particles (breaking the deterministic absorption
    /// hash and the sort-undo tests).
    pub next_id: u32,
    /// False until the startup warm-up gate has passed (so `publish_water` never submits
    /// GPU work during the renderer's surface-reconfiguration window).
    pub started: bool,
    /// Allocated per-particle capacity (>= `num`). The per-particle buffers and the grid
    /// list are sized at this at startup so particles can be APPENDED at runtime
    /// (`append_particles`) without reallocating any GPU buffer. Kernels always receive
    /// `num`, so trailing slots are never read.
    pub capacity: usize,
    /// 4 floats per particle: [x, y, z, unused].
    pub pos_a: Handle,
    pub pos_b: Handle,
    pub vel_a: Handle,
    pub vel_b: Handle,
    /// Per-particle fluid state `[rho, p, 0, 0]` (ping-pong with the position parity).
    pub state_a: Handle,
    pub state_b: Handle,
    /// Previous pass densities (deterministic input for the delta-SPH diffusion term).
    pub rho_prev: Handle,
    /// Gather target for `rho_prev` when the cell-order sort runs with delta-SPH on
    /// (swapped with `rho_prev` after every reorder; unused when diffusion == 0).
    pub rho_prev_tmp: Handle,
    /// Per-particle acceleration `[ax, ay, az, 0]` (pressure + viscosity only; gravity is
    /// applied by the integrator).
    pub acc_a: Handle,
    pub acc_b: Handle,
    /// XSPH velocity increment `[avx, avy, avz, 0]` written by `compute_force` each
    /// force pass (the sum is folded into the force's neighbor sweep at zero extra
    /// sweep cost) and applied by `integrate_half` (`v += xsph * delta`).
    pub xsph_delta: Handle,
    /// Per-particle cached pressure data `[p/rho², rho, 0, 0]` (written by every
    /// `compute_density`, read by `compute_force` so the force pass needs no `state`
    /// read and no per-pair `1/rho_j²` division). Bit-identical to the inline form.
    pub press_cache: Handle,
    /// Terrain height map (grid points at `i * h`, Vertex convention), uploaded once.
    pub terrain: Handle,
    pub terrain_x: usize,
    pub terrain_y: usize,
    /// Uniform neighbor grid: per-cell counts (`cells` u32), exclusive prefix (`cells+1`),
    /// and the compacted particle index list (`num` u32). The prefix is built by a
    /// hierarchical parallel scan: block totals (`nblocks` u32 = `cells/64`) -> block
    /// offsets (`nblocks+1` u32) -> inner scan. The offsets MUST be a separate buffer:
    /// sharing the scan buffer with the inner-scan writes races (inner threads rewrite
    /// the block offsets, corrupting the reads of later blocks). The old single-threaded
    /// prefix was ~6 ms/build.
    pub grid_counts: Handle,
    pub grid_scan: Handle,
    pub grid_list: Handle,
    pub grid_totals: Handle,
    pub grid_offsets: Handle,
    pub cells_x: usize,
    pub cells_y: usize,
    pub cells_z: usize,
    pub cell_inv: f32,
    /// Grid y origin: y of the bottom cell layer's floor (terrain minimum minus one
    /// cell, see `setup_water`).
    pub grid_y0: f32,
    /// Phase 3 surface: per-cell max particle height, encoded as `mm * 1000` in `u32`
    /// (`fetch_max`, integer atomics) ...
    pub surface_max: Handle,
    /// ... converted into `Rgba32Float` texels `[surface_height, depth, coverage, 0]`
    /// where depth = surface - bilinear terrain height at the cell center and coverage
    /// marks cells inside the dilated envelope (all three are sampled by the surface
    /// shader — the 4th channel is the padding `Rgba32Float` forces; there is no
    /// `Rgb32Float` format).
    pub surface: Handle,
    /// Curvature stream for the surface-tension force: per-surface-cell
    /// `[tx, ty, tz, surf_height]` (inward pull vector for unit tension; height in m),
    /// written by `surface_curvature` from `surface_max` once per tick (see `run_water`).
    pub surface_tension: Handle,
    /// Phase 3 RENDER stream: per-cell max particle height encoded as
    /// `u32((y - SURFACE_MIN_Y) * 1000)` (offset encoding so pools below y=0 stay in
    /// the stream — the physics `surface_max` clamps y >= 0, which erased every
    /// below-sea-level pool from the render: the "settled pools disappear" bug).
    /// Empty cells clear to 0.
    pub surface_max_full: Handle,
    /// 3x3 maximum of `surface_max_full` (the upper envelope, one cell wider than the
    /// water): the plane extends past the waterline and the TERRAIN depth-clips the
    /// shoreline instead of the data edge (no more vertex-snap quads at the rim).
    pub surface_dil: Handle,
    /// Debug splat: per-cell particle count (`u32`, atomics) ...
    pub splat_counts: Handle,
    /// ... converted into an `R32Float` texel stream for the field overlay
    /// ([normalized count]).
    pub splat: Handle,
    pub cells: usize,
    /// True when the *b* buffers hold the latest state.
    pub current_is_b: bool,
    /// True once the grid count buffer has been zeroed (the scatter self-cleans after
    /// every build, so this happens at most once — the first build after allocation).
    /// An atomic so `build_grid` can set it through `&self`.
    pub grid_primed: std::sync::atomic::AtomicBool,
    /// True when the grid + `press_cache` (density/pressure) correspond to the CURRENT
    /// positions. Set true by the end of every full evaluation, false when the state
    /// becomes stale (particles appended, runtime parameter change) so the next tick
    /// re-primes with a full evaluation before the first substep.
    pub eval_current: bool,
}

// ---------------------------------------------------------------------------
// SPH kernels
// ---------------------------------------------------------------------------


/// Copies the latest density into the `rho_prev` scratch (deterministic delta-SPH input).
#[cube(launch_unchecked)]
pub(super) fn copy_rho_prev<F: Float + LaunchArg>(
    state: &[Vector<F, Const<4>>],
    rho_prev: &mut [F],
    num: usize,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }
    let p = i * 4;
    rho_prev[p] = state[i].extract(0usize);
}

/// Zero the per-cell counters.
#[cube(launch_unchecked)]
pub(super) fn grid_zero<I: Int + LaunchArg>(counts: &mut [I], cells: usize) {
    let i = ABSOLUTE_POS_X as usize;
    if i < cells {
        counts[i] = I::new(0);
    }
}

/// Per-particle cell counter (integer atomics). Cell size equals the SPH support
/// radius (2h), so a 3x3x3 cell window fully covers the kernel support.
#[cube(launch_unchecked)]
pub(super) fn grid_count<F: Float + LaunchArg, I: Int + LaunchArg>(
    pos: &[Vector<F, Const<4>>],
    counts: &[Atomic<I>],
    cell_inv: F,
    cx: usize,
    cy: usize,
    cz: usize,
    num: usize,
    // Grid y origin (m): pools settle below y = 0, which the old 0-origin grid
    // clamped into ONE cell layer (+40-60% tick cost for sunken water).
    grid_y0: F,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }
    let pv = pos[i];
    let x = clamp(
        pv.extract(0usize) * cell_inv,
        F::new(0.0_f32),
        F::cast_from((cx - 1) as f32),
    );
    let y = clamp(
        (pv.extract(1usize) - grid_y0) * cell_inv,
        F::new(0.0_f32),
        F::cast_from((cy - 1) as f32),
    );
    let z = clamp(
        pv.extract(2usize) * cell_inv,
        F::new(0.0_f32),
        F::cast_from((cz - 1) as f32),
    );
    let ix = usize::cast_from(x);
    let iy = usize::cast_from(y);
    let iz = usize::cast_from(z);
    let cell = ix + cx * (iy + cy * iz);
    counts[cell].fetch_add(I::new(1));
}

/// Block totals for the hierarchical prefix: thread `b` sums the 64 counts of block `b`
/// (≤64 sequential reads, `nblocks` threads in parallel) into `totals[b]`.
#[cube(launch_unchecked)]
pub(super) fn grid_block_totals<I: Int + LaunchArg>(
    counts: &[I],
    totals: &mut [I],
    cells: usize,
    treads: usize,
    nblocks: usize,
) {
    let b = ABSOLUTE_POS_X as usize;
    if b >= nblocks {
        terminate!();
    }
    let start = b * treads;
    let mut s = I::new(0);
    let mut k = 0usize;
    while k < treads {
        let idx = start + k;
        if idx < cells {
            s = s + counts[idx];
        }
        k = k + 1;
    }
    totals[b] = s;
}

/// Exclusive prefix over the block totals into `scan[0..=nblocks]` (one thread; ~274
/// iterations, µs). The previous single-threaded full-grid prefix (~17,500 iterations of
/// a serial dependency chain) was the real performance bottleneck (~6-9 ms per build).
#[cube(launch_unchecked)]
pub(super) fn grid_block_prefix<I: Int + LaunchArg>(
    totals: &[I],
    scan: &mut [I],
    nblocks: usize,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i != 0 {
        terminate!();
    }
    scan[0] = I::new(0);
    for b in 0..nblocks {
        scan[b + 1] = scan[b] + totals[b];
    }
}

/// Final per-cell scan: `scan[c+1] = scan[block(c)] + Σ counts[block_start..=c]`, one
/// thread per cell, ≤64 reads per thread. Runs after [`grid_block_prefix`], which already
/// wrote `scan[0..=nblocks]` (the per-block exclusive offsets).
#[cube(launch_unchecked)]
pub(super) fn grid_inner_scan<I: Int + LaunchArg>(
    counts: &[I],
    offsets: &[I],
    scan: &mut [I],
    cells: usize,
    treads: usize,
) {
    let c = ABSOLUTE_POS_X as usize;
    if c >= cells {
        terminate!();
    }
    let b = c / treads;
    let base = b * treads;
    let mut s = offsets[b];
    let mut k = base;
    while k <= c {
        s = s + counts[k];
        k = k + 1;
    }
    scan[c + 1] = s;
    if c == 0 {
        scan[0] = I::new(0);
    }
}

/// Scatter particle indices into per-cell ranges (cell size 2h; see [`grid_count`]).
///
/// Self-cleaning: the scatter claims each cell's slots by atomically incrementing the
/// counters (which `grid_count` left at the per-cell totals — the kernel between the
/// count pass and this one only READS them), so the counters must be zero at entry. The
/// LAST claimant of a cell (slot == total - 1) re-zeros it with `fetch_sub(total)`: it is
/// an atomic RMW on the same location as every `fetch_add`, so it is totally ordered
/// with them, and every claim happens before it in that order — the cell ends at exactly
/// 0 again, and the next build's count pass starts from zero with NO separate zero
/// kernel. (The old code launched `grid_zero` twice per build; empty cells are never
/// claimed and stay zero.)
#[cube(launch_unchecked)]
pub(super) fn grid_scatter<F: Float + LaunchArg, I: Int + LaunchArg>(
    pos: &[Vector<F, Const<4>>],
    scan: &[I],
    counts: &[Atomic<I>],
    list: &mut [I],
    cell_inv: F,
    cx: usize,
    cy: usize,
    cz: usize,
    num: usize,
    // Grid y origin (m): pools settle below y = 0, which the old 0-origin grid
    // clamped into ONE cell layer (+40-60% tick cost for sunken water).
    grid_y0: F,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }
    let pv = pos[i];
    let x = clamp(
        pv.extract(0usize) * cell_inv,
        F::new(0.0_f32),
        F::cast_from((cx - 1) as f32),
    );
    let y = clamp(
        (pv.extract(1usize) - grid_y0) * cell_inv,
        F::new(0.0_f32),
        F::cast_from((cy - 1) as f32),
    );
    let z = clamp(
        pv.extract(2usize) * cell_inv,
        F::new(0.0_f32),
        F::cast_from((cz - 1) as f32),
    );
    let ix = usize::cast_from(x);
    let iy = usize::cast_from(y);
    let iz = usize::cast_from(z);
    let cell = ix + cx * (iy + cy * iz);
    let slot = usize::cast_from(counts[cell].fetch_add(I::new(1)));
    let lidx = usize::cast_from(scan[cell]) + slot;
    list[lidx] = I::cast_from(i);
    let total = scan[cell + 1] - scan[cell];
    if slot + 1 == usize::cast_from(total) {
        counts[cell].fetch_sub(total);
    }
}

/// Physically reorders the particle data into cell order (counting sort, the permutation
/// is the scatter's `list`): slot `k` of the destination receives particle `list[k]`.
/// Afterwards particles that are neighbors in space are neighbors in memory, so the
/// density/force gathers (`pos[j]`, `vel[j]`, `cache[j]`) coalesce instead of hitting
/// random addresses — the random-order state the fluid mixes into within minutes
/// was measured 1.7x (16k) to 12x (147k) slower per tick than lattice order. `list` is
/// rewritten to the identity (same slot, same thread — no race), so the grid stays valid
/// for the sorted data. `pos.w` carries the particle's original id (the integrators
/// pass it through) so tests can undo the permutation. `rho_prev` (delta-SPH input,
/// stride 4) is gathered only when `with_rho != 0`.
#[cube(launch_unchecked)]
pub(super) fn grid_reorder<F: Float + LaunchArg, I: Int + LaunchArg>(
    pos_src: &[Vector<F, Const<4>>],
    vel_src: &[Vector<F, Const<4>>],
    list: &mut [I],
    pos_dst: &mut [Vector<F, Const<4>>],
    vel_dst: &mut [Vector<F, Const<4>>],
    rho_src: &[F],
    rho_dst: &mut [F],
    num: usize,
    with_rho: u32,
) {
    let k = ABSOLUTE_POS_X as usize;
    if k >= num {
        terminate!();
    }
    let j = usize::cast_from(list[k]);
    pos_dst[k] = pos_src[j];
    vel_dst[k] = vel_src[j];
    if with_rho != 0 {
        rho_dst[k * 4] = rho_src[j * 4];
    }
    list[k] = I::cast_from(k);
}

/// Marks particles absorbed by the soil this tick and atomically deposits their water
/// directly into the soil OUTPUT buffer.
///
/// The probability reads the start-of-tick soil INPUT snapshot, while deposits go to
/// the (already diffused) OUTPUT buffer: every particle sees the same moisture and the
/// f32 atomic adds cannot race with the probability reads. The random draw is a
/// stateless hash of the stable particle id + tick, so results are deterministic and
/// need no RNG state or atomics. Soft saturation: several particles may deposit into
/// the same cell in one tick and push it slightly above 1; the next tick's
/// `clamp(1 - S, 0, 1)` availability then stops further absorption there.
#[cube(launch_unchecked)]
pub(super) fn absorb_mark(
    pos: &[Vector<f32, Const<4>>],
    soil_in: &[f32],
    soil_out: &[Atomic<f32>],
    terrain: &[f32],
    soil_size: usize,
    soil_inv_h: f32,
    terrain_x: usize,
    terrain_y: usize,
    domain_size: f32,
    num: usize,
    tick: u32,
    spacing: f32,
    contact_band: f32,
    rate: f32,
    curve: f32,
    dt_tick: f32,
    delta_s: f32,
    flags: &mut [u32],
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }
    let pv = pos[i];
    let x = pv.extract(0usize);
    let y = pv.extract(1usize);
    let z = pv.extract(2usize);

    // Bilinear terrain height + gradient (same sampling as the integrator).
    let th = domain_size / f32::cast_from(terrain_x as f32);
    let fx = x / th;
    let fz = z / th;
    let frac_x = clamp(fx - fx.floor(), f32::new(0.0_f32), f32::new(1.0_f32));
    let frac_z = clamp(fz - fz.floor(), f32::new(0.0_f32), f32::new(1.0_f32));
    let x0 = usize::cast_from(clamp(fx, f32::new(0.0_f32), f32::cast_from((terrain_x - 1) as f32)));
    let x1 = usize::cast_from(clamp(
        fx + f32::new(1.0_f32),
        f32::new(0.0_f32),
        f32::cast_from((terrain_x - 1) as f32),
    ));
    let z0 = usize::cast_from(clamp(fz, f32::new(0.0_f32), f32::cast_from((terrain_y - 1) as f32)));
    let z1 = usize::cast_from(clamp(
        fz + f32::new(1.0_f32),
        f32::new(0.0_f32),
        f32::cast_from((terrain_y - 1) as f32),
    ));
    let b00 = terrain[x0 + z0 * terrain_x];
    let b10 = terrain[x1 + z0 * terrain_x];
    let b01 = terrain[x0 + z1 * terrain_x];
    let b11 = terrain[x1 + z1 * terrain_x];
    let b = b00 * (f32::new(1.0_f32) - frac_x) * (f32::new(1.0_f32) - frac_z)
        + b10 * frac_x * (f32::new(1.0_f32) - frac_z)
        + b01 * (f32::new(1.0_f32) - frac_x) * frac_z
        + b11 * frac_x * frac_z;
    let gx = (b10 - b00) / th;
    let gz = (b01 - b00) / th;
    // Vertical gap threshold widened by the slope so the band means normal distance.
    let slope = (f32::new(1.0_f32) + gx * gx + gz * gz).sqrt();
    let in_contact = y - b <= contact_band * spacing * slope;

    let mut absorbed = u32::new(0);
    if in_contact {
        // Bilinear soil-moisture (saturation) sample at the particle's column.
        let sx = clamp(x * soil_inv_h, f32::new(0.0_f32), f32::cast_from((soil_size - 1) as f32));
        let sz = clamp(z * soil_inv_h, f32::new(0.0_f32), f32::cast_from((soil_size - 1) as f32));
        let ix0 = usize::cast_from(sx.floor());
        let iz0 = usize::cast_from(sz.floor());
        let ix1 = (ix0 + 1).min(soil_size - 1);
        let iz1 = (iz0 + 1).min(soil_size - 1);
        let tx = sx - f32::cast_from(ix0 as f32);
        let tz = sz - f32::cast_from(iz0 as f32);
        let m00 = soil_in[ix0 + iz0 * soil_size];
        let m10 = soil_in[ix1 + iz0 * soil_size];
        let m01 = soil_in[ix0 + iz1 * soil_size];
        let m11 = soil_in[ix1 + iz1 * soil_size];
        let s = (m00 * (f32::new(1.0_f32) - tx) + m10 * tx) * (f32::new(1.0_f32) - tz)
            + (m01 * (f32::new(1.0_f32) - tx) + m11 * tx) * tz;

        let avail = clamp(f32::new(1.0_f32) - s, f32::new(0.0_f32), f32::new(1.0_f32));
        let availability = avail.powf(curve);
        let prob = f32::new(1.0_f32) - (-(rate * availability * dt_tick)).exp();

        // Stateless integer hash of (stable particle id, tick, fixed seed) -> uniform [0,1).
        let id = u32::cast_from(pv.extract(3usize));
        // All constants fit in i32 so the cubecl literal helper accepts them as u32.
        let mut h = id * u32::new(747796405)
            + tick * u32::new(1597334677)
            + u32::new(277803737);
        h = (h ^ (h >> u32::new(16))) * u32::new(0x7feb352d);
        h = (h ^ (h >> u32::new(15))) * u32::new(0x45d9f3b);
        h = h ^ (h >> u32::new(16));
        let rnd = f32::cast_from(h >> u32::new(8)) * f32::new(1.0_f32 / 16777216.0_f32);

        if rnd < prob {
            absorbed = u32::new(1);
            // Deposit into the nearest soil node and atomically add the saturation.
            let cx = usize::cast_from(clamp(
                (x * soil_inv_h + f32::new(0.5_f32)).floor(),
                f32::new(0.0_f32),
                f32::cast_from((soil_size - 1) as f32),
            ));
            let cz = usize::cast_from(clamp(
                (z * soil_inv_h + f32::new(0.5_f32)).floor(),
                f32::new(0.0_f32),
                f32::cast_from((soil_size - 1) as f32),
            ));
            soil_out[cx + cz * soil_size].fetch_add(delta_s);
        }
    }
    flags[i] = absorbed;
}

/// Compacts surviving particles into the target ping-pong parity. `scan[i]` is the
/// exclusive prefix of absorbed flags, so survivor `i` lands at `i - scan[i]`.
#[cube(launch_unchecked)]
pub(super) fn compact_particles(
    pos_src: &[Vector<f32, Const<4>>],
    vel_src: &[Vector<f32, Const<4>>],
    flags: &[u32],
    scan: &[u32],
    pos_dst: &mut [Vector<f32, Const<4>>],
    vel_dst: &mut [Vector<f32, Const<4>>],
    num: usize,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }
    if flags[i] == u32::new(0) {
        let k = i - usize::cast_from(scan[i]);
        pos_dst[k] = pos_src[i];
        vel_dst[k] = vel_src[i];
    }
}

/// Copies compacted survivors from the scratch parity back into the live parity. When
/// no particle was absorbed this is an identity copy, so the primed density/pressure/grid
/// evaluation remains valid (only a tick that actually removes particles must re-prime).
#[cube(launch_unchecked)]
pub(super) fn copy_particles(
    pos_src: &[Vector<f32, Const<4>>],
    vel_src: &[Vector<f32, Const<4>>],
    pos_dst: &mut [Vector<f32, Const<4>>],
    vel_dst: &mut [Vector<f32, Const<4>>],
    num: usize,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }
    pos_dst[i] = pos_src[i];
    vel_dst[i] = vel_src[i];
}

/// Packs a u32 total into the extra f32 slot at the end of the soil output so the
/// compaction count travels back in the soil readback (no extra queue sync).
#[cube(launch_unchecked)]
pub(super) fn pack_u32_into_f32(
    src: &[u32],
    dst: &mut [f32],
    src_idx: usize,
    dst_idx: usize,
) {
    if ABSOLUTE_POS_X == 0 {
        dst[dst_idx] = f32::cast_from(src[src_idx]);
    }
}

/// Per-tick scratch for survivor compaction (allocated lazily by `run_water`; the
/// capacities match the water particle buffer budget).
pub(crate) struct AbsorbScratch {
    flags: Handle,
    scan: Handle,
    totals: Handle,
    offsets: Handle,
    /// Compaction target; survivors are copied back into the live parity afterwards so
    /// the ping-pong parity does not flip on an absorption pass.
    pos_tmp: Handle,
    vel_tmp: Handle,
    nblocks: usize,
}

impl AbsorbScratch {
    fn new(client: &Client, capacity: usize) -> Self {
        let nblocks = capacity.div_ceil(64);
        Self {
            flags: client.empty(capacity * core::mem::size_of::<u32>()),
            scan: client.empty((capacity + 1) * core::mem::size_of::<u32>()),
            totals: client.empty(nblocks * core::mem::size_of::<u32>()),
            offsets: client.empty((nblocks + 1) * core::mem::size_of::<u32>()),
            pos_tmp: client.empty(capacity * 4 * core::mem::size_of::<f32>()),
            vel_tmp: client.empty(capacity * 4 * core::mem::size_of::<f32>()),
            nblocks,
        }
    }
}

/// Summation density: `rho_i = m sum_j W(|r_i - r_j|)` plus the Tait pressure stored next
/// to it in `state` (`[rho, p, 0, 0]`). `neighbor` is `#[comptime]`: `Dense` scans all
/// particles (the CPU-runtime tests), `UniformGrid` iterates the 3x3x3 cell
/// neighborhood through the indirection list, `UniformGridSorted` does the same on
/// cell-sorted data (`grid_reorder`) reading slot `k` directly. `boundary` (the
/// `periodic` switch, dense path only) and `correction` (the `floor_ghosts` switch) are
/// comptime for the same reason — none of them change at runtime, and each dtype is a
/// separately compiled kernel.
#[cube(launch_unchecked)]
pub(super) fn compute_density<F: Float + LaunchArg, I: Int + LaunchArg>(
    pos: &[Vector<F, Const<4>>],
    scan: &[I],
    list: &[I],
    state: &mut [Vector<F, Const<4>>],
    rho_prev: &[F],
    // Per-particle cached pressure data [p/rho², rho, 0, 0], consumed by the force
    // pass so it needs no `state` read and no per-pair 1/rho_j² division (the values
    // are the same expressions the force pass used to compute inline).
    cache: &mut [Vector<F, Const<4>>],
    terrain: &[F],
    tx: usize,
    ty: usize,
    h: F,
    h2: F,
    sigma: F,
    mass: F,
    diffusion: F,
    rho0: F,
    rho_min_frac: F,
    b: F,
    gamma: F,
    cell_inv: F,
    domain: F,
    cx: usize,
    cy: usize,
    cz: usize,
    num: usize,
    // Curvature-gate stream (see `cohesion_gate`): one-tick-old `[tx, ty, tz, surf_y]`
    // per surface cell; a 1-element dummy when `curv_thresh == 0` (the Rig never runs
    // the surface stream).
    surf: &[Vector<F, Const<4>>],
    curv_thresh: F,
    surf_cells: usize,
    // Grid y origin (m): pools settle below y = 0, which the old 0-origin grid
    // clamped into ONE cell layer (+40-60% tick cost for sunken water).
    grid_y0: F,
    #[comptime] neighbor: NeighborSearch,
    #[comptime] boundary: BoundaryMode,
    #[comptime] correction: BoundaryCorrection,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }
    let pv = pos[i];
    let xi = pv.extract(0usize);
    let yi = pv.extract(1usize);
    let zi = pv.extract(2usize);

    let support2 = F::new(4.0_f32) * h2;
    let mut rho = F::new(0.0_f32);
    let rho_eff : F;// = F::new(0.0_f32);
    // delta-SPH density diffusion accumulation (uses the previous pass's densities).
    // The whole term is dead when `diffusion == 0` (production default): guard the
    // rho_prev loads — they are a second per-neighbor array read, i.e. ~half the
    // density sweep's memory traffic.
    let mut diff = F::new(0.0_f32);
    let p = i * 4;
    let rho_prev_i = if diffusion > F::new(0.0_f32) {
        rho_prev[p]
    } else {
        F::new(0.0_f32)
    };

    if comptime![neighbor == NeighborSearch::Dense] {
        for j in 0..num {
            {
                let pvj = pos[j];
                let mut dx = xi - pvj.extract(0usize);
                let mut dy = yi - pvj.extract(1usize);
                let mut dz = zi - pvj.extract(2usize);
                if comptime![boundary == BoundaryMode::FullPeriodic] {
                    let half = domain * F::new(0.5_f32);
                    if dx > half {
                        dx = dx - domain;
                    }
                    if dx < -half {
                        dx = dx + domain;
                    }
                    if dy > half {
                        dy = dy - domain;
                    }
                    if dy < -half {
                        dy = dy + domain;
                    }
                    if dz > half {
                        dz = dz - domain;
                    }
                    if dz < -half {
                        dz = dz + domain;
                    }
                }
                if comptime![boundary == BoundaryMode::PeriodicXZFloor] {
                    let half = domain * F::new(0.5_f32);
                    if dx > half {
                        dx = dx - domain;
                    }
                    if dx < -half {
                        dx = dx + domain;
                    }
                    if dz > half {
                        dz = dz - domain;
                    }
                    if dz < -half {
                        dz = dz + domain;
                    }
                }
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < support2 {
                    let q = (r2).sqrt() / h;
                    let q2 = q * q;
                    let mut w = F::new(0.0_f32);
                    let mut dw_dq = F::new(0.0_f32);
                    if q < F::new(1.0_f32) {
                        w = sigma * (F::new(1.0_f32) - F::new(1.5_f32) * q2 + F::new(0.75_f32) * q2 * q);
                        dw_dq = sigma * (F::new(-3.0_f32) * q + F::new(2.25_f32) * q2);
                    } else {
                        if q < F::new(2.0_f32) {
                            let t = F::new(2.0_f32) - q;
                            let t2 = t * t;
                            w = sigma * F::new(0.25_f32) * t2 * t;
                            dw_dq = F::new(-0.75_f32) * sigma * t2;
                        }
                    }
                    rho = rho + mass * w;
                    if diffusion > F::new(0.0_f32) {
                        let rho_bar_prev = (rho_prev[j * 4] + rho_prev_i) * F::new(0.5_f32);
                        diff = diff
                            + (mass / rho_bar_prev)
                                * ((rho_prev[j * 4] - rho_prev_i) / rho_prev_i)
                                * dw_dq
                                / h;
                    }
                }
            }
        }
    } else {
        let x = clamp(
            xi * cell_inv,
            F::new(0.0_f32),
            F::cast_from((cx - 1) as f32),
        );
        let y = clamp(
            (yi - grid_y0) * cell_inv,
            F::new(0.0_f32),
            F::cast_from((cy - 1) as f32),
        );
        let z = clamp(
            zi * cell_inv,
            F::new(0.0_f32),
            F::cast_from((cz - 1) as f32),
        );
        let icx = usize::cast_from(x) as i32;
        let icy = usize::cast_from(y) as i32;
        let icz = usize::cast_from(z) as i32;

        for cdz in 0..3i32 {
            for cdy in 0..3i32 {
                {
                    let nr = icy + (cdy - 1);
                    let nh = icz + (cdz - 1);
                    if nr >= 0 && nr < cy as i32 && nh >= 0 && nh < cz as i32 {
                        // Row merge: the x-adjacent cells (icx-1..=icx+1, clamped) of a
                        // row are consecutive cell ids, so their particles form ONE
                        // contiguous range of the cell-ordered list — 9 range loops
                        // instead of 27, in the identical iteration order.
                        let x_lo = if icx > 0 { icx - 1 } else { 0i32 };
                        let x_hi = if icx + 1 < cx as i32 { icx + 1 } else { cx as i32 - 1 };
                        let row = cx * (nr as usize + cy * nh as usize);
                        let r_start = usize::cast_from(scan[row + x_lo as usize]);
                        let r_end = usize::cast_from(scan[row + x_hi as usize + 1]);
                        for k in r_start..r_end {
                            // Sorted data (`UniformGridSorted`, see `grid_reorder`):
                            // list is the identity, skip the indirection load.
                            let mut j = k;
                            if comptime![neighbor != NeighborSearch::UniformGridSorted] {
                                j = usize::cast_from(list[k]);
                            }
                            {
                                let pvj = pos[j];
                                let dx = xi - pvj.extract(0usize);
                                let dy = yi - pvj.extract(1usize);
                                let dz = zi - pvj.extract(2usize);
                                let r2 = dx * dx + dy * dy + dz * dz;
                                if r2 < support2 {
                                    let q = (r2).sqrt() / h;
                                    let q2 = q * q;
                                    let mut w = F::new(0.0_f32);
                                    if q < F::new(1.0_f32) {
                                        w = sigma * (F::new(1.0_f32) - F::new(1.5_f32) * q2 + F::new(0.75_f32) * q2 * q);
                                    } else {
                                        if q < F::new(2.0_f32) {
                                            let t = F::new(2.0_f32) - q;
                                            w = sigma * F::new(0.25_f32) * t * t * t;
                                        }
                                    }
                                    rho = rho + mass * w;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if comptime![correction == BoundaryCorrection::On] {
        // Half-space boundary renormalization: the summation density near a solid
        // boundary is truncated (missing kernel support below the wall). c(q0) is the
        // analytic support fraction; dividing restores the continuum density WITHOUT
        // adding ghost masses (which double-count) and preserves the EoS compression
        // signal (unlike Shepard renormalization).
        let d = if tx > 1 {
            // Multi-plane boundary model: every terrain cell within the support radius
            // (2h; the radius scales with the grid spacing, capped at 3 cells) has a
            // local bilinear patch -> a tangent plane (foot point + gradient normal),
            // and the renormalization is the SUM of the per-plane support deficits.
            // ONE plane is not enough for concave pockets: in a narrow V the fluid
            // loses support to BOTH walls, and the single nearest plane under-corrects
            // the second wall entirely, so the pocket has to compress until the EoS
            // springs back — the residual ~1-2 m/s slosh a single plane leaves in
            // every narrow valley (measured by `drop_slam_resolution_stability`).
            //
            // Planes are counted only where they genuinely bound the fluid:
            //   * the OWN cell's plane (the particle's (x, z) foot lies inside it);
            //   * a NEIGHBOR cell's plane only when the particle is ABOVE it (s >= 0)
            //     AND its normal is rotated > 45 deg from the own cell's (a distinct
            //     wall of the pocket — near-parallel planes are the SAME wall; summing
            //     them would double-count, a flat floor would count 3x3);
            //   * a neighbor plane whose extension rises ABOVE the particle (s < 0 —
            //     the concave-from-fluid bowl shore) is invalid: only the plain foot
            //     distance counts (the bowl-lake pumping regression guard).
            let th = domain / F::cast_from(tx as f32);
            let fx = xi / th;
            let fz = zi / th;
            let rad = usize::cast_from(
                (F::new(2.0_f32) * h / th).ceil().min(F::new(3.0_f32)),
            );
            let one = F::new(1.0_f32);
            let xm = usize::cast_from(clamp(fx, F::new(0.0_f32), F::cast_from((tx - 1) as f32)));
            let zm = usize::cast_from(clamp(fz, F::new(0.0_f32), F::cast_from((ty - 1) as f32)));
            // Own cell first (reference normal + primary distance).
            let o_u = clamp(
                fx - F::cast_from(xm as f32),
                F::new(0.0_f32),
                F::new(1.0_f32),
            );
            let o_v = clamp(
                fz - F::cast_from(zm as f32),
                F::new(0.0_f32),
                F::new(1.0_f32),
            );
            let o_xx1 = (xm + 1usize).min(tx - 1usize);
            let o_zz1 = (zm + 1usize).min(ty - 1usize);
            let o_b00 = terrain[xm + zm * tx];
            let o_b10 = terrain[o_xx1 + zm * tx];
            let o_b01 = terrain[xm + o_zz1 * tx];
            let o_b11 = terrain[o_xx1 + o_zz1 * tx];
            let o_qy = o_b00 * (one - o_u) * (one - o_v)
                + o_b10 * o_u * (one - o_v)
                + o_b01 * (one - o_u) * o_v
                + o_b11 * o_u * o_v;
            let o_dx = xi - (F::cast_from(xm as f32) + o_u) * th;
            let o_dy = yi - o_qy;
            let o_dz = zi - (F::cast_from(zm as f32) + o_v) * th;
            let o_gx = ((o_b10 - o_b00) * (one - o_v) + (o_b11 - o_b01) * o_v) / th;
            let o_gz = ((o_b01 - o_b00) * (one - o_u) + (o_b11 - o_b10) * o_u) / th;
            let o_nrm = (o_gx * o_gx + o_gz * o_gz + one).sqrt();
            let o_s = (o_dy - o_gx * o_dx - o_gz * o_dz) / o_nrm;
            let mut best = if o_s < F::new(0.0_f32) { -o_s } else { o_s };
            let own_gx = o_gx;
            let own_gz = o_gz;
            let own_nrm = o_nrm;
            let mut extra = F::new(0.0_f32);
            for kz in 0..(rad + rad + 1usize) {
                for kx in 0..(rad + rad + 1usize) {
                    let xid = xm + kx;
                    let cxx = (if kx <= rad {
                        if xid >= rad {
                            xid - rad
                        } else {
                            0usize
                        }
                    } else {
                        xid - rad
                    })
                    .min(tx - 1usize);
                    let zid = zm + kz;
                    let czz = (if kz <= rad {
                        if zid >= rad {
                            zid - rad
                        } else {
                            0usize
                        }
                    } else {
                        zid - rad
                    })
                    .min(ty - 1usize);
                    let u = clamp(
                        fx - F::cast_from(cxx as f32),
                        F::new(0.0_f32),
                        F::new(1.0_f32),
                    );
                    let v = clamp(
                        fz - F::cast_from(czz as f32),
                        F::new(0.0_f32),
                        F::new(1.0_f32),
                    );
                    let xx1 = (cxx + 1usize).min(tx - 1usize);
                    let zz1 = (czz + 1usize).min(ty - 1usize);
                    let b00 = terrain[cxx + czz * tx];
                    let b10 = terrain[xx1 + czz * tx];
                    let b01 = terrain[cxx + zz1 * tx];
                    let b11 = terrain[xx1 + zz1 * tx];
                    let qy = b00 * (one - u) * (one - v)
                        + b10 * u * (one - v)
                        + b01 * (one - u) * v
                        + b11 * u * v;
                    let dx = xi - (F::cast_from(cxx as f32) + u) * th;
                    let dy = yi - qy;
                    let dz = zi - (F::cast_from(czz as f32) + v) * th;
                    let gx = ((b10 - b00) * (one - v) + (b11 - b01) * v) / th;
                    let gz = ((b01 - b00) * (one - u) + (b11 - b10) * u) / th;
                    let nrm = (gx * gx + gz * gz + one).sqrt();
                    let s = (dy - gx * dx - gz * dz) / nrm;
                    if s >= F::new(0.0_f32) {
                        let dotn = (own_gx * gx + own_gz * gz + one) / (own_nrm * nrm);
                        if dotn < F::new(0.707_f32) {
                            extra = extra + {
                let bq = ((s / h)).min(F::new(2.0_f32));
                let mut blw = F::new(0.0_f32);
                if bq < F::new(1.0_f32) {
                    let q2 = bq * bq;
                    let q3 = q2 * bq;
                    let q5 = q3 * q2;
                    let q6 = q5 * bq;
                    let fa1 = F::new(0.158333_f32) - F::new(0.275_f32) * bq;
                    let fa0 = F::new(-0.1666667_f32) * q3 + F::new(0.075_f32) * q5 - F::new(0.025_f32) * q6;
                    let fb = F::new(0.0916667_f32) - F::new(0.05_f32) * bq;
                    blw = F::new(2.0_f32) * (fa1 - fa0 + fb);
                } else if bq < F::new(2.0_f32) {
                    let t = F::new(2.0_f32) - bq;
                    let t4 = t * t * t * t;
                    let t5 = t4 * t;
                    let t6 = t5 * t;
                    blw = F::new(2.0_f32) * (F::new(0.125_f32) * t * t4
                        - F::new(0.05_f32) * (F::new(4.0_f32) - bq) * t5
                        + t6 / F::new(24.0_f32));
                }
                blw
            }
                        }
                    }
                    let dk = (dx * dx + dy * dy + dz * dz).sqrt();
                    best = best.min(dk);
                }
            }
            ({
                let bq = ((best / h)).min(F::new(2.0_f32));
                let mut blw = F::new(0.0_f32);
                if bq < F::new(1.0_f32) {
                    let q2 = bq * bq;
                    let q3 = q2 * bq;
                    let q5 = q3 * q2;
                    let q6 = q5 * bq;
                    let fa1 = F::new(0.158333_f32) - F::new(0.275_f32) * bq;
                    let fa0 = F::new(-0.1666667_f32) * q3 + F::new(0.075_f32) * q5 - F::new(0.025_f32) * q6;
                    let fb = F::new(0.0916667_f32) - F::new(0.05_f32) * bq;
                    blw = F::new(2.0_f32) * (fa1 - fa0 + fb);
                } else if bq < F::new(2.0_f32) {
                    let t = F::new(2.0_f32) - bq;
                    let t4 = t * t * t * t;
                    let t5 = t4 * t;
                    let t6 = t5 * t;
                    blw = F::new(2.0_f32) * (F::new(0.125_f32) * t * t4
                        - F::new(0.05_f32) * (F::new(4.0_f32) - bq) * t5
                        + t6 / F::new(24.0_f32));
                }
                blw
            }) + extra
        } else {
            // Flat floor only (no terrain grid): the distance above y = 0.
            {
                let bq = ((yi.max(F::new(0.001_f32)) / h)).min(F::new(2.0_f32));
                let mut blw = F::new(0.0_f32);
                if bq < F::new(1.0_f32) {
                    let q2 = bq * bq;
                    let q3 = q2 * bq;
                    let q5 = q3 * q2;
                    let q6 = q5 * bq;
                    let fa1 = F::new(0.158333_f32) - F::new(0.275_f32) * bq;
                    let fa0 = F::new(-0.1666667_f32) * q3 + F::new(0.075_f32) * q5 - F::new(0.025_f32) * q6;
                    let fb = F::new(0.0916667_f32) - F::new(0.05_f32) * bq;
                    blw = F::new(2.0_f32) * (fa1 - fa0 + fb);
                } else if bq < F::new(2.0_f32) {
                    let t = F::new(2.0_f32) - bq;
                    let t4 = t * t * t * t;
                    let t5 = t4 * t;
                    let t6 = t5 * t;
                    blw = F::new(2.0_f32) * (F::new(0.125_f32) * t * t4
                        - F::new(0.05_f32) * (F::new(4.0_f32) - bq) * t5
                        + t6 / F::new(24.0_f32));
                }
                blw
            }
        };
        // Closed-box world walls (`BoundaryMode::Closed`) are boundaries too: their
        // deficit is added SEPARATELY (an exact plane, always a true half-space bound).
        // The old `d = min(d, dw)` folded the nearest wall into the primary distance,
        // which is right for walls alone but counts only ONE of the two truncations in
        // a wall+terrain corner (the pile there rested under-corrected).
        let below = if comptime![boundary == BoundaryMode::Closed] {
            let dw = xi.min(domain - xi).min(zi).min(domain - zi).max(F::new(0.001_f32));
            d + {
                let bq = ((dw / h)).min(F::new(2.0_f32));
                let mut blw = F::new(0.0_f32);
                if bq < F::new(1.0_f32) {
                    let q2 = bq * bq;
                    let q3 = q2 * bq;
                    let q5 = q3 * q2;
                    let q6 = q5 * bq;
                    let fa1 = F::new(0.158333_f32) - F::new(0.275_f32) * bq;
                    let fa0 = F::new(-0.1666667_f32) * q3 + F::new(0.075_f32) * q5 - F::new(0.025_f32) * q6;
                    let fb = F::new(0.0916667_f32) - F::new(0.05_f32) * bq;
                    blw = F::new(2.0_f32) * (fa1 - fa0 + fb);
                } else if bq < F::new(2.0_f32) {
                    let t = F::new(2.0_f32) - bq;
                    let t4 = t * t * t * t;
                    let t5 = t4 * t;
                    let t6 = t5 * t;
                    blw = F::new(2.0_f32) * (F::new(0.125_f32) * t * t4
                        - F::new(0.05_f32) * (F::new(4.0_f32) - bq) * t5
                        + t6 / F::new(24.0_f32));
                }
                blw
            }
        } else {
            d
        };
        // Sum of per-plane support deficits -> support fraction. The 0.25 floor caps
        // the worst legitimate case (a 90 deg corner: two walls at ~0 each contribute
        // ~0.5 -> c = 0.25, exact for the corner; the inclusion-exclusion overlap of
        // two planes is bounded by this cap, so steeper wedges stay finite).
        let corr = (F::new(1.0_f32) - below).max(F::new(0.25_f32));
        rho_eff = (rho + diffusion * diff) / corr;
    } else {
        rho_eff = rho + diffusion * diff;
    }
    // RAW summed density (pre-correction, pre-clamp): the free-surface/membrane key —
    // the film/surface shell has truncated support (raw < 0.95 rho0) while the
    // interior sums out to rho0, and the boundary-corrected value cannot tell the
    // difference (the correction bakes a thin film up to ~rho0).
    let raw_rho = rho + diffusion * diff;
    // Clamp at rho0: no negative (tensile) pressure. This avoids the classical WCSPH
    // pairwise tensile instability, which would otherwise collapse a column into a
    // monolayer (fluid "sticking" to itself).
    let ratio = rho_eff.max(rho0 * rho_min_frac) / rho0;
    let eos = b * (ratio.powf(gamma) - F::new(1.0_f32));
    let mut st = Vector::<F, Const<4>>::empty();
    st.insert(0usize, rho_eff);
    st.insert(1usize, eos);
    st.insert(2usize, F::new(0.0_f32));
    st.insert(3usize, F::new(0.0_f32));
    state[i] = st;
    let mut ca = Vector::<F, Const<4>>::empty();
    ca.insert(0usize, eos * (F::new(1.0_f32) / (rho_eff * rho_eff)));
    ca.insert(1usize, rho_eff);
    // Unclamped density fraction (boundary-corrected): the free-surface/membrane gate
    // for the cohesion force (see `compute_force`) — the bulk sits at >= ~1.0 and the
    // film/surface shell below, so a pair test on this keeps the tension in the skin
    // instead of squeezing the whole volume.
    ca.insert(2usize, raw_rho / rho0);
    // Curvature-gate flag (cache lane 3 is otherwise unused): 1 when the particle sits
    // in a surface cell whose heightfield kappa exceeds the cohesion gate threshold,
    // else 0. One-tick-old stream (computed at the end of the previous tick); the
    // cohesion pair test in `compute_force` reads it for free (same cache group as the
    // raw-density gate). The test path (curv_thresh == 0) never reads `surf`.
    if curv_thresh > F::new(0.0_f32) {
        let cell_inv_s = F::cast_from(surf_cells as f32) / domain;
        let sx = clamp(xi * cell_inv_s, F::new(0.0_f32), F::cast_from((surf_cells - 1) as f32));
        let sz = clamp(zi * cell_inv_s, F::new(0.0_f32), F::cast_from((surf_cells - 1) as f32));
        let si = usize::cast_from(sx) + surf_cells * usize::cast_from(sz);
        let sv = surf[si];
        let kx = sv.extract(0usize);
        let ky = sv.extract(1usize);
        let kz = sv.extract(2usize);
        if kx * kx + ky * ky + kz * kz > curv_thresh * curv_thresh {
            ca.insert(3usize, F::new(1.0_f32));
        } else {
            ca.insert(3usize, F::new(0.0_f32));
        }
    }
    cache[i] = ca;
}

/// Curvature-normalized surface-tension stream: reads the per-cell max-height field
/// (`surface_max`; the AIR interface — the same stream Phase 3 renders, so wall
/// truncation can never masquerade as a surface) and writes the per-cell inward-pull
/// vector `[tx, ty, tz, surf_height]` where (tx,ty,tz) = -kappa * n_hat (n_hat = the
/// outward air-side normal of the heightfield, kappa = mean curvature with a hill
/// positive: hills get a downward pull, dips an upward one, and a FLAT surface gets
/// exactly zero). `compute_force` applies `tension * w * (tx,ty,tz)` with w the
/// interface-skin depth weight, so the force is localized to the surface skin AND
/// zero in the bulk and on flat pools by construction. Central differences, clamped
/// one-sided at the domain edge (the world wall).
#[cube(launch_unchecked)]
pub(super) fn surface_curvature<F: Float + LaunchArg, I: Int + LaunchArg>(
    maxes: &[I],
    out: &mut [Vector<F, Const<4>>],
    cell_inv: F,
    cells: usize,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= cells * cells {
        terminate!();
    }
    let cx = i % cells;
    let cz = i / cells;
    let xm = if cx > 0 { cx - 1 } else { 0usize };
    let xp = if cx + 1 < cells { cx + 1 } else { cells - 1 };
    let zm = if cz > 0 { cz - 1 } else { 0usize };
    let zp = if cz + 1 < cells { cz + 1 } else { cells - 1 };
    let mm = F::new(0.001_f32);
    let hc = F::cast_from(usize::cast_from(maxes[cx + cz * cells])) * mm;
    let hxm = F::cast_from(usize::cast_from(maxes[xm + cz * cells])) * mm;
    let hxp = F::cast_from(usize::cast_from(maxes[xp + cz * cells])) * mm;
    let hzm = F::cast_from(usize::cast_from(maxes[cx + zm * cells])) * mm;
    let hzp = F::cast_from(usize::cast_from(maxes[cx + zp * cells])) * mm;
    let zx = (hxp - hxm) * F::new(0.5_f32) * cell_inv;
    let zz = (hzp - hzm) * F::new(0.5_f32) * cell_inv;
    let zxx = (hxp - F::new(2.0_f32) * hc + hxm) * cell_inv * cell_inv;
    let zzz = (hzp - F::new(2.0_f32) * hc + hzm) * cell_inv * cell_inv;
    let base = F::new(1.0_f32) + zx * zx + zz * zz;
    let kappa = -(zxx + zzz) / base.powf(F::new(1.5_f32));
    let s = base.sqrt();
    let mut ov = Vector::<F, Const<4>>::empty();
    ov.insert(0usize, kappa * zx / s);
    ov.insert(1usize, -kappa / s);
    ov.insert(2usize, kappa * zz / s);
    ov.insert(3usize, hc);
    out[i] = ov;
}

/// WCSPH accelerations: pressure gradient only (dense; viscosity added next).
#[cube(launch_unchecked)]
pub(super) fn compute_force<F: Float + LaunchArg, I: Int + LaunchArg>(
    pos: &[Vector<F, Const<4>>],
    vel: &[Vector<F, Const<4>>],
    // [p/rho², rho, 0, 0] per particle, written by `compute_density` right before.
    cache: &[Vector<F, Const<4>>],
    scan: &[I],
    list: &[I],
    acc: &mut [Vector<F, Const<4>>],
    // XSPH velocity increment (raw velocities; see the doc comment below). The force
    // pass already visits every in-support neighbor and reads vel[pj], so summing the
    // smoothing term here costs almost nothing — the old separate `xsph_pass` was a
    // third full sweep over the same 3x3x3 window (the largest single kernel at scale).
    delta: &mut [Vector<F, Const<4>>],
    h: F,
    h2: F,
    sigma: F,
    mass: F,
    alpha: F,
    speed_of_sound: F,
    xsph: F,
    cohesion: F,
    cell_inv: F,
    domain: F,
    cx: usize,
    cy: usize,
    cz: usize,
    num: usize,
    // Curvature tension (see `surface_curvature`): [tx, ty, tz, surf_y] per surface
    // cell, the tension coefficient, and the surface cells per axis (the surface grid
    // spans the whole domain, so cell size = domain / surf_cells). `surf` is a 1-element
    // dummy when `tension == 0` (the Rig never runs the surface stream).
    surf: &[Vector<F, Const<4>>],
    tension: F,
    curv_thresh: F,
    surf_cells: usize,
    // Grid y origin (m): pools settle below y = 0, which the old 0-origin grid
    // clamped into ONE cell layer (+40-60% tick cost for sunken water).
    grid_y0: F,
    // Comptime dispatch, same rationale as `compute_density`: the sweep shape
    // (`use_grid`) and the periodic wrap demand are fixed per launch.
    #[comptime] neighbor: NeighborSearch,
    #[comptime] boundary: BoundaryMode,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }
    let pv = pos[i];
    let xi = pv.extract(0usize);
    let yi = pv.extract(1usize);
    let zi = pv.extract(2usize);
    let cv = cache[i];
    let k_i = cv.extract(0usize);
    let rho_i = cv.extract(1usize);
    let own_raw = cv.extract(2usize);
    let own_curv = cv.extract(3usize);
    let vv = vel[i];
    let vxi = vv.extract(0usize);
    let vyi = vv.extract(1usize);
    let vzi = vv.extract(2usize);

    let support2 = F::new(4.0_f32) * h2;
    let mut ax = F::new(0.0_f32);
    let mut ay = F::new(0.0_f32);
    let mut az = F::new(0.0_f32);
    // XSPH: velocity-smoothed advection increment Σ m·w/ρ̄ · (v_j − v_i). Raw velocities
    // (the half-kicked v_j + a_j·dt/2 can't be read in-kernel — acc is being written, a
    // race; the raw form is Monaghan's standard XSPH). Momentum-conserving (antisymmetric
    // pairs), dissipative by design, tick-deterministic.
    let mut avx = F::new(0.0_f32);
    let mut avy = F::new(0.0_f32);
    let mut avz = F::new(0.0_f32);

    if comptime![neighbor == NeighborSearch::Dense] {
        for j in 0..num {
            if j != i {
                let pvj = pos[j];
                let mut dx = xi - pvj.extract(0usize);
                let mut dy = yi - pvj.extract(1usize);
                let mut dz = zi - pvj.extract(2usize);
                if comptime![boundary == BoundaryMode::FullPeriodic] {
                    let half = domain * F::new(0.5_f32);
                    if dx > half {
                        dx = dx - domain;
                    }
                    if dx < -half {
                        dx = dx + domain;
                    }
                    if dy > half {
                        dy = dy - domain;
                    }
                    if dy < -half {
                        dy = dy + domain;
                    }
                    if dz > half {
                        dz = dz - domain;
                    }
                    if dz < -half {
                        dz = dz + domain;
                    }
                }
                if comptime![boundary == BoundaryMode::PeriodicXZFloor] {
                    let half = domain * F::new(0.5_f32);
                    if dx > half {
                        dx = dx - domain;
                    }
                    if dx < -half {
                        dx = dx + domain;
                    }
                    if dz > half {
                        dz = dz - domain;
                    }
                    if dz < -half {
                        dz = dz + domain;
                    }
                }
                let r2 = dx * dx + dy * dy + dz * dz;
            if r2 < support2 && r2 > F::new(1e-12_f32) {
                let r = (r2).sqrt();
                let q = r / h;
                let mut dw_dq = F::new(0.0_f32);
                if q < F::new(1.0_f32) {
                    dw_dq = sigma * (F::new(-3.0_f32) * q + F::new(2.25_f32) * q * q);
                } else {
                    if q < F::new(2.0_f32) {
                        let t = F::new(2.0_f32) - q;
                        dw_dq = F::new(-0.75_f32) * sigma * t * t;
                    }
                }
                let grad_mag = dw_dq / h / r;
                let gx = dx * grad_mag;
                let gy = dy * grad_mag;
                let gz = dz * grad_mag;
                let cvj = cache[j];
                let k_j = cvj.extract(0usize);
                let rho_j = cvj.extract(1usize);
                let mut coeff = mass * (k_i + k_j);

                let vvj = vel[j];
                let vx = vxi - vvj.extract(0usize);
                let vy = vyi - vvj.extract(1usize);
                let vz = vzi - vvj.extract(2usize);
                let vdot = vx * dx + vy * dy + vz * dz;
                if vdot < F::new(0.0_f32) {
                    let rho_bar = (rho_i + rho_j) * F::new(0.5_f32);
                    let mu = h * vdot / (r2 + F::new(0.01_f32) * h2);
                    let pi = -alpha * speed_of_sound * mu / rho_bar;
                    coeff = coeff + mass * pi;
                }
                ax = ax - coeff * gx;
                ay = ay - coeff * gy;
                az = az - coeff * gz;
                if xsph > F::new(0.0_f32) {
                    let w = sigma * (F::new(1.0_f32) - F::new(1.5_f32) * q * q + F::new(0.75_f32) * q * q * q);
                    let f = mass * w / ((rho_i + rho_j) * F::new(0.5_f32));
                    avx = avx - f * vx;
                    avy = avy - f * vy;
                    avz = avz - f * vz;
                }
                // Free-surface/membrane gate: only pairs of density-deficient particles
                // (film/surface shell: RAW summed density < rho0 — see `compute_density`
                // cache[p+2]) interact — the bulk sits at ~rho0 and would otherwise get
                // squeezed (the drop-slam blob's full-surface pull slammed the EoS and
                // recoiled single particles).
                //
                // GRADIENT-based cohesion (Akinci): the pair force is proportional to
                // ∂W/∂r, which vanishes at r -> 0 (the kernel's own maximum) — the
                // W/r form is maximal AT CONTACT and fights the EoS spring at over-close
                // range (the settled-pool slingshots). The gradient peaks mid-range and
                // is zero exactly where the EoS is stiffest; the same `grad_mag` the
                // pressure force uses, so it costs nothing.
                if cohesion > F::new(0.0_f32)
                    && own_raw < F::new(0.95_f32)
                    && cvj.extract(2usize) < F::new(0.95_f32)
                    && (curv_thresh <= F::new(0.0_f32)
                        || own_curv > F::new(0.5_f32)
                        || cvj.extract(3usize) > F::new(0.5_f32))
                {
                    let f = cohesion * mass * mass * grad_mag;
                    ax = ax + f * dx;
                    ay = ay + f * dy;
                    az = az + f * dz;
                }
            }
        }
        }
    }
    if comptime![neighbor != NeighborSearch::Dense] {
        let x = clamp(
            xi * cell_inv,
            F::new(0.0_f32),
            F::cast_from((cx - 1) as f32),
        );
        let y = clamp(
            (yi - grid_y0) * cell_inv,
            F::new(0.0_f32),
            F::cast_from((cy - 1) as f32),
        );
        let z = clamp(
            zi * cell_inv,
            F::new(0.0_f32),
            F::cast_from((cz - 1) as f32),
        );
        let icx = usize::cast_from(x) as i32;
        let icy = usize::cast_from(y) as i32;
        let icz = usize::cast_from(z) as i32;

        for cdz in 0..3i32 {
            for cdy in 0..3i32 {
                {
                    let nr = icy + (cdy - 1);
                    let nh = icz + (cdz - 1);
                    if nr >= 0 && nr < cy as i32 && nh >= 0 && nh < cz as i32 {
                        // Row merge: the x-adjacent cells (icx-1..=icx+1, clamped) of a
                        // row are consecutive cell ids, so their particles form ONE
                        // contiguous range of the cell-ordered list — 9 range loops
                        // instead of 27, in the identical iteration order.
                        let x_lo = if icx > 0 { icx - 1 } else { 0i32 };
                        let x_hi = if icx + 1 < cx as i32 { icx + 1 } else { cx as i32 - 1 };
                        let row = cx * (nr as usize + cy * nh as usize);
                        let r_start = usize::cast_from(scan[row + x_lo as usize]);
                        let r_end = usize::cast_from(scan[row + x_hi as usize + 1]);
                        for k in r_start..r_end {
                            // Sorted data (`UniformGridSorted`, see `grid_reorder`):
                            // list is the identity, skip the indirection load.
                            let mut j = k;
                            if comptime![neighbor != NeighborSearch::UniformGridSorted] {
                                j = usize::cast_from(list[k]);
                            }
                            if j != i {
                                let pvj = pos[j];
                                let dx = xi - pvj.extract(0usize);
                                let dy = yi - pvj.extract(1usize);
                                let dz = zi - pvj.extract(2usize);
                                let r2 = dx * dx + dy * dy + dz * dz;
                                if r2 < support2 && r2 > F::new(1e-12_f32) {
                                    let r = (r2).sqrt();
                                    let q = r / h;
                                    let mut dw_dq = F::new(0.0_f32);
                                    if q < F::new(1.0_f32) {
                                        dw_dq = sigma * (F::new(-3.0_f32) * q + F::new(2.25_f32) * q * q);
                                    } else {
                                        if q < F::new(2.0_f32) {
                                            let t = F::new(2.0_f32) - q;
                                            dw_dq = F::new(-0.75_f32) * sigma * t * t;
                                        }
                                    }
                                    let grad_mag = dw_dq / h / r;
                                    let gx = dx * grad_mag;
                                    let gy = dy * grad_mag;
                                    let gz = dz * grad_mag;
                                    let cvj = cache[j];
                                    let k_j = cvj.extract(0usize);
                                    let rho_j = cvj.extract(1usize);
                                    let mut coeff = mass * (k_i + k_j);

                                    let vvj = vel[j];
                                    let vx = vxi - vvj.extract(0usize);
                                    let vy = vyi - vvj.extract(1usize);
                                    let vz = vzi - vvj.extract(2usize);
                                    let vdot = vx * dx + vy * dy + vz * dz;
                                    if vdot < F::new(0.0_f32) {
                                        let rho_bar = (rho_i + rho_j) * F::new(0.5_f32);
                                        let mu = h * vdot / (r2 + F::new(0.01_f32) * h2);
                                        let pi = -alpha * speed_of_sound * mu / rho_bar;
                                        coeff = coeff + mass * pi;
                                    }
                                    ax = ax - coeff * gx;
                                    ay = ay - coeff * gy;
                                    az = az - coeff * gz;
                                    if xsph > F::new(0.0_f32) {
                                        let w = sigma * (F::new(1.0_f32) - F::new(1.5_f32) * q * q + F::new(0.75_f32) * q * q * q);
                                        let f = mass * w / ((rho_i + rho_j) * F::new(0.5_f32));
                                        avx = avx - f * vx;
                                        avy = avy - f * vy;
                                        avz = avz - f * vz;
                                    }
                                    // Free-surface/membrane gate + gradient form (dense loop).
                                    if cohesion > F::new(0.0_f32)
                                        && own_raw < F::new(0.95_f32)
                                        && cvj.extract(2usize) < F::new(0.95_f32)
                                        && (curv_thresh <= F::new(0.0_f32)
                                            || own_curv > F::new(0.5_f32)
                                            || cvj.extract(3usize) > F::new(0.5_f32))
                                    {
                                        let f = cohesion * mass * mass * grad_mag;
                                        ax = ax + f * dx;
                                        ay = ay + f * dy;
                                        az = az + f * dz;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Curvature-normalized surface tension: a per-particle body force (NO pair work —
    // the kappa/normal lives in the per-cell stream). Pulls the interface skin toward
    // the curvature center; kappa of a flat heightfield is exactly 0, so flat pools
    // receive NO force (the property pair cohesion lacks — see the film diagnostic).
    // w = interface-skin weight (1 at the surface, fading over ~1.5h below it): the
    // force is localized to the top skin of each column and zero in the bulk.
    if tension > F::new(0.0_f32) {
        let cell_inv_s = F::cast_from(surf_cells as f32) / domain;
        let sx = clamp(xi * cell_inv_s, F::new(0.0_f32), F::cast_from((surf_cells - 1) as f32));
        let sz = clamp(zi * cell_inv_s, F::new(0.0_f32), F::cast_from((surf_cells - 1) as f32));
        let si = usize::cast_from(sx) + surf_cells * usize::cast_from(sz);
        let sv = surf[si];
        let depth = sv.extract(3usize) - yi;
        let w = if depth <= F::new(0.0_f32) {
            F::new(1.0_f32)
        } else {
            (F::new(1.0_f32) - depth / (F::new(1.5_f32) * h)).max(F::new(0.0_f32))
        };
        let f = tension * w;
        ax = ax + f * sv.extract(0usize);
        ay = ay + f * sv.extract(1usize);
        az = az + f * sv.extract(2usize);
    }

    let mut av = Vector::<F, Const<4>>::empty();
    av.insert(0usize, ax);
    av.insert(1usize, ay);
    av.insert(2usize, az);
    av.insert(3usize, F::new(0.0_f32));
    acc[i] = av;
    let mut dv = Vector::<F, Const<4>>::empty();
    dv.insert(0usize, avx);
    dv.insert(1usize, avy);
    dv.insert(2usize, avz);
    dv.insert(3usize, F::new(0.0_f32));
    delta[i] = dv;
}

/// Velocity-Verlet half step + boundary contact. Gravity is applied here (y-down is
/// negative). `vel_half = vel + (acc - g)*dt/2`, `pos_new = pos + vel_half*dt`, with
/// world walls and heightfield-terrain push-out + normal projection. `delta` is the
/// XSPH velocity increment from the merged force pass (applied only when `xsph > 0`).
#[cube(launch_unchecked)]
pub(super) fn integrate_half<F: Float + LaunchArg>(
    pos_in: &[Vector<F, Const<4>>],
    vel_in: &[Vector<F, Const<4>>],
    acc_in: &[Vector<F, Const<4>>],
    delta: &[Vector<F, Const<4>>],
    pos_out: &mut [Vector<F, Const<4>>],
    vel_half: &mut [Vector<F, Const<4>>],
    terrain: &[F],
    dt: F,
    gravity: F,
    domain_size: F,
    friction: F,
    xsph: F,
    h: F,
    tx: usize,
    ty: usize,
    num: usize,
    // Comptime: the boundary model never changes at runtime; the selected branch is the
    // only code compiled into the specialized kernel.
    #[comptime] boundary: BoundaryMode,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }

    let pi = pos_in[i];
    let vi = vel_in[i];
    let ai = acc_in[i];
    let di = delta[i];
    let ht = dt * F::new(0.5_f32);
    let mut vx = vi.extract(0usize) + ai.extract(0usize) * ht;
    let mut vy = vi.extract(1usize) + (ai.extract(1usize) - gravity) * ht;
    let mut vz = vi.extract(2usize) + ai.extract(2usize) * ht;

    // XSPH (Monaghan): advect with the velocity-smoothed v-bar. The neighbor sum is
    // folded into the force pass (raw velocities — see `compute_force`); here the
    // precomputed increment is applied, guarded so a stale/zero delta is inert when
    // xsph == 0.
    if xsph > F::new(0.0_f32) {
        vx = vx + xsph * di.extract(0usize);
        vy = vy + xsph * di.extract(1usize);
        vz = vz + xsph * di.extract(2usize);
    }

    let mut x = pi.extract(0usize) + vx * dt;
    let mut y = pi.extract(1usize) + vy * dt;
    let mut z = pi.extract(2usize) + vz * dt;

    if comptime![boundary == BoundaryMode::FullPeriodic] {
        // Wrap into [0, domain) on all axes; no walls, no terrain, no friction.
        x = x - domain_size * (x / domain_size).floor();
        y = y - domain_size * (y / domain_size).floor();
        z = z - domain_size * (z / domain_size).floor();
    } else {
    if comptime![boundary == BoundaryMode::PeriodicXZFloor] {
        // Periodic x/z with a hard floor. The contact stand-off is half a particle
        // spacing (s = h/1.3): a layer resting ON the wall plane (y=0) would double-count
        // with its own mirror ghost (the classic MPM resolution requires the equilibrium
        // stand-off instead of a hard plane).
        x = x - domain_size * (x / domain_size).floor();
        z = z - domain_size * (z / domain_size).floor();
        let floor_rest = F::new(0.5_f32) * (h / F::new(1.3_f32));
        if y < floor_rest {
            y = floor_rest;
            if vy < F::new(0.0_f32) {
                vy = F::new(0.0_f32);
            }
            let damp = (F::new(1.0_f32) - friction * dt).max(F::new(0.0_f32));
            vx = vx * damp;
            vz = vz * damp;
        }
    } else {
    // World walls (closed box). The clamp uses the SAME stand-off as the periodic
    // floor: a layer resting exactly ON the wall plane (z = domain_size) has its
    // renormalization distance collapse to d = 0 -> c(0) = 0.5 -> density x2 -> EoS
    // eruption of the pile (measured rho 1.5 rho0, p ~ 1 MPa at the corner).
    let floor_rest = F::new(0.5_f32) * (h / F::new(1.3_f32));
    if x < floor_rest {
        x = floor_rest;
        vx = F::new(0.0_f32);
    }
    if x > domain_size - floor_rest {
        x = domain_size - floor_rest;
        vx = F::new(0.0_f32);
    }
    if z < floor_rest {
        z = floor_rest;
        vz = F::new(0.0_f32);
    }
    if z > domain_size - floor_rest {
        z = domain_size - floor_rest;
        vz = F::new(0.0_f32);
    }

    // Terrain: bilinear height and gradient at (x, z).
    let th = domain_size / F::cast_from(tx as f32);
    let fx = x / th;
    let fz = z / th;
    let frac_x = clamp(fx - fx.floor(), F::new(0.0_f32), F::new(1.0_f32));
    let frac_z = clamp(fz - fz.floor(), F::new(0.0_f32), F::new(1.0_f32));
    let x0 = usize::cast_from(clamp(fx, F::new(0.0_f32), F::cast_from((tx - 1) as f32)));
    let x1 = usize::cast_from(clamp(
        fx + F::new(1.0_f32),
        F::new(0.0_f32),
        F::cast_from((tx - 1) as f32),
    ));
    let z0 = usize::cast_from(clamp(fz, F::new(0.0_f32), F::cast_from((ty - 1) as f32)));
    let z1 = usize::cast_from(clamp(
        fz + F::new(1.0_f32),
        F::new(0.0_f32),
        F::cast_from((ty - 1) as f32),
    ));

    let b00 = terrain[x0 + z0 * tx];
    let b10 = terrain[x1 + z0 * tx];
    let b01 = terrain[x0 + z1 * tx];
    let b11 = terrain[x1 + z1 * tx];

    let b = b00 * (F::new(1.0_f32) - frac_x) * (F::new(1.0_f32) - frac_z)
        + b10 * frac_x * (F::new(1.0_f32) - frac_z)
        + b01 * (F::new(1.0_f32) - frac_x) * frac_z
        + b11 * frac_x * frac_z;

    let gx = (b10 - b00) / th;
    let gz = (b01 - b00) / th;

    let eps = F::new(0.001_f32);
    let pen = b + eps - y;
    if pen > F::new(0.0_f32) {
        // Surface normal (y-up).
        let nx = -F::new(2.0_f32) * gx;
        let nz = -F::new(2.0_f32) * gz;
        let n_mag = (nx * nx + F::new(1.0_f32) + nz * nz).sqrt();
        let nx = nx / n_mag;
        let ny = F::new(1.0_f32) / n_mag;
        let nz = nz / n_mag;

        // SHALLOW penetration: push along the normal at up to 0.1 m/step (fast
        // absorption of slamming/compression; normal transient penetrations stay far
        // below that) and reflect the normal velocity.
        //
        // DEEP burial (pen >= 2 particle spacings -- e.g. water spawned or terrain
        // edited into the solid): RESCUE straight up to the local surface with zero
        // vertical velocity. Capped-normal pushes make buried particles swim through
        // the fluid at up to 24 m/s (0.1 m/step displacement cap) and a full normal
        // projection can deposit them INSIDE the pool (overlap shock -> 139 m/s); the
        // rescue reassembles them on the surface, where they fall/slide back into the
        // fluid. (A vertical-only push stays wrong ONLY for shallow penetration:
        // sliding particles would pop on top of steep faces -- hence the two regimes.)
        let deep = F::new(2.0_f32) * (h / F::new(1.3_f32));
        if pen > deep {
            y = b + F::new(0.5_f32) * (h / F::new(1.3_f32));
            vy = F::new(0.0_f32);
        } else {
            let push = pen.min(F::new(0.1_f32));
            x = x + push * nx;
            y = y + push * ny;
            z = z + push * nz;

            let vn = vx * nx + vy * ny + vz * nz;
            if vn < F::new(0.0_f32) {
                vx = vx - vn * nx;
                vy = vy - vn * ny;
                vz = vz - vn * nz;
            }
        }
        let damp = (F::new(1.0_f32) - friction * dt).max(F::new(0.0_f32));
        vx = vx * damp;
        vy = vy * damp;
        vz = vz * damp;
    }
    }
    }

    // NaN positions would poison the neighbor grid and every later read; keep the
    // pre-step position if a component went non-finite (the velocity guard in
    // `finish_verlet` already zeroes the blast).
    if !(x - x == F::new(0.0_f32)) {
        x = pi.extract(0usize);
    }
    if !(y - y == F::new(0.0_f32)) {
        y = pi.extract(1usize);
    }
    if !(z - z == F::new(0.0_f32)) {
        z = pi.extract(2usize);
    }
    let mut po = Vector::<F, Const<4>>::empty();
    po.insert(0usize, x);
    po.insert(1usize, y);
    po.insert(2usize, z);
    // w = particle id (carried through the cell-order sort, see `grid_reorder`).
    po.insert(3usize, pi.extract(3usize));
    pos_out[i] = po;
    let mut vh = Vector::<F, Const<4>>::empty();
    vh.insert(0usize, vx);
    vh.insert(1usize, vy);
    vh.insert(2usize, vz);
    vh.insert(3usize, F::new(0.0_f32));
    vel_half[i] = vh;
}

/// `integrate_half` fused with the PREVIOUS substep's `finish_verlet` half-kick. Both
/// kicks use the same `acc` — the previous end-of-step force, which is exactly what the
/// previous finish added and what this substep's half-kick reuses — so the velocity
/// update is two sequential `+ acc * ht` adds: bit-identical to `finish_verlet(k)`
/// immediately followed by `integrate_half(k+1)` (same operands, same add order, same
/// guard point between them). Also performs the delta-SPH staging
/// (`rho_prev[i] = state[i]` of the previous substep's density — the per-particle copy
/// `finish_verlet_copy_rho` used to do after the previous force; the upcoming density
/// pass reads `rho_prev` only after this kernel completes, queue-ordered). This folds
/// one elementwise dispatch per tick (4 finish launches -> 1, and only the LAST
/// substep's finish still runs separately, since there is no next integrate to fold
/// into).
#[cube(launch_unchecked)]
pub(super) fn integrate_half_finish<F: Float + LaunchArg>(
    pos_in: &[Vector<F, Const<4>>],
    vel_in: &[Vector<F, Const<4>>],
    acc_in: &[Vector<F, Const<4>>],
    delta: &[Vector<F, Const<4>>],
    pos_out: &mut [Vector<F, Const<4>>],
    vel_half: &mut [Vector<F, Const<4>>],
    terrain: &[F],
    prev_state: &[Vector<F, Const<4>>],
    rho_prev: &mut [F],
    dt: F,
    gravity: F,
    domain_size: F,
    friction: F,
    xsph: F,
    h: F,
    tx: usize,
    ty: usize,
    num: usize,
    // Comptime: the boundary model never changes at runtime; the selected branch is the
    // only code compiled into the specialized kernel.
    #[comptime] boundary: BoundaryMode,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }

    let pi = pos_in[i];
    let vi = vel_in[i];
    let ai = acc_in[i];
    let di = delta[i];
    let ht = dt * F::new(0.5_f32);
    // (1) Previous substep's finish: `vel += (acc - g) * dt/2` — the same first add the
    // two-kernel sequence performed at the end of the previous substep.
    let mut vx = vi.extract(0usize) + ai.extract(0usize) * ht;
    let mut vy = vi.extract(1usize) + (ai.extract(1usize) - gravity) * ht;
    let mut vz = vi.extract(2usize) + ai.extract(2usize) * ht;
    // Blast containment (identical to `finish_verlet`): kill NaN, cap |v| at 40 m/s.
    if !(vx - vx == F::new(0.0_f32)) {
        vx = F::new(0.0_f32);
    }
    if !(vy - vy == F::new(0.0_f32)) {
        vy = F::new(0.0_f32);
    }
    if !(vz - vz == F::new(0.0_f32)) {
        vz = F::new(0.0_f32);
    }
    let vm2 = vx * vx + vy * vy + vz * vz;
    let v_max2 = F::new(1600.0_f32);
    if vm2 > v_max2 {
        let scale = F::new(40.0_f32) / vm2.sqrt();
        vx = vx * scale;
        vy = vy * scale;
        vz = vz * scale;
    }
    // (2) This substep's half kick: `vel += (acc - g) * dt/2` (the SAME acc).
    vx = vx + ai.extract(0usize) * ht;
    vy = vy + (ai.extract(1usize) - gravity) * ht;
    vz = vz + ai.extract(2usize) * ht;

    // XSPH (Monaghan): advect with the velocity-smoothed v-bar. The neighbor sum is
    // folded into the force pass (raw velocities — see `compute_force`); here the
    // precomputed increment is applied, guarded so a stale/zero delta is inert when
    // xsph == 0.
    if xsph > F::new(0.0_f32) {
        vx = vx + xsph * di.extract(0usize);
        vy = vy + xsph * di.extract(1usize);
        vz = vz + xsph * di.extract(2usize);
    }

    let mut x = pi.extract(0usize) + vx * dt;
    let mut y = pi.extract(1usize) + vy * dt;
    let mut z = pi.extract(2usize) + vz * dt;

    if comptime![boundary == BoundaryMode::FullPeriodic] {
        // Wrap into [0, domain) on all axes; no walls, no terrain, no friction.
        x = x - domain_size * (x / domain_size).floor();
        y = y - domain_size * (y / domain_size).floor();
        z = z - domain_size * (z / domain_size).floor();
    } else {
    if comptime![boundary == BoundaryMode::PeriodicXZFloor] {
        // Periodic x/z with a hard floor. The contact stand-off is half a particle
        // spacing (s = h/1.3): a layer resting ON the wall plane (y=0) would double-count
        // with its own mirror ghost (the classic MPM resolution requires the equilibrium
        // stand-off instead of a hard plane).
        x = x - domain_size * (x / domain_size).floor();
        z = z - domain_size * (z / domain_size).floor();
        let floor_rest = F::new(0.5_f32) * (h / F::new(1.3_f32));
        if y < floor_rest {
            y = floor_rest;
            if vy < F::new(0.0_f32) {
                vy = F::new(0.0_f32);
            }
            let damp = (F::new(1.0_f32) - friction * dt).max(F::new(0.0_f32));
            vx = vx * damp;
            vz = vz * damp;
        }
    } else {
    // World walls (closed box). The clamp uses the SAME stand-off as the periodic
    // floor: a layer resting exactly ON the wall plane (z = domain_size) has its
    // renormalization distance collapse to d = 0 -> c(0) = 0.5 -> density x2 -> EoS
    // eruption of the pile (measured rho 1.5 rho0, p ~ 1 MPa at the corner).
    let floor_rest = F::new(0.5_f32) * (h / F::new(1.3_f32));
    if x < floor_rest {
        x = floor_rest;
        vx = F::new(0.0_f32);
    }
    if x > domain_size - floor_rest {
        x = domain_size - floor_rest;
        vx = F::new(0.0_f32);
    }
    if z < floor_rest {
        z = floor_rest;
        vz = F::new(0.0_f32);
    }
    if z > domain_size - floor_rest {
        z = domain_size - floor_rest;
        vz = F::new(0.0_f32);
    }

    // Terrain: bilinear height and gradient at (x, z).
    let th = domain_size / F::cast_from(tx as f32);
    let fx = x / th;
    let fz = z / th;
    let frac_x = clamp(fx - fx.floor(), F::new(0.0_f32), F::new(1.0_f32));
    let frac_z = clamp(fz - fz.floor(), F::new(0.0_f32), F::new(1.0_f32));
    let x0 = usize::cast_from(clamp(fx, F::new(0.0_f32), F::cast_from((tx - 1) as f32)));
    let x1 = usize::cast_from(clamp(
        fx + F::new(1.0_f32),
        F::new(0.0_f32),
        F::cast_from((tx - 1) as f32),
    ));
    let z0 = usize::cast_from(clamp(fz, F::new(0.0_f32), F::cast_from((ty - 1) as f32)));
    let z1 = usize::cast_from(clamp(
        fz + F::new(1.0_f32),
        F::new(0.0_f32),
        F::cast_from((ty - 1) as f32),
    ));

    let b00 = terrain[x0 + z0 * tx];
    let b10 = terrain[x1 + z0 * tx];
    let b01 = terrain[x0 + z1 * tx];
    let b11 = terrain[x1 + z1 * tx];

    let b = b00 * (F::new(1.0_f32) - frac_x) * (F::new(1.0_f32) - frac_z)
        + b10 * frac_x * (F::new(1.0_f32) - frac_z)
        + b01 * (F::new(1.0_f32) - frac_x) * frac_z
        + b11 * frac_x * frac_z;

    let gx = (b10 - b00) / th;
    let gz = (b01 - b00) / th;

    let eps = F::new(0.001_f32);
    let pen = b + eps - y;
    if pen > F::new(0.0_f32) {
        // Surface normal (y-up).
        let nx = -F::new(2.0_f32) * gx;
        let nz = -F::new(2.0_f32) * gz;
        let n_mag = (nx * nx + F::new(1.0_f32) + nz * nz).sqrt();
        let nx = nx / n_mag;
        let ny = F::new(1.0_f32) / n_mag;
        let nz = nz / n_mag;

        // SHALLOW penetration: push along the normal at up to 0.1 m/step (fast
        // absorption of slamming/compression; normal transient penetrations stay far
        // below that) and reflect the normal velocity.
        //
        // DEEP burial (pen >= 2 particle spacings -- e.g. water spawned or terrain
        // edited into the solid): RESCUE straight up to the local surface with zero
        // vertical velocity. Capped-normal pushes make buried particles swim through
        // the fluid at up to 24 m/s (0.1 m/step displacement cap) and a full normal
        // projection can deposit them INSIDE the pool (overlap shock -> 139 m/s); the
        // rescue reassembles them on the surface, where they fall/slide back into the
        // fluid. (A vertical-only push stays wrong ONLY for shallow penetration:
        // sliding particles would pop on top of steep faces -- hence the two regimes.)
        let deep = F::new(2.0_f32) * (h / F::new(1.3_f32));
        if pen > deep {
            y = b + F::new(0.5_f32) * (h / F::new(1.3_f32));
            vy = F::new(0.0_f32);
        } else {
            let push = pen.min(F::new(0.1_f32));
            x = x + push * nx;
            y = y + push * ny;
            z = z + push * nz;

            let vn = vx * nx + vy * ny + vz * nz;
            if vn < F::new(0.0_f32) {
                vx = vx - vn * nx;
                vy = vy - vn * ny;
                vz = vz - vn * nz;
            }
        }
        let damp = (F::new(1.0_f32) - friction * dt).max(F::new(0.0_f32));
        vx = vx * damp;
        vy = vy * damp;
        vz = vz * damp;
    }
    }
    }

    // NaN positions would poison the neighbor grid and every later read; keep the
    // pre-step position if a component went non-finite (the velocity guard in
    // `finish_verlet` already zeroes the blast).
    if !(x - x == F::new(0.0_f32)) {
        x = pi.extract(0usize);
    }
    if !(y - y == F::new(0.0_f32)) {
        y = pi.extract(1usize);
    }
    if !(z - z == F::new(0.0_f32)) {
        z = pi.extract(2usize);
    }
    let mut po = Vector::<F, Const<4>>::empty();
    po.insert(0usize, x);
    po.insert(1usize, y);
    po.insert(2usize, z);
    // w = particle id (carried through the cell-order sort, see `grid_reorder`).
    po.insert(3usize, pi.extract(3usize));
    pos_out[i] = po;
    let mut vh = Vector::<F, Const<4>>::empty();
    vh.insert(0usize, vx);
    vh.insert(1usize, vy);
    vh.insert(2usize, vz);
    vh.insert(3usize, F::new(0.0_f32));
    vel_half[i] = vh;
    // delta-SPH staging (the copy `finish_verlet_copy_rho` used to do for the PREVIOUS
    // substep's density; dead when diffusion == 0, where `compute_density` guards its
    // `rho_prev` loads).
    let p = i * 4;
    rho_prev[p] = prev_state[i].extract(0usize);
}

/// Velocity-Verlet completion: `vel += (acc - g) * dt/2` (in place; each particle only
/// touches its own slot).
#[cube(launch_unchecked)]
pub(super) fn finish_verlet<F: Float + LaunchArg>(
    vel: &mut [Vector<F, Const<4>>],
    acc: &[Vector<F, Const<4>>],
    dt: F,
    gravity: F,
    num: usize,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }
    let ht = dt * F::new(0.5_f32);
    let vi = vel[i];
    let ai = acc[i];
    let mut vx = vi.extract(0usize) + ai.extract(0usize) * ht;
    let mut vy = vi.extract(1usize) + (ai.extract(1usize) - gravity) * ht;
    let mut vz = vi.extract(2usize) + ai.extract(2usize) * ht;
    // Blast containment: a parameter-induced instability can produce absurd or NaN
    // velocities (a NaN poisons every pair sum it enters; a 1e6 m/s particle stays
    // off-map for minutes and keeps the surface/splat streams saturated). Kill NaN
    // and cap |v| at 40 m/s — above every test-validated velocity (the drop-slam
    // transient is ~38 m/s, free fall ~20), so the battery is untouched; the escape
    // stays bounded and the render streams sane.
    if !(vx - vx == F::new(0.0_f32)) {
        vx = F::new(0.0_f32);
    }
    if !(vy - vy == F::new(0.0_f32)) {
        vy = F::new(0.0_f32);
    }
    if !(vz - vz == F::new(0.0_f32)) {
        vz = F::new(0.0_f32);
    }
    let vm2 = vx * vx + vy * vy + vz * vz;
    let v_max2 = F::new(1600.0_f32);
    if vm2 > v_max2 {
        let scale = F::new(40.0_f32) / vm2.sqrt();
        vx = vx * scale;
        vy = vy * scale;
        vz = vz * scale;
    }
    let mut vout = Vector::<F, Const<4>>::empty();
    vout.insert(0usize, vx);
    vout.insert(1usize, vy);
    vout.insert(2usize, vz);
    vout.insert(3usize, F::new(0.0_f32));
    vel[i] = vout;
}

/// [`finish_verlet`] fused with the `rho_prev` copy (the only other consumer of `state`
/// between substeps). Both sides are per-particle and independent, so one launch serves
/// both: `v^{n+1}` complete AND the latest density staged for the next pass.
#[cube(launch_unchecked)]
pub(super) fn finish_verlet_copy_rho<F: Float + LaunchArg>(
    vel: &mut [Vector<F, Const<4>>],
    acc: &[Vector<F, Const<4>>],
    state: &[Vector<F, Const<4>>],
    rho_prev: &mut [F],
    dt: F,
    gravity: F,
    num: usize,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }
    let p = i * 4;
    let ht = dt * F::new(0.5_f32);
    let vi = vel[i];
    let ai = acc[i];
    let mut vx = vi.extract(0usize) + ai.extract(0usize) * ht;
    let mut vy = vi.extract(1usize) + (ai.extract(1usize) - gravity) * ht;
    let mut vz = vi.extract(2usize) + ai.extract(2usize) * ht;
    // Blast containment (see `finish_verlet`).
    if !(vx - vx == F::new(0.0_f32)) {
        vx = F::new(0.0_f32);
    }
    if !(vy - vy == F::new(0.0_f32)) {
        vy = F::new(0.0_f32);
    }
    if !(vz - vz == F::new(0.0_f32)) {
        vz = F::new(0.0_f32);
    }
    let vm2 = vx * vx + vy * vy + vz * vz;
    let v_max2 = F::new(1600.0_f32);
    if vm2 > v_max2 {
        let scale = F::new(40.0_f32) / vm2.sqrt();
        vx = vx * scale;
        vy = vy * scale;
        vz = vz * scale;
    }
    let mut vout = Vector::<F, Const<4>>::empty();
    vout.insert(0usize, vx);
    vout.insert(1usize, vy);
    vout.insert(2usize, vz);
    vout.insert(3usize, F::new(0.0_f32));
    vel[i] = vout;
    rho_prev[p] = state[i].extract(0usize);
}

// ---------------------------------------------------------------------------
// Debug splat (as in Phase 1)
// ---------------------------------------------------------------------------

/// Zero out the integer per-cell counters (one launch, one workgroup thread per cell).
#[cube(launch_unchecked)]
pub(super) fn splat_clear<I: Int + LaunchArg>(splat: &mut [I], cells: usize) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= cells * cells {
        terminate!();
    }
    splat[i] = I::new(0);
}

/// Scatter particles into cells: increment the per-cell counter with an integer atomic.
#[cube(launch_unchecked)]
pub(super) fn particle_to_splat<I: Int + LaunchArg, F: Float + LaunchArg>(
    pos: &[Vector<F, Const<4>>],
    atomics: &[Atomic<I>],
    domain_size: F,
    cells: F,
    num: usize,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }
    let pv = pos[i];
    let x = pv.extract(0usize);
    let z = pv.extract(2usize);

    let cx = clamp(
        x / domain_size * cells,
        F::new(0.0_f32),
        cells - F::new(1.0_f32),
    );
    let cz = clamp(
        z / domain_size * cells,
        F::new(0.0_f32),
        cells - F::new(1.0_f32),
    );
    let cell = usize::cast_from(cx) + usize::cast_from(cz) * usize::cast_from(cells);
    atomics[cell].fetch_add(I::new(1));
}

/// Convert per-cell counts into the `R32Float` texel stream shown by the overlay
/// ([min(count / scale, 1)]).
#[cube(launch_unchecked)]
pub(super) fn counts_to_texels<I: Int + LaunchArg, F: Float + LaunchArg>(
    counts: &[I],
    texels: &mut [F],
    scale: F,
    cells: usize,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= cells * cells {
        terminate!();
    }
    let v = clamp(
        F::cast_from(counts[i]) / scale,
        F::new(0.0_f32),
        F::new(1.0_f32),
    );
    texels[i] = v;
}

/// Phase 3 surface kernels: per-cell maximum particle height on a 2D cell grid.
///
/// Height is encoded as `u32(f32::min(y, ...) * 1000)` (mm resolution) so the atomic
/// max can use integer atomics (float atomics are rejected by naga/wgpu-30). The
/// PHYSICS stream (`surface_max`, y clamped >= 0) feeds the curvature/tension force and
/// keeps its original absolute encoding; the RENDER stream (`surface_max_full`) uses an
/// offset encoding (`(y - SURFACE_MIN_Y) * 1000`) so pools below y=0 remain visible.
pub(super) const SURFACE_MIN_Y: f32 = -8.0;

#[cube(launch_unchecked)]
pub(super) fn surface_clear<I: Int + LaunchArg>(
    maxes: &mut [I],
    maxes_full: &mut [I],
    n: usize,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i < n {
        maxes[i] = I::new(0);
        maxes_full[i] = I::new(0);
    }
}

#[cube(launch_unchecked)]
pub(super) fn particle_to_surface<F: Float + LaunchArg, I: Int + LaunchArg>(
    pos: &[Vector<F, Const<4>>],
    maxes: &[Atomic<I>],
    maxes_full: &[Atomic<I>],
    domain_size: F,
    cells: usize,
    num: usize,
    // Height ceiling: the surface stream must only ever see the POOL's height range.
    // (1) An escaped/flying particle (|v| up to the 40 m/s blast cap) at y = hundreds of
    // meters would otherwise plant a 10^5-mm cell: the Phase-3 surface plane's triangles
    // around it stretch into GIANT persistent spikes (the user's "elongated particles"),
    // and the curvature stream sees a fake kappa ~ 10^3, so the tension force kicks the
    // pool skin below it — the escape poisons BOTH the render and the physics. (2) A
    // below-sea-level particle (terrain valleys go to -2 m) would cast f32 -> u32
    // negative and WRAP (4.29e9 mm) — the same spike. The ceiling = the sim's own Y-cap
    // (`max_particle_height + 2h`), so the stream's domain matches the grid's.
    // The render stream's floor is `surf_min` (SURFACE_MIN_Y) instead of 0, so below-
    // zero pools keep their height (the y >= 0 clamp erased them: the "settled pools
    // disappear" bug).
    max_height: F,
    surf_min: F,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= num {
        terminate!();
    }
    let pv = pos[i];
    let x = clamp(
        pv.extract(0usize) / domain_size * F::cast_from(cells as f32),
        F::new(0.0_f32),
        F::cast_from((cells - 1) as f32),
    );
    let z = clamp(
        pv.extract(2usize) / domain_size * F::cast_from(cells as f32),
        F::new(0.0_f32),
        F::cast_from((cells - 1) as f32),
    );
    let cell = usize::cast_from(x) + usize::cast_from(z) * cells;
    let y_phys = pv.extract(1usize).max(F::new(0.0_f32)).min(max_height);
    let enc = I::cast_from(y_phys * F::new(1000.0_f32));
    maxes[cell].fetch_max(enc);
    let y_full = pv.extract(1usize).max(surf_min).min(max_height);
    let enc_full = I::cast_from((y_full - surf_min) * F::new(1000.0_f32));
    maxes_full[cell].fetch_max(enc_full);
}

/// 3x3 maximum (upper envelope) of the render stream: every cell that touches the
/// water's footprint gets the neighborhood's highest height, so the surface plane
/// extends one cell PAST the waterline at the pool edge's level. The terrain then
/// depth-clips the plane, defining the visible shoreline by geometry (a crisp, stable
/// waterline) instead of the data edge (whose per-cell flips made the rim "snap").
/// The physics/curvature stream deliberately stays undilated (morphology would change
/// the tension force's surface).
#[cube(launch_unchecked)]
pub(super) fn surface_dilate<I: Int + LaunchArg>(src: &[I], out: &mut [I], cells: usize) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= cells * cells {
        terminate!();
    }
    let cx = i % cells;
    let cz = i / cells;
    let xm = if cx > 0 { cx - 1 } else { 0usize };
    let xp = if cx + 1 < cells { cx + 1 } else { cells - 1 };
    let zm = if cz > 0 { cz - 1 } else { 0usize };
    let zp = if cz + 1 < cells { cz + 1 } else { cells - 1 };
    // usize comparisons (already proven in-kernel; generic-I min/max is not).
    let mut m = usize::cast_from(src[cx + cz * cells]);
    let v0 = usize::cast_from(src[xm + cz * cells]);
    if v0 > m {
        m = v0;
    }
    let v1 = usize::cast_from(src[xp + cz * cells]);
    if v1 > m {
        m = v1;
    }
    let v2 = usize::cast_from(src[cx + zm * cells]);
    if v2 > m {
        m = v2;
    }
    let v3 = usize::cast_from(src[cx + zp * cells]);
    if v3 > m {
        m = v3;
    }
    let v4 = usize::cast_from(src[xm + zm * cells]);
    if v4 > m {
        m = v4;
    }
    let v5 = usize::cast_from(src[xp + zm * cells]);
    if v5 > m {
        m = v5;
    }
    let v6 = usize::cast_from(src[xm + zp * cells]);
    if v6 > m {
        m = v6;
    }
    let v7 = usize::cast_from(src[xp + zp * cells]);
    if v7 > m {
        m = v7;
    }
    out[i] = I::cast_from(m);
}

/// Decode the dilated envelope and write `[surface, depth, coverage, 0]` texels
/// (depth vs the bilinear terrain height at each cell center; coverage = 1 where the
/// envelope covers the cell — water or the one-cell extension). Each cell TEMPORALLY
/// BLENDS against its own previous texel (`blend`, F4 `surface_smooth`): the per-cell
/// atomic-max jumps (the "flicker") average out over a few ticks instead of showing
/// frame-to-frame.
#[cube(launch_unchecked)]
pub(super) fn surface_to_texels<F: Float + LaunchArg, I: Int + LaunchArg>(
    maxes: &[I],
    terrain: &[F],
    texels: &mut [F],
    domain_size: F,
    cells: usize,
    tx: usize,
    ty: usize,
    surf_min: F,
    blend: F,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= cells * cells {
        terminate!();
    }
    let p = i * 4;
    let cx = i % cells;
    let cz = i / cells;
    let cell_uv = (F::cast_from(cx as f32) + F::new(0.5_f32)) / F::cast_from(cells as f32);
    let wx = cell_uv * domain_size;
    let wz = (F::cast_from(cz as f32) + F::new(0.5_f32)) / F::cast_from(cells as f32) * domain_size;

    let th = domain_size / F::cast_from(tx as f32);
    let fx = wx / th;
    let fz = wz / th;
    let frac_x = clamp(fx - fx.floor(), F::new(0.0_f32), F::new(1.0_f32));
    let frac_z = clamp(fz - fz.floor(), F::new(0.0_f32), F::new(1.0_f32));
    let x0 = usize::cast_from(clamp(fx, F::new(0.0_f32), F::cast_from((tx - 1) as f32)));
    let x1 = usize::cast_from(clamp(
        fx + F::new(1.0_f32),
        F::new(0.0_f32),
        F::cast_from((tx - 1) as f32),
    ));
    let z0 = usize::cast_from(clamp(fz, F::new(0.0_f32), F::cast_from((ty - 1) as f32)));
    let z1 = usize::cast_from(clamp(
        fz + F::new(1.0_f32),
        F::new(0.0_f32),
        F::cast_from((ty - 1) as f32),
    ));
    let b00 = terrain[x0 + z0 * tx];
    let b10 = terrain[x1 + z0 * tx];
    let b01 = terrain[x0 + z1 * tx];
    let b11 = terrain[x1 + z1 * tx];
    let b = b00 * (F::new(1.0_f32) - frac_x) * (F::new(1.0_f32) - frac_z)
        + b10 * frac_x * (F::new(1.0_f32) - frac_z)
        + b01 * (F::new(1.0_f32) - frac_x) * frac_z
        + b11 * frac_x * frac_z;

    let enc = usize::cast_from(maxes[i]);
    let covered = if enc > 0 { F::new(1.0_f32) } else { F::new(0.0_f32) };
    let surf = if enc > 0 {
        F::cast_from(maxes[i]) * F::new(0.001_f32) + surf_min
    } else {
        // Uncovered cells do NOT collapse to y=0: the mesh's transition quads from the
        // dilated ring (pool level) to this cell would otherwise stand as a near-
        // vertical water-colored sheet above falling coasts (the "orthogonal plane at
        // the coast"). Instead the vertex hugs the terrain just below it, so the
        // transition runs UNDER the shore (a chord between the ring level and b - heel
        // stays ~heel/2 below the terrain line) and the terrain clips it; the fragment
        // discards these cells anyway (coverage == 0, the dry valley case).
        b - F::new(0.1_f32)
    };

    // Depth only where the envelope covers the cell (and >= 0: an extension cell whose
    // terrain is higher than the pool's level is the CLIPPED resting part of the plane,
    // depth 0).
    let depth = (surf - b).max(F::new(0.0_f32)) * covered;

    // Temporal blend against this cell's previous texel (per-cell read+write: safe).
    let tau = F::new(1.0_f32) - blend;
    texels[p] = texels[p] * tau + surf * blend;
    texels[p + 1] = texels[p + 1] * tau + depth * blend;
    texels[p + 2] = texels[p + 2] * tau + covered * blend;
    texels[p + 3] = F::new(0.0_f32);
}

// ---------------------------------------------------------------------------
// Setup & main loop
// ---------------------------------------------------------------------------

/// Builds the neighbor grid for the current positions (zero -> count -> prefix ->
/// re-zero -> scatter).
///
/// One zero kernel per build (the one between the inner scan and the scatter — the
/// count pass left the counters at the per-cell totals, which the scatter re-claims) and
/// NO zero up front: the scatter is self-cleaning, its last claimant per cell subtracts
/// the cell total (see [`grid_scatter`]), so the counters are zero again after every
/// build (the buffers are primed once at allocation). The historical "one count late"
/// bug was the scatter running against the *un-zeroed* counts; the self-cleaning scatter
/// re-zeroes them by construction, and the consistency test asserts the invariant.
pub(super) fn build_grid(client: &Client, p: &WaterParticles, pos: &Handle) {
    let dim = LAUNCH_DIM;
    // Number of 64-thread workgroups needed for `n` parallel items.
    let wgs = |n: usize| n.div_ceil(dim as usize) as u32;
    let cells = p.cells_x * p.cells_y * p.cells_z;
    let cell_inv = p.cell_inv;
    let treads = 64usize; // cells per block; one thread sums one block's 64 counts
    let nblocks = cells.div_ceil(treads);
    unsafe {
        if !p.grid_primed.load(std::sync::atomic::Ordering::Relaxed) {
            grid_zero::launch_unchecked::<u32>(
                client,
                CubeCount::Static(wgs(cells), 1, 1),
                CubeDim::new_1d(dim),
                BufferArg::from_raw_parts(p.grid_counts.clone(), cells),
                cells,
            );
            p.grid_primed.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        grid_count::launch_unchecked::<f32, u32>(
            client,
            CubeCount::Static(wgs(p.num), 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(pos.clone(), p.num),
            BufferArg::from_raw_parts(p.grid_counts.clone(), cells),
            cell_inv,
            p.cells_x,
            p.cells_y,
            p.cells_z,
            p.num, p.grid_y0,
        );
        // Hierarchical parallel prefix: the old single-threaded `grid_prefix` ran a
        // 17,500-element serial dependency chain (~6-9 ms per build, 8 builds per tick
        // = ~52 ms/tick). Block totals (all parallel) -> tiny block prefix -> inner scan.
        grid_block_totals::launch_unchecked::<u32>(
            client,
            CubeCount::Static(wgs(nblocks), 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(p.grid_counts.clone(), cells),
            BufferArg::from_raw_parts(p.grid_totals.clone(), nblocks),
            cells,
            treads,
            nblocks,
        );
        grid_block_prefix::launch_unchecked::<u32>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            BufferArg::from_raw_parts(p.grid_totals.clone(), nblocks),
            BufferArg::from_raw_parts(p.grid_offsets.clone(), nblocks + 1),
            nblocks,
        );
        grid_inner_scan::launch_unchecked::<u32>(
            client,
            CubeCount::Static(wgs(cells), 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(p.grid_counts.clone(), cells),
            BufferArg::from_raw_parts(p.grid_offsets.clone(), nblocks + 1),
            BufferArg::from_raw_parts(p.grid_scan.clone(), cells + 1),
            cells,
            treads,
        );
        // The scatter claims each cell's slots against ZERO counters. The scan above
        // left them at the per-cell totals (it only reads them), so they are re-zeroed
        // here — this zero is per-build ESSENTIAL; the scatter's own self-cleaning then
        // re-zeroes them for the NEXT build (which is why the build needs no zero up
        // front after the first one).
        grid_zero::launch_unchecked::<u32>(
            client,
            CubeCount::Static(wgs(cells), 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(p.grid_counts.clone(), cells),
            cells,
        );
        grid_scatter::launch_unchecked::<f32, u32>(
            client,
            CubeCount::Static(wgs(p.num), 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(pos.clone(), p.num),
            BufferArg::from_raw_parts(p.grid_scan.clone(), cells + 1),
            BufferArg::from_raw_parts(p.grid_counts.clone(), cells),
            BufferArg::from_raw_parts(p.grid_list.clone(), p.num),
            cell_inv,
            p.cells_x,
            p.cells_y,
            p.cells_z,
            p.num, p.grid_y0,
        );
    }
}

/// Initializes appended particles `[start, start + n)` in every per-particle buffer
/// (both ping-pong halves) from a freshly uploaded `src` (xyz = position, w = id).
/// One upload + one launch instead of eleven host sub-range writes; it is ordered
/// against the sim kernels like any other launch (the app runs all cubecl work on ONE
/// stream — see `gpu::pin_to_one_stream` for the cross-thread race that made
/// brush particles spawn in the map corner).
#[cube(launch_unchecked)]
pub(super) fn append_init<F: Float + LaunchArg>(
    src: &[Vector<F, Const<4>>],
    pos_a: &mut [Vector<F, Const<4>>],
    pos_b: &mut [Vector<F, Const<4>>],
    vel_a: &mut [Vector<F, Const<4>>],
    vel_b: &mut [Vector<F, Const<4>>],
    state_a: &mut [Vector<F, Const<4>>],
    state_b: &mut [Vector<F, Const<4>>],
    rho_prev: &mut [Vector<F, Const<4>>],
    acc_a: &mut [Vector<F, Const<4>>],
    acc_b: &mut [Vector<F, Const<4>>],
    xsph_delta: &mut [Vector<F, Const<4>>],
    press_cache: &mut [Vector<F, Const<4>>],
    start: usize,
    n: usize,
    rho0: F,
) {
    let k = ABSOLUTE_POS_X as usize;
    if k >= n {
        terminate!();
    }
    let i = start + k;
    let pv = src[k];
    let mut zero = Vector::<F, Const<4>>::empty();
    zero.insert(0usize, F::new(0.0_f32));
    zero.insert(1usize, F::new(0.0_f32));
    zero.insert(2usize, F::new(0.0_f32));
    zero.insert(3usize, F::new(0.0_f32));
    // Rest density: the first `compute_density` pass rewrites `state` entirely, but
    // `rho_prev` is read as the delta-SPH denominator before its first overwrite.
    let mut st = zero;
    st.insert(0usize, rho0);
    pos_a[i] = pv;
    pos_b[i] = pv;
    vel_a[i] = zero;
    vel_b[i] = zero;
    state_a[i] = st;
    state_b[i] = st;
    rho_prev[i] = st;
    acc_a[i] = zero;
    acc_b[i] = zero;
    xsph_delta[i] = zero;
    press_cache[i] = zero;
}

/// Gathers the particle data into cell order using the grid just built on `pos_src`
/// (see [`grid_reorder`]); `list` becomes the identity. With `with_rho` the delta-SPH
/// `rho_prev` is permuted too (gathered into `rho_prev_tmp`, then the two are swapped).
#[allow(clippy::too_many_arguments)]
pub(super) fn reorder_particles(
    client: &Client,
    p: &mut WaterParticles,
    pos_src: &Handle,
    vel_src: &Handle,
    pos_dst: &Handle,
    vel_dst: &Handle,
    with_rho: bool,
) {
    let dim = LAUNCH_DIM;
    let num = p.num;
    unsafe {
        grid_reorder::launch_unchecked::<f32, u32>(
            client,
            CubeCount::Static(num.div_ceil(dim as usize) as u32, 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(pos_src.clone(), num),
            BufferArg::from_raw_parts(vel_src.clone(), num),
            BufferArg::from_raw_parts(p.grid_list.clone(), num),
            BufferArg::from_raw_parts(pos_dst.clone(), num),
            BufferArg::from_raw_parts(vel_dst.clone(), num),
            BufferArg::from_raw_parts(p.rho_prev.clone(), num * 4),
            BufferArg::from_raw_parts(p.rho_prev_tmp.clone(), num * 4),
            num,
            with_rho as u32,
        );
    }
    if with_rho {
        std::mem::swap(&mut p.rho_prev, &mut p.rho_prev_tmp);
    }
}

/// One force pass = one density pass + one force pass at the given positions.
/// (Used by the analytic test battery's `sph_substep`; the production scheduler
/// `sph_tick` calls the two launchers directly so it can skip the redundant density.)
#[allow(dead_code, clippy::too_many_arguments)]
pub(super) fn sph_force_pass(
    client: &Client,
    p: &WaterParticles,
    pos: &Handle,
    vel: &Handle,
    state: &Handle,
    acc: &Handle,
    rho_prev: &Handle,
    params: SphParams,
) {
    launch_density(client, p, pos, state, rho_prev, params, false);
    launch_force(client, p, pos, vel, acc, params, false);
}

/// Density + pressure pass at `pos` (writes `state` and `press_cache`).
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_density(
    client: &Client,
    p: &WaterParticles,
    pos: &Handle,
    state: &Handle,
    rho_prev: &Handle,
    params: SphParams,
    sorted: bool,
) {
    let SphParams {
        h, h2, sigma, mass, rho0, rho_min_frac, b, gamma, diffusion, cohesion_gate,
        neighbor, domain, boundary, correction, ..
    } = params;
    let dim = LAUNCH_DIM;
    let cells = p.cells_x * p.cells_y * p.cells_z;
    let cell_inv = p.cell_inv;
    // The sweep shape for THIS launch (the comptime kernel arg — the value only selects
    // the compiled specialization). `sorted` is the caller's guarantee that the cell
    // list is the identity (`grid_reorder`); only then is the indirection-free
    // GridSorted kernel valid. `sph_substep`'s reference path always passes false, even
    // with the production default (its data is NOT sorted — the sort is `sph_tick`'s
    // job), so the grid sweep runs through the list there.
    let mode = match (neighbor, sorted) {
        (NeighborSearch::UniformGridSorted, true) => NeighborSearch::UniformGridSorted,
        (NeighborSearch::Dense, _) => NeighborSearch::Dense,
        _ => NeighborSearch::UniformGrid,
    };
    unsafe {
        compute_density::launch_unchecked::<f32, u32>(
            client,
            CubeCount::Static(p.num.div_ceil(dim as usize) as u32, 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(pos.clone(), p.num),
            BufferArg::from_raw_parts(p.grid_scan.clone(), cells + 1),
            BufferArg::from_raw_parts(p.grid_list.clone(), p.num),
            BufferArg::from_raw_parts(state.clone(), p.num),
            BufferArg::from_raw_parts(rho_prev.clone(), p.num * 4),
            BufferArg::from_raw_parts(p.press_cache.clone(), p.num),
            BufferArg::from_raw_parts(p.terrain.clone(), p.terrain_x * p.terrain_y),
            p.terrain_x,
            p.terrain_y,
            h,
            h2,
            sigma,
            mass,
            diffusion,
            rho0,
            rho_min_frac,
            b,
            gamma,
            cell_inv,
            domain,
            p.cells_x,
            p.cells_y,
            p.cells_z,
            p.num,
            BufferArg::from_raw_parts(p.surface_tension.clone(), p.cells * p.cells),
            cohesion_gate,
            p.cells, p.grid_y0,
            mode,
            boundary,
            correction,
        );
    }
}

/// Acceleration + XSPH increment pass at `pos` (reads `press_cache`, writes `acc` and
/// the XSPH `delta`).
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_force(
    client: &Client,
    p: &WaterParticles,
    pos: &Handle,
    vel: &Handle,
    acc: &Handle,
    params: SphParams,
    sorted: bool,
) {
    let SphParams {
        h, h2, sigma, mass, alpha, speed_of_sound, xsph, cohesion, tension, cohesion_gate,
        neighbor, domain, boundary, ..
    } = params;
    let dim = LAUNCH_DIM;
    let cells = p.cells_x * p.cells_y * p.cells_z;
    let cell_inv = p.cell_inv;
    // Same comptime sweep-shape selection as `launch_density` (see there): `sorted` is
    // the caller's identity-list guarantee.
    let mode = match (neighbor, sorted) {
        (NeighborSearch::UniformGridSorted, true) => NeighborSearch::UniformGridSorted,
        (NeighborSearch::Dense, _) => NeighborSearch::Dense,
        _ => NeighborSearch::UniformGrid,
    };
    unsafe {
        compute_force::launch_unchecked::<f32, u32>(
            client,
            CubeCount::Static(p.num.div_ceil(dim as usize) as u32, 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(pos.clone(), p.num),
            BufferArg::from_raw_parts(vel.clone(), p.num),
            BufferArg::from_raw_parts(p.press_cache.clone(), p.num),
            BufferArg::from_raw_parts(p.grid_scan.clone(), cells + 1),
            BufferArg::from_raw_parts(p.grid_list.clone(), p.num),
            BufferArg::from_raw_parts(acc.clone(), p.num),
            BufferArg::from_raw_parts(p.xsph_delta.clone(), p.num),
            h,
            h2,
            sigma,
            mass,
            alpha,
            speed_of_sound,
            xsph,
            cohesion,
            cell_inv,
            domain,
            p.cells_x,
            p.cells_y,
            p.cells_z,
            p.num,
            BufferArg::from_raw_parts(p.surface_tension.clone(), p.cells * p.cells),
            tension,
            cohesion_gate,
            p.cells, p.grid_y0,
            mode,
            boundary,
        );
    }
}

/// One velocity-Verlet substep with two force evaluations (each preceded by a grid
/// rebuild for its positions). Reference implementation of the physics: the analytic
/// battery runs on this path. The production scheduler is [`sph_tick`], which computes
/// the identical sequence with fewer kernel launches (the second evaluation's grid and
/// density are reused by the next substep's first evaluation).
#[allow(dead_code, clippy::too_many_arguments)]
pub(super) fn sph_substep(
    client: &Client,
    p: &WaterParticles,
    pos_in: &Handle,
    vel_in: &Handle,
    pos_out: &Handle,
    vel_out: &Handle,
    state_scratch: &Handle,
    acc_scratch: &Handle,
    rho_prev: &Handle,
    dt: f32,
    params: SphParams,
) {
    // Destructure once so the kernel bodies keep reading the short, familiar names.
    // (The EoS coefficients and the diffusion term are consumed by the force passes via
    // `params`, not here — they are only part of the integration inputs.)
    let SphParams {
        h, neighbor, domain, gravity, friction, boundary, xsph, ..
    } = params;
    let dim = LAUNCH_DIM;

    // Force at the current positions.
    if neighbor != NeighborSearch::Dense {
        build_grid(client, p, pos_in);
    }
    sph_force_pass(
        client,
        p,
        pos_in,
        vel_in,
        state_scratch,
        acc_scratch,
        rho_prev,
        params,
    );

    // Half integration. `vel_out` now holds v^{n+1/2}.
    unsafe {
        integrate_half::launch_unchecked::<f32>(
            client,
            CubeCount::Static(p.num.div_ceil(dim as usize) as u32, 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(pos_in.clone(), p.num),
            BufferArg::from_raw_parts(vel_in.clone(), p.num),
            BufferArg::from_raw_parts(acc_scratch.clone(), p.num),
            BufferArg::from_raw_parts(p.xsph_delta.clone(), p.num),
            BufferArg::from_raw_parts(pos_out.clone(), p.num),
            BufferArg::from_raw_parts(vel_out.clone(), p.num),
            BufferArg::from_raw_parts(p.terrain.clone(), p.terrain_x * p.terrain_y),
            dt,
            gravity,
            domain,
            friction,
            xsph,
            h,
            p.terrain_x,
            p.terrain_y,
            p.num,
            boundary,
        );
    }

    // Force at the new positions.
    if neighbor != NeighborSearch::Dense {
        build_grid(client, p, pos_out);
    }
    sph_force_pass(
        client,
        p,
        pos_out,
        vel_out,
        state_scratch,
        acc_scratch,
        rho_prev,
        params,
    );

    // Finish the Verlet step in place (`vel_out` = v^{n+1}).
    unsafe {
        finish_verlet::launch_unchecked::<f32>(
            client,
            CubeCount::Static(p.num.div_ceil(dim as usize) as u32, 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(vel_out.clone(), p.num),
            BufferArg::from_raw_parts(acc_scratch.clone(), p.num),
            dt,
            gravity,
            p.num,
        );
        // Record the latest densities as the deterministic delta-SPH input for the next pass.
        copy_rho_prev::launch_unchecked::<f32>(
            client,
            CubeCount::Static(p.num.div_ceil(dim as usize) as u32, 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(state_scratch.clone(), p.num),
            BufferArg::from_raw_parts(rho_prev.clone(), p.num * 4),
            p.num,
        );
    }
}

/// One physics *tick*: `substeps` velocity-Verlet steps under a fixed small `dt`. This
/// is the production scheduling (`run_water`).
///
/// Substep structure (fewer launches AND fewer evaluations than the `sph_substep`
/// reference; the physics diverges from it by at most one half-kick in the dissipative
/// terms — see below):
///
/// ```text
/// per substep:  integrate_half        -> x', v_half   (reuses the previous force)
///               build grid at x'      (1 build, not 2)
///               density at x'         (1 density pass, not 2)
///               force at (x', v_half)
///               finish_verlet (+ rho_prev copy if delta-SPH is on)
/// ```
///
/// Force reuse (default, `diffusion == 0`): the half-step integrates with the previous
/// substep's END-OF-STEP force — the same positions (the grid/density are position
/// functions and were evaluated there), the velocity one half-kick stale. The pressure
/// force is velocity-independent; only the artificial-viscosity and XSPH terms see the
/// stale velocity (the classic single-evaluation velocity-Verlet, validated by the
/// analytic battery). `diffusion > 0` disables the force reuse (the density depends on
/// `rho_prev`, restaged every substep) and recomputes the first evaluation — bit-identical
/// to `sph_substep`.
pub(super) fn sph_tick(
    client: &Client,
    p: &mut WaterParticles,
    params: SphParams,
    dt: f32,
    substeps: usize,
) {
    if p.num == 0 {
        // Initial blob disabled (or all particles absorbed): nothing to step. Appended
        // particles are initialized by `append_particles` and picked up next tick.
        return;
    }
    let dim = LAUNCH_DIM;
    let SphParams {
        h, neighbor, domain, gravity, friction, boundary, xsph, diffusion, ..
    } = params;
    let num = p.num;
    let wgs = num.div_ceil(dim as usize) as u32;
    // Cell-order sort (grid path, `UniformGridSorted` only — `UniformGrid` keeps the
    // unsorted buffers): after every grid build the particle data is gathered into cell
    // order (`grid_reorder`), so the neighbor passes read coalesced memory. The sorted
    // data lands back in the substep's INPUT parity (free once the integrate has
    // consumed it), so the parity stays fixed across the tick. With delta-SPH on,
    // `rho_prev` is permuted along (gathered into `rho_prev_tmp`, then swapped).
    let sort = neighbor == NeighborSearch::UniformGridSorted;
    let with_rho = diffusion > 0.0_f32;

    // Priming: the very first tick (or after an append/runtime parameter change —
    // `eval_current` is false then) has no evaluation at the current positions. Run the
    // full sequence once so the first substep's force-only evaluation can reuse it.
    if !p.eval_current {
        if sort {
            // Grid at the current positions, then sort them into cell order (into the
            // other parity, which becomes current).
            let (pc, vc, po, vo) = if p.current_is_b {
                (p.pos_b.clone(), p.vel_b.clone(), p.pos_a.clone(), p.vel_a.clone())
            } else {
                (p.pos_a.clone(), p.vel_a.clone(), p.pos_b.clone(), p.vel_b.clone())
            };
            build_grid(client, p, &pc);
            reorder_particles(client, p, &pc, &vc, &po, &vo, with_rho);
            p.current_is_b = !p.current_is_b;
        } else if neighbor != NeighborSearch::Dense {
            build_grid(client, p, if p.current_is_b { &p.pos_b } else { &p.pos_a });
        }
        let (pos_in, vel_in, state, acc) = if p.current_is_b {
            (&p.pos_b, &p.vel_b, &p.state_a, &p.acc_a)
        } else {
            (&p.pos_a, &p.vel_a, &p.state_b, &p.acc_b)
        };
        launch_density(client, p, pos_in, state, &p.rho_prev, params, sort);
        launch_force(client, p, pos_in, vel_in, acc, params, sort);
        p.eval_current = true;
    }

    let mut use_b = p.current_is_b;
    // In the force-reuse scheme the half-step integrates with the PREVIOUS
    // evaluation's acceleration (evaluated at the same positions with the previous
    // half-kicked velocity — standard velocity-Verlet). `acc_last` tracks it: the
    // priming's acc for the first substep, then the last end-of-step force's acc.
    let mut acc_last: Handle = if p.current_is_b { p.acc_a.clone() } else { p.acc_b.clone() };
    // The previous substep's density (staged into `rho_prev` by the fused kernel —
    // the delta-SPH copy; dead when diffusion == 0, where the loads are guarded). Only
    // read by k >= 1 fused integrates, after the priming/first density wrote it.
    let mut state_prev: Handle = if p.current_is_b { p.state_b.clone() } else { p.state_a.clone() };
    for k in 0..substeps {
        let (pos_in, vel_in, pos_out, vel_out, state, acc) = if use_b {
            (p.pos_b.clone(), p.vel_b.clone(), p.pos_a.clone(), p.vel_a.clone(), p.state_a.clone(), p.acc_a.clone())
        } else {
            (p.pos_a.clone(), p.vel_a.clone(), p.pos_b.clone(), p.vel_b.clone(), p.state_b.clone(), p.acc_b.clone())
        };
        let (pos_in, vel_in, pos_out, vel_out, state, acc) =
            (&pos_in, &vel_in, &pos_out, &vel_out, &state, &acc);
        // Force at the current positions:
        //  * delta-SPH on: the density depends on rho_prev (restaged every substep), so
        //    the full first evaluation is recomputed — bit-identical to sph_substep.
        //  * delta-SPH off: the first evaluation is NOT recomputed. The previous
        //    substep's end-of-step evaluation already ran at these positions with the
        //    half-kicked velocity; integrating with it is the classic single-eval
        //    velocity-Verlet. The pressure force is velocity-independent; only the
        //    artificial-viscosity and XSPH terms see a one-substep-old velocity (the
        //    standard VV trade-off, validated by the analytic battery).
        let acc_use = if diffusion > 0.0_f32 {
            launch_density(client, p, pos_in, state, &p.rho_prev, params, sort);
            launch_force(client, p, pos_in, vel_in, acc, params, sort);
            acc.clone()
        } else {
            acc_last.clone()
        };
        // (b) Half integration + boundary contact -> `pos_out` / `vel_out` (v^{n+1/2}).
        //  * delta-SPH on: plain half-kick (the full-recompute scheme; folding would use
        //    the START force for the previous finish instead of the END force — a real
        //    difference for the velocity-dependent dissipative terms, breaking the
        //    bit-identical-to-sph_substep pin).
        //  * k == 0: plain half-kick (the very first substep has no previous finish).
        //  * k >= 1: fused with the previous substep's finish (both kicks use
        //    `acc_use`, so it is bit-identical to finish(k-1); integrate(k) — see
        //    `integrate_half_finish`).
        unsafe {
            if diffusion > 0.0_f32 || k == 0 {
                integrate_half::launch_unchecked::<f32>(
                    client,
                    CubeCount::Static(wgs, 1, 1),
                    CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_in.clone(), num),
                    BufferArg::from_raw_parts(vel_in.clone(), num),
                    BufferArg::from_raw_parts(acc_use.clone(), num),
                    BufferArg::from_raw_parts(p.xsph_delta.clone(), num),
                    BufferArg::from_raw_parts(pos_out.clone(), num),
                    BufferArg::from_raw_parts(vel_out.clone(), num),
                    BufferArg::from_raw_parts(p.terrain.clone(), p.terrain_x * p.terrain_y),
                    dt,
                    gravity,
                    domain,
                    friction,
                    xsph,
                    h,
                    p.terrain_x,
                    p.terrain_y,
                    num,
                    boundary,
                );
            } else {
                integrate_half_finish::launch_unchecked::<f32>(
                    client,
                    CubeCount::Static(wgs, 1, 1),
                    CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_in.clone(), num),
                    BufferArg::from_raw_parts(vel_in.clone(), num),
                    BufferArg::from_raw_parts(acc_use.clone(), num),
                    BufferArg::from_raw_parts(p.xsph_delta.clone(), num),
                    BufferArg::from_raw_parts(pos_out.clone(), num),
                    BufferArg::from_raw_parts(vel_out.clone(), num),
                    BufferArg::from_raw_parts(p.terrain.clone(), p.terrain_x * p.terrain_y),
                    BufferArg::from_raw_parts(state_prev.clone(), num),
                    BufferArg::from_raw_parts(p.rho_prev.clone(), num * 4),
                    dt,
                    gravity,
                    domain,
                    friction,
                    xsph,
                    h,
                    p.terrain_x,
                    p.terrain_y,
                    num,
                    boundary,
                );
            }
        }
        // (c) Grid at the new positions; on the sorted path the particle data is then
        //     gathered into cell order (`grid_reorder`) back into the input parity, and
        //     the evaluation (and the next substep) runs on the sorted copy. On the
        //     unsorted grid path the grid is rebuilt per substep and the evaluation runs
        //     on the freshly integrated output parity (like `sph_substep`).
        let (pos_e, vel_e) = if sort {
            build_grid(client, p, pos_out);
            reorder_particles(client, p, pos_out, vel_out, pos_in, vel_in, with_rho);
            (pos_in, vel_in)
        } else {
            if neighbor != NeighborSearch::Dense {
                build_grid(client, p, pos_out);
            }
            (pos_out, vel_out)
        };
        // (d) Density + pressure at the new positions (fresh `state`, `press_cache`).
        launch_density(client, p, pos_e, state, &p.rho_prev, params, sort);
        // (e) Force at (x^{n+1}, v^{n+1/2}).
        launch_force(client, p, pos_e, vel_e, acc, params, sort);
        // (f) Finish the Verlet step (and stage rho_prev for delta-SPH when enabled).
        //  * delta-SPH on: every substep (needs this substep's END force and density).
        //  * delta-SPH off: ONLY the last substep — the earlier finishes fold into the
        //    next substep's integrate (4 finish dispatches/tick -> 1).
        unsafe {
            if diffusion > 0.0_f32 {
                finish_verlet_copy_rho::launch_unchecked::<f32>(
                    client,
                    CubeCount::Static(wgs, 1, 1),
                    CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(vel_e.clone(), num),
                    BufferArg::from_raw_parts(acc.clone(), num),
                    BufferArg::from_raw_parts(state.clone(), num),
                    BufferArg::from_raw_parts(p.rho_prev.clone(), num * 4),
                    dt,
                    gravity,
                    num,
                );
            } else if k == substeps - 1 {
                finish_verlet::launch_unchecked::<f32>(
                    client,
                    CubeCount::Static(wgs, 1, 1),
                    CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(vel_e.clone(), num),
                    BufferArg::from_raw_parts(acc.clone(), num),
                    dt,
                    gravity,
                    num,
                );
            }
        }
        // Sorted: the evaluation ran in the input parity, which stays current.
        if !sort {
            use_b = !use_b;
        }
        // The end-of-step force just wrote `acc` (this substep's parity): the next
        // substep's half-step reuses it (positions match, velocity one half-step stale
        // in the dissipative terms only).
        acc_last = acc.clone();
        state_prev = state.clone();
    }
    p.current_is_b = use_b;
    // The last evaluation ran at the current positions: tile the next tick's reuse on it.
    p.eval_current = true;
}

/// Spawns the initial water blob and uploads the (static) terrain height map to the GPU.
pub fn setup_water(
    mut commands: Commands,
    gpu_context: Res<gpu::GpuContext>,
    terrain_query: Query<&terrain::Terrain>,
    parameters: Res<parameters::GeneralParameters>,
    world: Res<crate::domain::WorldConfig>,
) {
    let Ok(terrain) = terrain_query.single() else {
        return;
    };
    let params = &parameters.water;
    let client = &gpu_context.client;

    let (sx, sy, sz) = (
        world.blob_size[0],
        world.blob_size[1],
        world.blob_size[2],
    );
    let s = params.simulation.particle_spacing;
    let (nx, ny, nz) = (
        (sx / s).ceil() as usize,
        (sy / s).ceil() as usize,
        (sz / s).ceil() as usize,
    );
    let num = nx * ny * nz;
    // The stream brush appends particles at runtime, so every per-particle buffer (and
    // the grid list) is allocated at the full budget, not the initial blob size.
    // `num` may be 0 (initial blob disabled via a zero blob_size dimension).
    let capacity = world.max_particles.max(num).max(1);
    let cx = world.center().x;
    let cz = world.center().y;
    // Float the blob above the LOCAL terrain: a fixed base_y can be below the ridge
    // surface, where the half-space density correction sees d ~ 0 (c -> 0.5) and doubles
    // the density -> Tait EoS explosion at startup (particles to 30+ m, then tunneling
    // through the bed). Empirically the blob must rest above the footprint.
    let mut base_y = 1.5;
    {
        let half = sx.max(sz) * 0.5;
        let mut local_max = f32::MIN;
        for iz in 0..=16 {
            for ix in 0..=16 {
                let p = Vec2::new(
                    cx - half + 2.0 * half * ix as f32 / 16.0,
                    cz - half + 2.0 * half * iz as f32 / 16.0,
                );
                local_max = local_max.max(terrain.height_map.get_bilinear(p));
            }
        }
        base_y = local_max.max(base_y) + 0.5;
    }

    let mut pos = Vec::with_capacity(num * 4);
    for y in 0..ny {
        for z in 0..nz {
            for x in 0..nx {
                pos.push(cx - sx / 2.0 + x as f32 * s);
                pos.push(base_y + y as f32 * s);
                pos.push(cz - sz / 2.0 + z as f32 * s);
                // w = particle id (carried through the cell-order sort).
                pos.push((pos.len() / 4) as f32);
            }
        }
    }
    let vel = vec![0.0f32; num * 4];

    let bytes = |data: &Vec<f32>| cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(data).to_vec());

    let per_particle = capacity * 4 * core::mem::size_of::<f32>();
    let pos_a = client.empty(per_particle);
    let pos_b = client.empty(per_particle);
    let vel_a = client.empty(per_particle);
    let vel_b = client.empty(per_particle);
    let state_a = client.empty(per_particle);
    let state_b = client.empty(per_particle);
    let rho_prev = client.empty(per_particle);
    let rho_prev_tmp = client.empty(per_particle);
    let acc_a = client.empty(per_particle);
    let acc_b = client.empty(per_particle);
    let xsph_delta = client.empty(per_particle);
    let press_cache = client.empty(per_particle);
    // An empty initial blob has no host data to upload; its buffers stay empty until
    // `append_particles` initializes appended slots.
    if num > 0 {
        client.write(&pos_a, bytes(&pos));
        client.write(&vel_a, bytes(&vel));
        client.write(
            &rho_prev,
            bytes(&vec![params.sph.fluid_density; num * 4]),
        );
    }

    let terrain_size = terrain.height_map.size;
    let terrain_bytes = terrain.height_map.buffer.len() * core::mem::size_of::<f32>();
    let terrain_handle = client.empty(terrain_bytes);
    client.write(&terrain_handle, bytes(&terrain.height_map.buffer));

    // Neighbor grid: cell size = SPH support (2h). Only the water column matters:
    // the vertical extent is capped at the max valid height + 2h headroom, because
    // `grid_count` clamps higher particles into the top layer anyway (same behavior as
    // a full-height grid) while the zero/count/scan kernels all scale with the cell
    // count — a full 64 m tall grid at small h is ~970k cells, ~7x the needed budget.
    let cell_size = 2.0 * s * params.sph.smoothing_ratio;
    // The grid's floor is the terrain minimum (one cell of margin for the contact
    // stand-off): water settles in valleys below y = 0, and a 0-origin grid clamps all
    // of it into a single cell layer (measured +40-60% tick cost for sunken pools).
    let terrain_min = terrain.height_map.buffer.iter().copied().fold(f32::INFINITY, f32::min);
    let grid_y0 = terrain_min.min(0.0) - cell_size;
    let cells_x = (world.size_f32() / cell_size).ceil() as usize;
    let cells_y =
        ((world.max_particle_height - grid_y0 + cell_size) / cell_size).ceil() as usize;
    let cells_z = (world.size_f32() / cell_size).ceil() as usize;
    let cells = cells_x * cells_y * cells_z;
    let grid_counts = client.empty(cells * core::mem::size_of::<u32>());
    let grid_scan = client.empty((cells + 1) * core::mem::size_of::<u32>());
    let grid_list = client.empty(capacity * core::mem::size_of::<u32>());
    let treads = 64usize;
    let nblocks = cells.div_ceil(treads);
    let grid_totals = client.empty(nblocks * core::mem::size_of::<u32>());
    let grid_offsets = client.empty((nblocks + 1) * core::mem::size_of::<u32>());

    let splat_cells = 256usize;
    let splat_counts = client.empty(splat_cells * splat_cells * core::mem::size_of::<u32>());
    // R32Float texel stream (one f32 per cell; [count / debug_count_scale]).
    let splat = client.empty(splat_cells * splat_cells * core::mem::size_of::<f32>());
    let surface_max = client.empty(splat_cells * splat_cells * core::mem::size_of::<u32>());
    let surface =
        client.empty(splat_cells * splat_cells * 4 * core::mem::size_of::<f32>());
    // Render stream + dilated envelope (below-zero capable; see `surface_max_full`).
    let surface_max_full = client.empty(splat_cells * splat_cells * core::mem::size_of::<u32>());
    let surface_dil = client.empty(splat_cells * splat_cells * core::mem::size_of::<u32>());
    // Curvature stream, primed once (surface_clear -> surface_curvature below) so the
    // first force pass reads a well-defined "no surface" vector (kappa = 0 everywhere)
    // instead of undefined memory.
    let surface_tension =
        client.empty(splat_cells * splat_cells * 4 * core::mem::size_of::<f32>());

    // Prime the curvature stream with a "no surface" state (all-zero maxes -> kappa 0
    // everywhere), so the first force pass with tension > 0 reads defined values (the
    // surface stream starts filling on the first run_water tick).
    {
        let dim = LAUNCH_DIM;
        unsafe {
            surface_clear::launch_unchecked::<u32>(
                client,
                CubeCount::Static(
                    (splat_cells * splat_cells).div_ceil(dim as usize) as u32, 1, 1,
                ),
                CubeDim::new_1d(dim),
                BufferArg::from_raw_parts(surface_max.clone(), splat_cells * splat_cells),
                BufferArg::from_raw_parts(surface_max_full.clone(), splat_cells * splat_cells),
                splat_cells * splat_cells,
            );
            surface_curvature::launch_unchecked::<f32, u32>(
                client,
                CubeCount::Static(
                    (splat_cells * splat_cells).div_ceil(dim as usize) as u32, 1, 1,
                ),
                CubeDim::new_1d(dim),
                BufferArg::from_raw_parts(surface_max.clone(), splat_cells * splat_cells),
                BufferArg::from_raw_parts(
                    surface_tension.clone(), splat_cells * splat_cells,
                ),
                world.size_f32() / splat_cells as f32,
                splat_cells,
            );
        }
    }

    commands.insert_resource(WaterParticles {
        num,
        next_id: num as u32,
        started: false,
        capacity,
        pos_a,
        pos_b,
        vel_a,
        vel_b,
        state_a,
        state_b,
        rho_prev,
        rho_prev_tmp,
        acc_a,
        acc_b,
        xsph_delta,
        press_cache,
        terrain: terrain_handle,
        terrain_x: terrain_size.x,
        terrain_y: terrain_size.y,
        grid_counts,
        grid_scan,
        grid_list,
        grid_totals,
        grid_offsets,
        cells_x,
        cells_y,
        cells_z,
        cell_inv: 1.0 / cell_size,
        grid_y0,
        splat_counts,
        splat,
        surface_max,
        surface,
        surface_tension,
        surface_max_full,
        surface_dil,
        cells: splat_cells,
        current_is_b: false,
        grid_primed: AtomicBool::new(false),
        eval_current: false,
    });
}


/// Appends `positions` as new SPH particles at the end of the live set, initializing every
/// per-particle buffer in place — including BOTH ping-pong halves, because the next fixed
/// step may read either. `rho0` seeds the dense-state scratch exactly like `setup_water`.
///
/// The spawn system runs in `Update`, i.e. after the frame's `run_water`, possibly on
/// another worker thread — ordered before the next tick only because the app uses a
/// single cubecl stream (`gpu::pin_to_one_stream`). Returns how many particles were
/// actually appended (clamped by capacity).
pub fn append_particles(
    client: &Client,
    p: &mut WaterParticles,
    positions: &[Vec3],
    rho0: f32,
) -> usize {
    let n = positions.len().min(p.capacity.saturating_sub(p.num));
    if n == 0 {
        return 0;
    }
    let start = p.num;
    let first_id = p.next_id;
    let mut pos = Vec::with_capacity(n * 4);
    for (k, v) in positions[..n].iter().enumerate() {
        // w = stable particle id (carried through the cell-order sort).
        pos.extend_from_slice(&[v.x, v.y, v.z, (first_id as u64 + k as u64) as f32]);
    }
    // Fresh upload + kernel scatter (see `append_init` for why not host sub-range writes).
    let src = client.create(cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&pos).to_vec()));
    let cap = p.capacity;
    unsafe {
        append_init::launch_unchecked::<f32>(
            client,
            CubeCount::Static(n.div_ceil(LAUNCH_DIM as usize) as u32, 1, 1),
            CubeDim::new_1d(LAUNCH_DIM),
            BufferArg::from_raw_parts(src, n),
            BufferArg::from_raw_parts(p.pos_a.clone(), cap),
            BufferArg::from_raw_parts(p.pos_b.clone(), cap),
            BufferArg::from_raw_parts(p.vel_a.clone(), cap),
            BufferArg::from_raw_parts(p.vel_b.clone(), cap),
            BufferArg::from_raw_parts(p.state_a.clone(), cap),
            BufferArg::from_raw_parts(p.state_b.clone(), cap),
            BufferArg::from_raw_parts(p.rho_prev.clone(), cap),
            BufferArg::from_raw_parts(p.acc_a.clone(), cap),
            BufferArg::from_raw_parts(p.acc_b.clone(), cap),
            BufferArg::from_raw_parts(p.xsph_delta.clone(), cap),
            BufferArg::from_raw_parts(p.press_cache.clone(), cap),
            start,
            n,
            rho0,
        );
    }

    p.num += n;
    p.next_id = p.next_id.wrapping_add(n as u32);
    // The grid and the reused density/pressure evaluation no longer cover the full
    // particle set: the next tick must re-prime.
    p.eval_current = false;
    n
}

/// Phase 2 main loop: `substeps` fixed velocity-Verlet steps per physics tick, then refresh
/// the debug splat and publish the buffer for rendering.
/// Raw GPU buffer and its byte offset backing a cubecl handle, so the render world can
/// copy from it directly (`WgpuServer` keeps the cubecl buffer alive via the handle).
/// Panics if the handle is gone — the sim structures must keep it referenced.
fn gpu_buffer_of(client: &Client, handle: &Handle) -> (cubecl::wgpu::wgpu::Buffer, u64) {
    let managed = client
        .get_resource::<cubecl::wgpu::WgpuServer<cubecl::wgpu::AutoCompiler>>(handle.clone())
        .expect("cubecl buffer should still be alive");
    let resource = managed.resource();
    (resource.buffer.clone(), resource.offset)
}

/// FixedUpdate stage 2: one SPH tick, then (when enabled) soil absorption and survivor
/// compaction. Soil preparation/diffusion ran before this system (`prepare_soil`); the
/// soil readback and visual publication run after (`finalize_soil`, `publish_water`).
pub fn run_water(
    params: Res<parameters::GeneralParameters>,
    gpu_context: Res<gpu::GpuContext>,
    world: Res<crate::domain::WorldConfig>,
    particles: Option<ResMut<WaterParticles>>,
    mut soil_gpu: ResMut<crate::diffusion::SoilGpu>,
    mut absorb_scratch: Local<Option<AbsorbScratch>>,
    mut absorption_tick: Local<u32>,
    // Runtime-parameter signature for invalidating the reused evaluations.
    mut param_sig: Local<Option<(f32, f32, f32, f32, f32, f32, f32, f32)>>,
) {
    let Some(particles) = particles else { return };
    if !params.water.is_active {
        return;
    }
    let client = &gpu_context.client;
    let mut p = particles;
    let wp = &params.water;

    // The renderer configures its window surface during the first frames, which requires
    // the GPU queue to be idle; bulk cubecl submissions during that window break wgpu
    // ("Failed to wait for GPU to come idle before reconfiguring the Surface") and poison
    // the device. Start the sim once the surfaces have settled.
    {
        use std::sync::atomic::{AtomicU32, Ordering};
        static WARMUP: AtomicU32 = AtomicU32::new(0);
        if WARMUP.fetch_add(1, Ordering::Relaxed) < 120 {
            return;
        }
    }
    p.started = true;

    let sub = wp.simulation.substeps.max(1);
    let dt =
        1.0 / parameters::PHYSICS_TICKS_PER_SEC as f32 / sub as f32;
    let s = wp.simulation.particle_spacing;
    let sph = SphParams::from_water_parameters(wp, s, world.size_f32());

    // Runtime parameter edits (F4) change the density/pressure evaluation: the cached
    // press_cache and the reused evaluations of `sph_tick` become stale. Only the
    // fields the force/density kernels consume matter (blob/stream edits don't).
    {
        let w = &params.water;
        let sig = (
            w.sph.fluid_density, w.sph.sound_speed, w.sph.gamma, w.sph.viscosity_alpha,
            w.sph.xsph, w.sph.diffusion, w.sph.stiffness_clamp, w.sph.smoothing_ratio,
        );
        let changed = param_sig.map_or(true, |old| old != sig);
        *param_sig = Some(sig);
        if changed {
            p.eval_current = false;
        }
    }

    sph_tick(client, &mut p, sph, dt, sub as usize);

    // Soil absorption: once per physics tick (not per substep, so the probability does
    // not depend on the auto-scaled substep count). The probability reads the uploaded
    // soil INPUT snapshot; deposits atomically add into the diffused OUTPUT buffer.
    if p.num > 0 && wp.absorption.enabled && gpu_context.supports_f32_atomics {
        let ground = &params.ground;
        if let Some(bufs) = soil_gpu.buffers.as_mut() {
            let capacity = p.capacity;
            let soil_size = bufs.size_x;
            let num_elem = soil_size * bufs.size_y;
            if bufs.prepared && soil_size == bufs.size_y && ground.soil_depth > 0.0 && ground.soil_porosity > 0.0 {
                let scratch = absorb_scratch.get_or_insert_with(|| AbsorbScratch::new(client, capacity));
                let num = p.num;
                let dim = LAUNCH_DIM;
                let wgs = num.div_ceil(dim as usize) as u32;
                let (pos_live, vel_live) = if p.current_is_b {
                    (p.pos_b.clone(), p.vel_b.clone())
                } else {
                    (p.pos_a.clone(), p.vel_a.clone())
                };
                let (pos_tmp, vel_tmp) = (scratch.pos_tmp.clone(), scratch.vel_tmp.clone());
                let soil_h = bufs.h;
                // Field world-to-grid scale: one world metre spans 1/h soil cells.
                let soil_inv_h = 1.0 / soil_h;
                let delta_s = s * s * s / (soil_h * soil_h * ground.soil_depth * ground.soil_porosity);
                let tick = *absorption_tick;
                let nblocks = num.div_ceil(64);
                unsafe {
                    absorb_mark::launch_unchecked(
                        client,
                        CubeCount::Static(wgs, 1, 1),
                        CubeDim::new_1d(dim),
                        BufferArg::from_raw_parts(pos_live.clone(), num),
                        BufferArg::from_raw_parts(bufs.input.clone(), num_elem),
                        BufferArg::from_raw_parts(bufs.output.clone(), num_elem),
                        BufferArg::from_raw_parts(p.terrain.clone(), p.terrain_x * p.terrain_y),
                        soil_size,
                        soil_inv_h,
                        p.terrain_x,
                        p.terrain_y,
                        world.size_f32(),
                        num,
                        tick,
                        s,
                        wp.absorption.contact_band,
                        wp.absorption.rate,
                        wp.absorption.curve,
                        1.0 / parameters::PHYSICS_TICKS_PER_SEC as f32,
                        delta_s,
                        BufferArg::from_raw_parts(scratch.flags.clone(), capacity),
                    );
                    // Exclusive prefix of absorbed flags -> survivor destination.
                    grid_block_totals::launch_unchecked::<u32>(
                        client,
                        CubeCount::Static(nblocks.div_ceil(dim as usize) as u32, 1, 1),
                        CubeDim::new_1d(dim),
                        BufferArg::from_raw_parts(scratch.flags.clone(), num),
                        BufferArg::from_raw_parts(scratch.totals.clone(), scratch.nblocks),
                        num,
                        64,
                        nblocks,
                    );
                    grid_block_prefix::launch_unchecked::<u32>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(1),
                        BufferArg::from_raw_parts(scratch.totals.clone(), scratch.nblocks),
                        BufferArg::from_raw_parts(scratch.offsets.clone(), scratch.nblocks + 1),
                        nblocks,
                    );
                    grid_inner_scan::launch_unchecked::<u32>(
                        client,
                        CubeCount::Static(wgs, 1, 1),
                        CubeDim::new_1d(dim),
                        BufferArg::from_raw_parts(scratch.flags.clone(), num),
                        BufferArg::from_raw_parts(scratch.offsets.clone(), nblocks + 1),
                        BufferArg::from_raw_parts(scratch.scan.clone(), capacity + 1),
                        num,
                        64,
                    );
                    compact_particles::launch_unchecked(
                        client,
                        CubeCount::Static(wgs, 1, 1),
                        CubeDim::new_1d(dim),
                        BufferArg::from_raw_parts(pos_live.clone(), num),
                        BufferArg::from_raw_parts(vel_live.clone(), num),
                        BufferArg::from_raw_parts(scratch.flags.clone(), num),
                        BufferArg::from_raw_parts(scratch.scan.clone(), num + 1),
                        BufferArg::from_raw_parts(pos_tmp.clone(), capacity),
                        BufferArg::from_raw_parts(vel_tmp.clone(), capacity),
                        num,
                    );
                    copy_particles::launch_unchecked(
                        client,
                        CubeCount::Static(wgs, 1, 1),
                        CubeDim::new_1d(dim),
                        BufferArg::from_raw_parts(pos_tmp.clone(), num),
                        BufferArg::from_raw_parts(vel_tmp.clone(), num),
                        BufferArg::from_raw_parts(pos_live.clone(), capacity),
                        BufferArg::from_raw_parts(vel_live.clone(), capacity),
                        num,
                    );
                    // offsets[nblocks] = total absorbed. Carry it back in the soil
                    // readback's extra slot (the next `finalize_soil` consumes it).
                    pack_u32_into_f32::launch_unchecked(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(1),
                        BufferArg::from_raw_parts(scratch.offsets.clone(), nblocks + 1),
                        BufferArg::from_raw_parts(bufs.output.clone(), num_elem + 1),
                        nblocks,
                        num_elem,
                    );
                }
                // The live parity is unchanged. If any particle was absorbed the count
                // readback in `finalize_soil` invalidates the cached evaluation; a tick
                // with zero absorptions keeps the primed grid/density valid.
                bufs.water_count_valid = true;
                *absorption_tick = absorption_tick.wrapping_add(1);
            }
        }
    }

}

/// FixedUpdate stage 4: rebuild the water surface/particle streams and publish them for
/// rendering. Runs after `finalize_soil` has updated `num` and the compacted parity.
pub fn publish_water(
    params: Res<parameters::GeneralParameters>,
    gpu_context: Res<gpu::GpuContext>,
    world: Res<crate::domain::WorldConfig>,
    terrain_assets: Res<terrain::TerrainAssets>,
    mut field_vis_gpu: ResMut<gpu::FieldVisGpuData>,
    particles: Option<Res<WaterParticles>>,
) {
    let Some(p) = particles else { return };
    if !p.started || !params.water.is_active {
        return;
    }
    let client = &gpu_context.client;
    let wp = &params.water;

    // Debug splat (F5 water-count overlay): clear counts, scatter particles, convert
    // to texels — but ONLY when that overlay is actually displayed. The stream is an
    // n-sized scatter + two cell-sized dispatches every tick (measured ~0.5 ms/tick of
    // the profile "vis" row at 16,000) — pure waste when F5 is off (the default). The
    // Phase-3 surface stream below is NOT gated (render + the curvature tension both
    // need it every tick); and the first tick after F5 is selected recomputes (the
    // selection system writes `active`/`source` before this runs, or at worst the
    // overlay lags one tick).
    let dim = LAUNCH_DIM;
    let cells_sq = p.cells * p.cells;
    let (cur_pos, _cur_vel) = if p.current_is_b {
        (&p.pos_b, &p.vel_b)
    } else {
        (&p.pos_a, &p.vel_a)
    };
    let water_vis_on =
        field_vis_gpu.active && field_vis_gpu.source == gpu::FieldVisSource::Water;
    if water_vis_on {
        unsafe {
            splat_clear::launch_unchecked::<u32>(
                client,
                CubeCount::Static(cells_sq.div_ceil(dim as usize) as u32, 1, 1),
                CubeDim::new_1d(dim),
                BufferArg::from_raw_parts(p.splat_counts.clone(), cells_sq),
                p.cells,
            );
            if p.num > 0 {
                particle_to_splat::launch_unchecked::<u32, f32>(
                    client,
                    CubeCount::Static(p.num.div_ceil(dim as usize) as u32, 1, 1),
                    CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(cur_pos.clone(), p.num),
                    BufferArg::from_raw_parts(p.splat_counts.clone(), p.cells * p.cells),
                    world.size_f32(),
                    p.cells as f32,
                    p.num,
                );
            }
            counts_to_texels::launch_unchecked::<u32, f32>(
                client,
                CubeCount::Static(cells_sq.div_ceil(dim as usize) as u32, 1, 1),
                CubeDim::new_1d(dim),
                BufferArg::from_raw_parts(p.splat_counts.clone(), cells_sq),
                BufferArg::from_raw_parts(p.splat.clone(), cells_sq),
                wp.debug.count_scale,
                p.cells,
            );
        }
    }

    let (water_buf, water_off) = gpu_buffer_of(client, &p.splat);
    field_vis_gpu.water.buffer = Some(water_buf);
    field_vis_gpu.water.offset = water_off;
    field_vis_gpu.water.width = p.cells as u32;
    field_vis_gpu.water.height = p.cells as u32;
    if field_vis_gpu.image != terrain_assets.field_vis_image {
        field_vis_gpu.image = terrain_assets.field_vis_image.clone();
    }

    // Phase 4: publish the current particle positions (the sprite layer reads them via
    // `gpu::copy_particles_to_shader_buffer`; the ping-pong buffers hold the same data).
    let (particle_buf, particle_off) = gpu_buffer_of(client, cur_pos);
    field_vis_gpu.particles.buffer = Some(particle_buf);
    field_vis_gpu.particles.offset = particle_off;
    field_vis_gpu.particles.count = p.num as u32;


    // Phase 3 surface: clear the per-cell maxes (physics stream + below-zero-capable
    // render stream), scatter particle heights (integer atomic max; the cubecl::Atomic
    // only supports integer ops), dilate the render stream one cell (the terrain clips
    // the plane's shoreline — see `surface_dilate`), decode to texels with the depth vs
    // the terrain and a per-tick temporal blend, and publish for the renderer (copied
    // every frame by `gpu::copy_field_vis_to_texture`, independent of the F1/F3/F5
    // field selection).
    unsafe {
        surface_clear::launch_unchecked::<u32>(
            client,
            CubeCount::Static(cells_sq.div_ceil(dim as usize) as u32, 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(p.surface_max.clone(), cells_sq),
            BufferArg::from_raw_parts(p.surface_max_full.clone(), cells_sq),
            cells_sq,
        );
        if p.num > 0 {
            particle_to_surface::launch_unchecked::<f32, u32>(
                client,
                CubeCount::Static(p.num.div_ceil(dim as usize) as u32, 1, 1),
                CubeDim::new_1d(dim),
                BufferArg::from_raw_parts(cur_pos.clone(), p.num),
                BufferArg::from_raw_parts(p.surface_max.clone(), p.cells * p.cells),
                BufferArg::from_raw_parts(p.surface_max_full.clone(), p.cells * p.cells),
                world.size_f32(),
                p.cells,
                p.num,
                world.max_particle_height + 2.0 * (wp.simulation.particle_spacing * wp.sph.smoothing_ratio),
                SURFACE_MIN_Y,
            );
        }
        surface_dilate::launch_unchecked::<u32>(
            client,
            CubeCount::Static(cells_sq.div_ceil(dim as usize) as u32, 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(p.surface_max_full.clone(), p.cells * p.cells),
            BufferArg::from_raw_parts(p.surface_dil.clone(), p.cells * p.cells),
            p.cells,
        );
        // Curvature tension stream: kappa + inward normal per surface cell (the air
        // interface; consumed by the NEXT tick's force passes — a one-tick lag is
        // irrelevant for a leveller).
        surface_curvature::launch_unchecked::<f32, u32>(
            client,
            CubeCount::Static(cells_sq.div_ceil(dim as usize) as u32, 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(p.surface_max.clone(), p.cells * p.cells),
            BufferArg::from_raw_parts(p.surface_tension.clone(), p.cells * p.cells),
            world.size_f32() / p.cells as f32,
            p.cells,
        );
        surface_to_texels::launch_unchecked::<f32, u32>(
            client,
            CubeCount::Static((p.cells * p.cells).div_ceil(dim as usize) as u32, 1, 1),
            CubeDim::new_1d(dim),
            BufferArg::from_raw_parts(p.surface_dil.clone(), p.cells * p.cells),
            BufferArg::from_raw_parts(p.terrain.clone(), p.terrain_x * p.terrain_y),
            BufferArg::from_raw_parts(p.surface.clone(), p.cells * p.cells * 4),
            world.size_f32(),
            p.cells,
            p.terrain_x,
            p.terrain_y,
            SURFACE_MIN_Y,
            wp.surface.smooth,
        );
    }
    let (surface_buf, surface_off) = gpu_buffer_of(client, &p.surface);
    field_vis_gpu.surface.buffer = Some(surface_buf);
    field_vis_gpu.surface.offset = surface_off;
    field_vis_gpu.surface.width = p.cells as u32;
    field_vis_gpu.surface.height = p.cells as u32;
    field_vis_gpu.surface_image = terrain_assets.water_surface_image.clone();
}

//! Finite-volume shallow-water solver (cell-centred, first order).
//!
//! Conserved cell state is `(h, hu, hv)` (depth and discharges per unit width) on a
//! uniform square grid with bed elevation `b`. One explicit step:
//!
//! 1. **Well-balanced hydrostatic reconstruction** (Audusse et al.): at every face the
//!    face bed is `b_f = max(b_L, b_R)` and each side is lowered to
//!    `h* = max(0, h + b - b_f)` while keeping its velocity. HLL flux on the
//!    reconstructed states; the bed discontinuity left over inside a cell becomes the
//!    hydrostatic source `±½g(h² - h*²)` on the normal momentum.
//! 2. **HLL** with Davis wave-speed estimates (`u ± c`, `c = √(gh)`), dry-bed safe.
//! 3. **Semi-implicit Manning friction** (`u ← u / (1 + dt·g·n²·|u|/h^(4/3))`).
//!
//! A lake at rest (`h + b = const`, `u = v = 0`) is balanced to roundoff, including at
//! wet/dry shorelines; HLL + hydrostatic reconstruction is positivity preserving under
//! CFL ≤ 0.5. Closed walls are reflective (zero mass flux, wall pressure `½gh²`);
//! periodic boundaries wrap for the analytic tests.
//!
//! The kernel is generic over `F` so the same code runs on the cubecl CPU runtime and on
//! the production wgpu device (the test battery runs both).

use cubecl::prelude::*;
use cubecl::server::Handle;

pub const GRAVITY: f32 = 9.81;
/// Depth below which a cell is treated as dry (no velocity, no reconstructed flux).
pub const H_DRY: f32 = 1e-4;
/// Static render threshold: cells shallower than this are not drawn as water. Thin
/// numerical films left on slopes by the first-order wetting front stay in the solver
/// (mass-conserving) but must not produce a visible sheet hugging/clipping the terrain.
pub const RENDER_MIN_DEPTH: f32 = 0.01;
/// Floor used to avoid dividing by a vanishing wave-speed difference.
const SPEED_EPS: f32 = 1e-6;

/// Number of explicit substeps needed for one physics tick at the requested maximum
/// CFL: `dt = cfl * dx / max_speed`, `n = ceil(dt_tick / dt)`, clamped to
/// `[1, max_substeps]`. The hard cap is the overload safety net: when even the cap is
/// not enough the effective CFL rises above `max_cfl` (smooth slow-motion is preferred
/// to freezing the app; the UI exposes both knobs).
pub fn substeps_for_cfl(
    dt_tick: f32,
    dx: f32,
    max_speed: f32,
    max_cfl: f32,
    max_substeps: u32,
) -> u32 {
    let cfl = max_cfl.max(1e-4);
    let speed = max_speed.max(1e-6);
    let dt_max = cfl * dx / speed;
    let needed = (dt_tick / dt_max).ceil().max(1.0);
    if !needed.is_finite() {
        return max_substeps.max(1);
    }
    (needed as u32).clamp(1, max_substeps.max(1))
}

/// Conserved state buffers of one SWE grid (SoA: depth and both discharges).
#[derive(Clone, Debug)]
pub struct SweState {
    pub h: Handle,
    pub hu: Handle,
    pub hv: Handle,
}

/// One explicit SWE update: reads `state_in`, writes `state_out`.
///
/// `periodic` wraps at the domain edges instead of using closed walls (tests +
/// convergence benchmarks). `nx`, `ny` and `dx` are runtime: nothing in the solver is
/// tied to a fixed resolution or world size.
pub fn launch_swe_step(
    client: &Client,
    state_in: &SweState,
    state_out: &SweState,
    bed: &Handle,
    nx: usize,
    ny: usize,
    dx: f32,
    dt: f32,
    gravity: f32,
    manning: f32,
    h_dry: f32,
    periodic: bool,
) {
    let n = nx * ny;
    let dim = 16u32;
    unsafe {
        swe_step_kernel::launch_unchecked::<f32>(
            client,
            CubeCount::Static(nx.div_ceil(dim as usize) as u32, ny.div_ceil(dim as usize) as u32, 1),
            CubeDim::new_2d(dim, dim),
            BufferArg::from_raw_parts(state_in.h.clone(), n),
            BufferArg::from_raw_parts(state_in.hu.clone(), n),
            BufferArg::from_raw_parts(state_in.hv.clone(), n),
            BufferArg::from_raw_parts(state_out.h.clone(), n),
            BufferArg::from_raw_parts(state_out.hu.clone(), n),
            BufferArg::from_raw_parts(state_out.hv.clone(), n),
            BufferArg::from_raw_parts(bed.clone(), n),
            f32::new(dt),
            f32::new(dx),
            f32::new(gravity),
            f32::new(manning),
            f32::new(h_dry),
            nx,
            ny,
            if periodic { 1u32 } else { 0u32 },
        );
    }
}

/// One explicit finite-volume SWE step, fused into a single kernel.
///
/// Each cell evaluates its four faces. The shared face between two cells is evaluated
/// twice from the identical ordered states `(L, R)`, so the fluxes are bit-identical and
/// the update is conservative. The loop over the four faces is direction-agnostic:
/// face-aligned `(normal, tangential)` velocities are mapped back to `(u, v)` after the
/// HLL solve.
#[allow(unused_assignments)]
#[cube(launch_unchecked)]
pub fn swe_step_kernel<F: Float + LaunchArg>(
    h: &[F],
    hu: &[F],
    hv: &[F],
    h_out: &mut [F],
    hu_out: &mut [F],
    hv_out: &mut [F],
    bed: &[F],
    dt: F,
    dx: F,
    gravity: F,
    manning: F,
    h_dry: F,
    nx: usize,
    ny: usize,
    periodic: u32,
) {
    let x = ABSOLUTE_POS_X as usize;
    let y = ABSOLUTE_POS_Y as usize;
    if x >= nx || y >= ny {
        terminate!();
    }

    let idx = x + y * nx;
    let h_i = h[idx];
    let hu_i = hu[idx];
    let hv_i = hv[idx];
    let b_i = bed[idx];
    let h_i_eff = if h_i > h_dry { h_i } else { F::new(0.0_f32) };

    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let half = F::new(0.5_f32);
    let g_half = half * gravity;

    // Accumulated flux divergence (per axis) and bed-slope source (per momentum axis).
    let mut div_h = zero;
    let mut div_hu = zero;
    let mut div_hv = zero;
    let mut src_hu = zero;
    let mut src_hv = zero;

    for face in 0usize..4usize {
        let dir = face / 2; // 0 = x axis, 1 = y axis
        let positive = face % 2 == 0; // +axis face (east / north) vs -axis (west / south)
        let sign = if positive { one } else { -one };

        // Neighbour cell; `inside == false` means a closed wall at the domain edge.
        let mut nxi = x;
        let mut nyi = y;
        let mut inside = true;
        if dir == 0 {
            if positive {
                if x + 1 < nx {
                    nxi = x + 1;
                } else if periodic != 0 {
                    nxi = 0;
                } else {
                    inside = false;
                }
            } else if x > 0 {
                nxi = x - 1;
            } else if periodic != 0 {
                nxi = nx - 1;
            } else {
                inside = false;
            }
        } else if positive {
            if y + 1 < ny {
                nyi = y + 1;
            } else if periodic != 0 {
                nyi = 0;
            } else {
                inside = false;
            }
        } else if y > 0 {
            nyi = y - 1;
        } else if periodic != 0 {
            nyi = ny - 1;
        } else {
            inside = false;
        }

        // Face-aligned flux (mass, normal momentum, tangential momentum) in the +axis
        // orientation, and the cell's own reconstructed depth used by the bed source.
        let mut f_m = zero;
        let mut f_n = zero;
        let mut f_t = zero;
        let mut own_h_rec = h_i_eff;

        if inside {
            let nidx = nxi + nyi * nx;
            let h_nb = h[nidx];
            let hu_nb = hu[nidx];
            let hv_nb = hv[nidx];
            let b_nb = bed[nidx];

            // Ordered (L, R) states: L is the lower-index cell along the face normal.
            let is_left = positive;
            let mut h_l = h_i;
            let mut hu_l = hu_i;
            let mut hv_l = hv_i;
            let mut b_l = b_i;
            let mut h_r = h_nb;
            let mut hu_r = hu_nb;
            let mut hv_r = hv_nb;
            let mut b_r = b_nb;
            if !is_left {
                h_l = h_nb;
                hu_l = hu_nb;
                hv_l = hv_nb;
                b_l = b_nb;
                h_r = h_i;
                hu_r = hu_i;
                hv_r = hv_i;
                b_r = b_i;
            }

            // Normal/tangential velocities of each side (zero when dry).
            let h_l_eff = if h_l > h_dry { h_l } else { zero };
            let h_r_eff = if h_r > h_dry { h_r } else { zero };
            let mut un_l = zero;
            let mut ut_l = zero;
            if h_l_eff > zero {
                if dir == 0 {
                    un_l = hu_l / h_l_eff;
                    ut_l = hv_l / h_l_eff;
                } else {
                    un_l = hv_l / h_l_eff;
                    ut_l = hu_l / h_l_eff;
                }
            }
            let mut un_r = zero;
            let mut ut_r = zero;
            if h_r_eff > zero {
                if dir == 0 {
                    un_r = hu_r / h_r_eff;
                    ut_r = hv_r / h_r_eff;
                } else {
                    un_r = hv_r / h_r_eff;
                    ut_r = hu_r / h_r_eff;
                }
            }

            // Hydrostatic reconstruction at the face.
            let b_face = if b_l > b_r { b_l } else { b_r };
            let h_l_rec = {
                let lowered = h_l_eff + b_l - b_face;
                if h_l_eff > zero {
                    if lowered > zero { lowered } else { zero }
                } else {
                    zero
                }
            };
            let h_r_rec = {
                let lowered = h_r_eff + b_r - b_face;
                if h_r_eff > zero {
                    if lowered > zero { lowered } else { zero }
                } else {
                    zero
                }
            };
            own_h_rec = if is_left { h_l_rec } else { h_r_rec };

            // Reconstructed conserved states (velocities preserved).
            let qn_l = h_l_rec * un_l;
            let qn_r = h_r_rec * un_r;
            let qt_l = h_l_rec * ut_l;
            let qt_r = h_r_rec * ut_r;

            let p_l = g_half * h_l_rec * h_l_rec;
            let p_r = g_half * h_r_rec * h_r_rec;
            let fl_m = qn_l;
            let fl_n = qn_l * un_l + p_l;
            let fl_t = qn_l * ut_l;
            let fr_m = qn_r;
            let fr_n = qn_r * un_r + p_r;
            let fr_t = qn_r * ut_r;

            let c_l = (gravity * h_l_rec).sqrt();
            let c_r = (gravity * h_r_rec).sqrt();
            let sl_a = un_l - c_l;
            let sl_b = un_r - c_r;
            let sl = if sl_a < sl_b { sl_a } else { sl_b };
            let sr_a = un_l + c_l;
            let sr_b = un_r + c_r;
            let sr = if sr_a > sr_b { sr_a } else { sr_b };

            let both_dry = h_l_rec + h_r_rec <= F::new(1e-8_f32);
            if both_dry {
                f_m = zero;
                f_n = zero;
                f_t = zero;
            } else if sl >= zero {
                f_m = fl_m;
                f_n = fl_n;
                f_t = fl_t;
            } else if sr <= zero {
                f_m = fr_m;
                f_n = fr_n;
                f_t = fr_t;
            } else if sr - sl <= F::new(SPEED_EPS) {
                f_m = zero;
                f_n = zero;
                f_t = zero;
            } else {
                // HLL: (sr*F_L - sl*F_R + sl*sr*(U_R - U_L)) / (sr - sl)
                let inv = one / (sr - sl);
                let slsr = sl * sr;
                f_m = (sr * fl_m - sl * fr_m + slsr * (h_r_rec - h_l_rec)) * inv;
                f_n = (sr * fl_n - sl * fr_n + slsr * (qn_r - qn_l)) * inv;
                f_t = (sr * fl_t - sl * fr_t + slsr * (qt_r - qt_l)) * inv;
            }
        } else {
            // Closed wall: no mass flux, pressure force on the cell, no tangential flux.
            f_m = zero;
            f_n = g_half * h_i_eff * h_i_eff;
            f_t = zero;
            own_h_rec = h_i_eff;
        }

        // Bed source for this cell from the leftover bed discontinuity at this face.
        // East/north face: -½g(h² - h*²); west/south face: +½g(h² - h*²).
        let src = -sign * g_half * (h_i_eff * h_i_eff - own_h_rec * own_h_rec);

        if dir == 0 {
            div_h = div_h + sign * f_m;
            div_hu = div_hu + sign * f_n;
            div_hv = div_hv + sign * f_t;
            src_hu = src_hu + src;
        } else {
            div_h = div_h + sign * f_m;
            div_hv = div_hv + sign * f_n;
            div_hu = div_hu + sign * f_t;
            src_hv = src_hv + src;
        }
    }

    // Explicit update (flux divergence + hydrostatic source).
    let mut h_new = h_i - dt / dx * div_h;
    let mut hu_new = hu_i - dt / dx * div_hu + dt / dx * src_hu;
    let mut hv_new = hv_i - dt / dx * div_hv + dt / dx * src_hv;

    // Positivity guard (HLL + CFL keeps h >= 0; this only catches roundoff).
    if h_new < zero {
        h_new = zero;
        hu_new = zero;
        hv_new = zero;
    }

    // Semi-implicit Manning friction: u ← u / (1 + dt*g*n²*|u|/h^(4/3)).
    if h_new > h_dry {
        let u = hu_new / h_new;
        let v = hv_new / h_new;
        let speed = (u * u + v * v).sqrt();
        let n2 = manning * manning;
        let h43 = h_new.powf(F::new(4.0_f32 / 3.0_f32));
        let denom = one + dt * gravity * n2 * speed / h43;
        hu_new = hu_new / denom;
        hv_new = hv_new / denom;
    } else {
        hu_new = zero;
        hv_new = zero;
    }

    h_out[idx] = h_new;
    hu_out[idx] = hu_new;
    hv_out[idx] = hv_new;
}

/// Manual stream brush for the SWE preview: adds `depth_add` uniformly to every
/// cell whose centre lies within `radius` of `(center_x, center_z)`. Water is
/// added at rest (momentum is left unchanged), matching the SPH stream brush
/// spawning particles with zero velocity. The host computes the exact cell
/// window from the circle; the kernel only tests the centre distance. Out-of-
/// range positions are clipped and never written.
#[cube(launch_unchecked)]
pub fn swe_add_water_kernel(
    h: &mut [f32],
    hu: &mut [f32],
    hv: &mut [f32],
    nx: usize,
    ny: usize,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
    dx: f32,
    center_x: f32,
    center_z: f32,
    radius: f32,
    depth_add: f32,
    h_dry: f32,
) {
    let lx = ABSOLUTE_POS_X as usize;
    let ly = ABSOLUTE_POS_Y as usize;
    if lx >= width || ly >= height {
        terminate!();
    }
    let x = x0 + lx;
    let y = y0 + ly;
    if x >= nx || y >= ny {
        terminate!();
    }
    let wx = (x as f32 + 0.5_f32) * dx;
    let wz = (y as f32 + 0.5_f32) * dx;
    let ddx = wx - center_x;
    let ddz = wz - center_z;
    if ddx * ddx + ddz * ddz <= radius * radius {
        let idx = x + y * nx;
        let h_old = h[idx];
        h[idx] = h_old + depth_add;
        // Pouring at rest: existing flow keeps its momentum (new water adds no
        // momentum), while a previously dry cell starts from zero discharge.
        if h_old <= h_dry {
            hu[idx] = 0.0_f32;
            hv[idx] = 0.0_f32;
        }
    }
}

/// Launches [`swe_add_water_kernel`] on the live SWE state. The host clamps the
/// brush to the grid and skips zero-area/zero-depth calls. Injection is
/// additive mass only: existing momentum is untouched and newly wetted dry
/// cells stay at rest (zero discharge).
#[allow(clippy::too_many_arguments)]
pub fn launch_swe_add_water(
    client: &Client,
    state: &SweState,
    nx: usize,
    ny: usize,
    dx: f32,
    center_x: f32,
    center_z: f32,
    radius: f32,
    depth_add: f32,
    h_dry: f32,
) {
    if !(radius > 0.0)
        || !(depth_add > 0.0)
        || !radius.is_finite()
        || !depth_add.is_finite()
        || !center_x.is_finite()
        || !center_z.is_finite()
        || !dx.is_finite()
        || dx <= 0.0
        || nx == 0
        || ny == 0
    {
        return;
    }
    let n = nx * ny;
    let gx0 = ((center_x - radius) / dx - 0.5_f32).floor();
    let gx1 = ((center_x + radius) / dx - 0.5_f32).ceil();
    let gz0 = ((center_z - radius) / dx - 0.5_f32).floor();
    let gz1 = ((center_z + radius) / dx - 0.5_f32).ceil();
    if gx1 < 0.0 || gz1 < 0.0 || gx0 > (nx - 1) as f32 || gz0 > (ny - 1) as f32 {
        return;
    }
    let x0 = gx0.max(0.0) as usize;
    let x1 = gx1.min((nx - 1) as f32) as usize;
    let y0 = gz0.max(0.0) as usize;
    let y1 = gz1.min((ny - 1) as f32) as usize;
    let width = x1.saturating_sub(x0) + 1;
    let height = y1.saturating_sub(y0) + 1;
    let dim = 16u32;
    unsafe {
        swe_add_water_kernel::launch_unchecked(
            client,
            CubeCount::Static(width.div_ceil(dim as usize) as u32, height.div_ceil(dim as usize) as u32, 1),
            CubeDim::new_2d(dim, dim),
            BufferArg::from_raw_parts(state.h.clone(), n),
            BufferArg::from_raw_parts(state.hu.clone(), n),
            BufferArg::from_raw_parts(state.hv.clone(), n),
            nx,
            ny,
            x0,
            y0,
            width,
            height,
            dx,
            f32::new(center_x),
            f32::new(center_z),
            f32::new(radius),
            f32::new(depth_add),
            f32::new(h_dry),
        );
    }
}

/// Absorbs SWE water into the soil-moisture field in place.
///
/// Shallow water is depth-averaged and sits on the bed, so every wet cell is in
/// contact. The wetting/drying rate uses the same per-tick exponential law and
/// start-of-tick soil snapshot as SPH absorption:
/// `fraction = 1 - exp(-rate * clamp(1 - S, 0, 1)^curve * dt_tick)`.
/// The absorbed volume (`absorbed_depth * dx²`) is distributed over the overlapping
/// soil-node cells by area (atomic adds into the diffused soil output), so mass is
/// conserved for any SWE/soil resolution ratio. Momentum is rescaled with depth
/// (velocity preserved); cells dropping below `h_dry` zero their momentum.
#[cube(launch_unchecked)]
pub fn swe_absorb_kernel(
    h: &mut [f32],
    hu: &mut [f32],
    hv: &mut [f32],
    soil_in: &[f32],
    soil_out: &[Atomic<f32>],
    nx: usize,
    ny: usize,
    dx: f32,
    soil_size: usize,
    soil_inv_h: f32,
    world_size: f32,
    rate: f32,
    curve: f32,
    dt_tick: f32,
    soil_delta_scale: f32,
    h_dry: f32,
) {
    let x = ABSOLUTE_POS_X as usize;
    let y = ABSOLUTE_POS_Y as usize;
    if x >= nx || y >= ny {
        terminate!();
    }
    let idx = x + y * nx;
    let hi = h[idx];
    if !(hi > h_dry) {
        terminate!();
    }
    let wx = (x as f32 + f32::new(0.5_f32)) * dx;
    let wz = (y as f32 + f32::new(0.5_f32)) * dx;

    // Bilinear soil-moisture (saturation) sample at the cell centre.
    let sx = clamp(
        wx * soil_inv_h,
        f32::new(0.0_f32),
        f32::cast_from((soil_size - 1) as f32),
    );
    let sz = clamp(
        wz * soil_inv_h,
        f32::new(0.0_f32),
        f32::cast_from((soil_size - 1) as f32),
    );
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

    let avail = clamp(
        f32::new(1.0_f32) - s,
        f32::new(0.0_f32),
        f32::new(1.0_f32),
    );
    let availability = avail.powf(curve);
    let fraction = f32::new(1.0_f32) - (-(rate * availability * dt_tick)).exp();
    let absorbed_depth = hi * fraction;
    let h_new = hi - absorbed_depth;

    h[idx] = h_new;
    if h_new > h_dry {
        let scale = h_new / hi;
        hu[idx] = hu[idx] * scale;
        hv[idx] = hv[idx] * scale;
    } else {
        hu[idx] = f32::new(0.0_f32);
        hv[idx] = f32::new(0.0_f32);
    }

    if absorbed_depth > f32::new(0.0_f32) {
        // Spread the absorbed volume across the soil-node cells (Voronoi cells around
        // the grid nodes, clamped to the world at both edges) overlapping this SWE cell.
        let soil_h = f32::new(1.0_f32) / soil_inv_h;
        let half = f32::new(0.5_f32) * dx;
        let xlo = wx - half;
        let xhi = wx + half;
        let zlo = wz - half;
        let zhi = wz + half;
        let last = f32::cast_from((soil_size - 1) as f32);
        let mut bx0 = usize::cast_from(clamp(
            (xlo * soil_inv_h + f32::new(0.5_f32)).floor(),
            f32::new(0.0_f32),
            last,
        ));
        let bx1 = usize::cast_from(clamp(
            (xhi * soil_inv_h + f32::new(0.5_f32)).floor(),
            f32::new(0.0_f32),
            last,
        ));
        while bx0 <= bx1 {
            let nx_lo = if bx0 == 0 {
                f32::new(0.0_f32)
            } else {
                (f32::cast_from(bx0 as f32) - f32::new(0.5_f32)) * soil_h
            };
            let nx_hi = if bx0 == soil_size - 1 {
                world_size
            } else {
                (f32::cast_from(bx0 as f32) + f32::new(0.5_f32)) * soil_h
            };
            let ox = xhi.min(nx_hi) - xlo.max(nx_lo);
            if ox > f32::new(0.0_f32) {
                let mut bz0 = usize::cast_from(clamp(
                    (zlo * soil_inv_h + f32::new(0.5_f32)).floor(),
                    f32::new(0.0_f32),
                    last,
                ));
                let bz1 = usize::cast_from(clamp(
                    (zhi * soil_inv_h + f32::new(0.5_f32)).floor(),
                    f32::new(0.0_f32),
                    last,
                ));
                while bz0 <= bz1 {
                    let nz_lo = if bz0 == 0 {
                        f32::new(0.0_f32)
                    } else {
                        (f32::cast_from(bz0 as f32) - f32::new(0.5_f32)) * soil_h
                    };
                    let nz_hi = if bz0 == soil_size - 1 {
                        world_size
                    } else {
                        (f32::cast_from(bz0 as f32) + f32::new(0.5_f32)) * soil_h
                    };
                    let oz = zhi.min(nz_hi) - zlo.max(nz_lo);
                    if oz > f32::new(0.0_f32) {
                        let delta_s = absorbed_depth * ox * oz * soil_delta_scale;
                        soil_out[bx0 + bz0 * soil_size].fetch_add(delta_s);
                    }
                    bz0 = bz0 + 1;
                }
            }
            bx0 = bx0 + 1;
        }
    }
}

/// Launches [`swe_absorb_kernel`] on the live SWE state (f32-atomic backends only).
#[allow(clippy::too_many_arguments)]
pub fn launch_swe_absorb(
    client: &Client,
    state: &SweState,
    soil_in: &Handle,
    soil_out: &Handle,
    nx: usize,
    ny: usize,
    dx: f32,
    soil_size: usize,
    soil_h: f32,
    soil_depth: f32,
    soil_porosity: f32,
    world_size: f32,
    rate: f32,
    curve: f32,
    dt_tick: f32,
    h_dry: f32,
) {
    let n = nx * ny;
    let dim = 16u32;
    let soil_inv_h = 1.0 / soil_h;
    let soil_delta_scale = 1.0 / (soil_h * soil_h * soil_depth * soil_porosity);
    unsafe {
        swe_absorb_kernel::launch_unchecked(
            client,
            CubeCount::Static(
                nx.div_ceil(dim as usize) as u32,
                ny.div_ceil(dim as usize) as u32,
                1,
            ),
            CubeDim::new_2d(dim, dim),
            BufferArg::from_raw_parts(state.h.clone(), n),
            BufferArg::from_raw_parts(state.hu.clone(), n),
            BufferArg::from_raw_parts(state.hv.clone(), n),
            BufferArg::from_raw_parts(soil_in.clone(), soil_size * soil_size),
            BufferArg::from_raw_parts(soil_out.clone(), soil_size * soil_size + 1),
            nx,
            ny,
            f32::new(dx),
            soil_size,
            f32::new(soil_inv_h),
            f32::new(world_size),
            f32::new(rate),
            f32::new(curve),
            f32::new(dt_tick),
            f32::new(soil_delta_scale),
            f32::new(h_dry),
        );
    }
}

/// Converts the SWE state into the water-surface render stream: one `Rgba32Float` texel
/// per cell `[surface_height, depth, coverage, flow_speed]`. Cells deeper than `h_vis`
/// ([`RENDER_MIN_DEPTH`]) carry `b + h` (the actual free surface), coverage 1 and the
/// depth-averaged flow speed `|(hu, hv)| / h` in `.w` (used by the renderer for
/// flow-aligned detail advection and flow foam); cells at/below the static render
/// threshold store the terrain bed height with coverage 0 so thin numerical films never
/// render as a sheet on slopes, while the shader's bed-aware height blend brings the
/// mesh smoothly down to the terrain at the shoreline.
pub fn launch_swe_to_texels(
    client: &Client,
    state: &SweState,
    bed: &Handle,
    texels: &Handle,
    nx: usize,
    ny: usize,
    h_vis: f32,
) {
    let n = nx * ny;
    let dim = 16u32;
    unsafe {
        swe_to_texels_kernel::launch_unchecked::<f32>(
            client,
            CubeCount::Static(nx.div_ceil(dim as usize) as u32, ny.div_ceil(dim as usize) as u32, 1),
            CubeDim::new_2d(dim, dim),
            BufferArg::from_raw_parts(state.h.clone(), n),
            BufferArg::from_raw_parts(state.hu.clone(), n),
            BufferArg::from_raw_parts(state.hv.clone(), n),
            BufferArg::from_raw_parts(bed.clone(), n),
            BufferArg::from_raw_parts(texels.clone(), n * 4),
            nx,
            ny,
            f32::new(h_vis),
        );
    }
}

#[cube(launch_unchecked)]
pub fn swe_to_texels_kernel<F: Float + LaunchArg>(
    h: &[F],
    hu: &[F],
    hv: &[F],
    bed: &[F],
    out: &mut [F],
    nx: usize,
    ny: usize,
    h_vis: F,
) {
    let x = ABSOLUTE_POS_X as usize;
    let y = ABSOLUTE_POS_Y as usize;
    if x >= nx || y >= ny {
        terminate!();
    }
    let idx = x + y * nx;
    let h_i = h[idx];
    let b = bed[idx];
    let base = idx * 4;
    if h_i > h_vis {
        let hu_i = hu[idx];
        let hv_i = hv[idx];
        let speed = (hu_i * hu_i + hv_i * hv_i).sqrt() / h_i.max(F::new(1.0e-4_f32));
        out[base] = b + h_i;
        out[base + 1] = h_i;
        out[base + 2] = F::new(1.0_f32);
        out[base + 3] = speed;
    } else {
        out[base] = b;
        out[base + 1] = F::new(0.0_f32);
        out[base + 2] = F::new(0.0_f32);
        out[base + 3] = F::new(0.0_f32);
    }
}

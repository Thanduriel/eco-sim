//! Standard finite-volume SWE test battery (run on both the CPU and GPU cubecl
//! runtimes via `test_util::run_on_all_backends`).

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::physics::*;
use crate::test_util::run_on_all_backends;

fn bytes(data: &[f32]) -> cubecl::bytes::Bytes {
    cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(data).to_vec())
}

fn upload(client: &Client, data: &[f32]) -> Handle {
    let handle = client.empty(data.len() * core::mem::size_of::<f32>());
    client.write(&handle, bytes(data));
    handle
}

fn download(client: &Client, handle: &Handle) -> Vec<f32> {
    bevy::tasks::block_on(client.sync()).unwrap();
    f32::from_bytes(&client.read_one_unchecked(handle.clone())).to_vec()
}

/// Minimal solver rig: ping-pong `(h, hu, hv)` state + static bed.
struct Rig {
    client: Client,
    a: SweState,
    b: SweState,
    bed: Handle,
    nx: usize,
    ny: usize,
    dx: f32,
    dt: f32,
    gravity: f32,
    manning: f32,
    periodic: bool,
    current_is_b: bool,
}

impl Rig {
    fn new(
        client: &Client,
        nx: usize,
        ny: usize,
        world_size: f32,
        h: &[f32],
        hu: &[f32],
        hv: &[f32],
        bed: &[f32],
    ) -> Self {
        assert_eq!(h.len(), nx * ny);
        assert_eq!(hu.len(), nx * ny);
        assert_eq!(hv.len(), nx * ny);
        assert_eq!(bed.len(), nx * ny);
        let a = SweState {
            h: upload(client, h),
            hu: upload(client, hu),
            hv: upload(client, hv),
        };
        let zero = vec![0.0f32; nx * ny];
        let b = SweState {
            h: upload(client, &zero),
            hu: upload(client, &zero),
            hv: upload(client, &zero),
        };
        Self {
            client: client.clone(),
            a,
            b,
            bed: upload(client, bed),
            nx,
            ny,
            dx: world_size / nx as f32,
            dt: 0.0,
            gravity: GRAVITY,
            manning: 0.0,
            periodic: false,
            current_is_b: false,
        }
    }

    fn state(&self) -> &SweState {
        if self.current_is_b { &self.b } else { &self.a }
    }

    fn step(&mut self, steps: usize) {
        for _ in 0..steps {
            let (src, dst) = if self.current_is_b {
                (self.b.clone(), self.a.clone())
            } else {
                (self.a.clone(), self.b.clone())
            };
            launch_swe_step(
                &self.client,
                &src,
                &dst,
                &self.bed,
                self.nx,
                self.ny,
                self.dx,
                self.dt,
                self.gravity,
                self.manning,
                H_DRY,
                self.periodic,
            );
            self.current_is_b = !self.current_is_b;
        }
        bevy::tasks::block_on(self.client.sync()).unwrap();
    }

    fn read(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let s = self.state();
        (
            download(&self.client, &s.h),
            download(&self.client, &s.hu),
            download(&self.client, &s.hv),
        )
    }
}

fn flat_bed(n: usize) -> Vec<f32> {
    vec![0.0; n]
}

fn total(h: &[f32], dx: f32) -> f64 {
    h.iter().map(|&v| v as f64).sum::<f64>() * (dx as f64) * (dx as f64)
}

fn max_abs(v: &[f32]) -> f32 {
    v.iter().fold(0.0f32, |a, &b| a.max(b.abs()))
}

fn assert_finite(h: &[f32], hu: &[f32], hv: &[f32]) {
    for (name, arr) in [("h", h), ("hu", hu), ("hv", hv)] {
        assert!(
            arr.iter().all(|v| v.is_finite()),
            "{name} contains a non-finite value"
        );
    }
    assert!(
        h.iter().all(|&v| v >= 0.0),
        "negative depth: min = {}",
        h.iter().copied().fold(f32::INFINITY, f32::min)
    );
}

// ---------------------------------------------------------------------------
// 1. Lake at rest (flat, bump, wet/dry shoreline): well-balancedness.
// ---------------------------------------------------------------------------

#[test]
fn lake_at_rest_is_stationary() {
    // Flat bed + bump + a sloping bed whose high side is dry: h + b = const over wet
    // cells, dry cells have h = 0. Closed walls, frictionless.
    let nx = 40usize;
    let ny = 20usize;
    let world = 40.0f32;
    let dx = world / nx as f32;
    let level = 1.0f32;
    for case in 0..2 {
        run_on_all_backends(move |client| {
            let n = nx * ny;
            let mut bed = vec![0.0f32; n];
            if case == 1 {
                for y in 0..ny {
                    for x in 0..nx {
                        let xf = (x as f32 + 0.5) * dx;
                        let yf = (y as f32 + 0.5) * dx;
                        // A bump and a rising slope that leaves the right side dry.
                        let bump = 0.6 * (-((xf - 10.0).powi(2) + (yf - 10.0).powi(2)) / 20.0).exp();
                        let slope = 0.04 * (xf - 20.0);
                        bed[x + y * nx] = bump + slope;
                    }
                }
            }
            let h: Vec<f32> = bed
                .iter()
                .map(|&b| (level - b).max(0.0))
                .collect();
            let hu = vec![0.0f32; n];
            let hv = vec![0.0f32; n];
            let mut rig = Rig::new(client, nx, ny, world, &h, &hu, &hv, &bed);
            let c = (GRAVITY * level).sqrt();
            rig.dt = 0.3 * dx / c;
            rig.manning = 0.0;
            rig.periodic = false;

            let mass0 = total(&h, dx);
            rig.step(150);
            let (h1, hu1, hv1) = rig.read();
            assert_finite(&h1, &hu1, &hv1);

            // Velocities stay at roundoff; the free surface stays at `level`.
            let max_q = max_abs(&hu1).max(max_abs(&hv1));
            assert!(
                max_q < 1e-4,
                "case {case}: lake at rest generated momentum {max_q}"
            );
            let mut max_surface_err = 0.0f32;
            for i in 0..n {
                if h1[i] > 1e-3 {
                    let eta = h1[i] + bed[i];
                    max_surface_err = max_surface_err.max((eta - level).abs());
                }
            }
            assert!(
                max_surface_err < 1e-4,
                "case {case}: free surface drifted by {max_surface_err}"
            );
            let mass1 = total(&h1, dx);
            assert!(
                ((mass1 - mass0) / mass0).abs() < 1e-5,
                "case {case}: mass drift {} -> {}",
                mass0,
                mass1
            );
        });
    }
}

// ---------------------------------------------------------------------------
// 2. Conservation + positivity in a closed basin / periodic box.
// ---------------------------------------------------------------------------

#[test]
fn mass_positivity_and_periodic_momentum() {
    let nx = 48usize;
    let ny = 48usize;
    let world = 48.0f32;
    let dx = world / nx as f32;
    let n = nx * ny;

    // Closed bumpy basin with a dam-break-like initial depth and an initial swirl.
    let mut bed = vec![0.0f32; n];
    let mut h = vec![0.0f32; n];
    let mut hu = vec![0.0f32; n];
    let mut hv = vec![0.0f32; n];
    for y in 0..ny {
        for x in 0..nx {
            let xf = (x as f32 + 0.5) * dx;
            let yf = (y as f32 + 0.5) * dx;
            let b = 0.3 * ((xf - 24.0) / 6.0).sin() * ((yf - 24.0) / 7.0).cos();
            let d = if xf < 20.0 { 1.5 } else { 0.2 };
            bed[x + y * nx] = b;
            h[x + y * nx] = d;
            hu[x + y * nx] = 0.1 * d;
            hv[x + y * nx] = -0.05 * d;
        }
    }
    run_on_all_backends(move |client| {
        let mut rig = Rig::new(client, nx, ny, world, &h, &hu, &hv, &bed);
        let c = (GRAVITY * 1.5).sqrt();
        rig.dt = 0.22 * dx / c;
        rig.manning = 0.02;
        rig.periodic = false;
        let mass0 = total(&h, dx);
        rig.step(300);
        let (h1, hu1, hv1) = rig.read();
        assert_finite(&h1, &hu1, &hv1);
        let mass1 = total(&h1, dx);
        assert!(
            ((mass1 - mass0) / mass0).abs() < 2e-5,
            "closed-basin mass drift {} -> {}",
            mass0,
            mass1
        );
    });

    // Periodic flat bed, frictionless: mass and both momentum components are conserved.
    let pbed = vec![0.0f32; n];
    let mut ph = vec![1.0f32; n];
    let mut phu = vec![0.0f32; n];
    let mut phv = vec![0.0f32; n];
    for y in 0..ny {
        for x in 0..nx {
            let xf = (x as f32 + 0.5) * dx;
            ph[x + y * nx] = 1.0 + 0.1 * (2.0 * std::f32::consts::PI * xf / world).sin();
            phu[x + y * nx] = 0.2 * ph[x + y * nx];
            phv[x + y * nx] = -0.1 * ph[x + y * nx];
        }
    }
    run_on_all_backends(move |client| {
        let mut rig = Rig::new(client, nx, ny, world, &ph, &phu, &phv, &pbed);
        rig.dt = 0.25 * dx / (GRAVITY * 1.1).sqrt();
        rig.periodic = true;
        rig.manning = 0.0;
        let m0 = total(&ph, dx);
        let px0: f64 = phu.iter().map(|&v| v as f64).sum::<f64>() * dx as f64;
        let py0: f64 = phv.iter().map(|&v| v as f64).sum::<f64>() * dx as f64;
        rig.step(200);
        let (h1, hu1, hv1) = rig.read();
        assert_finite(&h1, &hu1, &hv1);
        let m1 = total(&h1, dx);
        assert!(((m1 - m0) / m0).abs() < 1e-5, "periodic mass drift");
        let px1: f64 = hu1.iter().map(|&v| v as f64).sum::<f64>() * dx as f64;
        let py1: f64 = hv1.iter().map(|&v| v as f64).sum::<f64>() * dx as f64;
        assert!(
            (px1 - px0).abs() < 0.02 * px0.abs().max(1.0) + 0.02,
            "periodic x-momentum drift {px0} -> {px1}"
        );
        assert!(
            (py1 - py0).abs() < 0.02 * py0.abs().max(1.0) + 0.02,
            "periodic y-momentum drift {py0} -> {py1}"
        );
    });
}

// ---------------------------------------------------------------------------
// 3. Ritter dry-bed dam break: analytic profile + first-order convergence.
// ---------------------------------------------------------------------------

fn ritter_exact(x: f32, t: f32, h0: f32, g: f32) -> f32 {
    let c0 = (g * h0).sqrt();
    if x < -c0 * t {
        h0
    } else if x < 2.0 * c0 * t {
        let c = (2.0 * c0 - x / t) / 3.0;
        c * c / g
    } else {
        0.0
    }
}

fn ritter_l1(client: &Client, nx: usize) -> f32 {
    let world = 64.0f32;
    let ny = 1usize;
    let dx = world / nx as f32;
    let h0 = 1.0f32;
    let dam_x = 16.0f32;
    let mut h = vec![0.0f32; nx];
    for i in 0..nx {
        let x = (i as f32 + 0.5) * dx;
        h[i] = if x < dam_x { h0 } else { 0.0 };
    }
    let hu = vec![0.0f32; nx];
    let hv = vec![0.0f32; nx];
    let bed = flat_bed(nx);
    let mut rig = Rig::new(client, nx, ny, world, &h, &hu, &hv, &bed);
    let c0 = (GRAVITY * h0).sqrt();
    // Conservative CFL: the front moves at up to 2*c0.
    rig.dt = 0.12 * dx / c0;
    let t_end = 2.0f32;
    let steps = (t_end / rig.dt).round() as usize;
    let dt = t_end / steps as f32;
    rig.dt = dt;
    rig.step(steps);
    let (h1, _, _) = rig.read();
    // Compare away from the left wall and on a common support; include the wet/dry
    // front region (the HLL smears it over a few cells).
    let mut err = 0.0f32;
    for i in 0..nx {
        let x = (i as f32 + 0.5) * dx;
        let exact = ritter_exact(x - dam_x, t_end, h0, GRAVITY);
        err += (h1[i] - exact).abs() * dx;
    }
    err / (h0 * 40.0)
}

#[test]
fn ritter_dam_break_matches_exact_and_converges() {
    let mut errors = Vec::new();
    for nx in [64usize, 128, 256] {
        let err = std::sync::Mutex::new(0.0f32);
        run_on_all_backends(|client| {
            let e = ritter_l1(client, nx);
            *err.lock().unwrap() = e;
        });
        errors.push(err.into_inner().unwrap());
    }
    // First-order HLL: the error must fall under refinement (allowing some slack for the
    // discrete front crossing cells during the fixed-time comparison).
    assert!(
        errors[0] > errors[1] && errors[1] > errors[2],
        "Ritter L1 errors did not decrease: {errors:?}"
    );
    assert!(
        errors[0] < 0.08,
        "Ritter L1 error too large at nx=64: {}",
        errors[0]
    );
    let rate1 = (errors[0] / errors[1]).log2();
    let rate2 = (errors[1] / errors[2]).log2();
    assert!(
        rate1 > 0.5 && rate2 > 0.5 && rate1 < 1.8 && rate2 < 1.8,
        "Ritter convergence rates out of range: {rate1:.2}, {rate2:.2} (errors {errors:?})"
    );
}

// ---------------------------------------------------------------------------
// 4. Smooth periodic wave: spatial convergence against the linear solution.
// ---------------------------------------------------------------------------

#[test]
fn smooth_periodic_wave_converges() {
    let errors = std::sync::Mutex::new(Vec::<f32>::new());
    let world = 64.0f32;
    let h0 = 1.0f32;
    let amp = 0.01f32;
    let c0 = (GRAVITY * h0).sqrt();
    let t_end = 4.0f32;
    for nx in [32usize, 64, 128] {
        run_on_all_backends(|client| {
            let ny = 1usize;
            let dx = world / nx as f32;
            let k = 2.0 * std::f32::consts::PI / world;
            let mut h = vec![0.0f32; nx];
            let mut hu = vec![0.0f32; nx];
            let hv = vec![0.0f32; nx];
            for i in 0..nx {
                let x = (i as f32 + 0.5) * dx;
                let eta = amp * (k * x).sin();
                h[i] = h0 + eta;
                // Right-going linear wave: u = g/c0 * eta, hu = h0*u = c0*eta.
                hu[i] = c0 * eta;
            }
            let bed = flat_bed(nx);
            let mut rig = Rig::new(client, nx, ny, world, &h, &hu, &hv, &bed);
            rig.dt = 0.2 * dx / c0;
            let steps = (t_end / rig.dt).round() as usize;
            rig.dt = t_end / steps as f32;
            rig.periodic = true;
            rig.manning = 0.0;
            rig.step(steps);
            let (h1, _, _) = rig.read();
            let mut err = 0.0f32;
            for i in 0..nx {
                let x = (i as f32 + 0.5) * dx;
                let phase = k * (x - c0 * t_end);
                let eta_exact = amp * phase.sin();
                let h_exact = h0 + eta_exact;
                err += (h1[i] - h_exact).abs() * dx;
            }
            errors.lock().unwrap().push(err / (amp * world));
        });
    }
    let errors = errors.into_inner().unwrap();
    assert!(
        errors[0] > errors[1] && errors[1] > errors[2],
        "smooth wave error did not decrease: {errors:?}"
    );
    assert!(
        errors[1] < 0.4 && errors[2] < 0.35,
        "smooth wave relative error too large: {errors:?}"
    );
    let rate = (errors[1] / errors[2]).log2();
    assert!(
        rate > 0.5 && rate < 1.8,
        "smooth wave convergence rate out of range: {rate:.2} ({errors:?})"
    );
}

// ---------------------------------------------------------------------------
// 5. Thacker parabolic bowl: exact oscillating solution with moving shoreline.
// ---------------------------------------------------------------------------

fn thacker_state(
    x: f32,
    y: f32,
    t: f32,
    h0: f32,
    l: f32,
    a: f32,
    g: f32,
) -> (f32, f32, f32) {
    let omega = (8.0 * g * h0).sqrt() / l;
    let d = 1.0 - a * (omega * t).cos();
    let c = (1.0 - a * a).sqrt();
    let f = c / d;
    let r2 = x * x + y * y;
    let h = h0 * (f - f * f * r2 / (l * l));
    let alpha = (a * omega * 0.5) * (omega * t).sin() / d;
    (h, alpha * x, alpha * y)
}

#[test]
fn thacker_parabolic_bowl_matches_exact() {
    let nx = 64usize;
    let world = 48.0f32;
    let h0 = 1.0f32;
    let l = 9.0f32;
    let a = 0.2f32;
    let t_end = 1.5f32;
    run_on_all_backends(move |client| {
        let ny = nx;
        let dx = world / nx as f32;
        let n = nx * ny;
        let mut bed = vec![0.0f32; n];
        let mut h = vec![0.0f32; n];
        let mut hu = vec![0.0f32; n];
        let mut hv = vec![0.0f32; n];
        for j in 0..ny {
            for i in 0..nx {
                let x = (i as f32 + 0.5) * dx - world * 0.5;
                let y = (j as f32 + 0.5) * dx - world * 0.5;
                let r2 = x * x + y * y;
                bed[i + j * nx] = h0 * (r2 / (l * l) - 1.0);
                let (ht, ut, vt) = thacker_state(x, y, 0.0, h0, l, a, GRAVITY);
                h[i + j * nx] = ht.max(0.0);
                hu[i + j * nx] = ht.max(0.0) * ut;
                hv[i + j * nx] = ht.max(0.0) * vt;
            }
        }
        let mut rig = Rig::new(client, nx, ny, world, &h, &hu, &hv, &bed);
        rig.dt = 0.12 * dx / (GRAVITY * h0).sqrt();
        let steps = (t_end / rig.dt).round() as usize;
        rig.dt = t_end / steps as f32;
        rig.manning = 0.0;
        let mass0 = total(&h, dx);
        rig.step(steps);
        let (h1, hu1, hv1) = rig.read();
        assert_finite(&h1, &hu1, &hv1);
        let mass1 = total(&h1, dx);
        assert!(
            ((mass1 - mass0) / mass0).abs() < 2e-4,
            "Thacker mass drift {} -> {}",
            mass0,
            mass1
        );
        // Compare depth + discharges against the exact solution on the wet region.
        let mut err_h = 0.0f64;
        let mut err_q = 0.0f64;
        let mut area = 0.0f64;
        for j in 0..ny {
            for i in 0..nx {
                let x = (i as f32 + 0.5) * dx - world * 0.5;
                let y = (j as f32 + 0.5) * dx - world * 0.5;
                let (ht, ut, vt) = thacker_state(x, y, t_end, h0, l, a, GRAVITY);
                let ht = ht.max(0.0);
                let k = i + j * nx;
                err_h += (h1[k] - ht).abs() as f64;
                err_q += ((hu1[k] - ht * ut).abs() + (hv1[k] - ht * vt).abs()) as f64;
                area += 1.0;
            }
        }
        let rel_h = err_h / (h0 as f64 * area);
        let rel_q = err_q / ((GRAVITY * h0).sqrt() as f64 * h0 as f64 * area);
        assert!(rel_h < 0.03, "Thacker depth L1 error {rel_h}");
        assert!(rel_q < 0.08, "Thacker discharge L1 error {rel_q}");
    });
}

// ---------------------------------------------------------------------------
// 6. Manning friction: analytic uniform deceleration; sloshing decays to rest.
// ---------------------------------------------------------------------------

#[test]
fn manning_friction_matches_analytic_deceleration() {
    let nx = 16usize;
    let world = 16.0f32;
    let h0 = 1.0f32;
    let u0 = 0.5f32;
    let n_manning = 0.03f32;
    let t_end = 2.0f32;
    run_on_all_backends(move |client| {
        let ny = 1usize;
        let h = vec![h0; nx];
        let hu = vec![h0 * u0; nx];
        let hv = vec![0.0f32; nx];
        let bed = flat_bed(nx);
        let mut rig = Rig::new(client, nx, ny, world, &h, &hu, &hv, &bed);
        let dt = 0.01f32;
        let steps = (t_end / dt).round() as usize;
        rig.dt = t_end / steps as f32;
        rig.manning = n_manning;
        rig.periodic = true;
        rig.step(steps);
        let (h1, hu1, hv1) = rig.read();
        assert_finite(&h1, &hu1, &hv1);
        let u_mean = hu1.iter().sum::<f32>() / (nx as f32 * h0);
        // Exact ODE for friction-only uniform flow: du/dt = -g n² u² / h^(4/3),
        // u(t) = u0 / (1 + g n² u0 t / h^(4/3)).
        let expected = u0 / (1.0 + GRAVITY * n_manning * n_manning * u0 * t_end / h0.powf(4.0 / 3.0));
        assert!(
            (u_mean - expected).abs() < 0.01,
            "friction deceleration: got {u_mean}, expected {expected}"
        );
        assert!(u_mean < u0, "friction did not slow the flow");
    });
}

#[test]
fn sloshing_decays_to_rest_with_friction() {
    let nx = 48usize;
    let world = 48.0f32;
    let h0 = 0.5f32;
    run_on_all_backends(move |client| {
        let ny = 8usize;
        let dx = world / nx as f32;
        let n = nx * ny;
        let bed = flat_bed(n);
        let mut h = vec![0.0f32; n];
        for y in 0..ny {
            for x in 0..nx {
                let xf = (x as f32 + 0.5) * dx;
                let eta = 0.08 * (2.0 * std::f32::consts::PI * xf / world).sin();
                h[x + y * nx] = h0 + eta;
            }
        }
        let hu = vec![0.0f32; n];
        let hv = vec![0.0f32; n];
        let mut rig = Rig::new(client, nx, ny, world, &h, &hu, &hv, &bed);
        let c = (GRAVITY * h0).sqrt();
        rig.dt = 0.2 * dx / c;
        rig.manning = 0.15;
        rig.periodic = true;
        let mass0 = total(&h, dx);
        rig.step(2000);
        let (h1, hu1, hv1) = rig.read();
        assert_finite(&h1, &hu1, &hv1);
        let mass1 = total(&h1, dx);
        assert!(((mass1 - mass0) / mass0).abs() < 1e-5, "slosh mass drift");
        let ke: f32 = hu1
            .iter()
            .zip(hv1.iter())
            .zip(h1.iter())
            .map(|((&qx, &qy), &d)| if d > 1e-4 { (qx * qx + qy * qy) / d } else { 0.0 })
            .sum::<f32>();
        let qmax = max_abs(&hu1).max(max_abs(&hv1));
        assert!(
            qmax < 0.02 && ke < 0.02,
            "friction did not settle the slosh: qmax={qmax}, ke={ke}"
        );
        let eta_var = h1
            .iter()
            .fold(0.0f32, |m, &v| m.max((v - h0).abs()));
        assert!(
            eta_var < 0.015,
            "surface amplitude did not decay: max deviation {eta_var}"
        );
    });
}

// ---------------------------------------------------------------------------
// 7. 2D radial dam break: symmetry and conservation.
// ---------------------------------------------------------------------------

#[test]
fn radial_dam_break_preserves_symmetry_and_mass() {
    let nx = 64usize;
    let world = 64.0f32;
    run_on_all_backends(move |client| {
        let ny = nx;
        let dx = world / nx as f32;
        let n = nx * ny;
        let bed = flat_bed(n);
        let mut h = vec![0.0f32; n];
        for y in 0..ny {
            for x in 0..nx {
                let xf = (x as f32 + 0.5) * dx - world * 0.5;
                let yf = (y as f32 + 0.5) * dx - world * 0.5;
                h[x + y * nx] = if xf * xf + yf * yf < 8.0 * 8.0 { 1.5 } else { 0.1 };
            }
        }
        let hu = vec![0.0f32; n];
        let hv = vec![0.0f32; n];
        let mut rig = Rig::new(client, nx, ny, world, &h, &hu, &hv, &bed);
        let c = (GRAVITY * 1.5).sqrt();
        rig.dt = 0.2 * dx / c;
        rig.manning = 0.01;
        rig.periodic = false;
        let mass0 = total(&h, dx);
        rig.step(80);
        let (h1, hu1, hv1) = rig.read();
        assert_finite(&h1, &hu1, &hv1);
        let mass1 = total(&h1, dx);
        assert!(((mass1 - mass0) / mass0).abs() < 1e-4, "radial dam mass drift");
        let mut sym_x = 0.0f32;
        let mut sym_y = 0.0f32;
        for y in 0..ny {
            for x in 0..nx {
                let v = h1[x + y * nx];
                sym_x = sym_x.max((v - h1[(nx - 1 - x) + y * nx]).abs());
                sym_y = sym_y.max((v - h1[x + (ny - 1 - y) * nx]).abs());
            }
        }
        let scale = h1.iter().copied().fold(0.0f32, f32::max);
        assert!(
            sym_x < 1e-4 * scale && sym_y < 1e-4 * scale,
            "radial symmetry broken: x={sym_x}, y={sym_y}, scale={scale}"
        );
    });
}

// ---------------------------------------------------------------------------
// 8. Longer-run stress test: stays finite and positive on bumpy terrain.
// ---------------------------------------------------------------------------

#[test]
fn long_run_bumpy_basin_stays_finite_and_positive() {
    let nx = 64usize;
    let world = 64.0f32;
    run_on_all_backends(move |client| {
        let ny = nx;
        let dx = world / nx as f32;
        let n = nx * ny;
        let mut bed = vec![0.0f32; n];
        let mut h = vec![0.0f32; n];
        for y in 0..ny {
            for x in 0..nx {
                let xf = (x as f32 + 0.5) * dx;
                let yf = (y as f32 + 0.5) * dx;
                let b = 0.8
                    * ((xf / 7.0).sin() * (yf / 9.0).cos()
                        + 0.5 * ((xf + yf) / 13.0).sin());
                bed[x + y * nx] = b;
                // A wet region on the left, dry on the right.
                h[x + y * nx] = if xf < 30.0 { (2.0 - b).max(0.0) } else { 0.0 };
            }
        }
        let hu = vec![0.0f32; n];
        let hv = vec![0.0f32; n];
        let mut rig = Rig::new(client, nx, ny, world, &h, &hu, &hv, &bed);
        rig.dt = 0.15 * dx / (GRAVITY * 2.8).sqrt();
        rig.manning = 0.03;
        rig.periodic = false;
        let mass0 = total(&h, dx);
        rig.step(400);
        let (h1, hu1, hv1) = rig.read();
        assert_finite(&h1, &hu1, &hv1);
        let mass1 = total(&h1, dx);
        assert!(
            ((mass1 - mass0) / mass0).abs() < 5e-5,
            "long-run mass drift {} -> {}",
            mass0,
            mass1
        );
    });
}

// ---------------------------------------------------------------------------
// App scheduling helper: CFL-limited substeps + hard cap.
// ---------------------------------------------------------------------------

#[test]
fn cfl_substep_rule_scales_with_dx_and_speed_and_respects_cap() {
    let dt_tick = 1.0 / 60.0;
    // speed 10 m/s, dx 0.125, cfl 0.45 -> dt <= 0.005625 -> 3 steps
    let n = substeps_for_cfl(dt_tick, 0.125, 10.0, 0.45, 64);
    assert_eq!(n, 3);
    // halving dx doubles the substeps (same dt_tick and cfl)
    let n2 = substeps_for_cfl(dt_tick, 0.0625, 10.0, 0.45, 64);
    assert_eq!(n2, 6);
    // halving the max CFL doubles the substeps
    let n3 = substeps_for_cfl(dt_tick, 0.125, 10.0, 0.225, 64);
    assert_eq!(n3, 6);
    // hard cap clamps an overloaded configuration
    assert_eq!(substeps_for_cfl(dt_tick, 0.01, 100.0, 0.45, 8), 8);
    // always at least one substep
    assert_eq!(substeps_for_cfl(dt_tick, 10.0, 0.1, 0.45, 64), 1);
}



// ---------------------------------------------------------------------------
// 10. Soil absorption: exponential wetting, mass-conserving soil deposits,
// momentum rescaling, availability curve and saturation cutoff.
// ---------------------------------------------------------------------------

#[test]
fn swe_absorption_deposits_into_soil_conserves_mass_and_stops_at_saturation() {
    let _gpu_guard = crate::test_util::lock_gpu();
    let Some(client) = crate::test_util::test_gpu_client() else {
        eprintln!("no GPU adapter; SWE absorption test skipped");
        return;
    };
    if !crate::test_util::test_gpu_has_f32_atomics() {
        eprintln!("adapter lacks SHADER_FLOAT32_ATOMIC; SWE absorption test skipped");
        return;
    }
    let nx = 4usize;
    let ny = 4usize;
    let world = 4.0f32;
    let dx = world / nx as f32;
    let n = nx * ny;
    // Soil finer than the SWE grid so an absorbed cell has to spread its volume over
    // several overlapping soil nodes.
    let soil_size = 8usize;
    let soil_n = soil_size * soil_size;
    let soil_h = world / soil_size as f32;
    let soil_depth = 2.0f32;
    let soil_porosity = 0.4f32;
    let rate = 60.0f32;
    let dt = 1.0f32 / 60.0f32;
    let h0 = vec![1.0f32; n];
    let hu0 = vec![2.0f32; n];
    let hv0 = vec![-1.0f32; n];
    let state = SweState {
        h: upload(&client, &h0),
        hu: upload(&client, &hu0),
        hv: upload(&client, &hv0),
    };
    let soil_in = upload(&client, &vec![0.0f32; soil_n]);
    let soil_out = upload(&client, &vec![0.0f32; soil_n + 1]);

    let sync = || bevy::tasks::block_on(client.sync()).unwrap();

    // Dry soil, full rate: fraction = 1 - exp(-rate * dt).
    launch_swe_absorb(
        &client,
        &state,
        &soil_in,
        &soil_out,
        nx,
        ny,
        dx,
        soil_size,
        soil_h,
        soil_depth,
        soil_porosity,
        world,
        rate,
        1.0,
        dt,
        H_DRY,
    );
    sync();
    let h1 = download(&client, &state.h);
    let hu1 = download(&client, &state.hu);
    let hv1 = download(&client, &state.hv);
    let fraction = 1.0 - (-(rate * dt)).exp();
    let expected_h = 1.0 - fraction;
    for i in 0..n {
        assert!(
            (h1[i] - expected_h).abs() < 1e-4,
            "cell {i}: h={} expected {expected_h}",
            h1[i]
        );
        // Momentum scales with depth: velocity is preserved while the cell stays wet.
        assert!((hu1[i] / h1[i] - 2.0).abs() < 1e-4, "cell {i}: u changed");
        assert!((hv1[i] / h1[i] + 1.0).abs() < 1e-4, "cell {i}: v changed");
    }
    let out1 = download(&client, &soil_out);
    assert!(out1[..soil_n].iter().all(|v| v.is_finite() && *v >= 0.0));
    let soil_capacity = (soil_h * soil_h * soil_depth * soil_porosity) as f64;
    let deposited_volume: f64 = out1[..soil_n].iter().map(|&v| v as f64).sum::<f64>() * soil_capacity;
    let removed_volume: f64 = h0
        .iter()
        .zip(h1.iter())
        .map(|(&a, &b)| (a - b) as f64)
        .sum::<f64>()
        * (dx as f64)
        * (dx as f64);
    assert!(
        (deposited_volume - removed_volume).abs() <= 1e-4 * removed_volume.max(1e-9),
        "soil deposit volume {deposited_volume} != removed SWE volume {removed_volume}"
    );

    // Saturated snapshot: availability is 0, so depth and momentum stay untouched and
    // nothing is deposited.
    client.write(&soil_in, bytes(&vec![1.0f32; soil_n]));
    client.write(&soil_out, bytes(&vec![0.0f32; soil_n + 1]));
    client.write(&state.h, bytes(&h0));
    client.write(&state.hu, bytes(&hu0));
    client.write(&state.hv, bytes(&hv0));
    launch_swe_absorb(
        &client,
        &state,
        &soil_in,
        &soil_out,
        nx,
        ny,
        dx,
        soil_size,
        soil_h,
        soil_depth,
        soil_porosity,
        world,
        rate,
        1.0,
        dt,
        H_DRY,
    );
    sync();
    let h2 = download(&client, &state.h);
    let hu2 = download(&client, &state.hu);
    let hv2 = download(&client, &state.hv);
    let out2 = download(&client, &soil_out);
    assert!(h2.iter().all(|&v| (v - 1.0).abs() < 1e-6), "saturated soil absorbed SWE water");
    assert!(hu2.iter().all(|&v| (v - 2.0).abs() < 1e-6));
    assert!(hv2.iter().all(|&v| (v + 1.0).abs() < 1e-6));
    assert!(out2[..soil_n].iter().all(|&v| v == 0.0), "saturated soil received deposit");

    // Half-saturated soil with curve = 2: availability = 0.25.
    client.write(&soil_in, bytes(&vec![0.5f32; soil_n]));
    client.write(&soil_out, bytes(&vec![0.0f32; soil_n + 1]));
    client.write(&state.h, bytes(&h0));
    client.write(&state.hu, bytes(&hu0));
    client.write(&state.hv, bytes(&hv0));
    launch_swe_absorb(
        &client,
        &state,
        &soil_in,
        &soil_out,
        nx,
        ny,
        dx,
        soil_size,
        soil_h,
        soil_depth,
        soil_porosity,
        world,
        rate,
        2.0,
        dt,
        H_DRY,
    );
    sync();
    let h3 = download(&client, &state.h);
    let expected_partial = 1.0 - (-(rate * 0.25 * dt)).exp();
    for i in 0..n {
        assert!(
            (h3[i] - (1.0 - expected_partial)).abs() < 1e-4,
            "curve test cell {i}: h={} expected {}",
            h3[i],
            1.0 - expected_partial
        );
    }
}

// ---------------------------------------------------------------------------
// 11. Manual stream brush: depth injection inside the disc, clipping, and
// momentum behavior.
// ---------------------------------------------------------------------------

#[test]
fn manual_spawn_adds_depth_only_inside_brush_and_clips_at_edges() {
    run_on_all_backends(|client| {
        let nx = 8usize;
        let ny = 8usize;
        let world = 8.0f32;
        let dx = world / nx as f32;
        let n = nx * ny;
        let bed = flat_bed(n);
        let mut h = vec![0.0f32; n];
        let mut hu = vec![0.0f32; n];
        let mut hv = vec![0.0f32; n];
        // Existing wet cell inside the brush with non-zero flow: added water enters at
        // rest, so its momentum must stay unchanged.
        let wet = 3 + 3 * nx;
        h[wet] = 0.5;
        hu[wet] = 1.0;
        hv[wet] = -0.5;
        let rig = Rig::new(client, nx, ny, world, &h, &hu, &hv, &bed);
        let cx = 4.0f32;
        let cz = 4.0f32;
        let radius = 1.5f32;
        let add = 0.25f32;
        launch_swe_add_water(&rig.client, &rig.a, nx, ny, dx, cx, cz, radius, add, H_DRY);
        bevy::tasks::block_on(rig.client.sync()).unwrap();
        let h1 = download(&rig.client, &rig.a.h);
        let hu1 = download(&rig.client, &rig.a.hu);
        let hv1 = download(&rig.client, &rig.a.hv);
        let mut inside_count = 0usize;
        for y in 0..ny {
            for x in 0..nx {
                let wx = (x as f32 + 0.5) * dx;
                let wz = (y as f32 + 0.5) * dx;
                let inside = (wx - cx).powi(2) + (wz - cz).powi(2) <= radius * radius;
                let k = x + y * nx;
                let expected_h = h[k] + if inside { add } else { 0.0 };
                assert!(
                    (h1[k] - expected_h).abs() < 1e-6,
                    "cell {k}: h={} expected {expected_h}",
                    h1[k]
                );
                assert!(
                    (hu1[k] - hu[k]).abs() < 1e-6 && (hv1[k] - hv[k]).abs() < 1e-6,
                    "cell {k}: momentum changed by at-rest injection"
                );
                if inside {
                    inside_count += 1;
                }
            }
        }
        assert!(inside_count > 0, "brush added no water");
        let added_volume: f64 =
            h1.iter().zip(h.iter()).map(|(&a, &b)| (a - b) as f64).sum::<f64>()
                * (dx as f64)
                * (dx as f64);
        let expected_volume = inside_count as f64 * add as f64 * (dx as f64) * (dx as f64);
        assert!(
            (added_volume - expected_volume).abs() <= 1e-5 * expected_volume.max(1.0),
            "brush volume {added_volume} != {expected_volume}"
        );

        // Brush straddling the corner must clip its launch window at the domain edge.
        let rig2 = Rig::new(
            &rig.client,
            nx,
            ny,
            world,
            &vec![0.0f32; n],
            &vec![0.0f32; n],
            &vec![0.0f32; n],
            &bed,
        );
        launch_swe_add_water(
            &rig2.client,
            &rig2.a,
            nx,
            ny,
            dx,
            0.0,
            0.0,
            2.0,
            add,
            H_DRY,
        );
        bevy::tasks::block_on(rig2.client.sync()).unwrap();
        let h2 = download(&rig2.client, &rig2.a.h);
        assert!(h2.iter().all(|v| v.is_finite()));
        assert!(
            (h2[0] - add).abs() < 1e-6,
            "corner cell was not wetted: {}",
            h2[0]
        );
        // A brush fully outside the grid is a no-op.
        let rig3 = Rig::new(
            &rig.client,
            nx,
            ny,
            world,
            &vec![0.0f32; n],
            &vec![0.0f32; n],
            &vec![0.0f32; n],
            &bed,
        );
        launch_swe_add_water(
            &rig3.client,
            &rig3.a,
            nx,
            ny,
            dx,
            -20.0,
            -20.0,
            1.0,
            add,
            H_DRY,
        );
        bevy::tasks::block_on(rig3.client.sync()).unwrap();
        let h3 = download(&rig3.client, &rig3.a.h);
        assert!(h3.iter().all(|&v| v == 0.0), "outside brush changed the grid");
    });
}

#[test]
fn add_water_targets_live_parity_and_raises_cfl_bound() {
    use super::{add_water, SweGpu, SweRuntime};

    let client = cubecl::Device::cpu().unwrap().client();
    let nx = 4usize;
    let ny = 4usize;
    let n = nx * ny;
    let world = 4.0f32;
    let zeros = vec![0.0f32; n];
    let grid = SweRuntime {
        nx,
        ny,
        dx: world / nx as f32,
        speed_estimate: 1.0,
        a: SweState {
            h: upload(&client, &zeros),
            hu: upload(&client, &zeros),
            hv: upload(&client, &zeros),
        },
        b: SweState {
            h: upload(&client, &zeros),
            hu: upload(&client, &zeros),
            hv: upload(&client, &zeros),
        },
        bed: upload(&client, &zeros),
        texels: upload(&client, &[0.0f32]),
        current_is_b: true,
        max_depth_bound: 0.05,
    };
    let mut gpu = SweGpu { grid: Some(grid) };
    add_water(&client, &mut gpu, glam::Vec2::new(2.0, 2.0), 1.0, 0.25);
    bevy::tasks::block_on(client.sync()).unwrap();
    let grid = gpu.grid.as_ref().unwrap();
    let ha = download(&client, &grid.a.h);
    let hb = download(&client, &grid.b.h);
    assert!(ha.iter().all(|&v| v == 0.0), "spawn wrote the stale parity");
    let added: f32 = hb.iter().sum();
    assert!(added > 0.0, "spawn did not add water to the live parity");
    assert!(
        (grid.max_depth_bound - 0.30).abs() < 1e-6,
        "depth bound not updated: {}",
        grid.max_depth_bound
    );
    assert!(
        grid.speed_estimate > 5.0,
        "CFL speed estimate not raised: {}",
        grid.speed_estimate
    );
}

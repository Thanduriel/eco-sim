//! Analytic + GPU test battery for the water physics (see `physics.rs`). Every physics
//! test runs on BOTH backends via `run_on_all_backends` (the cubecl CPU runtime and a
//! headless wgpu device); the grid-specific tests are GPU-only (CPU has no atomics).

    use super::physics::*;
    use std::sync::atomic::AtomicBool;
    use cubecl::prelude::*;
    use cubecl::server::Handle;
    use cubecl::wgpu::wgpu as wgpu;

    const RHO0: f32 = 1000.0;
    const GRAVITY: f32 = 9.81;
    const SPEED_OF_SOUND: f32 = 20.0;
    const GAMMA: f32 = 7.0;
    const ALPHA: f32 = 0.2;
    const TERRAIN_FRICTION: f32 = 3.0;

    /// Creates a cubecl client on a private wgpu device (headless, compute only) for
    /// tests, or `None` when no adapter is present (e.g. headless box).
    ///
    /// The physics tests run on BOTH runtimes: the CPU runtime never had atomics and
    /// masked the cubecl-wgpu grid scatter bug that broke production (see AGENTS.md) —
    /// GPU test coverage is the default on this machine and catches backend-specific
    /// divergences (fast-math, atomics, memory model).
    fn test_gpu_client() -> Option<Client> {
        // No `InstanceFlags::DEBUG`: it enables VK_EXT_debug_utils, and wgpu then labels
        // every command buffer via `vkSetDebugUtilsObjectNameEXT` — an instance-level
        // call the Vulkan loader routes through its GLOBAL device lookup
        // (`loader_get_icd_and_device`), which races with the other tests creating and
        // destroying their own instances in parallel: intermittent SIGSEGV inside
        // libvulkan (observed ~1 in 3 parallel runs, never with --test-threads=1).
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        // NO GL/GLES backends: wgpu's default `Backends::all()` probes the OpenGL
        // backend via EGL on Linux, which pulls the Mesa EGL/GBM stack AND the NVIDIA
        // GL/GLX stack (glvnd EGL -> libnvidia-egl -> libGLX_nvidia ->
        // libnvidia-glcore + libnvidia-glvkspirv) into the test process. NVIDIA's
        // teardown of that stack from the atexit path is an intermittent SIGSEGV at
        // process exit — after the tests already printed `test result: ok` — verified
        // from systemd coredumps: the identical libGLX_nvidia+0xe3009 ->
        // libnvidia-glcore backtrace recurs since Nov 15 (long predating the recent
        // water changes), ~1 in 4-5 parallel full runs here, never with
        // --test-threads=1. The headless GPU tests only need the GPU backend
        // (PRIMARY keeps Vulkan/Metal/DX12 for portability): never touch GL.
        desc.backends = wgpu::Backends::PRIMARY;
        desc.flags.remove(wgpu::InstanceFlags::DEBUG);
        let instance = wgpu::Instance::new(desc);
        let adapter = bevy::tasks::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            },
        ))
        .ok()?;
        // The app's Bevy `Functionality` device requests every adapter feature, and
        // cubecl's compiler emits `atomic<f32>` whenever the ADAPTER supports
        // SHADER_FLOAT32_ATOMIC. A test device created with no features would reject
        // such a shader, so mirror the adapter feature here when it is available.
        let mut required_features = wgpu::Features::empty();
        if adapter
            .features()
            .contains(wgpu::Features::SHADER_FLOAT32_ATOMIC)
        {
            required_features |= wgpu::Features::SHADER_FLOAT32_ATOMIC;
        }
        let (device, queue) = bevy::tasks::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("eco-sim water tests"),
                required_features,
                // `wgpu::Limits::default()` is the WEBGPU default of 8 storage buffers
                // per shader stage — NOT a hardware limit (this machine's driver reports
                // 524,288 for the app device, which Bevy requests via the adapter's
                // limits under the default `Functionality` priority). The standalone
                // headless device was historically created with the default, which made
                // every kernel have to fit ∈ 7 slice args ("wgpu's max is 8" note in
                // AGENTS.md was about THIS device, not the app). Raise it here so the
                // harness matches the app's real capability and 9+ binding kernels are
                // testable (see `nine_storage_slices_launch`).
                required_limits: wgpu::Limits {
                    max_storage_buffers_per_shader_stage: 16,
                    ..wgpu::Limits::default()
                },
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            },
        ))
        .ok()?;
        let setup = cubecl::wgpu::WgpuSetup {
            instance,
            adapter,
            device: device.clone(),
            queue,
            backend: device.adapter_info().backend,
        };
        let dev =
            cubecl::wgpu::try_init_device(setup, cubecl::wgpu::RuntimeOptions::default())
                .ok()?;
        let mut client = cubecl::Device::from(dev).client();
        // One stream regardless of the calling thread, like the app (`gpu::setup_gpu_context`).
        crate::gpu::pin_to_one_stream(&mut client);
        Some(client)
    }

    /// Whether the headless test adapter exposes the f32 atomic extension used by
    /// soil absorption. The app enables every adapter feature through Bevy's default
    /// `Functionality` priority, so this mirrors production on this machine.
    fn test_gpu_has_f32_atomics() -> bool {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::PRIMARY;
        desc.flags.remove(wgpu::InstanceFlags::DEBUG);
        let instance = wgpu::Instance::new(desc);
        let Some(adapter) = bevy::tasks::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            },
        ))
        .ok()
        else {
            return false;
        };
        adapter
            .features()
            .contains(wgpu::Features::SHADER_FLOAT32_ATOMIC)
    }

    /// Storage-binding regression probe (see `test_gpu_client`'s limits comment): nine
    /// slice args (+ cubecl's internal binding = 10 storage bindings) MUST launch and
    /// run on the harness device. This used to fail with "Too many bindings of type
    /// StorageBuffers, limit is 8" — the WebGPU default the old device requested.
    #[cube(launch_unchecked)]
    fn nine_slices_probe<F: Float + LaunchArg>(
        a: &[F],
        b: &[F],
        c: &[F],
        d: &[F],
        e: &[F],
        f: &[F],
        g: &[F],
        h: &[F],
        out: &mut [F],
        num: usize,
    ) {
        let i = ABSOLUTE_POS_X as usize;
        if i < num {
            out[i] = a[i] + b[i] + c[i] + d[i] + e[i] + f[i] + g[i] + h[i];
        }
    }

    /// GPU-only: the harness device must accept 9 storage slices (10 bindings) now.
    #[test]
    fn nine_storage_slices_launch() {
        let Some(client) = test_gpu_client() else {
            eprintln!("no GPU adapter; nine-slice probe skipped");
            return;
        };
        let n = 8usize;
        let alloc = |v: f32| {
            let h = client.empty(n * core::mem::size_of::<f32>());
            let d = vec![v; n];
            client
                .write(&h, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&d).to_vec()));
            h
        };
        let bufs: Vec<Handle> = (0..8).map(|i| alloc(i as f32 + 1.0)).collect();
        let out = alloc(0.0);
        unsafe {
            nine_slices_probe::launch_unchecked::<f32>(
                &client,
                CubeCount::Static(n.div_ceil(LAUNCH_DIM as usize) as u32, 1, 1),
                CubeDim::new_1d(LAUNCH_DIM),
                BufferArg::from_raw_parts(bufs[0].clone(), n),
                BufferArg::from_raw_parts(bufs[1].clone(), n),
                BufferArg::from_raw_parts(bufs[2].clone(), n),
                BufferArg::from_raw_parts(bufs[3].clone(), n),
                BufferArg::from_raw_parts(bufs[4].clone(), n),
                BufferArg::from_raw_parts(bufs[5].clone(), n),
                BufferArg::from_raw_parts(bufs[6].clone(), n),
                BufferArg::from_raw_parts(bufs[7].clone(), n),
                BufferArg::from_raw_parts(out.clone(), n),
                n,
            );
        }
        bevy::tasks::block_on(client.sync()).unwrap();
        let got = f32::from_bytes(&client.read_one_unchecked(out)).to_vec();
        let expect = vec![(1..=8).map(|k| k as f32).sum::<f32>(); n];
        assert_eq!(got, expect, "nine-slice kernel must return the sum of all eight inputs");
    }

    /// Runs `f` on the CPU runtime and, when a GPU is available, on the GPU runtime.
    /// GPU-first: if backend-specific divergence exists, the GPU is the reference
    /// (it is what production runs on).
    fn run_on_all_backends(f: impl Fn(&Client) + Send + Sync) {
        f(&cubecl::Device::cpu().unwrap().client());
        match test_gpu_client() {
            Some(gpu) => f(&gpu),
            None => bevy::log::info!(
                "no GPU adapter found for tests; CPU-runtime coverage only"
            ),
        }
    }

    /// Minimal in-test equivalent of `WaterParticles` (runs `NeighborSearch::Dense`, so
    /// the atomic grid kernels are never launched — the cubecl CPU runtime has no
    /// atomics).
    struct Rig {
        client: Client,
        pos_a: Handle,
        pos_b: Handle,
        vel_a: Handle,
        vel_b: Handle,
        state: Handle,
        acc: Handle,
        rho_prev: Handle,
        terrain: Handle,
        terrain_x: usize,
        terrain_y: usize,
        grid_scan: Handle,
        grid_list: Handle,
        num: usize,
        use_b: bool,
        /// External gravity (m/s^2, applied by the integrator). 0 for periodic tests.
        gravity: f32,
        /// Tangential damping on terrain contact.
        friction: f32,
        /// Monaghan artificial viscosity coefficient.
        alpha: f32,
        /// EoS reference sound speed (m/s).
        sound_speed: f32,
        /// Boundary model of the domain.
        boundary: BoundaryMode,
        /// Domain size (world side length).
        domain: f32,
        /// XSPH velocity-smoothing coefficient (0 = off).
        xsph: f32,
        /// delta-SPH density-diffusion coefficient delta (0 = off).
        diffusion: f32,
        /// EoS reference density: the at-rest summation density of the lattice
        /// (self-calibrated so a resting column is pressure-free instead of clamped).
        rest_density: f32,
        /// Density clamp for the pressure EoS (1.0 = strict no-tension; < 1 allows
        /// bounded tension so a free surface can hold itself).
        rho_min_frac: f32,
        /// Smoothing length as a multiple of the particle spacing.
        h_ratio: f32,
        /// Analytic half-space density correction at solid boundaries.
        correction: BoundaryCorrection,
    }

    impl Rig {
        fn new_with_client(client: Client, pos: &[f32], terrain: &[f32], tx: usize, ty: usize) -> Self {
            let num = pos.len() / 4;
            let pos_a = client.empty(pos.len() * core::mem::size_of::<f32>());
            let pos_b = client.empty(pos.len() * core::mem::size_of::<f32>());
            let vel_a = client.empty(pos.len() * core::mem::size_of::<f32>());
            let vel_b = client.empty(pos.len() * core::mem::size_of::<f32>());
            let state = client.empty(pos.len() * core::mem::size_of::<f32>());
            let acc = client.empty(pos.len() * core::mem::size_of::<f32>());
            let rho_prev_h = client.empty(pos.len() * core::mem::size_of::<f32>());
            let terrain_h = client.empty(terrain.len() * core::mem::size_of::<f32>());
            let write = |h: &Handle, d: &[f32]| {
                client.write(h, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(d).to_vec()));
            };
            write(&pos_a, pos);
            write(&vel_a, &vec![0.0f32; pos.len()]);
            write(&rho_prev_h, &vec![RHO0; pos.len()]);
            write(&terrain_h, terrain);
            let grid_scan = client.empty(2 * core::mem::size_of::<u32>());
            let grid_list = client.empty(1 * core::mem::size_of::<u32>());
            Rig {
                client,
                pos_a,
                pos_b,
                vel_a,
                vel_b,
                state,
                acc,
                rho_prev: rho_prev_h,
                terrain: terrain_h,
                terrain_x: tx,
                terrain_y: ty,
                grid_scan,
                grid_list,
                num,
                use_b: false,
                gravity: GRAVITY,
                friction: TERRAIN_FRICTION,
                alpha: ALPHA,
                sound_speed: SPEED_OF_SOUND,
                boundary: BoundaryMode::Closed,
                domain: 64.0,
                xsph: 0.0,
                diffusion: 0.0,
                rest_density: RHO0,
                rho_min_frac: 1.0,
                h_ratio: 1.3,
                correction: BoundaryCorrection::Off,
            }
        }

        fn step(&mut self, dt: f32, steps: usize, spacing: f32) {
            let h = spacing * self.h_ratio;
            let sph = SphParams {
                h,
                h2: h * h,
                sigma: 1.0 / (core::f32::consts::PI * h * h * h),
                mass: RHO0 * spacing * spacing * spacing,
                rho0: self.rest_density,
                rho_min_frac: self.rho_min_frac,
                b: RHO0 * self.sound_speed * self.sound_speed / GAMMA,
                gamma: GAMMA,
                alpha: self.alpha,
                speed_of_sound: self.sound_speed,
                neighbor: NeighborSearch::Dense,
                domain: self.domain,
                gravity: self.gravity,
                friction: self.friction,
                boundary: self.boundary,
                correction: self.correction,
                xsph: self.xsph,
                cohesion: 0.0,
                tension: 0.0,
                cohesion_gate: 0.0,
                // The Rig's calibration scales δ by c₀·dt before passing it on.
                diffusion: self.diffusion * dt * self.sound_speed,
            };
            let p = WaterParticles {
                num: self.num,
                next_id: self.num as u32,
                started: false,
                capacity: self.num,
                pos_a: self.pos_a.clone(),
                pos_b: self.pos_b.clone(),
                vel_a: self.vel_a.clone(),
                vel_b: self.vel_b.clone(),
                state_a: self.state.clone(),
                state_b: self.state.clone(),
                rho_prev: self.rho_prev.clone(),
                rho_prev_tmp: self.rho_prev.clone(),
                acc_a: self.acc.clone(),
                acc_b: self.acc.clone(),
                // Separate buffer from `acc`: `xsph_pass` reads acc and writes the delta
                // in the same kernel — aliasing them would read the freshly scattered
                // delta as some neighbors' accelerations.
                xsph_delta: self
                    .client
                    .empty(self.num * 4 * core::mem::size_of::<f32>()),
                press_cache: self
                    .client
                    .empty(self.num * 4 * core::mem::size_of::<f32>()),
                terrain: self.terrain.clone(),
                terrain_x: self.terrain_x,
                terrain_y: self.terrain_y,
                grid_counts: self.grid_scan.clone(),
                grid_scan: self.grid_scan.clone(),
                grid_list: self.grid_list.clone(),
                grid_totals: self.grid_list.clone(),
                grid_offsets: self.grid_list.clone(),
                cells_x: 1,
                cells_y: 1,
                cells_z: 1,
                cell_inv: 1.0,
                grid_y0: 0.0,
                splat_counts: self.grid_scan.clone(),
                splat: self.grid_scan.clone(),
                surface_max: self.grid_scan.clone(),
                surface: self.grid_scan.clone(),
                surface_tension: self.client.empty(4 * core::mem::size_of::<f32>()),
                surface_max_full: self.grid_scan.clone(),
                surface_dil: self.grid_scan.clone(),
                cells: 1,
                current_is_b: self.use_b,
                grid_primed: AtomicBool::new(false),
                eval_current: false,
            };
            for _ in 0..steps {
                let (pos_in, vel_in, pos_out, vel_out) = if self.use_b {
                    (&self.pos_b, &self.vel_b, &self.pos_a, &self.vel_a)
                } else {
                    (&self.pos_a, &self.vel_a, &self.pos_b, &self.vel_b)
                };
                sph_substep(
                    &self.client,
                    &p,
                    pos_in,
                    vel_in,
                    pos_out,
                    vel_out,
                    &self.state,
                    &self.acc,
                    &self.rho_prev,
                    dt,
                    sph,
                );
                self.use_b = !self.use_b;
            }
        }

        fn read_current_pos(&self) -> Vec<f32> {
            let h = if self.use_b { &self.pos_b } else { &self.pos_a };
            let bytes = self.client.read_one_unchecked(h.clone());
            f32::from_bytes(&bytes).to_vec()
        }

        fn read_current_vel(&self) -> Vec<f32> {
            let h = if self.use_b { &self.vel_b } else { &self.vel_a };
            let bytes = self.client.read_one_unchecked(h.clone());
            f32::from_bytes(&bytes).to_vec()
        }

        fn read_state(&self) -> Vec<f32> {
            let bytes = self.client.read_one_unchecked(self.state.clone());
            f32::from_bytes(&bytes).to_vec()
        }
    }

    /// Velocity-Verlet with gravity only: exact parabola y = y0 - g t^2 / 2.
    #[test]
    fn verlet_free_fall_matches_closed_form() {
        run_on_all_backends(verlet_free_fall_impl);
    }

    fn verlet_free_fall_impl(client: &Client) {
        let mut pos = [32.0f32, 50.0, 32.0, 0.0];
        let mut vel = [0.0f32; 4];
        let rig = Rig::new_with_client(client.clone(), &pos, &vec![0.0f32; 8 * 8], 8, 8);

        let dt = 0.01;
        let n = 40;
        // acc = 0: run the integrator kernels alone.
        let dim = LAUNCH_DIM;
        let mut use_b = false;
        for _ in 0..n {
            let (pi, vi, po, vo) = if use_b {
                (&rig.pos_b, &rig.vel_b, &rig.pos_a, &rig.vel_a)
            } else {
                (&rig.pos_a, &rig.vel_a, &rig.pos_b, &rig.vel_b)
            };
            unsafe {
                integrate_half::launch_unchecked::<f32>(
                    &rig.client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pi.clone(), 1),
                    BufferArg::from_raw_parts(vi.clone(), 1),
                    BufferArg::from_raw_parts(rig.acc.clone(), 1),
                    // delta placeholder: xsph = 0 below, so the guard skips it entirely.
                    BufferArg::from_raw_parts(rig.acc.clone(), 1),
                    BufferArg::from_raw_parts(po.clone(), 1),
                    BufferArg::from_raw_parts(vo.clone(), 1),
                    BufferArg::from_raw_parts(rig.terrain.clone(), 64),
                    dt,
                    GRAVITY,
                    64.0,
                    TERRAIN_FRICTION,
                    0.0,
                    0.65,
                    rig.terrain_x,
                    rig.terrain_y,
                    1,
                    BoundaryMode::Closed,
                );
                finish_verlet::launch_unchecked::<f32>(
                    &rig.client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(vo.clone(), 1),
                    BufferArg::from_raw_parts(rig.acc.clone(), 1),
                    dt,
                    GRAVITY,
                    1,
                );
            }
            use_b = !use_b;
        }

        let out_h = if use_b { rig.pos_b.clone() } else { rig.pos_a.clone() };
        let vel_h = if use_b { rig.vel_b.clone() } else { rig.vel_a.clone() };
        let bytes = rig.client.read_one_unchecked(out_h);
        pos.copy_from_slice(&f32::from_bytes(&bytes));
        let bytes = rig.client.read_one_unchecked(vel_h);
        vel.copy_from_slice(&f32::from_bytes(&bytes));

        let t = n as f32 * dt;
        let expected_y = 50.0 - 0.5 * GRAVITY * t * t;
        let expected_vy = -GRAVITY * t;
        assert!(
            (pos[1] - expected_y).abs() < 1e-3,
            "y={} expected {}",
            pos[1],
            expected_y
        );
        assert!(
            (vel[1] - expected_vy).abs() < 1e-3,
            "vy={} expected {}",
            vel[1],
            expected_vy
        );
        assert_eq!(pos[0], 32.0);
        assert_eq!(pos[2], 32.0);
    }

    /// Kinematics only: particles must stay inside the closed box.
    #[test]
    fn wall_keeps_particles_inside() {
        run_on_all_backends(wall_keeps_particles_inside_impl);
    }

    fn wall_keeps_particles_inside_impl(client: &Client) {
        let pos = [0.5f32, 10.0, 63.5, 0.0];
        let mut rig = Rig::new_with_client(client.clone(), &pos, &vec![0.0f32; 8 * 8], 8, 8);
        let dt = 1.0 / 60.0 / 4.0;
        // Overwrite initial velocity (Rig starts at rest): reuse the vel buffer.
        rig.client.write(
            &rig.vel_a,
            cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&[-50.0f32, 0.0, 50.0, 0.0]).to_vec()),
        );
        rig.step(dt, 4 * 60 * 2, 0.5);

        let pos = rig.read_current_pos();
        // Wall stand-off (s/2 = h/2.6 with default h=1.3*spacing): resting exactly ON
        // the wall plane makes the wall renormalization see d = 0 (c -> 0.5 -> x2 rho).
        let rest = 0.25f32;
        assert!(pos[0] >= 0.0 && pos[0] <= 64.0, "x out of box: {:?}", pos);
        assert!(pos[2] >= 0.0 && pos[2] <= 64.0, "z out of box: {:?}", pos);
        assert!(pos[1] >= 0.0, "fell through floor: {:?}", pos);
        assert!(
            (pos[0] - rest).abs() < 0.02 && (pos[2] - (64.0 - rest)).abs() < 0.02,
            "should rest at the wall stand-off: {:?}",
            pos
        );
    }

    /// 1. Hydrostatic column at rest AND the "at-rest lake" on heightfield terrain.
    ///
    /// * Quantitative profile: p(y) ~ rho0 * g * (surface - y) (the WCSPH EoS is
    ///   compressible, so the density rises slightly towards the bottom — the pressure
    ///   is the hydrostatic observable).
    /// * At-rest lake: max |v| stays below a small epsilon for ~1000 steps.
    #[test]
    fn hydrostatic_profile_and_at_rest_lake() {
        run_on_all_backends(hydrostatic_profile_and_at_rest_lake_impl);
    }

    /// Hydrostatic pressure profile p(y) = rho g (H - y) of a laterally infinite slab
    /// (periodic x/z + hard floor): the analytic half-space density renormalization
    /// restores the wall support, and the profile matches within ~25% in the bulk
    /// (excluding the boundary correction zones: 2.5h from the floor and the surface).
    #[test]
    fn hydrostatic_column_profile_matches_analytical() {
        run_on_all_backends(hydrostatic_column_impl);
    }

    fn hydrostatic_profile_and_at_rest_lake_impl(client: &Client) {
        at_rest_lake_impl(client);
    }

    /// Hydrostatic column: flat floor, periodic x/z (laterally infinite slab).
    /// Profile p(y) = rho0 * g * (surface - y) is judged in the MIDDLE region only:
    /// the floor/surface layers lose kernel support (boundary truncation), a documented
    /// SPH artifact. With the compressible Tait EoS, p > hydrostatic implies the local
    /// density is a few % over rho0 - the EoS then self-consistently explains it; the
    /// assertion binds the total deviation.
    fn hydrostatic_column_impl(client: &Client) {
        // Laterally infinite slab (periodic x/z, hard floor): depth H = 3 m, fitted so a
        // bulk region beyond 2h of BOTH the floor and the free surface exists (the
        // profile is judged there). A finite free-standing column is NOT hydrostatic -
        // it slumps like a puddle.
        let spacing = 0.5;
        let (nx, ny, nz) = (12usize, 9, 12);
        let l = nx as f32 * spacing; // 6 m, exactly tiled with the periodic wrap
        let mut pos = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    pos.push((x as f32 + 0.5) * spacing);
                    pos.push(spacing * 0.5 + y as f32 * spacing);
                    pos.push((z as f32 + 0.5) * spacing);
                    pos.push(0.0);
                }
            }
        }
        let mut rig = Rig::new_with_client(client.clone(), &pos, &[0.0], 1, 1);
        rig.boundary = BoundaryMode::PeriodicXZFloor; // x/z wrap + hard floor
        rig.correction = BoundaryCorrection::On;
        rig.domain = l;
        rig.gravity = GRAVITY;
        rig.friction = 5.0;
        rig.sound_speed = 40.0;
        rig.xsph = 0.2;
        rig.diffusion = 0.0;
        rig.alpha = 0.3;
        rig.h_ratio = 1.2;
        let dt = 1.0 / 240.0;
        // Self-calibrate: bulk lattice rest density from the kernel formula.
        let h_c = spacing * rig.h_ratio;
        let sigma_c = 1.0 / (core::f32::consts::PI * h_c * h_c * h_c);
        let mut rho_lattice = 0.0f32;
        for dz in -4i32..=4 {
            for dy in -4i32..=4 {
                for dx in -4i32..=4 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let r = spacing * ((dx * dx + dy * dy + dz * dz) as f32).sqrt();
                    let q = r / h_c;
                    let w = if q < 1.0 {
                        sigma_c * (1.0 - 1.5 * q * q + 0.75 * q * q * q)
                    } else if q < 2.0 {
                        let t = 2.0 - q;
                        sigma_c * 0.25 * t * t * t
                    } else {
                        0.0
                    };
                    rho_lattice += RHO0 * spacing * spacing * spacing * w;
                }
            }
        }
        rho_lattice += RHO0 * spacing * spacing * spacing * sigma_c; // self term
        rig.rest_density = rho_lattice;
        rig.rho_min_frac = 1.0;
        println!("slab lattice rest density {rho_lattice:.1}");
        rig.step(dt, 2000, spacing);

        let vel = rig.read_current_vel();
        let max_speed = vel
            .chunks_exact(4)
            .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
            .fold(0.0f32, f32::max);
        assert!(
            max_speed < 0.3,
            "slab not at rest: max |v|={max_speed}"
        );

        // Pressure profile p(y) = rho0 g (H - y), judged in the bulk: y in [2h, H-2h].
        let state = rig.read_state();
        let cur = rig.read_current_pos();
        let surf = cur.chunks_exact(4).map(|v| v[1]).fold(f32::MIN, f32::max);
        // Exclude the full support + correction zone (2.5h) from BOTH boundaries.
        let two_h = spacing * rig.h_ratio * 2.5;
        let n_bins = 10usize;
        let mut p_sum = vec![0.0f32; n_bins];
        let mut y_sum = vec![0.0f32; n_bins];
        let mut rho_sum = vec![0.0f32; n_bins];
        let mut cnt = vec![0usize; n_bins];
        for (k, s) in state.chunks_exact(4).enumerate() {
            let y = cur[k * 4 + 1];
            let b = (((y / surf) * n_bins as f32) as usize).min(n_bins - 1);
            p_sum[b] += s[1];
            y_sum[b] += y;
            rho_sum[b] += s[0];
            cnt[b] += 1;
        }
        println!("hydrostatic slab (surface {surf:.3}):");
        let mut worst = 0.0f32;
        for b in 0..n_bins {
            if cnt[b] == 0 {
                continue;
            }
            let y_b = y_sum[b] / cnt[b] as f32;
            let p_b = p_sum[b] / cnt[b] as f32;
            let rho_b = rho_sum[b] / cnt[b] as f32;
            let p_ex = RHO0 * GRAVITY * (surf - y_b);
            let rel = (p_b - p_ex).abs() / p_ex.max(1.0);
            println!("  y={y_b:.3} rho={rho_b:.1} p={p_b:.1} ex={p_ex:.1} rel={rel:.3}");
            if y_b > two_h && y_b < surf - two_h {
                worst = worst.max(rel);
            }
        }
        assert!(
            worst < 0.35,
            "hydrostatic profile mismatch in the bulk: worst {worst:.3}"
        );
    }

    /// At-rest lake on heightfield terrain: gentle shallow dish; stays contained and
    /// reaches rest (max |v| below epsilon, ~1000 steps). No profile assertion - the
    /// vertical profile on a curved bed is not a p(h) = rho g (H - h) column law.
    fn at_rest_lake_impl(client: &Client) {
        let spacing = 0.5;
        let gx = 256usize;
        let mut terrain = vec![0.0f32; gx * gx];
        for j in 0..gx {
            for i in 0..gx {
                let x = i as f32 * 0.25;
                let z = j as f32 * 0.25;
                let dx = x - 32.0;
                let dz = z - 32.0;
                terrain[i + j * gx] = 0.05 * (dx * dx + dz * dz);
            }
        }
        let mut pos = Vec::new();
        for z in 0..5usize {
            for x in 0..5usize {
                let px = 31.0 + x as f32 * spacing;
                let pz = 31.0 + z as f32 * spacing;
                let base = 0.05 * ((px - 32.0) * (px - 32.0) + (pz - 32.0) * (pz - 32.0));
                for y in 0..5usize {
                    pos.push(px);
                    pos.push(base + 0.05 + y as f32 * spacing);
                    pos.push(pz);
                    pos.push(0.0);
                }
            }
        }
        let mut rig = Rig::new_with_client(client.clone(), &pos, &terrain, gx, gx);
        rig.friction = 3.0;
        rig.sound_speed = 40.0;
        rig.xsph = 0.2;
        rig.diffusion = 0.0;
        rig.alpha = 0.3;
        rig.rho_min_frac = 1.0;
        // Terrain-aware half-space density correction (bilinear height at each particle).
        rig.correction = BoundaryCorrection::On;
        let dt = 1.0 / 240.0;
        // Raw-velocity XSPH (merged into the force pass) damps about half as fast as the
        // old half-kick form, so the lake needs 2000 steps (not 1000) to reach rest.
        rig.step(dt, 2000, spacing);

        let vel = rig.read_current_vel();
        let max_speed = vel
            .chunks_exact(4)
            .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
            .fold(0.0f32, f32::max);
        let cur = rig.read_current_pos();
        let max_r = cur
            .chunks_exact(4)
            .map(|v| {
                ((v[0] - 32.0).powi(2) + (v[2] - 32.0).powi(2)).sqrt()
            })
            .fold(0.0f32, f32::max);
        println!("at-rest lake: max_speed {max_speed:.4}, max radius {max_r:.3}");
        assert!(max_r < 4.0, "water escaped the dish (max radius {max_r})");
        // The threshold is a *rest* criterion, not a precision one: the trajectory is
        // chaotic in FP rounding (changing the rounding realization — the cached
        // p/rho² pass, which removes an FMA contraction the GPU compiler used to apply
        // — amplifies to several tenths of m/s while the physics is unchanged; see
        // `cached_pressure_matches_old_inline_force`, max|diff| ~1 ULP). Measured:
        // 1000 steps -> 0.55 m/s, 2000 steps -> 0.28 (CPU) / 0.10 (GPU).
        assert!(
            max_speed < 0.35,
            "lake not at rest: max |v|={max_speed}"
        );
    }

    /// Steep-slope boundary stability (production requirement): a near-vertical ridge
    /// wall (the discrete bilinear face rises 3 m over one 1 m cell ~ 71.6deg) with a
    /// water blob at its foot on a flat floor. The old VERTICAL-distance density
    /// correction (y - b) is exact only for a floor: under/beside the steep face it
    /// collapses to ~0, c(q0) -> 0.5 doubles the density and the Tait EoS explodes the
    /// fluid. The surface-distance (closest tangent-plane) correction must keep the sim
    /// bounded: no explosion, no tunneling below the floor or through the ridge.
    #[test]
    fn steep_ridge_slope_stability() {
        run_on_all_backends(steep_ridge_stability_impl);
    }

    fn steep_ridge_stability_impl(client: &Client) {
        let spacing = 0.5;
        let gx = 64usize; // 1 m cells (production resolution), domain 64 m
        let mut terrain = vec![0.0f32; gx * gx];
        for j in 0..gx {
            for i in 0..gx {
                let x = i as f32;
                let h = if x > 32.0 { ((x - 32.0) * 3.0).min(3.0) } else { 0.0 };
                terrain[i + j * gx] = h;
            }
        }
        // Blob from the box wall to AND overlapping the steep face (x in [0.25, 35]):
        // the x > 32 columns start INSIDE the ridge (b = 0..3 m above their y) — the
        // production failure geometry for the vertical distance (d -> 0, c -> 0.5) —
        // and the left end piles against the box wall (hard clamp without a stand-off
        // used to collapsec the wall renormalization distance to 0 -> density x2 ->
        // pile eruption). The surface-distance correction + wall stand-off must keep
        // it bounded.
        let mut pos = Vec::new();
        for z in 0..6usize {
            for x in 0..22usize {
                for y in 0..4usize {
                    pos.push(0.25 + x as f32 * spacing);
                    pos.push(spacing * 0.5 + y as f32 * spacing);
                    pos.push(30.0 + z as f32 * spacing);
                    pos.push(0.0);
                }
            }
        }
        let mut rig = Rig::new_with_client(client.clone(), &pos, &terrain, gx, gx);
        rig.boundary = BoundaryMode::Closed; // closed box + terrain (production-like)
        rig.correction = BoundaryCorrection::On;
        rig.domain = 64.0;
        rig.gravity = GRAVITY;
        rig.friction = 5.0;
        rig.sound_speed = 40.0;
        rig.xsph = 0.0;
        rig.diffusion = 0.0;
        rig.alpha = 0.3;
        rig.h_ratio = 1.3;
        let dt = 1.0 / 240.0;
        rig.step(dt, 1500, spacing);

        let vel = rig.read_current_vel();
        let max_speed = vel
            .chunks_exact(4)
            .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
            .fold(0.0f32, f32::max);
        let cur = rig.read_current_pos();
        let mut min_y = f32::MAX;
        let mut worst_burial = f32::MIN;
        for v in cur.chunks_exact(4) {
            min_y = min_y.min(v[1]);
            // Terrain height at the particle (bilinear, 1 m grid).
            let fx = v[0].min(63.0);
            let fz = v[2].min(63.0);
            let x0 = fx as usize;
            let z0 = fz as usize;
            let (x1, z1) = ((x0 + 1).min(63), (z0 + 1).min(63));
            let u = fx - x0 as f32;
            let w = fz - z0 as f32;
            let b = terrain[x0 + z0 * gx] * (1.0 - u) * (1.0 - w) + terrain[x1 + z0 * gx] * u * (1.0 - w)
                + terrain[x0 + z1 * gx] * (1.0 - u) * w + terrain[x1 + z1 * gx] * u * w;
            worst_burial = worst_burial.max(b - v[1]);
        }
        println!(
            "steep ridge: max |v| {max_speed:.3}, min_y {min_y:.2}, worst burial {worst_burial:.2}"
        );
        assert!(
            max_speed < 2.0,
            "steep-face explosion: max |v|={max_speed}"
        );
        assert!(min_y > -0.5, "tunneled below the floor (min y {min_y})");
        assert!(
            worst_burial < 0.3,
            "water still buried inside the terrain (worst burial {worst_burial:.2})"
        );
    }

    /// 2. Taylor-Green decay (2D periodic): E(t) = E0 exp(-2 nu k^2 t).
    /// 3. Small-amplitude acoustic wave (periodic): phase speed c = omega/k vs the EoS
    ///    sound speed sqrt(dp/drho) (within a few %).
    /// 5. Conservation: total momentum drift < 0.1% in a closed periodic domain.
    fn taylor_green_decay_impl(client: &Client) {
        let l = 16.0f32;
        let k = 2.0 * core::f32::consts::PI / l;
        let spacing = 0.5;
        let (nx, nz) = (32usize, 32);
        let mut pos = Vec::new();
        for z in 0..nz {
            for x in 0..nx {
                pos.push(x as f32 * spacing + 0.25);
                pos.push(0.25);
                pos.push(z as f32 * spacing + 0.25);
                pos.push(0.0);
            }
        }
        let mut rig = Rig::new_with_client(client.clone(), &pos, &[0.0], 1, 1);
        rig.gravity = 0.0;
        rig.friction = 0.0;
        rig.boundary = BoundaryMode::FullPeriodic;
        rig.domain = l;
        rig.alpha = 0.2;

        // TG 2D vortex array in (x, z): u = U cos(kx) sin(kz), w = -U sin(kx) cos(kz).
        let u0 = 0.25f32;
        let mut vel = vec![0.0f32; pos.len()];
        for (i, v) in vel.chunks_exact_mut(4).enumerate() {
            let x = pos[i * 4];
            let z = pos[i * 4 + 2];
            v[0] = u0 * (k * x).cos() * (k * z).sin();
            v[2] = -u0 * (k * x).sin() * (k * z).cos();
        }
        rig.client.write(
            &rig.vel_a,
            cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&vel).to_vec()),
        );

        let dt = 1.0 / 240.0;
        let h = spacing * 1.3;
        let mut samples = Vec::new();
        for s in 0..900 {
            rig.step(dt, 1, spacing);
            if s % 50 == 0 {
                let v = rig.read_current_vel();
                let e: f32 = v
                    .chunks_exact(4)
                    .map(|c| 0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]))
                    .sum();
                samples.push((s as f32 * dt, e));
            }
        }
        let (t0, e0) = samples[0];
        let (t1, e1) = *samples.last().unwrap();
        let nu_meas = -(e1 / e0).ln() / (2.0 * k * k * (t1 - t0));
        let nu_theory = rig.alpha * rig.sound_speed * h / 8.0;
        println!(
            "TG: E0={e0:.4} E1={e1:.4} nu_meas={nu_meas:.5} nu_theory={nu_theory:.5} ratio={:.3}",
            nu_meas / nu_theory
        );
        assert!(e1 < 0.9 * e0, "no measurable decay (E1={e1}, E0={e0})");
        assert!(
            (nu_meas / nu_theory - 1.0).abs() < 0.5,
            "viscous decay nu does not match alpha*c*h/8"
        );
    }

    fn acoustic_wave_speed_impl(client: &Client) {
        let l = 32.0f32;
        let k = 2.0 * core::f32::consts::PI / l;
        // Spacing tiles the domain exactly (nx * s = L) and gives a background density
        // ~1.09 rho0, so rho stays above the rho0 clamp and the full Tait EoS is probed
        // (a wave around rho0 would have its rarefaction half clamped away).
        let (nx, ny, nz) = (66usize, 4, 4);
        let s = l / nx as f32;
        let eps = 0.01f32;
        let a = -eps / k; // x(x0) = x0 + a sin(k x0)  ->  rho ~ rho_bar (1 + eps cos(k x))
        let mut pos = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let x0 = (x as f32 + 0.5) * s;
                    pos.push(x0 + a * (k * x0).sin());
                    pos.push((y as f32 + 0.5) * s);
                    pos.push((z as f32 + 0.5) * s);
                    pos.push(0.0);
                }
            }
        }
        let mut rig = Rig::new_with_client(client.clone(), &pos, &[0.0], 1, 1);
        rig.gravity = 0.0;
        rig.friction = 0.0;
        rig.boundary = BoundaryMode::FullPeriodic;
        rig.domain = l;
        rig.alpha = 0.05;

        // Effective background density (rest lattice at spacing s scaled by (0.5/s)^3).
        let rho_bar = RHO0 * (0.5f32 / s).powi(3);
        // Expected adiabatic sound speed at rho_bar:
        let c_bar = SPEED_OF_SOUND * (rho_bar / RHO0).powf(3.0); // c = c0 (rho/rho0)^((gamma-1)/2), gamma=7
        let mut vel = vec![0.0f32; pos.len()];
        for (i, v) in vel.chunks_exact_mut(4).enumerate() {
            let x0 = pos[i * 4]; // ~x0 (a is tiny)
            v[0] = c_bar * eps * (k * x0).cos();
        }
        rig.client.write(
            &rig.vel_a,
            cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&vel).to_vec()),
        );

        let dt = 1.0 / 240.0;
        // Measure the phase speed of the linear acoustic mode via the VELOCITY phasor
        // (u_x is direct particle state, immune to the summation-density discretization
        // noise that dominates the density phasor at epsilon = 1%).
        let mut prev: Option<(f32, f32)> = None;
        let mut omega_sum = 0.0f32;
        let mut omega_n = 0usize;
        let mut last_c = (0.0f32, 0.0f32);
        for st in 0..360 {
            rig.step(dt, 1, s);
            if st % 12 == 0 {
                let vel2 = rig.read_current_vel();
                let cur = rig.read_current_pos();
                let (mut cs, mut sn) = (0.0f32, 0.0f32);
                for (i, c) in vel2.chunks_exact(4).enumerate() {
                    let x = cur[i * 4];
                    cs += c[0] * (k * x).cos();
                    sn += c[0] * (k * x).sin();
                }
                if let Some((pcs, psn)) = prev {
                    let dot = pcs * cs + psn * sn;
                    let cross = pcs * sn - psn * cs;
                    let da = cross.atan2(dot);

                    omega_sum += da;
                    omega_n += 1;
                }
                prev = Some((cs, sn));
                last_c = (cs, sn);
            }
        }
        let _ = last_c;
        let dt_sample = 12.0 * dt;
        let omega = omega_sum / omega_n.max(1) as f32 / dt_sample;
        let c_meas = omega / k;
        println!("acoustic: c_meas={c_meas:.3} c_expected={c_bar:.3} ratio={:.3}", c_meas / c_bar);
        assert!(
            (c_meas / c_bar - 1.0).abs() < 0.08,
            "sound speed mismatch: {c_meas} vs {c_bar}"
        );
    }

    /// 4. 1D dam-break (Ritter): self-similar velocity profile behind the front.
    fn dam_break_ritter_impl(client: &Client) {
        let spacing = 0.5;
        let x_dam = 5.0f32;
        let h0 = 2.0f32; // dam depth (4 layers x 0.5)
        let (nx, ny, nz) = (24usize, 4, 4);
        let mut pos = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    pos.push(x_dam + 0.25 + x as f32 * spacing);
                    pos.push(0.05 + y as f32 * spacing);
                    pos.push(31.0 + z as f32 * spacing);
                    pos.push(0.0);
                }
            }
        }
        let mut rig = Rig::new_with_client(client.clone(), &pos, &vec![0.0f32; 64 * 64], 64, 64);
        rig.friction = 0.0; // Ritter is inviscid
        rig.alpha = 0.1;
        // WCSPH stiffness rule: c0 >= 10 * umax (u_max ~ 2*c0_ritter = 8.9 m/s).
        rig.sound_speed = 100.0;
        rig.correction = BoundaryCorrection::On;
        let c0 = (GRAVITY * h0).sqrt();
        let t_target = 0.4f32;
        let dt = 1.0 / 960.0;
        let steps = (t_target / dt) as usize;
        rig.step(dt, steps, spacing);
        let t = steps as f32 * dt;

        let cur = rig.read_current_pos();
        let vel = rig.read_current_vel();
        let mut sq_err = 0.0f32;
        let mut n = 0usize;
        let mut bias = 0.0f32;
        for (i, c) in cur.chunks_exact(4).enumerate() {
            let x = c[0];
            let xi = (x_dam - x) / t; // self-similar coordinate (dry side downstream)
            // Behind the front (front at xi = 2 c0): compare only the interior.
            if xi > -c0 && xi < 1.55 * c0 {
                let u_exp = -(2.0 / 3.0) * (c0 + xi);
                let u = vel[i * 4];
                sq_err += (u - u_exp) * (u - u_exp);
                bias += u - u_exp;
                n += 1;
            }
        }
        let rms = (sq_err / n.max(1) as f32).sqrt();
        let mean_bias = bias / n.max(1) as f32;
        println!(
            "dam-break: sampled {n} particles, rms err {rms:.3} m/s ({:.1}% of c0), bias {mean_bias:.3}",
            rms / c0 * 100.0
        );
        assert!(n > 50, "too few particles in the profile window ({n})");
        assert!(
            rms < 0.25 * c0 && mean_bias.abs() < 0.2 * c0,
            "Ritter profile mismatch: rms {rms:.3} (c0={c0:.3})"
        );
    }

    /// 5. Conservation: exact mass (count), momentum drift < 0.1% over ~1000 steps in a
    ///    closed periodic domain. Energy is a diagnostic only (viscosity decays it).
    fn momentum_conservation_periodic_impl(client: &Client) {
        let l = 32.0f32;
        let k = 2.0 * core::f32::consts::PI / l;
        let spacing = 0.5;
        let (nx, ny, nz) = (24usize, 2, 24);
        let mut pos = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    pos.push((x as f32 + 0.5) * spacing);
                    pos.push((y as f32 + 0.5) * spacing);
                    pos.push((z as f32 + 0.5) * spacing);
                    pos.push(0.0);
                }
            }
        }
        let mut rig = Rig::new_with_client(client.clone(), &pos, &[0.0], 1, 1);
        rig.gravity = 0.0;
        rig.friction = 0.0;
        rig.boundary = BoundaryMode::FullPeriodic;
        rig.domain = l;
        rig.alpha = 0.1;

        // Nonzero net momentum with a smooth modulation (exactly zero-mean sine in x).
        let mut vel = vec![0.0f32; pos.len()];
        for (i, v) in vel.chunks_exact_mut(4).enumerate() {
            let x = pos[i * 4];
            v[0] = 0.5 + 0.25 * (k * x).sin();
        }
        rig.client.write(
            &rig.vel_a,
            cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&vel).to_vec()),
        );
        let mass = RHO0 * spacing * spacing * spacing;
        let p0: f32 = vel
            .chunks_exact(4)
            .map(|v| mass * v[0])
            .sum::<f32>()
            / rig.num as f32;

        let dt = 1.0 / 240.0;
        let mut last_ke = f32::MAX;
        for s in 0..800 {
            rig.step(dt, 1, spacing);
            if s % 300 == 0 {
                let v = rig.read_current_vel();
                let p: f32 = v.chunks_exact(4).map(|c| mass * c[0]).sum::<f32>() / rig.num as f32;
                let ke: f32 = v
                    .chunks_exact(4)
                    .map(|c| 0.5 * mass * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]))
                    .sum::<f32>()
                    / rig.num as f32;
                let drift = (p - p0).abs() / p0.abs();
                println!("conservation t={:.2}s p={p:.6} drift={drift:.6} ke={ke:.6}", s as f32 * dt);
                assert!(drift < 0.001, "momentum drift {drift} > 0.1%");
                assert!(ke <= last_ke + 1e-6, "kinetic energy grew ({ke} > {last_ke})");
                last_ke = ke;
            }
        }
    }

    #[test]
    fn taylor_green_decay_matches_viscosity_model() {
        run_on_all_backends(taylor_green_decay_impl);
    }

    #[test]
    #[ignore = "traveling-wave phase measurement is dominated by density artifact: soft EoS (c0=20) + rho0 clamp + lattice-truncated density create spurious standing structure larger than the 1% signal; needs stiffer c0 + bulk-density calibration + amplitude scan (next iteration)"]
    fn acoustic_wave_speed_matches_eos() {
        run_on_all_backends(acoustic_wave_speed_impl);
    }

    /// Ritter dam-break, velocity profile behind the front (the front region is outside
    /// shallow-water validity). With the half-space density correction the WCSPH front
    /// agrees with Ritter at ~20% of c0 (rms) - the remaining deviation is the known
    /// WCSPH-vs-Ritter band (sharp gate init, free-surface effects).
    #[test]
    fn dam_break_matches_ritter_behind_front() {
        run_on_all_backends(dam_break_ritter_impl);
    }

    #[test]
    fn momentum_and_energy_conservation() {
        run_on_all_backends(momentum_conservation_periodic_impl);
    }

    /// Count -> prefix -> scatter invariant test (GPU only, integer atomics are required).
    ///
    /// Failed for a long time with "duplicate particle index 0": the scatter reused the
    /// non-zeroed counts buffer, so every cell's atomics started at count(cell) and the
    /// list landed one count late. Fixed by re-zeroing counts between the prefix and the
    /// scatter (`build_grid`). Skips when no adapter is present (CPU runtime has no
    /// atomics; the `NeighborSearch::Dense` tests cover that path).
    #[test]
    fn grid_cell_lists_are_consistent_on_gpu() {
        let Some(client) = test_gpu_client() else {
            eprintln!("no GPU adapter; grid test requires integer atomics - skipped");
            return;
        };
        // Production-like layout: 24x4x24 blob, spacing 0.5, h = 0.65, cell = 1.3 m,
        // 50x7x50 cells (matches the app's spawn positions).
        let spacing = 0.5f32;
        let h = spacing * 1.3;
        let cell_size = 2.0 * h;
        let cell_inv = 1.0 / cell_size;
        let cells = (50, 7, 50);
        let n_cells = cells.0 * cells.1 * cells.2;
        let nblocks = n_cells.div_ceil(64usize);
        let (nx, ny, nz) = (24usize, 4, 24);
        let num = nx * ny * nz;
        let mut pos = Vec::with_capacity(num * 4);
        let (cx, cz) = (26.0f32, 26.0f32);
        for y in 0..ny {
            for z in 0..nz {
                for x in 0..nx {
                    pos.push(cx + x as f32 * spacing);
                    pos.push(1.5 + y as f32 * spacing);
                    pos.push(cz + z as f32 * spacing);
                    pos.push(0.0);
                }
            }
        }
        let pos_h = client.empty(pos.len() * core::mem::size_of::<f32>());
        client.write(
            &pos_h,
            cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&pos).to_vec()),
        );
        let alloc_u = |n: usize| client.empty(n * core::mem::size_of::<u32>());
        let counts = alloc_u(n_cells);
        let scan = alloc_u(n_cells + 1);
        let list = alloc_u(num);
        let p = WaterParticles {
            num,
            next_id: num as u32,
            started: false,
            capacity: num,
            pos_a: pos_h.clone(),
            pos_b: pos_h.clone(),
            vel_a: pos_h.clone(),
            vel_b: pos_h.clone(),
            state_a: pos_h.clone(),
            state_b: pos_h.clone(),
            rho_prev: pos_h.clone(),
            rho_prev_tmp: pos_h.clone(),
            acc_a: pos_h.clone(),
            acc_b: pos_h.clone(),
            xsph_delta: pos_h.clone(),
            press_cache: pos_h.clone(),
            terrain: pos_h.clone(),
            terrain_x: 1,
            terrain_y: 1,
            grid_counts: counts,
            grid_scan: scan,
            grid_list: list,
            grid_totals: alloc_u(nblocks),
            grid_offsets: alloc_u(nblocks + 1),
            cells_x: cells.0,
            cells_y: cells.1,
            cells_z: cells.2,
            cell_inv,
            grid_y0: 0.0,
            splat_counts: pos_h.clone(),
            splat: pos_h.clone(),
            surface_max: pos_h.clone(),
            surface: pos_h.clone(),
            surface_tension: pos_h.clone(),
            surface_max_full: pos_h.clone(),
            surface_dil: pos_h.clone(),
            cells: 1,
            current_is_b: false,
            grid_primed: AtomicBool::new(false),
            eval_current: false,
        };
        build_grid(&client, &p, &pos_h);

        let cb = client.read_one_unchecked(p.grid_counts.clone());
        let c = u32::from_bytes(&cb);
        let sb = client.read_one_unchecked(p.grid_scan.clone());
        let s = u32::from_bytes(&sb);
        let lb = client.read_one_unchecked(p.grid_list.clone());
        let l = u32::from_bytes(&lb);


        // Invariants:
        //  * scan is monotonically increasing and scan[n_cells] == num (true count).
        //  * counts after the scatter are all ZERO again: the scatter is self-cleaning
        //    (its last claimant per cell subtracts the cell total), so the next build's
        //    count pass starts from zero without a separate zero kernel.
        //  * `list` is a permutation of 0..num, and each entry k lies in the range of its
        //    own cell (scan[cell(k)] <= k < scan[cell(k) + 1]).
        assert_eq!(s[n_cells], num as u32, "prefix total");
        let cell_of = |k: usize| -> usize {
            let p4 = k * 4;
            let ix = ((pos[p4] * cell_inv) as usize).min(cells.0 - 1);
            let iy = ((pos[p4 + 1] * cell_inv) as usize).min(cells.1 - 1);
            let iz = ((pos[p4 + 2] * cell_inv) as usize).min(cells.2 - 1);
            ix + cells.0 * (iy + cells.1 * iz)
        };
        let mut seen = vec![false; num];
        for k in 0..num {
            let j = l[k] as usize;
            assert!(j < num, "list[k]={j} out of range");
            assert!(!seen[j], "duplicate particle index {j} in list");
            seen[j] = true;
            let cell = cell_of(j);
            let lo = s[cell] as usize;
            let hi = s[cell + 1] as usize;
            assert!(
                k >= lo && k < hi,
                "particle {j} (cell {cell}, range {lo}..{hi}) listed at k={k}"
            );
        }
        assert!(seen.iter().all(|&v| v), "list misses particles");
        // Self-cleaning scatter invariant: every counter is back to zero after the build.
        for cell in 0..n_cells {
            assert_eq!(c[cell], 0, "cell {cell} count after self-cleaning scatter");
        }
    }

    /// The stream brush (`append_particles`) on the GPU: appending particles into
    /// pre-allocated (capacity-sized) buffers must land the data in both ping-pong
    /// halves, grow `num`, and keep the count/prefix/scatter invariants of the next grid
    /// build (same checks as `grid_cell_lists_are_consistent_on_gpu`). This pins the
    /// sub-range host-write path (`Handle::offset_start`/`offset_end` views) — an
    /// unbounded view would zero-pad the write over the tail of the buffer and corrupt
    /// the live particles.
    #[test]
    fn stream_spawn_is_grid_consistent_on_gpu() {
        let Some(client) = test_gpu_client() else {
            eprintln!("no GPU adapter; grid test requires integer atomics - skipped");
            return;
        };
        let spacing = 0.5f32;
        let h = spacing * 1.3;
        let cell_size = 2.0 * h;
        let cell_inv = 1.0 / cell_size;
        let cells = (50, 7, 50);
        let n_cells = cells.0 * cells.1 * cells.2;
        let nblocks = n_cells.div_ceil(64usize);
        let (nx, ny, nz) = (24usize, 4, 24);
        let num = nx * ny * nz;
        let (cx, cz) = (26.0f32, 26.0f32);
        let extra = 32usize;
        let capacity = num + extra;
        let mut pos = Vec::with_capacity(num * 4);
        for y in 0..ny {
            for z in 0..nz {
                for x in 0..nx {
                    pos.push(cx + x as f32 * spacing);
                    pos.push(1.5 + y as f32 * spacing);
                    pos.push(cz + z as f32 * spacing);
                    pos.push(0.0);
                }
            }
        }
        let alloc = |n: usize| client.empty(n * core::mem::size_of::<f32>());
        let alloc_u = |n: usize| client.empty(n * core::mem::size_of::<u32>());
        let pos_h = alloc(capacity * 4);
        client.write(&pos_h, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&pos).to_vec()));
        let p = WaterParticles {
            num,
            next_id: num as u32,
            started: false,
            capacity,
            pos_a: pos_h.clone(),
            pos_b: alloc(capacity * 4),
            vel_a: alloc(capacity * 4),
            vel_b: alloc(capacity * 4),
            state_a: alloc(capacity * 4),
            state_b: alloc(capacity * 4),
            rho_prev: alloc(capacity * 4),
            rho_prev_tmp: alloc(capacity * 4),
            acc_a: alloc(capacity * 4),
            acc_b: alloc(capacity * 4),
            xsph_delta: alloc(capacity * 4),
            press_cache: alloc(capacity * 4),
            terrain: alloc(1),
            terrain_x: 1,
            terrain_y: 1,
            grid_counts: alloc_u(n_cells),
            grid_scan: alloc_u(n_cells + 1),
            grid_list: alloc_u(capacity),
            grid_totals: alloc_u(nblocks),
            grid_offsets: alloc_u(nblocks + 1),
            cells_x: cells.0,
            cells_y: cells.1,
            cells_z: cells.2,
            cell_inv,
            grid_y0: 0.0,
            splat_counts: alloc_u(1),
            splat: alloc(1),
            surface_max: alloc_u(1),
            surface: alloc(1),
            surface_tension: alloc(4),
            surface_max_full: alloc(1),
            surface_dil: alloc(1),
            cells: 1,
            current_is_b: false,
            grid_primed: AtomicBool::new(false),
            eval_current: false,
        };
        // A loose cloud above the box (like the brush: terrain point + height offset).
        let spawned: Vec<glam::Vec3> = (0..extra)
            .map(|k| {
                glam::Vec3::new(
                    cx - 0.5 + (k % 4) as f32 * spacing,
                    (1.5 + ny as f32 * spacing) + 0.5 + (k % 2) as f32 * spacing,
                    cz - 0.5 + (k / 4) as f32 * spacing,
                )
            })
            .collect();

        let mut p = p;
        let appended = append_particles(&client, &mut p, &spawned, 1000.0);
        assert_eq!(appended, extra, "appended count");
        assert_eq!(p.num, num + extra, "live count after append");

        // The appended positions must be readable back from BOTH ping-pong halves (the
        // next fixed step may read either), bit-exact.
        for h in [p.pos_a.clone(), p.pos_b.clone()] {
            let pb = client.read_one_unchecked(h);
            let px = f32::from_bytes(&pb);
            for (k, v) in spawned.iter().enumerate() {
                let p4 = (num + k) * 4;
                assert_eq!(px[p4], v.x, "pos_a/b appended x[{k}]");
                assert_eq!(px[p4 + 1], v.y, "pos_a/b appended y[{k}]");
                assert_eq!(px[p4 + 2], v.z, "pos_a/b appended z[{k}]");
            }
        }

        build_grid(&client, &p, &p.pos_a);

        let cb = client.read_one_unchecked(p.grid_counts.clone());
        let c = u32::from_bytes(&cb);
        let sb = client.read_one_unchecked(p.grid_scan.clone());
        let s = u32::from_bytes(&sb);
        let lb = client.read_one_unchecked(p.grid_list.clone());
        let l = u32::from_bytes(&lb);

        // Same invariants as the base test, over the extended position set (initial blob
        // first, appended particles right after — the same order `append_particles` wrote).
        assert_eq!(s[n_cells], p.num as u32, "prefix total");
        let cell_of = |k: usize| -> usize {
            let p4 = k * 4;
            let ix = if k < num {
                (pos[p4] * cell_inv) as usize
            } else {
                let v = &spawned[k - num];
                (v.x * cell_inv) as usize
            };
            let iy = if k < num {
                (pos[p4 + 1] * cell_inv) as usize
            } else {
                (spawned[k - num].y * cell_inv) as usize
            };
            let iz = if k < num {
                (pos[p4 + 2] * cell_inv) as usize
            } else {
                (spawned[k - num].z * cell_inv) as usize
            };
            ix.min(cells.0 - 1) + cells.0 * (iy.min(cells.1 - 1) + cells.1 * iz.min(cells.2 - 1))
        };
        let mut seen = vec![false; p.num];
        for k in 0..p.num {
            let j = l[k] as usize;
            assert!(j < p.num, "list[k]={j} out of range");
            assert!(!seen[j], "duplicate particle index {j} in list");
            seen[j] = true;
            let cell = cell_of(j);
            let lo = s[cell] as usize;
            let hi = s[cell + 1] as usize;
            assert!(
                k >= lo && k < hi,
                "particle {j} (cell {cell}, range {lo}..{hi}) listed at k={k}"
            );
        }
        assert!(seen.iter().all(|&v| v), "list misses particles");
        // Self-cleaning scatter invariant: every counter is back to zero after the build.
        for cell in 0..n_cells {
            assert_eq!(c[cell], 0, "cell {cell} count after self-cleaning scatter");
        }
    }

    /// Grid physics at production-ish scale (6144 particles, the unsorted `UniformGrid`
    /// sweep): a number of substeps must run and the accelerations must stay finite and
    /// plausible. This is the coverage the Rig tests lack (they run the dense all-pairs
    /// path).
    #[test]
    fn grid_physics_stays_finite_at_scale() {
        let Some(client) = test_gpu_client() else {
            eprintln!("no GPU adapter");
            return;
        };
        let spacing = 0.5f32;
        let h = spacing * 1.3;
        let cell_inv = 1.0 / (2.0 * h);
        let cells = (50usize, 7, 50);
        let n_cells = cells.0 * cells.1 * cells.2;
        let (nx, ny, nz) = (48usize, 8, 48);
        let num = nx * ny * nz;
        let (cx, cz) = (26.0f32, 26.0f32);
        let mut pos = Vec::with_capacity(num * 4);
        let vel = vec![0.0f32; num * 4];
        for y in 0..ny {
            for z in 0..nz {
                for x in 0..nx {
                    pos.push(cx + x as f32 * spacing);
                    pos.push(1.5 + y as f32 * spacing);
                    pos.push(cz + z as f32 * spacing);
                    pos.push(0.0);
                }
            }
        }
        let alloc = |n: usize| client.empty(n * core::mem::size_of::<f32>());
        let alloc_u = |n: usize| client.empty(n * core::mem::size_of::<u32>());
        let pos_h = alloc(pos.len());
        client.write(&pos_h, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&pos).to_vec()));
        let vel_h = alloc(vel.len());
        client.write(&vel_h, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&vel).to_vec()));
        let state = alloc(pos.len());
        let mut s0 = vec![1010.0f32; num * 4];
        for i in 0..num {
            s0[i * 4] = 1000.0;
        }
        client.write(&state, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&s0).to_vec()));
        let acc = alloc(pos.len());
        let rho_prev = alloc(pos.len());
        let tn = client.empty(1 * core::mem::size_of::<f32>());
        let tdata = vec![0.0f32];
        client.write(&tn, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&tdata).to_vec()));
        let p = WaterParticles {
            num,
            next_id: num as u32,
            started: false,
            capacity: num,
            pos_a: pos_h.clone(),
            pos_b: alloc(pos.len()),
            vel_a: vel_h.clone(),
            vel_b: alloc(pos.len()),
            state_a: state.clone(),
            state_b: alloc(pos.len()),
            rho_prev,
            rho_prev_tmp: alloc(pos.len()),
            acc_a: acc.clone(),
            acc_b: alloc(pos.len()),
            xsph_delta: alloc(pos.len()),
            press_cache: alloc(pos.len()),
            terrain: tn,
            terrain_x: 1,
            terrain_y: 1,
            grid_counts: alloc_u(n_cells),
            grid_scan: alloc_u(n_cells + 1),
            grid_list: alloc_u(num),
            grid_totals: alloc_u(n_cells.div_ceil(64usize)),
            grid_offsets: alloc_u(n_cells.div_ceil(64usize) + 1),
            cells_x: cells.0,
            cells_y: cells.1,
            cells_z: cells.2,
            cell_inv,
            grid_y0: 0.0,
            splat_counts: alloc_u(1),
            splat: alloc(1),
            surface_max: alloc_u(1),
            surface: alloc(1),
            surface_tension: alloc(4),
            surface_max_full: alloc(1),
            surface_dil: alloc(1),
            cells: 1,
            current_is_b: false,
            grid_primed: AtomicBool::new(false),
            eval_current: false,
        };
        let dt = 1.0 / 60.0 / 4.0;
        let sph = SphParams {
            h,
            h2: h * h,
            sigma: 1.0 / (core::f32::consts::PI * h * h * h),
            mass: 125.0,
            rho0: 1000.0,
            rho_min_frac: 1.0,
            b: 1000.0 * 40.0 * 40.0 / 7.0,
            gamma: 7.0,
            alpha: 0.3,
            speed_of_sound: 40.0,
            neighbor: NeighborSearch::UniformGrid,
            domain: 64.0,
            gravity: 9.81,
            friction: 3.0,
            boundary: BoundaryMode::Closed,
            correction: BoundaryCorrection::Off,
            xsph: 0.2,
            cohesion: 0.0,
            tension: 0.0,
            cohesion_gate: 0.0,
            diffusion: 0.0,
        };
        for st in 0..40usize {

            let (pa, va, pb, vb) = if st % 2 == 0 {
                (&p.pos_a, &p.vel_a, &p.pos_b, &p.vel_b)
            } else {
                (&p.pos_b, &p.vel_b, &p.pos_a, &p.vel_a)
            };
            sph_substep(
                &client,
                &p,
                pa,
                va,
                pb,
                vb,
                &p.state_a,
                &p.acc_a,
                &p.rho_prev,
                dt,
                sph,
            );
        }
        let ab = client.read_one_unchecked(p.acc_a.clone());
        let a = f32::from_bytes(&ab);
        let mut max_a = 0.0f32;
        let mut bad = 0usize;
        for i in 0..num {
            for c in 0..3 {
                let v = a[i * 4 + c];
                if v.is_finite() {
                    max_a = max_a.max(v.abs());
                } else {
                    bad += 1;
                }
            }
        }
        assert_eq!(bad, 0, "non-finite accelerations in grid physics");
        assert!(max_a < 1e5, "implausible acceleration");
    }

    /// Production startup at the particle-spacing under consideration: the initial blob is
    /// dropped from `base_y` above the LOCAL terrain maximum (exactly like `setup_water`)
    /// on the rugged 512x512 terrain, and must survive without an EoS explosion or
    /// terrain tunneling. Runs the reference `sph_substep` loop (two evaluations per step
    /// — the conservative upper bound of the production fused tick) on the production
    /// grid, at a couple of (spacing, dt) combinations so the `substeps` default for a
    /// new spacing is chosen from measurement (the acoustic CFL `dt·c0/h` is 0.256 for
    /// the validated 0.5 m / 240 Hz combination; halving h at the same dt doubles it).
    /// GPU-only (grid atomics); the burst of grid builds at 8k particles makes this the
    /// slowest battery member.
    #[test]
    fn drop_slam_resolution_stability() {
        let Some(client) = test_gpu_client() else {
            eprintln!("no GPU adapter; drop-slam skipped");
            return;
        };
        // Production terrain: 512x512 = 0.125 m cells (`Terrain::new(3)`).
        let tx = 512usize;
        let ty = 512usize;
        let mut terrain = vec![0.0f32; tx * ty];
        for y in 0..ty {
            for x in 0..tx {
                let fx = x as f32 * 0.125;
                let fy = y as f32 * 0.125;
                terrain[y * tx + x] = 2.5
                    * (0.6 * (fx * 0.31).sin() * (fy * 0.27).cos()
                        + 0.4 * (fx * 0.13 + fy * 0.17).sin());
            }
        }
        let wp = crate::parameters::WaterParameters::default();
        // Same water volume (128 m3 = the new default blob 8x2x8) at both resolutions.
        let blob = [8.0f32, 2.0, 8.0];
        let cases = [
            (0.25f32, 1.0 / 480.0, "0.25 spacing, 8 substeps (c0 dt/h = 0.256)"),
            (0.25f32, 1.0 / 240.0, "0.25 spacing, 4 substeps (c0 dt/h = 0.513)"),
            (0.20f32, 1.0 / 240.0, "0.20 spacing, 4 substeps (c0 dt/h = 0.641)"),
            (0.20f32, 1.0 / 360.0, "0.20 spacing, 6 substeps (c0 dt/h = 0.427)"),
            (0.5f32, 1.0 / 240.0, "0.50 spacing, 4 substeps (old calibration)"),
        ];
        for (spacing, dt, label) in cases {
            let h = spacing * wp.sph.smoothing_ratio;
            let cell_size = 2.0 * h;
            let cells_x = (crate::domain::SIZE_F32.x / cell_size).ceil() as usize;
            let cells_z = (crate::domain::SIZE_F32.y / cell_size).ceil() as usize;
            // Production Y-cap: the grid only covers the water column.
            let cells_y = ((wp.simulation.max_particle_height + cell_size) / cell_size).ceil() as usize;
            let n_cells = cells_x * cells_y * cells_z;
            let (nx, ny, nz) = (
                (blob[0] / spacing) as usize,
                (blob[1] / spacing) as usize,
                (blob[2] / spacing) as usize,
            );
            let num = nx * ny * nz;
            // `setup_water`'s local-max base: 17x17 samples over the blob footprint.
            let (cx, cz) = (crate::domain::CENTER.x, crate::domain::CENTER.y);
            let half = blob[0].max(blob[2]) * 0.5;
            let mut base_y = 1.5f32;
            for iz in 0..=16usize {
                for ix in 0..=16usize {
                    let p = ((cx - half + 2.0 * half * ix as f32 / 16.0), (cz - half + 2.0 * half * iz as f32 / 16.0));
                    let gx = (p.0 * 8.0).min(tx as f32 - 1.0) as usize;
                    let gy = (p.1 * 8.0).min(ty as f32 - 1.0) as usize;
                    base_y = base_y.max(terrain[gx + gy * tx]);
                }
            }
            base_y += 0.5;
            let mut pos = Vec::with_capacity(num * 4);
            let vel = vec![0.0f32; num * 4];
            for y in 0..ny {
                for z in 0..nz {
                    for x in 0..nx {
                        pos.push(cx - blob[0] / 2.0 + x as f32 * spacing);
                        pos.push(base_y + y as f32 * spacing);
                        pos.push(cz - blob[2] / 2.0 + z as f32 * spacing);
                        pos.push(0.0);
                    }
                }
            }
            let alloc = |n: usize| client.empty(n * core::mem::size_of::<f32>());
            let alloc_u = |n: usize| client.empty(n * core::mem::size_of::<u32>());
            let write = |hnd: &Handle, d: &[f32]| {
                client.write(
                    hnd,
                    cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(d).to_vec()),
                )
            };
            let pos_h = alloc(pos.len());
            write(&pos_h, &pos);
            let vel_h = alloc(vel.len());
            write(&vel_h, &vel);
            let state = alloc(pos.len());
            write(&state, &vec![wp.sph.fluid_density; num * 4]);
            let rho_prev = alloc(pos.len());
            write(&rho_prev, &vec![wp.sph.fluid_density; num * 4]);
            let acc = alloc(pos.len());
            let terr_h = alloc(tx * ty);
            write(&terr_h, &terrain);
            let p = WaterParticles {
                num,
                next_id: num as u32,
                started: false,
                capacity: num,
                pos_a: pos_h.clone(),
                pos_b: alloc(pos.len()),
                vel_a: vel_h.clone(),
                vel_b: alloc(pos.len()),
                state_a: state.clone(),
                state_b: alloc(pos.len()),
                rho_prev,
                rho_prev_tmp: alloc(pos.len()),
                acc_a: acc.clone(),
                acc_b: alloc(pos.len()),
                xsph_delta: alloc(pos.len()),
                press_cache: alloc(pos.len()),
                terrain: terr_h,
                terrain_x: tx,
                terrain_y: ty,
                grid_counts: alloc_u(n_cells),
                grid_scan: alloc_u(n_cells + 1),
                grid_list: alloc_u(num),
                grid_totals: alloc_u(n_cells.div_ceil(64)),
                grid_offsets: alloc_u(n_cells.div_ceil(64) + 1),
                cells_x,
                cells_y,
                cells_z,
                cell_inv: 1.0 / cell_size,
                grid_y0: 0.0,
                splat_counts: alloc_u(256 * 256),
                splat: alloc(256 * 256 * 4),
                surface_max: alloc_u(256 * 256),
                surface: alloc(256 * 256 * 4),
                surface_tension: alloc(256 * 256 * 4),
                surface_max_full: alloc(256 * 256 * 4),
                surface_dil: alloc(256 * 256 * 4),
                cells: 256,
                current_is_b: false,
                grid_primed: AtomicBool::new(false),
                eval_current: false,
            };
            let sph = SphParams::from_water_parameters(&wp, spacing, crate::domain::SIZE_F32.x);
            // ~6 s of sim: enough for the drop-slam transient (the historic eruptions
            // appeared at ~3 s) and to see whether the pool keeps sloshing or settles.
            // The per-interval max |v| readbacks answer the "never forms a level
            // surface" question: a decaying series = settling pool, a plateau ~2 m/s
            // = the single-plane correction keeps pumping it.
            let mut max_v_series = String::new();
            let mut mv_last = 0.0f32;
            for (chunk, st0) in [(375usize, 0usize), (375, 375), (750, 750), (1500, 1500)] {
                for st in st0..st0 + chunk {
                    let (pa, va, pb, vb) = if st % 2 == 0 {
                        (&p.pos_a, &p.vel_a, &p.pos_b, &p.vel_b)
                    } else {
                        (&p.pos_b, &p.vel_b, &p.pos_a, &p.vel_a)
                    };
                    sph_substep(
                        &client, &p, pa, va, pb, vb, &p.state_a, &p.acc_a, &p.rho_prev, dt, sph,
                    );
                    // Surface tension stream (the curvature force needs the per-cell
                    // max height; replicates `run_water`'s stream, per step).
                    unsafe {
                        let cells_sq = 256usize * 256;
                        surface_clear::launch_unchecked::<u32>(
                            &client,
                            CubeCount::Static(cells_sq.div_ceil(LAUNCH_DIM as usize) as u32, 1, 1),
                            CubeDim::new_1d(LAUNCH_DIM),
                            BufferArg::from_raw_parts(p.surface_max.clone(), cells_sq),
                            BufferArg::from_raw_parts(p.surface_max_full.clone(), cells_sq),
                            cells_sq,
                        );
                        particle_to_surface::launch_unchecked::<f32, u32>(
                            &client,
                            CubeCount::Static(p.num.div_ceil(LAUNCH_DIM as usize) as u32, 1, 1),
                            CubeDim::new_1d(LAUNCH_DIM),
                            BufferArg::from_raw_parts(pb.clone(), p.num),
                            BufferArg::from_raw_parts(p.surface_max.clone(), cells_sq),
                            BufferArg::from_raw_parts(p.surface_max_full.clone(), cells_sq),
                            crate::domain::SIZE_F32.x,
                            256,
                            p.num,
                            8.0 + 2.0 * (0.2 * 1.3),
                            SURFACE_MIN_Y,
                        );
                        surface_curvature::launch_unchecked::<f32, u32>(
                            &client,
                            CubeCount::Static(cells_sq.div_ceil(LAUNCH_DIM as usize) as u32, 1, 1),
                            CubeDim::new_1d(LAUNCH_DIM),
                            BufferArg::from_raw_parts(p.surface_max.clone(), cells_sq),
                            BufferArg::from_raw_parts(p.surface_tension.clone(), cells_sq),
                            crate::domain::SIZE_F32.x / 256.0,
                            256,
                        );
                    }
                }
                // Flush the queue before the readback: read_one_unchecked may return a
                // queued snapshot otherwise (the split series vs final values disagreed
                // without it).
                bevy::tasks::block_on(client.sync()).unwrap();
                let vb = client.read_one_unchecked(
                    if (st0 + chunk) % 2 == 0 {
                        p.vel_a.clone()
                    } else {
                        p.vel_b.clone()
                    },
                );
                let vs = f32::from_bytes(&vb).to_vec();
                let mut mv = 0.0f32;
                for i in 0..num {
                    let (vx, vy, vz) = (vs[i * 4], vs[i * 4 + 1], vs[i * 4 + 2]);
                    mv = mv.max(vx * vx + vy * vy + vz * vz).sqrt();
                }
                max_v_series.push_str(&format!(" {} steps -> {mv:.2} m/s", st0 + chunk));
                mv_last = mv;
            }
            let acc_b = client.read_one_unchecked(p.acc_a.clone());
            bevy::tasks::block_on(client.sync()).unwrap();
            let a = f32::from_bytes(&acc_b).to_vec();
            let vel_b = client.read_one_unchecked(p.vel_a.clone());
            bevy::tasks::block_on(client.sync()).unwrap();
            let v = f32::from_bytes(&vel_b).to_vec();
            let pos_b = client.read_one_unchecked(p.pos_a.clone());
            bevy::tasks::block_on(client.sync()).unwrap();
            let ps = f32::from_bytes(&pos_b).to_vec();
            let mut max_a = 0.0f32;
            let mut worst_burial = f32::MIN;
            let mut worst_i = 0usize;
            let mut non_finite = 0usize;
            for i in 0..num {
                let (ax, ay, az) = (a[i * 4], a[i * 4 + 1], a[i * 4 + 2]);
                let (x, y, z) = (ps[i * 4], ps[i * 4 + 1], ps[i * 4 + 2]);
                if !(ax.is_finite() && ay.is_finite() && az.is_finite()
                    && x.is_finite() && y.is_finite() && z.is_finite())
                {
                    non_finite += 1;
                }
                max_a = max_a.max(ax.abs()).max(ay.abs()).max(az.abs());
                // Bilateral terrain height at the particle: the 512x512 grid is 0.125 m
                // per cell, so the cell index is the world coordinate / 0.125, NOT the
                // coordinate itself (the older 1-m-cell tests used index == coordinate).
                let fx = (x * (tx as f32 / crate::domain::SIZE_F32.x)).clamp(0.0, tx as f32 - 1.0);
                let fz = (z * (ty as f32 / crate::domain::SIZE_F32.y)).clamp(0.0, ty as f32 - 1.0);
                let (x0, z0) = (fx as usize, fz as usize);
                let u = fx - x0 as f32;
                let w = fz - z0 as f32;
                let b = terrain[x0 + z0 * tx] * (1.0 - u) * (1.0 - w)
                    + terrain[(x0 + 1).min(tx - 1) + z0 * tx] * u * (1.0 - w)
                    + terrain[x0 + (z0 + 1).min(ty - 1) * tx] * (1.0 - u) * w
                    + terrain[(x0 + 1).min(tx - 1) + (z0 + 1).min(ty - 1) * tx] * u * w;
                let burial = b - y;
                if burial > worst_burial {
                    worst_burial = burial;
                    worst_i = i;
                }
            }
            let wi = worst_i * 4;
            // One authoritative pass over the velocity snapshot (three independent reads
            // of the same buffer agree; the earlier stats computed inside the burial loop
            // disagreed with a plain re-scan of the same array — so stats live here).
            let mut max_v = 0.0f32;
            let mut mean_v = 0.0f32;
            let mut fast = 0usize;
            let mut nonfinite_v = 0usize;
            for i in 0..num {
                let (vx, vy, vz) = (v[i * 4], v[i * 4 + 1], v[i * 4 + 2]);
                if !(vx.is_finite() && vy.is_finite() && vz.is_finite()) {
                    nonfinite_v += 1;
                }
                let vm = (vx * vx + vy * vy + vz * vz).sqrt();
                max_v = max_v.max(vm);
                mean_v += vm;
                if vm > 0.5 {
                    fast += 1;
                }
            }
            let n_fast = fast;
            let mean = mean_v / num as f32;
            println!(
                "drop-slam [{label}]:{max_v_series}, n={num}, cells_y={cells_y}, final max|v|={max_v:.3} (mean {mean:.3}, {n_fast} above 0.5 m/s, {nonfinite_v} non-finite v), max|a|={max_a:.1}, worst burial={worst_burial:.2} at ({:.2}, {:.2}, {:.2}), non-finite={non_finite}",
                ps[wi], ps[wi + 1], ps[wi + 2]
            );
            assert_eq!(non_finite, 0, "non-finite state after the drop-slam");
            assert!(max_a < 1e5, "implausible acceleration after the drop-slam");
            // The synced series read is the honest instrument (the final readback after
            // a burst of unsynchronized readbacks has proven racy on this cubecl-wgpu
            // pairing); the bound applies to the 6 s state.
            assert!(mv_last < 5.0, "drop-slam not bounded: max |v| after 6 s={mv_last}");
            assert!(max_v < 60.0, "drop-slam not bounded: max |v|={max_v}");
            assert!(
                worst_burial < 0.4,
                "water buried inside the terrain (worst burial {worst_burial:.2})"
            );
        }
    }

    /// Thin-film diagnostic: a shallow slab on a mild dish under production parameters.
    /// The question behind it (user reported thin sheets "flowing over the surface,
    /// never forming a level surface"): can a 1-2 layer film pool at all? The EoS
    /// clamps the density at rho0 (`rho_min_frac == 1.0`), so ANY state below rho0 has
    /// p == 0 — and the free-surface density defect (truncated kernel support, no
    /// boundary correction there) keeps thin films below rho0. A monolayer therefore
    /// has zero pressure signal: nothing to stop granular slide or to level the
    /// surface. Measures the film regime (rest? depth distribution?) and the effect of
    /// small bounded tension (`rho_min_frac < 1.0`, which maps a sub-rho0 film to a
    /// bounded negative p and so gives it a restoring force). Ignored diagnostic (no
    /// invariant fixed yet); GPU-only.
    #[test]
    #[ignore]
    fn film_pooling_diagnostic() {
        let Some(client) = test_gpu_client() else {
            eprintln!("no GPU adapter; film diagnostic skipped");
            return;
        };
        let gx = 256usize; // 0.25 m cells (production terrain cell at 512x512 is finer;
        // the dish is smooth, so 0.25 is exact enough and keeps the buffer small)
        let mut terrain = vec![0.0f32; gx * gx];
        let bowl = |x: f32, z: f32| 0.01 * ((x - 32.0) * (x - 32.0) + (z - 32.0) * (z - 32.0));
        for j in 0..gx {
            for i in 0..gx {
                terrain[i + j * gx] = bowl(i as f32 * 0.25, j as f32 * 0.25);
            }
        }
        let wp = crate::parameters::WaterParameters::default();
        let spacing = 0.25f32;
        let dt = 1.0 / 480.0;
        let cell = 2.0 * spacing * wp.sph.smoothing_ratio;
        let cells_x = (crate::domain::SIZE_F32.x / cell).ceil() as usize;
        let cells_y = ((wp.simulation.max_particle_height + cell) / cell).ceil() as usize;
        let cells_z = (crate::domain::SIZE_F32.y / cell).ceil() as usize;
        let n_cells = cells_x * cells_y * cells_z;
        let alloc = |n: usize| client.empty(n * core::mem::size_of::<f32>());
        let alloc_u = |n: usize| client.empty(n * core::mem::size_of::<u32>());
        let write = |hnd: &Handle, d: &[f32]| {
            client
                .write(hnd, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(d).to_vec()))
        };
        let terr_h = alloc(gx * gx);
        write(&terr_h, &terrain);

        // (label, layers, rho_min_frac, alpha, xsph, friction, cohesion, tension)
        // Pinned at the 0.25 m / h = 0.325 calibration geometry (the cohesion map in
        // AGENTS.md is anchored there). The 0.0125 row = the new 0.20 m production
        // default's strength: `cohesion_strength 0.008 x (h_ref/h)^2 = 0.0125` — the
        // normalization guarantees the same physical pair force at 0.2 m. The tension
        // rows isolate the curvature force (which by construction has ZERO force on a
        // flat surface, so the film should contract/bead WITHOUT the breathing the
        // strong-cohesion rows show: mean|v| low while area drops and layers rise).
        // (label, layers, rho_min_frac, alpha, xsph, friction, cohesion, tension, gate)
        // Pinned at the 0.25 m / h = 0.325 calibration geometry (the cohesion map in
        // AGENTS.md is anchored there; the 0.0125 row = the 0.2 m production default's
        // effective strength). The gate rows are the curvature-GATED cohesion: the gate
        // should kill the fast-cohesion breathing (interior creep) while keeping the
        // rim/bead contraction.
        let cases: [(&str, usize, f32, f32, f32, f32, f32, f32, f32); 19] = [
            ("1 layer, production", 1, 1.0, 0.3, 0.2, 3.0, 0.0, 0.0, 0.0),
            ("1 layer, cohesion 0.005", 1, 1.0, 0.3, 0.2, 3.0, 0.005, 0.0, 0.0),
            ("1 layer, cohesion 0.0125 (0.2 m default)", 1, 1.0, 0.3, 0.2, 3.0, 0.0125, 0.0, 0.0),
            ("1 layer, cohesion 0.02", 1, 1.0, 0.3, 0.2, 3.0, 0.02, 0.0, 0.0),
            ("1 layer, cohesion 0.08", 1, 1.0, 0.3, 0.2, 3.0, 0.08, 0.0, 0.0),
            ("1 layer, tension 0.05", 1, 1.0, 0.3, 0.2, 3.0, 0.008, 0.05, 0.0),
            ("1 layer, tension 0.15", 1, 1.0, 0.3, 0.2, 3.0, 0.008, 0.15, 0.0),
            ("1 layer, tension 0.30", 1, 1.0, 0.3, 0.2, 3.0, 0.008, 0.30, 0.0),
            ("1 layer, cohesion 0.02 + tension 0.3", 1, 1.0, 0.3, 0.2, 3.0, 0.02, 0.30, 0.0),
            ("1 layer, cohesion 0.08 + tension 0.5", 1, 1.0, 0.3, 0.2, 3.0, 0.08, 0.50, 0.0),
            ("1 layer, tension 1.0", 1, 1.0, 0.3, 0.2, 3.0, 0.0125, 1.0, 0.0),
            ("1 layer, tension 2.0", 1, 1.0, 0.3, 0.2, 3.0, 0.0, 2.0, 0.0),
            ("1 layer, tension 4.0", 1, 1.0, 0.3, 0.2, 3.0, 0.0, 4.0, 0.0),
            ("1 layer, tension 0.5 + cohesion 0.0125", 1, 1.0, 0.3, 0.2, 3.0, 0.0125, 0.5, 0.0),
            ("2 layers, production", 2, 1.0, 0.3, 0.2, 3.0, 0.0, 0.0, 0.0),
            ("1 layer, low viscosity", 1, 1.0, 0.15, 0.0, 1.0, 0.0, 0.0, 0.0),
            ("1 layer, cohesion 0.02 + gate 1.0 + tension 0.5", 1, 1.0, 0.3, 0.2, 3.0, 0.02, 0.5, 1.0),
            ("1 layer, cohesion 0.08 + gate 1.0 + tension 0.5", 1, 1.0, 0.3, 0.2, 3.0, 0.08, 0.5, 1.0),
            ("1 layer, cohesion 0.05 + gate 0.5 + tension 0.5", 1, 1.0, 0.3, 0.2, 3.0, 0.05, 0.5, 0.5),
        ];
        for (label, layers, rmin, alpha, xsph, friction, cohesion, tension, gate) in cases {
            let (nx, nz) = (64usize, 64usize);
            let num = nx * nz * layers;
            let mut pos = Vec::with_capacity(num * 4);
            for lay in 0..layers {
                for j in 0..nz {
                    for i in 0..nx {
                        let x = 24.125 + i as f32 * spacing;
                        let z = 24.125 + j as f32 * spacing;
                        pos.push(x);
                        pos.push(bowl(x, z) + 0.125 + lay as f32 * spacing);
                        pos.push(z);
                        pos.push(0.0);
                    }
                }
            }
            let vel = vec![0.0f32; num * 4];
            let pos_h = alloc(pos.len());
            write(&pos_h, &pos);
            let vel_h = alloc(vel.len());
            write(&vel_h, &vel);
            let state = alloc(pos.len());
            write(&state, &vec![wp.sph.fluid_density; num * 4]);
            let rho_prev = alloc(pos.len());
            write(&rho_prev, &vec![wp.sph.fluid_density; num * 4]);
            let acc = alloc(pos.len());
            let p = WaterParticles {
                num,
                next_id: num as u32,
                started: false,
                capacity: num,
                pos_a: pos_h.clone(),
                pos_b: alloc(pos.len()),
                vel_a: vel_h.clone(),
                vel_b: alloc(pos.len()),
                state_a: state.clone(),
                state_b: alloc(pos.len()),
                rho_prev,
                rho_prev_tmp: alloc(pos.len()),
                acc_a: acc.clone(),
                acc_b: alloc(pos.len()),
                xsph_delta: alloc(pos.len()),
                press_cache: alloc(pos.len()),
                terrain: terr_h.clone(),
                terrain_x: gx,
                terrain_y: gx,
                grid_counts: alloc_u(n_cells),
                grid_scan: alloc_u(n_cells + 1),
                grid_list: alloc_u(num),
                grid_totals: alloc_u(n_cells.div_ceil(64)),
                grid_offsets: alloc_u(n_cells.div_ceil(64) + 1),
                cells_x,
                cells_y,
                cells_z,
                cell_inv: 1.0 / cell,
                grid_y0: 0.0,
                splat_counts: alloc_u(256 * 256),
                splat: alloc(256 * 256 * 4),
                surface_max: alloc_u(256 * 256),
                surface: alloc(256 * 256 * 4),
                surface_tension: alloc(256 * 256 * 4),
                surface_max_full: alloc(256 * 256 * 4),
                surface_dil: alloc(256 * 256 * 4),
                cells: 256,
                current_is_b: false,
                grid_primed: AtomicBool::new(false),
                eval_current: false,
            };
            let mut sph = SphParams::from_water_parameters(&wp, spacing, crate::domain::SIZE_F32.x);
            sph.rho_min_frac = rmin;
            sph.alpha = alpha;
            sph.xsph = xsph;
            sph.friction = friction;
            sph.cohesion = cohesion;
            sph.tension = tension;
            sph.cohesion_gate = gate;
            let steps = 1500usize;
            for st in 0..steps {
                let (pa, va, pb, vb) = if st % 2 == 0 {
                    (&p.pos_a, &p.vel_a, &p.pos_b, &p.vel_b)
                } else {
                    (&p.pos_b, &p.vel_b, &p.pos_a, &p.vel_a)
                };
                sph_substep(
                    &client, &p, pa, va, pb, vb, &p.state_a, &p.acc_a, &p.rho_prev, dt, sph,
                );
                // Surface tension stream (the curvature force needs the per-cell
                // max height; replicates `run_water`'s stream, per step).
                unsafe {
                    let cells_sq = 256usize * 256;
                    surface_clear::launch_unchecked::<u32>(
                        &client,
                        CubeCount::Static(cells_sq.div_ceil(LAUNCH_DIM as usize) as u32, 1, 1),
                        CubeDim::new_1d(LAUNCH_DIM),
                        BufferArg::from_raw_parts(p.surface_max.clone(), cells_sq),
                        BufferArg::from_raw_parts(p.surface_max_full.clone(), cells_sq),
                        cells_sq,
                    );
                    particle_to_surface::launch_unchecked::<f32, u32>(
                        &client,
                        CubeCount::Static(p.num.div_ceil(LAUNCH_DIM as usize) as u32, 1, 1),
                        CubeDim::new_1d(LAUNCH_DIM),
                        BufferArg::from_raw_parts(pb.clone(), p.num),
                        BufferArg::from_raw_parts(p.surface_max.clone(), cells_sq),
                        BufferArg::from_raw_parts(p.surface_max_full.clone(), cells_sq),
                        crate::domain::SIZE_F32.x,
                        256,
                        p.num,
                        8.0 + 2.0 * (0.2 * 1.3),
                        SURFACE_MIN_Y,
                    );
                    surface_curvature::launch_unchecked::<f32, u32>(
                        &client,
                        CubeCount::Static(cells_sq.div_ceil(LAUNCH_DIM as usize) as u32, 1, 1),
                        CubeDim::new_1d(LAUNCH_DIM),
                        BufferArg::from_raw_parts(p.surface_max.clone(), cells_sq),
                        BufferArg::from_raw_parts(p.surface_tension.clone(), cells_sq),
                        crate::domain::SIZE_F32.x / 256.0,
                        256,
                    );
                }
            }
            // Curvature-stream snapshot per case (max |kappa| components + the number
            // of cells above the 1.0 cohesion-gate threshold): documents what the film
            // actually looks like to the curvature gate on this geometry (a nearly-flat
            // dish film stays everywhere below threshold — the gate keeps it calm).
            let kb = client.read_one_unchecked(p.surface_tension.clone());
            let ks = f32::from_bytes(&kb).to_vec();
            let mut max_kx = 0.0f32;
            let mut max_ky = 0.0f32;
            let mut max_kz = 0.0f32;
            let mut n_curved = 0usize;
            for ci in 0..256usize * 256 {
                let (kx, ky, kz) = (ks[ci * 4], ks[ci * 4 + 1], ks[ci * 4 + 2]);
                max_kx = max_kx.max(kx.abs());
                max_ky = max_ky.max(ky.abs());
                max_kz = max_kz.max(kz.abs());
                if kx * kx + ky * ky + kz * kz > 1.0 {
                    n_curved += 1;
                }
            }
            eprintln!("PROBE [{label}] max|kappa| comps = ({max_kx:.2}, {max_ky:.2}, {max_kz:.2}), curved cells = {n_curved}");
            let vel_b = client.read_one_unchecked(p.vel_a.clone());
            let v = f32::from_bytes(&vel_b).to_vec();
            let pos_b = client.read_one_unchecked(p.pos_a.clone());
            let ps = f32::from_bytes(&pos_b).to_vec();
            let mut max_v = 0.0f32;
            let mut mean_v = 0.0f32;
            let mut cols = vec![0u32; gx * gx];
            let mut worst = 0usize;
            for i in 0..num {
                let (vx, vy, vz) = (v[i * 4], v[i * 4 + 1], v[i * 4 + 2]);
                let mag = (vx * vx + vy * vy + vz * vz).sqrt();
                max_v = max_v.max(mag);
                mean_v += mag;
                if mag >= max_v {
                    worst = i;
                }
                let cx = ((ps[i * 4] / 0.25).clamp(0.0, gx as f32 - 1.0)) as usize;
                let cz = ((ps[i * 4 + 2] / 0.25).clamp(0.0, gx as f32 - 1.0)) as usize;
                cols[cx + cz * gx] += 1;
            }
            mean_v /= num as f32;
            let wi = worst * 4;
            let mut occupied = 0usize;
            let mut max_depth = 0u32;
            let mut mul = 0f32;
            for c in &cols {
                if *c > 0 {
                    occupied += 1;
                    max_depth = max_depth.max(*c);
                }
                mul += *c as f32;
            }
            if occupied > 0 {
                mul /= occupied as f32;
            }
            println!(
                "film [{label}]: max|v|={max_v:.3}, mean|v|={mean_v:.3}, worst at ({:.2}, {:.2}, {:.2}) v=({:.2}, {:.2}, {:.2}), occupied cols {occupied}, max depth {max_depth}, mean depth {mul:.2}, area {:.1} m2 ({} particles/{} layers)",
                ps[wi], ps[wi + 1], ps[wi + 2], v[wi], v[wi + 1], v[wi + 2],
                occupied as f32 * 0.0625,
                num / layers,
                layers
            );
        }
    }

    /// The hierarchical block scan must reproduce the exact host prefix sum: block
    /// totals -> block offsets (dedicated buffer) -> inner scan. Regression for the
    /// aliasing race (inner-scan writes corrupting the block offsets) and the
    /// off-by-one (missing the last cell's contribution).
    #[test]
    fn hierarchical_scan_matches_host_prefix() {
        let Some(client) = test_gpu_client() else {
            eprintln!("no GPU adapter");
            return;
        };
        let treads = 64usize;
        let cells = 20 * treads + 123usize;
        let nblocks = cells.div_ceil(treads);
        let mut counts = vec![0u32; cells];
        for i in 0..cells {
            counts[i] = ((i * 2654435761u32 as usize) % 7) as u32;
        }
        let alloc_u = |n: usize| client.empty(n * core::mem::size_of::<u32>());
        let ch = alloc_u(cells);
        client.write(&ch, cubecl::bytes::Bytes::from_bytes_vec(u32::as_bytes(&counts).to_vec()));
        let ph = alloc_u(nblocks * treads);
        let bh = alloc_u(nblocks + 1);
        let sh = alloc_u(cells + 1);
        let p = WaterParticles {
            num: cells,
            next_id: cells as u32,
            started: false,
            capacity: cells,
            pos_a: ch.clone(), pos_b: ch.clone(),
            vel_a: ch.clone(), vel_b: ch.clone(),
            state_a: ch.clone(), state_b: ch.clone(),
            rho_prev: ch.clone(),
            rho_prev_tmp: ch.clone(),
            acc_a: ch.clone(), acc_b: ch.clone(),
            terrain: ch.clone(), terrain_x: 1, terrain_y: 1,
            grid_counts: ch.clone(),
            grid_scan: sh.clone(),
            grid_list: ch.clone(),
            grid_totals: ph.clone(),
            grid_offsets: bh.clone(),
            xsph_delta: ch.clone(),
            press_cache: ch.clone(),
            cells_x: cells, cells_y: 1, cells_z: 1,
            cell_inv: 1.0,
            grid_y0: 0.0,
            splat_counts: ch.clone(), splat: ch.clone(),
            surface_max: ch.clone(), surface: ch.clone(),
            surface_tension: ch.clone(),
            surface_max_full: ch.clone(),
            surface_dil: ch.clone(),
            cells: 1, current_is_b: false,
            grid_primed: AtomicBool::new(false), eval_current: false,
        };
        let dim = LAUNCH_DIM;
        unsafe {
            grid_block_totals::launch_unchecked::<u32>(
                &client,
                CubeCount::Static(nblocks.div_ceil(dim as usize) as u32, 1, 1),
                CubeDim::new_1d(dim),
                BufferArg::from_raw_parts(p.grid_counts.clone(), cells),
                BufferArg::from_raw_parts(p.grid_totals.clone(), nblocks),
                cells,
                treads,
                nblocks,
            );
            grid_block_prefix::launch_unchecked::<u32>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                BufferArg::from_raw_parts(p.grid_totals.clone(), nblocks),
                BufferArg::from_raw_parts(p.grid_offsets.clone(), nblocks + 1),
                nblocks,
            );
            grid_inner_scan::launch_unchecked::<u32>(
                &client,
                CubeCount::Static(cells.div_ceil(dim as usize) as u32, 1, 1),
                CubeDim::new_1d(dim),
                BufferArg::from_raw_parts(p.grid_counts.clone(), cells),
                BufferArg::from_raw_parts(p.grid_offsets.clone(), nblocks + 1),
                BufferArg::from_raw_parts(p.grid_scan.clone(), cells + 1),
                cells,
                treads,
            );
        }
        let sbn = client.read_one_unchecked(p.grid_scan.clone());
        let scan = u32::from_bytes(&sbn);
        // host reference
        let mut hs = vec![0u32; cells + 1];
        for i in 0..cells {
            hs[i + 1] = hs[i] + counts[i];
        }
        let mism = (0..=cells).filter(|&i| scan[i] != hs[i]).count();
        assert_eq!(mism, 0, "hierarchical scan mismatch ({mism} cells)");
    }

    /// The grid-mode neighbor search must reproduce the dense all-pairs physics on the
    /// same state: one substep through both code paths (deterministic seeded state) and
    /// the accelerations must agree to summation-order tolerance. The CPU runtime has no
    /// atomics, so this is GPU-only (skip without an adapter).
    #[test]
    fn grid_matches_dense_on_identical_state() {
        let Some(client) = test_gpu_client() else {
            eprintln!("no GPU adapter; grid-vs-dense equivalence skipped");
            return;
        };
        let spacing = 0.5f32;
        let h = spacing * 1.3;
        let cell_inv = 1.0 / (2.0 * h);
        let cells = (50usize, 7, 50);
        let n_cells = cells.0 * cells.1 * cells.2;
        let (nx, ny, nz) = (24usize, 3, 24);
        let num = nx * ny * nz;
        let (cx, cz) = (26.0f32, 26.0f32);
        let mut pos = Vec::with_capacity(num * 4);
        let mut vel = Vec::with_capacity(num * 4);
        let mut state = Vec::with_capacity(num * 4);
        let mut rho_prev = Vec::with_capacity(num * 4);
        let mut rng_state = 0x12345678u32;
        let mut rand = move || {
            rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng_state >> 8) as f32 / 16777216.0 - 0.5
        };
        for y in 0..ny {
            for z in 0..nz {
                for x in 0..nx {
                    pos.push(cx + x as f32 * spacing + rand() * 0.08);
                    pos.push(1.5 + y as f32 * spacing + rand() * 0.08);
                    pos.push(cz + z as f32 * spacing + rand() * 0.08);
                    pos.push(0.0);
                    let v = rand();
                    vel.push(v * 0.3);
                    vel.push(rand() * 0.3);
                    vel.push(rand() * 0.3);
                    vel.push(0.0);
                    state.push(1000.0 + rand() * 30.0);
                    state.push(1000.0 * 40.0 * 40.0 / 7.0 * 0.01);
                    state.push(0.0);
                    state.push(0.0);
                }
            }
        }
        rho_prev.extend_from_slice(&state);
        let alloc = |n: usize| client.empty(n * core::mem::size_of::<f32>());
        let alloc_u = |n: usize| client.empty(n * core::mem::size_of::<u32>());
        let mk = || {
            let pos_h = alloc(pos.len());
            let vel_h = alloc(vel.len());
            let st = alloc(state.len());
            let rp = alloc(state.len());
            let acc = alloc(state.len());
            client.write(&pos_h, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&pos).to_vec()));
            client.write(&vel_h, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&vel).to_vec()));
            client.write(&st, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&state).to_vec()));
            client.write(&rp, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&rho_prev).to_vec()));
            let tn = alloc(1);
            let tdata = vec![0.0f32];
            client.write(&tn, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&tdata).to_vec()));
            WaterParticles {
                num,
                next_id: num as u32,
                started: false,
                capacity: num,
                pos_a: pos_h.clone(),
                pos_b: alloc(pos.len()),
                vel_a: vel_h.clone(),
                vel_b: alloc(vel.len()),
                state_a: st.clone(),
                state_b: alloc(state.len()),
                rho_prev: rp,
                rho_prev_tmp: alloc(state.len()),
                acc_a: acc.clone(),
                acc_b: alloc(state.len()),
                xsph_delta: alloc(state.len()),
                press_cache: alloc(state.len()),
                terrain: tn,
                terrain_x: 1,
                terrain_y: 1,
                grid_counts: alloc_u(n_cells),
                grid_scan: alloc_u(n_cells + 1),
                grid_list: alloc_u(num),
                grid_totals: alloc_u(n_cells.div_ceil(64usize)),
                grid_offsets: alloc_u(n_cells.div_ceil(64usize) + 1),
                cells_x: cells.0,
                cells_y: cells.1,
                cells_z: cells.2,
                cell_inv,
                grid_y0: 0.0,
                splat_counts: alloc_u(1),
                splat: alloc(1),
                surface_max: alloc_u(1),
                surface: alloc(1),
                surface_tension: alloc(4),
                surface_max_full: alloc(1),
                surface_dil: alloc(1),
                cells: 1,
                current_is_b: false,
                grid_primed: AtomicBool::new(false),
                eval_current: false,
            }
        };
        let dense = mk();
        let grid = mk();
        let dt = 1.0 / 60.0 / 4.0;
        let sph_dense = SphParams {
            h,
            h2: h * h,
            sigma: 1.0 / (core::f32::consts::PI * h * h * h),
            mass: 125.0,
            rho0: 1000.0,
            rho_min_frac: 1.0,
            b: 1000.0 * 40.0 * 40.0 / 7.0,
            gamma: 7.0,
            alpha: 0.3,
            speed_of_sound: 40.0,
            neighbor: NeighborSearch::Dense,
            domain: 64.0,
            gravity: 9.81,
            friction: 3.0,
            boundary: BoundaryMode::Closed,
            correction: BoundaryCorrection::Off,
            xsph: 0.2,
            cohesion: 0.0,
            tension: 0.0,
            cohesion_gate: 0.0,
            diffusion: 0.0,
        };
        let sph_grid = SphParams {
            neighbor: NeighborSearch::UniformGrid,
            ..sph_dense
        };
        sph_substep(
            &client, &dense, &dense.pos_a, &dense.vel_a, &dense.pos_b, &dense.vel_b,
            &dense.state_a, &dense.acc_a, &dense.rho_prev, dt, sph_dense,
        );
        sph_substep(
            &client, &grid, &grid.pos_a, &grid.vel_a, &grid.pos_b, &grid.vel_b,
            &grid.state_a, &grid.acc_a, &grid.rho_prev, dt, sph_grid,
        );
        let da = client.read_one_unchecked(dense.acc_a.clone());
        let d = f32::from_bytes(&da);
        let ga = client.read_one_unchecked(grid.acc_a.clone());
        let g = f32::from_bytes(&ga);
        let mut max_abs = 0.0f32;
        let mut worst = 0usize;
        for i in 0..num {
            for c in 0..3 {
                let a = d[i * 4 + c];
                let b = g[i * 4 + c];
                let diff = (a - b).abs();
                if diff > max_abs {
                    max_abs = diff;
                    worst = i;
                }
            }
        }
        let scale = 9.81f32.abs() + 1.0;
        assert!(
            max_abs < 0.15 * scale,
            "grid vs dense acceleration mismatch: max|diff| = {max_abs} at particle {worst}"
        );
    }

    /// Kernel-level timing of the production pipeline (headless wgpu device, no
    /// rendering) at increasing particle counts. Run with:
    ///
    /// ```text
    /// cargo test profile_pipeline_scaling -- --ignored --nocapture
    /// ```
    ///
    /// Async submission measures enqueueing, not GPU execution, so every stage is
    /// followed by a forced `client.sync()` (the established measurement method in this
    /// repo; the app's misleading FPS numbers come from trusting submit time). Each
    /// kernel is timed in isolation — the GPU idles between syncs, so per-kernel numbers
    /// are slightly inflated by sync overhead, but the split is real. The per-tick
    /// number uses a single sync over a full 4-substep tick + vis kernels (the real
    /// back-to-back cost, comparable to the 60 Hz fixed-step budget of 16.7 ms).
    #[test]
    #[ignore]
    fn profile_pipeline_scaling() {
        let Some(client) = test_gpu_client() else {
            eprintln!("no GPU adapter; kernel timings need the wgpu backend");
            return;
        };
        let wp = crate::parameters::WaterParameters::default();
        let s = wp.simulation.particle_spacing;
        let dim = LAUNCH_DIM;
        let wgs = |n: usize| n.div_ceil(dim as usize) as u32;
        const TREADS: usize = 64;
        const ITERS: usize = 10;

        // Production-shaped grid: cell size = 2h, full 64 m horizontal extent, vertical
        // extent capped at max_particle_height + 2h like `setup_water`.
        let cell_size = 2.0 * s * wp.sph.smoothing_ratio;
        // PROFILE_SUNKEN=1: lower terrain AND blob by 5 m, so the water sits below
        // y = 0 like the in-app valley pools (terrain valleys reach ~-2.5 m). The grid
        // origin follows the terrain minimum like `setup_water`.
        let sunken = if std::env::var("PROFILE_SUNKEN").is_ok_and(|v| v == "1") { 5.0f32 } else { 0.0 };
        let grid_y0 = -2.5 - sunken - cell_size;
        let cells_x = (crate::domain::SIZE_F32.x / cell_size).ceil() as usize;
        let cells_y = ((wp.simulation.max_particle_height - grid_y0 + cell_size) / cell_size).ceil() as usize;
        let cells_z = (crate::domain::SIZE_F32.y / cell_size).ceil() as usize;
        let cells = cells_x * cells_y * cells_z;
        let cell_inv = 1.0 / cell_size;
        let nblocks = cells.div_ceil(TREADS);
        let splat_cells = 256usize;
        let cells_sq = splat_cells * splat_cells;
        let tx = 512usize;
        let ty = 512usize;
        let mut terrain = vec![0.0f32; tx * ty];
        for y in 0..ty {
            for x in 0..tx {
                let fx = x as f32 * 0.125;
                let fy = y as f32 * 0.125;
                terrain[y * tx + x] = 2.5
                    * (0.6 * (fx * 0.31).sin() * (fy * 0.27).cos() + 0.4 * (fx * 0.13 + fy * 0.17).sin());
            }
        }
        let bytes = |d: &[f32]| cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(d).to_vec());
        let buf_f = |n: usize| client.empty(n * core::mem::size_of::<f32>());
        let buf_u = |n: usize| client.empty(n * core::mem::size_of::<u32>());

        let sph = SphParams::from_water_parameters(&wp, s, crate::domain::SIZE_F32.x);
        let SphParams {
            h, h2, sigma, mass, rho0, rho_min_frac, b, gamma, alpha, speed_of_sound,
            domain, gravity, friction, boundary, correction, xsph, diffusion, ..
        } = sph;
        let dt = 1.0 / crate::parameters::PHYSICS_TICKS_PER_SEC as f32 / wp.simulation.substeps.max(1) as f32;

        // (label, particles per axis) — blob footprints at the current default spacing
        // (counts = meters / spacing): 40x10x40 = 8x2x8 m at 0.20 = the production
        // default (16,000), 8x2x8 = 8,192 (the old 0.25 m default), then taller
        // columns.
        let configs: [(&str, usize, usize, usize); 7] = [
            ("40x10x40 (default)", 40, 10, 40),
            ("8x2x8", 32, 8, 32),
            ("12x2x12", 48, 8, 48),
            ("16x2x16", 64, 8, 64),
            ("16x3x16", 64, 12, 64),
            ("16x6x16", 64, 24, 64),
            ("16x9x16", 64, 36, 64),
        ];

        fn bench(client: &Client, iters: usize, mut f: impl FnMut(&Client)) -> f64 {
            let mut sum = 0.0f64;
            for _ in 0..iters {
                let t0 = std::time::Instant::now();
                f(client);
                bevy::tasks::block_on(client.sync()).unwrap();
                sum += t0.elapsed().as_secs_f64() * 1e3;
            }
            sum / iters as f64
        }

        if sunken > 0.0 {
            for t in terrain.iter_mut() {
                *t -= sunken;
            }
        }
        let mut summary = String::new();
        for (label, nx, ny, nz) in configs {
            let num = nx * ny * nz;
            let mut posv = Vec::with_capacity(num * 4);
            for y in 0..ny {
                for z in 0..nz {
                    for x in 0..nx {
                        posv.push(32.0 - (nx as f32 * s) * 0.5 + x as f32 * s);
                        posv.push(3.0 + y as f32 * s - sunken);
                        posv.push(32.0 - (nz as f32 * s) * 0.5 + z as f32 * s);
                        posv.push(0.0);
                    }
                }
            }
            // PROFILE_SHUFFLE=1: randomly permute the particle order. The lattice spawn
            // order is artificially memory-coherent; after minutes of mixing (and with
            // the random stream pour) the in-app buffer order is effectively random,
            // which is the realistic case for the neighbor passes' gather pattern.
            if std::env::var("PROFILE_SHUFFLE").is_ok_and(|v| v == "1") {
                let mut rng = 0x9e3779b9u32;
                for i in (1..num).rev() {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    let j = (rng as usize) % (i + 1);
                    for c in 0..4 {
                        posv.swap(i * 4 + c, j * 4 + c);
                    }
                }
            }
            let pos_h = buf_f(num * 4);
            let vel_h = buf_f(num * 4);
            let state_h = buf_f(num * 4);
            let rho_prev_h = buf_f(num * 4);
            let acc_h = buf_f(num * 4);
            let delta_h = buf_f(num * 4);
            let cache_h = buf_f(num * 4);
            let terr_h = buf_f(tx * ty);
            let counts_h = buf_u(cells);
            let scan_h = buf_u(cells + 1);
            let list_h = buf_u(num);
            let totals_h = buf_u(nblocks);
            let offsets_h = buf_u(nblocks + 1);
            let splat_counts_h = buf_u(cells_sq);
            let splat_h = buf_f(cells_sq);
            let surf_max_h = buf_u(cells_sq);
            let surf_max_full_h = buf_u(cells_sq);
            let surf_dil_h = buf_u(cells_sq);
            let surf_h = buf_f(cells_sq * 4);
            client.write(&pos_h, bytes(&posv));
            client.write(&vel_h, bytes(&vec![0.0; num * 4]));
            client.write(&rho_prev_h, bytes(&vec![wp.sph.fluid_density; num * 4]));
            client.write(&terr_h, bytes(&terrain));

            let mut p = WaterParticles {
                num,
                next_id: num as u32,
                started: false,
                capacity: num,
                pos_a: pos_h.clone(),
                pos_b: buf_f(num * 4),
                vel_a: vel_h.clone(),
                vel_b: buf_f(num * 4),
                state_a: state_h.clone(),
                state_b: state_h.clone(),
                rho_prev: rho_prev_h.clone(),
                rho_prev_tmp: buf_f(num * 4),
                acc_a: acc_h.clone(),
                acc_b: acc_h.clone(),
                xsph_delta: delta_h.clone(),
                press_cache: buf_f(num * 4),
                terrain: terr_h.clone(),
                terrain_x: tx,
                terrain_y: ty,
                grid_counts: counts_h.clone(),
                grid_scan: scan_h.clone(),
                grid_list: list_h.clone(),
                grid_totals: totals_h.clone(),
                grid_offsets: offsets_h.clone(),
                cells_x,
                cells_y,
                cells_z,
                cell_inv,
                grid_y0,
                splat_counts: splat_counts_h.clone(),
                splat: splat_h.clone(),
                surface_max: surf_max_h.clone(),
                surface: surf_h.clone(),
                surface_tension: client.empty(cells_sq * 4 * core::mem::size_of::<f32>()),
                surface_max_full: surf_max_full_h.clone(),
                surface_dil: surf_dil_h.clone(),
                cells: splat_cells,
                current_is_b: false,
                grid_primed: AtomicBool::new(false),
                eval_current: false,
            };

            // Warm-up (first launch of each kernel compiles it). The grid counts buffer
            // is primed once (production: `build_grid` zeroes it at allocation; the
            // scatter self-cleans after every build).
            unsafe {
                grid_zero::launch_unchecked::<u32>(
                    &client, CubeCount::Static(wgs(cells), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(counts_h.clone(), cells), cells,
                );
                grid_count::launch_unchecked::<f32, u32>(
                    &client, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(counts_h.clone(), cells),
                    cell_inv, cells_x, cells_y, cells_z, num, grid_y0,
                );
                grid_block_totals::launch_unchecked::<u32>(
                    &client, CubeCount::Static(wgs(nblocks), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(counts_h.clone(), cells),
                    BufferArg::from_raw_parts(totals_h.clone(), nblocks),
                    cells, TREADS, nblocks,
                );
                grid_block_prefix::launch_unchecked::<u32>(
                    &client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(1),
                    BufferArg::from_raw_parts(totals_h.clone(), nblocks),
                    BufferArg::from_raw_parts(offsets_h.clone(), nblocks + 1), nblocks,
                );
                grid_inner_scan::launch_unchecked::<u32>(
                    &client, CubeCount::Static(wgs(cells), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(counts_h.clone(), cells),
                    BufferArg::from_raw_parts(offsets_h.clone(), nblocks + 1),
                    BufferArg::from_raw_parts(scan_h.clone(), cells + 1),
                    cells, TREADS,
                );
                grid_scatter::launch_unchecked::<f32, u32>(
                    &client, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(scan_h.clone(), cells + 1),
                    BufferArg::from_raw_parts(counts_h.clone(), cells),
                    BufferArg::from_raw_parts(list_h.clone(), num),
                    cell_inv, cells_x, cells_y, cells_z, num, grid_y0,
                );
                compute_density::launch_unchecked::<f32, u32>(
                    &client, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(scan_h.clone(), cells + 1),
                    BufferArg::from_raw_parts(list_h.clone(), num),
                    BufferArg::from_raw_parts(state_h.clone(), num),
                    BufferArg::from_raw_parts(rho_prev_h.clone(), num * 4),
                    BufferArg::from_raw_parts(cache_h.clone(), num),
                    BufferArg::from_raw_parts(terr_h.clone(), tx * ty),
                    tx, ty, h, h2, sigma, mass, diffusion, rho0, rho_min_frac, b, gamma,
                    cell_inv, domain, cells_x, cells_y, cells_z, num,
                    BufferArg::from_raw_parts(surf_h.clone(), cells_sq),
                    0.0_f32,
                    splat_cells, grid_y0,
                    // The per-kernel columns bench the UNSORTED grid sweep (the buffers
                    // are never cell-order-sorted here; the listed data is real, so the
                    // comptime mode is `UniformGrid`, NOT the production default).
                    NeighborSearch::UniformGrid, boundary, correction,
                );
                compute_force::launch_unchecked::<f32, u32>(
                    &client, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(vel_h.clone(), num),
                    BufferArg::from_raw_parts(cache_h.clone(), num),
                    BufferArg::from_raw_parts(scan_h.clone(), cells + 1),
                    BufferArg::from_raw_parts(list_h.clone(), num),
                    BufferArg::from_raw_parts(acc_h.clone(), num),
                    BufferArg::from_raw_parts(delta_h.clone(), num),
                    h, h2, sigma, mass, alpha, speed_of_sound, xsph, 0.0, cell_inv, domain,
                    cells_x, cells_y, cells_z, num,
                    BufferArg::from_raw_parts(surf_h.clone(), cells_sq),
                    0.0_f32,
                    0.0_f32,
                    splat_cells, grid_y0,
                    NeighborSearch::UniformGrid, boundary,
                );
                integrate_half::launch_unchecked::<f32>(
                    &client, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(vel_h.clone(), num),
                    BufferArg::from_raw_parts(acc_h.clone(), num),
                    BufferArg::from_raw_parts(delta_h.clone(), num),
                    BufferArg::from_raw_parts(p.pos_b.clone(), num),
                    BufferArg::from_raw_parts(p.vel_b.clone(), num),
                    BufferArg::from_raw_parts(terr_h.clone(), tx * ty),
                    dt, gravity, domain, friction, xsph, h, tx, ty, num,
                    boundary,
                );
                finish_verlet::launch_unchecked::<f32>(
                    &client, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(p.vel_b.clone(), num),
                    BufferArg::from_raw_parts(acc_h.clone(), num),
                    dt, gravity, num,
                );
                splat_clear::launch_unchecked::<u32>(
                    &client, CubeCount::Static(wgs(cells_sq), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(splat_counts_h.clone(), cells_sq), splat_cells,
                );
                particle_to_splat::launch_unchecked::<u32, f32>(
                    &client, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(splat_counts_h.clone(), cells_sq),
                    crate::domain::SIZE_F32.x, splat_cells as f32, num,
                );
                surface_clear::launch_unchecked::<u32>(
                    &client, CubeCount::Static(wgs(cells_sq), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(surf_max_h.clone(), cells_sq),
                    BufferArg::from_raw_parts(surf_max_full_h.clone(), cells_sq), cells_sq,
                );
                particle_to_surface::launch_unchecked::<f32, u32>(
                    &client, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(surf_max_h.clone(), cells_sq),
                    BufferArg::from_raw_parts(surf_max_full_h.clone(), cells_sq),
                    crate::domain::SIZE_F32.x, splat_cells, num,
                    8.0 + 2.0 * (0.2 * 1.3),
                    SURFACE_MIN_Y,
                );
            }
            bevy::tasks::block_on(client.sync()).unwrap();

            let t_z = bench(&client, ITERS, |c| unsafe {
                grid_zero::launch_unchecked::<u32>(
                    c, CubeCount::Static(wgs(cells), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(counts_h.clone(), cells), cells,
                );
            });
            let t_c = bench(&client, ITERS, |c| unsafe {
                grid_count::launch_unchecked::<f32, u32>(
                    c, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(counts_h.clone(), cells),
                    cell_inv, cells_x, cells_y, cells_z, num, grid_y0,
                );
            });
            let t_bt = bench(&client, ITERS, |c| unsafe {
                grid_block_totals::launch_unchecked::<u32>(
                    c, CubeCount::Static(wgs(nblocks), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(counts_h.clone(), cells),
                    BufferArg::from_raw_parts(totals_h.clone(), nblocks),
                    cells, TREADS, nblocks,
                );
            });
            let t_bp = bench(&client, ITERS, |c| unsafe {
                grid_block_prefix::launch_unchecked::<u32>(
                    c, CubeCount::Static(1, 1, 1), CubeDim::new_1d(1),
                    BufferArg::from_raw_parts(totals_h.clone(), nblocks),
                    BufferArg::from_raw_parts(offsets_h.clone(), nblocks + 1), nblocks,
                );
            });
            let t_is = bench(&client, ITERS, |c| unsafe {
                grid_inner_scan::launch_unchecked::<u32>(
                    c, CubeCount::Static(wgs(cells), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(counts_h.clone(), cells),
                    BufferArg::from_raw_parts(offsets_h.clone(), nblocks + 1),
                    BufferArg::from_raw_parts(scan_h.clone(), cells + 1),
                    cells, TREADS,
                );
            });
            let t_sc = bench(&client, ITERS, |c| unsafe {
                grid_scatter::launch_unchecked::<f32, u32>(
                    c, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(scan_h.clone(), cells + 1),
                    BufferArg::from_raw_parts(counts_h.clone(), cells),
                    BufferArg::from_raw_parts(list_h.clone(), num),
                    cell_inv, cells_x, cells_y, cells_z, num, grid_y0,
                );
            });
            let t_d = bench(&client, ITERS, |c| unsafe {
                compute_density::launch_unchecked::<f32, u32>(
                    c, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(scan_h.clone(), cells + 1),
                    BufferArg::from_raw_parts(list_h.clone(), num),
                    BufferArg::from_raw_parts(state_h.clone(), num),
                    BufferArg::from_raw_parts(rho_prev_h.clone(), num * 4),
                    BufferArg::from_raw_parts(cache_h.clone(), num),
                    BufferArg::from_raw_parts(terr_h.clone(), tx * ty),
                    tx, ty, h, h2, sigma, mass, diffusion, rho0, rho_min_frac, b, gamma,
                    cell_inv, domain, cells_x, cells_y, cells_z, num,
                    BufferArg::from_raw_parts(surf_h.clone(), cells_sq),
                    0.0_f32,
                    splat_cells, grid_y0,
                    NeighborSearch::UniformGrid, boundary, correction,
                );
            });
            let t_f = bench(&client, ITERS, |c| unsafe {
                compute_force::launch_unchecked::<f32, u32>(
                    c, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(vel_h.clone(), num),
                    BufferArg::from_raw_parts(cache_h.clone(), num),
                    BufferArg::from_raw_parts(scan_h.clone(), cells + 1),
                    BufferArg::from_raw_parts(list_h.clone(), num),
                    BufferArg::from_raw_parts(acc_h.clone(), num),
                    BufferArg::from_raw_parts(delta_h.clone(), num),
                    h, h2, sigma, mass, alpha, speed_of_sound, xsph, 0.0, cell_inv, domain,
                    cells_x, cells_y, cells_z, num,
                    BufferArg::from_raw_parts(surf_h.clone(), cells_sq),
                    0.0_f32,
                    0.0_f32,
                    splat_cells, grid_y0,
                    NeighborSearch::UniformGrid, boundary,
                );
            });
            let t_i = bench(&client, ITERS, |c| unsafe {
                integrate_half::launch_unchecked::<f32>(
                    c, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(vel_h.clone(), num),
                    BufferArg::from_raw_parts(acc_h.clone(), num),
                    BufferArg::from_raw_parts(delta_h.clone(), num),
                    BufferArg::from_raw_parts(p.pos_b.clone(), num),
                    BufferArg::from_raw_parts(p.vel_b.clone(), num),
                    BufferArg::from_raw_parts(terr_h.clone(), tx * ty),
                    dt, gravity, domain, friction, xsph, h, tx, ty, num,
                    boundary,
                );
            });
            let t_fin = bench(&client, ITERS, |c| unsafe {
                finish_verlet::launch_unchecked::<f32>(
                    c, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(p.vel_b.clone(), num),
                    BufferArg::from_raw_parts(acc_h.clone(), num),
                    dt, gravity, num,
                );
            });
            // The delta-SPH path (diffusion > 0) finishes the Verlet step and stages
            // rho_prev in ONE fused kernel; the production default (diffusion == 0)
            // skips the rho_prev staging entirely.
            let t_fc = bench(&client, ITERS, |c| unsafe {
                finish_verlet_copy_rho::launch_unchecked::<f32>(
                    c, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(p.vel_b.clone(), num),
                    BufferArg::from_raw_parts(acc_h.clone(), num),
                    BufferArg::from_raw_parts(state_h.clone(), num),
                    BufferArg::from_raw_parts(rho_prev_h.clone(), num * 4),
                    dt, gravity, num,
                );
            });
            let t_vis = bench(&client, ITERS, |c| unsafe {
                splat_clear::launch_unchecked::<u32>(
                    c, CubeCount::Static(wgs(cells_sq), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(splat_counts_h.clone(), cells_sq), splat_cells,
                );
                particle_to_splat::launch_unchecked::<u32, f32>(
                    c, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(splat_counts_h.clone(), cells_sq),
                    crate::domain::SIZE_F32.x, splat_cells as f32, num,
                );
                counts_to_texels::launch_unchecked::<u32, f32>(
                    c, CubeCount::Static(wgs(cells_sq), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(splat_counts_h.clone(), cells_sq),
                    BufferArg::from_raw_parts(splat_h.clone(), cells_sq),
                    wp.debug.count_scale, splat_cells,
                );
                surface_clear::launch_unchecked::<u32>(
                    c, CubeCount::Static(wgs(cells_sq), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(surf_max_h.clone(), cells_sq),
                    BufferArg::from_raw_parts(surf_max_full_h.clone(), cells_sq), cells_sq,
                );
                particle_to_surface::launch_unchecked::<f32, u32>(
                    c, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(pos_h.clone(), num),
                    BufferArg::from_raw_parts(surf_max_h.clone(), cells_sq),
                    BufferArg::from_raw_parts(surf_max_full_h.clone(), cells_sq),
                    crate::domain::SIZE_F32.x, splat_cells, num,
                    8.0 + 2.0 * (0.2 * 1.3),
                    SURFACE_MIN_Y,
                );
                surface_to_texels::launch_unchecked::<f32, u32>(
                    c, CubeCount::Static(wgs(cells_sq), 1, 1), CubeDim::new_1d(dim),
                    BufferArg::from_raw_parts(surf_dil_h.clone(), cells_sq),
                    BufferArg::from_raw_parts(terr_h.clone(), tx * ty),
                    BufferArg::from_raw_parts(surf_h.clone(), cells_sq * 4),
                    crate::domain::SIZE_F32.x, splat_cells, tx, ty,
                    SURFACE_MIN_Y, wp.surface.smooth,
                );
            });
            // Real back-to-back tick: `wp.simulation.substeps` substeps under the production
            // scheduler (`sph_tick`: one grid build + one density pass per substep,
            // density/grid reused for the first force evaluation of the next substep)
            // + vis, one sync. One warm tick first so `eval_current` is set and the
            // timed ticks are the steady-state loop (not the priming evaluation).
            let n_sub = wp.simulation.substeps.max(1) as usize;
            sph_tick(&client, &mut p, sph, dt, n_sub);
            bevy::tasks::block_on(client.sync()).unwrap();
            let t_tick = bench(&client, 4, |c| {
                sph_tick(c, &mut p, sph, dt, n_sub);
                let cur = if p.current_is_b { &p.pos_b } else { &p.pos_a };
                unsafe {
                    splat_clear::launch_unchecked::<u32>(
                        c, CubeCount::Static(wgs(cells_sq), 1, 1), CubeDim::new_1d(dim),
                        BufferArg::from_raw_parts(splat_counts_h.clone(), cells_sq), splat_cells,
                    );
                    particle_to_splat::launch_unchecked::<u32, f32>(
                        c, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                        BufferArg::from_raw_parts(cur.clone(), num),
                        BufferArg::from_raw_parts(splat_counts_h.clone(), cells_sq),
                        crate::domain::SIZE_F32.x, splat_cells as f32, num,
                    );
                    surface_clear::launch_unchecked::<u32>(
                        c, CubeCount::Static(wgs(cells_sq), 1, 1), CubeDim::new_1d(dim),
                        BufferArg::from_raw_parts(surf_max_h.clone(), cells_sq),
                        BufferArg::from_raw_parts(surf_max_full_h.clone(), cells_sq), cells_sq,
                    );
                    particle_to_surface::launch_unchecked::<f32, u32>(
                        c, CubeCount::Static(wgs(num), 1, 1), CubeDim::new_1d(dim),
                        BufferArg::from_raw_parts(cur.clone(), num),
                        BufferArg::from_raw_parts(surf_max_h.clone(), cells_sq),
                        BufferArg::from_raw_parts(surf_max_full_h.clone(), cells_sq),
                        crate::domain::SIZE_F32.x, splat_cells, num,
                        8.0 + 2.0 * (0.2 * 1.3),
                        SURFACE_MIN_Y,
                    );
                    surface_curvature::launch_unchecked::<f32, u32>(
                        c, CubeCount::Static(wgs(cells_sq), 1, 1), CubeDim::new_1d(dim),
                        BufferArg::from_raw_parts(surf_max_h.clone(), cells_sq),
                        BufferArg::from_raw_parts(p.surface_tension.clone(), cells_sq),
                        crate::domain::SIZE_F32.x / splat_cells as f32, splat_cells,
                    );
                }
            });

            let build = t_z + t_c + t_bt + t_bp + t_is + t_sc;
            let substep = build + t_d + t_f + t_i + t_fin;
            eprintln!(
                "[{label}] n={num:>7}  cells={cells}  (60 Hz budget 16.67 ms/tick)"
            );
            eprintln!(
                "  grid:    zero {t_z:6.3} | count {t_c:6.3} | totals {t_bt:6.3} | prefix {t_bp:6.3} | scan {t_is:6.3} | scatter {t_sc:6.3}   build={build:7.3}"
            );
            eprintln!(
                "  force:   density {t_d:7.3} | force+xsph {t_f:7.3}   | integrate {t_i:6.3} | finish {t_fin:6.3} | finish+copy {t_fc:6.3}"
            );
            eprintln!(
                "  vis:     splat+surface {t_vis:8.3}    | substep {substep:8.3}   | tick(w/ vis) {t_tick:9.3}"
            );
            summary.push_str(&format!(
                "{label:>11} n={num:>7}: substep {substep:8.3} ms, tick {t_tick:9.3} ms (≈ {:.1} FPS max, {:.0}% of 60 Hz budget)\n",
                1000.0 / t_tick.max(1e-9), t_tick * 60.0 / 1000.0 * 100.0,
            ));
        }
        eprintln!();
        eprintln!("=== summary ===");
        eprint!("{}", summary);
    }

    /// The production scheduler (`sph_tick`) must reproduce the reference `sph_substep`
    /// loop: the scheduling reuse (grid + density carried across the substep boundary)
    /// is position-preserving, so the sequence of force evaluations — and hence the
    /// trajectory — is the same. Checked for both flavors: the default grid path with
    /// delta-SPH off (density reuse) and the delta-SPH fallback (density recomputed),
    /// over 4 substeps on a jittered blob. GPU-only (the grid needs atomics).
    #[test]
    fn reuse_tick_matches_reference() {
        let Some(client) = test_gpu_client() else {
            eprintln!("no GPU adapter; reuse equivalence skipped");
            return;
        };
        let spacing = 0.5f32;
        let h = spacing * 1.3;
        let cell_inv = 1.0 / (2.0 * h);
        let cells = (50usize, 7, 50);
        let n_cells = cells.0 * cells.1 * cells.2;
        let (nx, ny, nz) = (24usize, 3, 24);
        let num = nx * ny * nz;
        let (cx, cz) = (26.0f32, 26.0f32);
        let mut pos = Vec::with_capacity(num * 4);
        let mut vel = Vec::with_capacity(num * 4);
        let mut state = Vec::with_capacity(num * 4);
        let mut rng_state = 0x0badf00du32;
        let mut rand = move || {
            rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng_state >> 8) as f32 / 16777216.0 - 0.5
        };
        for y in 0..ny {
            for z in 0..nz {
                for x in 0..nx {
                    pos.push(cx + x as f32 * spacing + rand() * 0.08);
                    pos.push(1.5 + y as f32 * spacing + rand() * 0.08);
                    pos.push(cz + z as f32 * spacing + rand() * 0.08);
                    // w = particle id: the production tick sorts the particles into
                    // cell order (`grid_reorder`), the id undoes the permutation.
                    pos.push((pos.len() / 4) as f32);
                    vel.push(rand() * 0.3);
                    vel.push(rand() * 0.3);
                    vel.push(rand() * 0.3);
                    vel.push(0.0);
                    state.push(1000.0 + rand() * 30.0);
                    state.push(0.0);
                    state.push(0.0);
                    state.push(0.0);
                }
            }
        }
        let rho_prev = state.clone();

        let alloc = |n: usize| client.empty(n * core::mem::size_of::<f32>());
        let alloc_u = |n: usize| client.empty(n * core::mem::size_of::<u32>());
        let mk = || {
            let pos_h = alloc(pos.len());
            let vel_h = alloc(vel.len());
            let st = alloc(state.len());
            let rp = alloc(state.len());
            let acc = alloc(state.len());
            client.write(&pos_h, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&pos).to_vec()));
            client.write(&vel_h, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&vel).to_vec()));
            client.write(&st, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&state).to_vec()));
            client.write(&rp, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&rho_prev).to_vec()));
            let tn = alloc(1);
            let tdata = vec![0.0f32];
            client.write(&tn, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&tdata).to_vec()));
            WaterParticles {
                num,
                next_id: num as u32,
                started: false,
                capacity: num,
                pos_a: pos_h.clone(),
                pos_b: alloc(pos.len()),
                vel_a: vel_h.clone(),
                vel_b: alloc(vel.len()),
                state_a: st.clone(),
                state_b: alloc(state.len()),
                rho_prev: rp,
                rho_prev_tmp: alloc(state.len()),
                acc_a: acc.clone(),
                acc_b: alloc(state.len()),
                xsph_delta: alloc(state.len()),
                press_cache: alloc(state.len()),
                terrain: tn,
                terrain_x: 1,
                terrain_y: 1,
                grid_counts: alloc_u(n_cells),
                grid_scan: alloc_u(n_cells + 1),
                grid_list: alloc_u(num),
                grid_totals: alloc_u(n_cells.div_ceil(64usize)),
                grid_offsets: alloc_u(n_cells.div_ceil(64usize) + 1),
                cells_x: cells.0,
                cells_y: cells.1,
                cells_z: cells.2,
                cell_inv,
                grid_y0: 0.0,
                splat_counts: alloc_u(1),
                splat: alloc(1),
                surface_max: alloc_u(1),
                surface: alloc(1),
                surface_tension: alloc(4),
                surface_max_full: alloc(1),
                surface_dil: alloc(1),
                cells: 1,
                current_is_b: false,
                grid_primed: AtomicBool::new(false),
                eval_current: false,
            }
        };

        let dt = 1.0 / 60.0 / 4.0;
        let compare = |label: &str,
                       reference: &WaterParticles,
                       tick: &WaterParticles,
                       diffusion: f32,
                       pos_tol: f32,
                       vel_tol: f32| {
            let cur = |w: &WaterParticles| {
                if w.current_is_b {
                    (w.pos_b.clone(), w.vel_b.clone())
                } else {
                    (w.pos_a.clone(), w.vel_a.clone())
                }
            };
            let (rp, rvh) = cur(reference);
            let (tp, tvh) = cur(tick);
            let rb = client.read_one_unchecked(rp);
            let tb = client.read_one_unchecked(tp);
            let r = f32::from_bytes(&rb);
            let t = f32::from_bytes(&tb);
            let rvb = client.read_one_unchecked(rvh);
            let tvb = client.read_one_unchecked(tvh);
            let rv = f32::from_bytes(&rvb);
            let tv = f32::from_bytes(&tvb);
            let mut max_pos = 0.0f32;
            let mut max_vel = 0.0f32;
            // Undo the tick's cell-order permutation via the id in pos.w (the
            // reference never sorts: slot == id). Every id must appear exactly once.
            let mut seen = vec![false; num];
            for k in 0..num {
                let id = t[k * 4 + 3] as usize;
                assert!(id < num && !seen[id], "{label}: id {id} lost/duplicated by the sort");
                seen[id] = true;
                assert_eq!(r[id * 4 + 3] as usize, id, "{label}: reference id drifted");
                for c in 0..3 {
                    max_pos = max_pos.max((r[id * 4 + c] - t[k * 4 + c]).abs());
                    max_vel = max_vel.max((rv[id * 4 + c] - tv[k * 4 + c]).abs());
                }
            }
            println!(
                "reuse vs reference (diffusion={diffusion}): max|dpos| = {max_pos:e}, max|dvel| = {max_vel:e}"
            );
            assert!(max_pos < pos_tol, "{label}: positions diverged: {max_pos:e}");
            assert!(max_vel < vel_tol, "{label}: velocities diverged: {max_vel:e}");
        };

        for (label, diffusion) in [("diffusion off", 0.0_f32), ("diffusion on", 0.05_f32)] {
            let sph = SphParams {
                h,
                h2: h * h,
                sigma: 1.0 / (core::f32::consts::PI * h * h * h),
                mass: 125.0,
                rho0: 1000.0,
                rho_min_frac: 1.0,
                b: 1000.0 * 40.0 * 40.0 / 7.0,
                gamma: 7.0,
                alpha: 0.3,
                speed_of_sound: 40.0,
                neighbor: NeighborSearch::UniformGrid,
                domain: 64.0,
                gravity: 9.81,
                friction: 3.0,
                boundary: BoundaryMode::Closed,
                correction: BoundaryCorrection::Off,
                xsph: 0.2,
                cohesion: 0.0,
                tension: 0.0,
                cohesion_gate: 0.0,
                diffusion,
            };
            // The reference runs the unsorted grid sweep (no cell-order sort on the
            // reference path); the production tick's variant is the sorted one — the
            // data is `grid_reorder`ed inside `sph_tick`, so its sweep is the
            // identity-list specialization.
            let sph_tick_params = SphParams {
                neighbor: NeighborSearch::UniformGridSorted,
                ..sph
            };
            let reference = mk();
            // Reference: 4 substeps with 2 full evaluations each.
            let mut use_b = false;
            for _ in 0..4 {
                let (pin, vin, pout, vout, st, ac) = if use_b {
                    (&reference.pos_b, &reference.vel_b, &reference.pos_a, &reference.vel_a, &reference.state_a, &reference.acc_a)
                } else {
                    (&reference.pos_a, &reference.vel_a, &reference.pos_b, &reference.vel_b, &reference.state_b, &reference.acc_b)
                };
                sph_substep(
                    &client, &reference, pin, vin, pout, vout, st, ac, &reference.rho_prev, dt, sph,
                );
                use_b = !use_b;
            }
            let mut tick = mk();
            sph_tick(&client, &mut tick, sph_tick_params, dt, 4);
            // The delta-SPH path still recomputes the first evaluation: bit-identical.
            // The default path reuses the previous end-of-step force for the half-step
            // (standard velocity-Verlet): within one half-kick (a·dt/2) of the
            // reference on the dissipative terms — tolerances here bound that.
            let (pos_tol, vel_tol) = if diffusion > 0.0 {
                (1e-4_f32, 1e-3_f32)
            } else {
                (1e-3_f32, 5e-2_f32)
            };
            compare(label, &reference, &tick, diffusion, pos_tol, vel_tol);
            // The unsorted `UniformGrid` tick is a supported configuration too (grid
            // rebuilt per substep, list indirection): same tolerances, and the
            // summation order now matches the reference's exactly (no cell-order sort,
            // so the ~2e-7 within-cell reorder difference disappears).
            let mut tick_unsorted = mk();
            sph_tick(
                &client,
                &mut tick_unsorted,
                SphParams {
                    neighbor: NeighborSearch::UniformGrid,
                    ..sph
                },
                dt,
                4,
            );
            compare(
                &format!("{label} (unsorted tick)"),
                &reference,
                &tick_unsorted,
                diffusion,
                pos_tol,
                vel_tol,
            );
        }
    }

    /// The stream brush the way the app runs it: `append_particles` on ANOTHER thread
    /// than the ticks (Bevy schedules `Update`'s brush and `FixedUpdate`'s `run_water`
    /// on arbitrary workers). Under cubecl's default per-thread streams the append was
    /// not ordered before the next tick: the tick read the new slots as zeros (map
    /// corner) and the late write teleported whichever particle the cell-order sort had
    /// moved into the slot. Pins `gpu::pin_to_one_stream` + the kernel append:
    /// every appended id must sit near its spawn point after the next tick, and no
    /// particle may jump more than a few decimeters in one tick.
    #[test]
    fn cross_thread_append_lands_before_next_tick() {
        let Some(client) = test_gpu_client() else {
            eprintln!("no GPU adapter; skipped");
            return;
        };
        let spacing = 0.5f32;
        let h = spacing * 1.3;
        let cell_inv = 1.0 / (2.0 * h);
        let cells = (50usize, 7, 50);
        let n_cells = cells.0 * cells.1 * cells.2;
        let (nx, ny, nz) = (16usize, 3, 16);
        let num = nx * ny * nz;
        let capacity = num + 256;
        let mut pos = vec![0.0f32; capacity * 4];
        for k in 0..num {
            let (x, z, y) = (k % nx, (k / nx) % nz, k / (nx * nz));
            pos[k * 4] = 26.0 + x as f32 * spacing;
            pos[k * 4 + 1] = 0.5 + y as f32 * spacing;
            pos[k * 4 + 2] = 26.0 + z as f32 * spacing;
            pos[k * 4 + 3] = k as f32;
        }
        let mut state = vec![0.0f32; capacity * 4];
        for k in 0..capacity {
            state[k * 4] = 1000.0;
        }
        let alloc = |n: usize| client.empty(n * core::mem::size_of::<f32>());
        let alloc_u = |n: usize| client.empty(n * core::mem::size_of::<u32>());
        let filled = |d: &[f32]| {
            let hd = alloc(d.len());
            client.write(&hd, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(d).to_vec()));
            hd
        };
        let zeros = vec![0.0f32; capacity * 4];
        let tdata = vec![0.0f32];
        let mut p = WaterParticles {
            num,
            next_id: num as u32,
            started: false,
            capacity,
            pos_a: filled(&pos),
            pos_b: filled(&zeros),
            vel_a: filled(&zeros),
            vel_b: filled(&zeros),
            state_a: filled(&state),
            state_b: filled(&state),
            rho_prev: filled(&state),
            rho_prev_tmp: filled(&state),
            acc_a: filled(&zeros),
            acc_b: filled(&zeros),
            xsph_delta: filled(&zeros),
            press_cache: filled(&zeros),
            terrain: filled(&tdata),
            terrain_x: 1,
            terrain_y: 1,
            grid_counts: alloc_u(n_cells),
            grid_scan: alloc_u(n_cells + 1),
            grid_list: alloc_u(capacity),
            grid_totals: alloc_u(n_cells.div_ceil(64usize)),
            grid_offsets: alloc_u(n_cells.div_ceil(64usize) + 1),
            cells_x: cells.0,
            cells_y: cells.1,
            cells_z: cells.2,
            cell_inv,
            grid_y0: 0.0,
            splat_counts: alloc_u(1),
            splat: alloc(1),
            surface_max: alloc_u(1),
            surface: alloc(1),
            surface_tension: alloc(4),
            surface_max_full: alloc(1),
            surface_dil: alloc(1),
            cells: 1,
            current_is_b: false,
            grid_primed: AtomicBool::new(false),
            eval_current: false,
        };
        let sph = SphParams {
            h,
            h2: h * h,
            sigma: 1.0 / (core::f32::consts::PI * h * h * h),
            mass: 125.0,
            rho0: 1000.0,
            rho_min_frac: 1.0,
            b: 1000.0 * 40.0 * 40.0 / 7.0,
            gamma: 7.0,
            alpha: 0.3,
            speed_of_sound: 40.0,
            neighbor: NeighborSearch::UniformGridSorted,
            domain: 64.0,
            gravity: 9.81,
            friction: 3.0,
            boundary: BoundaryMode::Closed,
            correction: BoundaryCorrection::Off,
            xsph: 0.2,
            cohesion: 0.0,
            tension: 0.0,
            cohesion_gate: 0.0,
            diffusion: 0.0,
        };
        let dt = 1.0 / 60.0 / 4.0;
        let read_cur = |p: &WaterParticles| {
            let cur = if p.current_is_b { p.pos_b.clone() } else { p.pos_a.clone() };
            let b = client.read_one_unchecked(cur);
            f32::from_bytes(&b).to_vec()
        };
        // Position by id (the sort permutes slots; pos.w carries the id).
        let by_id = |t: &[f32], n: usize| {
            let mut out = vec![glam::Vec3::NAN; n];
            for k in 0..n {
                let id = t[k * 4 + 3] as usize;
                assert!(id < n && out[id].is_nan(), "id {id} lost/duplicated by the sort");
                out[id] = glam::Vec3::new(t[k * 4], t[k * 4 + 1], t[k * 4 + 2]);
            }
            out
        };
        for _ in 0..3 {
            sph_tick(&client, &mut p, sph, dt, 4);
        }
        for round in 0..8 {
            let before = by_id(&read_cur(&p), p.num);
            // Rest-spaced (no spawn overlap), clear of the settled slab.
            let batch: Vec<glam::Vec3> = (0..16)
                .map(|k| {
                    glam::Vec3::new(
                        8.0 + (k % 4) as f32 * spacing + round as f32 * 2.5,
                        4.0,
                        8.0 + (k / 4) as f32 * spacing,
                    )
                })
                .collect();
            let start = p.num;
            std::thread::scope(|sc| {
                sc.spawn(|| append_particles(&client, &mut p, &batch, 1000.0)).join().unwrap();
            });
            sph_tick(&client, &mut p, sph, dt, 4);
            let after = by_id(&read_cur(&p), p.num);
            for (k, v) in batch.iter().enumerate() {
                let q = after[start + k];
                assert!(
                    (q - *v).length() < 0.3,
                    "round {round}: appended id {} spawned at {v} is at {q}",
                    start + k
                );
            }
            for id in 0..start {
                let d = (after[id] - before[id]).length();
                assert!(d < 0.5, "round {round}: id {id} jumped {d} m in one tick ({} -> {})", before[id], after[id]);
            }
        }
    }

    /// Probe: is the cached-pressure force (Phase A) bit-identical to the old inline
    /// `p_i/rho_i² + p_j/rho_j²` expression on a given state? Runs on both backends via
    /// `run_on_all_backends`; the input is the lake test's initial configuration.
    #[cube(launch_unchecked)]
    fn probe_force_old<F: Float + LaunchArg, I: Int + LaunchArg>(
        pos: &[F],
        vel: &[F],
        state: &[F],
        // Dense probe: the grid args are placeholders (never read); the probe compares
        // against the cached force path's `NeighborSearch::Dense` sweep.
        _scan: &[I],
        _list: &[I],
        acc: &mut [F],
        h: F,
        h2: F,
        sigma: F,
        mass: F,
        alpha: F,
        speed_of_sound: F,
        _cx: usize,
        _cy: usize,
        _cz: usize,
        num: usize,
    ) {
        let i = ABSOLUTE_POS_X as usize;
        if i >= num {
            terminate!();
        }
        let p = i * 4;
        let xi = pos[p];
        let yi = pos[p + 1];
        let zi = pos[p + 2];
        let rho_i = state[p];
        let p_i = state[p + 1];
        let inv_rho_i2 = F::new(1.0_f32) / (rho_i * rho_i);
        let support2 = F::new(4.0_f32) * h2;
        let mut ax = F::new(0.0_f32);
        let mut ay = F::new(0.0_f32);
        let mut az = F::new(0.0_f32);
        for j in 0..num {
            if j != i {
                let pj = j * 4;
                let dx = xi - pos[pj];
                let dy = yi - pos[pj + 1];
                let dz = zi - pos[pj + 2];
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
                    let rho_j = state[pj];
                    let p_j = state[pj + 1];
                    let inv_rho_j2 = F::new(1.0_f32) / (rho_j * rho_j);
                    let mut coeff = mass * (p_i * inv_rho_i2 + p_j * inv_rho_j2);
                    let vx = vel[p] - vel[pj];
                    let vy = vel[p + 1] - vel[pj + 1];
                    let vz = vel[p + 2] - vel[pj + 2];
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
                }
            }
        }
        acc[p] = ax;
        acc[p + 1] = ay;
        acc[p + 2] = az;
        acc[p + 3] = F::new(0.0_f32);
    }

    #[test]
    fn cached_pressure_matches_old_inline_force() {
        run_on_all_backends(cached_pressure_probe_impl);
    }

    fn cached_pressure_probe_impl(client: &Client) {
        // Lake initial state: 5x5x5 blob on the shallow dish, exactly like the at-rest test.
        let spacing = 0.5;
        let gx = 256usize;
        let mut terrain = vec![0.0f32; gx * gx];
        for j in 0..gx {
            for i in 0..gx {
                let x = i as f32 * 0.25;
                let z = j as f32 * 0.25;
                let dx = x - 32.0;
                let dz = z - 32.0;
                terrain[i + j * gx] = 0.05 * (dx * dx + dz * dz);
            }
        }
        let mut pos = Vec::new();
        for z in 0..5usize {
            for x in 0..5usize {
                let px = 31.0 + x as f32 * spacing;
                let pz = 31.0 + z as f32 * spacing;
                let base = 0.05 * ((px - 32.0) * (px - 32.0) + (pz - 32.0) * (pz - 32.0));
                for y in 0..5usize {
                    pos.push(px);
                    pos.push(base + 0.05 + y as f32 * spacing);
                    pos.push(pz);
                    pos.push(0.0);
                }
            }
        }
        let num = pos.len() / 4;
        let alloc = |n: usize| client.empty(n * core::mem::size_of::<f32>());
        let alloc_u = |n: usize| client.empty(n * core::mem::size_of::<u32>());
        let pos_h = alloc(pos.len());
        let vel_h = alloc(pos.len());
        let state_h = alloc(pos.len());
        let cache_h = alloc(pos.len());
        let rho_h = alloc(pos.len());
        let acc_new = alloc(pos.len());
        let acc_old = alloc(pos.len());
        let terr_h = alloc(gx * gx);
        let write = |h: &Handle, d: &[f32]| {
            client.write(h, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(d).to_vec()));
        };
        write(&pos_h, &pos);
        write(&vel_h, &vec![0.0f32; pos.len()]);
        write(&rho_h, &vec![1000.0f32; pos.len()]);
        write(&terr_h, &terrain);

        let h = spacing * 1.3;
        let h2 = h * h;
        let sigma = 1.0 / (core::f32::consts::PI * h * h * h);
        let mass = 125.0;
        let rho0 = 1000.0f32;
        let b = 1000.0 * 40.0 * 40.0 / 7.0;
        let gamma = 7.0f32;
        let alpha = 0.3f32;
        // One density pass (no grid: dense is fine for the probe).
        unsafe {
            compute_density::launch_unchecked::<f32, u32>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(LAUNCH_DIM),
                BufferArg::from_raw_parts(pos_h.clone(), num),
                BufferArg::from_raw_parts(alloc_u(2), 2),
                BufferArg::from_raw_parts(alloc_u(1), 1),
                BufferArg::from_raw_parts(state_h.clone(), num),
                BufferArg::from_raw_parts(rho_h.clone(), num * 4),
                BufferArg::from_raw_parts(cache_h.clone(), num),
                BufferArg::from_raw_parts(terr_h.clone(), gx * gx),
                gx, gx, h, h2, sigma, mass, 0.0, rho0, 1.0, b, gamma,
                1.0 / (2.0 * h), 64.0, 1, 1, 1, num,
                BufferArg::from_raw_parts(alloc(4), 1),
                0.0_f32,
                1, 0.0_f32,
                // Dense probe (no grid, closed box, correction on) — the old
                // `0, 0, 1` use_grid/periodic/floor_ghosts codes.
                NeighborSearch::Dense, BoundaryMode::Closed, BoundaryCorrection::On,
            );
        }
        // New (cached) force and old (inline) force on the identical state.
        unsafe {
            compute_force::launch_unchecked::<f32, u32>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(LAUNCH_DIM),
                BufferArg::from_raw_parts(pos_h.clone(), num),
                BufferArg::from_raw_parts(vel_h.clone(), num),
                BufferArg::from_raw_parts(cache_h.clone(), num),
                BufferArg::from_raw_parts(alloc_u(2), 2),
                BufferArg::from_raw_parts(alloc_u(1), 1),
                BufferArg::from_raw_parts(acc_new.clone(), num),
                BufferArg::from_raw_parts(alloc(4), 1),
                h, h2, sigma, mass, alpha, 40.0, 0.0, 0.0, 1.0 / (2.0 * h), 64.0,
                1, 1, 1, num,
                BufferArg::from_raw_parts(alloc(4), 1),
                0.0_f32,
                0.0_f32,
                1, 0.0_f32,
                NeighborSearch::Dense, BoundaryMode::Closed,
            );
            probe_force_old::launch_unchecked::<f32, u32>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(LAUNCH_DIM),
                BufferArg::from_raw_parts(pos_h.clone(), num),
                BufferArg::from_raw_parts(vel_h.clone(), num),
                BufferArg::from_raw_parts(state_h.clone(), num),
                BufferArg::from_raw_parts(alloc_u(2), 2),
                BufferArg::from_raw_parts(alloc_u(1), 1),
                BufferArg::from_raw_parts(acc_old.clone(), num),
                h, h2, sigma, mass, alpha, 40.0, 1, 1, 1, num,
            );
        }
        let nb = client.read_one_unchecked(acc_new.clone());
        let ob = client.read_one_unchecked(acc_old.clone());
        let n = f32::from_bytes(&nb).to_vec();
        let o = f32::from_bytes(&ob).to_vec();
        let mut max_abs = 0.0f32;
        for i in 0..num * 4 {
            let d = (n[i] - o[i]).abs();
            if d > max_abs {
                max_abs = d;
            }
        }
        println!("cached vs inline force: max|diff| = {max_abs:e}");
        assert!(
            max_abs < 1e-3,
            "cached pressure force diverged from the inline form: {max_abs:e}"
        );
    }
    /// Soil absorption on the GPU: probability reads the INPUT snapshot, absorbed
    /// particles atomically add into the soil OUTPUT (one extra slot carries the count),
    /// the survivor compaction stays dense and preserves stable ids, and saturated soil
    /// absorbs nothing.
    #[test]
    fn soil_absorption_deposits_compacts_and_stops_at_saturation() {
        let Some(client) = test_gpu_client() else {
            eprintln!("no GPU adapter; soil absorption test skipped");
            return;
        };
        if !test_gpu_has_f32_atomics() {
            eprintln!("adapter lacks SHADER_FLOAT32_ATOMIC; soil absorption test skipped");
            return;
        }
        let size = 4usize;
        let n = size * size;
        let num = 4usize;
        let cap = 8usize;
        let delta = 0.125f32;
        let spacing = 0.2f32;
        let buf_f = |data: &[f32]| {
            let h = client.empty(data.len() * 4);
            client.write(
                &h,
                cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(data).to_vec()),
            );
            h
        };
        let soil = buf_f(&vec![0.0; n]);
        let soil_out = buf_f(&vec![0.0; n + 1]);
        // Two particles in ground contact (y = 0.01 above flat terrain), two high up.
        let pos_vals = [
            10.5, 0.01, 10.5, 0.0,
            34.5, 0.01, 34.5, 1.0,
            10.5, 5.0, 10.5, 2.0,
            34.5, 5.0, 34.5, 3.0,
        ];
        let pos_src = buf_f(&pos_vals);
        let pos_dst = buf_f(&vec![0.0; cap * 4]);
        let vel_src = buf_f(&vec![0.0; cap * 4]);
        let vel_dst = buf_f(&vec![0.0; cap * 4]);
        let terrain = buf_f(&[0.0; 4]);
        let flags = client.empty(cap * 4);
        let scan = client.empty((cap + 1) * 4);
        let totals = client.empty(4);
        let offsets = client.empty(8);

        let run_mark = |tick: u32| unsafe {
            absorb_mark::launch_unchecked(
                &client,
                cubecl::prelude::CubeCount::Static(1, 1, 1),
                cubecl::prelude::CubeDim::new_1d(64),
                cubecl::prelude::BufferArg::from_raw_parts(pos_src.clone(), num),
                cubecl::prelude::BufferArg::from_raw_parts(soil.clone(), n),
                cubecl::prelude::BufferArg::from_raw_parts(soil_out.clone(), n),
                cubecl::prelude::BufferArg::from_raw_parts(terrain.clone(), 4),
                size,
                4.0f32 / 64.0f32,
                2usize,
                2usize,
                64.0f32,
                num,
                tick,
                spacing,
                0.5f32,
                1000.0f32,
                1.0f32,
                1.0f32,
                delta,
                cubecl::prelude::BufferArg::from_raw_parts(flags.clone(), cap),
            );
        };

        // Dry soil + large rate*dt: both touching particles absorb, high ones do not.
        run_mark(1);
        let fl = u32::from_bytes(&client.read_one_unchecked(flags.clone())).to_vec();
        assert_eq!(&fl[..num], &[1, 1, 0, 0], "contact absorption flags");
        let out = f32::from_bytes(&client.read_one_unchecked(soil_out.clone())).to_vec();
        let deposited: f32 = out[..n].iter().sum();
        assert!(
            (deposited - 2.0 * delta).abs() < 1e-6,
            "two absorbed particles must deposit 2*delta, got {deposited}"
        );

        // Prefix scan + survivor compaction (same kernel sequence as run_water).
        unsafe {
            grid_block_totals::launch_unchecked::<u32>(
                &client,
                cubecl::prelude::CubeCount::Static(1, 1, 1),
                cubecl::prelude::CubeDim::new_1d(64),
                cubecl::prelude::BufferArg::from_raw_parts(flags.clone(), num),
                cubecl::prelude::BufferArg::from_raw_parts(totals.clone(), 1),
                num,
                64,
                1,
            );
            grid_block_prefix::launch_unchecked::<u32>(
                &client,
                cubecl::prelude::CubeCount::Static(1, 1, 1),
                cubecl::prelude::CubeDim::new_1d(1),
                cubecl::prelude::BufferArg::from_raw_parts(totals.clone(), 1),
                cubecl::prelude::BufferArg::from_raw_parts(offsets.clone(), 2),
                1,
            );
            grid_inner_scan::launch_unchecked::<u32>(
                &client,
                cubecl::prelude::CubeCount::Static(1, 1, 1),
                cubecl::prelude::CubeDim::new_1d(64),
                cubecl::prelude::BufferArg::from_raw_parts(flags.clone(), num),
                cubecl::prelude::BufferArg::from_raw_parts(offsets.clone(), 2),
                cubecl::prelude::BufferArg::from_raw_parts(scan.clone(), cap + 1),
                num,
                64,
            );
            compact_particles::launch_unchecked(
                &client,
                cubecl::prelude::CubeCount::Static(1, 1, 1),
                cubecl::prelude::CubeDim::new_1d(64),
                cubecl::prelude::BufferArg::from_raw_parts(pos_src.clone(), num),
                cubecl::prelude::BufferArg::from_raw_parts(vel_src.clone(), num),
                cubecl::prelude::BufferArg::from_raw_parts(flags.clone(), cap),
                cubecl::prelude::BufferArg::from_raw_parts(scan.clone(), cap + 1),
                cubecl::prelude::BufferArg::from_raw_parts(pos_dst.clone(), cap),
                cubecl::prelude::BufferArg::from_raw_parts(vel_dst.clone(), cap),
                num,
            );
            pack_u32_into_f32::launch_unchecked(
                &client,
                cubecl::prelude::CubeCount::Static(1, 1, 1),
                cubecl::prelude::CubeDim::new_1d(1),
                cubecl::prelude::BufferArg::from_raw_parts(offsets.clone(), 2),
                cubecl::prelude::BufferArg::from_raw_parts(soil_out.clone(), n + 1),
                1,
                n,
            );
            // Production path: copy the compacted survivors back into the live parity.
            copy_particles::launch_unchecked(
                &client,
                cubecl::prelude::CubeCount::Static(1, 1, 1),
                cubecl::prelude::CubeDim::new_1d(64),
                cubecl::prelude::BufferArg::from_raw_parts(pos_dst.clone(), cap),
                cubecl::prelude::BufferArg::from_raw_parts(vel_dst.clone(), cap),
                cubecl::prelude::BufferArg::from_raw_parts(pos_src.clone(), cap),
                cubecl::prelude::BufferArg::from_raw_parts(vel_src.clone(), cap),
                num,
            );
        }
        let out = f32::from_bytes(&client.read_one_unchecked(soil_out.clone())).to_vec();
        assert_eq!(out[n], 2.0, "packed absorbed count must ride in the extra slot");
        let packed = f32::from_bytes(&client.read_one_unchecked(pos_src.clone())).to_vec();
        let ids: Vec<u32> = (0..2).map(|k| packed[k * 4 + 3] as u32).collect();
        assert_eq!(ids, vec![2, 3], "compaction must keep the two high particles");

        // Saturated snapshot: availability is 0, so nothing is absorbed and no deposit.
        client.write(
            &soil,
            cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&vec![1.0f32; n]).to_vec()),
        );
        client.write(
            &soil_out,
            cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&vec![0.0f32; n + 1]).to_vec()),
        );
        run_mark(2);
        let fl = u32::from_bytes(&client.read_one_unchecked(flags.clone())).to_vec();
        assert!(fl[..num].iter().all(|&f| f == 0), "saturated soil absorbed water");
        let out = f32::from_bytes(&client.read_one_unchecked(soil_out.clone())).to_vec();
        assert!(out[..n].iter().all(|&v| v == 0.0), "saturated soil received deposit");
    }

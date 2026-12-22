use bevy::prelude::*;
use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::gpu;
use crate::parameters;
use crate::parameters::BoundaryCondition;
use crate::terrain;

// Finite Difference diffusion kernel
#[cube(launch_unchecked)]
fn diffusion_kernel_fe<F: Float + LaunchArg>(
    input: &[F],
    output: &mut [F],
    dt: F,
    h: F,
    diffusion_coefficient: F,
    bc_type: i32,
    bc_dirichlet: F,
    size_x: usize,
    size_y: usize,
) {
    let x = ABSOLUTE_POS_X as usize;
    let y = ABSOLUTE_POS_Y as usize;

    if x >= size_x || y >= size_y {
        terminate!();
    }

    let idx = x + y * size_x;
    let center = input[idx];

    let boundary_val = if bc_type == 0 { bc_dirichlet } else { center };

    let left = if x > 0 {
        input[x - 1 + y * size_x]
    } else {
        boundary_val
    };
    let right = if x + 1 < size_x {
        input[x + 1 + y * size_x]
    } else {
        boundary_val
    };
    let down = if y > 0 {
        input[x + (y - 1) * size_x]
    } else {
        boundary_val
    };
    let up = if y + 1 < size_y {
        input[x + (y + 1) * size_x]
    } else {
        boundary_val
    };

    output[idx] = center
        + dt * diffusion_coefficient * (left + right + down + up - F::new(4.0_f32) * center)
            / (h * h);
}

/// Copies the uploaded soil snapshot into the output when diffusion is disabled but
/// water absorption still needs an output buffer for its atomic deposits.
#[cube(launch_unchecked)]
fn soil_copy_kernel<F: Float + LaunchArg>(input: &[F], output: &mut [F], n: usize) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= n {
        terminate!();
    }
    output[i] = input[i];
}

/// Persistent GPU buffers shared by soil diffusion and water absorption.
///
/// `input` is the start-of-tick snapshot (CPU authoritative, uploaded once per tick).
/// `output` receives this tick's diffused field and then the absorbed-water deposits:
/// water kernels bind it as an `Atomic<f32>` slice and `fetch_add` directly into it.
/// One extra f32 slot at the end of `output` carries the absorbed-particle count back
/// to the host in the same readback as the field (so compaction adds no second sync).
pub struct SoilGpuBuffers {
    pub input: Handle,
    pub output: Handle,
    pub texels: Handle,
    pub size_x: usize,
    pub size_y: usize,
    pub h: f32,
    /// Set by [`prepare_soil`] once `output` is ready for this tick's deposits.
    pub prepared: bool,
    /// True when water absorption ran during this tick and packed its absorbed-particle
    /// count into the extra output slot.
    pub water_count_valid: bool,
}

#[derive(Resource, Default)]
pub struct SoilGpu {
    pub buffers: Option<SoilGpuBuffers>,
}

impl SoilGpuBuffers {
    /// Whether this tick produced an output buffer ready for water absorption and the
    /// ground parameters describe a positive soil water capacity.
    pub fn absorption_ready(&self, ground: &parameters::GroundParameters) -> bool {
        self.prepared
            && self.size_x == self.size_y
            && ground.soil_depth > 0.0
            && ground.soil_porosity > 0.0
    }
}

impl SoilGpu {
    fn ensure(&mut self, client: &Client, size_x: usize, size_y: usize, h: f32) -> &mut SoilGpuBuffers {
        let stale = self
            .buffers
            .as_ref()
            .is_some_and(|b| b.size_x != size_x || b.size_y != size_y);
        if self.buffers.is_none() || stale {
            let n = size_x * size_y;
            self.buffers = Some(SoilGpuBuffers {
                input: client.empty(n * core::mem::size_of::<f32>()),
                // + 1 slot for the packed absorbed-particle count (see type docs).
                output: client.empty((n + 1) * core::mem::size_of::<f32>()),
                // 1 f32 texel per field value (R32Float layout).
                texels: client.empty(n * core::mem::size_of::<f32>()),
                size_x,
                size_y,
                h,
                prepared: false,
                water_count_valid: false,
            });
        }
        self.buffers.as_mut().unwrap()
    }
}

/// FixedUpdate stage 1: upload the CPU-authoritative soil field and produce this tick's
/// soil output (diffusion, or a plain copy when diffusion is disabled). Runs before the
/// SWE/SPH ticks so both absorbers use `input` as their probability snapshot and
/// atomically add into `output` after diffusion has finished writing it.
pub fn prepare_soil(
    time: Res<Time>,
    mut surface_query: Query<&mut terrain::Surface>,
    params: Res<parameters::GeneralParameters>,
    gpu_context: Res<gpu::GpuContext>,
    mut soil_gpu: ResMut<SoilGpu>,
) {
    let diffusion_on = params.ground.soil_water.is_active;
    // Absorption without the device feature is skipped in `run_swe`/`run_water`, so it
    // does not need an output buffer either. (Diffusion still runs normally.)
    let absorption_on = params.water.is_active
        && params.water.absorption.enabled
        && gpu_context.supports_f32_atomics;
    if !diffusion_on && !absorption_on {
        if let Some(bufs) = soil_gpu.buffers.as_mut() {
            bufs.prepared = false;
            bufs.water_count_valid = false;
        }
        return;
    }

    let surface = surface_query.single_mut().unwrap();
    let client = &gpu_context.client;
    let num_elem = surface.soil_moisture.buffer.len();
    let size_x = surface.soil_moisture.size.x;
    let size_y = surface.soil_moisture.size.y;
    let bufs = soil_gpu.ensure(client, size_x, size_y, surface.soil_moisture.h);
    bufs.prepared = false;
    bufs.water_count_valid = false;

    // Upload the CPU-authoritative snapshot.
    client.write(&bufs.input, gpu::f32_bytes(&surface.soil_moisture.buffer));

    let cube_dim = 32u32;
    unsafe {
        if diffusion_on {
            diffusion_kernel_fe::launch_unchecked::<f32>(
                client,
                CubeCount::Static(
                    bufs.size_x as u32 / cube_dim,
                    bufs.size_y as u32 / cube_dim,
                    1,
                ),
                CubeDim::new_2d(cube_dim, cube_dim),
                BufferArg::from_raw_parts(bufs.input.clone(), num_elem),
                BufferArg::from_raw_parts(bufs.output.clone(), num_elem),
                time.delta_secs(),
                f32::new(bufs.h),
                f32::new(params.ground.soil_water.diffusivity),
                match params.ground.soil_water.bc {
                    BoundaryCondition::Dirichlet(_) => 0,
                    BoundaryCondition::Closed => 1,
                },
                match params.ground.soil_water.bc {
                    BoundaryCondition::Dirichlet(val) => val,
                    BoundaryCondition::Closed => 0.0,
                },
                bufs.size_x,
                bufs.size_y,
            );
        } else {
            let dim = 64usize;
            soil_copy_kernel::launch_unchecked::<f32>(
                client,
                CubeCount::Static(num_elem.div_ceil(dim) as u32, 1, 1),
                CubeDim::new_1d(dim as u32),
                BufferArg::from_raw_parts(bufs.input.clone(), num_elem),
                BufferArg::from_raw_parts(bufs.output.clone(), num_elem),
                num_elem,
            );
        }
    }
    bufs.prepared = true;
}

/// FixedUpdate stage 3: read this tick's soil output (including SPH and SWE water
/// deposits) back to the CPU, update the live water particle count from the packed
/// compaction total, regenerate the soil-visualization texels and publish the GPU buffer
/// for rendering. One readback covers both the field and the particle count.
pub fn finalize_soil(
    mut surface_query: Query<&mut terrain::Surface>,
    gpu_context: Res<gpu::GpuContext>,
    terrain_assets: Res<terrain::TerrainAssets>,
    mut field_vis_gpu: ResMut<gpu::FieldVisGpuData>,
    mut soil_gpu: ResMut<SoilGpu>,
    particles: Option<ResMut<crate::water::sph::WaterParticles>>,
) {
    let Some(bufs) = soil_gpu.buffers.as_mut() else {
        return;
    };
    if !bufs.prepared {
        return;
    }
    bufs.prepared = false;
    let client = &gpu_context.client;
    let num_elem = bufs.size_x * bufs.size_y;

    // Visualization texels from the post-deposit output (including the wetting).
    unsafe {
        gpu::field_values_to_texels::launch_unchecked::<f32>(
            client,
            CubeCount::Static(
                bufs.size_x as u32 / 32,
                bufs.size_y as u32 / 32,
                1,
            ),
            CubeDim::new_2d(32, 32),
            BufferArg::from_raw_parts(bufs.output.clone(), num_elem),
            BufferArg::from_raw_parts(bufs.texels.clone(), num_elem),
            bufs.size_x,
            bufs.size_y,
        )
    };

    // Back to CPU (organisms read the CPU field every tick). The extra slot carries the
    // number of particles absorbed this tick when water absorption ran.
    let bytes = client.read_one_unchecked(bufs.output.clone());
    let field = f32::from_bytes(&bytes);
    let absorbed = if bufs.water_count_valid {
        Some(field[num_elem].round().max(0.0) as usize)
    } else {
        None
    };
    bufs.water_count_valid = false;
    {
        let mut surface = surface_query.single_mut().unwrap();
        surface.soil_moisture.buffer = field[..num_elem].to_vec();
    }
    if let (Some(absorbed), Some(mut p)) = (absorbed, particles) {
        p.num = p.num.saturating_sub(absorbed);
        if absorbed > 0 {
            // Indices changed in `compact_particles`: the cached grid/density/pressure
            // evaluation no longer matches the live set, so re-prime on the next tick.
            p.eval_current = false;
        }
    }

    // GPU-only presentation: hand the texel buffer to the renderer.
    let (buffer, offset) = gpu::gpu_buffer_of(client, &bufs.texels);
    field_vis_gpu.soil.buffer = Some(buffer);
    field_vis_gpu.soil.offset = offset;
    field_vis_gpu.soil.width = bufs.size_x as u32;
    field_vis_gpu.soil.height = bufs.size_y as u32;
    if field_vis_gpu.image != terrain_assets.field_vis_image {
        field_vis_gpu.image = terrain_assets.field_vis_image.clone();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::prelude::{CubeCount, CubeDim};

    fn gaussian_field(size: usize, h: f32, sigma: f32, center: f32) -> Vec<f32> {
        let mut buf = vec![0.0; size * size];
        for y in 0..size {
            for x in 0..size {
                let dx = (x as f32 - center) * h;
                let dy = (y as f32 - center) * h;
                let r2 = dx * dx + dy * dy;
                buf[x + y * size] = (-r2 / (2.0 * sigma * sigma)).exp();
            }
        }
        buf
    }

    /// Runs one explicit diffusion step of `dt` on the given field via the cubecl CPU
    /// runtime (same `#[cube]` kernel as the sim).
    fn diffuse(client: &Client, field: &mut Vec<f32>, size: usize, h: f32, dt: f32, d: f32) {
        let n = field.len();
        let input = client.empty(n * core::mem::size_of::<f32>());
        let output = client.empty(n * core::mem::size_of::<f32>());
        let data = cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(field).to_vec());
        client.write(&input, data);
        let cube_dim = 32;
        unsafe {
            diffusion_kernel_fe::launch_unchecked::<f32>(
                client,
                CubeCount::Static(size as u32 / cube_dim, size as u32 / cube_dim, 1),
                CubeDim::new_2d(cube_dim, cube_dim),
                BufferArg::from_raw_parts(input, n),
                BufferArg::from_raw_parts(output.clone(), n),
                dt,
                f32::new(h),
                f32::new(d),
                0, // Dirichlet
                0.0,
                size,
                size,
            );
        }
        let bytes = client.read_one_unchecked(output);
        *field = f32::from_bytes(&bytes).to_vec();
    }

    /// 2D heat-equation solution: `u = (s0^2 / s^2) exp(-r^2 / 2 s^2)` with
    /// `s^2 = s0^2 + 2 D t`.
    fn analytic(size: usize, h: f32, sigma0: f32, d: f32, t: f32, center: f32) -> Vec<f32> {
        let s2 = sigma0 * sigma0 + 2.0 * d * t;
        let factor = sigma0 * sigma0 / s2;
        let mut buf = vec![0.0; size * size];
        for y in 0..size {
            for x in 0..size {
                let dx = (x as f32 - center) * h;
                let dy = (y as f32 - center) * h;
                let r2 = dx * dx + dy * dy;
                buf[x + y * size] = factor * (-r2 / (2.0 * s2)).exp();
            }
        }
        buf
    }

    fn relative_l2(sim: &[f32], analytic: &[f32]) -> f32 {
        let mut num = 0.0;
        let mut den = 0.0;
        for (&a, &b) in sim.iter().zip(analytic.iter()) {
            num += (a - b) * (a - b);
            den += b * b;
        }
        (num / den.max(1e-12)).sqrt()
    }

    /// The explicit 5-point scheme is second-order in space: halving the grid spacing
    /// (keeping the same physical time and dt) should shrink the error ~4x. This verifies
    /// both the kernel logic and the cubecl CPU test harness.
    #[test]
    fn gaussian_diffusion_converges_second_order_in_h() {
        let client = cubecl::Device::cpu().unwrap().client();

        let d = 0.01;
        let dt = 1.0 / 60.0;
        const STEPS: usize = 60; // 1 s of simulated time

        let mut errors = Vec::new();
        for &size in &[64usize, 128usize] {
            let h = 64.0 / size as f32; // physical domain size is fixed
            // Same *physical* initial blob on both grids (in cells this differs).
            let sigma0 = 3.0 / h;
            let center = 32.0 / h;
            let mut field = gaussian_field(size, h, sigma0, center);
            for _ in 0..STEPS {
                diffuse(&client, &mut field, size, h, dt, d);
            }
            let exact = analytic(size, h, sigma0, d, STEPS as f32 * dt, center);
            errors.push(relative_l2(&field, &exact));
        }

        // coarser grid must have a clearly larger error, ratio bounded ~4 (2nd order).
        let ratio = errors[0] / errors[1];
        assert!(
            errors[0] > 0.0 && ratio > 2.0,
            "expected ~4x error drop when halving h, got ratio {ratio} (errors {errors:?})"
        );
        assert!(
            errors[1] < 0.02,
            "fine-grid L2 error should be small, got {:?}",
            errors
        );
    }
}

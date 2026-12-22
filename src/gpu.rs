//! Shared GPU setup: runs cubecl on Bevy's own wgpu device so simulation buffers
//! can be consumed by the renderer without CPU round-trips.
//!
//! Pipeline: cubecl (wgpu backend, same `wgpu::Device`/`Queue` as Bevy) writes
//! simulation output into a persistent buffer → a render-world system does a GPU-only
//! `copy_buffer_to_texture` into the field-visualization `Image` → the terrain material
//! samples it. No data ever leaves the GPU.

use bevy::asset::Handle;
use bevy::ecs::resource::Resource;
use bevy::prelude::*;
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::render_asset::{prepare_assets, RenderAssets};
use bevy::render::render_resource::{
    CommandEncoderDescriptor, Extent3d, Origin3d, TexelCopyBufferInfo, TexelCopyBufferLayout,
    TexelCopyTextureInfo, TextureAspect, TextureFormat,
};
use bevy::render::renderer::{RenderAdapter, RenderDevice, RenderQueue};
use bevy::render::storage::GpuShaderBuffer;
use bevy::render::texture::GpuImage;
use bevy::render::view::{ExtractedWindow, SurfaceData};
use bevy::render::{Render, RenderApp, RenderSystems};
use cubecl::prelude::*;
use cubecl::wgpu::wgpu as wgpu;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// The cubecl client running on Bevy's wgpu device (and queue).
#[derive(Resource)]
pub struct GpuContext {
    pub client: Client,
    /// Whether the wgpu device actually enabled f32 storage atomics. Water absorption
    /// uses `Atomic<f32>::fetch_add` to deposit into the soil output; without the feature
    /// the absorption pass is skipped (diffusion and particle physics keep working).
    pub supports_f32_atomics: bool,
}

/// Shared startup gate: the render world sets the flag once every window surface has been
/// configured and presented, and the main-world sim systems wait on it before submitting
/// their first cubecl work.
///
/// `Surface::configure` waits for the GPU queue to go idle and rejects submissions that
/// happen while it is running. Bulk cubecl work submitted while the renderer is still
/// (re)configuring the window surface makes that wait fail and poisons the device — the
/// reason the sims used to skip a fixed number of startup ticks. Gating on the renderer's
/// actual initialization is deterministic and does not delay startup on fast machines or
/// start too early on slow ones.
#[derive(Resource, Clone, Default, ExtractResource)]
#[extract_app(RenderApp)]
pub struct RenderInitialized {
    ready: Arc<AtomicBool>,
}

impl RenderInitialized {
    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    fn mark_ready(&self) {
        self.ready.store(true, Ordering::Release);
    }
}

/// Pins `client` to ONE cubecl stream (the creating thread's), whichever thread uses it.
///
/// cubecl's default policy gives every OS thread its own stream, but Bevy runs each
/// system on whichever worker thread is free, so the sim tick (`run_water`), the stream
/// brush (`append_particles`, `Update`) and the diffusion each submitted on a random
/// stream per frame — and cubecl orders a stream only against the stream that OWNS
/// (allocated) a buffer, not against the stream that last wrote it. The brush's spawn
/// data then sat unsubmitted while the next tick (another stream) read and cell-sorted
/// those slots: new particles were read as zeros (spawned in the map corner and flung
/// out by the contact push) and the late write teleported whichever particle the sort
/// had moved into the slot. All of the app's GPU work shares buffers and wants one
/// in-order queue anyway. Scoped to the client (`set_stream`), NOT the process-wide
/// `StreamPolicy::Single`: that also funnels unrelated clients (the tests' shared CPU
/// runtime, used from many test threads at once) into one stream, which corrupted
/// parallel CPU tests. Pinned by `cross_thread_append_lands_before_next_tick`.
pub fn pin_to_one_stream(client: &mut Client) {
    // SAFETY: cubecl reserves `set_stream` for its own projects because a pinned client
    // shared across threads serializes them onto one stream — exactly the intent here.
    unsafe { client.set_stream(cubecl_environment::stream::StreamId::current()) };
}

/// Converts a float slice into cubecl upload bytes.
pub fn f32_bytes(data: &[f32]) -> cubecl::bytes::Bytes {
    cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(data).to_vec())
}

/// Allocates a cubecl f32 buffer and uploads `data` into it.
pub fn upload_f32(client: &Client, data: &[f32]) -> cubecl::server::Handle {
    let handle = client.empty(data.len() * core::mem::size_of::<f32>());
    client.write(&handle, f32_bytes(data));
    handle
}

/// Raw wgpu buffer and byte offset backing a cubecl handle, so the render world can copy
/// from it directly (`WgpuServer` keeps the cubecl buffer alive via the handle). Panics if
/// the handle is gone — the sim structures must keep it referenced.
pub fn gpu_buffer_of(client: &Client, handle: &cubecl::server::Handle) -> (wgpu::Buffer, u64) {
    let managed = client
        .get_resource::<cubecl::wgpu::WgpuServer<cubecl::wgpu::AutoCompiler>>(handle.clone())
        .expect("cubecl buffer should still be alive");
    let resource = managed.resource();
    (resource.buffer.clone(), resource.offset)
}

/// Registers the cubecl wgpu runtime on Bevy's device. Must run after the renderer is
/// initialized (the `RenderDevice`/`RenderQueue`/`RenderAdapter` main-world resources
/// exist once [`bevy::render::RenderPlugin`] is finished).
pub fn setup_gpu_context(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    render_adapter: Res<RenderAdapter>,
) {
    let adapter = render_adapter.clone().into_inner();
    let supports_f32_atomics = render_device
        .wgpu_device()
        .features()
        .contains(wgpu::Features::SHADER_FLOAT32_ATOMIC);
    // Backends::PRIMARY, not the default `Backends::all()`: this instance only ever
    // wraps Bevy's (Vulkan) adapter for cubecl, and the GL/GLES flags would make wgpu
    // probe the OpenGL backend via EGL — loading the Mesa EGL/GBM stack plus the NVIDIA
    // GL/GLX stack (libGLX_nvidia -> libnvidia-glcore), whose atexit teardown is the
    // driver-side SIGSEGV the test harness documents (`test_gpu_client`) at process
    // exit. Same hazard applies to `cargo run` exits; PRIMARY keeps Vulkan/Metal/DX12.
    let mut gpu_instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    gpu_instance_desc.backends = wgpu::Backends::PRIMARY;
    let setup = cubecl::wgpu::WgpuSetup {
        instance: wgpu::Instance::new(gpu_instance_desc),
        adapter,
        device: render_device.wgpu_device().clone(),
        queue: render_queue.clone().into_inner(),
        backend: render_device.wgpu_device().adapter_info().backend,
    };
    let device =
        cubecl::wgpu::init_device(setup, cubecl::wgpu::RuntimeOptions::default());
    let mut client = cubecl::Device::from(device).client();
    pin_to_one_stream(&mut client);
    commands.insert_resource(GpuContext {
        client,
        supports_f32_atomics,
    });
}

/// One field value becomes one `R32Float` texel (`[v]`, value in the red channel),
/// which is exactly the `block_copy_size` layout of `R32Float` so
/// `copy_buffer_to_texture` can move it to the visualization texture byte-for-byte.
///
/// `F` is generic so the kernel is reusable for any float scalar and stays testable on
/// the CPU runtime.
#[cube(launch_unchecked)]
pub fn field_values_to_texels<F: Float + LaunchArg>(
    input: &[F],
    output: &mut [F],
    size_x: usize,
    size_y: usize,
) {
    let x = ABSOLUTE_POS_X as usize;
    let y = ABSOLUTE_POS_Y as usize;

    if x >= size_x || y >= size_y {
        terminate!();
    }

    let idx = x + y * size_x;
    output[idx] = input[idx].clamp(F::new(0.0_f32), F::new(1.0_f32));
}

/// Which GPU-resident buffer currently backs the field visualization.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum FieldVisSource {
    #[default]
    Soil,
    Water,
}

/// A cubecl-allocated buffer publishing GPU-resident texels for rendering.
#[derive(Clone, Debug, Default)]
pub struct VisBuffer {
    /// Stream of `R32Float` texels (value in the red channel); `None` until the
    /// first simulation tick ran.
    pub buffer: Option<wgpu::Buffer>,
    /// Byte offset into the buffer (cubecl may give back a slice of a larger block).
    pub offset: u64,
    pub width: u32,
    pub height: u32,
}

/// The sim-side handle to the renderer: which buffer feeds the visualization texture,
/// plus where (in which texture) a render-world system should copy it each frame.
///
/// Main world is the source; the render world receives a clone via
/// [`ExtractResource`] (cheap: holds an `Arc` into the wgpu buffer).
#[derive(Resource, Clone, ExtractResource)]
#[extract_app(RenderApp)]
pub struct FieldVisGpuData {
    pub soil: VisBuffer,
    pub water: VisBuffer,
    /// Which of the above is currently displayed.
    pub source: FieldVisSource,
    /// Target visualization texture (must be `R32Float`).
    pub image: Handle<bevy::image::Image>,
    /// Whether the visualization currently displays data from a GPU buffer; the copy is
    /// skipped when false (e.g. when a CPU-resident field is shown instead).
    pub active: bool,
    /// Dedicated soil-moisture saturation texture (R32Float) feeding the wet-soil PBR
    /// effect; copied from `soil` every frame regardless of the F1/F2/F3 overlay state.
    pub soil_moisture_image: Handle<bevy::image::Image>,
    /// Phase 3: per-cell water surface stream `[surface_height, depth, 0, 0]` (texels), copied
    /// into `surface_image` every frame regardless of the F1/F3/F5 field selection.
    pub surface: VisBuffer,
    /// Target texture for the water surface (Rgba32Float, e.g. 256x256).
    pub surface_image: Handle<bevy::image::Image>,
    /// SWE preview surface stream (same texel layout as `surface`, resolution = the SWE
    /// grid; copied into `swe_surface_image` when published).
    pub swe_surface: VisBuffer,
    /// Target texture for the SWE surface (Rgba32Float, SWE grid resolution).
    pub swe_surface_image: Handle<bevy::image::Image>,
    /// Phase 4: SPH particle render source — the *current* position buffer (4 f32 per
    /// particle), copied GPU-side every frame into the `ShaderBuffer` asset bound by
    /// `water::sph::render::ParticleMaterial` (no CPU round-trips).
    pub particles: ParticleVisSource,
}

#[derive(Clone, Default)]
pub struct ParticleVisSource {
    /// `Some` once the water sim published its position buffer (first tick).
    pub buffer: Option<wgpu::Buffer>,
    /// Byte offset into the buffer (cubecl may give back a slice of a larger block).
    pub offset: u64,
    pub count: u32,
    /// Main-world handle of the `ShaderBuffer` asset holding the mirrored positions.
    pub storage: Handle<bevy::render::storage::ShaderBuffer>,
}

impl Default for FieldVisGpuData {
    fn default() -> Self {
        Self {
            soil: VisBuffer::default(),
            water: VisBuffer::default(),
            source: FieldVisSource::default(),
            image: Handle::default(),
            active: false,
            soil_moisture_image: Handle::default(),
            surface: VisBuffer::default(),
            surface_image: Handle::default(),
            swe_surface: VisBuffer::default(),
            swe_surface_image: Handle::default(),
            particles: ParticleVisSource::default(),
        }
    }
}

/// Copies a `[f32; 4]` per-cell surface stream into an `Rgba32Float` texture (GPU-only).
fn copy_rgba_surface(
    render_device: &RenderDevice,
    render_queue: &RenderQueue,
    src: &VisBuffer,
    image: &GpuImage,
    label: &str,
) {
    if image.texture_descriptor.format != TextureFormat::Rgba32Float
        || src.width == 0
        || src.height == 0
    {
        return;
    }
    let Some(buffer) = &src.buffer else { return };
    let bytes_per_row = (src.width * core::mem::size_of::<f32>() as u32 * 4).max(256);
    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some(label),
    });
    encoder.copy_buffer_to_texture(
        TexelCopyBufferInfo {
            buffer,
            layout: TexelCopyBufferLayout {
                offset: src.offset,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: None,
            },
        },
        TexelCopyTextureInfo {
            texture: &image.texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        Extent3d {
            width: src.width,
            height: src.height,
            depth_or_array_layers: 1,
        },
    );
    render_queue.submit(Some(encoder.finish()));
}

/// Copies a single-channel `R32Float` texel stream into an `R32Float` texture (GPU-only).
fn copy_r32_surface(
    render_device: &RenderDevice,
    render_queue: &RenderQueue,
    src: &VisBuffer,
    image: &GpuImage,
    label: &str,
) {
    if image.texture_descriptor.format != TextureFormat::R32Float
        || src.width == 0
        || src.height == 0
    {
        return;
    }
    let Some(buffer) = &src.buffer else { return };
    let bytes_per_row = (src.width * core::mem::size_of::<f32>() as u32).max(256);
    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some(label),
    });
    encoder.copy_buffer_to_texture(
        TexelCopyBufferInfo {
            buffer,
            layout: TexelCopyBufferLayout {
                offset: src.offset,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: None,
            },
        },
        TexelCopyTextureInfo {
            texture: &image.texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        Extent3d {
            width: src.width,
            height: src.height,
            depth_or_array_layers: 1,
        },
    );
    render_queue.submit(Some(encoder.finish()));
}

/// Copies the latest simulation texels into the visualization texture. Runs in the
/// render world, once per frame, entirely on the GPU.
fn copy_field_vis_to_texture(
    data: Option<Res<FieldVisGpuData>>,
    images: Res<RenderAssets<GpuImage>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let Some(data) = data else { return };

    // Phase 3: ALWAYS-copied water surface stream — MUST run before the field-vis
    // early-outs below. The `active` flag tracks the F1/F3/F5 field overlay; gating the
    // surface copy on it froze the water texture when the overlay was off (the plane
    // showed one stale frame: static, uniform, unresponsive to the surface tunables).
    if let Some(surface_image) = images.get(&data.surface_image) {
        copy_rgba_surface(
            &render_device,
            &render_queue,
            &data.surface,
            surface_image,
            "water_surface_to_texture",
        );
    }
    // SWE preview surface (own texture at the SWE grid resolution; independent of the
    // SPH surface stream and of the field-vis overlay).
    if let Some(swe_image) = images.get(&data.swe_surface_image) {
        copy_rgba_surface(
            &render_device,
            &render_queue,
            &data.swe_surface,
            swe_image,
            "swe_surface_to_texture",
        );
    }

    // Wet-soil PBR moisture texture: always updated from the published soil texels,
    // independently of the F1/F2/F3 overlay selection.
    if let Some(moisture_image) = images.get(&data.soil_moisture_image) {
        copy_r32_surface(
            &render_device,
            &render_queue,
            &data.soil,
            moisture_image,
            "soil_moisture_to_texture",
        );
    }

    // Field-vis stream (F1/F3/F5 overlay), gated by the overlay state.
    if !data.active {
        return;
    }
    let src = match data.source {
        FieldVisSource::Soil => &data.soil,
        FieldVisSource::Water => &data.water,
    };
    if let Some(gpu_image) = images.get(&data.image) {
        copy_r32_surface(
            &render_device,
            &render_queue,
            src,
            gpu_image,
            "field_vis_tick_to_texture",
        );
    }
}

/// Phase 4: mirror the sim's current particle position buffer (cubecl, `[x,y,z,0]` per
/// particle) into the `ShaderBuffer` asset that `water::sph::render::ParticleMaterial` binds,
/// so the point-sprite shader can read live positions. GPU-only, every frame, before the
/// material bind groups are used.
fn copy_particles_to_shader_buffer(
    data: Option<Res<FieldVisGpuData>>,
    storage: Res<RenderAssets<GpuShaderBuffer>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let Some(data) = data else { return };
    let Some(src_buffer) = &data.particles.buffer else {
        return;
    };
    let count = data.particles.count as usize;
    if count == 0 {
        return;
    }
    let Some(gpu_storage) = storage.get(&data.particles.storage) else {
        return;
    };
    let size = (count * core::mem::size_of::<[f32; 4]>()) as u64;
    // The asset's buffer is sized on creation; a mismatch means the sim respawned a
    // different particle count (not supported mid-run): skip this frame rather than
    // reading/writing out of bounds.
    if size > gpu_storage.buffer.size() {
        return;
    }
    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("particles_to_shader_buffer"),
    });
    encoder.copy_buffer_to_buffer(src_buffer, data.particles.offset, &gpu_storage.buffer, 0, size);
    render_queue.submit(Some(encoder.finish()));
}

/// Marks [`RenderInitialized`] once every extracted window has a configured surface and
/// the render schedule has finished a frame with it (including the initial present).
fn mark_render_initialized(
    ready: Option<Res<RenderInitialized>>,
    windows: Query<(&ExtractedWindow, Has<SurfaceData>)>,
) {
    let Some(ready) = ready else { return };
    if ready.is_ready() || windows.is_empty() {
        return;
    }
    let all_configured = windows.iter().all(|(window, has_surface)| {
        has_surface
            && !window.size_changed
            && !window.present_mode_changed
            && !window.needs_initial_present
            && window.swap_chain_texture_format.is_some()
    });
    if all_configured {
        ready.mark_ready();
    }
}

/// Extracts [`FieldVisGpuData`] (and [`RenderInitialized`]) into the render world and
/// copies the published sim buffers into their render textures each frame (after
/// `GpuImage` assets are prepared).
pub struct GpuRenderCopyPlugin;

impl Plugin for GpuRenderCopyPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<RenderInitialized>()
            .add_plugins(ExtractResourcePlugin::<FieldVisGpuData>::default())
            .add_plugins(ExtractResourcePlugin::<RenderInitialized>::default());
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else { return };
        render_app.add_systems(
            Render,
            copy_field_vis_to_texture
                .in_set(RenderSystems::Prepare)
                .after(prepare_assets::<GpuImage>),
        );
        render_app.add_systems(
            Render,
            copy_particles_to_shader_buffer
                .in_set(RenderSystems::Prepare)
                .after(prepare_assets::<GpuShaderBuffer>),
        );
        render_app.add_systems(
            Render,
            mark_render_initialized.in_set(RenderSystems::PostCleanup),
        );
    }
}

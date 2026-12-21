//! Shared GPU test harness: a private headless wgpu device for cubecl, plus helpers to
//! run a test closure on both the CPU runtime and (when an adapter is present) the GPU
//! runtime. Used by the water and SWE test batteries.

use cubecl::prelude::*;
use cubecl::wgpu::wgpu as wgpu;

/// Creates a cubecl client on a private wgpu device (headless, compute only) for
/// tests, or `None` when no adapter is present (e.g. headless box).
///
/// The physics tests run on BOTH runtimes: the CPU runtime never had atomics and
/// masked the cubecl-wgpu grid scatter bug that broke production (see AGENTS.md) —
/// GPU test coverage is the default on this machine and catches backend-specific
/// divergences (fast-math, atomics, memory model).
/// Serializes GPU test work. Multiple headless wgpu devices created and torn down in
/// parallel by the test harness race inside NVIDIA's shader compiler
/// (`libnvidia-glvkspirv` / `libnvidia-glcore`), crashing the test worker thread with
/// SIGSEGV even though all assertions passed. Every test that touches a GPU device holds
/// this lock for its GPU lifetime, so only one headless device exists at a time.
pub fn lock_gpu() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn test_gpu_client() -> Option<Client> {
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
    // water changes), ~1 in 4-5 parallel full runs here, never with --test-threads=1.
    // The headless GPU tests only need the GPU backend (PRIMARY keeps
    // Vulkan/Metal/DX12 for portability): never touch GL.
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
        cubecl::wgpu::try_init_device(setup, cubecl::wgpu::RuntimeOptions::default()).ok()?;
    let mut client = cubecl::Device::from(dev).client();
    // One stream regardless of the calling thread, like the app (`gpu::setup_gpu_context`).
    crate::gpu::pin_to_one_stream(&mut client);
    Some(client)
}

/// Whether the headless test adapter exposes the f32 atomic extension used by
/// soil absorption. The app enables every adapter feature through Bevy's default
/// `Functionality` priority, so this mirrors production on this machine.
pub fn test_gpu_has_f32_atomics() -> bool {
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

/// Runs `f` on the CPU runtime and, when a GPU is available, on the GPU runtime.
pub fn run_on_all_backends(f: impl Fn(&Client) + Send + Sync) {
    f(&cubecl::Device::cpu().unwrap().client());
    let _gpu_guard = lock_gpu();
    match test_gpu_client() {
        Some(gpu) => f(&gpu),
        None => bevy::log::info!(
            "no GPU adapter found for tests; CPU-runtime coverage only"
        ),
    }
}

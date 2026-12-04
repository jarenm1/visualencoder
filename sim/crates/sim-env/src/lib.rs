//! GPU-resident city drone visual-goal environment (see `task::TASK_NAME` and `task::ABI_VERSION`).
//! See `sim_env.h` for the ABI. Build with cargo oxide and device-codegen-crate sim_physics,sim_env.
//!
//! Targets are placed objects of the imported city (buildings, vehicles, vegetation, props);
//! nothing extra is rendered. The goal is a crop of a reference camera view of the object:
//! `render_goals` renders catalog entries' reference views into the goal field so the
//! learner can encode the whole catalog once.
mod ffi;
mod kernels;
mod labels;
mod metadata;
mod profile;
mod task;

use std::{ffi::{CString, c_char, c_void}, path::Path, sync::Arc};
use anyhow::{Result, ensure};
use cuda_core::{CudaStream, DeviceBuffer, Function, launch_kernel_on_stream};
use glam::{Mat4, Vec3};
use sim_interop::{Exchange, Gpu, SharedBuffer};
use sim_render::{Camera, RenderBindings, RenderConfig, Renderer};
use sim_scene::{CityScene, drone};
use sim_state::BodyState;
use sim_state::collision::{BvhNode, Triangle};
use sim_state::drone as dynamics;
use sim_state::drone::EpisodeSpec;
use kernels::{Buffers, Config, EnvState, ImageArgs, LabelArgs, Look, OccupancyArgs};
use labels::label_grid;
use metadata::task_metadata;
use profile::Profiler;
pub use profile::{RENDER_STATS, STAGES};
use task::*;

/// Fixed visibility and projection aspect (width / height).
const CAMERA_ASPECT: f32 = 4.0 / 3.0;
/// Default curriculum lanes: uniform buckets, always a hint (all precise), full appearance randomization.
const DEFAULT_LANES: [f32; CURRICULUM_LANES] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 1.0, 0.0, 0.0];
/// Level-of-detail budget in pixels of geometric error (renderer RenderConfig::lod_pixels).
/// 1 px keeps 99.9% of patch labels and a mean patch-feature cosine of 0.9995 against exact
/// rendering (reports/sim-lod-sloppy.json). SIM_LOD_PIXELS overrides it for measurement sweeps;
/// the value in use is always recorded in the metadata.
const LOD_PIXELS: f32 = 1.0;

/// Threads per block for one-thread-per-item launches (environment, pixel, voxel and coverage kernels).
const BLOCK_THREADS: u32 = 256;
/// Threads per block for the per-patch label kernel.
const LABEL_BLOCK_THREADS: u32 = 128;
/// Threads per block for the per-camera look table.
const LOOK_BLOCK_THREADS: u32 = 64;

struct TaskKernels {
    reset: Function,
    control: Function,
    finish: Function,
    observe: Function,
    goal_view: Function,
    appearance: Function,
    camera_look: Function,
    retarget: Function,
    coverage: Function,
    patch_labels: Function,
    occupancy: Function,
}

impl TaskKernels {
    fn load(gpu: &Gpu) -> Result<Self> {
        let loaded = kernels::device::load(gpu.cuda_context())?;
        let module = loaded.as_cuda_module();
        Ok(Self {
            reset: module.load_function(kernels::device::reset_CUDA_SIGNATURE.entry)?,
            control: module.load_function(kernels::device::control_CUDA_SIGNATURE.entry)?,
            finish: module.load_function(kernels::device::finish_CUDA_SIGNATURE.entry)?,
            observe: module.load_function(kernels::device::observe_CUDA_SIGNATURE.entry)?,
            goal_view: module.load_function(kernels::device::goal_view_CUDA_SIGNATURE.entry)?,
            appearance: module.load_function(kernels::device::appearance_CUDA_SIGNATURE.entry)?,
            camera_look: module.load_function(kernels::device::camera_look_CUDA_SIGNATURE.entry)?,
            retarget: module.load_function(kernels::device::retarget_CUDA_SIGNATURE.entry)?,
            coverage: module.load_function(kernels::device::coverage_CUDA_SIGNATURE.entry)?,
            patch_labels: module.load_function(kernels::device::patch_labels_CUDA_SIGNATURE.entry)?,
            occupancy: module.load_function(kernels::device::occupancy_CUDA_SIGNATURE.entry)?,
        })
    }

    /// Runs `function` over `items` work units in blocks of `threads` threads (one thread per item).
    unsafe fn launch_1d(function: &Function, stream: &CudaStream, items: u32, threads: u32,
        kernel_params: &mut [*mut c_void]) -> Result<()> {
        unsafe {
            launch_kernel_on_stream(function, (items.div_ceil(threads), 1, 1), (threads, 1, 1), 0, stream,
                kernel_params)?;
        }
        Ok(())
    }

    /// Per-env kernel; `extra` is the actions pointer (control) or the first catalog index (goal_view).
    unsafe fn launch(&self, function: &Function, stream: &CudaStream,
        mut buffers: Buffers, mut config: Config, extra: Option<*mut c_void>) -> Result<()> {
        let mut args = [
            (&raw mut buffers).cast::<c_void>(),
            (&raw mut config).cast::<c_void>(),
            extra.unwrap_or(std::ptr::null_mut()),
        ];
        let count = if extra.is_some() { 3 } else { 2 };
        unsafe { Self::launch_1d(function, stream, config.n, BLOCK_THREADS, &mut args[..count])? };
        Ok(())
    }

    /// Per-camera look table, then the per-pixel appearance that reads it.
    unsafe fn launch_appearance(&self, stream: &CudaStream, mut args: ImageArgs) -> Result<()> {
        let cameras = args.pixels / (args.width * args.height);
        let mut pointers = [(&raw mut args).cast::<c_void>()];
        unsafe {
            Self::launch_1d(&self.camera_look, stream, cameras, LOOK_BLOCK_THREADS, &mut pointers)?;
            Self::launch_1d(&self.appearance, stream, args.pixels, BLOCK_THREADS, &mut pointers)?;
        }
        Ok(())
    }

    unsafe fn launch_coverage(&self, stream: &CudaStream, mut buffers: Buffers,
        mut config: Config, mut image: ImageArgs) -> Result<()> {
        let mut args = [
            (&raw mut buffers).cast::<c_void>(),
            (&raw mut config).cast::<c_void>(),
            (&raw mut image).cast::<c_void>(),
        ];
        unsafe { Self::launch_1d(&self.coverage, stream, config.n, BLOCK_THREADS, &mut args)? };
        Ok(())
    }

    unsafe fn launch_occupancy(&self, stream: &CudaStream, mut buffers: Buffers, mut config: Config,
        mut grid: OccupancyArgs, voxels: u32) -> Result<()> {
        let mut args = [
            (&raw mut buffers).cast::<c_void>(),
            (&raw mut config).cast::<c_void>(),
            (&raw mut grid).cast::<c_void>(),
        ];
        unsafe { Self::launch_1d(&self.occupancy, stream, voxels, BLOCK_THREADS, &mut args)? };
        Ok(())
    }

    unsafe fn launch_labels(&self, stream: &CudaStream, mut buffers: Buffers, mut config: Config,
        mut image: ImageArgs, mut labels: LabelArgs, patches: u32) -> Result<()> {
        let mut args = [
            (&raw mut buffers).cast::<c_void>(),
            (&raw mut config).cast::<c_void>(),
            (&raw mut image).cast::<c_void>(),
            (&raw mut labels).cast::<c_void>(),
        ];
        unsafe { Self::launch_1d(&self.patch_labels, stream, config.n * patches, LABEL_BLOCK_THREADS, &mut args)? };
        Ok(())
    }
}

/// Owns all device allocations for one batch. Calls must be serialized by the
/// caller. All exported tensor storage is ordinary CUDA-only memory, not Vulkan
/// memory, and remains valid until this object is destroyed. The caller must
/// use `stream()` or establish explicit CUDA stream dependencies for every view.
pub struct Env {
    exchange: Exchange,
    renderer: Renderer,
    bindings: RenderBindings,
    kernels: TaskKernels,
    state: Arc<SharedBuffer>,
    cameras: Arc<SharedBuffer>,
    rendered: Arc<SharedBuffer>,
    states: DeviceBuffer<u8>,
    nodes: DeviceBuffer<u8>,
    triangles: DeviceBuffer<u8>,
    catalog: DeviceBuffer<u8>,
    exclusions: DeviceBuffer<u8>,
    materials: DeviceBuffer<u8>,
    keys: DeviceBuffer<u8>,
    /// Per-camera appearance constants of the current frame (kernels::Look).
    looks: DeviceBuffer<u8>,
    coverage_seen: DeviceBuffer<u8>,
    label_boxes: DeviceBuffer<u8>,
    label_cell_start: DeviceBuffer<u8>,
    label_cell_objects: DeviceBuffer<u8>,
    label_cells: u32,
    outputs: [DeviceBuffer<u8>; FIELD_COUNT],
    config: Config,
    width: u32,
    height: u32,
    mesh_count: u32,
    frame: u32,
    metadata: CString,
    /// Per-stage step profiler; `None` (the default) adds no work to the step.
    profiler: Option<Profiler>,
    gpu: Arc<Gpu>,
}

/// Rejects configurations the kernels and the renderer cannot represent.
fn validate_options(n: u32, width: u32, height: u32, style: u32, control_mode: u32,
    catalog_size: usize) -> Result<()> {
    ensure!(n > 0, "environment count must be positive");
    ensure!((MIN_CATALOG_SIZE..=CATALOG_SIZE).contains(&catalog_size),
        "catalog size must be in {MIN_CATALOG_SIZE}..={CATALOG_SIZE}, got {catalog_size}");
    ensure!(style <= 2, "style must be 0 (training), 1 (validation), or 2 (final test)");
    ensure!(control_mode == CONTROL_VELOCITY || control_mode == CONTROL_RATES,
        "control_mode must be 0 (velocity) or 1 (rates), got {control_mode}");
    ensure!(u64::from(width) * 3 == u64::from(height) * 4,
        "image must be 4:3 (width * 3 == height * 4), got {width}x{height}");
    ensure!(width > 0 && u64::from(width) * u64::from(height) * u64::from(n) <= u64::from(u32::MAX),
        "image batch exceeds the u32 pixel index");
    ensure!(width % PATCH == 0 && height % PATCH == 0,
        "image dimensions must be multiples of the {PATCH}-pixel label patch, got {width}x{height}");
    Ok(())
}

impl Env {
    pub fn new(n: u32, seed: u64, width: u32, height: u32, style: u32, control_mode: u32,
        city_path: &Path) -> Result<Self> {
        Self::new_with_start_distance(n, seed, width, height, style, control_mode, city_path, [8.0, 30.0])
    }

    pub fn new_with_start_distance(n: u32, seed: u64, width: u32, height: u32, style: u32,
        control_mode: u32, city_path: &Path, start_distance: [f32; 2]) -> Result<Self> {
        Self::new_with_options(n, seed, width, height, style, control_mode, city_path, start_distance, CATALOG_SIZE)
    }

    /// `catalog_size` episodes per environment catalogue (default `CATALOG_SIZE`); multi-city
    /// training uses smaller per-city catalogues so their goal tables fit together.
    pub fn new_with_options(n: u32, seed: u64, width: u32, height: u32, style: u32, control_mode: u32,
        city_path: &Path, start_distance: [f32; 2], catalog_size: usize) -> Result<Self> {
        validate_options(n, width, height, style, control_mode, catalog_size)?;
        let city_path = city_path.canonicalize()?;
        let mut city = CityScene::load(&city_path)?;
        ensure!(!city.triangles.is_empty() && !city.nodes.is_empty(), "city collision geometry is empty");
        ensure!(city.nodes.len() <= u32::MAX as usize && city.triangles.len() <= u32::MAX as usize,
            "city collision index counts exceed u32");

        let catalog = drone::build_catalog_with_start_distance(&city, style, catalog_size, seed, start_distance)?;
        ensure!(catalog.episodes.len() == catalog_size, "catalog size mismatch");
        let district = drone::district(style, city.half_extent);

        let gpu = Gpu::new(0)?;
        let kernels = TaskKernels::load(&gpu)?;
        let device = gpu.device();
        let lod_pixels = match std::env::var("SIM_LOD_PIXELS") {
            Ok(value) => value.parse::<f32>().map_err(|error| anyhow::anyhow!("SIM_LOD_PIXELS={value:?}: {error}"))?,
            Err(_) => LOD_PIXELS,
        };
        let render_config = RenderConfig { width, height, lod_pixels, ..Default::default() };
        let state = SharedBuffer::new(gpu.clone(), u64::from(n) * size_of::<BodyState>() as u64,
            wgpu::BufferUsages::STORAGE, "city drone bodies")?;
        let cameras = SharedBuffer::new(gpu.clone(), u64::from(n) * CAMERA_FLOATS as u64 * 4,
            wgpu::BufferUsages::STORAGE, "city drone cameras")?;

        // Internal cameras are never bound: the CUDA-written camera buffer supplies every view.
        let internal_cameras: Vec<Camera> = (0..n).map(|_| Camera {
            eye: Vec3::ZERO,
            target: Vec3::NEG_Z,
            up: Vec3::Y,
            vertical_fov_radians: dynamics::CAMERA_VFOV_RAD,
            near: dynamics::CAMERA_NEAR,
            far: dynamics::CAMERA_FAR,
        }).collect();
        let meshes = std::mem::take(&mut city.meshes);
        let instances = std::mem::take(&mut city.instances);
        let mesh_count = meshes.len() as u32;
        // SAFETY: the queue is used only for startup-owned texture uploads; it is not
        // retained, no exchange buffers exist yet, and Gpu is not reentered.
        let renderer = unsafe { gpu.with_queue(|queue| Renderer::new(
            device, queue, render_config, &meshes, &instances, &internal_cameras))? };
        let rendered = SharedBuffer::new(gpu.clone(), renderer.output_layout().total_bytes,
            wgpu::BufferUsages::STORAGE, "city render output")?;
        let bindings = renderer.bind(device, state.buffer(), rendered.buffer(), Some(cameras.buffer()))?;

        // Startup-only uploads of static geometry, materials and the episode catalog.
        let stream = gpu.cuda_stream();
        let nodes = DeviceBuffer::from_host(stream, bytemuck::cast_slice(&city.nodes))?;
        let triangles = DeviceBuffer::from_host(stream, bytemuck::cast_slice(&city.triangles))?;
        let catalog_device = DeviceBuffer::from_host(stream, bytemuck::cast_slice(&catalog.episodes))?;
        let materials = DeviceBuffer::from_host(stream, bytemuck::cast_slice(&city.mesh_materials))?;
        // Exclusions are read only up to exclusion_count; the single zero rectangle is never read when empty.
        let mut exclusion_rects: Vec<[f32; 4]> = district.exclusions.iter()
            .map(|&(lo, hi)| [lo[0], lo[1], hi[0], hi[1]]).collect();
        let exclusion_count = exclusion_rects.len() as u32;
        if exclusion_rects.is_empty() {
            exclusion_rects.push([0.0; 4]);
        }
        let exclusions = DeviceBuffer::from_host(stream, bytemuck::cast_slice(&exclusion_rects))?;
        let lanes = DeviceBuffer::from_host(stream, bytemuck::cast_slice(&DEFAULT_LANES))?;
        let labels = label_grid(&city.objects, city.half_extent);
        let label_boxes = DeviceBuffer::from_host(stream, bytemuck::cast_slice(&labels.boxes))?;
        let label_cell_start = DeviceBuffer::from_host(stream, bytemuck::cast_slice(&labels.cell_start))?;
        let label_cell_objects = DeviceBuffer::from_host(stream, bytemuck::cast_slice(&labels.cell_objects))?;

        let count = n as usize;
        let allocate = |bytes: usize| -> Result<DeviceBuffer<u8>> {
            Ok(unsafe { DeviceBuffer::<u8>::uninitialized_async(stream, bytes)? })
        };
        let rgb_bytes = count * 3 * height as usize * width as usize * 4;
        let states = allocate(count * size_of::<EnvState>())?;
        let keys = allocate(count * 4)?;
        let looks = allocate(count * size_of::<Look>())?;
        let coverage_seen = allocate(count * COVERAGE_WORDS * 4)?;
        let patches = (width / PATCH * (height / PATCH)) as usize;
        let outputs: [DeviceBuffer<u8>; FIELD_COUNT] = [
            allocate(rgb_bytes)?,
            allocate(count * SENSOR_DIM * 4)?,
            allocate(count * 4)?,
            allocate(count * 4)?,
            allocate(count * 4)?,
            allocate(count * PRIVILEGED_DIM * 4)?,
            allocate(count * 4)?,
            allocate(count * 8)?,
            allocate(count * DIAGNOSTIC_DIM * 4)?,
            allocate(count * 4)?,
            allocate(rgb_bytes)?,
            lanes,
            allocate(count * 4)?,
            allocate(count * 4)?,
            allocate(count * 4)?,
            allocate(count * 4 * 4)?,
            allocate(count * EPISODE_DIAGNOSTIC_DIM * 4)?,
            allocate(count * patches * 4)?,
            allocate(count * patches * 4)?,
            // Writable reset overrides: -1 everywhere until the caller asks for a catalog entry.
            DeviceBuffer::from_host(stream, bytemuck::cast_slice(&vec![-1i32; count]))?,
        ];

        let exchange = Exchange::new(gpu.clone(), vec![state.clone(), cameras.clone(), rendered.clone()])?;
        let projection = Mat4::perspective_rh(dynamics::CAMERA_VFOV_RAD, CAMERA_ASPECT,
            dynamics::CAMERA_NEAR, dynamics::CAMERA_FAR).to_cols_array();
        let config = Config {
            n,
            catalog_size: catalog_size as u32,
            node_count: city.nodes.len() as u32,
            seed,
            control_mode,
            bucket_first: [catalog.bucket_ranges[0][0], catalog.bucket_ranges[1][0], catalog.bucket_ranges[2][0]],
            bucket_count: [catalog.bucket_ranges[0][1], catalog.bucket_ranges[1][1], catalog.bucket_ranges[2][1]],
            exclusion_count,
            district_min: district.min,
            district_max: district.max,
            landable_height: city.landable.height,
            free_flight: 0,
            city_half_extent: city.half_extent,
            tan_half_vfov: (dynamics::CAMERA_VFOV_RAD * 0.5).tan(),
            aspect: CAMERA_ASPECT,
            projection_x: projection[0],
            projection_y: projection[5],
            projection_z: projection[10],
            projection_w: projection[14],
        };
        let metadata = task_metadata(&city, &catalog, &district, &city_path, style, control_mode, lod_pixels)?;
        let mut env = Self {
            exchange,
            renderer,
            bindings,
            kernels,
            state,
            cameras,
            rendered,
            states,
            nodes,
            triangles,
            catalog: catalog_device,
            exclusions,
            materials,
            keys,
            looks,
            coverage_seen,
            label_boxes,
            label_cell_start,
            label_cell_objects,
            label_cells: labels.cells,
            outputs,
            config,
            width,
            height,
            mesh_count,
            frame: 0,
            metadata,
            profiler: None,
            gpu,
        };
        env.reset(seed)?;
        // Startup only: make CUDA-owned tensor storage ready before exposure.
        env.gpu.wait_idle()?;
        Ok(env)
    }

    fn buffers(&self) -> Buffers {
        Buffers {
            bodies: self.state.device_ptr() as *mut BodyState,
            states: self.states.cu_deviceptr() as *mut EnvState,
            nodes: self.nodes.cu_deviceptr() as *const BvhNode,
            triangles: self.triangles.cu_deviceptr() as *const Triangle,
            catalog: self.catalog.cu_deviceptr() as *const EpisodeSpec,
            exclusions: self.exclusions.cu_deviceptr() as *const [f32; 4],
            weights: self.outputs[FIELD_CURRICULUM].cu_deviceptr() as *const f32,
            cameras: self.cameras.device_ptr() as *mut f32,
            sensors: self.outputs[FIELD_SENSORS].cu_deviceptr() as *mut f32,
            privileged: self.outputs[FIELD_PRIVILEGED].cu_deviceptr() as *mut f32,
            diagnostics: self.outputs[FIELD_DIAGNOSTICS].cu_deviceptr() as *mut f32,
            rewards: self.outputs[FIELD_REWARD].cu_deviceptr() as *mut f32,
            done: self.outputs[FIELD_DONE].cu_deviceptr() as *mut f32,
            success: self.outputs[FIELD_SUCCESS].cu_deviceptr() as *mut f32,
            collision: self.outputs[FIELD_COLLISION].cu_deviceptr() as *mut f32,
            oob: self.outputs[FIELD_OOB].cu_deviceptr() as *mut f32,
            bucket: self.outputs[FIELD_BUCKET].cu_deviceptr() as *mut f32,
            episodes: self.outputs[FIELD_EPISODES].cu_deviceptr() as *mut u64,
            catalog_index: self.outputs[FIELD_CATALOG_INDEX].cu_deviceptr() as *mut i32,
            ended_hint: self.outputs[FIELD_ENDED_HINT].cu_deviceptr() as *mut f32,
            crops: self.outputs[FIELD_GOAL_CROPS].cu_deviceptr() as *mut f32,
            next_catalog: self.outputs[FIELD_NEXT_CATALOG].cu_deviceptr() as *mut i32,
            keys: self.keys.cu_deviceptr() as *mut u32,
            coverage_seen: self.coverage_seen.cu_deviceptr() as *mut u32,
            episode_diagnostics: self.outputs[FIELD_EPISODE_DIAGNOSTICS].cu_deviceptr() as *mut f32,
        }
    }

    /// Runs per-env kernels between Vulkan accesses: `run` receives the kernels, the CUDA
    /// stream, buffer pointers and config while the exchange owns the shared buffers.
    fn cycle(&mut self, label: &str, run: impl FnOnce(&TaskKernels, &CudaStream, Buffers, Config) -> Result<()>) -> Result<()> {
        let buffers = self.buffers();
        let config = self.config;
        let encoder = self.gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        let (kernels, gpu) = (&self.kernels, &self.gpu);
        unsafe { self.exchange.cycle(encoder, || run(kernels, gpu.cuda_stream(), buffers, config))? };
        Ok(())
    }

    /// Restarts every environment with `seed`; episode counters restart at 0.
    pub fn reset(&mut self, seed: u64) -> Result<()> {
        self.config.seed = seed;
        self.cycle("city reset ownership", |kernels, stream, buffers, config| unsafe {
            kernels.launch(&kernels.reset, stream, buffers, config, None)
        })?;
        self.render_into(FIELD_RGB, true, None)
    }

    /// Steps all environments with `actions` (n * 4 float32 on stream()).
    /// No transfer, tensor allocation, or host wait is performed.
    ///
    /// # Safety
    /// Actions must be initialized and remain live until this stream completes;
    /// callers must order any producer before the environment's CUDA stream.
    pub unsafe fn step(&mut self, actions: *const f32) -> Result<()> {
        ensure!(!actions.is_null(), "actions pointer must not be null");
        let mut profiler = self.profiler.take();
        if let Some(profiler) = profiler.as_mut() { profiler.begin(); }
        let result = unsafe { self.step_marked(actions, profiler.as_ref()) };
        let result = match (result, profiler.as_mut()) {
            (Ok(()), Some(profiler)) => profiler.end(self.gpu.device()),
            (result, _) => result,
        };
        self.profiler = profiler;
        result
    }

    /// Control, finish and observe kernels, then the render, with profiler marks E0..E7.
    unsafe fn step_marked(&mut self, actions: *const f32, profiler: Option<&Profiler>) -> Result<()> {
        let mut actions = actions;
        self.cycle("city control ownership", |kernels, stream, buffers, config| unsafe {
            mark(profiler, 0, stream)?;
            kernels.launch(&kernels.control, stream, buffers, config, Some((&raw mut actions).cast()))?;
            mark(profiler, 1, stream)?;
            kernels.launch(&kernels.finish, stream, buffers, config, None)?;
            mark(profiler, 2, stream)?;
            kernels.launch(&kernels.observe, stream, buffers, config, None)?;
            mark(profiler, 3, stream)
        })?;
        self.render_into(FIELD_RGB, true, profiler)
    }

    /// Turns the step profiler on (a fresh measurement window) or off. While on, each step
    /// waits for its own GPU work.
    pub fn set_profiling(&mut self, enabled: bool) -> Result<()> {
        self.profiler = if enabled {
            // SAFETY: a read-only property query; nothing is retained or submitted.
            let period = unsafe { self.gpu.with_queue(|queue| queue.get_timestamp_period()) };
            Some(Profiler::new(self.gpu.device(), self.gpu.cuda_context(), period)?)
        } else {
            None
        };
        Ok(())
    }

    /// Mean stage times since the last report (STAGES order); starts a new window.
    pub fn profile(&mut self, out: &mut [f64]) -> Result<()> {
        self.profiler.as_mut().ok_or_else(|| anyhow::anyhow!("profiling is off"))?.report(out)
    }

    /// Scene and culling statistics of the last render (profile::render_stats). Blocks.
    pub fn render_stats(&mut self) -> Result<[f64; RENDER_STATS]> {
        let device = self.gpu.device();
        let read = |source: &wgpu::Buffer| -> Result<Vec<u32>> {
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("render stats readback"), size: source.size(),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("render stats") });
            encoder.copy_buffer_to_buffer(source, 0, &readback, 0, source.size());
            self.gpu.submit([encoder.finish()]);
            let slice = readback.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            device.poll(wgpu::PollType::wait_indefinitely())?;
            let bytes = slice.get_mapped_range().map_err(|error| anyhow::anyhow!("mapping render stats: {error:?}"))?;
            let words = bytemuck::cast_slice::<u8, u32>(&bytes[..]).to_vec();
            drop(bytes);
            readback.unmap();
            Ok(words)
        };
        let commands = read(self.renderer.indirect())?;
        let counts = read(self.renderer.counts())?;
        Ok(profile::render_stats(&commands, &counts, self.renderer.draw_count(), self.renderer.scene_triangles()))
    }

    /// Renders the goal reference views of catalog entries `first .. first + n` (clamped to the
    /// last entry) into the goal field and their crop rectangles into the crop field, then
    /// restores the current observation. Startup-time API: the learner encodes the catalog once.
    pub fn render_goals(&mut self, first: u32) -> Result<()> {
        ensure!(first < self.config.catalog_size, "first catalog index {first} out of range");
        let mut first = first;
        self.cycle("city goal views", |kernels, stream, buffers, config| unsafe {
            kernels.launch(&kernels.goal_view, stream, buffers, config, Some((&raw mut first).cast()))
        })?;
        self.render_into(FIELD_GOAL_VIEWS, false, None)?;
        self.cycle("city observation restore", |kernels, stream, buffers, config| unsafe {
            kernels.launch(&kernels.observe, stream, buffers, config, None)
        })?;
        self.render_into(FIELD_RGB, false, None)
    }

    /// Replaces current-episode targets: `targets` is a device pointer to n x 8 float32 rows
    /// `[centre xyz, layout object (< 0 keeps the catalog target), half xyz, layout class]` on
    /// stream(). Observations are refreshed; the next autoreset returns to catalog targets.
    ///
    /// # Safety
    /// `targets` must hold n x 8 initialized floats that stay live until the stream completes.
    pub unsafe fn retarget(&mut self, targets: *const f32) -> Result<()> {
        ensure!(!targets.is_null(), "targets pointer must not be null");
        let mut targets = targets;
        self.cycle("city retarget", |kernels, stream, buffers, config| unsafe {
            kernels.launch(&kernels.retarget, stream, buffers, config, Some((&raw mut targets).cast()))
        })?;
        self.render_into(FIELD_RGB, true, None)
    }

    /// Enqueues collision occupancy of a voxel grid into `out` (u8 per voxel, x fastest, then y, then
    /// z; device memory the caller owns until stream() completes): 1 where a sphere of `radius` at
    /// the voxel centre touches collision geometry.
    pub unsafe fn occupancy(&mut self, origin: [f32; 3], cell: f32, dims: [u32; 3], radius: f32, out: *mut u8)
        -> Result<()> {
        ensure!(!out.is_null(), "occupancy output pointer must not be null");
        ensure!(cell > 0.0 && radius >= 0.0, "occupancy cell must be positive and radius non-negative");
        let voxels = u64::from(dims[0]) * u64::from(dims[1]) * u64::from(dims[2]);
        ensure!(voxels > 0 && voxels <= u64::from(u32::MAX), "occupancy grid must hold 1..u32::MAX voxels");
        let grid = OccupancyArgs { origin: [origin[0], origin[1], origin[2], 0.0], dims: [dims[0], dims[1], dims[2], 0],
            cell, radius, out };
        unsafe { self.kernels.launch_occupancy(self.gpu.cuda_stream(), self.buffers(), self.config, grid, voxels as u32) }
    }

    /// Free flight for interactive use (never training): only the city edge and a 100 m ceiling are
    /// out of bounds, success is reported once without ending the episode, and there is no timeout.
    pub fn set_free_flight(&mut self, enabled: bool) {
        self.config.free_flight = enabled as u32;
    }


    /// Renders every camera slot, then applies the randomized appearance into `field`
    /// (0: observation, 10: goal views). Observation renders also write the per-patch labels.
    /// `profiler` adds pass timestamps and the E4..E7 marks.
    fn render_into(&mut self, field: usize, track_coverage: bool, profiler: Option<&Profiler>) -> Result<()> {
        let mut encoder = self.gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("city rendered observation"),
        });
        self.renderer.render_timed(&mut encoder, &self.bindings, profiler.and_then(Profiler::queries));
        if let Some(profiler) = profiler { profiler.resolve(&mut encoder); }
        self.frame = self.frame.wrapping_add(1);
        let observation = field == FIELD_RGB;
        let args = ImageArgs {
            rendered: self.rendered.device_ptr() as *const u32,
            output: self.outputs[field].cu_deviceptr() as *mut f32,
            keys: self.keys.cu_deviceptr() as *const u32,
            materials: self.materials.cu_deviceptr() as *const u32,
            lanes: self.outputs[FIELD_CURRICULUM].cu_deviceptr() as *const f32,
            bodies: self.state.device_ptr() as *const BodyState,
            width: self.width,
            height: self.height,
            pixels: self.width * self.height * self.config.n,
            mesh_count: self.mesh_count,
            frame: self.frame,
            moving: observation as u32,
            tan_half_vfov: self.config.tan_half_vfov,
            looks: self.looks.cu_deviceptr() as *mut Look,
        };
        let labels = LabelArgs {
            boxes: self.label_boxes.cu_deviceptr() as *const [f32; 8],
            cell_start: self.label_cell_start.cu_deviceptr() as *const u32,
            cell_objects: self.label_cell_objects.cu_deviceptr() as *const u32,
            cells: self.label_cells,
            patch_depth: self.outputs[FIELD_PATCH_DEPTH].cu_deviceptr() as *mut f32,
            patch_object: self.outputs[FIELD_PATCH_OBJECT].cu_deviceptr() as *mut i32,
        };
        let patches = (self.width / PATCH) * (self.height / PATCH);
        let buffers = self.buffers();
        let config = self.config;
        unsafe {
            self.exchange.cycle(encoder, || {
                let stream = self.gpu.cuda_stream();
                mark(profiler, 4, stream)?;
                self.kernels.launch_appearance(stream, args)?;
                mark(profiler, 5, stream)?;
                if observation {
                    self.kernels.launch_labels(stream, buffers, config, args, labels, patches)?;
                }
                mark(profiler, 6, stream)?;
                if track_coverage {
                    self.kernels.launch_coverage(stream, buffers, config, args)?;
                }
                mark(profiler, 7, stream)
            })?;
        }
        Ok(())
    }

    pub fn buffer(&self, field: i32) -> Result<u64> {
        ensure!((0..FIELD_COUNT as i32).contains(&field), "buffer field must be in 0..{FIELD_COUNT}");
        Ok(self.outputs[field as usize].cu_deviceptr())
    }

    pub fn stream(&self) -> u64 {
        self.gpu.cuda_stream().cu_stream() as usize as u64
    }

    pub fn metadata(&self) -> *const c_char { self.metadata.as_ptr() }
}

fn mark(profiler: Option<&Profiler>, index: usize, stream: &CudaStream) -> Result<()> {
    match profiler {
        Some(profiler) => profiler.mark(index, stream),
        None => Ok(()),
    }
}

impl Drop for Env {
    fn drop(&mut self) {
        let _ = self.gpu.wait_idle();
    }
}

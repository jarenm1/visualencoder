//! Real Vulkan rasterization → shared allocation → Rust CUDA → Vulkan reuse.
//! Host transfers are restricted to initialization and explicit final inspection.

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use glam::Vec3;
use sim_interop::{Exchange, Gpu, SharedBuffer};
use sim_physics::{ImageShape, ImageStatistics, Physics};
use sim_render::{Camera, Instance, MeshData, RenderBindings, RenderConfig, Renderer};
use sim_state::{BodyAction, BodyState, StepParams};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
const DT: f32 = 1.0 / 120.0;
const GRAVITY: [f32; 3] = [0.0, -9.81, 0.0];
const UNIT_MASS: f32 = 1.0;
const UNIT_INERTIA: f32 = 1.0;
const NO_DAMPING: f32 = 0.0;
const BODY_COUNT: usize = 2;
const DEFAULT_FRAMES: u32 = 64;
const DEFAULT_CAMERAS: u32 = 2;
const DEFAULT_OUTPUT: &str = "smoke.ppm";
const IDENTITY_ROTATION: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
/// Object IDs in the RGBA/depth/ID output. 0 marks background.
const GROUND_ID: u32 = 1;
const CUBE_ID: u32 = 2;
const SECOND_CUBE_ID: u32 = 3;
/// Output planes: RGBA8 (4 bytes per pixel), then f32 depth and u32 object ID (4 bytes each).
const RGBA_CHANNELS: usize = 4;
const RGB_CHANNELS: usize = 3;
const WORD_BYTES: usize = 4;
/// Absolute tolerance for analytic translation and gravity cancellation, metres.
const POSITION_TOLERANCE: f32 = 1e-4;
/// Absolute tolerance on the squared quaternion norm.
const NORM_TOLERANCE: f32 = 1e-4;
/// Minimum |rotation.y| showing the nonzero yaw torque rotated the body.
const MIN_SPIN: f32 = 1e-6;
/// Absolute tolerance between RGB planes and the RGBA8 bytes divided by 255.
const PACKING_TOLERANCE: f32 = 1e-6;

struct Options {
    frames: u32,
    cameras: u32,
    output: PathBuf,
}

impl Options {
    fn parse() -> Result<Self> {
        Self::parse_from(std::env::args().skip(1))
    }

    fn parse_from(arguments: impl IntoIterator<Item = String>) -> Result<Self> {
        let mut options = Self {
            frames: DEFAULT_FRAMES,
            cameras: DEFAULT_CAMERAS,
            output: PathBuf::from(DEFAULT_OUTPUT),
        };
        let mut arguments = arguments.into_iter();
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--frames" => options.frames = arguments.next().context("--frames requires a count")?.parse()?,
                "--cameras" => options.cameras = arguments.next().context("--cameras requires a count")?.parse()?,
                "--output" => options.output = arguments.next().context("--output requires a path")?.into(),
                "--help" => {
                    println!("sim-smoke [--frames {DEFAULT_FRAMES}] [--cameras {DEFAULT_CAMERAS}] [--output {DEFAULT_OUTPUT}]");
                    std::process::exit(0);
                }
                _ => bail!("unknown argument {argument:?}"),
            }
        }
        ensure!(options.frames > 0 && options.cameras > 0, "frame and camera counts must be positive");
        Ok(options)
    }
}

/// Two cubes moving horizontally: body 0 is the unit cube, body 1 the smaller, offset one.
fn smoke_bodies() -> [BodyState; BODY_COUNT] {
    [
        BodyState {
            position: [-0.6, 0.8, 0.0, 0.0],
            velocity: [0.4, 0.0, 0.0, 0.0],
            rotation: IDENTITY_ROTATION,
            angular_velocity: [0.0; 4],
        },
        BodyState {
            position: [1.0, 0.6, -1.0, 0.0],
            velocity: [-0.2, 0.0, 0.0, 0.0],
            rotation: IDENTITY_ROTATION,
            angular_velocity: [0.0; 4],
        },
    ]
}

/// Upward force cancelling gravity, plus a yaw torque so rotation is exercised.
fn smoke_actions() -> [BodyAction; BODY_COUNT] {
    [BodyAction { force: [0.0, 9.81, 0.0, 0.0], torque: [0.0, 0.2, 0.0, 0.0] }; BODY_COUNT]
}

/// Instances in draw order: the two cubes, then the ground plane (mesh 1).
fn smoke_instances() -> [Instance; 3] {
    let mut cube = Instance::body(0, 0);
    cube.object_id = CUBE_ID;
    cube.material.color = [0.8, 0.12, 0.04, 1.0];
    let mut second_cube = Instance::body(0, 1);
    second_cube.object_id = SECOND_CUBE_ID;
    second_cube.scale = [0.7; 3];
    second_cube.material.color = [0.05, 0.35, 0.8, 1.0];
    let mut ground = Instance::static_mesh(1);
    ground.scale = [20.0, 1.0, 20.0];
    ground.object_id = GROUND_ID;
    ground.material.color = [0.2, 0.35, 0.15, 1.0];
    ground.material.checker_scale = 1.0;
    ground.material.checker_contrast = 0.35;
    [cube, second_cube, ground]
}

/// Cameras alternate between two viewpoints, both aimed at the cubes.
fn smoke_cameras(count: u32) -> Vec<Camera> {
    (0..count)
        .map(|index| Camera {
            eye: if index % 2 == 0 { Vec3::new(3.0, 2.5, 5.0) } else { Vec3::new(-3.0, 2.0, 4.0) },
            target: Vec3::new(0.0, 0.7, 0.0),
            up: Vec3::Y,
            vertical_fov_radians: 60.0_f32.to_radians(),
            near: 0.1,
            far: 100.0,
        })
        .collect()
}

fn build_renderer(gpu: &Gpu, cameras: &[Camera], instances: &[Instance]) -> Result<Renderer> {
    // SAFETY: startup uploads use the locked queue without retaining it.
    let renderer = unsafe {
        gpu.with_queue(|queue| {
            Renderer::new(
                gpu.device(),
                queue,
                RenderConfig { width: WIDTH, height: HEIGHT, ..Default::default() },
                &[MeshData::cube(), MeshData::plane()],
                instances,
                cameras,
            )
        })
    }?;
    Ok(renderer)
}

/// Host copies of the final GPU state, taken after the last wait.
struct Readback {
    bodies: [BodyState; BODY_COUNT],
    pixels: Vec<u8>,
    rgb: Vec<f32>,
    statistics: Vec<ImageStatistics>,
}

/// GPU state for one run: shared buffers, the Vulkan renderer, and the CUDA physics stage.
struct Smoke {
    gpu: Arc<Gpu>,
    physics: Physics,
    renderer: Renderer,
    bindings: RenderBindings,
    exchange: Exchange,
    state: Arc<SharedBuffer>,
    action: Arc<SharedBuffer>,
    pixels: Arc<SharedBuffer>,
    rgb: Arc<SharedBuffer>,
    statistics: Arc<SharedBuffer>,
    shape: ImageShape,
    params: StepParams,
    bodies: [BodyState; BODY_COUNT],
    actions: [BodyAction; BODY_COUNT],
    frames: u32,
    cameras: u32,
    pixel_bytes: u64,
}

impl Smoke {
    fn new(options: &Options) -> Result<Self> {
        let gpu = Gpu::new(0)?;
        let physics = Physics::load(gpu.cuda_context())?;
        let shape = ImageShape::new(WIDTH, HEIGHT, options.cameras)?;
        let params = StepParams::new(DT, UNIT_MASS, UNIT_INERTIA, NO_DAMPING, NO_DAMPING, GRAVITY)?;
        let bodies = smoke_bodies();
        let actions = smoke_actions();
        let state = SharedBuffer::new(gpu.clone(), size_of_val(&bodies) as u64, wgpu::BufferUsages::STORAGE, "body state")?;
        let action = SharedBuffer::new(gpu.clone(), size_of_val(&actions) as u64, wgpu::BufferUsages::STORAGE, "body forces")?;

        let cameras = smoke_cameras(options.cameras);
        let instances = smoke_instances();
        let renderer = build_renderer(&gpu, &cameras, &instances)?;
        let layout = renderer.output_layout();
        let pixels = SharedBuffer::new(gpu.clone(), layout.total_bytes, wgpu::BufferUsages::STORAGE, "RGBA depth IDs")?;
        let rgb = SharedBuffer::new(gpu.clone(), shape.rgb_bytes() as u64, wgpu::BufferUsages::STORAGE, "CUDA planar RGB")?;
        let statistics = SharedBuffer::new(gpu.clone(), (size_of::<ImageStatistics>() * options.cameras as usize) as u64,
                                           wgpu::BufferUsages::STORAGE, "CUDA image statistics")?;
        let bindings = renderer.bind(gpu.device(), state.buffer(), pixels.buffer(), None)?;
        let exchange = Exchange::new(gpu.clone(), vec![
            state.clone(), action.clone(), pixels.clone(), rgb.clone(), statistics.clone(),
        ])?;
        Ok(Self {
            gpu,
            physics,
            renderer,
            bindings,
            exchange,
            state,
            action,
            pixels,
            rgb,
            statistics,
            shape,
            params,
            bodies,
            actions,
            frames: options.frames,
            cameras: options.cameras,
            pixel_bytes: layout.total_bytes,
        })
    }

    /// Startup upload only. The host arrays stay alive through the following wait.
    fn upload_initial_state(&mut self) -> Result<()> {
        let encoder = self.gpu.device().create_command_encoder(&Default::default());
        // SAFETY: one Exchange owns all shared allocations, with no other submissions;
        // every CUDA access uses its stream and buffers outlive all queued operations.
        unsafe {
            self.exchange.cycle(encoder, || {
                cuda_core::memcpy_htod_async(self.state.device_ptr(), self.bodies.as_ptr(), self.bodies.len(), self.gpu.cuda_stream())?;
                cuda_core::memcpy_htod_async(self.action.device_ptr(), self.actions.as_ptr(), self.actions.len(), self.gpu.cuda_stream())?;
                Ok(())
            })?;
        }
        self.gpu.wait_idle()
    }

    /// Timed loop: render, then CUDA preprocess and physics, handed off through the Exchange.
    /// No host wait per frame; one wait closes the batch.
    fn run_frames(&mut self) -> Result<Duration> {
        let pixel_pointer = self.pixels.device_ptr() as *const u8;
        let rgb_pointer = self.rgb.device_ptr() as *mut f32;
        let state_pointer = self.state.device_ptr() as *mut BodyState;
        let action_pointer = self.action.device_ptr() as *const BodyAction;
        let body_count = self.bodies.len() as u32;
        let started = Instant::now();
        for _ in 0..self.frames {
            let mut encoder = self.gpu.device().create_command_encoder(&Default::default());
            self.renderer.render(&mut encoder, &self.bindings);
            // SAFETY: render → CUDA → render ownership is serialized by Exchange.
            // Physics updates feed the NEXT render; no host state is read or staged.
            unsafe {
                self.exchange.cycle(encoder, || {
                    self.physics.preprocess_rgba8(self.gpu.cuda_stream(), pixel_pointer, rgb_pointer, self.shape)?;
                    self.physics.step(self.gpu.cuda_stream(), state_pointer, action_pointer, body_count, self.params)?;
                    Ok(())
                })?;
            }
        }
        // One batch-boundary wait, never a per-frame host wait.
        self.gpu.wait_idle()?;
        Ok(started.elapsed())
    }

    /// Explicit inspection phase, outside the timed loop. Host destinations stay alive until
    /// wait_idle completes both APIs' queued work.
    fn read_back(&mut self) -> Result<Readback> {
        let rgb_pointer = self.rgb.device_ptr() as *mut f32;
        let stats_pointer = self.statistics.device_ptr() as *mut ImageStatistics;
        let mut readback = Readback {
            bodies: self.bodies,
            pixels: vec![0_u8; self.pixel_bytes as usize],
            rgb: vec![0.0_f32; self.shape.rgb_bytes() / size_of::<f32>()],
            statistics: vec![ImageStatistics::default(); self.cameras as usize],
        };
        let encoder = self.gpu.device().create_command_encoder(&Default::default());
        // SAFETY: the same Exchange serializes these copies after the last frame; the host
        // destinations above outlive the wait_idle below.
        unsafe {
            self.exchange.cycle(encoder, || {
                self.physics.image_statistics(self.gpu.cuda_stream(), rgb_pointer, stats_pointer, self.shape)?;
                cuda_core::memcpy_dtoh_async(readback.bodies.as_mut_ptr(), self.state.device_ptr(), readback.bodies.len(), self.gpu.cuda_stream())?;
                cuda_core::memcpy_dtoh_async(readback.pixels.as_mut_ptr(), self.pixels.device_ptr(), readback.pixels.len(), self.gpu.cuda_stream())?;
                cuda_core::memcpy_dtoh_async(readback.rgb.as_mut_ptr(), self.rgb.device_ptr(), readback.rgb.len(), self.gpu.cuda_stream())?;
                cuda_core::memcpy_dtoh_async(readback.statistics.as_mut_ptr(), self.statistics.device_ptr(), readback.statistics.len(), self.gpu.cuda_stream())?;
                Ok(())
            })?;
        }
        self.gpu.wait_idle()?;
        Ok(readback)
    }
}

fn main() -> Result<()> {
    let options = Options::parse()?;
    let mut smoke = Smoke::new(&options)?;
    smoke.upload_initial_state()?;
    let elapsed = smoke.run_frames()?;
    let readback = smoke.read_back()?;
    verify(&smoke.bodies, &readback, options.frames, options.cameras)?;
    save_ppm(&options.output, &readback.pixels[..(WIDTH * HEIGHT * 4) as usize])?;
    println!("PASS: {} Vulkan/CUDA handoffs; {} cameras at {}x{}; {:.2} ms total ({:.1} camera frames/s)",
             options.frames, options.cameras, WIDTH, HEIGHT, elapsed.as_secs_f64() * 1000.0,
             f64::from(options.frames) * f64::from(options.cameras) / elapsed.as_secs_f64());
    println!("PASS: analytic body translation, normalized rotation, every RGBA→NCHW pixel, metric depth and object IDs");
    println!("Final camera image: {}", options.output.display());
    Ok(())
}

/// Checks every invariant of the run; the first violated one is returned.
fn verify(initial: &[BodyState], readback: &Readback, frames: u32, cameras: u32) -> Result<()> {
    verify_bodies(initial, &readback.bodies, frames)?;
    let pixels_per_camera = (WIDTH * HEIGHT) as usize;
    for camera in 0..cameras as usize {
        verify_channel_packing(readback, camera, pixels_per_camera)?;
        verify_statistics(&readback.statistics[camera], pixels_per_camera)?;
    }
    verify_object_ids(&readback.pixels, pixels_per_camera * cameras as usize)
}

fn verify_bodies(initial: &[BodyState], final_bodies: &[BodyState], frames: u32) -> Result<()> {
    for (before, after) in initial.iter().zip(final_bodies) {
        let expected_x = before.position[0] + before.velocity[0] * DT * frames as f32;
        ensure!((after.position[0] - expected_x).abs() < POSITION_TOLERANCE, "CUDA translation differs from analytic integration");
        ensure!((after.position[1] - before.position[1]).abs() < POSITION_TOLERANCE, "gravity cancellation failed");
        let norm = after.rotation.iter().map(|v| v * v).sum::<f32>();
        ensure!(norm.is_finite() && (norm - 1.0).abs() < NORM_TOLERANCE, "invalid CUDA quaternion");
        ensure!(after.rotation[1].abs() > MIN_SPIN, "nonzero torque did not rotate the body");
    }
    Ok(())
}

/// The f32 RGB planes must equal the RGBA8 channel bytes divided by 255, for one camera.
fn verify_channel_packing(readback: &Readback, camera: usize, pixels_per_camera: usize) -> Result<()> {
    for pixel in 0..pixels_per_camera {
        for channel in 0..RGB_CHANNELS {
            let rgba_index = (camera * pixels_per_camera + pixel) * RGBA_CHANNELS + channel;
            let source = readback.pixels[rgba_index] as f32 / 255.0;
            let plane_index = camera * pixels_per_camera * RGB_CHANNELS + channel * pixels_per_camera + pixel;
            let actual = readback.rgb[plane_index];
            ensure!(actual.is_finite() && (actual - source).abs() < PACKING_TOLERANCE, "CUDA channel packing mismatch");
        }
    }
    Ok(())
}

fn verify_statistics(stat: &ImageStatistics, pixels_per_camera: usize) -> Result<()> {
    ensure!(stat.pixel_count == pixels_per_camera as u32, "CUDA statistics lost pixels");
    ensure!(stat.mean_luminance.is_finite() && stat.max_luminance > stat.min_luminance,
            "rendered camera has no visible scene variation");
    Ok(())
}

/// Visible pixels (object ID != 0) need positive finite depth; the ground and a cube must appear.
fn verify_object_ids(pixels: &[u8], total_pixels: usize) -> Result<()> {
    let depth_offset = total_pixels * WORD_BYTES;
    let ids_offset = total_pixels * 2 * WORD_BYTES;
    let mut ground_pixels = 0_usize;
    let mut cube_pixels = 0_usize;
    for pixel in 0..total_pixels {
        let id = u32::from_le_bytes(pixels[ids_offset + pixel * WORD_BYTES..ids_offset + (pixel + 1) * WORD_BYTES].try_into()?);
        if id == 0 { continue; }
        let depth = f32::from_le_bytes(pixels[depth_offset + pixel * WORD_BYTES..depth_offset + (pixel + 1) * WORD_BYTES].try_into()?);
        ensure!(depth.is_finite() && depth > 0.0, "invalid optical-Z depth for visible geometry");
        if id == GROUND_ID { ground_pixels += 1; }
        if id == CUBE_ID || id == SECOND_CUBE_ID { cube_pixels += 1; }
    }
    ensure!(ground_pixels > 0 && cube_pixels > 0, "expected ground and moving meshes are not visible");
    Ok(())
}

/// Writes the RGB channels of RGBA8 pixels as a binary PPM (P6), dropping alpha.
fn save_ppm(path: &Path, rgba: &[u8]) -> Result<()> {
    let mut data = Vec::with_capacity((WIDTH * HEIGHT) as usize * RGB_CHANNELS);
    for pixel in rgba.chunks_exact(RGBA_CHANNELS) {
        data.extend_from_slice(&pixel[..RGB_CHANNELS]);
    }
    let mut file = fs::File::create(path)?;
    write!(file, "P6\n{WIDTH} {HEIGHT}\n255\n")?;
    file.write_all(&data)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|argument| argument.to_string()).collect()
    }

    #[test]
    fn options_parse_flags_and_keep_other_defaults() {
        let options = Options::parse_from(args(&["--frames", "8", "--output", "out.ppm"])).unwrap();
        assert_eq!((options.frames, options.cameras), (8, DEFAULT_CAMERAS));
        assert_eq!(options.output, PathBuf::from("out.ppm"));
    }

    #[test]
    fn options_reject_zero_counts_and_unknown_flags() {
        assert!(Options::parse_from(args(&["--frames", "0"])).is_err());
        assert!(Options::parse_from(args(&["--cameras", "0"])).is_err());
        assert!(Options::parse_from(args(&["--bogus"])).is_err());
    }

    #[test]
    fn body_check_accepts_analytic_translation_and_rejects_drift() {
        let initial = smoke_bodies();
        let frames = 16;
        let mut after = initial;
        for (state, before) in after.iter_mut().zip(initial) {
            state.position[0] = before.position[0] + before.velocity[0] * DT * frames as f32;
            state.rotation = [0.0, 0.1, 0.0, (1.0_f32 - 0.01).sqrt()];
        }
        assert!(verify_bodies(&initial, &after, frames).is_ok());
        after[0].position[0] += 0.01;
        assert!(verify_bodies(&initial, &after, frames).is_err());
    }

    fn write_word(pixels: &mut [u8], plane_offset: usize, pixel: usize, word: [u8; 4]) {
        let at = plane_offset + pixel * WORD_BYTES;
        pixels[at..at + WORD_BYTES].copy_from_slice(&word);
    }

    #[test]
    fn object_ids_require_positive_depth_on_visible_pixels() {
        let total = 3;
        let depth_offset = total * WORD_BYTES;
        let ids_offset = total * 2 * WORD_BYTES;
        let mut pixels = vec![0_u8; total * 3 * WORD_BYTES];
        write_word(&mut pixels, depth_offset, 0, 2.0_f32.to_le_bytes());
        write_word(&mut pixels, ids_offset, 0, GROUND_ID.to_le_bytes());
        write_word(&mut pixels, depth_offset, 1, 3.0_f32.to_le_bytes());
        write_word(&mut pixels, ids_offset, 1, CUBE_ID.to_le_bytes());
        assert!(verify_object_ids(&pixels, total).is_ok());
        write_word(&mut pixels, depth_offset, 1, (-1.0_f32).to_le_bytes());
        assert!(verify_object_ids(&pixels, total).is_err());
    }

    #[test]
    fn ppm_writes_header_and_drops_alpha() {
        let pixel_count = (WIDTH * HEIGHT) as usize;
        let rgba: Vec<u8> = (0..pixel_count).flat_map(|index| [index as u8, 7, 9, 255]).collect();
        let path = std::env::temp_dir().join(format!("sim-smoke-{}.ppm", std::process::id()));
        save_ppm(&path, &rgba).unwrap();
        let bytes = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        let header = format!("P6\n{WIDTH} {HEIGHT}\n255\n");
        assert!(bytes.starts_with(header.as_bytes()));
        let body = &bytes[header.len()..];
        assert_eq!(body.len(), pixel_count * RGB_CHANNELS);
        assert_eq!(&body[..6], &[0, 7, 9, 1, 7, 9]);
    }
}

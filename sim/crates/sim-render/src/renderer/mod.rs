// SPDX-License-Identifier: MIT OR Apache-2.0
//! Batched GPU renderer: frustum culling, one multi-camera raster pass, and a pack pass that
//! writes RGBA, optical depth, and object ID into one camera-major output buffer.
mod abi;
mod atlas;
mod output;
mod pipelines;
mod scene;

use std::num::NonZeroU64;

use anyhow::{Result, ensure};
use bytemuck::Pod;
use wgpu::util::DeviceExt;

use crate::{Camera, CameraGpu, Instance, MeshData, OutputLayout, RenderConfig};

use self::abi::{
    COUNT_BYTES, CullParams, DrawInfo, GpuInstance, Globals, INDIRECT_COMMAND_BYTES, PACK_WORKGROUP_EDGE, PIXEL_BYTES,
    TextureInfo,
};
use self::atlas::{Atlas, Target};
use self::output::output_layout;
use self::pipelines::{OBJECT_ID_FORMAT, OPTICAL_DEPTH_FORMAT, COLOR_FORMAT, RASTER_DEPTH_FORMAT};
use self::scene::{ImageAtlas, body_binding_bytes, gather, validate_instances};

/// Timestamps written by `Renderer::render_timed`: cull begin/end, camera pass begin/end,
/// pack begin/end.
pub const RENDER_TIMESTAMPS: u32 = 6;
const CULL_TIMESTAMPS: (u32, u32) = (0, 1);
const CAMERA_TIMESTAMPS: (u32, u32) = (2, 3);
const PACK_TIMESTAMPS: (u32, u32) = (4, 5);

/// Packed output is indexed in 32-bit words, so its byte size must fit a u32 word count.
const OUTPUT_WORD_BYTES: u64 = 4;
/// Sentinel bytes of the 1x1 white texel that every untextured draw samples.
const WHITE_TEXEL: [u8; 4] = [255; 4];
const ATLAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Persistent bindings to one body/output/camera buffer set. Create one per
/// externally synchronized ring-buffer slot, not once per frame. Bind groups
/// retain the buffers. Do not destroy the underlying external allocations while
/// bindings or submitted GPU work still reference them.
pub struct RenderBindings {
    cameras: Vec<wgpu::BindGroup>,
    pack: wgpu::BindGroup,
    cull: wgpu::BindGroup,
}

pub struct Renderer {
    config: RenderConfig,
    output: OutputLayout,
    render_pipeline: wgpu::RenderPipeline,
    render_layout: wgpu::BindGroupLayout,
    pack_pipeline: wgpu::ComputePipeline,
    pack_layout: wgpu::BindGroupLayout,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    draws: wgpu::Buffer,
    draw_count: u32,
    indirect: wgpu::Buffer,
    cull_pipeline: wgpu::ComputePipeline,
    cull_layout: wgpu::BindGroupLayout,
    texture_pixels: wgpu::TextureView,
    texture_info: wgpu::Buffer,
    instances: wgpu::Buffer,
    cameras: wgpu::Buffer,
    globals: Vec<wgpu::Buffer>,
    body_binding_bytes: u64,
    tiles: Atlas,
    atlas_grid: wgpu::Buffer,
    cull_params: wgpu::Buffer,
    counts: wgpu::Buffer,
    scene_triangles: u64,
    color: Target,
    optical_depth: Target,
    object_id: Target,
    raster_depth: Target,
}

impl Renderer {
    /// Upload immutable scene resources and preallocate all batch attachments.
    /// Requires INDIRECT_FIRST_INSTANCE and indirect execution support.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: RenderConfig,
        meshes: &[MeshData],
        instances: &[Instance],
        cameras: &[Camera],
    ) -> Result<Self> {
        ensure!(
            device.features().contains(wgpu::Features::INDIRECT_FIRST_INSTANCE | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
            "renderer requires INDIRECT_FIRST_INSTANCE and MULTI_DRAW_INDIRECT_COUNT"
        );
        let limits = device.limits();
        let (tiles, output) = validate_target(&limits, config, cameras.len())?;
        let camera_count = output.cameras;
        let body_binding_bytes = validate_scene_inputs(&limits, meshes, instances, camera_count)?;
        let scene = gather(meshes, instances)?;

        let draw_count = u32::try_from(scene.draws.len())?;
        let indirect_bytes = u64::from(draw_count) * u64::from(camera_count) * INDIRECT_COMMAND_BYTES;
        for (label, bytes) in [
            ("draws", scene.draws.len() as u64 * size_of::<DrawInfo>() as u64),
            ("indirect", indirect_bytes),
            ("texture descriptors", scene.textures.len() as u64 * size_of::<TextureInfo>() as u64),
        ] {
            ensure!(bytes <= limits.max_storage_buffer_binding_size && bytes <= limits.max_buffer_size,
                "{label} exceeds device storage limits");
        }

        let vertices = upload(device, "scene vertices", &scene.vertices, wgpu::BufferUsages::VERTEX);
        let indices = upload(device, "scene indices", &scene.indices, wgpu::BufferUsages::INDEX);
        let draws = upload(device, "scene draw bounds", &scene.draws, wgpu::BufferUsages::STORAGE);
        let indirect = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persistent culled draw commands"),
            size: indirect_bytes,
            // COPY_SRC: the profiler reads the culled commands back on request.
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("culled draw counts per camera"),
            size: u64::from(camera_count) * COUNT_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let texture_pixels = upload_base_color_atlas(device, queue, &scene.images, limits.max_texture_dimension_2d)?;
        let texture_info = upload(device, "base-color image descriptors", &scene.textures, wgpu::BufferUsages::STORAGE);
        let instances = upload(device, "scene instances", &scene.instances, wgpu::BufferUsages::STORAGE);
        let camera_data: Vec<CameraGpu> = cameras
            .iter()
            .map(|camera| camera.gpu(config.width as f32 / config.height as f32))
            .collect();
        let camera_buffer = upload(device, "scene cameras", &camera_data, wgpu::BufferUsages::STORAGE);
        let globals = (0..camera_count)
            .map(|camera_index| {
                let data = Globals::new(&config.lighting, camera_index);
                upload(device, "camera lighting", &[data], wgpu::BufferUsages::UNIFORM)
            })
            .collect();
        let (render_pipeline, render_layout) = pipelines::mesh_pipeline(device);
        let (cull_pipeline, cull_layout) = pipelines::cull_pipeline(device);
        let (pack_pipeline, pack_layout) = pipelines::pack_pipeline(device, output.total_bytes);

        Ok(Self {
            config,
            output,
            render_pipeline,
            render_layout,
            pack_pipeline,
            pack_layout,
            vertices,
            indices,
            draws,
            draw_count,
            indirect,
            cull_pipeline,
            cull_layout,
            texture_pixels,
            texture_info,
            instances,
            cameras: camera_buffer,
            globals,
            body_binding_bytes,
            tiles,
            atlas_grid: upload(device, "camera atlas grid", &[tiles], wgpu::BufferUsages::UNIFORM),
            cull_params: upload(
                device,
                "cull parameters",
                &[CullParams { tile_height: config.height as f32, lod_pixels: config.lod_pixels, _pad: [0.0; 2] }],
                wgpu::BufferUsages::UNIFORM,
            ),
            counts,
            scene_triangles: scene.scene_triangles,
            color: Target::new(device, tiles, COLOR_FORMAT),
            optical_depth: Target::new(device, tiles, OPTICAL_DEPTH_FORMAT),
            object_id: Target::new(device, tiles, OBJECT_ID_FORMAT),
            raster_depth: Target::new(device, tiles, RASTER_DEPTH_FORMAT),
        })
    }

    pub fn output_layout(&self) -> OutputLayout {
        self.output
    }

    /// Number of chunk draws per camera before culling.
    pub fn draw_count(&self) -> u32 {
        self.draw_count
    }

    /// Full-detail triangles of the whole scene.
    pub fn scene_triangles(&self) -> u64 {
        self.scene_triangles
    }

    /// Culled indexed-indirect commands of the last render: camera c's visible commands are the
    /// first `counts[c]` of its `draw_count` records (five u32 each: index count, instance count,
    /// first index, base vertex, first instance), in draw order.
    pub fn indirect(&self) -> &wgpu::Buffer {
        &self.indirect
    }

    /// Visible command count per camera (u32) of the last render.
    pub fn counts(&self) -> &wgpu::Buffer {
        &self.counts
    }

    /// Bind persistent resources once. Buffers must belong to this device and
    /// have STORAGE usage. `states` uses the documented BodyState64 ABI (at least
    /// one element even for an all-static scene). Output may additionally have
    /// COPY_SRC/COPY_DST for an explicit diagnostic, but never needs MAP_READ.
    /// Optional external cameras are an array of CameraGpu with this batch size.
    /// The producer must synchronize writes before rendering; do not concurrently
    /// write any bound resource from CUDA or another queue.
    pub fn bind(
        &self,
        device: &wgpu::Device,
        states: &wgpu::Buffer,
        output: &wgpu::Buffer,
        cameras: Option<&wgpu::Buffer>,
    ) -> Result<RenderBindings> {
        let cameras = cameras.unwrap_or(&self.cameras);
        let camera_bytes = u64::from(self.output.cameras) * size_of::<CameraGpu>() as u64;
        for (name, buffer, bytes) in [
            ("body state", states, self.body_binding_bytes),
            ("output", output, self.output.total_bytes),
            ("camera", cameras, camera_bytes),
        ] {
            ensure!(buffer.usage().contains(wgpu::BufferUsages::STORAGE), "{name} buffer requires STORAGE usage");
            ensure!(buffer.size() >= bytes, "{name} buffer is smaller than the binding layout ({bytes} bytes)");
        }
        let camera_bindings = self
            .globals
            .iter()
            .map(|globals| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sim-render camera bindings"),
                    layout: &self.render_layout,
                    entries: &[
                        buffer_entry(0, states, self.body_binding_bytes),
                        wgpu::BindGroupEntry { binding: 1, resource: self.instances.as_entire_binding() },
                        buffer_entry(2, cameras, camera_bytes),
                        wgpu::BindGroupEntry { binding: 3, resource: globals.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&self.texture_pixels),
                        },
                        wgpu::BindGroupEntry { binding: 5, resource: self.texture_info.as_entire_binding() },
                    ],
                })
            })
            .collect();
        let pack = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sim-render output bindings"),
            layout: &self.pack_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&self.color.view) },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.optical_depth.view),
                },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.object_id.view) },
                buffer_entry(3, output, self.output.total_bytes),
                wgpu::BindGroupEntry { binding: 4, resource: self.atlas_grid.as_entire_binding() },
            ],
        });
        let cull = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sim-render culling bindings"),
            layout: &self.cull_layout,
            entries: &[
                buffer_entry(0, states, self.body_binding_bytes),
                wgpu::BindGroupEntry { binding: 1, resource: self.instances.as_entire_binding() },
                buffer_entry(2, cameras, camera_bytes),
                wgpu::BindGroupEntry { binding: 3, resource: self.draws.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.indirect.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.cull_params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.counts.as_entire_binding() },
            ],
        });
        Ok(RenderBindings { cameras: camera_bindings, pack, cull })
    }

    /// Record all camera draws and one texture-to-contiguous-buffer compute pass.
    /// `bindings` must have been created by this renderer. There are no per-frame
    /// host vectors, resource creations, queue writes, submissions, or readbacks.
    pub fn render(&self, encoder: &mut wgpu::CommandEncoder, bindings: &RenderBindings) {
        self.render_timed(encoder, bindings, None);
    }

    /// `render` with pass timestamps written into `timestamps` (TIMESTAMP_QUERY, at least
    /// RENDER_TIMESTAMPS entries): cull begin/end, camera pass begin/end, pack begin/end.
    pub fn render_timed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &RenderBindings,
        timestamps: Option<&wgpu::QuerySet>,
    ) {
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sim-render spatial culling"),
                timestamp_writes: compute_timestamps(timestamps, CULL_TIMESTAMPS),
            });
            pass.set_pipeline(&self.cull_pipeline);
            pass.set_bind_group(0, &bindings.cull, &[]);
            // One workgroup per camera: cull, prefix-sum and compact its visible commands.
            pass.dispatch_workgroups(1, self.output.cameras, 1);
        }
        let background = self.config.background;
        let attachments = [
            Some(color_attachment(
                &self.color.view,
                wgpu::Color { r: background[0], g: background[1], b: background[2], a: background[3] },
            )),
            Some(color_attachment(&self.optical_depth.view, wgpu::Color::TRANSPARENT)),
            Some(color_attachment(&self.object_id.view, wgpu::Color::TRANSPARENT)),
        ];
        {
            // Every camera draws into its own atlas tile (viewport + scissor) of one render pass.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sim-render cameras"),
                color_attachments: &attachments,
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.raster_depth.view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: timestamps.map(|query_set| wgpu::RenderPassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(CAMERA_TIMESTAMPS.0),
                    end_of_pass_write_index: Some(CAMERA_TIMESTAMPS.1),
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.render_pipeline);
            pass.set_vertex_buffer(0, self.vertices.slice(..));
            pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
            let (tile_width, tile_height) = (self.tiles.tile_width, self.tiles.tile_height);
            for (camera_index, camera) in bindings.cameras.iter().enumerate() {
                let camera_index = camera_index as u32;
                let (x, y) = self.tiles.origin(camera_index);
                pass.set_bind_group(0, camera, &[]);
                pass.set_viewport(x as f32, y as f32, tile_width as f32, tile_height as f32, 0.0, 1.0);
                pass.set_scissor_rect(x, y, tile_width, tile_height);
                pass.multi_draw_indexed_indirect_count(
                    &self.indirect,
                    u64::from(camera_index) * u64::from(self.draw_count) * INDIRECT_COMMAND_BYTES,
                    &self.counts,
                    u64::from(camera_index) * COUNT_BYTES,
                    self.draw_count,
                );
            }
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sim-render contiguous output"),
            timestamp_writes: compute_timestamps(timestamps, PACK_TIMESTAMPS),
        });
        pass.set_pipeline(&self.pack_pipeline);
        pass.set_bind_group(0, &bindings.pack, &[]);
        pass.dispatch_workgroups(
            self.output.width.div_ceil(PACK_WORKGROUP_EDGE),
            self.output.height.div_ceil(PACK_WORKGROUP_EDGE),
            self.output.cameras,
        );
    }
}

/// Checks the target: dimensions, camera tiling, dispatch limits, and output storage. Returns the
/// camera atlas and output layout.
fn validate_target(limits: &wgpu::Limits, config: RenderConfig, camera_len: usize) -> Result<(Atlas, OutputLayout)> {
    ensure!(config.width > 0 && config.height > 0, "render dimensions must be nonzero");
    ensure!(config.lod_pixels.is_finite() && config.lod_pixels >= 0.0,
        "level-of-detail budget must be finite and nonnegative");
    let max_dimension = limits.max_texture_dimension_2d;
    ensure!(config.width <= max_dimension && config.height <= max_dimension,
        "render dimensions exceed device texture limits");
    let camera_count = u32::try_from(camera_len)?;
    ensure!(camera_count > 0, "renderer needs at least one camera");
    let atlas = Atlas::new(config.width, config.height, camera_count, max_dimension)?;
    let max_workgroups = limits.max_compute_workgroups_per_dimension;
    ensure!(config.width.div_ceil(PACK_WORKGROUP_EDGE) <= max_workgroups
        && config.height.div_ceil(PACK_WORKGROUP_EDGE) <= max_workgroups
        && camera_count <= max_workgroups,
        "render dimensions exceed packing dispatch limits");
    let output = output_layout(config.width, config.height, camera_count)?;
    ensure!(output.total_bytes <= limits.max_storage_buffer_binding_size
        && output.total_bytes <= limits.max_buffer_size
        && output.total_bytes / OUTPUT_WORD_BYTES <= u64::from(u32::MAX),
        "packed output exceeds device storage limits");
    Ok((atlas, output))
}

/// Checks the scene and batch against device storage limits. Returns the body binding size.
fn validate_scene_inputs(
    limits: &wgpu::Limits,
    meshes: &[MeshData],
    instances: &[Instance],
    camera_count: u32,
) -> Result<u64> {
    let max_binding = limits.max_storage_buffer_binding_size;
    ensure!(!meshes.is_empty() && !instances.is_empty(), "scene must contain meshes and instances");
    let instance_count = u32::try_from(instances.len())?;
    ensure!(u64::from(instance_count) * size_of::<GpuInstance>() as u64 <= max_binding,
        "instances exceed device storage limits");
    ensure!(u64::from(camera_count) * size_of::<CameraGpu>() as u64 <= max_binding,
        "cameras exceed device storage limits");
    validate_instances(meshes.len(), instances, camera_count)?;
    let body_bytes = body_binding_bytes(instances);
    ensure!(body_bytes <= max_binding, "body indices exceed device storage limits");
    Ok(body_bytes)
}

/// Uploads the base-color atlas: a white texel at row 0 and every placed image at its row.
fn upload_base_color_atlas(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    images: &ImageAtlas,
    max_dimension: u32,
) -> Result<wgpu::TextureView> {
    ensure!(images.width <= max_dimension && images.height <= max_dimension,
        "base-color image atlas exceeds texture dimensions");
    let atlas = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("base-color sRGB image atlas"),
        size: wgpu::Extent3d { width: images.width, height: images.height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: ATLAS_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    write_atlas_rows(queue, &atlas, 0, 1, 1, &WHITE_TEXEL);
    for (image, row) in &images.placements {
        write_atlas_rows(queue, &atlas, *row, image.width, image.height, &image.rgba8);
    }
    Ok(atlas.create_view(&wgpu::TextureViewDescriptor::default()))
}

fn write_atlas_rows(queue: &wgpu::Queue, atlas: &wgpu::Texture, row: u32, width: u32, height: u32, rgba8: &[u8]) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: atlas,
            mip_level: 0,
            origin: wgpu::Origin3d { x: 0, y: row, z: 0 },
            aspect: wgpu::TextureAspect::All,
        },
        rgba8,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * PIXEL_BYTES as u32),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
}

fn compute_timestamps(
    timestamps: Option<&wgpu::QuerySet>,
    (begin, end): (u32, u32),
) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
    timestamps.map(|query_set| wgpu::ComputePassTimestampWrites {
        query_set,
        beginning_of_pass_write_index: Some(begin),
        end_of_pass_write_index: Some(end),
    })
}

fn upload<T: Pod>(device: &wgpu::Device, label: &str, data: &[T], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage,
    })
}

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer, bytes: u64) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: NonZeroU64::new(bytes),
        }),
    }
}

fn color_attachment(view: &wgpu::TextureView, clear: wgpu::Color) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store },
    }
}

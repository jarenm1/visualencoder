//! Imports GLB scenes into render chunks and collision triangles.
//!
//! Triangles are binned by X/Z centroid and material, so each chunk shares one material and one
//! draw. Collision triangles keep the imported geometry exactly.
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use anyhow::{Context, Result, ensure};
use glam::{Mat3, Mat4, Vec3};
use sim_render::{BaseColorImage, BaseColorTexture, MeshData, MeshMaterial, MeshVertex, WrapMode};
use sim_state::collision::Triangle;

use crate::bvh::lane;

/// Triangle-centroid bin size in X/Z metres.
const CHUNK_METRES: f32 = 16.0;
/// Alpha written for formats without an alpha channel.
const OPAQUE_ALPHA: u8 = u8::MAX;
/// Maps a 16-bit channel to 8 bits: 65535 / 257 = 255.
const U16_TO_U8_DIVISOR: u16 = 257;
/// Below this |det| a node transform is treated as degenerate.
const MIN_DETERMINANT: f32 = 1e-12;

/// GLB files in `assets/city` with the collision class of their triangles.
pub(crate) const ASSETS: [(&str, &str); 6] = [
    ("building.glb", "building"),
    ("vegetation.glb", "vegetation"),
    ("vehicle.glb", "vehicle"),
    ("road.glb", "road"),
    ("prop.glb", "prop"),
    ("ground.glb", "ground"),
];

/// Material state that must match for two triangles to share a chunk.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct MaterialKey {
    factor: [u32; 4],
    metallic: u32,
    roughness: u32,
    /// 1-based index into the importer's images; 0 for untextured.
    image: usize,
    sampler: [u32; 3],
    double_sided: bool,
}

struct Chunk {
    mesh: MeshData,
    /// Import-wide vertex serial (`first vertex + index`) to chunk-local vertex index.
    vertices: HashMap<u64, u32>,
}

/// Material key and render material of one primitive, shared by all its faces.
struct Surface {
    key: MaterialKey,
    material: MeshMaterial,
}

/// World transform of a node. Points use `world`, normals use the inverse transpose of its linear
/// part, and mirrored transforms reverse triangle winding.
struct Placement {
    world: Mat4,
    normal_transform: Mat3,
    mirrored: bool,
}

#[derive(Default)]
pub(crate) struct Importer {
    chunks: BTreeMap<(i32, i32, MaterialKey), Chunk>,
    images: Vec<Arc<BaseColorImage>>,
    triangles: Vec<Triangle>,
    vertex_serial: u64,
}

impl Importer {
    /// Imports one self-contained GLB. Images and buffers are embedded, so its bytes are its full
    /// content for the provenance fingerprint.
    pub(crate) fn import_glb(&mut self, bytes: &[u8], name: &str, class: u32) -> Result<()> {
        let (document, buffers, images) = gltf::import_slice(bytes).with_context(|| format!("importing {name}"))?;
        let images = images.into_iter().map(|data| self.image(data)).collect::<Result<Vec<_>>>()?;
        let scene = document.default_scene().or_else(|| document.scenes().next()).context("GLB lacks a scene")?;
        for node in scene.nodes() {
            self.node(node, Mat4::IDENTITY, &buffers, &images, class)?;
        }
        Ok(())
    }

    /// Render chunks in key order, and the collision triangles in import order.
    pub(crate) fn finish(self) -> (Vec<(MaterialKey, MeshData)>, Vec<Triangle>) {
        let chunks = self.chunks.into_iter().map(|((_, _, key), chunk)| (key, chunk.mesh)).collect();
        (chunks, self.triangles)
    }

    fn image(&mut self, data: gltf::image::Data) -> Result<Arc<BaseColorImage>> {
        let rgba8 = to_rgba8(&data);
        if let Some(image) = self
            .images
            .iter()
            .find(|image| image.width == data.width && image.height == data.height && image.rgba8 == rgba8)
        {
            return Ok(image.clone());
        }
        let image = Arc::new(BaseColorImage { width: data.width, height: data.height, rgba8 });
        self.images.push(image.clone());
        Ok(image)
    }

    fn image_index(&self, image: &Arc<BaseColorImage>) -> usize {
        // 0 means untextured; placed images are 1-based.
        self.images.iter().position(|candidate| Arc::ptr_eq(candidate, image)).unwrap() + 1
    }

    fn node(
        &mut self,
        node: gltf::Node<'_>,
        parent: Mat4,
        buffers: &[gltf::buffer::Data],
        images: &[Arc<BaseColorImage>],
        class: u32,
    ) -> Result<()> {
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        let linear = Mat3::from_mat4(world);
        ensure!(world.is_finite() && linear.determinant().abs() > MIN_DETERMINANT, "invalid GLB node transform");
        let placement = Placement {
            world,
            normal_transform: linear.inverse().transpose(),
            mirrored: linear.determinant() < 0.0,
        };
        if let Some(mesh) = node.mesh() {
            for primitive in mesh.primitives() {
                self.primitive(&primitive, &placement, buffers, images, class)?;
            }
        }
        for child in node.children() {
            self.node(child, world, buffers, images, class)?;
        }
        Ok(())
    }

    fn primitive(
        &mut self,
        primitive: &gltf::Primitive<'_>,
        placement: &Placement,
        buffers: &[gltf::buffer::Data],
        images: &[Arc<BaseColorImage>],
        class: u32,
    ) -> Result<()> {
        ensure!(primitive.mode() == gltf::mesh::Mode::Triangles, "city primitive is not triangles");
        let source = primitive.material();
        ensure!(source.alpha_mode() == gltf::material::AlphaMode::Opaque, "city material is not opaque");
        let pbr = source.pbr_metallic_roughness();
        let texture = base_color_texture(pbr.base_color_texture(), images)?;
        let image = texture.as_ref().map_or(0, |texture| self.image_index(&texture.image));
        let sampler = texture
            .as_ref()
            .map_or([0; 3], |texture| [texture.wrap_u as u32, texture.wrap_v as u32, texture.linear as u32]);
        let material = MeshMaterial {
            base_color_factor: pbr.base_color_factor(),
            base_color_texture: texture,
            metallic_factor: pbr.metallic_factor(),
            roughness_factor: pbr.roughness_factor(),
            double_sided: source.double_sided(),
        };
        let key = MaterialKey {
            factor: material.base_color_factor.map(f32::to_bits),
            metallic: material.metallic_factor.to_bits(),
            roughness: material.roughness_factor.to_bits(),
            image,
            sampler,
            double_sided: material.double_sided,
        };

        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()].0));
        let positions: Vec<_> = reader.read_positions().context("primitive lacks positions")?.collect();
        let normals: Vec<_> = reader.read_normals().context("primitive lacks normals")?.collect();
        let uvs = reader.read_tex_coords(0).map(|uvs| uvs.into_f32().collect::<Vec<_>>());
        ensure!(
            normals.len() == positions.len() && uvs.as_ref().is_none_or(|uvs| uvs.len() == positions.len()),
            "inconsistent vertex attributes"
        );
        ensure!(material.base_color_texture.is_none() || uvs.is_some(), "textured primitive lacks UVs");
        // COLOR_0 is deliberately not read: these assets encode class and variant metadata in R/G
        // rather than a surface reflectance.
        let vertices: Vec<MeshVertex> = positions
            .iter()
            .zip(&normals)
            .enumerate()
            .map(|(index, (position, normal))| MeshVertex {
                position: placement.world.transform_point3(Vec3::from_array(*position)).to_array(),
                normal: (placement.normal_transform * Vec3::from_array(*normal)).normalize_or_zero().to_array(),
                uv: uvs.as_ref().map_or([0.0; 2], |uvs| uvs[index]),
            })
            .collect();
        ensure!(
            vertices
                .iter()
                .all(|v| v.position.iter().chain(v.normal.iter()).chain(v.uv.iter()).all(|v| v.is_finite())),
            "non-finite imported vertex"
        );
        let indices: Vec<u32> = reader.read_indices().context("primitive lacks triangle indices")?.into_u32().collect();
        ensure!(
            indices.len() % 3 == 0 && indices.iter().all(|&i| (i as usize) < vertices.len()),
            "invalid triangle indices"
        );

        let serial = self.vertex_serial;
        self.vertex_serial += vertices.len() as u64;
        let surface = Surface { key, material };
        for face in indices.chunks_exact(3) {
            let mut face = [face[0], face[1], face[2]];
            if placement.mirrored {
                face.swap(1, 2);
            }
            self.push_face(face, &vertices, serial, class, &surface);
        }
        Ok(())
    }

    fn push_face(&mut self, face: [u32; 3], vertices: &[MeshVertex], serial: u64, class: u32, surface: &Surface) {
        let positions = face.map(|i| vertices[i as usize].position);
        self.triangles.push(Triangle {
            a: tagged(positions[0], class),
            b: lane(positions[1]),
            c: lane(positions[2]),
        });
        let center = (Vec3::from_array(positions[0]) + Vec3::from_array(positions[1]) + Vec3::from_array(positions[2])) / 3.0;
        let bin = (
            (center.x / CHUNK_METRES).floor() as i32,
            (center.z / CHUNK_METRES).floor() as i32,
            surface.key.clone(),
        );
        let chunk = self.chunks.entry(bin).or_insert_with(|| Chunk {
            mesh: MeshData {
                vertices: Vec::new(),
                indices: Vec::new(),
                material: Some(surface.material.clone()),
                lods: Vec::new(),
            },
            vertices: HashMap::new(),
        });
        for index in face {
            let next = chunk.mesh.vertices.len() as u32;
            let remapped = *chunk.vertices.entry(serial + u64::from(index)).or_insert_with(|| {
                chunk.mesh.vertices.push(vertices[index as usize]);
                next
            });
            chunk.mesh.indices.push(remapped);
        }
    }
}

/// Triangle vertex `a` carries the collision class in its fourth lane.
fn tagged(p: [f32; 3], class: u32) -> [f32; 4] {
    [p[0], p[1], p[2], class as f32]
}

fn base_color_texture(
    info: Option<gltf::texture::Info<'_>>,
    images: &[Arc<BaseColorImage>],
) -> Result<Option<BaseColorTexture>> {
    info.map(|info| {
        ensure!(info.tex_coord() == 0, "base-color texture requires unsupported UV set");
        let texture = info.texture();
        let sampler = texture.sampler();
        Ok(BaseColorTexture {
            image: images[texture.source().index()].clone(),
            wrap_u: wrap(sampler.wrap_s()),
            wrap_v: wrap(sampler.wrap_t()),
            linear: sampler.mag_filter() != Some(gltf::texture::MagFilter::Nearest),
        })
    })
    .transpose()
}

fn wrap(mode: gltf::texture::WrappingMode) -> WrapMode {
    match mode {
        gltf::texture::WrappingMode::ClampToEdge => WrapMode::ClampToEdge,
        gltf::texture::WrappingMode::MirroredRepeat => WrapMode::MirroredRepeat,
        gltf::texture::WrappingMode::Repeat => WrapMode::Repeat,
    }
}

/// Decodes any glTF image format to 8-bit RGBA, padding missing channels: grey copies to RGB,
/// alpha defaults to opaque.
fn to_rgba8(data: &gltf::image::Data) -> Vec<u8> {
    use gltf::image::Format;
    let (channels, channel_bytes, float) = match data.format {
        Format::R8 => (1, 1, false),
        Format::R8G8 => (2, 1, false),
        Format::R8G8B8 => (3, 1, false),
        Format::R8G8B8A8 => (4, 1, false),
        Format::R16 => (1, 2, false),
        Format::R16G16 => (2, 2, false),
        Format::R16G16B16 => (3, 2, false),
        Format::R16G16B16A16 => (4, 2, false),
        Format::R32G32B32FLOAT => (3, 4, true),
        Format::R32G32B32A32FLOAT => (4, 4, true),
    };
    let mut rgba8 = Vec::with_capacity(data.width as usize * data.height as usize * 4);
    for pixel in data.pixels.chunks_exact(channels * channel_bytes) {
        let channel = |index: usize| channel_u8(pixel, index, channel_bytes, float);
        let red = channel(0);
        let green = if channels >= 3 { channel(1) } else { red };
        let blue = if channels >= 3 { channel(2) } else { red };
        let alpha = match channels {
            2 => channel(1),
            4 => channel(3),
            _ => OPAQUE_ALPHA,
        };
        rgba8.extend_from_slice(&[red, green, blue, alpha]);
    }
    rgba8
}

fn channel_u8(pixel: &[u8], index: usize, channel_bytes: usize, float: bool) -> u8 {
    let start = index * channel_bytes;
    if float {
        (f32::from_ne_bytes(pixel[start..start + 4].try_into().unwrap()).clamp(0.0, 1.0) * f32::from(u8::MAX))
            .round() as u8
    } else if channel_bytes == 2 {
        (u16::from_ne_bytes(pixel[start..start + 2].try_into().unwrap()) / U16_TO_U8_DIVISOR) as u8
    } else {
        pixel[start]
    }
}

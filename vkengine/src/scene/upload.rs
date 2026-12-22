use super::basis_texture::BasisUpload;
use super::material::{MaterialBindings, ModelResources};
use super::{Scene, SceneMesh, SceneModel, UploadedMesh};
use crate::device::upload::TextureBatch;
#[cfg(feature = "gltf")]
use crate::model::{GltfImageFailure, GltfImagePolicy};
use crate::model::{
    ImageId, Indices, MaterialDesc, MeshData, MeshPrimitive, ModelData, PrimitiveTopology, ResolvedTextureSource, TextureData,
    TextureFormatSelection, TextureId, TextureImage, TextureMipSelection, TexturePixels, Vertex,
};
use crate::renderer::{DrawRecord, MaterialFactors, MaterialUvTransforms, MeshGeometry};
use crate::{
    FormatInfo, ImageData, MeshRenderData, MeshShading, PackedExtensionUvSets, PackedUvSets, Texture, VkError, VulkanEngine, VulkanResult,
};
use ash::vk;
use glam::Affine2;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

pub(super) struct ModelAssets {
    pub(super) meshes: Vec<Arc<UploadedMesh>>,
    pub(super) clustering_time: std::time::Duration,
    _resources: Arc<ModelResources>,
}

impl SceneModel {
    /// Upload native scenes using an existing engine.
    pub fn from_model(engine: &VulkanEngine, data: &ModelData) -> VulkanResult<Self> {
        let (scenes, _) = upload_model(engine, data, &mut ModelUploads::default(), None, false, false, true)?;
        Ok(scenes)
    }
}

pub(super) fn upload_model(
    engine: &VulkanEngine, data: &ModelData, uploads: &mut ModelUploads, meshlet_settings: Option<meshoptimizer_rs::MeshletSettings>,
    cluster_colors: bool, front_to_back: bool, legacy_scenes: bool,
) -> VulkanResult<(SceneModel, ModelAssets)> {
    let started = Instant::now();
    data.validate()?;
    let validation = started.elapsed();
    let device = engine.device();
    let max_storage_range = device.dev_info().max_storage_buffer_range as usize;
    let primitive_count = data.meshes.iter().map(|mesh| mesh.primitives.len()).sum::<usize>();
    // Cluster boundaries can share vertices. Reuse a small set of untextured draw
    // records instead of splitting vertices or allocating a material per cluster.
    let palette = if cluster_colors { cluster_palette() } else { Vec::new() };
    if primitive_count + palette.len() > max_storage_range / size_of::<DrawRecord>() {
        return Err(VkError::invalid_argument(
            "model draw upload",
            "primitives",
            "draw records exceed maxStorageBufferRange",
        ));
    }

    let materials_started = Instant::now();
    let early_images = uploads.images.len();
    let early_upload_time = uploads.elapsed;
    #[cfg(feature = "gltf")]
    let batches = uploads.ring.as_ref().map_or(0, |ring| ring.submissions());
    #[cfg(not(feature = "gltf"))]
    let batches = 0;
    let mut resources = upload_materials(engine, data, uploads, &palette)?;
    let materials = materials_started.elapsed();
    let final_images = uploads.images.len() - early_images;
    let geometry_started = Instant::now();
    let default = MaterialDesc::default();
    let mut draw_records = Vec::with_capacity(primitive_count + palette.len());
    for (i, material) in palette.iter().enumerate() {
        let (_, mut record) = resolve_draw(&MeshPrimitive::default(), material)?;
        record.material_index = (1 + data.materials.len() + i) as u32;
        draw_records.push(record);
    }
    let mut next_color = 0;
    let mut prepared_meshes = Vec::with_capacity(data.meshes.len());
    let mut clustering_time = std::time::Duration::ZERO;
    if !data.meshes.is_empty() {
        let mut packed = PackedGeometry::new(&data.meshes, max_storage_range)?;
        let mut workspace = meshoptimizer_rs::Workspace::default();
        let mut draws = Vec::with_capacity(data.meshes.len());
        for (mesh, &offsets) in data.meshes.iter().zip(&packed.offsets) {
            let mut primitives = Vec::with_capacity(mesh.primitives.len());
            for primitive in &mesh.primitives {
                let material = primitive.material.map_or(&default, |id| &data.materials[id.0]);
                let (mut draw, mut record) = resolve_draw(primitive, material)?;
                // The buffer range checks bound both indices to u32.
                draw.record_index = draw_records.len() as u32;
                record.material_index = primitive.material.map_or(0, |id| id.0 + 1) as u32;
                offsets.rebase(&mut draw, &mut record)?;
                if material
                    .normal_texture
                    .is_some_and(|binding| resources.texture_is_missing(binding.texture))
                {
                    record.shading_flags.set_disable_normal_map(true);
                }
                draw_records.push(record);
                primitives.push((draw, primitive.bounds));
            }
            if let Some(settings) = meshlet_settings {
                let start = Instant::now();
                primitives = super::cluster::partition(mesh, &mut packed.indices, primitives, settings, &mut workspace);
                clustering_time += start.elapsed();
            }
            if cluster_colors {
                for (draw, _) in &mut primitives {
                    if !draw.uses_blending() {
                        draw.shading = MeshShading::Unlit;
                        draw.has_vertex_pbr = false;
                        draw.record_index = next_color;
                        next_color = (next_color + 1) % palette.len() as u32;
                    }
                }
            }
            draws.push(primitives);
        }
        let geometry = match &packed.indices {
            Indices::U16(indices) => MeshGeometry::upload(device, &packed.vertices, indices, &packed.extra_uvs, &packed.vertex_pbr)?,
            Indices::U32(indices) => MeshGeometry::upload(device, &packed.vertices, indices, &packed.extra_uvs, &packed.vertex_pbr)?,
        };
        for (mesh, primitives) in data.meshes.iter().zip(draws) {
            // Keep a distinct geometry object per mesh for draw-source validation.
            let mut geometry = (*geometry).clone();
            if !packed.shared_extra_uvs {
                geometry = geometry.with_local_extra_uvs(&mesh.extra_uvs)?;
            }
            let samples = front_to_back.then(|| {
                super::sorting::samples::generate(
                    &packed.vertices,
                    &packed.indices,
                    primitives.iter().copied().filter(|(d, _)| !d.uses_blending()),
                )
            });
            prepared_meshes.push((mesh.name.clone(), Arc::new(geometry), primitives, samples));
        }
    }
    resources.upload_draw_records(&draw_records)?;
    let geometry = geometry_started.elapsed();
    let resources = Arc::new(resources);
    let meshes: Vec<_> = prepared_meshes
        .into_iter()
        .map(|(name, geometry, primitives, samples)| {
            // SAFETY: Model validation checked the local geometry and material references.
            // Packing rebased the geometry and each draw record was written at its assigned index.
            Arc::new(unsafe { UploadedMesh::new(name, geometry, primitives, Arc::clone(&resources), samples) })
        })
        .collect();

    let scenes = if legacy_scenes {
        data.scenes
            .iter()
            .map(|scene| {
                let instances = instantiate_meshes(engine, &meshes, scene, scene.instances.iter().map(|i| i.transform))?;
                Ok(Scene {
                    lod_groups: scene.lod_groups.clone(),
                    name: scene.name.clone(),
                    meshes: instances,
                    cameras: scene.cameras.clone(),
                    lights: scene.visible_lights().copied().collect(),
                })
            })
            .collect::<VulkanResult<Vec<_>>>()?
    } else {
        Vec::new()
    };

    tracing::info!(
        scenes = data.scenes.len(),
        meshes = meshes.len(),
        textures = data.textures.len(),
        early_images,
        batches,
        final_images,
        ?early_upload_time,
        ?validation,
        ?materials,
        ?geometry,
        ?clustering_time,
        elapsed = ?started.elapsed(),
        "Uploaded model"
    );
    Ok((
        SceneModel {
            scenes,
            default_scene: data.default_scene,
        },
        ModelAssets {
            meshes,
            clustering_time,
            _resources: resources,
        },
    ))
}

pub(super) fn instantiate_meshes(
    engine: &VulkanEngine, meshes: &[Arc<UploadedMesh>], scene: &crate::model::SceneData,
    transforms: impl ExactSizeIterator<Item = glam::Affine3A>,
) -> VulkanResult<Vec<SceneMesh>> {
    debug_assert_eq!(scene.instances.len(), transforms.len());
    let mut instances = scene
        .instances
        .iter()
        .zip(transforms)
        .enumerate()
        .map(|(index, (instance, transform))| {
            let mesh = &meshes[instance.mesh.0];
            let name = instance
                .name
                .clone()
                .or_else(|| mesh.name.clone())
                .unwrap_or_else(|| format!("Mesh instance {index}"));
            let mut mesh = SceneMesh::new(engine, Arc::clone(mesh), transform, name, instance.enabled)?;
            if let Some(map) = &scene.node_bindings {
                mesh.node_visible = map.nodes[map.meshes[index]].visible;
            }
            Ok(mesh)
        })
        .collect::<VulkanResult<Vec<_>>>()?;
    for group in &scene.lod_groups {
        for level in &group.levels[1..] {
            for &i in &level.instances {
                instances[i].lod_base = false;
                instances[i].lod_visible = false;
            }
        }
    }

    Ok(instances)
}

struct PackedGeometry {
    vertices: Vec<Vertex>,
    indices: Indices,
    extra_uvs: Vec<[f32; 2]>,
    vertex_pbr: Vec<[u8; 2]>,
    offsets: Vec<MeshOffsets>,
    shared_extra_uvs: bool,
}

#[derive(Clone, Copy)]
struct MeshOffsets {
    vertex: usize,
    index: usize,
    extra_uv: usize,
}

impl PackedGeometry {
    fn new(meshes: &[MeshData], max_extra_uv_bytes: usize) -> VulkanResult<Self> {
        let vertex_count = meshes.iter().map(|mesh| mesh.vertices.len()).sum::<usize>();
        let extra_uv_count = meshes.iter().map(|mesh| mesh.extra_uvs.len()).sum::<usize>();
        let shared_extra_uvs = extra_uv_count <= max_extra_uv_bytes / size_of::<[f32; 2]>();
        let has_vertex_pbr = meshes.iter().any(|mesh| !mesh.vertex_pbr.is_empty());
        if meshes
            .iter()
            .any(|mesh| !mesh.vertex_pbr.is_empty() && mesh.vertex_pbr.len() != mesh.vertices.len())
        {
            return Err(VkError::invalid_argument(
                "upload_model",
                "vertex_pbr",
                "must contain one pair per mesh vertex",
            ));
        }
        let index_count = meshes
            .iter()
            .map(|mesh| match &mesh.indices {
                Indices::U16(indices) => indices.len(),
                Indices::U32(indices) => indices.len(),
            })
            .sum::<usize>();
        if u32::try_from(index_count).is_err() || u32::try_from(vertex_count).is_err() {
            return Err(VkError::invalid_argument(
                "upload_model",
                "geometry",
                "packed geometry exceeds Vulkan's addressable offsets",
            ));
        }
        let indices = if meshes.iter().any(|mesh| matches!(mesh.indices, Indices::U32(_))) {
            Indices::U32(Vec::with_capacity(index_count.max(1)))
        } else {
            Indices::U16(Vec::with_capacity(index_count.max(1)))
        };
        let mut packed = Self {
            vertices: Vec::with_capacity(vertex_count.max(1)),
            indices,
            extra_uvs: Vec::with_capacity(if shared_extra_uvs { extra_uv_count } else { 0 }),
            vertex_pbr: Vec::with_capacity(if has_vertex_pbr { vertex_count.max(1) } else { 0 }),
            offsets: Vec::with_capacity(meshes.len()),
            shared_extra_uvs,
        };

        let mut index_offset = 0;
        for mesh in meshes {
            packed.offsets.push(MeshOffsets {
                vertex: packed.vertices.len(),
                index: index_offset,
                extra_uv: packed.extra_uvs.len(),
            });
            packed.vertices.extend_from_slice(&mesh.vertices);
            if shared_extra_uvs {
                packed.extra_uvs.extend_from_slice(&mesh.extra_uvs);
            }
            if !mesh.vertex_pbr.is_empty() {
                packed.vertex_pbr.extend_from_slice(&mesh.vertex_pbr);
            } else if has_vertex_pbr {
                packed.vertex_pbr.resize(packed.vertices.len(), [0; 2]);
            }
            index_offset += match (&mut packed.indices, &mesh.indices) {
                (Indices::U16(dst), Indices::U16(src)) => {
                    dst.extend_from_slice(src);
                    src.len()
                }
                (Indices::U32(dst), Indices::U16(src)) => {
                    dst.extend(src.iter().copied().map(u32::from));
                    src.len()
                }
                (Indices::U32(dst), Indices::U32(src)) => {
                    dst.extend_from_slice(src);
                    src.len()
                }
                (Indices::U16(_), Indices::U32(_)) => unreachable!("index width was selected for the entire model"),
            };
        }

        // Empty meshes can still be instantiated. Use one placeholder per empty model stream.
        if vertex_count == 0 {
            packed.vertices.push(Vertex::default());
        }
        if index_count == 0 {
            match &mut packed.indices {
                Indices::U16(indices) => indices.push(0),
                Indices::U32(indices) => indices.push(0),
            }
        }
        Ok(packed)
    }
}

impl MeshOffsets {
    fn rebase(self, draw: &mut MeshRenderData, record: &mut DrawRecord) -> VulkanResult<()> {
        let error = || VkError::invalid_argument("upload_model", "geometry", "packed draw range exceeds Vulkan's addressable offsets");
        let add_offset = |base: usize, offset: u32| {
            base.checked_add(offset as usize)
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(error)
        };
        draw.index_offset = add_offset(self.index, draw.index_offset)?;
        draw.index_offset.checked_add(draw.index_count).ok_or_else(error)?;
        draw.vertex_offset = add_offset(self.vertex, draw.vertex_offset)?;
        i32::try_from(draw.vertex_offset).map_err(|_| error())?;
        if record.extra_uv_count != 0 {
            record.extra_uv_offset = add_offset(self.extra_uv, record.extra_uv_offset)?;
            record.extra_uv_base_vertex = draw.vertex_offset;
        }
        Ok(())
    }
}

pub(crate) fn resolve_draw(primitive: &MeshPrimitive, material: &MaterialDesc) -> VulkanResult<(MeshRenderData, DrawRecord)> {
    let topology = match primitive.topology {
        PrimitiveTopology::Points => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveTopology::Lines => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveTopology::Triangles => vk::PrimitiveTopology::TRIANGLE_LIST,
    };
    let shading = if primitive.has_normals {
        material.shading
    } else {
        MeshShading::Unlit
    };
    let uvs = primitive.uvs;
    let uv_sets = PackedUvSets::from_selectors([uvs.base_color, uvs.metallic_roughness, uvs.normal, uvs.emissive, uvs.occlusion])?;
    let mut record = DrawRecord {
        material_index: 0,
        uv_sets,
        extension_uv_sets: PackedExtensionUvSets::from_selectors(uvs.transmission, uvs.thickness)?,
        shading_flags: Default::default(),
        extra_uv_offset: uvs.extra_offset,
        extra_uv_count: uvs.extra_count,
        extra_uv_base_vertex: if uvs.extra_count > 0 { primitive.vertices.start } else { 0 },
    };
    record
        .shading_flags
        .set_disable_normal_map(shading != MeshShading::Pbr || material.normal_texture.is_none() || !primitive.has_tangents);
    record
        .shading_flags
        .set_unlit_base_color_only(material.shading == MeshShading::Unlit);
    let draw = MeshRenderData {
        index_offset: primitive.indices.start,
        index_count: primitive.indices.end - primitive.indices.start,
        vertex_offset: primitive.vertices.start,
        topology,
        shading,
        has_vertex_pbr: primitive.has_vertex_pbr,
        alpha_mode: material.alpha_mode,
        cull_mode: if material.double_sided && material.thickness_factor == 0.0 {
            vk::CullModeFlags::NONE
        } else {
            vk::CullModeFlags::BACK
        },
        has_transmission: material.transmission_factor > 0.0,
        record_index: 0,
    };
    record.shading_flags.set_double_sided(draw.is_double_sided_triangle());
    record.shading_flags.set_opaque_transmission(draw.has_opaque_transmission());
    Ok((draw, record))
}

fn cluster_palette() -> Vec<MaterialDesc> {
    // Shuffle hues by the golden ratio so neighboring draws contrast.
    (0..256)
        .map(|i| {
            let hue = (i as f32 * 0.618_034).fract() * 6.0;
            let channel = |offset: f32| (((hue + offset) % 6.0 - 3.0).abs() - 1.0).clamp(0.03, 1.0);
            MaterialDesc {
                shading: MeshShading::Unlit,
                base_color: glam::Vec4::new(channel(0.0), channel(4.0), channel(2.0), 1.0),
                ..Default::default()
            }
        })
        .collect()
}

fn upload_materials(
    engine: &VulkanEngine, data: &ModelData, uploaded_images: &mut ModelUploads, palette: &[MaterialDesc],
) -> VulkanResult<ModelResources> {
    let mut usage = vec![[false; 2]; data.textures.len()];
    for material in &data.materials {
        for (texture, srgb) in material
            .texture_bindings()
            .into_iter()
            .zip([true, false, false, true, false, false, false])
        {
            if let Some(binding) = texture {
                usage[binding.texture.0][usize::from(srgb)] = true;
            }
        }
    }
    let mut textures = Vec::with_capacity(data.textures.len());
    let mut texture_ids = Vec::with_capacity(data.textures.len());
    let mut missing_textures = HashSet::new();
    #[cfg(feature = "gltf")]
    let mut reported = HashSet::new();
    #[cfg(feature = "gltf")]
    for warning in &data.gltf_image_diagnostics.warnings {
        warning.report_once(&mut reported);
    }
    for (index, (texture, usage)) in data.textures.iter().zip(usage).enumerate() {
        let id = TextureId(index);
        let uploaded = upload_material_texture(
            engine,
            id,
            texture,
            usage,
            uploaded_images,
            data,
            #[cfg(feature = "gltf")]
            &mut reported,
        )?;
        texture_ids.push(if let Some(texture) = uploaded {
            let uploaded_id = TextureId(textures.len());
            textures.push(texture);
            Some(uploaded_id)
        } else {
            missing_textures.insert(id);
            None
        });
    }
    let checkerboard = if data.materials.iter().any(|material| {
        material
            .base_color_texture
            .is_some_and(|binding| missing_textures.contains(&binding.texture))
    }) {
        let id = TextureId(textures.len());
        textures.push(upload_missing_base_color(engine)?);
        Some(id)
    } else {
        None
    };
    let default = MaterialDesc::default();
    let bindings: Vec<_> = std::iter::once(&default)
        .chain(&data.materials)
        .chain(palette)
        .map(|material| {
            let slots = material.texture_bindings();
            let mut textures = slots.map(|binding| binding.and_then(|binding| texture_ids[binding.texture.0]));
            if slots[0].is_some() && textures[0].is_none() {
                textures[0] = checkerboard;
            }
            MaterialBindings {
                factors: MaterialFactors::from(material),
                uv_transforms: MaterialUvTransforms::from_affines(
                    slots.map(|binding| binding.map_or(Affine2::IDENTITY, |binding| binding.transform)),
                ),
                textures,
            }
        })
        .collect();
    ModelResources::new(engine, textures, &bindings, missing_textures)
}

/// A texture source this device cannot use. The failure handler decides whether
/// loading continues without it.
enum SourceFailure {
    /// The Basis data could not be transcoded for this device.
    Basis { has_fallback: bool },
    /// The device cannot upload the pixels with the required sampling or mip capabilities.
    Pixels,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ImageUploadKey {
    Basis(ImageId),
    Pixels {
        address: usize,
        size: [u32; 2],
        source: vk::Format,
        format: vk::Format,
        levels: u32,
        swizzle: Option<[vk::ComponentSwizzle; 4]>,
    },
}

/// Per-model GPU images prepared while CPU import is still in progress.
#[derive(Default)]
pub struct ModelUploads {
    // Drop first: cancellation must retire pending commands before their images.
    #[cfg(feature = "gltf")]
    pub(super) ring: Option<crate::device::upload::UploadRing>,
    pub(super) renderer: Option<u64>,
    images: HashMap<ImageUploadKey, Texture>,
    elapsed: std::time::Duration,
    // Keep allocations alive so their addresses cannot be recycled before
    // final upload. Final model ImageIds are assigned after decoding completes.
    #[cfg(feature = "gltf")]
    sources: Vec<bytes::Bytes>,
}

#[cfg(feature = "gltf")]
impl super::SceneRenderer {
    /// Prepare one image using the same format selection and mip rules as final upload.
    pub fn upload_gltf_texture(&self, uploads: &mut ModelUploads, request: crate::gltf::GltfTextureUpload) -> VulkanResult<()> {
        if *uploads.renderer.get_or_insert(self.id) != self.id {
            return Err(VkError::invalid_argument(
                "texture upload",
                "uploads",
                "belongs to another renderer",
            ));
        }
        uploads.prepare(&self.engine, request, None)
    }

    /// Pull at most one batch of ready textures. Leaves the iterator untouched
    /// when all command slots are in flight. Pass the uploads to
    /// [`super::SceneRenderer::upload_model_with_textures`] once all batches
    /// have been submitted. The renderer handles the GPU dependency.
    pub fn upload_gltf_batch(
        &self, uploads: &mut ModelUploads, requests: &mut impl Iterator<Item = crate::gltf::GltfTextureUpload>,
    ) -> VulkanResult<()> {
        if *uploads.renderer.get_or_insert(self.id) != self.id {
            return Err(VkError::invalid_argument(
                "texture upload",
                "uploads",
                "belongs to another renderer",
            ));
        }
        uploads.submit(&self.engine, requests)
    }
}

impl ModelUploads {
    /// Last successfully submitted upload. Its signal covers all earlier batches.
    #[cfg(feature = "gltf")]
    pub fn last_completion(&self) -> Option<&crate::GpuCompletion> {
        self.ring.as_ref()?.last_completion()
    }

    /// Poll the GPU timeline without waiting. True when all submitted batches have retired.
    #[cfg(feature = "gltf")]
    pub fn is_complete(&mut self) -> VulkanResult<bool> {
        self.ring.as_mut().map_or(Ok(true), |ring| ring.poll())
    }

    #[cfg(feature = "gltf")]
    fn submit(&mut self, engine: &VulkanEngine, requests: &mut impl Iterator<Item = crate::gltf::GltfTextureUpload>) -> VulkanResult<()> {
        if let Some(ring) = &mut self.ring
            && !ring.available()?
        {
            return Ok(());
        }
        let Some(first) = requests.next() else { return Ok(()) };
        // A failed recording must never publish uninitialized cache entries.
        // Declare the ring last so it retires before the cache even on unwind.
        let mut cache = std::mem::take(self);
        let mut ring = match cache.ring.take() {
            Some(ring) => ring,
            None => crate::device::upload::UploadRing::new(engine.device())?,
        };
        let started = Instant::now();
        // SAFETY: prepare retains every destination in cache.images. The ring
        // drops first on both failure and successful ownership transfer.
        let submitted = unsafe {
            ring.record(|batch| {
                // Soft limits keep bursts of small images from monopolizing one slot.
                let mut bytes = 0;
                for request in std::iter::once(first).chain(requests).take(8) {
                    bytes += request.pixels.bytes.len();
                    cache.prepare(engine, request, Some(batch))?;
                    if bytes >= 48 * 1024 * 1024 {
                        break;
                    }
                }
                Ok(())
            })?
        };
        debug_assert!(submitted, "a checked slot cannot become busy without a submission");
        cache.elapsed += started.elapsed();
        cache.ring = Some(ring);
        *self = cache;
        Ok(())
    }

    #[cfg(feature = "gltf")]
    fn prepare(
        &mut self, engine: &VulkanEngine, request: crate::gltf::GltfTextureUpload, batch: Option<&mut TextureBatch>,
    ) -> VulkanResult<()> {
        let started = Instant::now();
        let recording = batch.is_some();
        let bytes = request.pixels.bytes.clone();
        let before = self.images.len();
        // Defer unsupported-format diagnostics to the model's strict/fallback policy.
        upload_texture_source(
            engine,
            request.id,
            &request.data,
            &[TextureImage::Pixels(request.pixels)],
            [false; 2],
            self,
            batch,
            |_, _, _| Ok(()),
        )?;
        if !recording {
            self.elapsed += started.elapsed();
        }
        if self.images.len() != before {
            self.sources.push(bytes);
            tracing::debug!(texture = request.id.0, recording, elapsed = ?started.elapsed(), "Prepared glTF texture upload");
        }
        Ok(())
    }

    fn get(&self, key: ImageUploadKey) -> Option<&Texture> {
        self.images.get(&key)
    }

    fn remember(&mut self, key: ImageUploadKey, texture: &Texture) {
        self.images.insert(key, texture.with_sampler(texture.info().sampler));
    }
}

#[cfg(feature = "gltf")]
pub(crate) fn upload_texture(engine: &VulkanEngine, id: TextureId, data: &TextureData, images: &[TextureImage]) -> VulkanResult<Texture> {
    upload_texture_strict(engine, id, data, images, [false, false], &mut ModelUploads::default())
}

fn upload_texture_strict(
    engine: &VulkanEngine, id: TextureId, data: &TextureData, images: &[TextureImage], usage: [bool; 2], uploaded: &mut ModelUploads,
) -> VulkanResult<Texture> {
    upload_texture_source(engine, id, data, images, usage, uploaded, None, |_, failure, reason| {
        strict_source_failure(id, failure, reason)
    })?
    .ok_or(VkError::internal("upload_texture", "strict texture upload returned no texture"))
}

fn strict_source_failure(id: TextureId, failure: SourceFailure, reason: String) -> VulkanResult<()> {
    let error = VkError::ModelTexture { texture: id, reason };
    match failure {
        SourceFailure::Basis { has_fallback: true } => {
            tracing::warn!(texture_id = id.0, error = %error, "Trying decoded pixels after Basis transcode failed");
            Ok(())
        }
        SourceFailure::Basis { has_fallback: false } | SourceFailure::Pixels => Err(error),
    }
}

fn upload_material_texture(
    engine: &VulkanEngine, id: TextureId, data: &TextureData, usage: [bool; 2], uploaded: &mut ModelUploads, model: &ModelData,
    #[cfg(feature = "gltf")] reported: &mut HashSet<usize>,
) -> VulkanResult<Option<Texture>> {
    #[cfg(feature = "gltf")]
    if model.gltf_image_policy == GltfImagePolicy::Fallback {
        if let crate::model::TextureSource::Missing(error) = &data.source {
            error.report_once(reported);
            return Ok(None);
        }
        return upload_texture_source(engine, id, data, &model.images, usage, uploaded, None, |image, failure, reason| {
            if let Some(&image) = model.gltf_image_diagnostics.original_indices.get(&image) {
                GltfImageFailure { image, reason }.report_once(reported);
                Ok(())
            } else {
                strict_source_failure(id, failure, reason)
            }
        });
    }
    upload_texture_strict(engine, id, data, &model.images, usage, uploaded).map(Some)
}

fn upload_texture_source(
    engine: &VulkanEngine, id: TextureId, data: &TextureData, images: &[TextureImage], [linear, srgb]: [bool; 2],
    uploaded: &mut ModelUploads, mut batch: Option<&mut TextureBatch>,
    mut on_failure: impl FnMut(ImageId, SourceFailure, String) -> VulkanResult<()>,
) -> VulkanResult<Option<Texture>> {
    let device = engine.device();
    let source = data
        .source
        .resolve(images)
        .map_err(|image| crate::model::ModelError::TextureImageReference { texture: id, image })?;
    let (image_id, pixels, basis_fallback) = match source {
        ResolvedTextureSource::Pixels(image, pixels) => (image, pixels, false),
        #[cfg(feature = "gltf")]
        ResolvedTextureSource::Missing(error) => {
            return Err(VkError::GltfImage {
                image: error.image,
                reason: error.reason.clone(),
            });
        }
        ResolvedTextureSource::BasisKtx2 {
            image,
            bytes,
            fallback,
            expected_srgb,
        } => {
            if linear && srgb {
                return Err(VkError::ModelTexture {
                    texture: id,
                    reason: "use separate textures for linear and sRGB bindings".into(),
                });
            }
            let expected_srgb = (linear || srgb).then_some(srgb).or(expected_srgb);
            let key = ImageUploadKey::Basis(image);
            if let Some(texture) = uploaded.get(key)
                && expected_srgb.is_none_or(|srgb| FormatInfo::is_srgb(texture.image().props().format) == srgb)
            {
                return Ok(Some(texture.with_sampler(device.get_sampler(data.sampler)?)));
            }
            match BasisUpload::prepare(device, bytes, expected_srgb) {
                Ok(upload) => {
                    let texture = upload.upload(device, data.sampler)?;
                    trace_texture_selection(id, upload.source_format, "basis_transcode", false, &texture);
                    uploaded.remember(key, &texture);
                    return Ok(Some(texture));
                }
                Err(reason) => {
                    on_failure(
                        image,
                        SourceFailure::Basis {
                            has_fallback: fallback.is_some(),
                        },
                        reason,
                    )?;
                    let Some((image, pixels)) = fallback else { return Ok(None) };
                    (image, pixels, true)
                }
            }
        }
    };
    // Standalone texture uploads also use this path without validating a full model.
    pixels.validate().map_err(|reason| VkError::ModelTexture {
        texture: id,
        reason: reason.into(),
    })?;
    let source_format = pixels.format;
    let mip_levels = pixel_mip_levels(pixels, data.upload.mipmaps, data.sampler);
    let automatic_format = data.upload.format == TextureFormatSelection::Automatic;
    let format = if automatic_format {
        let Some(format) = select_pixel_format(source_format, |format| {
            device.supports_texture_upload(pixels.size.into(), format, mip_levels, data.sampler.uses_linear_filtering())
        })?
        else {
            on_failure(
                image_id,
                SourceFailure::Pixels,
                format!("no compatible format for {source_format:?} supports this image, sampler and mip count ({mip_levels})"),
            )?;
            return Ok(None);
        };
        format
    } else {
        source_format
    };
    if data.sampler.uses_linear_filtering() && !device.supports_linear_sampling(format) {
        let reason = format!("{format:?} does not support linear filtering on this device; use a nearest-filtering sampler");
        on_failure(image_id, SourceFailure::Pixels, reason)?;
        return Ok(None);
    }
    let options = crate::TextureOptions {
        gen_mipmaps: mip_levels > 1,
        ..pixels.options
    };
    let key = ImageUploadKey::Pixels {
        address: pixels.bytes.as_ptr() as usize,
        size: pixels.size,
        source: source_format,
        format,
        levels: mip_levels,
        swizzle: pixels.options.swizzle.map(|s| [s.r, s.g, s.b, s.a]),
    };
    if let Some(texture) = uploaded.get(key) {
        return Ok(Some(texture.with_sampler(device.get_sampler(data.sampler)?)));
    }
    if crate::texture::expanded_format(source_format) == Some(format)
        && let Some(texture) = Texture::try_rgb_upload_in(
            device,
            pixels.size.into(),
            format,
            &pixels.bytes,
            Some(data.sampler),
            options,
            batch.as_deref_mut(),
        )?
    {
        trace_texture_selection(id, source_format, "gpu_rgb_expansion", basis_fallback, &texture);
        uploaded.remember(key, &texture);
        return Ok(Some(texture));
    }
    let converted;
    let pixels = if format == source_format {
        pixels
    } else {
        converted = convert_pixels(pixels, format)?;
        &converted
    };
    let TexturePixels { size, bytes, .. } = pixels;
    let block = FormatInfo::try_from(format)?.block_extent;
    let compressed = block.width != 1 || block.height != 1;
    let texture = if compressed {
        if options.gen_mipmaps && *size != [1, 1] {
            return Err(VkError::ModelTexture {
                texture: id,
                reason: "cannot generate mipmaps from compressed pixels".into(),
            });
        }
        Texture::from_mip_levels_with_swizzle(device, (*size).into(), format, &[bytes], Some(data.sampler), options.swizzle)?
    } else {
        Texture::new_in(
            device,
            (*size).into(),
            format,
            ImageData::Single(bytes),
            Some(data.sampler),
            options,
            batch,
        )?
    };
    let upload_path = if format != source_format {
        "pixel_conversion"
    } else if compressed {
        "compressed_pixels"
    } else if automatic_format || basis_fallback {
        "decoded_pixels"
    } else {
        "native_pixels"
    };
    trace_texture_selection(id, source_format, upload_path, basis_fallback, &texture);
    uploaded.remember(key, &texture);
    Ok(Some(texture))
}

fn trace_texture_selection(
    id: TextureId, source_format: impl std::fmt::Debug, upload_path: &'static str, basis_fallback: bool, texture: &Texture,
) {
    let image = texture.image().props();
    tracing::trace!(
        target: "vkengine::texture::selection",
        texture_id = id.0,
        ?source_format,
        selected_format = ?image.format,
        width = image.width,
        height = image.height,
        mip_levels = image.mip_levels,
        upload_path,
        basis_fallback,
        "Selected texture format"
    );
}

fn pixel_mip_levels(pixels: &TexturePixels, selection: TextureMipSelection, sampler: crate::SamplerOptions) -> u32 {
    let generate = match selection {
        TextureMipSelection::FromImage => pixels.options.gen_mipmaps,
        TextureMipSelection::FromSampler => sampler.mipmapping,
        TextureMipSelection::BaseOnly => false,
        TextureMipSelection::Generate => true,
    };
    if generate {
        pixels.size[0].max(pixels.size[1]).ilog2() + 1
    } else {
        1
    }
}

fn select_pixel_format(source: vk::Format, mut supports: impl FnMut(vk::Format) -> VulkanResult<bool>) -> VulkanResult<Option<vk::Format>> {
    use vk::Format;
    // Prefer native RGB when it supports the requested sampling and mip chain.
    // Otherwise try its RGBA equivalent, including the usual precision fallbacks.
    let source = if let Some(rgba) = crate::texture::expanded_format(source) {
        if supports(source)? {
            return Ok(Some(source));
        }
        rgba
    } else {
        source
    };
    let alternatives: &[_] = match source {
        Format::R8_SRGB => &[Format::R8G8B8A8_SRGB],
        Format::R8_UNORM | Format::R8G8_UNORM => &[Format::R8G8B8A8_UNORM],
        // Half-float filtering and blits are mandatory, but conversion can round texels.
        Format::R16_UNORM | Format::R16G16_UNORM => &[Format::R16G16B16A16_UNORM, Format::R32G32B32A32_SFLOAT, Format::R16G16B16A16_SFLOAT],
        Format::R16G16B16A16_UNORM => &[Format::R32G32B32A32_SFLOAT, Format::R16G16B16A16_SFLOAT],
        Format::R32G32B32A32_SFLOAT => &[Format::R16G16B16A16_SFLOAT],
        _ => &[],
    };
    for format in std::iter::once(source).chain(alternatives.iter().copied()) {
        if supports(format)? {
            return Ok(Some(format));
        }
    }
    Ok(None)
}

fn convert_pixels(pixels: &TexturePixels, format: vk::Format) -> VulkanResult<TexturePixels> {
    use vk::Format;
    let source_size = FormatInfo::try_from(pixels.format)?.size;
    let target_size = FormatInfo::try_from(format)?.size;
    let size = (pixels.bytes.len() / source_size)
        .checked_mul(target_size)
        .ok_or(VkError::invalid_argument(
            "texture pixel conversion",
            "pixels / format",
            "converted texture byte count overflows",
        ))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|source| VkError::TextureConversionAllocation { bytes: size, source })?;
    for texel in pixels.bytes.chunks_exact(source_size) {
        // Keep the original component swizzle. In particular, a second luma/alpha
        // component stays in G so the view still selects it as alpha.
        match format {
            Format::R8G8B8A8_UNORM | Format::R8G8B8A8_SRGB => {
                bytes.extend_from_slice(&[
                    texel[0],
                    texel.get(1).copied().unwrap_or(0),
                    texel.get(2).copied().unwrap_or(0),
                    u8::MAX,
                ]);
            }
            Format::R32G32B32A32_SFLOAT if pixels.format == Format::R32G32B32_SFLOAT => {
                bytes.extend_from_slice(texel);
                bytes.extend_from_slice(&1.0f32.to_ne_bytes());
            }
            Format::R16G16B16A16_SFLOAT if matches!(pixels.format, Format::R32G32B32_SFLOAT | Format::R32G32B32A32_SFLOAT) => {
                let mut rgba = [1.0f32; 4];
                bytemuck::bytes_of_mut(&mut rgba)[..texel.len()].copy_from_slice(texel);
                bytes.extend_from_slice(bytemuck::bytes_of(&rgba.map(to_half_float_bits)));
            }
            Format::R16G16B16A16_UNORM | Format::R32G32B32A32_SFLOAT | Format::R16G16B16A16_SFLOAT => {
                let mut rgba = [0, 0, 0, u16::MAX];
                for (channel, word) in rgba.iter_mut().zip(texel.as_chunks::<2>().0) {
                    *channel = u16::from_ne_bytes(*word);
                }
                let normalize = |channel| f32::from(channel) / f32::from(u16::MAX);
                match format {
                    Format::R16G16B16A16_UNORM => bytes.extend_from_slice(bytemuck::bytes_of(&rgba)),
                    Format::R32G32B32A32_SFLOAT => bytes.extend_from_slice(bytemuck::bytes_of(&rgba.map(normalize))),
                    _ => bytes.extend_from_slice(bytemuck::bytes_of(&rgba.map(|channel| to_half_float_bits(normalize(channel))))),
                }
            }
            _ => return Err(VkError::internal("convert_pixels", "unsupported conversion target selected")),
        }
    }
    Ok(TexturePixels {
        size: pixels.size,
        format,
        bytes: bytes.into(),
        options: pixels.options,
    })
}

fn to_half_float_bits(value: f32) -> u16 {
    use half::f16;
    // Saturate finite HDR values so the conversion can't introduce infinities.
    let max = f32::from(f16::MAX);
    let value = if value.is_finite() { value.clamp(-max, max) } else { value };
    f16::from_f32(value).to_bits()
}

fn upload_missing_base_color(engine: &VulkanEngine) -> VulkanResult<Texture> {
    const MAGENTA: [u8; 4] = [255, 0, 255, 255];
    const BLACK: [u8; 4] = [0, 0, 0, 255];
    let pixels: [[u8; 4]; 64] = std::array::from_fn(|index| if (index % 8 / 2 + index / 8 / 2) % 2 == 0 { MAGENTA } else { BLACK });
    Texture::new(
        engine.device(),
        [8, 8].into(),
        vk::Format::R8G8B8A8_SRGB,
        ImageData::Single(bytemuck::cast_slice(&pixels)),
        Some(vk::Filter::NEAREST.into()),
        Default::default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MeshAlphaMode;
    use crate::model::{PrimitiveUvs, TextureBinding};

    #[test]
    fn packs_mesh_geometry_and_rebases_draws() -> VulkanResult<()> {
        let first = MeshData {
            vertices: vec![Vertex::default(); 3],
            indices: Indices::U16(vec![0, 2, 1]),
            extra_uvs: vec![[0.5, 1.0]; 3],
            ..Default::default()
        };
        let primitive = MeshPrimitive {
            indices: 1..4,
            vertices: 1..4,
            uvs: PrimitiveUvs {
                base_color: 2,
                extra_offset: 1,
                extra_count: 1,
                ..Default::default()
            },
            has_vertex_pbr: true,
            ..Default::default()
        };
        let second = MeshData {
            vertices: vec![
                Vertex {
                    position: [1.0, 2.0, 3.0],
                    ..Vertex::default()
                };
                4
            ],
            indices: Indices::U32(vec![0, 0, 1, 2]),
            extra_uvs: vec![[1.0, 0.5]; 4],
            vertex_pbr: vec![[64, 128]; 4],
            primitives: vec![primitive.clone()],
            ..Default::default()
        };
        let model = ModelData {
            meshes: vec![first, MeshData::default(), second],
            ..Default::default()
        };
        model.validate()?;
        let (mut draw, mut record) = resolve_draw(&primitive, &MaterialDesc::default())?;
        let packed = PackedGeometry::new(&model.meshes, 56)?;
        assert!(packed.shared_extra_uvs);
        assert!(matches!(packed.indices, Indices::U32(ref indices) if indices == &[0, 2, 1, 0, 0, 1, 2]));
        assert_eq!(packed.vertices[..3], model.meshes[0].vertices);
        assert_eq!(packed.vertices[3..], model.meshes[2].vertices);
        assert_eq!(packed.vertex_pbr[..3], [[0; 2]; 3]);
        assert_eq!(packed.vertex_pbr[3..], model.meshes[2].vertex_pbr);
        assert_eq!(packed.extra_uvs[..3], model.meshes[0].extra_uvs);
        assert_eq!(packed.extra_uvs[3..], model.meshes[2].extra_uvs);
        packed.offsets[2].rebase(&mut draw, &mut record)?;
        assert_eq!((draw.index_offset, draw.index_count, draw.vertex_offset), (4, 3, 4));
        assert_eq!(record.extra_uv_base_vertex, 4);
        assert_eq!(record.extra_uv_offset, 4);

        let local = PackedGeometry::new(&model.meshes, 32)?;
        assert!(!local.shared_extra_uvs);
        assert!(local.extra_uvs.is_empty());
        let (mut draw, mut record) = resolve_draw(&primitive, &MaterialDesc::default())?;
        local.offsets[2].rebase(&mut draw, &mut record)?;
        assert_eq!(record.extra_uv_base_vertex, 4);
        assert_eq!(record.extra_uv_offset, 1);

        let narrow = PackedGeometry::new(&model.meshes[..2], 56)?;
        assert!(matches!(narrow.indices, Indices::U16(ref indices) if indices == &[0, 2, 1]));
        assert!(narrow.vertex_pbr.is_empty());
        let empty = PackedGeometry::new(&model.meshes[1..2], 56)?;
        assert_eq!(empty.vertices, [Vertex::default()]);
        assert!(matches!(empty.indices, Indices::U16(ref indices) if indices == &[0]));
        Ok(())
    }

    #[cfg(all(feature = "winit", any(target_os = "windows", target_os = "linux")))]
    #[test]
    #[ignore = "requires a Vulkan device, validation layers and a window system"]
    #[allow(deprecated)]
    fn native_textures_share_an_image_with_independent_samplers() -> Result<(), Box<dyn std::error::Error>> {
        use crate::model::TextureUploadOptions;
        #[cfg(target_os = "windows")]
        use winit::platform::windows::EventLoopBuilderExtWindows as _;
        #[cfg(target_os = "linux")]
        use winit::platform::x11::EventLoopBuilderExtX11 as _;
        use winit::{event_loop::EventLoop, window::Window};

        let events = EventLoop::builder().with_any_thread(true).build()?;
        let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
        let engine = VulkanEngine::new(window, "Native shared image", Default::default())?;
        let sampler = crate::SamplerOptions::default();
        let model = ModelData {
            images: vec![TextureImage::Pixels(TexturePixels {
                size: [2, 2],
                format: vk::Format::R8G8B8A8_UNORM,
                bytes: vec![255; 16].into(),
                options: Default::default(),
            })],
            textures: vec![
                TextureData::new(ImageId(0), sampler),
                TextureData {
                    upload: TextureUploadOptions {
                        format: TextureFormatSelection::Automatic,
                        mipmaps: TextureMipSelection::BaseOnly,
                    },
                    ..TextureData::new(
                        ImageId(0),
                        crate::SamplerOptions {
                            wrap_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                            ..sampler
                        },
                    )
                },
                TextureData {
                    upload: TextureUploadOptions {
                        format: TextureFormatSelection::Automatic,
                        mipmaps: TextureMipSelection::FromSampler,
                    },
                    ..TextureData::new(
                        ImageId(0),
                        crate::SamplerOptions {
                            mipmapping: true,
                            ..sampler
                        },
                    )
                },
            ],
            ..Default::default()
        };
        model.validate()?;
        let resources = upload_materials(&engine, &model, &mut ModelUploads::default(), &[])?;
        let [first, second, mipmapped] = resources._textures.as_slice() else {
            panic!("expected three texture entries");
        };
        assert_eq!(first.image().handle(), second.image().handle());
        assert_eq!(first.info().image_view, second.info().image_view);
        assert_ne!(first.info().sampler, second.info().sampler);
        assert_eq!(first.image().props().mip_levels, 1);
        assert_eq!(mipmapped.image().props().mip_levels, 2);
        assert_ne!(first.image().handle(), mipmapped.image().handle());

        #[cfg(feature = "gltf")]
        check_gltf_texture_variants(&engine)?;
        Ok(())
    }

    #[cfg(all(feature = "gltf", feature = "winit", any(target_os = "windows", target_os = "linux")))]
    fn check_gltf_texture_variants(engine: &VulkanEngine) -> Result<(), Box<dyn std::error::Error>> {
        use crate::gltf::import::{GltfData, ImageData};

        let mut gltf = GltfData::from_memory(
            br#"{
                "asset":{"version":"2.0"},
                "images":[{"uri":"data:application/octet-stream;base64,AA=="}],
                "samplers":[{"minFilter":9729},{"minFilter":9729,"wrapS":33071},{"minFilter":9987}],
                "textures":[{"source":0,"sampler":0},{"source":0,"sampler":1},{"source":0,"sampler":2},{"source":0,"sampler":0}],
                "materials":[{
                    "pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":3}},
                    "emissiveTexture":{"index":1}
                },{
                    "pbrMetallicRoughness":{"baseColorTexture":{"index":2}}
                }]
            }"#,
        )?;
        gltf.images[0].data = ImageData::Decoded(image::DynamicImage::new_rgba8(4, 2).into());
        // Upload the first image before final model conversion. The second
        // conversion produces a new Bytes owner over the same allocation.
        let mut uploads = ModelUploads::default();
        let early = ModelData::from_gltf(&gltf)?;
        let TextureImage::Pixels(pixels) = early.images.into_iter().next().unwrap() else {
            panic!("missing pixels")
        };
        uploads.submit(
            engine,
            &mut std::iter::once(crate::gltf::GltfTextureUpload {
                id: TextureId(0),
                data: early.textures.into_iter().next().unwrap(),
                pixels,
            }),
        )?;
        while !uploads.is_complete()? {
            std::thread::yield_now();
        }
        let handle = uploads.images.values().next().unwrap().image().handle();
        let resources = upload_materials(engine, &ModelData::from_gltf(&gltf)?, &mut uploads, &[])?;
        assert_eq!(uploads.images.len(), 3);
        let [base_color, emissive, mipmapped, linear] = resources._textures.as_slice() else {
            panic!("expected four texture entries")
        };
        assert_eq!(base_color.image().handle(), handle);
        assert_eq!(base_color.image().handle(), emissive.image().handle());
        assert_eq!(base_color.info().image_view, emissive.info().image_view);
        assert_ne!(base_color.info().sampler, emissive.info().sampler);
        assert_ne!(base_color.image().handle(), mipmapped.image().handle());
        assert_eq!(mipmapped.image().props().mip_levels, 3);
        assert_ne!(base_color.image().handle(), linear.image().handle());
        assert_ne!(base_color.image().props().format, linear.image().props().format);

        let mut gltf = GltfData::from_memory(
            br#"{
                "asset":{"version":"2.0"},
                "extensionsUsed":["KHR_texture_basisu"],
                "images":[{"uri":"data:image/ktx2;base64,AQID"},{"uri":"data:application/octet-stream;base64,AA=="}],
                "textures":[{"source":1,"extensions":{"KHR_texture_basisu":{"source":0}}}]
            }"#,
        )?;
        gltf.images[1].data = ImageData::Decoded(image::DynamicImage::new_rgba8(4, 2).into());
        let resources = upload_materials(engine, &ModelData::from_gltf(&gltf)?, &mut ModelUploads::default(), &[])?;
        assert_eq!(resources._textures[0].image().props().width, 4);
        Ok(())
    }

    #[test]
    fn selects_pixel_formats_for_the_requested_mip_chain() -> VulkanResult<()> {
        use vk::Format;
        let pixels = TexturePixels {
            size: [4, 2],
            format: Format::R8_SRGB,
            bytes: vec![64; 8].into(),
            options: Default::default(),
        };
        let sampler = crate::SamplerOptions {
            mipmapping: true,
            ..Default::default()
        };
        for (selection, levels, format) in [
            (TextureMipSelection::FromImage, 1, Format::R8_SRGB),
            (TextureMipSelection::FromSampler, 3, Format::R8G8B8A8_SRGB),
            (TextureMipSelection::BaseOnly, 1, Format::R8_SRGB),
            (TextureMipSelection::Generate, 3, Format::R8G8B8A8_SRGB),
        ] {
            let mip_levels = pixel_mip_levels(&pixels, selection, sampler);
            assert_eq!(mip_levels, levels);
            let selected = select_pixel_format(pixels.format, |format| {
                Ok(format == Format::R8G8B8A8_SRGB || (format == Format::R8_SRGB && mip_levels == 1))
            })?;
            assert_eq!(selected, Some(format));
        }
        let no_mips = crate::SamplerOptions {
            mipmapping: false,
            ..sampler
        };
        assert_eq!(pixel_mip_levels(&pixels, TextureMipSelection::FromSampler, no_mips), 1);
        assert_eq!(pixel_mip_levels(&pixels, TextureMipSelection::Generate, no_mips), 3);
        assert_eq!(select_pixel_format(pixels.format, |_| Ok(false))?, None);
        Ok(())
    }

    #[test]
    fn tries_half_float_after_precision_preserving_formats() -> VulkanResult<()> {
        use vk::Format;
        let mut tried = Vec::new();
        let format = select_pixel_format(Format::R16G16_UNORM, |format| {
            tried.push(format);
            Ok(format == Format::R16G16B16A16_SFLOAT)
        })?;
        assert_eq!(format, Some(Format::R16G16B16A16_SFLOAT));
        assert_eq!(
            tried,
            [
                Format::R16G16_UNORM,
                Format::R16G16B16A16_UNORM,
                Format::R32G32B32A32_SFLOAT,
                Format::R16G16B16A16_SFLOAT,
            ]
        );
        for available in [Format::R32G32B32A32_SFLOAT, Format::R16G16B16A16_SFLOAT] {
            let format = select_pixel_format(Format::R32G32B32A32_SFLOAT, |format| {
                Ok(format == available || format == Format::R16G16B16A16_SFLOAT)
            })?;
            assert_eq!(format, Some(available));
        }
        Ok(())
    }

    #[test]
    fn packed_rgb_cpu_fallback_matches_image_conversion() -> VulkanResult<()> {
        use image::{DynamicImage, ImageBuffer, Rgb};
        use vk::Format;
        let rgb8 = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(3, 1, Rgb([7, 15, 255])));
        let rgb16 = DynamicImage::ImageRgb16(ImageBuffer::from_pixel(3, 1, Rgb([0, 50123, 65535])));
        let rgb32 = DynamicImage::ImageRgb32F(ImageBuffer::from_pixel(3, 1, Rgb([-0.0, -1.25, 1034.5])));
        for (input, srgb, target, expected) in [
            (&rgb8, false, Format::R8G8B8A8_UNORM, rgb8.to_rgba8().into_raw()),
            (&rgb8, true, Format::R8G8B8A8_SRGB, rgb8.to_rgba8().into_raw()),
            (
                &rgb16,
                false,
                Format::R16G16B16A16_UNORM,
                bytemuck::cast_slice(rgb16.to_rgba16().as_raw()).to_vec(),
            ),
            (
                &rgb32,
                false,
                Format::R32G32B32A32_SFLOAT,
                bytemuck::cast_slice(rgb32.to_rgba32f().as_raw()).to_vec(),
            ),
        ] {
            let decoded = crate::texture::decoded_pixels(input, srgb);
            let pixels = TexturePixels {
                size: decoded.size,
                format: decoded.format,
                bytes: decoded.bytes.into_owned().into(),
                options: Default::default(),
            };
            assert_eq!(select_pixel_format(pixels.format, |_| Ok(true))?, Some(pixels.format));
            assert_eq!(select_pixel_format(pixels.format, |f| Ok(f != pixels.format))?, Some(target));
            assert_eq!(convert_pixels(&pixels, target)?.bytes, expected);
            if matches!(input, DynamicImage::ImageRgb16(_) | DynamicImage::ImageRgb32F(_)) {
                let half = Format::R16G16B16A16_SFLOAT;
                let rgba = convert_pixels(&pixels, target)?;
                assert_eq!(convert_pixels(&pixels, half)?.bytes, convert_pixels(&rgba, half)?.bytes);
            }
        }
        Ok(())
    }

    #[test]
    fn expands_decoded_pixels_preserving_luma_alpha_and_precision() -> VulkanResult<()> {
        use image::{DynamicImage, GrayAlphaImage, ImageBuffer, LumaA};
        use vk::Format;
        let source_8 = DynamicImage::ImageLumaA8(GrayAlphaImage::from_pixel(1, 1, LumaA([69, 141])));
        let source_16 = DynamicImage::ImageLumaA16(ImageBuffer::from_pixel(1, 1, LumaA([257, 45001])));
        let make_pixels = |image| {
            let pixels = crate::texture::decoded_pixels(image, false);
            TexturePixels {
                size: pixels.size,
                format: pixels.format,
                bytes: pixels.bytes.into_owned().into(),
                options: crate::TextureOptions {
                    swizzle: pixels.swizzle,
                    ..Default::default()
                },
            }
        };
        let rgba8 = convert_pixels(&make_pixels(&source_8), Format::R8G8B8A8_UNORM)?;
        assert_eq!(rgba8.bytes[..], [69, 141, 0, 255]);
        let swizzle = rgba8.options.swizzle.unwrap();
        assert_eq!(
            [swizzle.r, swizzle.g, swizzle.b, swizzle.a],
            [
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G
            ]
        );
        let pixels = make_pixels(&source_16);
        let rgba16 = convert_pixels(&pixels, Format::R16G16B16A16_UNORM)?;
        assert_eq!(rgba16.bytes, [257u16, 45001, 0, u16::MAX].map(u16::to_ne_bytes).concat());
        let rgba32 = convert_pixels(&pixels, Format::R32G32B32A32_SFLOAT)?;
        let words = rgba32.bytes.as_chunks::<4>().0;
        assert_eq!(f32::from_ne_bytes(words[0]), 257.0 / 65535.0);
        assert_eq!(f32::from_ne_bytes(words[1]), 45001.0 / 65535.0);
        assert_eq!(rgba32.options.swizzle.unwrap().a, vk::ComponentSwizzle::G);

        let rgba_half = convert_pixels(&pixels, Format::R16G16B16A16_SFLOAT)?;
        assert_eq!(rgba_half.options.swizzle.unwrap().a, vk::ComponentSwizzle::G);
        assert_eq!(rgba_half.bytes, [0x1c04u16, 0x397e, 0, 0x3c00].map(u16::to_ne_bytes).concat());
        Ok(())
    }

    #[test]
    fn half_float_fallback_rounds_and_saturates_finite_hdr_texels() -> VulkanResult<()> {
        use vk::Format;
        let pixels = TexturePixels {
            size: [1, 1],
            format: Format::R32G32B32A32_SFLOAT,
            bytes: bytemuck::bytes_of(&[-10.5f32, 100_000.0, -100_000.0, 1.0 + 1.0 / 2048.0])
                .to_vec()
                .into(),
            options: Default::default(),
        };
        let converted = convert_pixels(&pixels, Format::R16G16B16A16_SFLOAT)?;
        let rgba: Vec<_> = converted
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| f32::from(half::f16::from_bits(u16::from_ne_bytes(*word))))
            .collect();
        assert_eq!(rgba, [-10.5, 65_504.0, -65_504.0, 1.0]);
        assert_eq!(converted.validate(), Ok(()));
        Ok(())
    }

    #[test]
    fn resolves_native_ranges_and_material_flags() {
        let mut primitive = MeshPrimitive {
            indices: 12..18,
            vertices: 4..8,
            uvs: PrimitiveUvs {
                normal: 2,
                extra_offset: 8,
                extra_count: 1,
                ..PrimitiveUvs::default()
            },
            has_normals: true,
            ..MeshPrimitive::default()
        };
        let material = MaterialDesc {
            alpha_mode: MeshAlphaMode::Mask,
            alpha_cutoff: 0.25,
            double_sided: true,
            normal_texture: Some(TextureBinding {
                texture: TextureId(0),
                transform: Affine2::IDENTITY,
            }),
            ..MaterialDesc::default()
        };
        let (draw, record) = resolve_draw(&primitive, &material).unwrap();
        assert_eq!((draw.index_offset, draw.index_count, draw.vertex_offset), (12, 6, 4));
        assert_eq!(draw.shading, MeshShading::Pbr);
        assert_eq!(draw.alpha_mode, MeshAlphaMode::Mask);
        assert!(!draw.uses_scene_transmission());
        assert_eq!(MaterialFactors::from(&material).alpha_cutoff, 0.25);
        assert_eq!(record.uv_sets.normal(), 2);
        assert_eq!(record.extra_uv_offset, 8);
        assert_eq!(record.extra_uv_count, 1);
        assert_eq!(record.extra_uv_base_vertex, 4);
        assert_eq!(draw.cull_mode, vk::CullModeFlags::NONE);
        assert!(record.shading_flags.double_sided());
        assert!(record.shading_flags.disable_normal_map());

        primitive.has_tangents = true;
        let material = MaterialDesc {
            transmission_factor: 0.75,
            ..material
        };
        let (draw, record) = resolve_draw(&primitive, &material).unwrap();
        assert!(!record.shading_flags.disable_normal_map());
        assert!(draw.uses_scene_transmission());
        assert!(draw.uses_blending());
        assert_eq!(draw.alpha_mode, MeshAlphaMode::Mask);
        assert!(record.shading_flags.double_sided());
        assert!(!record.shading_flags.opaque_transmission());

        for alpha_mode in [MeshAlphaMode::Opaque, MeshAlphaMode::Blend] {
            let glass = MaterialDesc {
                alpha_mode,
                ..material.clone()
            };
            let (draw, record) = resolve_draw(&primitive, &glass).unwrap();
            assert_eq!(draw.alpha_mode, alpha_mode);
            assert_eq!(draw.pipeline_key().alpha_mode, MeshAlphaMode::Blend);
            assert_eq!(record.shading_flags.opaque_transmission(), alpha_mode == MeshAlphaMode::Opaque);
        }

        let volume = MaterialDesc {
            thickness_factor: 0.5,
            ..material.clone()
        };
        let (draw, record) = resolve_draw(&primitive, &volume).unwrap();
        assert_eq!(draw.cull_mode, vk::CullModeFlags::BACK);
        assert!(!record.shading_flags.double_sided());

        for topology in [PrimitiveTopology::Lines, PrimitiveTopology::Points] {
            let non_triangle = MeshPrimitive { topology, ..primitive.clone() };
            let (_, record) = resolve_draw(&non_triangle, &material).unwrap();
            assert!(!record.shading_flags.double_sided());
        }

        let unlit = MaterialDesc {
            shading: MeshShading::Unlit,
            ..material.clone()
        };
        let (draw, _) = resolve_draw(&primitive, &unlit).unwrap();
        assert!(!draw.uses_blending());

        primitive.has_normals = false;
        let (draw, record) = resolve_draw(&primitive, &material).unwrap();
        assert_eq!(draw.shading, MeshShading::Unlit);
        assert!(!draw.uses_scene_transmission());
        assert!(!draw.uses_blending());
        assert!(record.shading_flags.disable_normal_map());
    }
}

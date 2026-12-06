use super::basis_texture::BasisUpload;
use super::material::{MaterialBindings, ModelResources};
use super::{Scene, SceneMesh, SceneModel, UploadedMesh};
use crate::model::{
    Indices, MaterialDesc, MeshData, MeshPrimitive, ModelData, PrimitiveTopology, TextureData, TextureId, TexturePixels, TextureSource,
    Vertex,
};
use crate::renderer::{MaterialUvTransforms, MeshGeometry};
use crate::{FormatInfo, ImageData, MaterialData, MeshRenderData, MeshShading, PackedUvSets, Texture, VkError, VulkanEngine, VulkanResult};
use ash::vk;
use glam::Affine2;
use std::collections::HashSet;
use std::sync::Arc;

pub(super) struct ModelAssets {
    pub(super) meshes: Vec<Arc<UploadedMesh>>,
    _resources: Arc<ModelResources>,
}

impl SceneModel {
    /// Upload native scenes using an existing engine.
    pub fn from_model(engine: &VulkanEngine, data: &ModelData) -> VulkanResult<Self> {
        let (scenes, _) = upload_model(engine, data)?;
        Ok(scenes)
    }
}

pub(super) fn upload_model(engine: &VulkanEngine, data: &ModelData) -> VulkanResult<(SceneModel, ModelAssets)> {
    data.validate()?;
    let resources = Arc::new(upload_materials(engine, data)?);
    let default = MaterialDesc::default();
    let meshes = data
        .meshes
        .iter()
        .map(|mesh| upload_mesh(engine, data, mesh, &default, &resources))
        .collect::<VulkanResult<Vec<_>>>()?;

    let scenes = data
        .scenes
        .iter()
        .map(|scene| {
            let instances = scene
                .instances
                .iter()
                .enumerate()
                .map(|(index, instance)| {
                    let mesh = &meshes[instance.mesh.0];
                    let name = instance
                        .name
                        .clone()
                        .or_else(|| mesh.name.clone())
                        .unwrap_or_else(|| format!("Mesh instance {index}"));
                    SceneMesh::new(engine, Arc::clone(mesh), instance.transform, name, instance.enabled)
                })
                .collect::<VulkanResult<Vec<_>>>()?;
            Ok(Scene {
                name: scene.name.clone(),
                meshes: instances,
                cameras: scene.cameras.clone(),
                lights: scene.lights.clone(),
            })
        })
        .collect::<VulkanResult<Vec<_>>>()?;

    Ok((
        SceneModel {
            scenes,
            default_scene: data.default_scene,
        },
        ModelAssets {
            meshes,
            _resources: resources,
        },
    ))
}

fn upload_mesh(
    engine: &VulkanEngine, data: &ModelData, mesh: &MeshData, default: &MaterialDesc, resources: &Arc<ModelResources>,
) -> VulkanResult<Arc<UploadedMesh>> {
    let primitives = mesh
        .primitives
        .iter()
        .map(|primitive| {
            let material = primitive.material.map_or(default, |id| &data.materials[id.0]);
            let descriptor = resources.material_desc[primitive.material.map_or(0, |id| id.0 + 1)];
            let mut draw = resolve_draw(primitive, material, descriptor)?;
            if material
                .normal_texture
                .is_some_and(|binding| resources.texture_is_missing(binding.texture))
            {
                draw.material_data.set_normal_map_enabled(false);
            }
            Ok((draw, primitive.bounds))
        })
        .collect::<VulkanResult<Vec<_>>>()?;

    // Empty meshes are valid; Vulkan vertex and index bindings need nonempty buffers.
    let placeholder = [Vertex::default()];
    let vertices = if mesh.vertices.is_empty() {
        &placeholder
    } else {
        mesh.vertices.as_slice()
    };
    let device = engine.device();
    let geometry = match &mesh.indices {
        Indices::U16(indices) => MeshGeometry::upload(device, vertices, if indices.is_empty() { &[0] } else { indices }, &mesh.extra_uvs)?,
        Indices::U32(indices) => MeshGeometry::upload(device, vertices, if indices.is_empty() { &[0] } else { indices }, &mesh.extra_uvs)?,
    };
    // SAFETY: upload_model validated each primitive's ranges, signed base vertex, local
    // indices and UV accesses. The buffers contain that geometry, and each descriptor
    // was selected from the material resources retained by this mesh.
    Ok(Arc::new(unsafe {
        UploadedMesh::new(mesh.name.clone(), geometry, primitives, Arc::clone(resources))
    }))
}

pub(crate) fn resolve_draw(
    primitive: &MeshPrimitive, material: &MaterialDesc, descriptor: vk::DescriptorSet,
) -> VulkanResult<MeshRenderData> {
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
    let mut material_data = MaterialData::from_desc(material, uv_sets);
    if uvs.extra_count != 0 {
        material_data.extra_uv_offset = uvs.extra_offset;
        material_data.extra_uv_count = uvs.extra_count;
        material_data.extra_uv_base_vertex = primitive.vertices.start;
    }
    material_data.set_normal_map_enabled(shading == MeshShading::Pbr && material.normal_texture.is_some() && primitive.has_tangents);
    material_data.set_unlit_emissive_enabled(material.shading != MeshShading::Unlit);
    Ok(MeshRenderData {
        index_offset: primitive.indices.start,
        index_count: primitive.indices.end - primitive.indices.start,
        vertex_offset: primitive.vertices.start,
        topology,
        shading,
        alpha_mode: material.alpha_mode,
        descriptor,
        material_data,
    })
}

pub(crate) fn upload_materials(engine: &VulkanEngine, data: &ModelData) -> VulkanResult<ModelResources> {
    let mut usage = vec![[false; 2]; data.textures.len()];
    for material in &data.materials {
        for (texture, srgb) in material.texture_bindings().into_iter().zip([true, false, false, true, false]) {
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
    for (index, (texture, usage)) in data.textures.iter().zip(usage).enumerate() {
        let id = TextureId(index);
        let uploaded = upload_material_texture(
            engine,
            id,
            texture,
            usage,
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
        .enumerate()
        .map(|(index, material)| {
            let slots = material.texture_bindings();
            let mut textures = slots.map(|binding| binding.and_then(|binding| texture_ids[binding.texture.0]));
            if slots[0].is_some() && textures[0].is_none() {
                textures[0] = checkerboard;
            }
            MaterialBindings {
                name: material.name.as_deref().unwrap_or(if index == 0 { "default" } else { "" }),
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
    /// The pixel format cannot be filtered linearly as the sampler requires.
    Unfilterable,
}

pub(crate) fn upload_texture(engine: &VulkanEngine, id: TextureId, data: &TextureData, [linear, srgb]: [bool; 2]) -> VulkanResult<Texture> {
    upload_texture_source(engine, id, data, &data.source, [linear, srgb], |failure, reason| {
        let error = VkError::ModelTexture { texture: id, reason };
        match failure {
            SourceFailure::Basis { has_fallback: true } => {
                eprintln!("{error}. Using the decoded texture fallback.");
                Ok(())
            }
            SourceFailure::Basis { has_fallback: false } | SourceFailure::Unfilterable => Err(error),
        }
    })?
    .ok_or(VkError::EngineError("strict texture upload returned no texture"))
}

fn upload_material_texture(
    engine: &VulkanEngine, id: TextureId, data: &TextureData, usage: [bool; 2], #[cfg(feature = "gltf")] reported: &mut HashSet<usize>,
) -> VulkanResult<Option<Texture>> {
    #[cfg(feature = "gltf")]
    if let TextureSource::Gltf(imported) = &data.source {
        use crate::model::GltfImageFailure;

        for warning in &imported.warnings {
            warning.report_once(reported);
        }
        let source = match &imported.source {
            Ok(source) => source,
            Err(error) => {
                error.report_once(reported);
                return Ok(None);
            }
        };
        // Report the failed image once and continue with its fallback, or without the texture.
        return upload_texture_source(engine, id, data, source, usage, |failure, reason| {
            let image = match failure {
                SourceFailure::Basis { .. } => imported.basis_image.ok_or(VkError::EngineError("missing Basis image index"))?,
                SourceFailure::Unfilterable => imported.pixel_image.ok_or(VkError::EngineError("missing decoded image index"))?,
            };
            GltfImageFailure { image, reason }.report_once(reported);
            Ok(())
        });
    }
    upload_texture(engine, id, data, usage).map(Some)
}

fn upload_texture_source(
    engine: &VulkanEngine, id: TextureId, data: &TextureData, source: &TextureSource, [linear, srgb]: [bool; 2],
    mut on_failure: impl FnMut(SourceFailure, String) -> VulkanResult<()>,
) -> VulkanResult<Option<Texture>> {
    let device = engine.device();
    let pixels = match source {
        TextureSource::Pixels(pixels) => pixels,
        #[cfg(feature = "gltf")]
        TextureSource::Gltf(_) => return Err(VkError::EngineError("expected resolved glTF texture source")),
        TextureSource::BasisKtx2 {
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
            match BasisUpload::prepare(device, bytes, (linear || srgb).then_some(srgb).or(*expected_srgb)) {
                Ok(upload) => return upload.upload(device, data.sampler).map(Some),
                Err(reason) => {
                    on_failure(SourceFailure::Basis { has_fallback: fallback.is_some() }, reason)?;
                    let Some(pixels) = fallback else { return Ok(None) };
                    pixels
                }
            }
        }
    };
    // Material textures are bound to float samplers. Recheck here because not every
    // caller validates the whole model first.
    pixels.validate().map_err(|reason| VkError::ModelTexture {
        texture: id,
        reason: reason.into(),
    })?;
    let TexturePixels {
        size,
        format,
        bytes,
        options,
    } = pixels;
    if data.sampler.uses_linear_filtering() && !device.supports_linear_sampling(*format) {
        let reason = format!("{format:?} does not support linear filtering on this device; use a nearest-filtering sampler");
        on_failure(SourceFailure::Unfilterable, reason)?;
        return Ok(None);
    }
    let block = FormatInfo::try_from(*format)?.block_extent;
    if block.width != 1 || block.height != 1 {
        if options.gen_mipmaps && *size != [1, 1] {
            return Err(VkError::ModelTexture {
                texture: id,
                reason: "cannot generate mipmaps from compressed pixels".into(),
            });
        }
        return Texture::from_mip_levels_with_swizzle(device, (*size).into(), *format, &[bytes], Some(data.sampler), options.swizzle)
            .map(Some);
    }
    Texture::new(
        device,
        (*size).into(),
        *format,
        ImageData::Single(bytes),
        Some(data.sampler),
        *options,
    )
    .map(Some)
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
        let draw = resolve_draw(&primitive, &material, vk::DescriptorSet::null()).unwrap();
        assert_eq!((draw.index_offset, draw.index_count, draw.vertex_offset), (12, 6, 4));
        assert_eq!(draw.shading, MeshShading::Pbr);
        assert_eq!(draw.alpha_mode, MeshAlphaMode::Mask);
        assert_eq!(draw.material_data.alpha_cutoff, 0.25);
        assert_eq!(draw.material_data.uv_sets.normal(), 2);
        assert_eq!(draw.material_data.extra_uv_offset, 8);
        assert_eq!(draw.material_data.extra_uv_count, 1);
        assert_eq!(draw.material_data.extra_uv_base_vertex, 4);
        assert_eq!(draw.material_data.cull_mode(), vk::CullModeFlags::NONE);
        assert!(draw.material_data.shading_flags.disable_normal_map());

        primitive.has_tangents = true;
        let draw = resolve_draw(&primitive, &material, vk::DescriptorSet::null()).unwrap();
        assert!(!draw.material_data.shading_flags.disable_normal_map());

        primitive.has_normals = false;
        let draw = resolve_draw(&primitive, &material, vk::DescriptorSet::null()).unwrap();
        assert_eq!(draw.shading, MeshShading::Unlit);
        assert!(draw.material_data.shading_flags.disable_normal_map());
    }
}

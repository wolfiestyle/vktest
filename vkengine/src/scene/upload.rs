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
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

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
    let started = Instant::now();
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

    tracing::info!(
        scenes = scenes.len(),
        meshes = meshes.len(),
        textures = data.textures.len(),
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
    let mut material_data = MaterialData::from_desc(material, uv_sets, uvs.transmission, uvs.thickness)?;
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
    let mut uploaded_images = UploadedImages::default();
    #[cfg(feature = "gltf")]
    let mut reported = HashSet::new();
    for (index, (texture, usage)) in data.textures.iter().zip(usage).enumerate() {
        let id = TextureId(index);
        let uploaded = upload_material_texture(
            engine,
            id,
            texture,
            usage,
            &mut uploaded_images,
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
    /// The device cannot upload the pixels with the required sampling or mip capabilities.
    Pixels,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ImageUploadKey {
    // These pointers identify the shared glTF payloads, which outlive this per-model cache.
    Basis(*const u8, Option<bool>),
    #[cfg(feature = "gltf")]
    Pixels(*const TexturePixels, vk::Format, u32),
}

#[derive(Default)]
struct UploadedImages(HashMap<ImageUploadKey, Texture>);

impl UploadedImages {
    fn get(&self, key: Option<ImageUploadKey>, sampler: crate::SamplerOptions) -> VulkanResult<Option<Texture>> {
        key.and_then(|key| self.0.get(&key))
            .map(|texture| Ok(texture.with_sampler(texture.device().get_sampler(sampler)?)))
            .transpose()
    }

    fn remember(&mut self, key: Option<ImageUploadKey>, texture: &Texture) {
        if let Some(key) = key {
            self.0.insert(key, texture.with_sampler(texture.info().sampler));
        }
    }
}

#[cfg(feature = "gltf")]
pub(crate) fn upload_texture(engine: &VulkanEngine, id: TextureId, data: &TextureData) -> VulkanResult<Texture> {
    upload_texture_strict(engine, id, data, [false, false], &mut UploadedImages::default())
}

fn upload_texture_strict(
    engine: &VulkanEngine, id: TextureId, data: &TextureData, usage: [bool; 2], uploaded: &mut UploadedImages,
) -> VulkanResult<Texture> {
    upload_texture_source(engine, id, data, usage, uploaded, |failure, reason| {
        let error = VkError::ModelTexture { texture: id, reason };
        match failure {
            SourceFailure::Basis { has_fallback: true } => {
                tracing::warn!(texture_id = id.0, error = %error, "Trying decoded pixels after Basis transcode failed");
                Ok(())
            }
            SourceFailure::Basis { has_fallback: false } | SourceFailure::Pixels => Err(error),
        }
    })?
    .ok_or(VkError::internal("upload_texture", "strict texture upload returned no texture"))
}

fn upload_material_texture(
    engine: &VulkanEngine, id: TextureId, data: &TextureData, usage: [bool; 2], uploaded: &mut UploadedImages,
    #[cfg(feature = "gltf")] reported: &mut HashSet<usize>,
) -> VulkanResult<Option<Texture>> {
    #[cfg(feature = "gltf")]
    if let TextureSource::Gltf(imported) = &data.source
        && imported.allow_missing
    {
        use crate::model::GltfImageFailure;

        for warning in &imported.warnings {
            warning.report_once(reported);
        }
        if let Err(error) = &imported.source {
            error.report_once(reported);
            return Ok(None);
        }
        // Report the failed image once and continue with its fallback, or without the texture.
        return upload_texture_source(engine, id, data, usage, uploaded, |failure, reason| {
            let image = match failure {
                SourceFailure::Basis { .. } => imported
                    .basis_image
                    .ok_or(VkError::internal("upload_material_texture", "missing Basis image index"))?,
                SourceFailure::Pixels => imported
                    .pixel_image
                    .ok_or(VkError::internal("upload_material_texture", "missing decoded image index"))?,
            };
            GltfImageFailure { image, reason }.report_once(reported);
            Ok(())
        });
    }
    upload_texture_strict(engine, id, data, usage, uploaded).map(Some)
}

struct BasisSource<'a> {
    bytes: &'a [u8],
    expected_srgb: Option<bool>,
}

fn upload_texture_source(
    engine: &VulkanEngine, id: TextureId, data: &TextureData, [linear, srgb]: [bool; 2], uploaded: &mut UploadedImages,
    mut on_failure: impl FnMut(SourceFailure, String) -> VulkanResult<()>,
) -> VulkanResult<Option<Texture>> {
    let device = engine.device();
    let (pixels, basis, imported) = match &data.source {
        TextureSource::Pixels(pixels) => (Some(pixels), None, false),
        #[cfg(feature = "gltf")]
        TextureSource::Gltf(imported) => {
            use crate::model::GltfTextureImage;
            match imported.source.as_ref().map_err(|error| VkError::GltfImage {
                image: error.image,
                reason: error.reason.clone(),
            })? {
                GltfTextureImage::Pixels(pixels) => (Some(pixels.as_ref()), None, true),
                GltfTextureImage::BasisKtx2 {
                    bytes,
                    fallback,
                    expected_srgb,
                } => (
                    fallback.as_deref(),
                    Some(BasisSource {
                        bytes,
                        expected_srgb: *expected_srgb,
                    }),
                    true,
                ),
            }
        }
        TextureSource::BasisKtx2 {
            bytes,
            fallback,
            expected_srgb,
        } => (
            fallback.as_ref(),
            Some(BasisSource {
                bytes,
                expected_srgb: *expected_srgb,
            }),
            false,
        ),
    };
    if let Some(BasisSource { bytes, expected_srgb }) = basis {
        if linear && srgb {
            return Err(VkError::ModelTexture {
                texture: id,
                reason: "use separate textures for linear and sRGB bindings".into(),
            });
        }
        let expected_srgb = (linear || srgb).then_some(srgb).or(expected_srgb);
        let key = imported.then(|| ImageUploadKey::Basis(bytes.as_ptr(), expected_srgb));
        if let Some(texture) = uploaded.get(key, data.sampler)? {
            return Ok(Some(texture));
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
                    SourceFailure::Basis {
                        has_fallback: pixels.is_some(),
                    },
                    reason,
                )?;
            }
        }
    }
    let Some(pixels) = pixels else { return Ok(None) };
    let basis_fallback = basis.is_some();
    // Material textures are bound to float samplers. Recheck here because not every
    // caller validates the whole model first.
    pixels.validate().map_err(|reason| VkError::ModelTexture {
        texture: id,
        reason: reason.into(),
    })?;
    let source_format = pixels.format;
    #[cfg(feature = "gltf")]
    let converted;
    #[cfg(feature = "gltf")]
    let (pixels, options, key) = if imported {
        let (format, mip_levels) = select_gltf_pixel_format(pixels, data.sampler, |format, levels, linear| {
            device.supports_texture_upload(pixels.size.into(), format, levels, linear)
        })?;
        let Some(format) = format else {
            on_failure(
                SourceFailure::Pixels,
                format!(
                    "no compatible format for {:?} supports this image, sampler and mip count ({mip_levels})",
                    pixels.format
                ),
            )?;
            return Ok(None);
        };
        let key = Some(ImageUploadKey::Pixels(std::ptr::from_ref(pixels), format, mip_levels));
        if let Some(texture) = uploaded.get(key, data.sampler)? {
            return Ok(Some(texture));
        }
        let pixels = if format == pixels.format {
            pixels
        } else {
            converted = convert_gltf_pixels(pixels, format)?;
            &converted
        };
        let options = crate::TextureOptions {
            gen_mipmaps: mip_levels > 1,
            ..pixels.options
        };
        (pixels, options, key)
    } else {
        (pixels, pixels.options, None)
    };
    #[cfg(not(feature = "gltf"))]
    let (options, key) = (pixels.options, None);
    let TexturePixels { size, format, bytes, .. } = pixels;
    if data.sampler.uses_linear_filtering() && !device.supports_linear_sampling(*format) {
        let reason = format!("{format:?} does not support linear filtering on this device; use a nearest-filtering sampler");
        on_failure(SourceFailure::Pixels, reason)?;
        return Ok(None);
    }
    let block = FormatInfo::try_from(*format)?.block_extent;
    let compressed = block.width != 1 || block.height != 1;
    let texture = if compressed {
        if options.gen_mipmaps && *size != [1, 1] {
            return Err(VkError::ModelTexture {
                texture: id,
                reason: "cannot generate mipmaps from compressed pixels".into(),
            });
        }
        Texture::from_mip_levels_with_swizzle(device, (*size).into(), *format, &[bytes], Some(data.sampler), options.swizzle)?
    } else {
        Texture::new(
            device,
            (*size).into(),
            *format,
            ImageData::Single(bytes),
            Some(data.sampler),
            options,
        )?
    };
    let upload_path = if *format != source_format {
        "pixel_conversion"
    } else if compressed {
        "compressed_pixels"
    } else if imported || basis_fallback {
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

#[cfg(feature = "gltf")]
fn select_gltf_pixel_format(
    pixels: &TexturePixels, sampler: crate::SamplerOptions, mut supports: impl FnMut(vk::Format, u32, bool) -> VulkanResult<bool>,
) -> VulkanResult<(Option<vk::Format>, u32)> {
    use vk::Format;
    let mip_levels = if pixels.options.gen_mipmaps && sampler.mipmapping {
        pixels.size[0].max(pixels.size[1]).ilog2() + 1
    } else {
        1
    };
    let alternatives: &[_] = match pixels.format {
        Format::R8_SRGB => &[Format::R8G8B8A8_SRGB],
        Format::R8_UNORM | Format::R8G8_UNORM => &[Format::R8G8B8A8_UNORM],
        // Half-float filtering and blits are mandatory, but conversion can round texels.
        Format::R16_UNORM | Format::R16G16_UNORM => &[Format::R16G16B16A16_UNORM, Format::R32G32B32A32_SFLOAT, Format::R16G16B16A16_SFLOAT],
        Format::R16G16B16A16_UNORM => &[Format::R32G32B32A32_SFLOAT, Format::R16G16B16A16_SFLOAT],
        Format::R32G32B32A32_SFLOAT => &[Format::R16G16B16A16_SFLOAT],
        _ => &[],
    };
    for format in std::iter::once(pixels.format).chain(alternatives.iter().copied()) {
        if supports(format, mip_levels, sampler.uses_linear_filtering())? {
            return Ok((Some(format), mip_levels));
        }
    }
    Ok((None, mip_levels))
}

#[cfg(feature = "gltf")]
fn convert_gltf_pixels(pixels: &TexturePixels, format: vk::Format) -> VulkanResult<TexturePixels> {
    use vk::Format;
    let source_size = FormatInfo::try_from(pixels.format)?.size;
    let target_size = FormatInfo::try_from(format)?.size;
    let size = (pixels.bytes.len() / source_size)
        .checked_mul(target_size)
        .ok_or(VkError::invalid_argument(
            "glTF pixel conversion",
            "pixels / format",
            "converted texture byte count overflows",
        ))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|source| VkError::GltfTextureAllocation { bytes: size, source })?;
    for texel in pixels.bytes.chunks_exact(source_size) {
        // Keep the original component swizzle. In particular, a second luma/alpha
        // component stays in G so the view still selects it as alpha.
        match format {
            Format::R8G8B8A8_UNORM | Format::R8G8B8A8_SRGB => {
                bytes.extend_from_slice(&[texel[0], texel.get(1).copied().unwrap_or(0), 0, u8::MAX]);
            }
            Format::R16G16B16A16_SFLOAT if pixels.format == Format::R32G32B32A32_SFLOAT => {
                let rgba: [f32; 4] = bytemuck::pod_read_unaligned(texel);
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
            _ => return Err(VkError::internal("convert_gltf_pixels", "unsupported conversion target selected")),
        }
    }
    Ok(TexturePixels {
        size: pixels.size,
        format,
        bytes,
        options: pixels.options,
    })
}

#[cfg(feature = "gltf")]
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

    #[cfg(feature = "gltf")]
    #[test]
    fn chooses_a_gltf_format_for_the_sampler_and_mip_chain() -> VulkanResult<()> {
        use vk::Format;
        let pixels = TexturePixels {
            size: [4, 2],
            format: Format::R8_SRGB,
            bytes: vec![64; 8],
            options: crate::TextureOptions {
                gen_mipmaps: true,
                ..Default::default()
            },
        };
        let sampler = crate::SamplerOptions {
            mipmapping: false,
            ..Default::default()
        };
        let supports = |format, levels, linear: bool| {
            assert!(linear);
            Ok(format == Format::R8G8B8A8_SRGB || (format == Format::R8_SRGB && levels == 1))
        };
        assert_eq!(select_gltf_pixel_format(&pixels, sampler, supports)?, (Some(Format::R8_SRGB), 1));
        assert_eq!(
            select_gltf_pixel_format(&pixels, Default::default(), supports)?,
            (Some(Format::R8G8B8A8_SRGB), 3)
        );
        assert_eq!(select_gltf_pixel_format(&pixels, sampler, |_, _, _| Ok(false))?, (None, 1));
        Ok(())
    }

    #[cfg(feature = "gltf")]
    #[test]
    fn tries_half_float_after_precision_preserving_formats() -> VulkanResult<()> {
        use vk::Format;
        let mut pixels = TexturePixels {
            size: [1, 1],
            format: Format::R16G16_UNORM,
            bytes: vec![0; 4],
            options: Default::default(),
        };
        let sampler = crate::SamplerOptions::default();
        let mut tried = Vec::new();
        let (format, _) = select_gltf_pixel_format(&pixels, sampler, |format, _, _| {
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
        pixels.format = Format::R32G32B32A32_SFLOAT;
        pixels.bytes.resize(16, 0);
        for available in [Format::R32G32B32A32_SFLOAT, Format::R16G16B16A16_SFLOAT] {
            let (format, _) = select_gltf_pixel_format(&pixels, sampler, |format, _, _| {
                Ok(format == available || format == Format::R16G16B16A16_SFLOAT)
            })?;
            assert_eq!(format, Some(available));
        }
        Ok(())
    }

    #[cfg(feature = "gltf")]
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
                bytes: pixels.bytes.into_owned(),
                options: crate::TextureOptions {
                    swizzle: pixels.swizzle,
                    ..Default::default()
                },
            }
        };
        let rgba8 = convert_gltf_pixels(&make_pixels(&source_8), Format::R8G8B8A8_UNORM)?;
        assert_eq!(rgba8.bytes, [69, 141, 0, 255]);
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
        let rgba16 = convert_gltf_pixels(&pixels, Format::R16G16B16A16_UNORM)?;
        assert_eq!(rgba16.bytes, [257u16, 45001, 0, u16::MAX].map(u16::to_ne_bytes).concat());
        let rgba32 = convert_gltf_pixels(&pixels, Format::R32G32B32A32_SFLOAT)?;
        let words = rgba32.bytes.as_chunks::<4>().0;
        assert_eq!(f32::from_ne_bytes(words[0]), 257.0 / 65535.0);
        assert_eq!(f32::from_ne_bytes(words[1]), 45001.0 / 65535.0);
        assert_eq!(rgba32.options.swizzle.unwrap().a, vk::ComponentSwizzle::G);

        let rgba_half = convert_gltf_pixels(&pixels, Format::R16G16B16A16_SFLOAT)?;
        assert_eq!(rgba_half.options.swizzle.unwrap().a, vk::ComponentSwizzle::G);
        assert_eq!(rgba_half.bytes, [0x1c04u16, 0x397e, 0, 0x3c00].map(u16::to_ne_bytes).concat());
        Ok(())
    }

    #[cfg(feature = "gltf")]
    #[test]
    fn half_float_fallback_rounds_and_saturates_finite_hdr_texels() -> VulkanResult<()> {
        use vk::Format;
        let pixels = TexturePixels {
            size: [1, 1],
            format: Format::R32G32B32A32_SFLOAT,
            bytes: bytemuck::bytes_of(&[-10.5f32, 100_000.0, -100_000.0, 1.0 + 1.0 / 2048.0]).to_vec(),
            options: Default::default(),
        };
        let converted = convert_gltf_pixels(&pixels, Format::R16G16B16A16_SFLOAT)?;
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
        let draw = resolve_draw(&primitive, &material, vk::DescriptorSet::null()).unwrap();
        assert_eq!((draw.index_offset, draw.index_count, draw.vertex_offset), (12, 6, 4));
        assert_eq!(draw.shading, MeshShading::Pbr);
        assert_eq!(draw.alpha_mode, MeshAlphaMode::Mask);
        assert!(!draw.uses_scene_transmission());
        assert_eq!(draw.material_data.alpha_cutoff, 0.25);
        assert_eq!(draw.material_data.uv_sets.normal(), 2);
        assert_eq!(draw.material_data.extra_uv_offset, 8);
        assert_eq!(draw.material_data.extra_uv_count, 1);
        assert_eq!(draw.material_data.extra_uv_base_vertex, 4);
        assert_eq!(draw.material_data.cull_mode(), vk::CullModeFlags::NONE);
        assert!(draw.material_data.shading_flags.disable_normal_map());

        primitive.has_tangents = true;
        let material = MaterialDesc {
            transmission_factor: 0.75,
            ..material
        };
        let draw = resolve_draw(&primitive, &material, vk::DescriptorSet::null()).unwrap();
        assert!(!draw.material_data.shading_flags.disable_normal_map());
        assert!(draw.uses_scene_transmission());
        assert_eq!(draw.alpha_mode, MeshAlphaMode::Mask);

        primitive.has_normals = false;
        let draw = resolve_draw(&primitive, &material, vk::DescriptorSet::null()).unwrap();
        assert_eq!(draw.shading, MeshShading::Unlit);
        assert!(!draw.uses_scene_transmission());
        assert!(draw.material_data.shading_flags.disable_normal_map());
    }
}

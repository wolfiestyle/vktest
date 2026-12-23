//! Import and upload glTF models for the engine's mesh renderer.

#[cfg(test)]
mod lod;

use crate::model::{
    GltfImageDiagnostics, GltfImageFailure, ImageId, MaterialDesc, ModelData, TextureBinding, TextureData, TextureFormatSelection,
    TextureId, TextureImage, TextureMipSelection, TexturePixels, TextureSource, TextureUploadOptions,
};
use crate::scene::upload::upload_texture;
use crate::scene::{ModelId, SceneModel, SceneRenderer};
use crate::texture::decoded_pixels;
use crate::{
    Camera, LightData, MaterialData, MeshAlphaMode, MeshShading, PackedUvSets, SamplerOptions, Texture, TextureOptions, VkError,
    VulkanEngine, VulkanResult,
};
use ash::vk;
use glam::Vec3;
use gltf_import::{AlphaMode, GltfData, Material, TextureInfo, TextureUvSets};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

pub use crate::model::GltfImagePolicy;
pub use crate::scene::{BlendRenderer as GltfBlendRenderer, Scene as GltfScene, SceneMesh as GltfMesh, SceneModel as GltfModel};
pub use gltf_import as import;

impl SceneRenderer {
    pub fn load_gltf(&mut self, path: impl AsRef<Path>) -> VulkanResult<ModelId> {
        self.load_gltf_with_image_policy(path, GltfImagePolicy::default())
    }

    pub fn load_gltf_with_image_policy(&mut self, path: impl AsRef<Path>, policy: GltfImagePolicy) -> VulkanResult<ModelId> {
        let data = GltfData::from_file(path)?;
        if data.scenes.is_empty() {
            return Err(VkError::GltfNoScenes);
        }
        self.upload_model(&ModelData::from_owned_gltf_with_image_policy(data, policy)?)
    }

    /// Upload a document that was imported separately, for example on a loading thread.
    pub fn upload_gltf(&mut self, data: &GltfData) -> VulkanResult<ModelId> {
        self.upload_gltf_with_image_policy(data, GltfImagePolicy::default())
    }

    pub fn upload_gltf_with_image_policy(&mut self, data: &GltfData, policy: GltfImagePolicy) -> VulkanResult<ModelId> {
        if data.scenes.is_empty() {
            return Err(VkError::GltfNoScenes);
        }
        self.upload_model(&ModelData::from_gltf_with_image_policy(data, policy)?)
    }
}

impl SceneModel {
    /// Load a `.gltf` or `.glb` file, resolving external assets relative to it.
    pub fn from_file(engine: &VulkanEngine, path: impl AsRef<Path>) -> VulkanResult<Self> {
        Self::from_model(engine, &ModelData::try_from(GltfData::from_file(path)?)?)
    }

    /// Load a self-contained glTF document or GLB from memory.
    pub fn from_memory(engine: &VulkanEngine, bytes: &[u8]) -> VulkanResult<Self> {
        Self::from_model(engine, &ModelData::try_from(GltfData::from_memory(bytes)?)?)
    }

    /// Upload an already imported document using this engine's device and sampler cache.
    pub fn from_gltf(engine: &VulkanEngine, gltf: &GltfData) -> VulkanResult<Self> {
        Self::from_model(engine, &ModelData::from_gltf(gltf)?)
    }
}

impl ModelData {
    /// Convert an already decoded glTF document to native CPU-side model data.
    pub fn from_gltf(gltf: &GltfData) -> VulkanResult<Self> {
        Self::from_gltf_with_image_policy(gltf, GltfImagePolicy::default())
    }

    pub fn from_gltf_with_image_policy(gltf: &GltfData, policy: GltfImagePolicy) -> VulkanResult<Self> {
        let mut model = Self::from_gltf_document(gltf, policy)?;
        model.meshes = gltf.meshes.clone();
        Ok(model)
    }

    /// Convert an owned glTF document and reuse its geometry buffers.
    pub fn from_owned_gltf_with_image_policy(gltf: GltfData, policy: GltfImagePolicy) -> VulkanResult<Self> {
        let mut model = Self::from_gltf_document(&gltf, policy)?;
        model.meshes = gltf.meshes;
        Ok(model)
    }

    fn from_gltf_document(gltf: &GltfData, policy: GltfImagePolicy) -> VulkanResult<Self> {
        // The caller can edit node references after import.
        gltf.validate_scene_graph()?;
        // Imported ranges are checked on construction, but callers can edit the meshes.
        for mesh in &gltf.meshes {
            for primitive in &mesh.primitives {
                if mesh.vertices.get(primitive.vertex_range()).is_none() {
                    return Err(VkError::invalid_argument(
                        "glTF mesh conversion",
                        "mesh",
                        "primitive vertex range is outside the mesh",
                    ));
                }
            }
        }
        let mut model = convert_materials_and_textures(gltf, policy)?;
        let bound = gltf.bound_hierarchy()?;
        use vktest_shared::hierarchy::{PrefabId, SourceNodeId};
        let resources = &mut model.prefab_resources;
        resources.cameras = gltf
            .cameras
            .iter()
            .map(|c| Camera::from_gltf_transform(c, glam::Affine3A::IDENTITY))
            .collect();
        resources.lights = gltf
            .lights
            .iter()
            .map(|l| LightData::from_gltf_transform(l, glam::Affine3A::IDENTITY))
            .collect();
        resources.groups = gltf
            .node_lods()?
            .into_iter()
            .map(|g| crate::model::NodeLod {
                root: g.root,
                alternatives: g.alternatives,
                coverage: g.coverage,
            })
            .collect();
        let resolve = |i| {
            bound
                .hierarchy
                .resolve(SourceNodeId(i))
                .ok_or_else(|| VkError::invalid_argument("glTF skin", "node", "missing skin node"))
        };
        for node in gltf.document.nodes() {
            if let Some(skin) = node.skin() {
                let joints = skin
                    .joints()
                    .map(|joint| resolve(joint.index()))
                    .collect::<VulkanResult<Vec<_>>>()?;
                resources.dependencies.push((resolve(node.index())?, joints));
            }
        }
        let names = |i: usize| gltf.meshes.get(i).map(|mesh| mesh.name.clone());
        for index in 0..bound.hierarchy.prefab_count() {
            let prefab = bound.hierarchy.prefab(PrefabId(index)).expect("in-range prefab");
            model.scenes.push(resources.build(&bound, prefab, &names)?);
        }
        model.default_scene = bound.hierarchy.default_prefab().map(|id| id.0);
        model.hierarchy = Some(std::sync::Arc::new(bound));
        Ok(model)
    }
}

impl TryFrom<GltfData> for ModelData {
    type Error = VkError;

    /// Convert a decoded glTF document, reusing its owned geometry buffers.
    fn try_from(gltf: GltfData) -> VulkanResult<Self> {
        Self::from_owned_gltf_with_image_policy(gltf, GltfImagePolicy::default())
    }
}

impl VulkanEngine {
    pub fn create_gltf_texture(&self, tex_data: &gltf_import::Texture, gltf: &GltfData) -> VulkanResult<Texture> {
        let mut images = ImagePayloads::default();
        let texture = convert_texture(gltf, tex_data, tex_data.srgb, GltfImagePolicy::Strict, &mut images)?;
        upload_texture(self, TextureId(0), &texture, &images.images).map_err(|error| match (error, tex_data.basis_image) {
            (VkError::ModelTexture { reason, .. }, Some(id)) => VkError::GltfImage { image: id.0, reason },
            (error, _) => error,
        })
    }
}

fn convert_materials_and_textures(gltf: &GltfData, policy: GltfImagePolicy) -> VulkanResult<ModelData> {
    let usage = texture_usage(&gltf.materials, gltf.textures.len())?;
    let mut images = ImagePayloads::default();
    let mut textures = gltf
        .textures
        .iter()
        .zip(&usage)
        .map(|(texture, &[linear, srgb])| {
            convert_texture(
                gltf,
                texture,
                (linear || srgb).then_some(srgb).or(texture.srgb),
                policy,
                &mut images,
            )
        })
        .collect::<VulkanResult<Vec<_>>>()?;
    let mut linear_ids = vec![None; gltf.textures.len()];
    for (index, (texture, &[linear, srgb])) in gltf.textures.iter().zip(&usage).enumerate() {
        if linear && srgb {
            // The two formats may need independently filtered mip chains.
            linear_ids[index] = Some(TextureId(textures.len()));
            textures.push(convert_texture(gltf, texture, Some(false), policy, &mut images)?);
        }
    }
    let materials = gltf
        .materials
        .iter()
        .map(|material| {
            convert_material(material, |index, srgb| {
                if srgb {
                    TextureId(index)
                } else {
                    linear_ids[index].unwrap_or(TextureId(index))
                }
            })
        })
        .collect();
    Ok(ModelData {
        materials,
        textures,
        images: images.images,
        gltf_image_policy: policy,
        gltf_image_diagnostics: images.diagnostics,
        ..ModelData::default()
    })
}

fn texture_usage(materials: &[Material], count: usize) -> VulkanResult<Vec<[bool; 2]>> {
    let mut usage = vec![[false; 2]; count];
    for material in materials {
        for (binding, srgb) in material_texture_bindings(material) {
            if let Some(binding) = binding {
                let usage = usage.get_mut(binding.id).ok_or(VkError::invalid_argument(
                    "glTF material conversion",
                    "gltf.materials",
                    "material references a missing texture",
                ))?;
                usage[usize::from(srgb)] = true;
            }
        }
    }

    Ok(usage)
}

/// A decoded texture eligible for upload before model conversion finishes.
pub struct GltfTextureUpload {
    pub(crate) id: TextureId,
    pub(crate) data: TextureData,
    pub(crate) pixels: TexturePixels,
}

/// Queue shared pixel allocations as they become available. Alternate sources
/// requiring fallback decisions are resolved by normal model conversion.
pub fn import_images_with_uploads(
    import: &import::GltfImport, ready: impl Fn(GltfTextureUpload) + Sync,
) -> VulkanResult<Vec<import::Image>> {
    let usage = texture_usage(import.materials(), import.textures().len())?;
    let mut by_image = HashMap::new();
    for (index, texture) in import.textures().iter().enumerate() {
        if texture.basis_image.is_none()
            && texture.webp_image.is_none()
            && let Some(image) = texture.image
        {
            by_image.entry(image).or_insert_with(Vec::new).push(index);
        }
    }
    Ok(import.import_images_with(|id, image| {
        let (Some(indices), import::ImageData::Decoded(decoded)) = (by_image.get(&id), &image.data) else {
            return;
        };
        for &index in indices {
            let texture = &import.textures()[index];
            for srgb in [false, true] {
                if !usage[index][usize::from(srgb)] {
                    continue;
                }
                // A conversion allocating fresh bytes cannot be reused by identity.
                if matches!(decoded.as_ref(), image::DynamicImage::ImageLumaA8(_)) && srgb {
                    continue;
                }
                let pixels = decoded_pixels(decoded, srgb);
                if !matches!(pixels.bytes, std::borrow::Cow::Borrowed(_)) {
                    continue;
                }
                ready(GltfTextureUpload {
                    id: TextureId(index),
                    data: texture_data(texture, TextureSource::Pixels(ImageId(0))),
                    pixels: shared_pixels(decoded, pixels),
                });
            }
        }
    }))
}

fn material_texture_bindings(material: &Material) -> [(Option<TextureInfo>, bool); 7] {
    [
        (material.color_tex, true),
        (material.metallic_roughness_tex, false),
        (material.normal_tex, false),
        (material.emissive_tex, true),
        (material.occlusion_tex, false),
        (material.transmission_tex, false),
        (material.thickness_tex, false),
    ]
}

fn convert_material(material: &Material, texture_id: impl Fn(usize, bool) -> TextureId) -> MaterialDesc {
    let [
        base_color_texture,
        metallic_roughness_texture,
        normal_texture,
        emissive_texture,
        occlusion_texture,
        transmission_texture,
        thickness_texture,
    ] = material_texture_bindings(material).map(|(binding, srgb)| {
        binding.map(|binding| TextureBinding {
            texture: texture_id(binding.id, srgb),
            transform: binding.transform.affine(),
        })
    });
    MaterialDesc {
        name: material.name.clone(),
        shading: if material.unlit { MeshShading::Unlit } else { MeshShading::Pbr },
        alpha_mode: match material.alpha_mode {
            AlphaMode::Mask => MeshAlphaMode::Mask,
            AlphaMode::Opaque => MeshAlphaMode::Opaque,
            AlphaMode::Blend => MeshAlphaMode::Blend,
        },
        alpha_cutoff: material.alpha_cutoff,
        double_sided: material.double_sided,
        base_color: material.base_color.into(),
        metallic: material.metallic,
        roughness: material.roughness,
        normal_scale: material.normal_scale,
        occlusion_strength: material.occlusion_strength,
        transmission_factor: material.transmission_factor,
        ior: material.ior,
        thickness_factor: material.thickness_factor,
        attenuation_distance: material.attenuation_distance,
        attenuation_color: material.attenuation_color.into(),
        emissive: material.emissive.into(),
        emissive_strength: material.emissive_strength,
        base_color_texture,
        metallic_roughness_texture,
        normal_texture,
        emissive_texture,
        occlusion_texture,
        transmission_texture,
        thickness_texture,
    }
}

#[derive(Default)]
struct ImagePayloads {
    images: Vec<TextureImage>,
    pixels: HashMap<(usize, bool), ImageId>,
    basis: HashMap<gltf_import::ImageId, ImageId>,
    reported: HashSet<usize>,
    diagnostics: GltfImageDiagnostics,
}

fn convert_texture(
    gltf: &GltfData, texture: &gltf_import::Texture, expected_srgb: Option<bool>, policy: GltfImagePolicy, images: &mut ImagePayloads,
) -> VulkanResult<TextureData> {
    let mut warnings = Vec::new();
    let source = convert_texture_source(gltf, texture, expected_srgb, &mut warnings, images);
    if policy == GltfImagePolicy::Strict {
        for warning in warnings {
            warning.report_once(&mut images.reported);
        }
    } else {
        images.diagnostics.warnings.extend(warnings);
    }
    let source = match source {
        Ok(source) => source,
        Err(VkError::GltfImage { image, reason }) if policy == GltfImagePolicy::Fallback => {
            TextureSource::Missing(GltfImageFailure { image, reason })
        }
        Err(error) => return Err(error),
    };
    Ok(texture_data(texture, source))
}

fn texture_data(texture: &import::Texture, source: TextureSource) -> TextureData {
    TextureData {
        name: texture.name.clone(),
        sampler: SamplerOptions::from_gltf(texture),
        source,
        upload: TextureUploadOptions {
            format: TextureFormatSelection::Automatic,
            mipmaps: TextureMipSelection::FromSampler,
        },
    }
}

// Keep the decoder allocation alive through upload, even for borrowed imports.
struct SharedPixels(std::sync::Arc<image::DynamicImage>);

impl AsRef<[u8]> for SharedPixels {
    fn as_ref(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

fn shared_pixels(decoded: &std::sync::Arc<image::DynamicImage>, pixels: crate::texture::DecodedPixels<'_>) -> TexturePixels {
    TexturePixels {
        size: pixels.size,
        format: pixels.format,
        bytes: match pixels.bytes {
            std::borrow::Cow::Borrowed(raw) => {
                debug_assert!(std::ptr::eq(raw, decoded.as_bytes()));
                bytes::Bytes::from_owner(SharedPixels(decoded.clone()))
            }
            std::borrow::Cow::Owned(converted) => converted.into(),
        },
        options: TextureOptions {
            gen_mipmaps: true,
            swizzle: pixels.swizzle,
        },
    }
}

fn convert_texture_source(
    gltf: &GltfData, texture: &gltf_import::Texture, expected_srgb: Option<bool>, warnings: &mut Vec<GltfImageFailure>,
    images: &mut ImagePayloads,
) -> VulkanResult<TextureSource> {
    let mut to_pixels = |warnings: &mut Vec<GltfImageFailure>| -> VulkanResult<ImageId> {
        let (decoded, srgb, id) = decoded_gltf_texture(texture, gltf, warnings)?;
        let srgb = expected_srgb.unwrap_or(srgb);
        Ok(*images.pixels.entry((id, srgb)).or_insert_with(|| {
            let started = Instant::now();
            let source = decoded.color();
            let pixels = decoded_pixels(decoded, srgb);
            let image = ImageId(images.images.len());
            let (format, size) = (pixels.format, pixels.size);
            images.images.push(TextureImage::Pixels(shared_pixels(decoded, pixels)));
            images.diagnostics.original_indices.insert(image, id);
            tracing::debug!(?id, ?source, ?format, ?size, elapsed = ?started.elapsed(), "Prepared glTF pixels");
            image
        }))
    };
    let source = if let Some(id) = texture.basis_image {
        let allow_fallback = (texture.image.is_some() || texture.webp_image.is_some())
            && !gltf.document.extensions_required().any(|name| name == "KHR_texture_basisu");
        let image = gltf.images.get(id.0).ok_or(VkError::invalid_argument(
            "glTF texture conversion",
            "texture",
            "references a missing image",
        ))?;
        let bytes = match &image.data {
            gltf_import::ImageData::Ktx2(bytes) if !bytes.is_empty() => Ok(bytes),
            gltf_import::ImageData::Ktx2(_) => Err("Basis KTX2 data is empty".into()),
            gltf_import::ImageData::Missing(error) => Err(error.to_string()),
            _ => Err("KHR_texture_basisu expects a KTX2 image".into()),
        };
        match bytes {
            Ok(bytes) => {
                let fallback = if allow_fallback {
                    match to_pixels(warnings) {
                        Ok(pixels) => Some(pixels),
                        Err(VkError::GltfImage { image, reason }) => {
                            warnings.push(GltfImageFailure { image, reason });
                            None
                        }
                        Err(error) => return Err(error),
                    }
                } else {
                    None
                };
                TextureSource::BasisKtx2 {
                    image: *images.basis.entry(id).or_insert_with(|| {
                        let image = ImageId(images.images.len());
                        images.images.push(TextureImage::BasisKtx2(bytes.clone()));
                        images.diagnostics.original_indices.insert(image, id.0);
                        image
                    }),
                    fallback,
                    expected_srgb,
                }
            }
            Err(reason) => {
                let failure = GltfImageFailure { image: id.0, reason };
                if !allow_fallback {
                    return Err(failure.into());
                }
                warnings.push(failure);
                TextureSource::Pixels(to_pixels(warnings)?)
            }
        }
    } else {
        TextureSource::Pixels(to_pixels(warnings)?)
    };
    Ok(source)
}

impl SamplerOptions {
    const DEFAULT_ANISO: u8 = 16;

    pub fn from_gltf(texture: &gltf_import::Texture) -> Self {
        use gltf_import::{MagFilter, MinFilter, WrappingMode};
        SamplerOptions {
            mag_filter: match texture.mag_filter {
                MagFilter::Nearest => vk::Filter::NEAREST,
                MagFilter::Linear => vk::Filter::LINEAR,
            },
            min_filter: match texture.min_filter {
                MinFilter::Nearest | MinFilter::NearestMipmapNearest | MinFilter::NearestMipmapLinear => vk::Filter::NEAREST,
                MinFilter::Linear | MinFilter::LinearMipmapNearest | MinFilter::LinearMipmapLinear => vk::Filter::LINEAR,
            },
            mipmap_mode: match texture.min_filter {
                MinFilter::Nearest | MinFilter::Linear | MinFilter::NearestMipmapNearest | MinFilter::LinearMipmapNearest => {
                    vk::SamplerMipmapMode::NEAREST
                }
                MinFilter::NearestMipmapLinear | MinFilter::LinearMipmapLinear => vk::SamplerMipmapMode::LINEAR,
            },
            mipmapping: !matches!(texture.min_filter, MinFilter::Nearest | MinFilter::Linear),
            wrap_u: match texture.wrap_u {
                WrappingMode::Repeat => vk::SamplerAddressMode::REPEAT,
                WrappingMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
                WrappingMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
            },
            wrap_v: match texture.wrap_v {
                WrappingMode::Repeat => vk::SamplerAddressMode::REPEAT,
                WrappingMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
                WrappingMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
            },
            anisotropy: Some(Self::DEFAULT_ANISO),
        }
    }
}

/// Returns the decoded image, whether it is sRGB, and its glTF image index.
fn decoded_gltf_texture<'a>(
    texture: &gltf_import::Texture, gltf: &'a GltfData, warnings: &mut Vec<GltfImageFailure>,
) -> VulkanResult<(&'a std::sync::Arc<gltf_import::DynamicImage>, bool, usize)> {
    let decode = |id: gltf_import::ImageId, webp: bool| {
        let info = gltf.images.get(id.0).ok_or(VkError::invalid_argument(
            "glTF texture decoding",
            "texture",
            "references a missing image",
        ))?;
        let reason = match &info.data {
            gltf_import::ImageData::Decoded(image) if !webp || info.mime_type.as_deref() == Some("image/webp") => {
                return Ok((image, texture.srgb.unwrap_or(info.srgb), id.0));
            }
            gltf_import::ImageData::Missing(error) => error.to_string(),
            gltf_import::ImageData::Uri(uri) => format!("unsupported image URI: {uri}"),
            _ if webp => "EXT_texture_webp expects a WebP image".into(),
            _ => "expected a decoded core glTF image".into(),
        };
        Err(VkError::GltfImage { image: id.0, reason })
    };
    if let Some(id) = texture.webp_image {
        match decode(id, true) {
            Ok(image) => return Ok(image),
            Err(VkError::GltfImage { image, reason })
                if texture.image.is_some() && !gltf.document.extensions_required().any(|name| name == "EXT_texture_webp") =>
            {
                warnings.push(GltfImageFailure { image, reason });
            }
            Err(error) => return Err(error),
        }
    }
    let id = texture.image.ok_or(VkError::GltfTextureMissingImageSource)?;
    decode(id, false)
}

impl Camera {
    pub fn from_gltf(camera: &gltf_import::Camera, node: &gltf_import::Node) -> Self {
        Self::from_gltf_transform(camera, node.transform)
    }

    fn from_gltf_transform(camera: &gltf_import::Camera, transform: glam::Affine3A) -> Self {
        let mut this = Self::default();
        this.set_transform(transform);
        this.projection = camera.projection;
        this
    }
}

impl LightData {
    pub fn from_gltf(light: &gltf_import::Light, node: &gltf_import::Node) -> Self {
        Self::from_gltf_transform(light, node.transform)
    }

    fn from_gltf_transform(light: &gltf_import::Light, transform: glam::Affine3A) -> Self {
        let pos = Vec3::from(transform.translation);
        let direction = transform.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
        let color = Vec3::from(light.color) * light.intensity;
        use gltf_import::LightType;

        match light.type_ {
            LightType::Directional => LightData {
                pos,
                type_: 0.0,
                direction,
                color,
                ..Default::default()
            },
            LightType::Point => LightData {
                pos,
                type_: 1.0,
                direction,
                color,
                ..Default::default()
            },
            LightType::Spot { inner_angle, outer_angle } => LightData::spot(pos, direction, color, inner_angle, outer_angle),
        }
    }
}

impl MaterialData {
    /// Convert a glTF material and local UV selectors to the original packed material layout.
    pub fn from_gltf(material: &gltf_import::Material, uv_sets: TextureUvSets) -> VulkanResult<Self> {
        let packed_uvs = PackedUvSets::from_selectors([
            uv_sets.base_color,
            uv_sets.metallic_roughness,
            uv_sets.normal,
            uv_sets.emissive,
            uv_sets.occlusion,
        ])?;
        let material = convert_material(material, |index, _| TextureId(index));
        Self::from_desc(&material, packed_uvs, uv_sets.transmission, uv_sets.thickness)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MeshRenderData;
    use crate::model;
    use crate::renderer::{DrawRecord, MaterialFactors, MeshBlend, MeshPipelineVariant};
    use crate::scene::upload::resolve_draw;
    use gltf_import::{GltfData, PrimitiveMode, Primitives, TextureInfo};

    fn resolve_gltf_draw(prims: &gltf_import::Primitives, material: &gltf_import::Material) -> VulkanResult<(MeshRenderData, DrawRecord)> {
        let material = convert_material(material, |index, _| TextureId(index));
        resolve_draw(prims, &material)
    }

    #[test]
    fn nomad_vertex_pbr_follows_render_vertex_ranges() {
        let fixture = r#"{
            "asset": {"version": "2.0", "generator": "nomad 11"},
            "buffers": [{"uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/////////////////AvD/AFC+fwD/AAAAH0f/AB9H/wAfR/8AAgAB", "byteLength": 111}],
            "bufferViews": [
                {"buffer": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 36},
                {"buffer": 0, "byteOffset": 72, "byteLength": 12},
                {"buffer": 0, "byteOffset": 84, "byteLength": 12},
                {"buffer": 0, "byteOffset": 96, "byteLength": 12},
                {"buffer": 0, "byteOffset": 108, "byteLength": 3}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4", "normalized": true},
                {"bufferView": 3, "componentType": 5121, "count": 3, "type": "VEC4", "normalized": true},
                {"bufferView": 4, "componentType": 5121, "count": 3, "type": "VEC4", "normalized": true},
                {"bufferView": 5, "componentType": 5121, "count": 3, "type": "SCALAR"}
            ],
            "meshes": [{"primitives": [
                {"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2}, "indices": 5},
                {"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2, "COLOR_1": 3}, "indices": 5},
                {"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2, "COLOR_1": 3}, "indices": 5},
                {"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2, "COLOR_1": 4}, "indices": 5},
                {"attributes": {"POSITION": 0, "COLOR_0": 2, "COLOR_1": 3}, "indices": 5}
            ]}]
        }"#;

        for (generator, vertex_pbr) in [("nomad 11", true), ("Blender", false)] {
            let json = fixture.replace("nomad 11", generator);
            let model = ModelData::try_from(GltfData::from_memory(json.as_bytes()).unwrap()).unwrap();
            model.validate().unwrap();
            let mesh = &model.meshes[0];
            assert_eq!(mesh.primitives[1].vertices, mesh.primitives[2].vertices);
            for (i, primitive) in mesh.primitives.iter().enumerate() {
                let (draw, _) = resolve_draw(primitive, &MaterialDesc::default()).unwrap();
                assert_eq!(draw.pipeline_key().vertex_pbr, vertex_pbr && i != 0);
            }
            if vertex_pbr {
                let paint = [[2, 240], [80, 190], [255, 0]];
                assert_eq!(mesh.primitives[3].vertices, 6..9);
                assert_eq!(mesh.vertex_pbr[..3], [[0; 2]; 3]);
                assert_eq!(mesh.vertex_pbr[3..6], paint);
                assert_eq!(mesh.vertex_pbr[6..9], [[31, 71]; 3]);
                assert_eq!(mesh.vertex_pbr[9..12], [paint[2], paint[0], paint[1]]);
            } else {
                assert!(mesh.vertex_pbr.is_empty());
            }
        }
    }

    #[test]
    fn imports_orthographic_and_perspective_camera_projections() {
        let data = GltfData::from_memory(
            br#"{
                "asset": {"version": "2.0"},
                "scenes": [{"nodes": [0, 1, 2]}],
                "nodes": [{"camera": 0}, {"camera": 1}, {"camera": 2}],
                "cameras": [
                    {"type": "orthographic", "orthographic": {"xmag": 2.0, "ymag": 1.5, "znear": 0.0, "zfar": 16.0}},
                    {"type": "perspective", "perspective": {"aspectRatio": 1.0, "yfov": 0.7, "znear": 0.5, "zfar": 12.0}},
                    {"type": "perspective", "perspective": {"yfov": 0.7, "znear": 0.5}}
                ]
            }"#,
        )
        .unwrap();
        let cameras: Vec<_> = data.scenes[0]
            .nodes(&data)
            .map(|node| Camera::from_gltf(&data[node.camera.unwrap()], node))
            .collect();

        assert_eq!(
            cameras[0].projection,
            crate::CameraProjection::Orthographic {
                half_width: 2.0,
                half_height: 1.5,
                near: 0.0,
                far: 16.0
            }
        );
        assert_eq!(
            cameras[1].projection,
            crate::CameraProjection::Perspective {
                fov: 0.7,
                aspect_ratio: Some(1.0),
                near: 0.5,
                far: Some(12.0)
            }
        );
        assert_eq!(cameras[1].get_projection(2.0, true), cameras[1].get_projection(1.0, true));
        assert_eq!(
            cameras[2].projection,
            crate::CameraProjection::Perspective {
                fov: 0.7,
                aspect_ratio: None,
                near: 0.5,
                far: None
            }
        );
        assert_ne!(cameras[2].get_projection(2.0, true), cameras[2].get_projection(1.0, true));
    }

    #[test]
    fn imports_punctual_lights_on_a_common_intensity_scale() {
        let data = GltfData::from_memory(
            br#"{
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_lights_punctual"],
                "extensions": {"KHR_lights_punctual": {"lights": [
                    {"type": "directional", "color": [1.0, 0.5, 0.25], "intensity": 2.0},
                    {"type": "point", "color": [1.0, 0.5, 0.25], "intensity": 2.0},
                    {"type": "spot", "color": [1.0, 0.5, 0.25], "intensity": 2.0, "spot": {}}
                ]}},
                "scenes": [{"nodes": [0, 1, 2]}],
                "nodes": [
                    {"extensions": {"KHR_lights_punctual": {"light": 0}}},
                    {"extensions": {"KHR_lights_punctual": {"light": 1}}},
                    {"extensions": {"KHR_lights_punctual": {"light": 2}}}
                ]
            }"#,
        )
        .unwrap();
        let model = ModelData::from_gltf(&data).unwrap();
        let [directional, point, spot] = model.scenes[0].lights.as_slice() else {
            panic!("expected three imported lights");
        };
        assert!(directional.is_directional() && point.is_point() && spot.is_spot());
        for light in [directional, point, spot] {
            assert_eq!(light.color, Vec3::new(2.0, 1.0, 0.5));
        }
    }

    #[test]
    fn packs_core_and_extension_uv_selectors_in_shader_order() {
        let sets = TextureUvSets {
            base_color: 12,
            metallic_roughness: 23,
            normal: 34,
            emissive: 45,
            occlusion: 63,
            transmission: 63,
            thickness: 12,
            ..Default::default()
        };
        let material = MaterialData::from_gltf(&Material::DEFAULT, sets).unwrap();
        assert_eq!(bytemuck::cast::<_, u32>(material.uv_sets), 0x3FB6_25CC);
        assert_eq!(material.extension_uv_sets.transmission(), 63);
        assert_eq!(material.extension_uv_sets.thickness(), 12);
        assert_eq!(bytemuck::cast::<_, u32>(material.extension_uv_sets), (12 << 6) | 63);
        let out_of_range = TextureUvSets { normal: 64, ..sets };
        assert!(MaterialData::from_gltf(&Material::DEFAULT, out_of_range).is_err());
        assert!(MaterialData::from_gltf(&Material::DEFAULT, TextureUvSets { transmission: 64, ..sets }).is_err());
        assert!(MaterialData::from_gltf(&Material::DEFAULT, TextureUvSets { thickness: 64, ..sets }).is_err());
    }

    #[test]
    fn imports_required_ior_and_preserves_defaults_and_legacy_mode() {
        let document = GltfData::from_memory(
            br#"{
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_materials_ior"],
                "extensionsRequired": ["KHR_materials_ior"],
                "materials": [
                    {},
                    {"extensions": {"KHR_materials_ior": {}}},
                    {"extensions": {"KHR_materials_ior": {"ior": 0.0}}},
                    {"extensions": {"KHR_materials_ior": {"ior": 1.0}}},
                    {"extensions": {"KHR_materials_ior": {"ior": 1.33}}},
                    {"extensions": {"KHR_materials_ior": {"ior": 2.42}}}
                ]
            }"#,
        )
        .unwrap();
        let model = ModelData::from_gltf(&document).unwrap();
        let expected = [1.5, 1.5, 0.0, 1.0, 1.33, 2.42];
        assert_eq!(document.materials.len(), expected.len());
        assert_eq!(model.materials.len(), expected.len());
        for ((imported, material), ior) in document.materials.iter().zip(&model.materials).zip(expected) {
            assert_eq!(imported.ior, ior);
            assert_eq!(material.ior, ior);
            let data = MaterialFactors::from(material);
            assert_eq!(data.ior, ior);
        }
        assert_eq!(MaterialData::default().ior, 1.5);
    }

    #[test]
    fn imports_required_emissive_strength_and_applies_it_at_packing() {
        let document = GltfData::from_memory(
            br#"{
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_materials_emissive_strength"],
                "extensionsRequired": ["KHR_materials_emissive_strength"],
                "materials": [
                    {"emissiveFactor": [0.25, 0.5, 0.75]},
                    {"emissiveFactor": [0.25, 0.5, 0.75], "extensions": {"KHR_materials_emissive_strength": {}}},
                    {"emissiveFactor": [0.25, 0.5, 0.75], "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 0}}},
                    {"emissiveFactor": [0.25, 0.5, 0.75], "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 4}}}
                ]
            }"#,
        )
        .unwrap();
        let model = ModelData::from_gltf(&document).unwrap();
        let authored = Vec3::new(0.25, 0.5, 0.75);
        let expected = [(1.0, authored), (1.0, authored), (0.0, Vec3::ZERO), (4.0, Vec3::new(1.0, 2.0, 3.0))];
        assert_eq!(document.materials.len(), expected.len());
        assert_eq!(model.materials.len(), expected.len());
        for ((imported, material), (strength, packed)) in document.materials.iter().zip(&model.materials).zip(expected) {
            assert_eq!(imported.emissive, authored.to_array());
            assert_eq!(imported.emissive_strength, strength);
            assert_eq!(material.emissive, authored);
            assert_eq!(material.emissive_strength, strength);
            assert_eq!(MaterialFactors::from(material).emissive, packed);
            assert_eq!(
                MaterialData::from_gltf(imported, TextureUvSets::default()).unwrap().emissive,
                packed
            );
        }

        let native = MaterialDesc {
            emissive: authored,
            ..MaterialDesc::default()
        };
        assert_eq!(MaterialFactors::from(&native).emissive, authored);
    }

    #[test]
    fn imports_transmission_and_volume_textures_and_preserves_coverage() {
        let document = GltfData::from_memory(
            br#"{
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_materials_transmission", "KHR_materials_volume", "KHR_texture_transform"],
                "extensionsRequired": ["KHR_materials_transmission", "KHR_materials_volume", "KHR_texture_transform"],
                "buffers": [{"uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAD8AAIA+", "byteLength": 36}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": 12},
                    {"buffer": 0, "byteOffset": 12, "byteLength": 8},
                    {"buffer": 0, "byteOffset": 20, "byteLength": 8},
                    {"buffer": 0, "byteOffset": 28, "byteLength": 8}
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 1, "type": "VEC3", "min": [0,0,0], "max": [0,0,0]},
                    {"bufferView": 1, "componentType": 5126, "count": 1, "type": "VEC2"},
                    {"bufferView": 2, "componentType": 5126, "count": 1, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5126, "count": 1, "type": "VEC2"}
                ],
                "images": [{"uri": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOQcZ4GAAF0APb9fABpAAAAAElFTkSuQmCC"}],
                "textures": [{"source": 0}],
                "materials": [{
                    "alphaMode": "MASK",
                    "alphaCutoff": 0.25,
                    "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 0, "texCoord": 1}},
                    "extensions": {
                        "KHR_materials_transmission": {
                            "transmissionFactor": 0.75,
                            "transmissionTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"texCoord": 2, "offset": [0.25, 0.5]}}}
                        },
                        "KHR_materials_volume": {
                            "thicknessFactor": 0.5,
                            "thicknessTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"texCoord": 2, "scale": [2, 3]}}},
                            "attenuationDistance": 2.0,
                            "attenuationColor": [1.0, 0.5, 0.25]
                        }
                    }
                }, {"extensions": {"KHR_materials_transmission": {}}}],
                "meshes": [{"primitives": [{
                    "mode": 0,
                    "attributes": {"POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 2, "TEXCOORD_2": 3},
                    "material": 0
                }]}]
            }"#,
        )
        .unwrap();
        let model = ModelData::from_owned_gltf_with_image_policy(document, GltfImagePolicy::Strict).unwrap();
        assert_eq!(model.validate(), Ok(()));
        let mesh = &model.meshes[0];
        let primitive = &mesh.primitives[0];
        let material = &model.materials[0];
        assert_eq!(material.transmission_factor, 0.75);
        assert_eq!(material.alpha_mode, MeshAlphaMode::Mask);
        let texture = material.transmission_texture.unwrap();
        assert_eq!(texture.texture, material.metallic_roughness_texture.unwrap().texture);
        assert_ne!(texture.texture, material.base_color_texture.unwrap().texture);
        assert_eq!(texture.transform.translation, glam::Vec2::new(0.25, 0.5));
        let thickness = material.thickness_texture.unwrap();
        assert_eq!(thickness.texture, texture.texture);
        assert_eq!(thickness.transform.transform_point2(glam::Vec2::ONE), glam::Vec2::new(2.0, 3.0));
        assert_eq!(mesh.extra_uvs, [[0.5, 0.25]]);
        assert_eq!(model.materials[1].transmission_factor, 0.0);
        assert_eq!(model.materials[1].thickness_factor, 0.0);
        assert_eq!(model.materials[1].attenuation_distance, f32::INFINITY);
        assert_eq!(model.materials[1].attenuation_color, Vec3::ONE);

        let mut material = material.clone();
        material.double_sided = true;
        for mode in [MeshAlphaMode::Opaque, MeshAlphaMode::Mask, MeshAlphaMode::Blend] {
            material.alpha_mode = mode;
            for factor in [0.75, 0.0] {
                material.transmission_factor = factor;
                let (draw, record) = resolve_draw(primitive, &material).unwrap();
                assert_eq!(
                    draw.pipeline_key(),
                    MeshPipelineVariant {
                        topology: vk::PrimitiveTopology::POINT_LIST,
                        shading: MeshShading::Unlit,
                        alpha_mode: mode,
                        blend: if mode == MeshAlphaMode::Blend {
                            MeshBlend::Scene
                        } else {
                            MeshBlend::Disabled
                        },
                        vertex_pbr: false
                    }
                );
                let factors = MaterialFactors::from(&material);
                assert_eq!(factors.transmission_factor, factor);
                assert_eq!(record.extension_uv_sets.transmission(), 2);
                assert_eq!(record.extension_uv_sets.thickness(), 2);
                assert_eq!(factors.thickness_factor, 0.5);
                assert_eq!(factors.volume_attenuation.to_array(), [1.0, 0.5, 0.25, 2.0]);
                assert_eq!(draw.cull_mode, vk::CullModeFlags::BACK);
                assert_eq!(factors.alpha_cutoff, 0.25);
            }
        }
    }

    #[test]
    fn gltf_culling_and_alpha_cutoff_do_not_change_pipeline_selection() {
        let document = GltfData::from_memory(
            br#"{
                "asset": { "version": "2.0" },
                "materials": [
                    {},
                    { "alphaMode": "MASK" },
                    { "alphaMode": "MASK", "alphaCutoff": 0.25 },
                    { "alphaMode": "BLEND" },
                    { "doubleSided": true },
                    { "alphaMode": "MASK", "doubleSided": true },
                    { "alphaMode": "BLEND", "doubleSided": true }
                ]
            }"#,
        )
        .unwrap();
        let primitive = Primitives {
            indices: 0..3,
            vertices: 0..3,
            topology: PrimitiveMode::Triangles,
            has_normals: true,
            has_tangents: true,
            ..Default::default()
        };
        let expected = [
            (MeshAlphaMode::Opaque, 0.5, vk::CullModeFlags::BACK),
            (MeshAlphaMode::Mask, 0.5, vk::CullModeFlags::BACK),
            (MeshAlphaMode::Mask, 0.25, vk::CullModeFlags::BACK),
            (MeshAlphaMode::Blend, 0.5, vk::CullModeFlags::BACK),
            (MeshAlphaMode::Opaque, 0.5, vk::CullModeFlags::NONE),
            (MeshAlphaMode::Mask, 0.5, vk::CullModeFlags::NONE),
            (MeshAlphaMode::Blend, 0.5, vk::CullModeFlags::NONE),
        ];
        for (material, (mode, cutoff, cull_mode)) in document.materials.iter().zip(expected) {
            for (unlit, shading) in [(false, MeshShading::Pbr), (true, MeshShading::Unlit)] {
                let material = Material { unlit, ..material.clone() };
                let (draw, _) = resolve_gltf_draw(&primitive, &material).unwrap();
                let factors = MaterialFactors::from(&convert_material(&material, |index, _| TextureId(index)));
                assert_eq!(
                    draw.pipeline_key(),
                    MeshPipelineVariant {
                        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                        shading,
                        alpha_mode: mode,
                        blend: if mode == MeshAlphaMode::Blend {
                            MeshBlend::Scene
                        } else {
                            MeshBlend::Disabled
                        },
                        vertex_pbr: false
                    }
                );
                assert_eq!(factors.alpha_cutoff, cutoff);
                assert_eq!(draw.cull_mode, cull_mode);
            }
        }
    }

    #[test]
    fn point_and_line_shading_depends_on_authored_attributes_per_draw() {
        let material = Material {
            normal_tex: Some(TextureInfo::new(0, 1)),
            ..Material::DEFAULT
        };
        for (mode, topology) in [
            (PrimitiveMode::Points, vk::PrimitiveTopology::POINT_LIST),
            (PrimitiveMode::Lines, vk::PrimitiveTopology::LINE_LIST),
        ] {
            for (normal, tangent, shading, normal_map) in [
                (false, false, MeshShading::Unlit, false),
                (false, true, MeshShading::Unlit, false),
                (true, false, MeshShading::Pbr, false),
                (true, true, MeshShading::Pbr, true),
            ] {
                let primitive = Primitives {
                    indices: 0..2,
                    vertices: 0..2,
                    topology: mode,
                    has_normals: normal,
                    has_tangents: tangent,
                    uvs: TextureUvSets {
                        normal: 1,
                        ..TextureUvSets::default()
                    },
                    ..Default::default()
                };
                let (draw, record) = resolve_gltf_draw(&primitive, &material).unwrap();
                assert_eq!(
                    draw.pipeline_key(),
                    MeshPipelineVariant {
                        topology,
                        shading,
                        alpha_mode: MeshAlphaMode::Opaque,
                        blend: MeshBlend::Disabled,
                        vertex_pbr: false
                    }
                );
                assert_eq!(record.uv_sets.normal(), 1);
                assert_eq!(record.shading_flags.disable_normal_map(), !normal_map);
            }
        }
    }

    #[test]
    fn required_unlit_material_uses_base_color_only_for_every_topology() {
        let document = GltfData::from_memory(
            br#"{
                "asset": { "version": "2.0" },
                "extensionsUsed": ["KHR_materials_unlit", "KHR_materials_emissive_strength"],
                "extensionsRequired": ["KHR_materials_unlit"],
                "materials": [{
                    "extensions": {
                        "KHR_materials_unlit": {},
                        "KHR_materials_emissive_strength": {"emissiveStrength": 4}
                    },
                    "emissiveFactor": [1, 0, 0]
                }]
            }"#,
        )
        .unwrap();
        let material = &document.materials[0];
        assert!(material.unlit);
        assert_eq!(material.emissive_strength, 1.0);

        for (mode, topology) in [
            (PrimitiveMode::Points, vk::PrimitiveTopology::POINT_LIST),
            (PrimitiveMode::Lines, vk::PrimitiveTopology::LINE_LIST),
            (PrimitiveMode::Triangles, vk::PrimitiveTopology::TRIANGLE_LIST),
        ] {
            let primitive = Primitives {
                indices: 0..3,
                vertices: 0..3,
                topology: mode,
                has_normals: true,
                has_tangents: true,
                ..Default::default()
            };
            let (draw, record) = resolve_gltf_draw(&primitive, material).unwrap();
            assert_eq!(
                draw.pipeline_key(),
                MeshPipelineVariant {
                    topology,
                    shading: MeshShading::Unlit,
                    alpha_mode: MeshAlphaMode::Opaque,
                    blend: MeshBlend::Disabled,
                    vertex_pbr: false
                }
            );
            assert!(record.shading_flags.disable_normal_map());
            assert!(record.shading_flags.unlit_base_color_only());
        }
    }

    #[test]
    fn unlit_draws_preserve_extra_uv_selectors_and_buffer_offsets() {
        for (mode, unlit) in [(PrimitiveMode::Triangles, true), (PrimitiveMode::Lines, false)] {
            let primitive = Primitives {
                indices: 6..12,
                vertices: 7..11,
                topology: mode,
                has_normals: mode == PrimitiveMode::Triangles,
                has_tangents: mode == PrimitiveMode::Triangles,
                uvs: TextureUvSets {
                    base_color: 2,
                    emissive: 3,
                    extra_offset: 11,
                    extra_count: 2,
                    ..TextureUvSets::default()
                },
                ..Default::default()
            };
            let material = Material {
                unlit,
                ..Material::DEFAULT
            };
            let (draw, record) = resolve_gltf_draw(&primitive, &material).unwrap();
            assert_eq!(draw.shading, MeshShading::Unlit);
            assert_eq!(record.uv_sets.base_color(), 2);
            assert_eq!(record.uv_sets.emissive(), 3);
            assert_eq!(record.extra_uv_offset, 11);
            assert_eq!(record.extra_uv_count, 2);
            assert_eq!(record.extra_uv_base_vertex, draw.vertex_offset);
            assert_eq!(record.shading_flags.unlit_base_color_only(), unlit);
        }
    }

    #[test]
    fn resolves_required_and_optional_webp_with_core_fallback() {
        // A 2x1 lossless WebP and a 1x1 PNG, distinguishable by width after decoding.
        let webp = "UklGRh4AAABXRUJQVlA4TBEAAAAvAQAAAAdQuiKVuf+BiOh/AAA=";
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOQcZ4GAAF0APb9fABpAAAAAElFTkSuQmCC";
        for (required, alternate, expected_width) in [
            (true, webp, Some(2)),
            (false, webp, Some(2)),
            (false, "AA==", Some(1)),
            (true, "AA==", None),
        ] {
            let (required, core) = if required {
                (r#""extensionsRequired": ["EXT_texture_webp"],"#, "")
            } else {
                ("", r#""source": 1,"#)
            };
            let model = format!(
                r#"{{
                    "asset": {{"version": "2.0"}},
                    "extensionsUsed": ["EXT_texture_webp"],
                    {required}
                    "images": [
                        {{"uri": "data:application/octet-stream;base64,{alternate}"}},
                        {{"uri": "data:image/png;base64,{png}"}}
                    ],
                    "textures": [{{{core} "extensions": {{"EXT_texture_webp": {{"source": 0}}}}}}],
                    "materials": [{{"pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}}}}]
                }}"#
            );
            let gltf = GltfData::from_memory(model.as_bytes()).unwrap();
            let resolved = ModelData::from_owned_gltf_with_image_policy(gltf, GltfImagePolicy::Strict);
            match expected_width {
                Some(width) => {
                    let model = resolved.unwrap();
                    assert_eq!(model.gltf_image_policy, GltfImagePolicy::Strict);
                    let TextureSource::Pixels(image) = model.textures[0].source else {
                        panic!("expected a pixel image");
                    };
                    let TextureImage::Pixels(pixels) = &model.images[image.0] else {
                        panic!("expected decoded pixels");
                    };
                    assert_eq!(pixels.size[0], width);
                    assert!(crate::FormatInfo::is_srgb(pixels.format));
                    assert_eq!(model.validate(), Ok(()));
                }
                None => assert!(matches!(resolved, Err(VkError::GltfImage { image: 0, .. }))),
            }
        }
    }

    #[test]
    fn converts_gltf_mesh_instances_and_reuses_owned_geometry_buffers() {
        let gltf = GltfData::from_memory(
            br#"{
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 36, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}],
            "bufferViews": [{"buffer": 0, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [0.9, 1, 0]}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "nodes": [{"mesh": 0, "translation": [1, 0, 0]}, {"translation": [3, 0, 0], "children": [0]}, {"mesh": 0}],
            "scenes": [{"nodes": [1, 2]}, {"nodes": [2]}],
            "scene": 1
        }"#,
        )
        .unwrap();
        let mut gltf = gltf;
        let vertices = gltf.meshes[0].vertices.as_ptr();
        let primitives = gltf.meshes[0].primitives.as_ptr();
        assert_eq!(gltf.meshes[0].primitives[0].bounds.unwrap().max, Vec3::new(1.0, 1.0, 0.0));
        let range = gltf.meshes[0].primitives[0].vertices.clone();
        gltf.meshes[0].primitives[0].vertices.end = u32::MAX;
        assert!(ModelData::from_gltf(&gltf).is_err());
        gltf.meshes[0].primitives[0].vertices = range;
        let borrowed = ModelData::from_gltf(&gltf).unwrap();
        let owned = ModelData::try_from(gltf).unwrap();
        assert_eq!(owned.meshes[0].vertices.as_ptr(), vertices);
        assert_eq!(owned.meshes[0].primitives.as_ptr(), primitives);
        for model in [borrowed, owned] {
            assert_eq!(model.validate(), Ok(()));
            assert_eq!(model.default_scene, Some(1));
            let first = &model.scenes[0].instances;
            assert_eq!(first.len(), 2);
            assert!(first.iter().all(|instance| instance.mesh == model::MeshId(0)));
            assert_eq!(first[1].transform.transform_point3(Vec3::ZERO), Vec3::new(4.0, 0.0, 0.0));
            assert_eq!(model.scenes[1].instances.len(), 1);
            let primitive = &model.meshes[0].primitives[0];
            assert!(primitive.has_normals && primitive.has_tangents);
            assert_eq!(primitive.bounds.unwrap().max, Vec3::new(1.0, 1.0, 0.0));
        }
    }

    #[test]
    fn splits_mixed_use_texture_and_preserves_linear_alpha() {
        let mut gltf = GltfData::from_memory(
            br#"{
            "asset":{"version":"2.0"},
            "images":[{"uri":"data:application/octet-stream;base64,AA=="}],
            "textures":[{"source":0},{"source":0}],
            "materials":[{
                "pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":0}},
                "emissiveTexture":{"index":1}
            }]
        }"#,
        )
        .unwrap();
        gltf.images[0].data = gltf_import::ImageData::Decoded(
            image::DynamicImage::ImageLumaA8(image::GrayAlphaImage::from_pixel(1, 1, image::LumaA([64, 128]))).into(),
        );
        let gltf_import::ImageData::Decoded(decoded) = &gltf.images[0].data else {
            unreachable!()
        };
        let original = decoded.as_bytes().as_ptr();
        let model = ModelData::try_from(gltf).unwrap();
        assert_eq!(model.validate(), Ok(()));
        let material = &model.materials[0];
        assert_eq!(material.base_color_texture.unwrap().texture, TextureId(0));
        assert_eq!(material.metallic_roughness_texture.unwrap().texture, TextureId(2));
        for (texture, format, bytes) in [
            (&model.textures[0], vk::Format::R8G8B8A8_SRGB, &[64, 64, 64, 128][..]),
            (&model.textures[2], vk::Format::R8G8_UNORM, &[64, 128][..]),
        ] {
            let TextureSource::Pixels(image) = texture.source else {
                panic!("expected a pixel image");
            };
            assert_eq!(model.gltf_image_diagnostics.original_indices.get(&image), Some(&0));
            let TextureImage::Pixels(pixels) = &model.images[image.0] else {
                panic!("expected decoded pixels");
            };
            assert_eq!(pixels.format, format);
            assert_eq!(pixels.bytes, bytes);
            if format == vk::Format::R8G8_UNORM {
                assert_eq!(pixels.bytes.as_ptr(), original);
            }
        }
        let [base_color, emissive] = [&model.textures[0], &model.textures[1]].map(|texture| match texture.source {
            TextureSource::Pixels(image) => image,
            _ => panic!("expected decoded pixels"),
        });
        assert_eq!(base_color, emissive);
        assert_eq!(model.images.len(), 2);
    }

    #[test]
    fn retains_basis_bytes_and_only_allows_fallback_for_optional_extension() {
        for required in [false, true] {
            let required_extension = if required {
                r#""extensionsRequired":["KHR_texture_basisu"],"#
            } else {
                ""
            };
            let document = format!(
                r#"{{
                "asset":{{"version":"2.0"}},
                "extensionsUsed":["KHR_texture_basisu"],{required_extension}
                "images":[{{"uri":"data:application/octet-stream;base64,AA=="}},{{"uri":"data:application/octet-stream;base64,AA=="}}],
                "textures":[{{"source":1,"extensions":{{"KHR_texture_basisu":{{"source":0}}}}}}],
                "materials":[{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}}}}]
            }}"#
            );
            let mut gltf = GltfData::from_memory(document.as_bytes()).unwrap();
            gltf.images[0].data = gltf_import::ImageData::Ktx2(vec![1, 2, 3]);
            gltf.images[1].data = gltf_import::ImageData::Decoded(image::DynamicImage::new_rgba8(1, 1).into());
            let model = ModelData::from_owned_gltf_with_image_policy(gltf, GltfImagePolicy::Strict).unwrap();
            let TextureSource::BasisKtx2 {
                image,
                fallback,
                expected_srgb,
            } = &model.textures[0].source
            else {
                panic!("expected a Basis source");
            };
            let TextureImage::BasisKtx2(bytes) = &model.images[image.0] else {
                panic!("expected a Basis payload");
            };
            assert_eq!(bytes, &[1, 2, 3]);
            assert_eq!(*expected_srgb, Some(true));
            assert_eq!(fallback.is_some(), !required);
            if let Some(fallback) = fallback {
                assert!(matches!(model.images[fallback.0], TextureImage::Pixels(_)));
            }
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires data/model.glb"]
fn profile_gltf_preparation() {
    let data = GltfData::from_file(Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/model.glb")).unwrap();
    for _ in 0..11 {
        let start = Instant::now();
        let model = convert_materials_and_textures(&data, GltfImagePolicy::default()).unwrap();
        let elapsed = start.elapsed();
        let mut total = 0;
        for (id, &source) in &model.gltf_image_diagnostics.original_indices {
            if let TextureImage::Pixels(pixels) = &model.images[id.0] {
                let gltf_import::ImageData::Decoded(image) = &data.images[source].data else {
                    panic!()
                };
                let expected = decoded_pixels(image, matches!(pixels.format, vk::Format::R8G8B8_SRGB | vk::Format::R8G8B8A8_SRGB));
                assert_eq!(pixels.format, expected.format);
                assert_eq!(pixels.size, expected.size);
                assert_eq!(&pixels.bytes[..], &expected.bytes[..]);
                assert_eq!(pixels.bytes.as_ptr(), image.as_bytes().as_ptr());
                total += pixels.bytes.len();
            }
        }
        println!("{} images, {total} bytes, {elapsed:?}", model.images.len());
    }
}

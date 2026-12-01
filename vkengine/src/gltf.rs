//! Import and upload glTF models for the engine's mesh renderer.

mod basis_texture;

use self::basis_texture::BasisTexture;
use crate::create::{CreateFromInfo, VkOwned};
use crate::device::VkBuffer;
use crate::renderer::MaterialUvTransforms;
use crate::{
    Camera, DrawPayload, LightData, MaterialData, MeshRenderData, MeshRenderer, MeshShading, SamplerOptions, Texture, VkError,
    VulkanEngine, VulkanResult,
};
use ash::vk;
use glam::{Affine3A, Vec3};
use gltf_import::{GltfData, Indices, Material, MeshData, PrimitiveMode, Vertex};
use std::path::Path;
use std::sync::Arc;

pub use gltf_import as import;

/// Renderable scenes and the document's optional default scene index.
pub struct GltfModel {
    pub scenes: Vec<GltfScene>,
    pub default_scene: Option<usize>,
}

impl GltfModel {
    /// Load a `.gltf` or `.glb` file, resolving external assets relative to it.
    pub fn from_file(engine: &VulkanEngine, path: impl AsRef<Path>) -> VulkanResult<Self> {
        Self::from_gltf(engine, &GltfData::from_file(path)?)
    }

    /// Load a self-contained glTF document or GLB from memory.
    pub fn from_memory(engine: &VulkanEngine, bytes: &[u8]) -> VulkanResult<Self> {
        Self::from_gltf(engine, &GltfData::from_memory(bytes)?)
    }

    /// Upload an already imported document using this engine's device and sampler cache.
    pub fn from_gltf(engine: &VulkanEngine, gltf: &GltfData) -> VulkanResult<Self> {
        let resources = Arc::new(engine.create_resources_for_model(gltf)?);
        let mut scenes = Vec::with_capacity(gltf.scenes.len());
        for scene in &gltf.scenes {
            let mut loaded = GltfScene {
                name: scene.name.clone(),
                meshes: Vec::new(),
                cameras: Vec::new(),
                lights: Vec::new(),
            };
            for node in scene.nodes(gltf) {
                if let Some(id) = node.mesh {
                    let mesh = &gltf[id];
                    let primitives: Vec<_> = mesh
                        .primitives
                        .iter()
                        .map(|primitive| {
                            let material = primitive.material.map(|id| &gltf[id]).unwrap_or(&Material::DEFAULT);
                            let descriptor = resources.material_desc[primitive.material.map_or(0, |id| id.0 + 1)];
                            MeshRenderData::from_gltf(primitive, material, descriptor)
                        })
                        .collect();
                    let renderer = MeshRenderer::from_gltf(engine, mesh, node.transform, &primitives)?;
                    loaded.meshes.push(GltfMesh {
                        renderer,
                        primitives,
                        _resources: resources.clone(),
                        name: mesh.name.clone().unwrap_or_else(|| format!("Node {}", node.id.0)),
                        enabled: true,
                    });
                }
                if let Some(id) = node.camera {
                    loaded.cameras.push(Camera::from_gltf(&gltf[id], node));
                }
                if let Some(id) = node.light {
                    loaded.lights.push(LightData::from_gltf(&gltf[id], node));
                }
            }
            scenes.push(loaded);
        }
        Ok(Self {
            scenes,
            default_scene: gltf.document.default_scene().map(|scene| scene.index()),
        })
    }
}

pub struct GltfScene {
    pub name: Option<String>,
    pub meshes: Vec<GltfMesh>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<LightData>,
}

/// A mesh instance that keeps its material descriptors and textures alive.
pub struct GltfMesh {
    pub renderer: MeshRenderer<Vertex>,
    primitives: Vec<MeshRenderData>,
    _resources: Arc<ModelResources>,
    pub name: String,
    /// Visibility flag for callers to check when scheduling draws.
    pub enabled: bool,
}

impl GltfMesh {
    pub fn render(&mut self, engine: &VulkanEngine, irrmap: &Texture, prefmap: &Texture, brdf_lut: &Texture) -> VulkanResult<DrawPayload> {
        self.renderer.render(engine, &self.primitives, irrmap, prefmap, brdf_lut)
    }
}

impl MeshRenderer<Vertex> {
    /// Upload a glTF mesh and create the pipelines required by its resolved draws.
    pub fn from_gltf(engine: &VulkanEngine, mesh: &MeshData, transform: Affine3A, draws: &[MeshRenderData]) -> VulkanResult<Self> {
        let pipeline_keys = draws.iter().map(MeshRenderData::pipeline_key);
        match &mesh.indices {
            Indices::U16(indices) => Self::new_with_pipelines(engine, &mesh.vertices, indices, transform, pipeline_keys),
            Indices::U32(indices) => Self::new_with_pipelines(engine, &mesh.vertices, indices, transform, pipeline_keys),
        }
    }
}

impl VulkanEngine {
    pub fn create_gltf_texture(&self, tex_data: &gltf_import::Texture, gltf: &gltf_import::GltfData) -> VulkanResult<Texture> {
        let sampler = self.get_sampler(SamplerOptions::from_gltf(tex_data))?;
        if let Some(id) = tex_data.basis_image {
            let basis = BasisTexture::read(&gltf[id].data, tex_data.srgb).and_then(|texture| {
                let (target, format) = texture.target(&self.device)?;
                let levels = texture.transcode(target)?;
                Ok((texture.size, format, levels, texture.swizzle(target)))
            });
            match basis {
                Ok((size, format, levels, swizzle)) => {
                    let levels: Vec<_> = levels.iter().map(Vec::as_slice).collect();
                    return Texture::from_mip_levels_with_swizzle(&self.device, size, format, &levels, sampler, swizzle);
                }
                Err(reason) => {
                    let error = VkError::GltfImage { image: id.0, reason };
                    if (tex_data.image.is_none() && tex_data.webp_image.is_none())
                        || gltf.document.extensions_required().any(|name| name == "KHR_texture_basisu")
                    {
                        return Err(error);
                    }
                    eprintln!("{error}. Trying another glTF image source.");
                }
            }
        }

        let (image, srgb) = decoded_gltf_texture(tex_data, gltf)?;
        Texture::from_dynamicimage(&self.device, image, srgb, true, sampler)
    }

    pub fn create_resources_for_model(&self, gltf: &gltf_import::GltfData) -> VulkanResult<ModelResources> {
        let textures = gltf
            .textures
            .iter()
            .map(|tex| self.create_gltf_texture(tex, gltf))
            .collect::<Result<Vec<_>, _>>()?;

        let count = gltf.materials.len() as u32 + 1;
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: count * 5,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: count,
            },
        ];
        let desc_pool = vk::DescriptorPoolCreateInfo::default()
            .max_sets(count)
            .pool_sizes(&pool_sizes)
            .create_owned(&self.device)?;
        self.device.debug(|d| d.set_object_name(*desc_pool, "glTF materials pool"));
        let material_desc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(*desc_pool)
            .set_layouts(&vec![self.pbr_desc_layout(); count as usize])
            .create(&self.device)?;

        let transform_size = size_of::<MaterialUvTransforms>() as vk::DeviceSize;
        let stride = transform_size.next_multiple_of(self.device.dev_info.min_uniform_buffer_offset_alignment);
        let mut uv_transforms = self
            .device
            .allocate_cpu_buffer(stride * u64::from(count), vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        {
            let mut mapped = uv_transforms.map()?;
            for (index, material) in std::iter::once(&gltf_import::Material::DEFAULT).chain(&gltf.materials).enumerate() {
                let transforms = MaterialUvTransforms::from_gltf(material);
                mapped.write_bytes(bytemuck::bytes_of(&transforms), index * stride as usize);
            }
        }
        for (index, (material, &descriptor)) in std::iter::once(&gltf_import::Material::DEFAULT)
            .chain(&gltf.materials)
            .zip(&material_desc)
            .enumerate()
        {
            let images = [
                material.color_tex,
                material.metallic_roughness_tex,
                material.normal_tex,
                material.emissive_tex,
                material.occlusion_tex,
            ]
            .map(|texture| texture.map(|tex| &textures[tex.id].info));
            let transform_info = vk::DescriptorBufferInfo {
                buffer: uv_transforms.handle,
                offset: index as u64 * stride,
                range: transform_size,
            };
            self.write_pbr_descriptors(descriptor, images, &transform_info);
            self.device.debug(|d| {
                d.set_object_name(
                    descriptor,
                    &format!(
                        "Descriptor material {}",
                        material.name.as_deref().unwrap_or(if index == 0 { "default" } else { "" })
                    ),
                )
            });
        }
        Ok(ModelResources {
            textures,
            desc_pool,
            _uv_transforms: uv_transforms,
            material_desc,
        })
    }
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

pub struct ModelResources {
    desc_pool: VkOwned<vk::DescriptorPool>,
    _uv_transforms: VkBuffer,
    pub textures: Vec<Texture>,
    pub material_desc: Vec<vk::DescriptorSet>,
}

impl ModelResources {
    pub fn desc_pool(&self) -> vk::DescriptorPool {
        *self.desc_pool
    }
}

fn decoded_gltf_texture<'a>(
    texture: &gltf_import::Texture, gltf: &'a gltf_import::GltfData,
) -> VulkanResult<(&'a gltf_import::DynamicImage, bool)> {
    let decode = |id: gltf_import::ImageId, webp: bool| {
        let info = &gltf[id];
        let reason = match &info.data {
            gltf_import::ImageData::Decoded(image) if !webp || info.mime_type.as_deref() == Some("image/webp") => {
                return Ok((image, texture.srgb.unwrap_or(info.srgb)));
            }
            gltf_import::ImageData::Missing(error) => error.to_string(),
            _ if webp => "EXT_texture_webp expects a WebP image".into(),
            _ => "expected a decoded core glTF image".into(),
        };
        Err(VkError::GltfImage { image: id.0, reason })
    };
    if let Some(id) = texture.webp_image {
        match decode(id, true) {
            Ok(image) => return Ok(image),
            Err(error) if texture.image.is_some() && !gltf.document.extensions_required().any(|name| name == "EXT_texture_webp") => {
                eprintln!("{error}. Using the core glTF texture.");
            }
            Err(error) => return Err(error),
        }
    }
    let id = texture.image.ok_or(VkError::EngineError("missing glTF texture image source"))?;
    decode(id, false)
}

impl Camera {
    pub fn from_gltf(camera: &gltf_import::Camera, node: &gltf_import::Node) -> Self {
        let mut this = Self::default();
        this.set_transform(node.transform);
        if let gltf_import::Projection::Perspective { yfov, znear, zfar, .. } = camera.projection {
            this.fov = yfov;
            this.near = znear;
            this.far = zfar;
        }
        this
    }
}

impl LightData {
    pub fn from_gltf(light: &gltf_import::Light, node: &gltf_import::Node) -> Self {
        let pos = Vec3::from(node.transform.translation);
        let direction = node.transform.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
        let color = Vec3::from(light.color);
        use gltf_import::LightType;

        match light.type_ {
            LightType::Directional => LightData {
                pos,
                type_: 0.0,
                direction,
                color: color * (light.intensity / 683.0), //FIXME: need physical units (blender sets a light with intensity 1 to this value)
                ..Default::default()
            },
            LightType::Point => LightData {
                pos,
                type_: 1.0,
                direction,
                color: color * light.intensity,
                ..Default::default()
            },
            LightType::Spot { inner_angle, outer_angle } => {
                LightData::spot(pos, direction, color * light.intensity, inner_angle, outer_angle)
            }
        }
    }
}

impl MeshRenderData {
    pub fn from_gltf(prims: &gltf_import::Primitives, material: &gltf_import::Material, descriptor: vk::DescriptorSet) -> Self {
        let is_triangle = prims.mode == PrimitiveMode::Triangles;
        let shading = if material.unlit || (!is_triangle && !prims.attributes.normal) {
            MeshShading::Unlit
        } else {
            MeshShading::Pbr
        };
        let mut material_data = MaterialData::from_gltf(material);
        material_data.set_normal_map_enabled(
            shading == MeshShading::Pbr && material.normal_tex.is_some() && (is_triangle || prims.attributes.tangent),
        );
        material_data.set_unlit_emissive_enabled(!material.unlit);
        Self {
            index_offset: prims.index_offset,
            index_count: prims.index_count,
            vertex_offset: prims.vertex_offset,
            topology: primitive_topology(prims.mode),
            shading,
            descriptor,
            material_data,
        }
    }
}

fn primitive_topology(mode: PrimitiveMode) -> vk::PrimitiveTopology {
    match mode {
        PrimitiveMode::Points => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveMode::Lines => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveMode::Triangles => vk::PrimitiveTopology::TRIANGLE_LIST,
    }
}

impl MaterialData {
    const UV_BITS: u32 = 1;
    const UV_MASK: u32 = (1 << Self::UV_BITS) - 1;

    pub fn from_gltf(material: &gltf_import::Material) -> Self {
        let color_uv = material.color_tex.map(|tex| tex.uv_set & Self::UV_MASK).unwrap_or_default();
        let metrough_uv = material
            .metallic_roughness_tex
            .map(|tex| tex.uv_set & Self::UV_MASK)
            .unwrap_or_default();
        let normal_uv = material.normal_tex.map(|tex| tex.uv_set & Self::UV_MASK).unwrap_or_default();
        let emiss_uv = material.emissive_tex.map(|tex| tex.uv_set & Self::UV_MASK).unwrap_or_default();
        let occl_uv = material.occlusion_tex.map(|tex| tex.uv_set & Self::UV_MASK).unwrap_or_default();
        Self {
            base_color: material.base_color.into(),
            base_pbr: Vec3::new(material.occlusion_strength, material.roughness, material.metallic),
            normal_scale: material.normal_scale,
            emissive: material.emissive.into(),
            uv_sets: (color_uv)
                | (metrough_uv << Self::UV_BITS)
                | (normal_uv << (Self::UV_BITS * 2))
                | (emiss_uv << (Self::UV_BITS * 3))
                | (occl_uv << (Self::UV_BITS * 4)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gltf_import::{GltfData, Primitives, TextureInfo, VertexAttribs};

    #[test]
    fn point_and_line_shading_depends_on_authored_attributes_per_draw() {
        let material = Material {
            normal_tex: Some(TextureInfo::new(0, 1)),
            ..Material::DEFAULT
        };
        for mode in [PrimitiveMode::Points, PrimitiveMode::Lines] {
            for (normal, tangent, shading, normal_map) in [
                (false, false, MeshShading::Unlit, false),
                (false, true, MeshShading::Unlit, false),
                (true, false, MeshShading::Pbr, false),
                (true, true, MeshShading::Pbr, true),
            ] {
                let primitive = Primitives {
                    index_offset: 0,
                    index_count: 2,
                    vertex_offset: 0,
                    vertex_count: 2,
                    mode,
                    attributes: VertexAttribs {
                        normal,
                        tangent,
                        ..VertexAttribs::default()
                    },
                    material: None,
                };
                let draw = MeshRenderData::from_gltf(&primitive, &material, vk::DescriptorSet::null());
                assert_eq!(draw.pipeline_key(), (primitive_topology(mode), shading));
                let mut expected_material = MaterialData::from_gltf(&material);
                expected_material.set_normal_map_enabled(normal_map);
                assert_eq!(draw.material_data.uv_sets, expected_material.uv_sets);
            }
        }
    }

    #[test]
    fn required_unlit_material_uses_base_color_only_for_every_topology() {
        let document = GltfData::from_memory(
            br#"{
                "asset": { "version": "2.0" },
                "extensionsUsed": ["KHR_materials_unlit"],
                "extensionsRequired": ["KHR_materials_unlit"],
                "materials": [{
                    "extensions": { "KHR_materials_unlit": {} },
                    "emissiveFactor": [1, 0, 0]
                }]
            }"#,
        )
        .unwrap();
        let material = &document.materials[0];
        assert!(material.unlit);
        let mut expected_material = MaterialData::from_gltf(material);
        expected_material.set_normal_map_enabled(false);
        expected_material.set_unlit_emissive_enabled(false);

        for mode in [PrimitiveMode::Points, PrimitiveMode::Lines, PrimitiveMode::Triangles] {
            let primitive = Primitives {
                index_offset: 0,
                index_count: 3,
                vertex_offset: 0,
                vertex_count: 3,
                mode,
                attributes: VertexAttribs {
                    normal: true,
                    tangent: true,
                    ..VertexAttribs::default()
                },
                material: None,
            };
            let draw = MeshRenderData::from_gltf(&primitive, material, vk::DescriptorSet::null());
            assert_eq!(draw.pipeline_key(), (primitive_topology(mode), MeshShading::Unlit));
            assert_eq!(draw.material_data.uv_sets, expected_material.uv_sets);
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
            let resolved = decoded_gltf_texture(&gltf.textures[0], &gltf);
            match expected_width {
                Some(width) => {
                    let (image, srgb) = resolved.unwrap();
                    assert_eq!(image.width(), width);
                    assert!(srgb);
                }
                None => assert!(matches!(resolved, Err(VkError::GltfImage { image: 0, .. }))),
            }
        }
    }
}

//! Import and upload glTF models for the engine's mesh renderer.

mod basis_texture;
mod frustum;

use self::basis_texture::BasisTexture;
use self::frustum::{Frustum, PrimitiveBounds};
use crate::create::{CreateFromInfo, VkOwned};
use crate::device::{VkBuffer, VulkanDevice};
use crate::renderer::{MaterialUvTransforms, MeshGeometry};
use crate::{
    Camera, CmdBufferRing, DrawPayload, LightData, MaterialData, MeshAlphaMode, MeshRenderData, MeshRenderer, MeshShading, PackedUvSets,
    SamplerOptions, Texture, VkError, VulkanEngine, VulkanResult,
};
use ash::vk;
use glam::{Affine3A, Vec3};
use gltf_import::{AlphaMode, GltfData, Indices, Material, MeshData, PrimitiveMode, TextureInfo, TextureUvSets, Vertex};
use std::collections::{HashMap, hash_map::Entry};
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
        let mut geometry_cache = HashMap::new();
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
                    let primitives = mesh
                        .primitives
                        .iter()
                        .map(|primitive| {
                            let material = primitive.material.map(|id| &gltf[id]).unwrap_or(&Material::DEFAULT);
                            let descriptor = resources.material_desc[primitive.material.map_or(0, |id| id.0 + 1)];
                            MeshRenderData::from_gltf(primitive, material, descriptor)
                        })
                        .collect::<VulkanResult<Vec<_>>>()?;
                    let geometry = match geometry_cache.entry(id) {
                        Entry::Occupied(entry) => Arc::clone(entry.get()),
                        Entry::Vacant(entry) => Arc::clone(entry.insert(MeshGeometry::from_gltf(engine, mesh)?)),
                    };
                    let renderer = MeshRenderer::from_geometry(
                        engine,
                        geometry,
                        node.transform,
                        primitives.iter().map(MeshRenderData::pipeline_key),
                    )?;
                    let mut opaque = Vec::new();
                    let mut blended = Vec::new();
                    for (draw, primitive) in primitives.into_iter().zip(&mesh.primitives) {
                        let is_blended = draw.alpha_mode == MeshAlphaMode::Blend;
                        let bounds = &primitive.position_bounds;
                        let primitive = BoundedPrimitive {
                            draw,
                            bounds: PrimitiveBounds::new(Vec3::from_array(bounds.min), Vec3::from_array(bounds.max)),
                        };
                        if is_blended {
                            blended.push(primitive);
                        } else {
                            opaque.push(primitive);
                        }
                    }
                    loaded.meshes.push(GltfMesh {
                        renderer,
                        visible_opaque: Vec::with_capacity(opaque.len()),
                        visible_blended: Vec::with_capacity(blended.len()),
                        opaque,
                        blended,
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
    opaque: Vec<BoundedPrimitive>,
    blended: Vec<BoundedPrimitive>,
    visible_opaque: Vec<usize>,
    visible_blended: Vec<usize>,
    _resources: Arc<ModelResources>,
    pub name: String,
    /// Visibility flag for callers to check when scheduling draws.
    pub enabled: bool,
}

struct BoundedPrimitive {
    draw: MeshRenderData,
    bounds: Option<PrimitiveBounds>,
}

impl GltfMesh {
    pub(crate) fn primitive_count(&self) -> usize {
        self.opaque.len() + self.blended.len()
    }

    pub(crate) fn visible_primitive_count(&self) -> usize {
        self.visible_opaque.len() + self.visible_blended.len()
    }

    /// Cull against the current camera, record visible opaque and masked draws, and prepare visible blended draws.
    pub fn render(&mut self, engine: &VulkanEngine, irrmap: &Texture, prefmap: &Texture, brdf_lut: &Texture) -> VulkanResult<DrawPayload> {
        match self.render_visible(engine, irrmap, prefmap, brdf_lut)? {
            Some(draw) => Ok(draw),
            None => self.renderer.render(engine, &[], irrmap, prefmap, brdf_lut),
        }
    }

    pub(crate) fn render_visible(
        &mut self, engine: &VulkanEngine, irrmap: &Texture, prefmap: &Texture, brdf_lut: &Texture,
    ) -> VulkanResult<Option<DrawPayload>> {
        let frustum = Frustum::new(engine.view_proj * self.renderer.model);
        for (primitives, visible) in [(&self.opaque, &mut self.visible_opaque), (&self.blended, &mut self.visible_blended)] {
            visible.clear();
            visible.extend(primitives.iter().enumerate().filter_map(|(index, primitive)| {
                primitive
                    .bounds
                    .as_ref()
                    .is_none_or(|bounds| frustum.intersects(bounds))
                    .then_some(index)
            }));
        }

        if self.visible_opaque.is_empty() {
            if !self.visible_blended.is_empty() {
                // The blended pass shares this instance's pipeline and object uniforms.
                self.renderer.prepare_draws(engine)?;
            }
            return Ok(None);
        }
        let draws = self.visible_opaque.iter().map(|&index| &self.opaque[index].draw);
        self.renderer.render_draws(engine, draws, irrmap, prefmap, brdf_lut).map(Some)
    }
}

/// Records blended glTF draws across mesh instances in back-to-front order.
pub struct GltfBlendRenderer {
    device: Arc<VulkanDevice>,
    cmd_buffers: CmdBufferRing,
}

impl GltfBlendRenderer {
    pub fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        Ok(Self {
            device: Arc::clone(engine.device()),
            cmd_buffers: CmdBufferRing::new(engine.device())?,
        })
    }

    /// Record the blended pass for visible meshes whose `GltfMesh::render` succeeded this frame.
    pub fn render<'a>(
        &self, engine: &VulkanEngine, meshes: impl IntoIterator<Item = &'a GltfMesh>, irrmap: &Texture, prefmap: &Texture,
        brdf_lut: &Texture,
    ) -> VulkanResult<Option<DrawPayload>> {
        let view = engine.camera.get_view_transform();
        let mut draws = Vec::new();
        for mesh in meshes.into_iter().filter(|mesh| !mesh.visible_blended.is_empty()) {
            let model_view = view * mesh.renderer.model;
            draws.extend(mesh.visible_blended.iter().map(|&index| {
                let primitive = &mesh.blended[index];
                let center = primitive.bounds.as_ref().map_or(Vec3::ZERO, PrimitiveBounds::center);
                let depth = -model_view.transform_point3(center).z;
                (depth, mesh, &primitive.draw)
            }));
        }
        if draws.is_empty() {
            return Ok(None);
        }
        // Stable sorting preserves scene and primitive order for equal depths.
        draws.sort_by(|a, b| b.0.total_cmp(&a.0));

        let cmd_buffer = self.cmd_buffers.get_current_buffer(engine)?;
        engine.begin_secondary_draw_commands(cmd_buffer, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;
        {
            let _label = self
                .device
                .command_label(cmd_buffer, c"Transparent geometry", [0.7, 0.45, 0.2, 1.0]);
            for run in draws.chunk_by(|a, b| std::ptr::eq(a.1, b.1)) {
                run[0]
                    .1
                    .renderer
                    .record_draws(engine, cmd_buffer, run.iter().map(|entry| entry.2), irrmap, prefmap, brdf_lut);
            }
        }
        Ok(Some(DrawPayload::new(engine.end_secondary_draw_commands(cmd_buffer)?)))
    }
}

impl Drop for GltfBlendRenderer {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().unwrap();
        }
    }
}

impl MeshRenderer<Vertex> {
    /// Upload a glTF mesh and create the pipelines required by its resolved draws.
    pub fn from_gltf(engine: &VulkanEngine, mesh: &MeshData, transform: Affine3A, draws: &[MeshRenderData]) -> VulkanResult<Self> {
        let geometry = MeshGeometry::from_gltf(engine, mesh)?;
        Self::from_geometry(engine, geometry, transform, draws.iter().map(MeshRenderData::pipeline_key))
    }
}

impl MeshGeometry<Vertex> {
    fn from_gltf(engine: &VulkanEngine, mesh: &MeshData) -> VulkanResult<Arc<Self>> {
        let device = &engine.device;
        match &mesh.indices {
            Indices::U16(indices) => Self::upload(device, &mesh.vertices, indices, &mesh.extra_uvs),
            Indices::U32(indices) => Self::upload(device, &mesh.vertices, indices, &mesh.extra_uvs),
        }
    }
}

impl VulkanEngine {
    pub fn create_gltf_texture(&self, tex_data: &gltf_import::Texture, gltf: &gltf_import::GltfData) -> VulkanResult<Texture> {
        self.create_gltf_texture_with_color_space(tex_data, gltf, tex_data.srgb)
    }

    fn create_gltf_texture_with_color_space(
        &self, tex_data: &gltf_import::Texture, gltf: &GltfData, expected_srgb: Option<bool>,
    ) -> VulkanResult<Texture> {
        let sampler = self.get_sampler(SamplerOptions::from_gltf(tex_data))?;
        if let Some(id) = tex_data.basis_image {
            let basis = BasisTexture::read(&gltf[id].data, expected_srgb).and_then(|texture| {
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
        Texture::from_dynamicimage(&self.device, image, expected_srgb.unwrap_or(srgb), true, sampler)
    }

    pub fn create_resources_for_model(&self, gltf: &gltf_import::GltfData) -> VulkanResult<ModelResources> {
        let mut texture_usage = vec![TextureUsage::default(); gltf.textures.len()];
        for material in &gltf.materials {
            for (binding, srgb) in material_texture_bindings(material) {
                if let Some(binding) = binding {
                    let usage = &mut texture_usage[binding.id];
                    if srgb {
                        usage.srgb = true;
                    } else {
                        usage.linear = true;
                    }
                }
            }
        }
        let mut textures = Vec::with_capacity(gltf.textures.len());
        let mut linear_textures = HashMap::new();
        for (id, (texture, usage)) in gltf.textures.iter().zip(texture_usage).enumerate() {
            let srgb = (usage.srgb || usage.linear).then_some(usage.srgb).or(texture.srgb);
            textures.push(self.create_gltf_texture_with_color_space(texture, gltf, srgb)?);
            if usage.srgb && usage.linear {
                // The two formats also need independently filtered mip chains.
                linear_textures.insert(id, self.create_gltf_texture_with_color_space(texture, gltf, Some(false))?);
            }
        }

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
            let images = material_texture_bindings(material).map(|(binding, srgb)| {
                binding.map(|tex| {
                    let texture = if srgb {
                        &textures[tex.id]
                    } else {
                        linear_textures.get(&tex.id).unwrap_or(&textures[tex.id])
                    };
                    &texture.info
                })
            });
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
            _linear_textures: linear_textures,
            desc_pool,
            _uv_transforms: uv_transforms,
            material_desc,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct TextureUsage {
    srgb: bool,
    linear: bool,
}

fn material_texture_bindings(material: &Material) -> [(Option<TextureInfo>, bool); 5] {
    // Keep this in descriptor binding order, with each slot's expected transfer function.
    [
        (material.color_tex, true),
        (material.metallic_roughness_tex, false),
        (material.normal_tex, false),
        (material.emissive_tex, true),
        (material.occlusion_tex, false),
    ]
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
    _linear_textures: HashMap<usize, Texture>,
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
        this.projection = match camera.projection {
            gltf_import::Projection::Perspective { aspect, yfov, znear, zfar } => crate::CameraProjection::Perspective {
                fov: yfov,
                aspect_ratio: aspect,
                near: znear,
                far: zfar,
            },
            gltf_import::Projection::Ortographic { xmag, ymag, znear, zfar } => crate::CameraProjection::Orthographic {
                half_width: xmag,
                half_height: ymag,
                near: znear,
                far: zfar,
            },
        };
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
    pub fn from_gltf(
        prims: &gltf_import::Primitives, material: &gltf_import::Material, descriptor: vk::DescriptorSet,
    ) -> VulkanResult<Self> {
        let is_triangle = prims.mode == PrimitiveMode::Triangles;
        let shading = if material.unlit || (!is_triangle && !prims.attributes.normal) {
            MeshShading::Unlit
        } else {
            MeshShading::Pbr
        };
        let alpha_mode = match material.alpha_mode {
            AlphaMode::Mask => MeshAlphaMode::Mask,
            AlphaMode::Opaque => MeshAlphaMode::Opaque,
            AlphaMode::Blend => MeshAlphaMode::Blend,
        };
        let mut material_data = MaterialData::from_gltf(material, prims.uv_sets)?;
        if prims.extra_uv_count != 0 {
            material_data.extra_uv_offset = prims.extra_uv_offset;
            material_data.extra_uv_count = prims.extra_uv_count;
            material_data.extra_uv_base_vertex = prims.vertex_offset;
        }
        material_data.set_normal_map_enabled(
            shading == MeshShading::Pbr && material.normal_tex.is_some() && (is_triangle || prims.attributes.tangent),
        );
        material_data.set_unlit_emissive_enabled(!material.unlit);
        Ok(Self {
            index_offset: prims.index_offset,
            index_count: prims.index_count,
            vertex_offset: prims.vertex_offset,
            topology: primitive_topology(prims.mode),
            shading,
            alpha_mode,
            descriptor,
            material_data,
        })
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
    /// Build draw constants from a shared glTF material and the primitive's local UV selectors.
    pub fn from_gltf(material: &gltf_import::Material, uv_sets: TextureUvSets) -> VulkanResult<Self> {
        let packed_uvs = PackedUvSets::new()
            .with_base_color_checked(uv_sets.base_color)
            .and_then(|packed| packed.with_metallic_roughness_checked(uv_sets.metallic_roughness))
            .and_then(|packed| packed.with_normal_checked(uv_sets.normal))
            .and_then(|packed| packed.with_emissive_checked(uv_sets.emissive))
            .and_then(|packed| packed.with_occlusion_checked(uv_sets.occlusion))
            .map_err(|_| VkError::InvalidArgument("local UV selector exceeds 63"))?;
        let mut data = Self {
            base_color: material.base_color.into(),
            base_pbr: Vec3::new(material.occlusion_strength, material.roughness, material.metallic),
            normal_scale: material.normal_scale,
            emissive: material.emissive.into(),
            uv_sets: packed_uvs,
            alpha_cutoff: material.alpha_cutoff,
            ..Self::default()
        };
        data.set_double_sided(material.double_sided);
        Ok(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gltf_import::{BoundingBox, GltfData, Primitives, TextureInfo, VertexAttribs};

    const ZERO_BOUNDS: BoundingBox = BoundingBox {
        min: [0.0; 3],
        max: [0.0; 3],
    };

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
    fn packs_five_six_bit_uv_selectors_in_shader_order() {
        let sets = TextureUvSets {
            base_color: 12,
            metallic_roughness: 23,
            normal: 34,
            emissive: 45,
            occlusion: 63,
        };
        let material = MaterialData::from_gltf(&Material::DEFAULT, sets).unwrap();
        assert_eq!(bytemuck::cast::<_, u32>(material.uv_sets), 0x3FB6_25CC);
        let out_of_range = TextureUvSets { normal: 64, ..sets };
        assert!(MaterialData::from_gltf(&Material::DEFAULT, out_of_range).is_err());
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
            index_offset: 0,
            index_count: 3,
            vertex_offset: 0,
            vertex_count: 3,
            position_bounds: ZERO_BOUNDS,
            mode: PrimitiveMode::Triangles,
            attributes: VertexAttribs::default(),
            material: None,
            uv_sets: TextureUvSets::default(),
            extra_uv_offset: 0,
            extra_uv_count: 0,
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
                let draw = MeshRenderData::from_gltf(&primitive, &material, vk::DescriptorSet::null()).unwrap();
                assert_eq!(draw.pipeline_key(), (vk::PrimitiveTopology::TRIANGLE_LIST, shading, mode));
                assert_eq!(draw.material_data.alpha_cutoff, cutoff);
                assert_eq!(draw.material_data.cull_mode(), cull_mode);
            }
        }
    }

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
                    position_bounds: ZERO_BOUNDS,
                    mode,
                    attributes: VertexAttribs {
                        normal,
                        tangent,
                        ..VertexAttribs::default()
                    },
                    material: None,
                    uv_sets: TextureUvSets {
                        normal: 1,
                        ..TextureUvSets::default()
                    },
                    extra_uv_offset: 0,
                    extra_uv_count: 0,
                };
                let draw = MeshRenderData::from_gltf(&primitive, &material, vk::DescriptorSet::null()).unwrap();
                assert_eq!(draw.pipeline_key(), (primitive_topology(mode), shading, MeshAlphaMode::Opaque));
                assert_eq!(draw.material_data.uv_sets.normal(), 1);
                assert_eq!(draw.material_data.shading_flags.disable_normal_map(), !normal_map);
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

        for mode in [PrimitiveMode::Points, PrimitiveMode::Lines, PrimitiveMode::Triangles] {
            let primitive = Primitives {
                index_offset: 0,
                index_count: 3,
                vertex_offset: 0,
                vertex_count: 3,
                position_bounds: ZERO_BOUNDS,
                mode,
                attributes: VertexAttribs {
                    normal: true,
                    tangent: true,
                    ..VertexAttribs::default()
                },
                material: None,
                uv_sets: TextureUvSets::default(),
                extra_uv_offset: 0,
                extra_uv_count: 0,
            };
            let draw = MeshRenderData::from_gltf(&primitive, material, vk::DescriptorSet::null()).unwrap();
            assert_eq!(
                draw.pipeline_key(),
                (primitive_topology(mode), MeshShading::Unlit, MeshAlphaMode::Opaque)
            );
            assert!(draw.material_data.shading_flags.disable_normal_map());
            assert!(draw.material_data.shading_flags.unlit_base_color_only());
        }
    }

    #[test]
    fn unlit_draws_preserve_extra_uv_selectors_and_buffer_offsets() {
        for (mode, unlit) in [(PrimitiveMode::Triangles, true), (PrimitiveMode::Lines, false)] {
            let primitive = Primitives {
                index_offset: 6,
                index_count: 6,
                vertex_offset: 7,
                vertex_count: 4,
                position_bounds: ZERO_BOUNDS,
                mode,
                attributes: VertexAttribs::default(),
                material: None,
                uv_sets: TextureUvSets {
                    base_color: 2,
                    emissive: 3,
                    ..TextureUvSets::default()
                },
                extra_uv_offset: 11,
                extra_uv_count: 2,
            };
            let material = Material {
                unlit,
                ..Material::DEFAULT
            };
            let draw = MeshRenderData::from_gltf(&primitive, &material, vk::DescriptorSet::null()).unwrap();
            assert_eq!(draw.shading, MeshShading::Unlit);
            let data = draw.material_data;
            assert_eq!(data.uv_sets.base_color(), 2);
            assert_eq!(data.uv_sets.emissive(), 3);
            assert_eq!(data.extra_uv_offset, 11);
            assert_eq!(data.extra_uv_count, 2);
            assert_eq!(data.extra_uv_base_vertex, draw.vertex_offset);
            assert_eq!(data.shading_flags.unlit_base_color_only(), unlit);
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

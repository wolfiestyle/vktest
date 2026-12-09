use crate::create::{CreateFromInfo, VkOwned};
use crate::device::{VkBuffer, VulkanDevice};
use crate::engine::offscreen::OpaqueSnapshot;
use crate::engine::{CmdBufferRing, DrawPayload, RecordingDrawCommands, UploadBuffer, VulkanEngine};
use crate::format::FormatInfo;
use crate::pipeline::{GraphicsPipelineTarget, Pipeline, PipelineMode, Shader};
use crate::texture::Texture;
use crate::types::{VkError, VulkanResult};
use crate::vertex::{IndexInput, VertexInput};
use ash::vk;
use bytemuck_derive::{Pod, Zeroable};
use glam::{Affine3A, Mat3, Mat4, Vec3, Vec4};
use inline_spirv::include_spirv;
use std::collections::{HashMap, hash_map::Entry};
use std::marker::PhantomData;
use std::mem::size_of;
use std::slice;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MeshShading {
    #[default]
    Pbr,
    Unlit,
}

impl MeshShading {
    fn create_shader(self, device: &Arc<VulkanDevice>, scene_transmission: bool, vertex_pbr: bool) -> VulkanResult<Shader> {
        macro_rules! pbr {
            ($($define:ident),*) => {
                Shader::new(
                    device,
                    include_spirv!("src/shaders/pbr.vert.glsl", vert, glsl $(, D $define)*),
                    include_spirv!("src/shaders/pbr.frag.glsl", frag, glsl $(, D $define)*),
                )
            };
        }
        // SAFETY: All variants use stage modules compiled from the engine shaders.
        unsafe {
            match self {
                Self::Pbr => match (scene_transmission, vertex_pbr) {
                    (false, false) => pbr!(),
                    (true, false) => pbr!(SCENE_TRANSMISSION),
                    (false, true) => pbr!(VERTEX_PBR),
                    (true, true) => pbr!(SCENE_TRANSMISSION, VERTEX_PBR),
                },
                Self::Unlit => Shader::new(
                    device,
                    include_spirv!("src/shaders/unlit.vert.glsl", vert, glsl),
                    include_spirv!("src/shaders/unlit.frag.glsl", frag, glsl),
                ),
            }
        }
    }
}

/// How a mesh draw treats the alpha component of its base color.
#[repr(u32)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MeshAlphaMode {
    #[default]
    Opaque = 0,
    Mask = 1,
    Blend = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MeshPipelineVariant {
    pub topology: vk::PrimitiveTopology,
    pub shading: MeshShading,
    pub alpha_mode: MeshAlphaMode,
    pub blend_enabled: bool,
    pub vertex_pbr: bool,
}
type MeshPipelines = HashMap<MeshPipelineVariant, Arc<Pipeline>>;

#[derive(Debug, PartialEq, Eq, Hash)]
struct MeshVertexAttribute {
    location: u32,
    binding: u32,
    format: vk::Format,
    offset: u32,
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct MeshPipelineKey {
    target: GraphicsPipelineTarget,
    variant: MeshPipelineVariant,
    scene_transmission: bool,
    bindings: Vec<(u32, u32, vk::VertexInputRate)>,
    attributes: Vec<MeshVertexAttribute>,
}

#[derive(Debug, Default)]
pub(crate) struct MeshPipelineCache {
    // Keep pipelines alive for recorded draws, including across render target changes.
    pipelines: HashMap<MeshPipelineKey, Arc<Pipeline>>,
    shaders: HashMap<(MeshShading, bool, bool), Shader>,
    push_desc_layout: Option<VkOwned<vk::DescriptorSetLayout>>,
}

impl MeshPipelineCache {
    pub(crate) fn len(&self) -> usize {
        self.pipelines.len()
    }

    fn get_pipelines<V: VertexInput>(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, variants: impl IntoIterator<Item = MeshPipelineVariant>,
    ) -> VulkanResult<MeshPipelines> {
        let mut pipelines = HashMap::new();
        for variant in variants {
            if let Entry::Vacant(entry) = pipelines.entry(variant) {
                entry.insert(self.get_pipeline::<V>(engine, target, variant, false)?);
            }
        }
        if pipelines.is_empty() {
            return Err(VkError::invalid_argument(
                "mesh pipeline creation",
                "variants",
                "mesh needs at least one draw pipeline",
            ));
        }
        Ok(pipelines)
    }

    fn get_pipeline<V: VertexInput>(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, variant: MeshPipelineVariant, scene_transmission: bool,
    ) -> VulkanResult<Arc<Pipeline>> {
        let MeshPipelineVariant {
            topology,
            shading,
            alpha_mode,
            blend_enabled,
            vertex_pbr,
        } = variant;
        let supported = match topology {
            vk::PrimitiveTopology::POINT_LIST
            | vk::PrimitiveTopology::LINE_LIST
            | vk::PrimitiveTopology::LINE_STRIP
            | vk::PrimitiveTopology::TRIANGLE_LIST
            | vk::PrimitiveTopology::TRIANGLE_STRIP => true,
            vk::PrimitiveTopology::TRIANGLE_FAN => !engine.device.dev_info().extensions.contains(ash::khr::portability_subset::NAME),
            _ => false,
        };
        if !supported {
            return Err(VkError::invalid_argument(
                "mesh pipeline creation",
                "variant topology",
                "unsupported mesh pipeline topology",
            ));
        }
        let mut bindings = vec![V::binding_desc(0)];
        let mut attributes = V::attr_desc(0);
        if shading == MeshShading::Unlit {
            // Match the input locations in mesh_vertex.inc.glsl.
            const POSITION_LOCATION: u32 = 0;
            const TEXCOORD_LOCATION: u32 = 3;
            const INLINE_UVS: u32 = 2;
            const COLOR_LOCATION: u32 = TEXCOORD_LOCATION + INLINE_UVS;
            attributes.retain(|attribute| {
                attribute.location == POSITION_LOCATION || (TEXCOORD_LOCATION..=COLOR_LOCATION).contains(&attribute.location)
            });
        }
        if vertex_pbr {
            let (format, stride) = vertex_pbr_layout(&engine.device)?;
            bindings.push(vk::VertexInputBindingDescription {
                binding: VERTEX_PBR_BINDING,
                stride,
                input_rate: vk::VertexInputRate::VERTEX,
            });
            attributes.push(vk::VertexInputAttributeDescription {
                location: 6, // VERTEX_PBR_LOCATION in mesh_vertex.inc.glsl.
                binding: VERTEX_PBR_BINDING,
                format,
                offset: 0,
            });
        }
        attributes.sort_unstable_by_key(|attribute| attribute.location);
        let key = MeshPipelineKey {
            target,
            variant,
            scene_transmission,
            bindings: bindings
                .iter()
                .map(|binding| (binding.binding, binding.stride, binding.input_rate))
                .collect(),
            attributes: attributes
                .iter()
                .map(|attribute| MeshVertexAttribute {
                    location: attribute.location,
                    binding: attribute.binding,
                    format: attribute.format,
                    offset: attribute.offset,
                })
                .collect(),
        };
        match self.pipelines.entry(key) {
            Entry::Occupied(entry) => Ok(entry.get().clone()),
            Entry::Vacant(entry) => {
                let push_desc_layout = match &self.push_desc_layout {
                    Some(layout) => **layout,
                    None => **self.push_desc_layout.insert(Self::create_push_desc_layout(engine)?),
                };
                let shader = match self.shaders.entry((shading, scene_transmission, vertex_pbr)) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => entry.insert(shading.create_shader(&engine.device, scene_transmission, vertex_pbr)?),
                };
                let layouts = [push_desc_layout, engine.pbr_desc_layout(), *engine.transmission_desc_layout];
                let layout_count = if scene_transmission { 3 } else { 2 };
                let push_constants = [vk::PushConstantRange {
                    stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    offset: 0,
                    size: size_of::<MaterialData>() as _,
                }];
                let mut builder = Pipeline::builder_graphics(shader)
                    .dynamic_front_face()
                    .dynamic_cull_mode()
                    .topology(topology)
                    .mode(if blend_enabled && (!scene_transmission || alpha_mode == MeshAlphaMode::Blend) {
                        PipelineMode::Transparent
                    } else {
                        PipelineMode::Opaque
                    })
                    .descriptor_layouts(&layouts[..layout_count])
                    .push_constants(&push_constants);
                builder.binding_desc = bindings;
                builder.attrib_desc = attributes;

                let word_size = size_of::<u32>();
                let specialization = [
                    vk::SpecializationMapEntry {
                        constant_id: 1, // ALPHA_MODE in both mesh fragment shaders
                        offset: 0,
                        size: word_size,
                    },
                    vk::SpecializationMapEntry {
                        constant_id: 2, // linearHdr in both mesh fragment shaders
                        offset: word_size as u32,
                        size: word_size,
                    },
                    vk::SpecializationMapEntry {
                        constant_id: 0, // targetIsSrgb in unlit.frag.glsl
                        offset: (2 * word_size) as u32,
                        size: word_size,
                    },
                ];
                let values = [
                    alpha_mode as u32,
                    vk::Bool32::from(target.color_format() == crate::engine::HDR_SCENE_FORMAT),
                    vk::Bool32::from(FormatInfo::is_srgb(target.color_format)),
                ];
                let count = if shading == MeshShading::Unlit { 3 } else { 2 };
                let builder = builder.spec_constants(&specialization[..count], bytemuck::cast_slice(&values[..count]));
                // SAFETY: The live layouts and shader are from this device and the ranges match the shader interface.
                let pipeline = unsafe { builder.build_for_target(engine, target) }?;
                Ok(entry.insert(Arc::new(pipeline)).clone())
            }
        }
    }

    fn create_push_desc_layout(engine: &VulkanEngine) -> VulkanResult<VkOwned<vk::DescriptorSetLayout>> {
        let device = &engine.device;
        let sampler = engine.get_sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE.into())?;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(slice::from_ref(&sampler)),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(slice::from_ref(&sampler)),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(slice::from_ref(&sampler)),
            vk::DescriptorSetLayoutBinding::default()
                .binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
        ];
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        // SAFETY: The bindings and immutable samplers come from this engine.
        let mut push_desc_layout = unsafe { info.create_owned(device) }?;
        push_desc_layout.set_debug_name("Mesh push descriptor layout");
        Ok(push_desc_layout)
    }
}

const VERTEX_PBR_BINDING: u32 = 1;

fn vertex_pbr_layout(device: &VulkanDevice) -> VulkanResult<(vk::Format, u32)> {
    let alignment = device.dev_info().vertex_input_stride_alignment;
    for (format, size) in [(vk::Format::R8G8_UNORM, 2u32), (vk::Format::R8G8B8A8_UNORM, 4)] {
        if device.supports_vertex_buffer_format(format) {
            return Ok((format, size.next_multiple_of(alignment)));
        }
    }
    Err(VkError::invalid_argument(
        "vertex PBR input",
        "format",
        "device lacks a compatible UNORM vertex buffer format",
    ))
}

#[derive(Debug)]
#[cfg_attr(feature = "scene", derive(Clone))]
pub(crate) struct MeshGeometry<V> {
    vertex_buffer: Arc<VkBuffer>,
    index_buffer: Arc<VkBuffer>,
    extra_uv_buffer: Option<Arc<VkBuffer>>,
    vertex_pbr_buffer: Option<Arc<VkBuffer>>,
    index_type: vk::IndexType,
    _vertex_type: PhantomData<fn() -> V>,
}

impl<V: VertexInput + bytemuck::NoUninit> MeshGeometry<V> {
    pub(crate) fn upload<I>(
        device: &Arc<VulkanDevice>, vertices: &[V], indices: &[I], extra_uvs: &[[f32; 2]], vertex_pbr: &[[u8; 2]],
    ) -> VulkanResult<Arc<Self>>
    where
        I: IndexInput + bytemuck::NoUninit,
    {
        let extra_uv_buffer = Self::upload_extra_uvs(device, extra_uvs)?;
        let vertex_pbr_buffer = if vertex_pbr.is_empty() {
            None
        } else {
            if vertex_pbr.len() != vertices.len() {
                return Err(VkError::invalid_argument(
                    "MeshGeometry::upload",
                    "vertex_pbr",
                    "must contain one pair per mesh vertex",
                ));
            }
            let (_, stride) = vertex_pbr_layout(device)?;
            let usage = vk::BufferUsageFlags::VERTEX_BUFFER;
            let buffer = if stride == 2 {
                device.create_buffer_from_data(vertex_pbr, usage)?
            } else {
                let byte_len = (stride as usize).checked_mul(vertex_pbr.len()).ok_or_else(|| {
                    VkError::invalid_argument("MeshGeometry::upload", "vertex_pbr", "padded stream exceeds the addressable size")
                })?;
                let mut padded = vec![0; byte_len];
                for (slot, pair) in padded.chunks_exact_mut(stride as usize).zip(vertex_pbr) {
                    slot[..2].copy_from_slice(pair);
                }
                device.create_buffer_from_data(&padded, usage)?
            };
            Some(Arc::new(buffer))
        };
        let vertex_buffer = device.create_buffer_from_data(vertices, vk::BufferUsageFlags::VERTEX_BUFFER)?;
        let index_buffer = device.create_buffer_from_data(indices, vk::BufferUsageFlags::INDEX_BUFFER)?;

        Ok(Arc::new(Self {
            vertex_buffer: Arc::new(vertex_buffer),
            index_buffer: Arc::new(index_buffer),
            extra_uv_buffer,
            vertex_pbr_buffer,
            index_type: I::VK_INDEX_TYPE,
            _vertex_type: PhantomData,
        }))
    }

    #[cfg(feature = "scene")]
    pub(crate) fn with_local_extra_uvs(mut self, extra_uvs: &[[f32; 2]]) -> VulkanResult<Self> {
        self.extra_uv_buffer = Self::upload_extra_uvs(self.vertex_buffer.device(), extra_uvs)?;
        Ok(self)
    }

    fn upload_extra_uvs(device: &Arc<VulkanDevice>, extra_uvs: &[[f32; 2]]) -> VulkanResult<Option<Arc<VkBuffer>>> {
        if size_of_val(extra_uvs) > device.dev_info().max_storage_buffer_range as usize {
            return Err(VkError::invalid_argument(
                "MeshGeometry::upload",
                "extra_uvs",
                "exceeds maxStorageBufferRange",
            ));
        }
        if extra_uvs.is_empty() {
            return Ok(None);
        }
        Ok(Some(Arc::new(
            device.create_buffer_from_data(extra_uvs, vk::BufferUsageFlags::STORAGE_BUFFER)?,
        )))
    }
}

#[derive(Debug)]
pub struct MeshRenderer<V> {
    device: Arc<VulkanDevice>,
    pipeline_target: GraphicsPipelineTarget,
    pipelines: MeshPipelines,
    geometry: Arc<MeshGeometry<V>>,
    cmd_buffers: CmdBufferRing,
    obj_uniforms: UploadBuffer,
    pub model: Affine3A,
}

struct MeshDrawResources<'a, V> {
    device: &'a Arc<VulkanDevice>,
    pipelines: &'a MeshPipelines,
    geometry: &'a Arc<MeshGeometry<V>>,
    uniforms: &'a Arc<VkBuffer>,
    model: Affine3A,
    target: GraphicsPipelineTarget,
    snapshot: Option<&'a OpaqueSnapshot>,
}

impl<V: VertexInput> MeshRenderer<V> {
    /// # Safety
    /// The vertex layout returned by `V` must be valid on this device and compatible with
    /// the requested mesh shaders, including on rebuild. `I` must match its declared Vulkan index type.
    pub unsafe fn new<I>(engine: &VulkanEngine, vertices: &[V], indices: &[I], transform: Affine3A) -> VulkanResult<Self>
    where
        V: bytemuck::NoUninit,
        I: IndexInput + bytemuck::NoUninit,
    {
        // SAFETY: The caller guarantees the mesh layout and the requested pipeline variants.
        unsafe { Self::new_with_topologies(engine, vertices, indices, transform, [vk::PrimitiveTopology::TRIANGLE_LIST]) }
    }

    /// Create pipelines for the topologies that will be used by this mesh's draws.
    /// # Safety
    /// The vertex layout returned by `V` must be valid on this device and compatible with
    /// the requested mesh shaders, including on rebuild. `I` must match its declared Vulkan index type.
    pub unsafe fn new_with_topologies<I>(
        engine: &VulkanEngine, vertices: &[V], indices: &[I], transform: Affine3A,
        topologies: impl IntoIterator<Item = vk::PrimitiveTopology>,
    ) -> VulkanResult<Self>
    where
        V: bytemuck::NoUninit,
        I: IndexInput + bytemuck::NoUninit,
    {
        // SAFETY: The caller guarantees the mesh layout and the requested pipeline variants.
        unsafe {
            Self::new_with_pipelines(
                engine,
                vertices,
                indices,
                transform,
                topologies.into_iter().map(|topology| (topology, MeshShading::Pbr)),
            )
        }
    }

    /// Create opaque pipelines for the topology and shading pairs used by this mesh's draws.
    /// # Safety
    /// The vertex layout returned by `V` must be valid on this device and compatible with
    /// the requested mesh shaders, including on rebuild. `I` must match its declared Vulkan index type.
    pub unsafe fn new_with_pipelines<I>(
        engine: &VulkanEngine, vertices: &[V], indices: &[I], transform: Affine3A,
        pipeline_keys: impl IntoIterator<Item = (vk::PrimitiveTopology, MeshShading)>,
    ) -> VulkanResult<Self>
    where
        V: bytemuck::NoUninit,
        I: IndexInput + bytemuck::NoUninit,
    {
        // SAFETY: The caller guarantees the mesh layout and the requested pipeline variants.
        unsafe {
            Self::new_with_pipeline_variants(
                engine,
                vertices,
                indices,
                transform,
                pipeline_keys
                    .into_iter()
                    .map(|(topology, shading)| (topology, shading, MeshAlphaMode::Opaque)),
            )
        }
    }

    /// Create pipelines for the topology, shading, and alpha modes used by this mesh's draws.
    /// # Safety
    /// The vertex layout returned by `V` must be valid on this device and compatible with
    /// the requested mesh shaders, including on rebuild. `I` must match its declared Vulkan index type.
    pub unsafe fn new_with_pipeline_variants<I>(
        engine: &VulkanEngine, vertices: &[V], indices: &[I], transform: Affine3A,
        pipeline_keys: impl IntoIterator<Item = (vk::PrimitiveTopology, MeshShading, MeshAlphaMode)>,
    ) -> VulkanResult<Self>
    where
        V: bytemuck::NoUninit,
        I: IndexInput + bytemuck::NoUninit,
    {
        let geometry = MeshGeometry::upload(&engine.device, vertices, indices, &[], &[])?;
        let variants = pipeline_keys
            .into_iter()
            .map(|(topology, shading, alpha_mode)| MeshPipelineVariant {
                topology,
                shading,
                alpha_mode,
                blend_enabled: alpha_mode == MeshAlphaMode::Blend,
                vertex_pbr: false,
            });
        Self::from_geometry(engine, geometry, transform, variants)
    }

    pub(crate) fn from_geometry(
        engine: &VulkanEngine, geometry: Arc<MeshGeometry<V>>, transform: Affine3A,
        pipeline_keys: impl IntoIterator<Item = MeshPipelineVariant>,
    ) -> VulkanResult<Self> {
        let pipeline_keys: Vec<_> = pipeline_keys.into_iter().collect();
        if geometry.vertex_pbr_buffer.is_none() && pipeline_keys.iter().any(|key| key.vertex_pbr) {
            return Err(VkError::invalid_argument(
                "MeshRenderer::from_geometry",
                "geometry",
                "draw uses vertex PBR without a vertex PBR buffer",
            ));
        }
        let device = engine.device.clone();
        let pipeline_target = GraphicsPipelineTarget::from_engine(engine);
        let pipelines = engine
            .mesh_pipelines
            .lock()
            .unwrap()
            .get_pipelines::<V>(engine, pipeline_target, pipeline_keys)?;

        let cmd_buffers = CmdBufferRing::new(&device)?;

        let obj_uniforms = UploadBuffer::new(
            &device,
            size_of::<ObjectUniforms>() as _,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            "MeshRenderer object uniforms",
        )?;

        Ok(Self {
            device,
            pipeline_target,
            pipelines,
            geometry,
            cmd_buffers,
            obj_uniforms,
            model: transform,
        })
    }

    #[cfg(feature = "scene")]
    pub(crate) fn uses_geometry(&self, geometry: &Arc<MeshGeometry<V>>) -> bool {
        Arc::ptr_eq(&self.geometry, geometry)
    }

    /// Record draws that use externally supplied material descriptor sets.
    ///
    /// # Safety
    /// Each draw's `index_offset` and `index_count` must select a range in this renderer's
    /// uploaded index buffer. Its `vertex_offset` must fit in a nonnegative `i32`, and adding
    /// that offset to each selected index must address a vertex in the uploaded vertex buffer.
    /// Any extra UV accesses described by the draw must also be within the uploaded UV buffer.
    /// Every material descriptor set must be valid for its draw on this engine. The supplied
    /// owner must keep the sets, their pools and bound resources valid through GPU completion.
    pub unsafe fn render(
        &mut self, engine: &VulkanEngine, submeshes: &[MeshRenderData], irrmap: &Texture, prefmap: &Texture, brdf_lut: &Texture,
        material_owner: Arc<dyn Send + Sync>,
    ) -> VulkanResult<DrawPayload>
    where
        V: 'static,
    {
        // SAFETY: The caller guarantees the draw ranges and material descriptors.
        let target = GraphicsPipelineTarget::from_engine(engine);
        let mut payload = unsafe { self.render_draws(engine, target, submeshes.iter(), irrmap, prefmap, brdf_lut) }?;
        payload.keep_alive(material_owner);
        Ok(payload)
    }

    /// # Safety
    /// Draw ranges and material descriptors must satisfy [Self::render]'s safety contract.
    /// The caller must retain the material resources in the returned payload.
    pub(crate) unsafe fn render_draws<'a>(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, submeshes: impl Iterator<Item = &'a MeshRenderData> + Clone,
        irrmap: &Texture, prefmap: &Texture, brdf_lut: &Texture,
    ) -> VulkanResult<DrawPayload>
    where
        V: 'static,
    {
        if submeshes
            .clone()
            .any(|primitive| !self.pipelines.contains_key(&primitive.pipeline_key()))
        {
            return Err(VkError::invalid_argument(
                "MeshRenderer::render_draws",
                "submeshes",
                "draw uses a topology, shading, and alpha mode combination without a pipeline",
            ));
        }
        if self.geometry.extra_uv_buffer.is_none() && submeshes.clone().any(|draw| draw.material_data.extra_uv_count != 0) {
            return Err(VkError::invalid_argument(
                "MeshRenderer::render_draws",
                "submeshes",
                "draw uses extra UVs without a UV buffer",
            ));
        }
        let has_draws = submeshes.clone().next().is_some();
        if has_draws {
            self.prepare_draws(engine, target)?;
        }

        let mut recording = self.cmd_buffers.begin_draw_for_target(engine, target)?;
        if has_draws {
            let name = if submeshes.clone().any(|draw| draw.uses_blending()) {
                c"Mesh geometry"
            } else {
                c"Opaque and masked geometry"
            };
            let _label = self.device.command_label(recording.command_buffer(), name, [0.2, 0.6, 0.4, 1.0]);
            let resources = MeshDrawResources {
                device: &self.device,
                pipelines: &self.pipelines,
                geometry: &self.geometry,
                uniforms: self.obj_uniforms.shared_buffer(engine.get_current_frame()),
                model: self.model,
                target,
                snapshot: None,
            };
            // SAFETY: The caller validates the draws and the renderer prepared the uniforms and pipelines above.
            unsafe { resources.record(engine, &mut recording, submeshes, irrmap, prefmap, brdf_lut) }?;
        }
        recording.finish()
    }

    pub(crate) fn prepare_draws(&mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget) -> VulkanResult<()> {
        self.rebuild_pipeline_for_target(engine, target)?;
        let ubo = self.calc_uniforms(engine);
        self.obj_uniforms
            .for_overwrite(engine.get_current_frame())?
            .map()?
            .write_object(&ubo, 0);
        Ok(())
    }

    #[cfg(feature = "scene")]
    pub(crate) fn object_uniforms(&self, engine: &VulkanEngine) -> &Arc<VkBuffer> {
        self.obj_uniforms.shared_buffer(engine.get_current_frame())
    }

    /// # Safety
    /// Draw ranges and material descriptors must satisfy [Self::render]'s safety contract.
    /// This renderer's object uniforms and pipelines must be prepared for the current frame.
    /// The guard must be recording on this engine and retain the material resources before submission.
    #[cfg(feature = "scene")]
    pub(crate) unsafe fn record_draws<'a>(
        &self, engine: &VulkanEngine, recording: &mut RecordingDrawCommands<'_>, submeshes: impl IntoIterator<Item = &'a MeshRenderData>,
        lighting: [&Texture; 3], snapshot: Option<&OpaqueSnapshot>,
    ) -> VulkanResult<()>
    where
        V: 'static,
    {
        let resources = MeshDrawResources {
            device: &self.device,
            pipelines: &self.pipelines,
            geometry: &self.geometry,
            uniforms: self.object_uniforms(engine),
            model: self.model,
            target: self.pipeline_target,
            snapshot,
        };
        let [irrmap, prefmap, brdf_lut] = lighting;
        // SAFETY: The caller validates the draws, prepared resources, and recording context.
        unsafe { resources.record(engine, recording, submeshes, irrmap, prefmap, brdf_lut) }
    }
}

impl<V: VertexInput + 'static> MeshDrawResources<'_, V> {
    fn bind_draw_pipeline(
        &self, engine: &VulkanEngine, recording: &mut RecordingDrawCommands<'_>, key: MeshPipelineVariant,
        snapshot: Option<&OpaqueSnapshot>,
    ) -> VulkanResult<()> {
        if let Some(snapshot) = snapshot {
            let pipeline = engine
                .mesh_pipelines
                .lock()
                .unwrap()
                .get_pipeline::<V>(engine, self.target, key, true)?;
            recording.bind_pipeline(&pipeline)?;
            // SAFETY: The frame retains this snapshot and its descriptor pool. Both
            // pipeline layouts share the same object/material sets and push constants.
            unsafe { recording.bind_descriptor_sets(2, slice::from_ref(&snapshot.descriptor), &[]) }
        } else {
            recording.bind_pipeline(&self.pipelines[&key])
        }
    }

    /// # Safety
    /// The draws must satisfy the mesh renderer's safety contract. The resources must be
    /// prepared for this frame and the guard must be recording on the supplied engine.
    unsafe fn record<'a>(
        &self, engine: &VulkanEngine, recording: &mut RecordingDrawCommands<'_>, submeshes: impl IntoIterator<Item = &'a MeshRenderData>,
        irrmap: &Texture, prefmap: &Texture, brdf_lut: &Texture,
    ) -> VulkanResult<()> {
        let mut submeshes = submeshes.into_iter().peekable();
        let Some(first) = submeshes.peek() else {
            return Ok(());
        };
        if !Arc::ptr_eq(self.device, engine.device())
            || [irrmap, prefmap, brdf_lut]
                .iter()
                .any(|texture| !Arc::ptr_eq(texture.device(), engine.device()))
        {
            return Err(VkError::invalid_argument(
                "mesh draw recording",
                "engine / irrmap / prefmap / brdf_lut",
                "mesh and textures must belong to the engine device",
            ));
        }
        let cmd_buffer = recording.command_buffer();
        recording.bind_vertex_buffer(&self.geometry.vertex_buffer, 0, 0)?;
        if let Some(buffer) = &self.geometry.vertex_pbr_buffer {
            recording.bind_vertex_buffer(buffer, VERTEX_PBR_BINDING, 0)?;
        }
        recording.bind_index_buffer(&self.geometry.index_buffer, 0, self.geometry.index_type)?;
        if let Some(buffer) = &self.geometry.extra_uv_buffer {
            recording.keep_alive(buffer.clone());
        }
        recording.keep_alive(self.uniforms.clone());
        recording.keep_alive(engine.light_buffer.shared_buffer(engine.get_current_frame()).clone());
        for texture in [irrmap, prefmap, brdf_lut] {
            recording.keep_alive(texture.storage.clone());
        }
        // All mesh pipelines share the object/material sets and push constant ranges.
        let snapshot_for_draw = |draw: &MeshRenderData| self.snapshot.filter(|_| draw.uses_scene_transmission());
        let mut current_pipeline = (first.pipeline_key(), snapshot_for_draw(first).is_some());
        self.bind_draw_pipeline(engine, recording, current_pipeline.0, snapshot_for_draw(first))?;
        let front_face = if Mat3::from(self.model.matrix3).determinant() < 0.0 {
            vk::FrontFace::CLOCKWISE
        } else {
            vk::FrontFace::COUNTER_CLOCKWISE
        };

        unsafe {
            let rect = engine.scene_rect();
            self.device.cmd_set_viewport(cmd_buffer, 0, &[engine.scene_viewport(rect)]);
            self.device.cmd_set_scissor(cmd_buffer, 0, &[rect]);
            self.device.cmd_set_front_face(cmd_buffer, front_face);
            let obj_buffer_info = self.uniforms.descriptor();
            let light_buffer_info = engine.light_buffer.descriptor(engine);
            // The shader statically uses this binding. Reuse a valid storage descriptor
            // when the mesh has no extra UVs and its draws never read the binding.
            let extra_uv_buffer_info = self
                .geometry
                .extra_uv_buffer
                .as_deref()
                .map_or(light_buffer_info, VkBuffer::descriptor);
            recording.push_descriptor_set(
                0,
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(slice::from_ref(&obj_buffer_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(slice::from_ref(&light_buffer_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&irrmap.info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&prefmap.info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(4)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&brdf_lut.info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(5)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(slice::from_ref(&extra_uv_buffer_info)),
                ],
            )?;
            let mut current_cull_mode = None;
            for submesh in submeshes {
                let snapshot = snapshot_for_draw(submesh);
                let key = (submesh.pipeline_key(), snapshot.is_some());
                if current_pipeline != key {
                    self.bind_draw_pipeline(engine, recording, key.0, snapshot)?;
                    current_pipeline = key;
                }
                let cull_mode = submesh.material_data.cull_mode();
                if current_cull_mode != Some(cull_mode) {
                    self.device.cmd_set_cull_mode(cmd_buffer, cull_mode);
                    current_cull_mode = Some(cull_mode);
                }
                recording.bind_descriptor_sets(1, slice::from_ref(&submesh.descriptor), &[])?;
                if let Some(snapshot) = snapshot {
                    let material = MaterialData {
                        transmission_lod_bias: snapshot.lod_bias(),
                        ..submesh.material_data
                    };
                    recording.push_constant_block(&material)?;
                } else {
                    recording.push_constant_block(&submesh.material_data)?;
                }
                // SAFETY: The caller guarantees that the offset fits in i32 and the draw stays within the uploaded buffers.
                self.device.cmd_draw_indexed(
                    cmd_buffer,
                    submesh.index_count,
                    1,
                    submesh.index_offset,
                    submesh.vertex_offset as i32,
                    0,
                );
            }
        }
        Ok(())
    }
}

impl<V: VertexInput> MeshRenderer<V> {
    fn calc_uniforms(&self, engine: &VulkanEngine) -> ObjectUniforms {
        let linear_model = Mat3::from(self.model.matrix3);
        let normal_matrix = linear_model
            .try_inverse()
            .map(|inverse| inverse.transpose())
            .unwrap_or(linear_model);
        let (view_vector, perspective) = match engine.camera.projection {
            crate::CameraProjection::Perspective { .. } => (engine.camera.position, 1.0),
            crate::CameraProjection::Orthographic { .. } => (engine.camera.rotation * Vec3::Z, 0.0),
        };
        let viewport = engine.scene_viewport(engine.scene_rect());
        ObjectUniforms {
            mvp: engine.view_proj * self.model,
            model: self.model.into(),
            normal_matrix: Mat4::from_mat3(normal_matrix),
            view_vector,
            num_lights: engine.uploaded_light_count,
            model_orientation: if linear_model.determinant() < 0.0 { -1.0 } else { 1.0 },
            perspective,
            _padding: [0.0; 2],
            world_to_clip: engine.view_proj,
            viewport: Vec4::new(viewport.x, viewport.y, viewport.width, viewport.height),
        }
    }

    /// Refresh the mesh pipelines for the current render target. Rendering also does this automatically.
    pub fn rebuild_pipeline(&mut self, engine: &VulkanEngine) -> VulkanResult<()> {
        self.rebuild_pipeline_for_target(engine, GraphicsPipelineTarget::from_engine(engine))
    }

    fn rebuild_pipeline_for_target(&mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget) -> VulkanResult<()> {
        if !Arc::ptr_eq(&self.device, engine.device()) {
            return Err(VkError::invalid_argument(
                "MeshRenderer::rebuild_pipeline",
                "engine",
                "must use the same device as the pipeline",
            ));
        }
        if self.pipeline_target != target {
            self.pipelines = engine
                .mesh_pipelines
                .lock()
                .unwrap()
                .get_pipelines::<V>(engine, target, self.pipelines.keys().copied())?;
            self.pipeline_target = target;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MeshRenderData {
    pub index_offset: u32,
    pub index_count: u32,
    pub vertex_offset: u32,
    pub topology: vk::PrimitiveTopology,
    pub shading: MeshShading,
    pub alpha_mode: MeshAlphaMode,
    pub has_vertex_pbr: bool,
    pub descriptor: vk::DescriptorSet,
    pub material_data: MaterialData,
}

impl MeshRenderData {
    pub(crate) fn uses_scene_transmission(&self) -> bool {
        self.shading == MeshShading::Pbr && self.material_data.transmission_factor > 0.0
    }

    pub(crate) fn uses_blending(&self) -> bool {
        self.alpha_mode == MeshAlphaMode::Blend || self.material_data.transmission_factor > 0.0
    }

    pub(crate) fn pipeline_key(&self) -> MeshPipelineVariant {
        MeshPipelineVariant {
            topology: self.topology,
            shading: self.shading,
            alpha_mode: self.alpha_mode,
            blend_enabled: self.uses_blending(),
            vertex_pbr: self.shading == MeshShading::Pbr && self.has_vertex_pbr,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LightData {
    pub pos: Vec3,
    pub type_: f32, // 0 = directional, 1 = point/spot
    pub direction: Vec3,
    pub spot_scale: f32,
    pub color: Vec3,
    pub spot_offset: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightType {
    Directional,
    Point,
    Spot { inner_angle: f32, outer_angle: f32 },
}

impl LightData {
    pub fn point(pos: Vec3, color: Vec3) -> Self {
        Self {
            pos,
            type_: 1.0,
            color,
            ..Default::default()
        }
    }

    pub fn directional(direction: Vec3, color: Vec3) -> Self {
        Self {
            type_: 0.0,
            direction,
            color,
            ..Default::default()
        }
    }

    pub fn spot(pos: Vec3, direction: Vec3, color: Vec3, inner_angle: f32, outer_angle: f32) -> Self {
        let [spot_scale, spot_offset] = Self::calc_spot(inner_angle, outer_angle);
        Self {
            pos,
            type_: 1.0,
            direction,
            spot_scale,
            color,
            spot_offset,
        }
    }

    fn calc_spot(inner_angle: f32, outer_angle: f32) -> [f32; 2] {
        let spot_scale = 1.0 / f32::max(0.001, inner_angle.cos() - outer_angle.cos());
        let spot_offset = -outer_angle.cos() * spot_scale;
        [spot_scale, spot_offset]
    }

    pub fn is_directional(&self) -> bool {
        self.type_ == 0.0
    }

    pub fn is_point(&self) -> bool {
        self.type_ != 0.0 && self.spot_scale == 0.0
    }

    pub fn is_spot(&self) -> bool {
        self.spot_scale != 0.0
    }

    pub fn set_type(&mut self, type_: LightType) {
        match type_ {
            LightType::Directional => {
                self.type_ = 0.0;
                self.spot_scale = 0.0;
                self.spot_offset = 1.0;
                if self.direction == Vec3::ZERO {
                    self.direction = Vec3::NEG_Y;
                }
            }
            LightType::Point => {
                self.type_ = 1.0;
                self.spot_scale = 0.0;
                self.spot_offset = 1.0;
            }
            LightType::Spot { inner_angle, outer_angle } => {
                let [scale, offset] = Self::calc_spot(inner_angle, outer_angle);
                self.type_ = 1.0;
                self.spot_scale = scale;
                self.spot_offset = offset;
                if self.direction == Vec3::ZERO {
                    self.direction = Vec3::NEG_Y;
                }
            }
        }
    }
}

impl Default for LightData {
    fn default() -> Self {
        Self {
            pos: Vec3::ZERO,
            type_: 1.0,
            direction: Vec3::NEG_Y,
            spot_scale: 0.0,
            color: Vec3::ONE,
            spot_offset: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct ObjectUniforms {
    mvp: Mat4,
    model: Mat4,
    normal_matrix: Mat4,
    view_vector: Vec3,
    num_lights: u32,
    model_orientation: f32,
    perspective: f32,
    _padding: [f32; 2],
    world_to_clip: Mat4,
    viewport: Vec4,
}

/// Six-bit UV selectors for core material textures in shader slot order.
#[bitfield_struct::bitfield(u32, order = Lsb)]
#[derive(Pod, Zeroable)]
pub struct PackedUvSets {
    #[bits(6)]
    pub base_color: u8,
    #[bits(6)]
    pub metallic_roughness: u8,
    #[bits(6)]
    pub normal: u8,
    #[bits(6)]
    pub emissive: u8,
    #[bits(6)]
    pub occlusion: u8,
    #[bits(2)]
    __: u8,
}

#[cfg(feature = "scene")]
impl PackedUvSets {
    pub(crate) fn from_selectors([base_color, metallic_roughness, normal, emissive, occlusion]: [u8; 5]) -> VulkanResult<Self> {
        Self::new()
            .with_base_color_checked(base_color)
            .and_then(|packed| packed.with_metallic_roughness_checked(metallic_roughness))
            .and_then(|packed| packed.with_normal_checked(normal))
            .and_then(|packed| packed.with_emissive_checked(emissive))
            .and_then(|packed| packed.with_occlusion_checked(occlusion))
            .map_err(|_| VkError::invalid_argument("PackedUvSets::from_selectors", "selectors", "local UV selector exceeds 63"))
    }
}

/// Six-bit UV selectors for material extension textures in shader slot order.
#[bitfield_struct::bitfield(u32, order = Lsb)]
#[derive(Pod, Zeroable)]
pub struct PackedExtensionUvSets {
    #[bits(6)]
    pub transmission: u8,
    #[bits(6)]
    pub thickness: u8,
    #[bits(20)]
    __: u32,
}

/// Material flags packed into the shader's `uint shading_flags` word.
#[bitfield_struct::bitfield(u32, order = Lsb)]
#[derive(Pod, Zeroable)]
pub struct MaterialShadingFlags {
    pub disable_normal_map: bool,
    pub unlit_base_color_only: bool,
    pub double_sided: bool,
    #[bits(29)]
    __: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MaterialData {
    pub base_color: Vec4,
    pub base_pbr: Vec3,
    pub normal_scale: f32,
    /// Volume attenuation color in RGB and distance in W.
    pub volume_attenuation: Vec4,
    pub emissive: Vec3,
    /// Packed UV selectors for core material textures.
    pub uv_sets: PackedUvSets,
    /// Material flags for draw recording and mesh shaders.
    pub shading_flags: MaterialShadingFlags,
    /// First extra UV pair for this draw, measured in pairs.
    pub extra_uv_offset: u32,
    /// Extra UV sets per vertex. Zero for draws that only use inline attributes.
    pub extra_uv_count: u32,
    /// Base vertex of this draw, used to index the extra UV buffer.
    pub extra_uv_base_vertex: u32,
    /// Minimum base color alpha for draws using [`MeshAlphaMode::Mask`].
    pub alpha_cutoff: f32,
    pub transmission_factor: f32,
    /// Packed UV selectors for material extension textures.
    pub extension_uv_sets: PackedExtensionUvSets,
    /// LOD adjustment for the transmission snapshot's downsampling filter.
    pub transmission_lod_bias: f32,
    /// Dielectric index of refraction. Zero selects glTF's legacy full-reflection mode.
    pub ior: f32,
    pub thickness_factor: f32,
    /// Trailing padding to preserve the material block's 16-byte alignment.
    #[doc(hidden)]
    pub _reserved: [u32; 2],
}

impl Default for MaterialData {
    fn default() -> Self {
        Self {
            ior: 1.5,
            volume_attenuation: Vec3::ONE.extend(f32::INFINITY),
            ..bytemuck::Zeroable::zeroed()
        }
    }
}

impl MaterialData {
    #[cfg(feature = "scene")]
    pub(crate) fn from_desc(
        material: &crate::model::MaterialDesc, uv_sets: PackedUvSets, transmission_uv: u8, thickness_uv: u8,
    ) -> VulkanResult<Self> {
        let extension_uv_sets = PackedExtensionUvSets::new()
            .with_transmission_checked(transmission_uv)
            .and_then(|sets| sets.with_thickness_checked(thickness_uv))
            .map_err(|_| VkError::invalid_argument("MaterialData::from_desc", "extension_uv_sets", "local UV selector exceeds 63"))?;
        let mut data = Self {
            base_color: material.base_color,
            base_pbr: Vec3::new(material.occlusion_strength, material.roughness, material.metallic),
            normal_scale: material.normal_scale,
            volume_attenuation: material.attenuation_color.extend(material.attenuation_distance),
            emissive: material.emissive,
            uv_sets,
            alpha_cutoff: material.alpha_cutoff,
            transmission_factor: material.transmission_factor,
            ior: material.ior,
            thickness_factor: material.thickness_factor,
            extension_uv_sets,
            ..Self::default()
        };
        data.set_double_sided(material.double_sided);
        Ok(data)
    }

    pub fn set_normal_map_enabled(&mut self, enabled: bool) {
        self.shading_flags.set_disable_normal_map(!enabled);
    }

    /// Include the emissive term in the unlit shader, as used by glTF points and lines without normals.
    pub fn set_unlit_emissive_enabled(&mut self, enabled: bool) {
        self.shading_flags.set_unlit_base_color_only(!enabled);
    }

    /// Render both sides of a triangle when enabled.
    pub fn set_double_sided(&mut self, enabled: bool) {
        self.shading_flags.set_double_sided(enabled);
    }

    pub(crate) fn cull_mode(&self) -> vk::CullModeFlags {
        if self.shading_flags.double_sided() && self.thickness_factor == 0.0 {
            vk::CullModeFlags::NONE
        } else {
            vk::CullModeFlags::BACK
        }
    }
}

// Match the std140 UvTransform and MaterialUvTransforms in pbr.vert.glsl.
#[cfg(feature = "scene")]
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct UvTransform {
    u: Vec4,
    v: Vec4,
}

#[cfg(feature = "scene")]
impl UvTransform {
    fn from_affine(transform: glam::Affine2) -> Self {
        let [ux, vx] = transform.matrix2.x_axis.to_array();
        let [uy, vy] = transform.matrix2.y_axis.to_array();
        let [tx, ty] = transform.translation.to_array();
        Self {
            u: Vec4::new(ux, uy, tx, 0.0),
            v: Vec4::new(vx, vy, ty, 0.0),
        }
    }
}

#[cfg(feature = "scene")]
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct MaterialUvTransforms {
    base_color: UvTransform,
    metallic_roughness: UvTransform,
    normal: UvTransform,
    emissive: UvTransform,
    occlusion: UvTransform,
    transmission: UvTransform,
    thickness: UvTransform,
}

#[cfg(feature = "scene")]
impl MaterialUvTransforms {
    pub(crate) fn from_affines(
        [base_color, metallic_roughness, normal, emissive, occlusion, transmission, thickness]: [glam::Affine2; 7],
    ) -> Self {
        Self {
            base_color: UvTransform::from_affine(base_color),
            metallic_roughness: UvTransform::from_affine(metallic_roughness),
            normal: UvTransform::from_affine(normal),
            emissive: UvTransform::from_affine(emissive),
            occlusion: UvTransform::from_affine(occlusion),
            transmission: UvTransform::from_affine(transmission),
            thickness: UvTransform::from_affine(thickness),
        }
    }
}

pub struct SkyboxRenderer {
    device: Arc<VulkanDevice>,
    desc_layout: VkOwned<vk::DescriptorSetLayout>,
    push_constants: vk::PushConstantRange,
    shader: Shader,
    pipeline: Arc<Pipeline>,
    pipeline_target: GraphicsPipelineTarget,
    cmd_buffers: CmdBufferRing,
    pub lod: f32,
}

impl SkyboxRenderer {
    pub fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        Self::new_for_target(engine, GraphicsPipelineTarget::from_engine(engine))
    }

    pub(crate) fn new_for_target(engine: &VulkanEngine, target: GraphicsPipelineTarget) -> VulkanResult<Self> {
        let device = engine.device.clone();
        // SAFETY: Both stage modules are built from the engine shaders at compile time.
        let shader = unsafe {
            Shader::new(
                &device,
                include_spirv!("src/shaders/skybox.vert.glsl", vert, glsl),
                include_spirv!("src/shaders/skybox.frag.glsl", frag, glsl),
            )
        }?;
        let sampler = engine.get_sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE.into())?;
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .immutable_samplers(slice::from_ref(&sampler))];
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        // SAFETY: The local bindings supply the count and any immutable samplers belong to this device.
        let mut desc_layout = unsafe { info.create_owned(&device) }?;
        desc_layout.set_debug_name("SkyboxRenderer desc layout");
        let push_constants = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(size_of::<SkyboxParams>() as _);
        let pipeline = Self::create_pipeline(engine, target, &shader, &desc_layout, &push_constants)?;

        let cmd_buffers = CmdBufferRing::new(&device)?;

        Ok(Self {
            device,
            desc_layout,
            push_constants,
            shader,
            pipeline: Arc::new(pipeline),
            pipeline_target: target,
            cmd_buffers,
            lod: 0.0,
        })
    }

    pub fn render(&mut self, engine: &VulkanEngine, cubemap: &Texture) -> VulkanResult<DrawPayload> {
        self.render_for_target(engine, GraphicsPipelineTarget::from_engine(engine), cubemap)
    }

    pub(crate) fn render_for_target(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, cubemap: &Texture,
    ) -> VulkanResult<DrawPayload> {
        cubemap.validate_linear_sampled(engine.device(), vk::ImageViewType::CUBE, "SkyboxRenderer::render", "cubemap")?;
        self.rebuild_pipeline_for_target(engine, target)?;
        let mut recording = self.cmd_buffers.begin_draw_for_target(engine, target)?;
        recording.keep_alive(cubemap.storage.clone());
        recording.bind_pipeline(&self.pipeline)?;
        let cmd_buffer = recording.command_buffer();

        let far_depth = if engine.reverse_depth { 0.0 } else { 1.0 };
        let rect = engine.scene_rect();
        let aspect = rect.extent.width as f32 / rect.extent.height as f32;
        let params = SkyboxParams {
            viewproj_inv: engine
                .camera
                .skybox_viewproj_inverse(engine.projection, aspect, engine.reverse_depth),
            params: Vec4::new(self.lod, 0.0, far_depth, 0.0),
        };
        unsafe {
            let _label = self.device.command_label(cmd_buffer, c"Skybox", [0.2, 0.4, 0.6, 1.0]);
            self.device.cmd_set_viewport(cmd_buffer, 0, &[engine.scene_viewport(rect)]);
            self.device.cmd_set_scissor(cmd_buffer, 0, &[rect]);
            recording.push_descriptor_set(
                0,
                &[vk::WriteDescriptorSet::default()
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(slice::from_ref(&cubemap.info))],
            )?;
            recording.push_constant_block(&params)?;
            self.device.cmd_draw(cmd_buffer, 3, 1, 0, 0);
        }

        recording.finish()
    }

    /// Refresh the pipeline for the current render target. Rendering also does this automatically.
    pub fn rebuild_pipeline(&mut self, engine: &VulkanEngine) -> VulkanResult<()> {
        self.rebuild_pipeline_for_target(engine, GraphicsPipelineTarget::from_engine(engine))
    }

    pub(crate) fn rebuild_pipeline_for_target(&mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget) -> VulkanResult<()> {
        if !Arc::ptr_eq(&self.device, engine.device()) {
            return Err(VkError::invalid_argument(
                "SkyboxRenderer::rebuild_pipeline",
                "engine",
                "must use the same device as the pipeline",
            ));
        }
        if self.pipeline_target != target {
            self.pipeline = Arc::new(Self::create_pipeline(
                engine,
                target,
                &self.shader,
                &self.desc_layout,
                &self.push_constants,
            )?);
            self.pipeline_target = target;
        }
        Ok(())
    }

    fn create_pipeline(
        engine: &VulkanEngine, target: GraphicsPipelineTarget, shader: &Shader, desc_layout: &vk::DescriptorSetLayout,
        push_constants: &vk::PushConstantRange,
    ) -> VulkanResult<Pipeline> {
        let word_size = size_of::<vk::Bool32>();
        let entries = [
            vk::SpecializationMapEntry {
                constant_id: 0, // targetIsSrgb
                offset: 0,
                size: word_size,
            },
            vk::SpecializationMapEntry {
                constant_id: 2, // linearHdr
                offset: word_size as u32,
                size: word_size,
            },
        ];
        let values = [
            vk::Bool32::from(FormatInfo::is_srgb(target.color_format())),
            vk::Bool32::from(target.color_format() == crate::engine::HDR_SCENE_FORMAT),
        ];
        let builder = Pipeline::builder_graphics(shader)
            .descriptor_layout(desc_layout)
            .push_constants(slice::from_ref(push_constants))
            .spec_constants(&entries, bytemuck::cast_slice(&values))
            .mode(PipelineMode::Background);
        // SAFETY: The live layouts and shader are from this device and the ranges match the shader interface.
        unsafe { builder.build_for_target(engine, target) }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct SkyboxParams {
    viewproj_inv: Mat4,
    params: Vec4,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_draw_flags_have_separate_push_constant_offsets() {
        use std::mem::{align_of, offset_of};

        assert_eq!(size_of::<PackedUvSets>(), size_of::<u32>());
        assert_eq!(align_of::<PackedUvSets>(), align_of::<u32>());
        assert_eq!(size_of::<PackedExtensionUvSets>(), size_of::<u32>());
        assert_eq!(align_of::<PackedExtensionUvSets>(), align_of::<u32>());
        assert_eq!(size_of::<MaterialShadingFlags>(), size_of::<u32>());
        assert_eq!(align_of::<MaterialShadingFlags>(), align_of::<u32>());
        assert_eq!(offset_of!(MaterialData, volume_attenuation), 32);
        assert_eq!(offset_of!(MaterialData, emissive), 48);
        assert_eq!(offset_of!(MaterialData, uv_sets), 60);
        assert_eq!(offset_of!(MaterialData, shading_flags), 64);
        assert_eq!(offset_of!(MaterialData, extra_uv_offset), 68);
        assert_eq!(offset_of!(MaterialData, extra_uv_count), 72);
        assert_eq!(offset_of!(MaterialData, extra_uv_base_vertex), 76);
        assert_eq!(offset_of!(MaterialData, alpha_cutoff), 80);
        assert_eq!(offset_of!(MaterialData, transmission_factor), 84);
        assert_eq!(offset_of!(MaterialData, extension_uv_sets), 88);
        assert_eq!(offset_of!(MaterialData, transmission_lod_bias), 92);
        assert_eq!(offset_of!(MaterialData, ior), 96);
        assert_eq!(offset_of!(MaterialData, thickness_factor), 100);
        assert_eq!(offset_of!(MaterialData, _reserved), 104);
        assert_eq!(size_of::<MaterialData>(), 112);
    }

    #[test]
    fn changing_shading_flags_preserves_other_flags_and_uv_selectors() {
        let mut material = MaterialData {
            uv_sets: PackedUvSets::from_bits(u32::MAX),
            ..MaterialData::default()
        };
        material.set_normal_map_enabled(false);
        assert_eq!(bytemuck::cast::<_, u32>(material.shading_flags), 0b001);
        material.set_unlit_emissive_enabled(false);
        assert_eq!(material.shading_flags.into_bits(), 0b011);
        material.set_double_sided(true);
        assert_eq!(material.shading_flags.into_bits(), 0b111);
        material.set_normal_map_enabled(true);
        assert_eq!(material.shading_flags.into_bits(), 0b110);
        material.set_unlit_emissive_enabled(true);
        assert_eq!(material.shading_flags.into_bits(), 0b100);
        material.set_double_sided(false);
        assert_eq!(material.shading_flags.into_bits(), 0);
        assert_eq!(material.uv_sets.into_bits(), u32::MAX);
    }

    #[cfg(feature = "scene")]
    #[test]
    fn packs_mirrored_rotated_uvs_into_their_material_slot() {
        let mut slots = [glam::Affine2::IDENTITY; 7];
        slots[5] = glam::Affine2::from_scale_angle_translation([-2.0, 3.0].into(), -std::f32::consts::FRAC_PI_2, [0.1, 0.2].into());
        let transforms = MaterialUvTransforms::from_affines(slots);
        assert_eq!(size_of::<MaterialUvTransforms>(), 7 * 32);

        let uv = Vec4::new(0.25, 0.5, 1.0, 0.0);
        for transform in [
            transforms.base_color,
            transforms.metallic_roughness,
            transforms.normal,
            transforms.emissive,
            transforms.occlusion,
            transforms.thickness,
        ] {
            assert_eq!(transform.u.dot(uv), 0.25);
            assert_eq!(transform.v.dot(uv), 0.5);
        }
        assert!((transforms.transmission.u.dot(uv) - 1.6).abs() < 1e-6);
        assert!((transforms.transmission.v.dot(uv) - 0.7).abs() < 1e-6);
    }

    #[test]
    fn spotlight_coefficients_map_outer_and_inner_cone_edges_to_zero_and_one() {
        let inner = 15.0_f32.to_radians();
        let outer = 35.0_f32.to_radians();
        let light = LightData::spot(Vec3::ZERO, Vec3::NEG_Z, Vec3::ONE, inner, outer);

        for (angle, expected) in [(outer, 0.0), (inner, 1.0)] {
            let weight = angle.cos() * light.spot_scale + light.spot_offset;
            assert!((weight - expected).abs() < 1e-5, "expected cone weight {expected}, got {weight}");
        }
    }

    #[test]
    fn spotlight_coefficients_remain_finite_when_cone_angles_coincide() {
        let angle = 25.0_f32.to_radians();
        let light = LightData::spot(Vec3::ZERO, Vec3::NEG_Z, Vec3::ONE, angle, angle);

        assert!(light.spot_scale.is_finite() && light.spot_scale > 0.0);
        assert!(light.spot_offset.is_finite());
    }
}

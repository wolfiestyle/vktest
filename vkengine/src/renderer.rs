use crate::create::{CreateFromInfo, VkOwned};
#[cfg(feature = "scene")]
use crate::device::VkBuffer;
use crate::device::VulkanDevice;
#[cfg(feature = "scene")]
use crate::engine::offscreen::OpaqueSnapshot;
use crate::engine::{CmdBufferRing, DrawPayload, VulkanEngine};
#[cfg(feature = "scene")]
use crate::engine::{RecordingDrawCommands, UploadBuffer};
use crate::format::FormatInfo;
use crate::pipeline::{GraphicsPipelineTarget, Pipeline, PipelineMode, Shader};
use crate::texture::Texture;
use crate::types::{VkError, VulkanResult};
#[cfg(feature = "scene")]
use crate::vertex::{IndexInput, VertexInput};
use ash::vk;
use bytemuck_derive::{Pod, Zeroable};
#[cfg(feature = "scene")]
use glam::{Affine3A, Mat3};
use glam::{Mat4, Vec3, Vec4};
use inline_spirv::include_spirv;
use std::collections::{HashMap, hash_map::Entry};
#[cfg(feature = "scene")]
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

#[cfg(feature = "scene")]
impl MeshShading {
    fn create_shader(self, device: &Arc<VulkanDevice>, scene_transmission: bool, vertex_pbr: bool, capture: bool) -> VulkanResult<Shader> {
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
            if capture {
                return if vertex_pbr {
                    pbr!(PROBE_CAPTURE, VERTEX_PBR)
                } else {
                    pbr!(PROBE_CAPTURE)
                };
            }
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

#[cfg(feature = "scene")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum MeshBlend {
    Disabled,
    Scene,
    Coverage,
}

#[cfg(feature = "scene")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MeshPipelineVariant {
    pub topology: vk::PrimitiveTopology,
    pub shading: MeshShading,
    pub alpha_mode: MeshAlphaMode,
    pub blend: MeshBlend,
    pub vertex_pbr: bool,
}
#[cfg(feature = "scene")]
pub(crate) type MeshPipelines = HashMap<MeshPipelineVariant, Arc<Pipeline>>;

// Matches shCoefficientCount in irradiance_sh.inc.glsl.
pub(crate) const SH_COEFFICIENT_COUNT_ID: u32 = 3;

pub(crate) struct ShIrradiance {
    pub(crate) coefficients: Texture,
    pub(crate) count: u32,
}

#[cfg(feature = "scene")]
#[derive(Clone, Copy)]
pub(crate) struct MeshLighting<'a> {
    pub(crate) irradiance: &'a Texture,
    pub(crate) prefiltered: &'a Texture,
    pub(crate) brdf: &'a Texture,
    pub(crate) sh: Option<&'a ShIrradiance>,
}

#[cfg(feature = "scene")]
impl MeshLighting<'_> {
    pub(crate) fn sh_coefficient_count(self) -> u32 {
        self.sh.map_or(0, |sh| sh.count)
    }
}

#[cfg(feature = "scene")]
#[derive(Debug, PartialEq, Eq, Hash)]
struct MeshVertexAttribute {
    location: u32,
    binding: u32,
    format: vk::Format,
    offset: u32,
}

#[cfg(feature = "scene")]
#[derive(Debug, PartialEq, Eq, Hash)]
struct MeshPipelineKey {
    target: GraphicsPipelineTarget,
    variant: MeshPipelineVariant,
    scene_transmission: bool,
    sh_coefficient_count: u32,
    bindings: Vec<(u32, u32, vk::VertexInputRate)>,
    attributes: Vec<MeshVertexAttribute>,
}

#[cfg(feature = "scene")]
#[derive(Debug, Default)]
pub(crate) struct MeshPipelineCache {
    // Keep pipelines alive for recorded draws, including across render target changes.
    pipelines: HashMap<MeshPipelineKey, Arc<Pipeline>>,
    shaders: HashMap<(MeshShading, bool, bool, bool), Shader>,
    push_desc_layout: Option<VkOwned<vk::DescriptorSetLayout>>,
}

#[cfg(feature = "scene")]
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
                entry.insert(self.get_pipeline::<V>(engine, target, variant, false, 0)?);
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

    pub(crate) fn get_pipeline<V: VertexInput>(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, variant: MeshPipelineVariant, scene_transmission: bool,
        sh_coefficient_count: u32,
        ) -> VulkanResult<Arc<Pipeline>> {
        let MeshPipelineVariant {
            topology,
            shading,
            alpha_mode,
            blend,
            vertex_pbr,
        } = variant;
        let sh_coefficient_count = if shading == MeshShading::Pbr { sh_coefficient_count } else { 0 };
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
        let capture = target.color_format() == crate::engine::offscreen::PROBE_FORMAT;
        if !capture && shading == MeshShading::Unlit {
            // Match the input locations in mesh_vertex.inc.glsl.
            const POSITION_LOCATION: u32 = 0;
            const TEXCOORD_LOCATION: u32 = 2;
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
                location: 5, // VERTEX_PBR_LOCATION in mesh_vertex.inc.glsl.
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
            sh_coefficient_count,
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
                let shader = match self.shaders.entry((shading, scene_transmission, vertex_pbr, capture)) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => entry.insert(shading.create_shader(&engine.device, scene_transmission, vertex_pbr, capture)?),
                };
                let layouts = [
                    push_desc_layout,
                    engine.bindless_materials.layout(),
                    *engine.transmission_desc_layout,
                ];
                let layout_count = if scene_transmission { 3 } else { 2 };
                let push_constants = [vk::PushConstantRange {
                    stage_flags: vk::ShaderStageFlags::FRAGMENT,
                    offset: 0,
                    size: size_of::<f32>() as _,
                }];
                let mut builder = Pipeline::builder_graphics(shader)
                    .dynamic_front_face()
                    .dynamic_cull_mode()
                    .topology(topology)
                    .mode(
                        if blend != MeshBlend::Disabled && (!scene_transmission || alpha_mode == MeshAlphaMode::Blend) {
                            PipelineMode::Transparent
                        } else {
                            PipelineMode::Opaque
                        },
                    )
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
                        constant_id: 0, // targetIsSrgb in both mesh fragment shaders
                        offset: (2 * word_size) as u32,
                        size: word_size,
                    },
                    vk::SpecializationMapEntry {
                        constant_id: SH_COEFFICIENT_COUNT_ID,
                        offset: (3 * word_size) as u32,
                        size: word_size,
                    },
                ];
                let values = [
                    alpha_mode as u32,
                    vk::Bool32::from(target.color_format() == crate::engine::HDR_SCENE_FORMAT),
                    vk::Bool32::from(FormatInfo::is_srgb(target.color_format)),
                    sh_coefficient_count,
                ];
                let spec_count = if shading == MeshShading::Pbr { 4 } else { 3 };
                let builder = builder.spec_constants(&specialization[..spec_count], bytemuck::cast_slice(&values[..spec_count]));
                // SAFETY: The live layouts and shader are from this device and the ranges match the shader interface.
                let pipeline = unsafe {
                    if blend == MeshBlend::Coverage {
                        // Accumulate a + dst.a * (1 - a) while preserving premultiplied RGB.
                        builder.build_with_color_output(engine, target, crate::pipeline::ColorOutput::Coverage)
                    } else {
                        builder.build_for_target(engine, target)
                    }
                }?;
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
            vk::DescriptorSetLayoutBinding::default()
                .binding(6)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(7)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(8)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(9)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(slice::from_ref(&sampler)),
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

#[cfg(feature = "scene")]
const VERTEX_PBR_BINDING: u32 = 1;

#[cfg(feature = "scene")]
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

#[cfg(feature = "scene")]
#[derive(Debug, Clone)]
pub(crate) struct MeshGeometry<V> {
    vertex_buffer: Arc<VkBuffer>,
    index_buffer: Arc<VkBuffer>,
    extra_uv_buffer: Option<Arc<VkBuffer>>,
    vertex_pbr_buffer: Option<Arc<VkBuffer>>,
    index_type: vk::IndexType,
    _vertex_type: PhantomData<fn() -> V>,
}

#[cfg(feature = "scene")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MeshGeometryBindings {
    vertex: vk::Buffer,
    index: vk::Buffer,
    index_type: vk::IndexType,
    extra_uvs: Option<vk::Buffer>,
    vertex_pbr: Option<vk::Buffer>,
}

#[cfg(feature = "scene")]
impl<V> MeshGeometry<V> {
    pub(crate) fn buffers(&self) -> (&VkBuffer, &VkBuffer, vk::IndexType) {
        (&self.vertex_buffer, &self.index_buffer, self.index_type)
    }

    pub(crate) fn bindings(&self) -> MeshGeometryBindings {
        MeshGeometryBindings {
            vertex: self.vertex_buffer.handle(),
            index: self.index_buffer.handle(),
            index_type: self.index_type,
            extra_uvs: self.extra_uv_buffer.as_ref().map(|buffer| buffer.handle()),
            vertex_pbr: self.vertex_pbr_buffer.as_ref().map(|buffer| buffer.handle()),
        }
    }
}

#[cfg(feature = "scene")]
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
        // A live sorting toggle may need to sample geometry uploaded with sorting off.
        let vertex_buffer =
            device.create_buffer_from_data(vertices, vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC)?;
        let index_buffer =
            device.create_buffer_from_data(indices, vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC)?;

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

#[cfg(feature = "scene")]
#[derive(Debug)]
pub struct MeshRenderer<V> {
    device: Arc<VulkanDevice>,
    pipeline_target: GraphicsPipelineTarget,
    pipelines: MeshPipelines,
    geometry: Arc<MeshGeometry<V>>,
    cmd_buffers: Option<CmdBufferRing>,
    frame_upload: MeshFrameUpload,
    identity: Arc<()>,
    indirect_draws: IndirectDraws,
    pub model: Affine3A,
}

#[cfg(feature = "scene")]
struct MeshDrawResources<'a, V> {
    device: &'a Arc<VulkanDevice>,
    pipelines: &'a MeshPipelines,
    geometry: &'a Arc<MeshGeometry<V>>,
    frame: &'a MeshFrame,
    target: GraphicsPipelineTarget,
    snapshot: Option<&'a OpaqueSnapshot>,
    bindless: BindlessDraw<'a>,
}

#[cfg(feature = "scene")]
#[derive(Debug, Clone)]
pub(crate) struct MeshFrame {
    uniforms: Arc<VkBuffer>,
    pub(crate) records: Arc<VkBuffer>,
    record_bytes: vk::DeviceSize,
}

#[cfg(feature = "scene")]
impl MeshFrame {
    pub(crate) fn transform_descriptors(&self) -> [vk::DescriptorBufferInfo; 2] {
        [self.uniforms.descriptor(), self.records.descriptor_slice(0, self.record_bytes)]
    }

    pub(crate) fn shares_bindings(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.uniforms, &other.uniforms)
            && Arc::ptr_eq(&self.records, &other.records)
            && self.record_bytes == other.record_bytes
    }
}

#[cfg(feature = "scene")]
#[derive(Debug, Default)]
pub(crate) struct MeshFrameUpload {
    // Both arrays share one storage binding. Draw entries contain the primitive index
    // and a transform offset in uvec4 units. The uniform block locates the draw array.
    transforms: Vec<[Mat4; 2]>,
    draws: Vec<[u32; 4]>,
    uniforms: Option<UploadBuffer>,
    records: Option<UploadBuffer>,
}

#[cfg(feature = "scene")]
impl MeshFrameUpload {
    pub(crate) fn clear(&mut self) {
        self.transforms.clear();
        self.draws.clear();
    }

    pub(crate) fn push_transform(&mut self, transform: Affine3A) -> VulkanResult<u32> {
        self.push_instance(transform, true)
    }

    pub(crate) fn push_instance(&mut self, transform: Affine3A, enabled: bool) -> VulkanResult<u32> {
        let offset = Self::instance_offset(self.transforms.len())?;
        let linear = Mat3::from(transform.matrix3);
        let normal = linear.try_inverse().map(|inverse| inverse.transpose()).unwrap_or(linear);
        let mut normal = Mat4::from_mat3(normal);
        normal.w_axis.x = if linear.determinant() < 0.0 { -1.0 } else { 1.0 };
        normal.w_axis.y = u32::from(enabled) as f32;
        self.transforms.push([transform.into(), normal]);
        Ok(offset)
    }

    /// Byte offset of normal.w_axis.y in the two-matrix instance record.
    pub(crate) fn enabled_offset(index: usize) -> usize {
        index * size_of::<[Mat4; 2]>() + size_of::<Mat4>() + 3 * size_of::<Vec4>() + size_of::<f32>()
    }

    pub(crate) fn instance_offset(index: usize) -> VulkanResult<u32> {
        // A transform occupies eight uvec4 entries in the shared storage buffer.
        index
            .checked_mul(size_of::<[Mat4; 2]>() / size_of::<[u32; 4]>())
            .and_then(|offset| u32::try_from(offset).ok())
            .ok_or_else(Self::overflow)
    }

    pub(crate) fn push_draw(&mut self, primitive_index: u32, transform_offset: u32) -> VulkanResult<u32> {
        let index = u32::try_from(self.draws.len()).map_err(|_| Self::overflow())?;
        self.draws.push([primitive_index, transform_offset, 0, 0]);
        Ok(index)
    }

    pub(crate) fn upload(&mut self, engine: &VulkanEngine) -> VulkanResult<MeshFrame> {
        let frame = engine.get_current_frame();
        let transform_bytes = size_of_val(self.transforms.as_slice());
        let draw_bytes = size_of_val(self.draws.as_slice());
        let record_bytes = Self::record_size(engine, transform_bytes, draw_bytes)?;
        let limit = vk::DeviceSize::from(engine.device().dev_info().max_storage_buffer_range);
        let uniforms = self.upload_uniforms(engine, (transform_bytes / size_of::<[u32; 4]>()) as u32)?;
        if self
            .records
            .as_ref()
            .is_none_or(|records| records.shared_buffer(frame).size() < record_bytes)
        {
            self.records = Some(UploadBuffer::new(
                engine.device(),
                record_bytes.next_power_of_two().min(limit),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                "Mesh frame records",
            )?);
        }
        let records = self.records.as_mut().unwrap();
        {
            let mut mapped = records.for_overwrite(frame)?.map()?;
            mapped.write_slice(&self.transforms, 0);
            mapped.write_bytes(bytemuck::cast_slice(&self.draws), transform_bytes);
        }
        Ok(MeshFrame {
            uniforms,
            records: Arc::clone(records.shared_buffer(frame)),
            record_bytes,
        })
    }

    pub(crate) fn upload_static_records(&self, engine: &VulkanEngine) -> VulkanResult<Arc<VkBuffer>> {
        let transforms = bytemuck::cast_slice(self.transforms.as_slice());
        let draws = bytemuck::cast_slice(self.draws.as_slice());
        let size = Self::record_size(engine, transforms.len(), draws.len())?;
        // Replace immutable records on edits so submitted frames keep their own snapshot.
        let mut buffer = engine.device().allocate_cpu_buffer(size, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        buffer.set_debug_name("Opaque scene records");
        let mut mapped = buffer.map()?;
        mapped.write_bytes(transforms, 0);
        mapped.write_bytes(draws, transforms.len());
        Ok(Arc::new(buffer))
    }

    pub(crate) fn frame_with_static_records(
        &mut self, engine: &VulkanEngine, records: &Arc<VkBuffer>, instance_count: usize,
    ) -> VulkanResult<MeshFrame> {
        let draw_base = Self::instance_offset(instance_count)?;
        Ok(MeshFrame {
            uniforms: self.upload_uniforms(engine, draw_base)?,
            records: records.clone(),
            record_bytes: records.size(),
        })
    }

    fn upload_uniforms(&mut self, engine: &VulkanEngine, draw_base: u32) -> VulkanResult<Arc<VkBuffer>> {
        self.write_uniforms(engine, FrameUniforms::new(engine, draw_base))
    }

    pub(crate) fn probe_frame(
        &mut self, engine: &VulkanEngine, records: &Arc<VkBuffer>, instances: usize, position: Vec3, matrix: Mat4,
    ) -> VulkanResult<MeshFrame> {
        let uniforms = FrameUniforms {
            world_to_clip: matrix,
            view_vector: position,
            draw_base: Self::instance_offset(instances)?,
            ..Default::default()
        };
        Ok(MeshFrame {
            uniforms: self.write_uniforms(engine, uniforms)?,
            records: records.clone(),
            record_bytes: records.size(),
        })
    }

    fn write_uniforms(&mut self, engine: &VulkanEngine, uniforms: FrameUniforms) -> VulkanResult<Arc<VkBuffer>> {
        let frame = engine.get_current_frame();
        if self.uniforms.is_none() {
            self.uniforms = Some(UploadBuffer::new(
                engine.device(),
                size_of::<FrameUniforms>() as _,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                "Mesh frame uniforms",
            )?);
        }
        let buffer = self.uniforms.as_mut().unwrap();
        buffer.for_overwrite(frame)?.map()?.write_object(&uniforms, 0);
        Ok(buffer.shared_buffer(frame).clone())
    }

    fn record_size(engine: &VulkanEngine, transform_bytes: usize, draw_bytes: usize) -> VulkanResult<vk::DeviceSize> {
        let bytes = transform_bytes.checked_add(draw_bytes).ok_or_else(Self::overflow)? as vk::DeviceSize;
        if bytes == 0 || bytes > vk::DeviceSize::from(engine.device().dev_info().max_storage_buffer_range) {
            return Err(Self::overflow());
        }
        Ok(bytes)
    }

    fn overflow() -> VkError {
        VkError::invalid_argument(
            "mesh frame upload",
            "records",
            "frame records are empty or exceed the storage buffer range",
        )
    }
}

#[cfg(feature = "scene")]
#[derive(Clone, Copy)]
pub(crate) struct BindlessDraw<'a> {
    pub(crate) set: vk::DescriptorSet,
    pub(crate) materials: &'a VkBuffer,
    pub(crate) draw_records: Option<&'a VkBuffer>,
}

/// Tracks one uninterrupted mesh recording with a fixed target, vertex layout,
/// lighting specialization and optional transmission snapshot.
#[cfg(feature = "scene")]
#[derive(Default)]
pub(crate) struct MeshDrawState {
    pipeline: Option<(MeshPipelineVariant, bool)>,
    front_face: Option<vk::FrontFace>,
    cull_mode: Option<vk::CullModeFlags>,
    bound_table: Option<vk::DescriptorSet>,
}

#[cfg(feature = "scene")]
#[derive(Debug, Default)]
pub(crate) struct IndirectDraws {
    commands: Vec<IndexedIndirectCommand>,
    pub(crate) batches: Vec<IndirectBatch>,
    upload: Option<UploadBuffer>,
}

#[cfg(feature = "scene")]
#[derive(Debug)]
pub(crate) struct IndirectBatch {
    pub(crate) group: usize,
    front_face: vk::FrontFace,
    pub(crate) pipeline: MeshPipelineVariant,
    cull_mode: vk::CullModeFlags,
    pub(crate) samples_snapshot: bool,
    offset: vk::DeviceSize,
    count: u32,
}

#[cfg(feature = "scene")]
impl IndirectBatch {
    /// The matching pipeline, descriptors and geometry must be bound and the
    /// indirect commands must remain valid through submission.
    pub(crate) unsafe fn record(
        &self, device: &VulkanDevice, cmd: vk::CommandBuffer, indirect: vk::Buffer, state: &mut MeshDrawState, target: GraphicsPipelineTarget,
    ) {
        unsafe {
            if state.front_face != Some(self.front_face) {
                device.cmd_set_front_face(cmd, self.front_face);
                state.front_face = Some(self.front_face);
            }
            // Thin architectural surfaces should block skylight from either side.
            let cull = if target.color_format() == crate::engine::offscreen::PROBE_FORMAT {
                vk::CullModeFlags::NONE
            } else {
                self.cull_mode
            };
            if state.cull_mode != Some(cull) {
                device.cmd_set_cull_mode(cmd, cull);
                state.cull_mode = Some(cull);
            }
            device.cmd_draw_indexed_indirect(cmd, indirect, self.offset, self.count, INDEXED_INDIRECT_STRIDE);
        }
    }

    pub(crate) fn draw_range(&self) -> std::ops::Range<u32> {
        let first = (self.offset / u64::from(INDEXED_INDIRECT_STRIDE)) as u32;
        first..first + self.count
    }
}

#[cfg(feature = "scene")]
#[derive(Clone, Copy)]
pub(crate) struct IndirectDraw {
    pub draw: MeshRenderData,
    pub frame_index: u32,
    pub group: usize,
    pub front_face: vk::FrontFace,
}

/// Upload layout for `vk::DrawIndexedIndirectCommand`.
///
/// Ash's type lacks the bytemuck traits required by `MappedMemory::write_slice`.
#[cfg(feature = "scene")]
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct IndexedIndirectCommand {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
}

#[cfg(feature = "scene")]
const INDEXED_INDIRECT_STRIDE: u32 = size_of::<IndexedIndirectCommand>() as u32;

#[cfg(feature = "scene")]
const _: () = assert!(INDEXED_INDIRECT_STRIDE as usize == size_of::<vk::DrawIndexedIndirectCommand>());

#[cfg(feature = "scene")]
impl IndirectDraws {
    pub(crate) fn build(
        &mut self, draws: impl IntoIterator<Item = IndirectDraw>, max_batch_count: std::num::NonZeroU32, has_snapshot: bool,
    ) {
        self.commands.clear();
        self.batches.clear();
        for IndirectDraw {
            draw,
            frame_index,
            group,
            front_face,
        } in draws
        {
            let samples_snapshot = has_snapshot && draw.uses_scene_transmission();
            let pipeline = draw.pipeline_key_for_pass(samples_snapshot);
            let cull_mode = draw.cull_mode;
            // The PBR shader corrects facing per instance for unculled triangles.
            let front_face = if draw.is_double_sided_triangle() {
                vk::FrontFace::COUNTER_CLOCKWISE
            } else {
                front_face
            };
            match self.batches.last_mut() {
                Some(batch)
                    if batch.group == group
                        && batch.front_face == front_face
                        && batch.pipeline == pipeline
                        && batch.cull_mode == cull_mode
                        && batch.samples_snapshot == samples_snapshot
                        && batch.count < max_batch_count.get() =>
                {
                    batch.count += 1;
                }
                _ => self.batches.push(IndirectBatch {
                    group,
                    front_face,
                    pipeline,
                    cull_mode,
                    samples_snapshot,
                    offset: self.commands.len() as vk::DeviceSize * vk::DeviceSize::from(INDEXED_INDIRECT_STRIDE),
                    count: 1,
                }),
            }
            self.commands.push(IndexedIndirectCommand {
                index_count: draw.index_count,
                instance_count: 1,
                first_index: draw.index_offset,
                vertex_offset: draw.vertex_offset as i32,
                first_instance: frame_index,
            });
        }
    }

    pub(crate) fn static_commands(&self, engine: &VulkanEngine) -> VulkanResult<Arc<VkBuffer>> {
        let mut buffer = engine
            .device()
            .allocate_cpu_buffer(size_of_val(self.commands.as_slice()) as u64, vk::BufferUsageFlags::INDIRECT_BUFFER)?;
        buffer.map()?.write_slice(&self.commands, 0);
        Ok(Arc::new(buffer))
    }

    pub(crate) fn counts(&self) -> (usize, usize, usize) {
        let singletons = self.batches.iter().filter(|batch| batch.count == 1).count();
        (self.commands.len(), self.batches.len(), singletons)
    }

    pub(crate) fn transmission_batches(&self) -> impl Iterator<Item = &IndirectBatch> {
        self.batches.iter().filter(|batch| batch.samples_snapshot)
    }

    pub(crate) fn uploaded_commands(&self, frame: u64) -> &Arc<VkBuffer> {
        self.upload.as_ref().expect("indirect draws must be uploaded first").shared_buffer(frame)
    }

    pub(crate) fn command_descriptor(&self, frame: u64) -> vk::DescriptorBufferInfo {
        self.uploaded_commands(frame).descriptor_slice(0, size_of_val(self.commands.as_slice()) as u64)
    }

    pub(crate) fn upload(&mut self, engine: &VulkanEngine, usage: vk::BufferUsageFlags) -> VulkanResult<Arc<VkBuffer>> {
        let frame = engine.get_current_frame();
        let size = size_of_val(self.commands.as_slice()) as vk::DeviceSize;
        let usage = usage | vk::BufferUsageFlags::INDIRECT_BUFFER;
        if usage.contains(vk::BufferUsageFlags::STORAGE_BUFFER) && size > u64::from(engine.device().dev_info().max_storage_buffer_range) {
            return Err(VkError::invalid_argument("transmission patch", "commands", "exceeds storage buffer range"));
        }
        if self.upload.as_ref().is_none_or(|upload| {
            let slot = upload.shared_buffer(frame);
            slot.size() < size || !slot.props().usage.contains(usage)
        }) {
            let capacity = self.commands.capacity() as vk::DeviceSize * vk::DeviceSize::from(INDEXED_INDIRECT_STRIDE);
            self.upload = Some(UploadBuffer::new(
                engine.device(),
                capacity,
                usage,
                "Mesh indexed indirect commands",
            )?);
        }
        let upload = self.upload.as_mut().unwrap();
        upload.for_overwrite(frame)?.map()?.write_slice(&self.commands, 0);
        Ok(Arc::clone(upload.shared_buffer(frame)))
    }
}

#[cfg(feature = "scene")]
impl<V: VertexInput> MeshRenderer<V> {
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
        let pipelines =
            engine
                .mesh_pipelines
                .lock()
                .unwrap()
                .get_pipelines::<V>(engine, pipeline_target, pipeline_keys)?;

        Ok(Self {
            device,
            pipeline_target,
            pipelines,
            geometry,
            cmd_buffers: None,
            frame_upload: MeshFrameUpload::default(),
            identity: Arc::new(()),
            indirect_draws: IndirectDraws::default(),
            model: transform,
        })
    }

    #[cfg(feature = "scene")]
    pub(crate) fn uses_geometry(&self, geometry: &Arc<MeshGeometry<V>>) -> bool {
        Arc::ptr_eq(&self.geometry, geometry)
    }

    pub(crate) fn identity(&self) -> &Arc<()> {
        &self.identity
    }

    pub(crate) fn prepare_frame(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, primitive_indices: impl IntoIterator<Item = u32>,
    ) -> VulkanResult<MeshFrame> {
        self.rebuild_pipeline_for_target(engine, target)?;
        self.frame_upload.clear();
        let transform = self.frame_upload.push_transform(self.model)?;
        for index in primitive_indices {
            self.frame_upload.push_draw(index, transform)?;
        }
        self.frame_upload.upload(engine)
    }

    pub(crate) fn empty_draw(&mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget) -> VulkanResult<DrawPayload> {
        self.command_ring()?.begin_draw_for_target(engine, target)?.finish()
    }

    fn command_ring(&mut self) -> VulkanResult<&mut CmdBufferRing> {
        if self.cmd_buffers.is_none() {
            self.cmd_buffers = Some(CmdBufferRing::new(&self.device)?);
        }
        Ok(self.cmd_buffers.as_mut().unwrap())
    }

    pub(crate) fn front_face(&self) -> vk::FrontFace {
        if Mat3::from(self.model.matrix3).determinant() < 0.0 {
            vk::FrontFace::CLOCKWISE
        } else {
            vk::FrontFace::COUNTER_CLOCKWISE
        }
    }

    /// # Safety
    /// Draw ranges and record indices must address the supplied geometry and shader buffers.
    /// The caller must retain the model resources in the returned payload.
    pub(crate) unsafe fn render_draws<'a>(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, draws: impl Iterator<Item = &'a MeshRenderData> + Clone,
        lighting: MeshLighting<'_>, bindless: BindlessDraw<'_>, frame: &MeshFrame,
    ) -> VulkanResult<DrawPayload>
    where
        V: 'static,
    {
        if draws.clone().any(|draw| !self.pipelines.contains_key(&draw.pipeline_key())) {
            return Err(VkError::invalid_argument(
                "MeshRenderer::render_draws",
                "draws",
                "draw uses a topology, shading, and alpha mode combination without a pipeline",
            ));
        }
        let front_face = self.front_face();
        self.indirect_draws.build(
            draws.zip(0..).map(|(&draw, frame_index)| IndirectDraw {
                draw,
                frame_index,
                group: 0,
                front_face,
            }),
            self.device.dev_info().indirect_draw_limit()?,
            false,
        );
        let indirect_buffer = self.indirect_draws.upload(engine, vk::BufferUsageFlags::empty())?;

        self.command_ring()?;
        let mut recording = self.cmd_buffers.as_mut().unwrap().begin_draw_for_target(engine, target)?;
        let label = self
            .device
            .command_label(recording.command_buffer(), c"Opaque and masked geometry", [0.2, 0.6, 0.4, 1.0]);
        let resources = MeshDrawResources {
            device: &self.device,
            pipelines: &self.pipelines,
            geometry: &self.geometry,
            frame,
            target,
            snapshot: None,
            bindless,
        };
        // SAFETY: The caller validates draws, frame data, and pipeline preparation.
        unsafe {
            resources.record_indirect(
                engine,
                &mut recording,
                &self.indirect_draws.batches,
                &indirect_buffer,
                lighting,
                &mut MeshDrawState::default(),
            )
        }?;
        recording.keep_alive(indirect_buffer);
        drop(label);
        recording.finish()
    }

    /// # Safety
    /// Batches must reference valid draws for this geometry and the supplied frame and model data.
    pub(crate) unsafe fn record_indirect_group(
        &self, engine: &VulkanEngine, recording: &mut RecordingDrawCommands<'_>, target: GraphicsPipelineTarget, pipelines: &MeshPipelines,
        batches: &[IndirectBatch], buffer: &VkBuffer, lighting: MeshLighting<'_>, bindless: BindlessDraw<'_>, frame: &MeshFrame,
        snapshot: Option<&OpaqueSnapshot>, state: &mut MeshDrawState,
    ) -> VulkanResult<()>
    where
        V: 'static,
    {
        let resources = MeshDrawResources {
            device: &self.device,
            pipelines,
            geometry: &self.geometry,
            frame,
            target,
            snapshot,
            bindless,
        };
        // SAFETY: The caller validated the draw records and retains the indirect and model buffers.
        unsafe { resources.record_indirect(engine, recording, batches, buffer, lighting, state) }
    }
}

#[cfg(feature = "scene")]
impl<V: VertexInput + 'static> MeshDrawResources<'_, V> {
    fn bind_draw_pipeline(
        &self, engine: &VulkanEngine, recording: &mut RecordingDrawCommands<'_>, key: MeshPipelineVariant,
        snapshot: Option<&OpaqueSnapshot>, sh_coefficient_count: u32,
    ) -> VulkanResult<()> {
        if let Some(snapshot) = snapshot {
            let pipeline = engine.mesh_pipelines.lock().unwrap().get_pipeline::<V>(engine, self.target, key, true, sh_coefficient_count)?;
            recording.bind_pipeline(&pipeline)?;
            // SAFETY: The frame retains this snapshot and its descriptor pool. Both
            // pipeline layouts share the same object/material sets and push constants.
            unsafe { recording.bind_descriptor_sets(2, slice::from_ref(&snapshot.descriptor), &[]) }
        } else {
            recording.bind_pipeline(&self.pipelines[&key])
        }
    }

    fn bind_draw_resources(
        &self, engine: &VulkanEngine, recording: &mut RecordingDrawCommands<'_>, lighting: MeshLighting<'_>, state: &mut MeshDrawState,
    ) -> VulkanResult<()> {
        let MeshLighting { irradiance, prefiltered, brdf, sh } = lighting;
        let sh = sh.map_or_else(|| engine.default_texture(), |sh| &sh.coefficients);
        let textures = [irradiance, prefiltered, brdf, sh];
        if !Arc::ptr_eq(self.device, engine.device()) || textures.iter().any(|texture| !Arc::ptr_eq(texture.device(), engine.device())) {
            return Err(VkError::invalid_argument(
                "mesh draw recording",
                "engine / environment textures",
                "mesh and textures must belong to the engine device",
            ));
        }
        let draw_records = self.bindless.draw_records.ok_or(VkError::invalid_argument(
            "mesh draw recording",
            "draw records",
            "model has no draw-record buffer",
        ))?;
        recording.bind_vertex_buffer(&self.geometry.vertex_buffer, 0, 0)?;
        if let Some(buffer) = &self.geometry.vertex_pbr_buffer {
            recording.bind_vertex_buffer(buffer, VERTEX_PBR_BINDING, 0)?;
        }
        recording.bind_index_buffer(&self.geometry.index_buffer, 0, self.geometry.index_type)?;
        if let Some(buffer) = &self.geometry.extra_uv_buffer {
            recording.keep_alive(buffer.clone());
        }
        recording.keep_alive(self.frame.uniforms.clone());
        recording.keep_alive(self.frame.records.clone());
        recording.keep_alive(engine.light_buffer.shared_buffer(engine.get_current_frame()).clone());
        for texture in textures {
            recording.keep_alive(texture.storage.clone());
        }
        // All mesh pipelines share the push constant ranges and dynamic viewport state.
        if state.pipeline.is_none() {
            if let Some(snapshot) = self.snapshot {
                recording.push_constant_block(&snapshot.lod_bias())?;
            }
            let rect = if self.target.color_format() == crate::engine::offscreen::PROBE_FORMAT {
                let size = crate::engine::offscreen::PROBE_SIZE;
                vk::Rect2D::default().extent(vk::Extent2D { width: size, height: size })
            } else {
                engine.scene_rect()
            };
            let cmd_buffer = recording.command_buffer();
            unsafe {
                self.device.cmd_set_viewport(cmd_buffer, 0, &[engine.scene_viewport(rect)]);
                self.device.cmd_set_scissor(cmd_buffer, 0, &[rect]);
            }
        }
        unsafe {
            let [obj_buffer_info, frame_record_info] = self.frame.transform_descriptors();
            let light_buffer_info = engine.light_buffer.descriptor(engine);
            // The shader statically uses this binding. Reuse a valid storage descriptor
            // when the mesh has no extra UVs and its draws never read the binding.
            let extra_uv_buffer_info = self
                .geometry
                .extra_uv_buffer
                .as_deref()
                .map_or(light_buffer_info, VkBuffer::descriptor);
            let material_buffer_info = self.bindless.materials.descriptor();
            let draw_buffer_info = draw_records.descriptor();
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
                        .image_info(slice::from_ref(&irradiance.info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&prefiltered.info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(4)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&brdf.info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(5)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(slice::from_ref(&extra_uv_buffer_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(6)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(slice::from_ref(&material_buffer_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(7)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(slice::from_ref(&draw_buffer_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(8)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(slice::from_ref(&frame_record_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(9)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&sh.info)),
                ],
            )?;
            if state.bound_table != Some(self.bindless.set) {
                recording.bind_descriptor_sets(1, slice::from_ref(&self.bindless.set), &[])?;
                state.bound_table = Some(self.bindless.set);
            }
        }
        Ok(())
    }

    /// # Safety
    /// Batches must reference valid commands in `buffer` and use prepared pipelines, geometry and shader data.
    unsafe fn record_indirect(
        &self, engine: &VulkanEngine, recording: &mut RecordingDrawCommands<'_>, batches: &[IndirectBatch], buffer: &VkBuffer,
        lighting: MeshLighting<'_>, state: &mut MeshDrawState,
    ) -> VulkanResult<()> {
        let indirect = buffer.handle();
        let cmd_buffer = recording.command_buffer();
        for (index, batch) in batches.iter().enumerate() {
            let snapshot = self.snapshot.filter(|_| batch.samples_snapshot);
            let key = (batch.pipeline, snapshot.is_some());
            if state.pipeline != Some(key) {
                self.bind_draw_pipeline(engine, recording, batch.pipeline, snapshot, lighting.sh_coefficient_count())?;
            }
            if index == 0 {
                // Geometry and model descriptors can change even when the pipeline does not.
                self.bind_draw_resources(engine, recording, lighting, state)?;
            }
            state.pipeline = Some(key);
            unsafe { batch.record(self.device, cmd_buffer, indirect, state, self.target) };
        }
        Ok(())
    }
}

#[cfg(feature = "scene")]
impl<V: VertexInput> MeshRenderer<V> {
    /// Refresh the mesh pipelines for the current render target. Rendering also does this automatically.
    pub fn rebuild_pipeline(&mut self, engine: &VulkanEngine) -> VulkanResult<()> {
        self.rebuild_pipeline_for_target(engine, GraphicsPipelineTarget::from_engine(engine))
    }

    pub(crate) fn rebuild_pipeline_for_target(&mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget) -> VulkanResult<()> {
        if !Arc::ptr_eq(&self.device, engine.device()) {
            return Err(VkError::invalid_argument(
                "MeshRenderer::rebuild_pipeline",
                "engine",
                "must use the same device as the pipeline",
            ));
        }
        if self.pipeline_target != target {
            self.pipelines = engine.mesh_pipelines.lock().unwrap().get_pipelines::<V>(
                engine,
                target,
                self.pipelines.keys().copied(),
                )?;
            self.pipeline_target = target;
        }
        Ok(())
    }
}

#[cfg(feature = "scene")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct MeshRenderData {
    pub index_offset: u32,
    pub index_count: u32,
    pub vertex_offset: u32,
    pub topology: vk::PrimitiveTopology,
    pub shading: MeshShading,
    pub alpha_mode: MeshAlphaMode,
    pub has_vertex_pbr: bool,
    pub cull_mode: vk::CullModeFlags,
    pub has_transmission: bool,
    pub record_index: u32,
}

#[cfg(feature = "scene")]
impl MeshRenderData {
    pub(crate) fn is_double_sided_triangle(&self) -> bool {
        self.cull_mode == vk::CullModeFlags::NONE
            && matches!(
                self.topology,
                vk::PrimitiveTopology::TRIANGLE_LIST | vk::PrimitiveTopology::TRIANGLE_STRIP | vk::PrimitiveTopology::TRIANGLE_FAN
            )
    }

    pub(crate) fn triangle_count(&self) -> u32 {
        match self.topology {
            vk::PrimitiveTopology::TRIANGLE_LIST => self.index_count / 3,
            vk::PrimitiveTopology::TRIANGLE_STRIP | vk::PrimitiveTopology::TRIANGLE_FAN => self.index_count.saturating_sub(2),
            _ => 0,
        }
    }

    pub(crate) fn uses_scene_transmission(&self) -> bool {
        self.shading == MeshShading::Pbr && self.has_transmission
    }

    pub(crate) fn uses_blending(&self) -> bool {
        self.alpha_mode == MeshAlphaMode::Blend || self.uses_scene_transmission()
    }

    pub(crate) fn has_opaque_transmission(&self) -> bool {
        self.alpha_mode == MeshAlphaMode::Opaque && self.uses_scene_transmission()
    }

    pub(crate) fn pipeline_key(&self) -> MeshPipelineVariant {
        self.pipeline_key_for_pass(false)
    }

    fn pipeline_key_for_pass(&self, samples_snapshot: bool) -> MeshPipelineVariant {
        // Only the fallback blends opaque glass. Snapshot transmission writes depth
        // for opaque coverage, and masked materials always need their discard test.
        let alpha_mode = if !samples_snapshot && self.has_opaque_transmission() {
            MeshAlphaMode::Blend
        } else {
            self.alpha_mode
        };
        MeshPipelineVariant {
            topology: self.topology,
            shading: self.shading,
            alpha_mode,
            blend: if self.uses_blending() {
                MeshBlend::Scene
            } else {
                MeshBlend::Disabled
            },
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

pub use vktest_shared::scene::LightType;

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

#[cfg(feature = "scene")]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct FrameUniforms {
    world_to_clip: Mat4,
    viewport: Vec4,
    view_vector: Vec3,
    num_lights: u32,
    perspective: f32,
    draw_base: u32,
    tone_mapping: crate::tonemap::ToneMapParams,
}

#[cfg(feature = "scene")]
const _: () = {
    assert!(size_of::<[Mat4; 2]>() == 8 * size_of::<[u32; 4]>());
    assert!(std::mem::offset_of!(FrameUniforms, viewport) == 64);
    assert!(std::mem::offset_of!(FrameUniforms, view_vector) == 80);
    assert!(std::mem::offset_of!(FrameUniforms, num_lights) == 92);
    assert!(std::mem::offset_of!(FrameUniforms, perspective) == 96);
    assert!(std::mem::offset_of!(FrameUniforms, draw_base) == 100);
    assert!(std::mem::offset_of!(FrameUniforms, tone_mapping) == 104);
    assert!(size_of::<FrameUniforms>() == 112);
};

#[cfg(feature = "scene")]
impl FrameUniforms {
    fn new(engine: &VulkanEngine, draw_base: u32) -> Self {
        let (view_vector, perspective) = match engine.camera.projection {
            crate::CameraProjection::Perspective { .. } => (engine.camera.position, 1.0),
            crate::CameraProjection::Orthographic { .. } => (engine.camera.rotation * Vec3::Z, 0.0),
        };
        let viewport = engine.scene_viewport(engine.scene_rect());
        Self {
            world_to_clip: engine.view_proj,
            viewport: Vec4::new(viewport.x, viewport.y, viewport.width, viewport.height),
            view_vector,
            num_lights: engine.uploaded_light_count,
            perspective,
            draw_base,
            tone_mapping: engine.output_tone_mapping(),
        }
    }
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

/// Shading overrides and the double-sided flag used by the packed material API.
#[bitfield_struct::bitfield(u32, order = Lsb)]
#[derive(Pod, Zeroable)]
pub struct MaterialShadingFlags {
    pub disable_normal_map: bool,
    pub unlit_base_color_only: bool,
    pub double_sided: bool,
    pub(crate) opaque_transmission: bool,
    #[bits(28)]
    __: u32,
}

/// Shader data resolved for one primitive. Matches DrawRecord in mesh_material.inc.glsl.
#[cfg(feature = "scene")]
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct DrawRecord {
    pub material_index: u32,
    pub uv_sets: PackedUvSets,
    pub extension_uv_sets: PackedExtensionUvSets,
    pub shading_flags: MaterialShadingFlags,
    pub extra_uv_offset: u32,
    pub extra_uv_count: u32,
    pub extra_uv_base_vertex: u32,
}

#[cfg(feature = "scene")]
const _: () = {
    use std::mem::offset_of;

    assert!(offset_of!(DrawRecord, material_index) == 0);
    assert!(offset_of!(DrawRecord, uv_sets) == 4);
    assert!(offset_of!(DrawRecord, extension_uv_sets) == 8);
    assert!(offset_of!(DrawRecord, shading_flags) == 12);
    assert!(offset_of!(DrawRecord, extra_uv_offset) == 16);
    assert!(offset_of!(DrawRecord, extra_uv_count) == 20);
    assert!(offset_of!(DrawRecord, extra_uv_base_vertex) == 24);
    assert!(size_of::<DrawRecord>() == 28);
};

impl PackedExtensionUvSets {
    #[cfg(feature = "scene")]
    pub(crate) fn from_selectors(transmission: u8, thickness: u8) -> VulkanResult<Self> {
        Self::new()
            .with_transmission_checked(transmission)
            .and_then(|sets| sets.with_thickness_checked(thickness))
            .map_err(|_| {
                VkError::invalid_argument(
                    "PackedExtensionUvSets::from_selectors",
                    "UV selectors",
                    "local UV selector exceeds 63",
                )
            })
    }
}

/// Shared material factors. Matches MaterialFactors in mesh_material.inc.glsl.
#[cfg(feature = "scene")]
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct MaterialFactors {
    pub base_color: Vec4,
    pub base_pbr: Vec4,
    pub volume_attenuation: Vec4,
    pub emissive: Vec3,
    pub alpha_cutoff: f32,
    pub transmission_factor: f32,
    pub ior: f32,
    pub thickness_factor: f32,
    _padding: u32,
}

#[cfg(feature = "scene")]
impl From<&crate::model::MaterialDesc> for MaterialFactors {
    fn from(material: &crate::model::MaterialDesc) -> Self {
        Self {
            base_color: material.base_color,
            base_pbr: Vec4::new(
                material.occlusion_strength,
                material.roughness,
                material.metallic,
                material.normal_scale,
            ),
            volume_attenuation: material.attenuation_color.extend(material.attenuation_distance),
            emissive: material.emissive * material.emissive_strength,
            alpha_cutoff: material.alpha_cutoff,
            transmission_factor: material.transmission_factor,
            ior: material.ior,
            thickness_factor: material.thickness_factor,
            _padding: 0,
        }
    }
}

#[cfg(feature = "scene")]
const _: () = {
    use std::mem::offset_of;

    assert!(offset_of!(MaterialFactors, base_color) == 0);
    assert!(offset_of!(MaterialFactors, base_pbr) == 16);
    assert!(offset_of!(MaterialFactors, volume_attenuation) == 32);
    assert!(offset_of!(MaterialFactors, emissive) == 48);
    assert!(offset_of!(MaterialFactors, alpha_cutoff) == 60);
    assert!(offset_of!(MaterialFactors, transmission_factor) == 64);
    assert!(offset_of!(MaterialFactors, ior) == 68);
    assert!(offset_of!(MaterialFactors, thickness_factor) == 72);
    assert!(size_of::<MaterialFactors>() == 80);
};

/// Material and UV data in the original packed layout, available to callers of the glTF conversion API.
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
    #[cfg(feature = "gltf")]
    pub(crate) fn from_desc(
        material: &crate::model::MaterialDesc, uv_sets: PackedUvSets, transmission_uv: u8, thickness_uv: u8,
    ) -> VulkanResult<Self> {
        let extension_uv_sets = PackedExtensionUvSets::from_selectors(transmission_uv, thickness_uv)?;
        let factors = MaterialFactors::from(material);
        let mut data = Self {
            base_color: factors.base_color,
            base_pbr: factors.base_pbr.truncate(),
            normal_scale: factors.base_pbr.w,
            volume_attenuation: factors.volume_attenuation,
            emissive: factors.emissive,
            uv_sets,
            alpha_cutoff: factors.alpha_cutoff,
            transmission_factor: factors.transmission_factor,
            ior: factors.ior,
            thickness_factor: factors.thickness_factor,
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
    pipelines: HashMap<u32, Arc<Pipeline>>,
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
        let bindings = [0, 1].map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(slice::from_ref(&sampler))
        });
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
        let pipeline = Self::create_pipeline(engine, target, &shader, &desc_layout, &push_constants, 0)?;

        let cmd_buffers = CmdBufferRing::new(&device)?;

        Ok(Self {
            device,
            desc_layout,
            push_constants,
            shader,
            pipelines: HashMap::from([(0, Arc::new(pipeline))]),
            pipeline_target: target,
            cmd_buffers,
            lod: 0.0,
        })
    }

    pub fn render(&mut self, engine: &VulkanEngine, cubemap: &Texture) -> VulkanResult<DrawPayload> {
        self.render_for_target(engine, GraphicsPipelineTarget::from_engine(engine), cubemap, None)
    }

    pub(crate) fn render_for_target(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, cubemap: &Texture, sh: Option<&ShIrradiance>,
    ) -> VulkanResult<DrawPayload> {
        cubemap.validate_linear_sampled(engine.device(), vk::ImageViewType::CUBE, "SkyboxRenderer::render", "cubemap")?;
        let pipeline = self.pipeline_for_target(engine, target, sh.map_or(0, |sh| sh.count))?;
        let mut recording = self.cmd_buffers.begin_draw_for_target(engine, target)?;
        let sh = sh.map_or_else(|| engine.default_texture(), |sh| &sh.coefficients);
        recording.keep_alive(cubemap.storage.clone());
        recording.keep_alive(sh.storage.clone());
        recording.bind_pipeline(&pipeline)?;
        let cmd_buffer = recording.command_buffer();

        let far_depth = if engine.reverse_depth { 0.0 } else { 1.0 };
        let rect = engine.scene_rect();
        let aspect = rect.extent.width as f32 / rect.extent.height as f32;
        let params = SkyboxParams {
            viewproj_inv: engine
                .camera
                .skybox_viewproj_inverse(engine.projection, aspect, engine.reverse_depth),
            lod: self.lod,
            exposure_gain: engine.tone_mapping.gain,
            far_depth,
            tone_mapper: engine.tone_mapping.mode,
        };
        unsafe {
            let _label = self.device.command_label(cmd_buffer, c"Skybox", [0.2, 0.4, 0.6, 1.0]);
            self.device.cmd_set_viewport(cmd_buffer, 0, &[engine.scene_viewport(rect)]);
            self.device.cmd_set_scissor(cmd_buffer, 0, &[rect]);
            recording.push_descriptor_set(
                0,
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&cubemap.info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&sh.info)),
                ],
            )?;
            recording.push_constant_block(&params)?;
            self.device.cmd_draw(cmd_buffer, 3, 1, 0, 0);
        }

        recording.finish()
    }

    /// Refresh the pipeline for the current render target. Rendering also does this automatically.
    pub fn rebuild_pipeline(&mut self, engine: &VulkanEngine) -> VulkanResult<()> {
        self.pipeline_for_target(engine, GraphicsPipelineTarget::from_engine(engine), 0)?;
        Ok(())
    }

    fn pipeline_for_target(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, sh_coefficient_count: u32,
    ) -> VulkanResult<Arc<Pipeline>> {
        if !Arc::ptr_eq(&self.device, engine.device()) {
            return Err(VkError::invalid_argument(
                "SkyboxRenderer::rebuild_pipeline",
                "engine",
                "must use the same device as the pipeline",
            ));
        }
        if self.pipeline_target != target {
            self.pipelines.clear();
            self.pipeline_target = target;
        }
        match self.pipelines.entry(sh_coefficient_count) {
            Entry::Occupied(entry) => Ok(entry.get().clone()),
            Entry::Vacant(entry) => {
                let pipeline = Self::create_pipeline(
                    engine,
                    target,
                    &self.shader,
                    &self.desc_layout,
                    &self.push_constants,
                    sh_coefficient_count,
                )?;
                Ok(entry.insert(Arc::new(pipeline)).clone())
            }
        }
    }

    fn create_pipeline(
        engine: &VulkanEngine, target: GraphicsPipelineTarget, shader: &Shader, desc_layout: &vk::DescriptorSetLayout,
        push_constants: &vk::PushConstantRange, sh_coefficient_count: u32,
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
            vk::SpecializationMapEntry {
                constant_id: SH_COEFFICIENT_COUNT_ID,
                offset: (2 * word_size) as u32,
                size: word_size,
            },
        ];
        let values = [
            vk::Bool32::from(FormatInfo::is_srgb(target.color_format())),
            vk::Bool32::from(target.color_format() == crate::engine::HDR_SCENE_FORMAT),
            sh_coefficient_count,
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
    lod: f32,
    exposure_gain: f32,
    far_depth: f32,
    tone_mapper: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "scene")]
    #[test]
    fn visibility_patch_matches_full_instance_upload() {
        let make = |enabled| {
            let mut upload = MeshFrameUpload::default();
            upload.push_instance(Affine3A::IDENTITY, true).unwrap();
            upload.push_instance(Affine3A::from_scale(Vec3::new(-2., 3., 4.)), enabled).unwrap();
            upload.push_draw(5, 8).unwrap();
            let mut bytes = bytemuck::cast_slice::<_, u8>(&upload.transforms).to_vec();
            bytes.extend_from_slice(bytemuck::cast_slice(&upload.draws));
            bytes
        };
        let mut records = make(false);
        let offset = MeshFrameUpload::enabled_offset(1);
        records[offset..offset + 4].copy_from_slice(&1f32.to_ne_bytes());
        assert_eq!(records, make(true));
    }

    #[cfg(feature = "scene")]
    #[test]
    fn indirect_batches_preserve_order_and_split_on_state_or_draw_limit() {
        let opaque = MeshRenderData {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            shading: MeshShading::Pbr,
            alpha_mode: MeshAlphaMode::Opaque,
            cull_mode: vk::CullModeFlags::BACK,
            index_count: 3,
            index_offset: 12,
            vertex_offset: 6,
            has_vertex_pbr: false,
            has_transmission: false,
            record_index: 3,
        };
        let two_sided = MeshRenderData {
            cull_mode: vk::CullModeFlags::NONE,
            ..opaque
        };
        let masked = MeshRenderData {
            alpha_mode: MeshAlphaMode::Mask,
            ..two_sided
        };
        let mut draws = [opaque, opaque, opaque, two_sided, masked, masked, opaque, opaque, opaque];
        for (i, draw) in draws.iter_mut().enumerate() {
            draw.record_index += i as u32 * 2;
        }

        let mut indirect = IndirectDraws::default();
        let limit = std::num::NonZeroU32::new(2).unwrap();
        indirect.build(
            draws.iter().enumerate().map(|(index, &draw)| IndirectDraw {
                draw,
                frame_index: draw.record_index + 1,
                group: usize::from(index >= 7),
                // Mirrored masked triangles can share a batch, but culled triangles cannot.
                front_face: if index == 5 || index == 8 {
                    vk::FrontFace::CLOCKWISE
                } else {
                    vk::FrontFace::COUNTER_CLOCKWISE
                },
            }),
            limit,
            false,
        );
        let ranges: Vec<_> = indirect.batches.iter().map(|batch| (batch.offset, batch.count)).collect();
        assert_eq!(ranges, [(0, 2), (40, 1), (60, 1), (80, 2), (120, 1), (140, 1), (160, 1)]);
        assert_eq!(indirect.batches[2].cull_mode, vk::CullModeFlags::NONE);
        assert_eq!(indirect.batches[3].pipeline, masked.pipeline_key());
        assert_eq!(indirect.batches[3].front_face, vk::FrontFace::COUNTER_CLOCKWISE);
        assert_eq!(indirect.batches[4].pipeline, opaque.pipeline_key());
        assert_eq!(indirect.batches[5].group, 1);
        assert_eq!(indirect.batches[6].front_face, vk::FrontFace::CLOCKWISE);
        for (command, draw) in indirect.commands.iter().zip(draws) {
            assert_eq!(bytemuck::cast::<_, [u32; 5]>(*command), [3, 1, 12, 6, draw.record_index + 1]);
        }

        indirect.build([], limit, false);
        assert!(indirect.commands.is_empty());
        assert!(indirect.batches.is_empty());
    }

    #[cfg(feature = "scene")]
    #[test]
    fn blended_indirect_batches_split_when_snapshot_sampling_changes() {
        let blend = MeshRenderData {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            shading: MeshShading::Pbr,
            alpha_mode: MeshAlphaMode::Blend,
            cull_mode: vk::CullModeFlags::NONE,
            index_count: 3,
            index_offset: 0,
            vertex_offset: 0,
            has_vertex_pbr: false,
            has_transmission: false,
            record_index: 0,
        };
        let transmission = MeshRenderData {
            has_transmission: true,
            ..blend
        };
        assert_eq!(blend.pipeline_key(), transmission.pipeline_key());
        let frame_indices = [6, 2, 9, 1];
        let ordered = |transmission| {
            [blend, transmission, transmission, blend]
                .into_iter()
                .zip(frame_indices)
                .map(|(draw, frame_index)| IndirectDraw {
                    draw,
                    frame_index,
                    group: 0,
                    front_face: if frame_index == 2 {
                        vk::FrontFace::CLOCKWISE
                    } else {
                        vk::FrontFace::COUNTER_CLOCKWISE
                    },
                })
        };
        let mut indirect = IndirectDraws::default();
        let limit = std::num::NonZeroU32::new(4).unwrap();
        indirect.build(ordered(transmission), limit, true);
        let batches: Vec<_> = indirect
            .batches
            .iter()
            .map(|batch| (batch.offset, batch.count, batch.samples_snapshot))
            .collect();
        assert_eq!(batches, [(0, 1, false), (20, 2, true), (60, 1, false)]);
        assert!(indirect.commands.iter().map(|command| command.first_instance).eq(frame_indices));

        for alpha_mode in [MeshAlphaMode::Blend, MeshAlphaMode::Opaque, MeshAlphaMode::Mask] {
            let glass = MeshRenderData {
                alpha_mode,
                ..transmission
            };
            indirect.build(ordered(glass), limit, true);
            assert_eq!(indirect.batches.len(), 3);
            assert_eq!(indirect.batches[1].pipeline.alpha_mode, alpha_mode);
            assert!(indirect.transmission_batches().map(IndirectBatch::draw_range).eq([1..3]));

            indirect.build(ordered(glass), limit, false);
            assert!(indirect.commands.iter().map(|command| command.first_instance).eq(frame_indices));
            assert_eq!(indirect.transmission_batches().count(), 0);
            if alpha_mode == MeshAlphaMode::Mask {
                assert_eq!(indirect.batches.len(), 3);
                assert_eq!(indirect.batches[1].pipeline.alpha_mode, MeshAlphaMode::Mask);
            } else {
                assert_eq!(indirect.counts(), (4, 1, 0));
                assert_eq!(indirect.batches[0].pipeline, blend.pipeline_key());
            }
        }
    }

    #[test]
    fn legacy_material_data_preserves_layout() {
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

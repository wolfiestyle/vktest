use crate::create::{CreateFromInfo, VkOwned};
use crate::device::VulkanDevice;
use crate::engine::VulkanEngine;
use crate::swapchain::Swapchain;
use crate::types::{ErrorDescription, VkError, VulkanResult};
use crate::vertex::VertexInput;
use ash::vk;
use std::slice;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphicsPipelineTarget {
    pub(crate) color_format: vk::Format,
    depth_format: vk::Format,
    samples: vk::SampleCountFlags,
    reverse_depth: bool,
}

impl GraphicsPipelineTarget {
    /// Describe the attachments for pipeline creation and secondary command inheritance.
    /// Use `vk::Format::UNDEFINED` for a pass with no depth attachment.
    pub fn new(color_format: vk::Format, depth_format: vk::Format, samples: vk::SampleCountFlags, reverse_depth: bool) -> Self {
        Self {
            color_format,
            depth_format,
            samples,
            reverse_depth,
        }
    }

    pub fn color_format(self) -> vk::Format {
        self.color_format
    }

    pub fn depth_format(self) -> vk::Format {
        self.depth_format
    }

    pub fn samples(self) -> vk::SampleCountFlags {
        self.samples
    }

    pub fn reverse_depth(self) -> bool {
        self.reverse_depth
    }

    pub(crate) fn from_engine(engine: &VulkanEngine) -> Self {
        Self {
            color_format: engine.swapchain.format,
            depth_format: engine.swapchain.depth_format,
            samples: engine.swapchain.samples,
            reverse_depth: engine.reverse_depth,
        }
    }
}

pub struct Pipeline {
    pub(crate) handle: VkOwned<vk::Pipeline>,
    pub(crate) layout: VkOwned<vk::PipelineLayout>,
    pub(crate) bind_point: vk::PipelineBindPoint,
    pub(crate) graphics_target: Option<GraphicsPipelineTarget>,
    layout_info: PipelineLayoutInfo,
}

impl Pipeline {
    pub fn handle(&self) -> &VkOwned<vk::Pipeline> {
        &self.handle
    }

    pub fn layout(&self) -> &VkOwned<vk::PipelineLayout> {
        &self.layout
    }

    pub(crate) fn layout_info(&self) -> &PipelineLayoutInfo {
        &self.layout_info
    }
}

/// The layout and its non-overlapping push constant updates.
#[derive(Clone)]
pub(crate) struct PipelineLayoutInfo {
    pub(crate) handle: vk::PipelineLayout,
    push_constant_updates: Arc<[vk::PushConstantRange]>,
}

impl PipelineLayoutInfo {
    fn new(handle: vk::PipelineLayout, ranges: &[vk::PushConstantRange]) -> Self {
        Self {
            handle,
            push_constant_updates: push_constant_updates(ranges).into(),
        }
    }

    /// # Safety
    /// The live layout and actively recording command buffer must belong to `device`.
    /// The caller must hold exclusive host access to the command buffer and pool.
    pub(crate) unsafe fn push_constant_block<T: bytemuck::NoUninit>(
        &self, device: &VulkanDevice, commands: vk::CommandBuffer, value: &T, operation: &'static str,
    ) -> VulkanResult<()> {
        let updates = &self.push_constant_updates;
        let (first, last) = updates.first().zip(updates.last()).ok_or(VkError::invalid_argument(
            operation,
            "self",
            "the bound pipeline has no push constant ranges",
        ))?;
        let bytes = bytemuck::bytes_of(value);
        let block_size = (last.offset + last.size - first.offset) as usize;
        if bytes.len() != block_size {
            return Err(VkError::invalid_argument(
                operation,
                "value",
                "size does not match the pipeline block",
            ));
        }
        for update in updates.iter() {
            let start = (update.offset - first.offset) as usize;
            let end = start + update.size as usize;
            // SAFETY: The caller supplies the live layout and active recording. Each update
            // covers bytes declared for exactly these shader stages.
            unsafe { device.cmd_push_constants(commands, self.handle, update.stage_flags, update.offset, &bytes[start..end]) };
        }
        Ok(())
    }
}

fn push_constant_updates(ranges: &[vk::PushConstantRange]) -> Vec<vk::PushConstantRange> {
    if ranges.len() <= 1 {
        return ranges.to_vec();
    }
    let mut boundaries: Vec<_> = ranges.iter().flat_map(|range| [range.offset, range.offset + range.size]).collect();
    boundaries.sort_unstable();
    boundaries.dedup();

    // Between consecutive boundaries the set of shader stages covering each byte is constant.
    let mut updates = Vec::new();
    for segment in boundaries.windows(2) {
        let start = segment[0];
        let end = segment[1];
        let stages = ranges
            .iter()
            .filter(|range| range.offset <= start && start < range.offset + range.size)
            .fold(vk::ShaderStageFlags::empty(), |stages, range| stages | range.stage_flags);
        if !stages.is_empty() {
            updates.push(vk::PushConstantRange::default().stage_flags(stages).offset(start).size(end - start));
        }
    }
    updates
}

#[cfg(test)]
#[test]
fn push_constant_updates_split_overlaps_and_skip_gaps() {
    let vertex = vk::ShaderStageFlags::VERTEX;
    let fragment = vk::ShaderStageFlags::FRAGMENT;
    let compute = vk::ShaderStageFlags::COMPUTE;
    let ranges = [
        vk::PushConstantRange::default().stage_flags(compute).offset(20).size(4),
        vk::PushConstantRange::default().stage_flags(fragment).offset(8).size(8),
        vk::PushConstantRange::default().stage_flags(vertex).offset(4).size(8),
    ];
    let updates: Vec<_> = push_constant_updates(&ranges)
        .iter()
        .map(|range| (range.offset, range.size, range.stage_flags))
        .collect();
    assert_eq!(
        updates,
        [(4, 4, vertex), (8, 4, vertex | fragment), (12, 4, fragment), (20, 4, compute)]
    );
}

impl VkOwned<vk::Pipeline> {
    /// # Safety
    /// The command buffer must be recording on this device and the bind point must
    /// be compatible with this pipeline. Keep the pipeline alive through execution.
    pub unsafe fn cmd_bind(&self, commands: vk::CommandBuffer, bind_point: vk::PipelineBindPoint) {
        unsafe { self.device().cmd_bind_pipeline(commands, bind_point, **self) };
    }
}

impl VkOwned<vk::PipelineLayout> {
    /// # Safety
    /// The command buffer must be recording on this device. The sets, dynamic
    /// offsets and their lifetimes must satisfy `vkCmdBindDescriptorSets`.
    pub unsafe fn cmd_bind_descriptor_sets(
        &self, commands: vk::CommandBuffer, bind_point: vk::PipelineBindPoint, first_set: u32, sets: &[vk::DescriptorSet], offsets: &[u32],
    ) {
        unsafe {
            self.device()
                .cmd_bind_descriptor_sets(commands, bind_point, **self, first_set, sets, offsets)
        };
    }

    /// # Safety
    /// The command buffer must be recording on this device. The set, writes and
    /// referenced resources must satisfy `vkCmdPushDescriptorSetKHR`.
    pub unsafe fn cmd_push_descriptor_set(
        &self, commands: vk::CommandBuffer, bind_point: vk::PipelineBindPoint, set: u32, writes: &[vk::WriteDescriptorSet<'_>],
    ) {
        unsafe {
            self.device()
                .pushdesc_fn()
                .cmd_push_descriptor_set(commands, bind_point, **self, set, writes)
        };
    }

    /// # Safety
    /// The command buffer must be recording on this device. The offset, data and
    /// stages must match this layout's push constant ranges.
    pub unsafe fn cmd_push_constants(&self, commands: vk::CommandBuffer, stages: vk::ShaderStageFlags, offset: u32, data: &[u8]) {
        unsafe { self.device().cmd_push_constants(commands, **self, stages, offset, data) };
    }
}

impl VkOwned<vk::PipelineCache> {
    /// # Safety
    /// The create info and all its handles must be valid for this device.
    unsafe fn create_graphics_pipeline(&self, info: &vk::GraphicsPipelineCreateInfo<'_>) -> VulkanResult<VkOwned<vk::Pipeline>> {
        let result = unsafe { self.device().create_graphics_pipelines(**self, slice::from_ref(info), None) };
        unsafe { self.finish_pipeline_creation(result) }.describe_err("Error creating pipeline")
    }

    /// # Safety
    /// The create info and all its handles must be valid for this device.
    unsafe fn create_compute_pipeline(&self, info: &vk::ComputePipelineCreateInfo<'_>) -> VulkanResult<VkOwned<vk::Pipeline>> {
        let result = unsafe { self.device().create_compute_pipelines(**self, slice::from_ref(info), None) };
        unsafe { self.finish_pipeline_creation(result) }.describe_err("Error creating compute pipeline")
    }

    /// # Safety
    /// The result must come from creating one pipeline on this cache's device.
    unsafe fn finish_pipeline_creation(
        &self, result: Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)>,
    ) -> ash::prelude::VkResult<VkOwned<vk::Pipeline>> {
        match result {
            Ok(pipelines) => Ok(unsafe { VkOwned::from_raw(pipelines[0], self.device()) }),
            Err((pipelines, err)) => {
                for pipeline in pipelines {
                    unsafe { self.device().destroy_pipeline(pipeline, None) };
                }
                Err(err)
            }
        }
    }
}

impl Pipeline {
    #[inline]
    pub fn builder_graphics(shader: &Shader) -> GraphicsPipelineBuilder<'_> {
        GraphicsPipelineBuilder::new(shader)
    }

    #[inline]
    pub fn builder_compute<'a>(shader: vk::ShaderModule) -> ComputePipelineBuilder<'a> {
        ComputePipelineBuilder::new(shader)
    }

    fn create_graphics_pipeline(
        engine: &VulkanEngine, layout: vk::PipelineLayout, params: GraphicsPipelineBuilder, target: GraphicsPipelineTarget,
        output: ColorOutput,
    ) -> VulkanResult<VkOwned<vk::Pipeline>> {
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(params.spec_entries)
            .data(params.spec_data);
        let shader_stages_ci = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(*params.shader.vert)
                .name(c"main")
                .specialization_info(&spec_info),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(*params.shader.frag)
                .name(c"main")
                .specialization_info(&spec_info),
        ];

        let vertex_input_ci = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&params.binding_desc)
            .vertex_attribute_descriptions(&params.attrib_desc);

        let input_assembly_ci = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(params.topology)
            .primitive_restart_enable(false);

        let viewport_state_ci = vk::PipelineViewportStateCreateInfo {
            viewport_count: 1,
            scissor_count: 1,
            ..Default::default()
        };

        let mut dynamic_states = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        if params.dynamic_front_face {
            dynamic_states.push(vk::DynamicState::FRONT_FACE);
        }
        if params.dynamic_cull_mode {
            dynamic_states.push(vk::DynamicState::CULL_MODE);
        }
        let dynamic_state_ci = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let rasterizer_ci = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .line_width(1.0)
            .cull_mode(params.mode.cull_mode())
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE);

        let multisample_ci = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(target.samples)
            .min_sample_shading(1.0);

        let rgba = vk::ColorComponentFlags::RGBA;
        let (mask, blend, dst_alpha) = match output {
            ColorOutput::Scene => (rgba, params.mode.blend_enable(), vk::BlendFactor::ZERO),
            #[cfg(feature = "scene")]
            ColorOutput::Coverage => (rgba, true, vk::BlendFactor::ONE_MINUS_SRC_ALPHA),
            #[cfg(feature = "scene")]
            ColorOutput::Disabled => (vk::ColorComponentFlags::empty(), false, vk::BlendFactor::ZERO),
        };
        let color_attach = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(mask)
            .blend_enable(blend)
            .src_color_blend_factor(vk::BlendFactor::ONE) // premultiplied alpha
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(dst_alpha)
            .alpha_blend_op(vk::BlendOp::ADD);

        let color_blend_ci = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(false)
            .logic_op(vk::LogicOp::COPY)
            .attachments(slice::from_ref(&color_attach));

        let depth_stencil_ci = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(params.mode.depth_test())
            .depth_write_enable(params.mode.depth_write())
            .depth_compare_op(params.mode.depth_compare_op(target.reverse_depth))
            .depth_bounds_test_enable(false)
            .min_depth_bounds(0.0)
            .max_depth_bounds(1.0);

        let mut pipeline_rendering_ci = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(slice::from_ref(&target.color_format))
            .depth_attachment_format(target.depth_format);

        let pipeline_ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&shader_stages_ci)
            .vertex_input_state(&vertex_input_ci)
            .input_assembly_state(&input_assembly_ci)
            .viewport_state(&viewport_state_ci)
            .rasterization_state(&rasterizer_ci)
            .multisample_state(&multisample_ci)
            .color_blend_state(&color_blend_ci)
            .depth_stencil_state(&depth_stencil_ci)
            .dynamic_state(&dynamic_state_ci)
            .layout(layout)
            .push_next(&mut pipeline_rendering_ci);

        unsafe { engine.pipeline_cache.create_graphics_pipeline(&pipeline_ci) }
    }

    fn create_compute_pipeline(
        engine: &VulkanEngine, layout: vk::PipelineLayout, params: ComputePipelineBuilder,
    ) -> VulkanResult<VkOwned<vk::Pipeline>> {
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(params.spec_entries)
            .data(params.spec_data);
        let shader_stages_ci = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(params.shader)
            .name(c"main")
            .specialization_info(&spec_info);

        let pipeline_ci = vk::ComputePipelineCreateInfo::default().stage(shader_stages_ci).layout(layout);

        unsafe { engine.pipeline_cache.create_compute_pipeline(&pipeline_ci) }
    }
}

impl std::fmt::Debug for Pipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pipeline")
            .field("handle", &self.handle)
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}

impl std::ops::Deref for Pipeline {
    type Target = vk::Pipeline;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.handle
    }
}

#[derive(Debug, Clone)]
pub struct GraphicsPipelineBuilder<'a> {
    pub shader: &'a Shader,
    pub desc_layouts: &'a [vk::DescriptorSetLayout],
    pub push_constants: &'a [vk::PushConstantRange],
    pub binding_desc: Vec<vk::VertexInputBindingDescription>,
    pub attrib_desc: Vec<vk::VertexInputAttributeDescription>,
    pub color_format: vk::Format,
    pub depth_format: vk::Format,
    pub mode: PipelineMode,
    pub topology: vk::PrimitiveTopology,
    pub dynamic_front_face: bool,
    pub dynamic_cull_mode: bool,
    pub spec_entries: &'a [vk::SpecializationMapEntry],
    pub spec_data: &'a [u8],
}

impl<'a> GraphicsPipelineBuilder<'a> {
    pub fn new(shader: &'a Shader) -> Self {
        Self {
            shader,
            desc_layouts: &[],
            push_constants: &[],
            binding_desc: vec![],
            attrib_desc: vec![],
            color_format: vk::Format::UNDEFINED,
            depth_format: vk::Format::UNDEFINED,
            mode: PipelineMode::Opaque,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            dynamic_front_face: false,
            dynamic_cull_mode: false,
            spec_entries: &[],
            spec_data: &[],
        }
    }

    pub fn vertex_input<V: VertexInput>(mut self) -> Self {
        self.binding_desc = vec![V::binding_desc(0)];
        self.attrib_desc = V::attr_desc(0);
        self
    }

    pub fn descriptor_layout(mut self, set_layout: &'a vk::DescriptorSetLayout) -> Self {
        self.desc_layouts = slice::from_ref(set_layout);
        self
    }

    pub fn descriptor_layouts(mut self, set_layouts: &'a [vk::DescriptorSetLayout]) -> Self {
        self.desc_layouts = set_layouts;
        self
    }

    pub fn push_constants(mut self, push_constants: &'a [vk::PushConstantRange]) -> Self {
        self.push_constants = push_constants;
        self
    }

    pub fn render_to_swapchain(mut self, swapchain: &Swapchain) -> Self {
        self.color_format = swapchain.format;
        self.depth_format = swapchain.depth_format;
        self
    }

    pub fn mode(mut self, mode: PipelineMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn topology(mut self, topology: vk::PrimitiveTopology) -> Self {
        self.topology = topology;
        self
    }

    /// Require the caller to set the front face before drawing with this pipeline.
    pub fn dynamic_front_face(mut self) -> Self {
        self.dynamic_front_face = true;
        self
    }

    /// Require the caller to set the cull mode before drawing with this pipeline.
    pub fn dynamic_cull_mode(mut self) -> Self {
        self.dynamic_cull_mode = true;
        self
    }

    pub fn spec_constants(mut self, entries: &'a [vk::SpecializationMapEntry], data: &'a [u8]) -> Self {
        self.spec_entries = entries;
        self.spec_data = data;
        self
    }

    /// # Safety
    /// Shader modules and descriptor layouts must be live on the engine device. All layout,
    /// specialization and pipeline state must satisfy Vulkan valid usage for that device and shaders.
    pub unsafe fn build(self, engine: &VulkanEngine) -> VulkanResult<Pipeline> {
        let target = GraphicsPipelineTarget::new(self.color_format, self.depth_format, engine.swapchain.samples, engine.reverse_depth);
        // SAFETY: The caller supplies valid pipeline inputs compatible with this target.
        unsafe { self.build_for_target(engine, target) }
    }

    /// Build for the supplied attachment formats and sample count.
    ///
    /// # Safety
    /// The requirements of [Self::build] apply, including compatibility with this target.
    pub unsafe fn build_for_target(self, engine: &VulkanEngine, target: GraphicsPipelineTarget) -> VulkanResult<Pipeline> {
        // SAFETY: Same layout and shader requirements as the caller.
        unsafe { self.build_with_color_output(engine, target, ColorOutput::Scene) }
    }

    /// The caller must satisfy the requirements of `build_for_target` with this color output.
    pub(crate) unsafe fn build_with_color_output(
        self, engine: &VulkanEngine, target: GraphicsPipelineTarget, output: ColorOutput,
    ) -> VulkanResult<Pipeline> {
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(self.desc_layouts)
            .push_constant_ranges(self.push_constants);
        // SAFETY: The slices supply both counts and the caller guarantees valid layout inputs.
        let layout = unsafe { info.create_owned(&engine.device) }?;
        let layout_info = PipelineLayoutInfo::new(*layout, self.push_constants);
        let handle = Pipeline::create_graphics_pipeline(engine, *layout, self, target, output)?;
        Ok(Pipeline {
            handle,
            layout,
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            graphics_target: Some(target),
            layout_info,
        })
    }
}

pub struct ComputePipelineBuilder<'a> {
    pub shader: vk::ShaderModule,
    pub desc_layouts: &'a [vk::DescriptorSetLayout],
    pub push_constants: &'a [vk::PushConstantRange],
    pub spec_entries: &'a [vk::SpecializationMapEntry],
    pub spec_data: &'a [u8],
}

impl<'a> ComputePipelineBuilder<'a> {
    pub fn new(shader: vk::ShaderModule) -> Self {
        Self {
            shader,
            desc_layouts: &[],
            push_constants: &[],
            spec_entries: &[],
            spec_data: &[],
        }
    }

    pub fn descriptor_layout(mut self, set_layout: &'a vk::DescriptorSetLayout) -> Self {
        self.desc_layouts = slice::from_ref(set_layout);
        self
    }

    pub fn descriptor_layouts(mut self, set_layouts: &'a [vk::DescriptorSetLayout]) -> Self {
        self.desc_layouts = set_layouts;
        self
    }

    pub fn push_constants(mut self, push_constants: &'a [vk::PushConstantRange]) -> Self {
        self.push_constants = push_constants;
        self
    }

    pub fn spec_constants(mut self, entries: &'a [vk::SpecializationMapEntry], data: &'a [u8]) -> Self {
        self.spec_entries = entries;
        self.spec_data = data;
        self
    }

    /// # Safety
    /// Shader modules and descriptor layouts must be live on the engine device. All layout,
    /// specialization and pipeline state must satisfy Vulkan valid usage for that device and shaders.
    pub unsafe fn build(self, engine: &VulkanEngine) -> VulkanResult<Pipeline> {
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(self.desc_layouts)
            .push_constant_ranges(self.push_constants);
        // SAFETY: The slices supply both counts and the caller guarantees valid layout inputs.
        let layout = unsafe { info.create_owned(&engine.device) }?;
        let layout_info = PipelineLayoutInfo::new(*layout, self.push_constants);
        let handle = Pipeline::create_compute_pipeline(engine, *layout, self)?;
        Ok(Pipeline {
            handle,
            layout,
            bind_point: vk::PipelineBindPoint::COMPUTE,
            graphics_target: None,
            layout_info,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ColorOutput {
    Scene,
    #[cfg(feature = "scene")]
    Coverage,
    #[cfg(feature = "scene")]
    Disabled,
}

#[derive(Debug, Clone, Copy)]
pub enum PipelineMode {
    Opaque,
    Transparent,
    Background,
    Overlay,
    Fullscreen,
}

impl PipelineMode {
    fn depth_test(self) -> bool {
        !matches!(self, Self::Overlay | Self::Fullscreen)
    }

    fn depth_write(self) -> bool {
        matches!(self, Self::Opaque)
    }

    fn depth_compare_op(self, rev_depth: bool) -> vk::CompareOp {
        match self {
            Self::Opaque | Self::Transparent if rev_depth => vk::CompareOp::GREATER,
            Self::Opaque | Self::Transparent => vk::CompareOp::LESS,
            Self::Background => vk::CompareOp::EQUAL,
            Self::Overlay | Self::Fullscreen => vk::CompareOp::ALWAYS,
        }
    }

    fn cull_mode(self) -> vk::CullModeFlags {
        match self {
            Self::Background | Self::Overlay | Self::Fullscreen => vk::CullModeFlags::NONE,
            _ => vk::CullModeFlags::BACK,
        }
    }

    fn blend_enable(self) -> bool {
        matches!(self, Self::Transparent | Self::Overlay)
    }
}

#[derive(Debug)]
pub struct Shader {
    vert: VkOwned<vk::ShaderModule>,
    frag: VkOwned<vk::ShaderModule>,
}

impl Shader {
    /// # Safety
    /// Both slices must contain valid SPIR-V modules using capabilities enabled on this device.
    pub unsafe fn new(device: &Arc<VulkanDevice>, vert_spv: &[u32], frag_spv: &[u32]) -> VulkanResult<Self> {
        let info = vk::ShaderModuleCreateInfo::default().code(vert_spv);
        // SAFETY: The slice supplies the pointer and size; the caller guarantees shader validity.
        let vert = unsafe { info.create_owned(device) }?;
        let info = vk::ShaderModuleCreateInfo::default().code(frag_spv);
        // SAFETY: The slice supplies the pointer and size; the caller guarantees shader validity.
        let frag = unsafe { info.create_owned(device) }?;
        Ok(Self { vert, frag })
    }

    pub fn vert(&self) -> vk::ShaderModule {
        *self.vert
    }

    pub fn frag(&self) -> vk::ShaderModule {
        *self.frag
    }
}

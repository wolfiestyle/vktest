use super::{DrawPayload, VulkanEngine};
use crate::create::VkOwned;
use crate::device::VkImage;
use crate::pipeline::GraphicsPipelineTarget;
use ash::vk;
use std::sync::Arc;

struct Attachment {
    // Drop the view before its image.
    view: VkOwned<vk::ImageView>,
    image: VkImage,
}

pub(crate) struct HdrTarget {
    pub(crate) target: GraphicsPipelineTarget,
    extent: vk::Extent2D,
    color: Attachment,
    msaa: Option<Attachment>,
    depth: Attachment,
}

pub(crate) struct CompositeFrame {
    pub(crate) scene: Arc<HdrTarget>,
    pub(crate) draws: Vec<DrawPayload>,
}

pub(crate) fn presentation_target(engine: &VulkanEngine) -> GraphicsPipelineTarget {
    GraphicsPipelineTarget::new(engine.swapchain.format, vk::Format::UNDEFINED, vk::SampleCountFlags::TYPE_1, false)
}

impl HdrTarget {
    pub(super) fn render_area(&self) -> vk::Rect2D {
        vk::Rect2D::default().extent(self.extent)
    }

    pub(super) fn color_attachment(&self, clear: Option<[f32; 4]>) -> vk::RenderingAttachmentInfo<'_> {
        let clear = clear.map_or([0.0, 0.0, 0.0, 1.0], |[r, g, b, a]| {
            [inverse_tonemap(r), inverse_tonemap(g), inverse_tonemap(b), a]
        });
        crate::swapchain::rendering_color_attachment(*self.color.view, self.msaa.as_ref().map(|msaa| *msaa.view), Some(clear))
    }

    pub(super) fn depth_attachment(&self) -> vk::RenderingAttachmentInfo<'_> {
        crate::swapchain::rendering_depth_attachment(*self.depth.view, self.target.reverse_depth())
    }

    /// The submitting frame slot has completed, so all previous accesses to these images are finished.
    pub(super) unsafe fn begin_rendering(&self, commands: vk::CommandBuffer) {
        let color = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        unsafe {
            self.color.image.cmd_transition_layout(commands, vk::ImageLayout::UNDEFINED, color);
            if let Some(msaa) = &self.msaa {
                msaa.image.cmd_transition_layout(commands, vk::ImageLayout::UNDEFINED, color);
            }
            self.depth.image.cmd_transition_layout(
                commands,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            );
        }
    }

    /// Publish the single-sampled color attachment after the HDR rendering scope ends.
    pub(super) unsafe fn finish_rendering(&self, commands: vk::CommandBuffer) {
        unsafe {
            self.color.image.cmd_transition_layout(
                commands,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
    }
}

fn inverse_tonemap(color: f32) -> f32 {
    // Match inverseTonemapReinhard in tonemap.inc.glsl.
    let color = color.clamp(0.0, 1.0);
    let b = 1.0 - color;
    2.0 * color / (b + (b * b + 4.0 * color / 9.0).sqrt())
}

#[cfg(feature = "scene")]
pub(crate) use compositor::HdrCompositor;

#[cfg(feature = "scene")]
mod compositor {
    use super::*;
    use crate::create::CreateFromInfo;
    use crate::device::ImageParams;
    use crate::engine::{HDR_SCENE_FORMAT, QUEUE_DEPTH};
    use crate::{CmdBufferRing, FormatInfo, Pipeline, PipelineMode, SamplerOptions, Shader, VkError, VulkanResult};
    use gpu_allocator::MemoryLocation;
    use inline_spirv::include_spirv;
    use std::slice;

    const HDR_OUTPUT_USAGE: vk::ImageUsageFlags =
        vk::ImageUsageFlags::from_raw(vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw() | vk::ImageUsageFlags::SAMPLED.as_raw());

    fn sample_counts(engine: &VulkanEngine, usage: vk::ImageUsageFlags) -> VulkanResult<vk::SampleCountFlags> {
        match engine
            .device
            .image_format_limits(HDR_SCENE_FORMAT, usage, vk::ImageCreateFlags::empty())
        {
            Ok(limits) => Ok(limits.sample_counts),
            Err(VkError::InvalidArgument { .. }) => Ok(vk::SampleCountFlags::empty()),
            Err(error) => Err(error),
        }
    }

    impl Attachment {
        fn new(
            engine: &VulkanEngine, extent: vk::Extent2D, format: vk::Format, samples: vk::SampleCountFlags, usage: vk::ImageUsageFlags,
        ) -> VulkanResult<Self> {
            let params = ImageParams {
                width: extent.width,
                height: extent.height,
                format,
                samples,
                ..Default::default()
            };
            let image = engine
                .device
                .allocate_image(params, vk::ImageCreateFlags::empty(), usage, MemoryLocation::GpuOnly)?;
            // SAFETY: These are single-layer 2D attachments. Attachment drops the view first.
            let view = unsafe { image.create_view(vk::ImageViewType::TYPE_2D) }?;
            Ok(Self { view, image })
        }
    }

    impl HdrTarget {
        fn new(engine: &VulkanEngine, target: GraphicsPipelineTarget, extent: vk::Extent2D) -> VulkanResult<Self> {
            let color = Attachment::new(
                engine,
                extent,
                target.color_format(),
                vk::SampleCountFlags::TYPE_1,
                HDR_OUTPUT_USAGE,
            )?;
            let msaa = (target.samples() != vk::SampleCountFlags::TYPE_1)
                .then(|| {
                    Attachment::new(
                        engine,
                        extent,
                        target.color_format(),
                        target.samples(),
                        vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    )
                })
                .transpose()?;
            let depth = Attachment::new(
                engine,
                extent,
                target.depth_format(),
                target.samples(),
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            )?;
            Ok(Self {
                target,
                extent,
                color,
                msaa,
                depth,
            })
        }
    }

    pub(crate) struct HdrCompositor {
        targets: [Option<Arc<HdrTarget>>; QUEUE_DEPTH],
        pub(crate) supported_samples: vk::SampleCountFlags,
        layout: VkOwned<vk::DescriptorSetLayout>,
        shader: Shader,
        pipeline: Option<(GraphicsPipelineTarget, Arc<Pipeline>)>,
        commands: CmdBufferRing,
    }

    impl HdrCompositor {
        pub(crate) fn new_if_supported(engine: &VulkanEngine, samples: vk::SampleCountFlags) -> VulkanResult<Option<Self>> {
            let format = engine.device.find_supported_format(
                &[HDR_SCENE_FORMAT],
                vk::ImageTiling::OPTIMAL,
                vk::FormatFeatureFlags::COLOR_ATTACHMENT
                    | vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE,
            );
            if matches!(&format, Err(VkError::NoSupportedFormat { .. })) {
                return Ok(None);
            }
            format?;
            let supported_samples = sample_counts(engine, vk::ImageUsageFlags::COLOR_ATTACHMENT)?;
            if !supported_samples.contains(samples) || !sample_counts(engine, HDR_OUTPUT_USAGE)?.contains(vk::SampleCountFlags::TYPE_1) {
                return Ok(None);
            }
            let sampler = engine.get_sampler(SamplerOptions::from(vk::Filter::NEAREST))?;
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(slice::from_ref(&sampler))];
            let info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                .bindings(&bindings);
            // SAFETY: The bindings supply the count and the sampler belongs to the engine device.
            let layout = unsafe { info.create_owned(&engine.device) }?;
            // SAFETY: Both modules are compiled from the engine's fullscreen shaders.
            let shader = unsafe {
                Shader::new(
                    &engine.device,
                    include_spirv!("src/shaders/fullscreen.vert.glsl", vert, glsl),
                    include_spirv!("src/shaders/composite.frag.glsl", frag, glsl),
                )
            }?;
            Ok(Some(Self {
                targets: Default::default(),
                supported_samples,
                layout,
                shader,
                pipeline: None,
                commands: CmdBufferRing::new(&engine.device)?,
            }))
        }

        pub(crate) fn record(&mut self, engine: &VulkanEngine) -> VulkanResult<CompositeFrame> {
            let slot = &mut self.targets[(engine.get_current_frame() % QUEUE_DEPTH as u64) as usize];
            let extent = engine.swapchain.extent;
            let scene_target = GraphicsPipelineTarget::new(
                HDR_SCENE_FORMAT,
                engine.swapchain.depth_format,
                engine.swapchain.samples,
                engine.reverse_depth,
            );
            if slot
                .as_ref()
                .is_none_or(|frame| frame.extent != extent || frame.target != scene_target)
            {
                *slot = Some(Arc::new(HdrTarget::new(engine, scene_target, extent)?));
            }
            let scene = Arc::clone(slot.as_ref().unwrap());
            let target = presentation_target(engine);
            if self.pipeline.as_ref().is_none_or(|(cached, _)| *cached != target) {
                let entries = [vk::SpecializationMapEntry {
                    constant_id: 0,
                    offset: 0,
                    size: size_of::<vk::Bool32>(),
                }];
                let srgb = vk::Bool32::from(FormatInfo::is_srgb(target.color_format()));
                let builder = Pipeline::builder_graphics(&self.shader)
                    .descriptor_layout(&self.layout)
                    .spec_constants(&entries, bytemuck::bytes_of(&srgb))
                    .mode(PipelineMode::Fullscreen);
                // SAFETY: The shaders and layout are live on the device and match this color-only target.
                self.pipeline = Some((target, Arc::new(unsafe { builder.build_for_target(engine, target) }?)));
            }
            let mut draw = self.commands.begin_draw_for_target(engine, target)?;
            draw.bind_pipeline(&self.pipeline.as_ref().unwrap().1)?;
            draw.keep_alive(scene.clone());
            let cmd = draw.command_buffer();
            let image = vk::DescriptorImageInfo::default()
                .image_view(*scene.color.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            // SAFETY: The draw retains the image and pipeline. The primary transitions the
            // resolved color before executing this payload in the presentation rendering scope.
            unsafe {
                engine.device.cmd_set_viewport(cmd, 0, &[engine.swapchain.viewport()]);
                engine.device.cmd_set_scissor(cmd, 0, &[engine.swapchain.extent_rect()]);
                draw.push_descriptor_set(
                    0,
                    &[vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&image))],
                )?;
                engine.device.cmd_draw(cmd, 3, 1, 0, 0);
            }
            Ok(CompositeFrame {
                scene,
                draws: vec![draw.finish()?],
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::inverse_tonemap;

    #[test]
    fn hdr_clear_preserves_display_color_after_tone_mapping() {
        for color in [0.0, 0.02, 0.18, 0.5, 1.0] {
            let hdr = inverse_tonemap(color);
            let output = hdr * (hdr / 9.0 + 1.0) / (1.0 + hdr);
            assert!((output - color).abs() < 1.0e-6);
        }
    }
}

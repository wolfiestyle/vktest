//! Consume opaque-depth visibility before the first snapshot redraw or resolve.
#[cfg(feature = "scene")]
use super::VulkanEngine;
#[cfg(feature = "scene")]
use crate::create::CreateFromInfo;
use crate::create::VkOwned;
use crate::device::{ComputeRecording, VkBuffer, VulkanDevice};
use crate::{Pipeline, VulkanResult};
use ash::vk;
#[cfg(feature = "scene")]
use inline_spirv::include_spirv;
use std::slice;

/// The detection and blend payloads retain these frame-local descriptor ranges.
pub(crate) struct TransmissionCommands {
    pub(crate) indices: vk::DescriptorBufferInfo,
    pub(crate) late: vk::DescriptorBufferInfo,
    pub(crate) redraw: Option<vk::DescriptorBufferInfo>,
}

impl TransmissionCommands {
    fn parameters(&self, extent: vk::Extent2D, levels: u32) -> [u32; 5] {
        // Ranges cover only this frame's uploaded data, excluding spare capacity.
        // The first word is the visibility result for the frame completion callback.
        let transmission_count = self.indices.range / size_of::<u32>() as u64 - 1;
        let redraw_count = self
            .redraw
            .map_or(0, |b| b.range / size_of::<vk::DrawIndexedIndirectCommand>() as u64);
        [transmission_count as u32, redraw_count as u32, extent.width, extent.height, levels]
    }
}

pub(super) struct PatchPipeline {
    pipeline: Pipeline,
    _layout: VkOwned<vk::DescriptorSetLayout>,
}

impl PatchPipeline {
    #[cfg(feature = "scene")]
    pub(super) fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        let bindings = [0, 1, 2, 3].map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<[u32; 5]>() as u32);
        let code = include_spirv!("src/shaders/transmission_patch.comp.glsl", comp, glsl);
        // SAFETY: The shader uses four storage bindings and five scalar push constants.
        unsafe {
            let layout = info.create_owned(engine.device())?;
            let shader = vk::ShaderModuleCreateInfo::default().code(code).create_owned(engine.device())?;
            let pipeline = Pipeline::builder_compute(*shader)
                .descriptor_layout(&layout)
                .push_constants(&[range])
                .build(engine)?;
            Ok(Self { pipeline, _layout: layout })
        }
    }

    /// The detector has finished recording and all descriptor ranges are retained
    /// by the frame. The dispatch buffer must fit every mip of this snapshot.
    pub(super) unsafe fn record(
        &self, device: &VulkanDevice, cmd: vk::CommandBuffer, visibility: &VkBuffer, commands: &TransmissionCommands, extent: vk::Extent2D,
        levels: u32,
    ) -> VulkanResult<()> {
        let _label = device.command_label(cmd, c"Patch transmission commands", [0.35, 0.65, 0.70, 1.0]);
        // A fully hidden frame only has the fill. Wait for both possible producers
        // and the detector's indirect command reads before overwriting instance counts.
        let ready = vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT,
            )
            .src_access_mask(
                vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::INDIRECT_COMMAND_READ,
            )
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE);
        let patched = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::HOST_READ);
        let buffers = [
            visibility.descriptor(),
            commands.indices,
            commands.late,
            // A zero redraw count leaves this binding unused.
            commands.redraw.unwrap_or(commands.late),
        ];
        let writes = [0, 1, 2, 3].map(|binding| {
            vk::WriteDescriptorSet::default()
                .dst_binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(slice::from_ref(&buffers[binding as usize]))
        });
        unsafe {
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[ready]));
            let mut compute = ComputeRecording::new(device, cmd);
            compute.bind_pipeline(&self.pipeline)?;
            compute.push_constant_block(&commands.parameters(extent, levels))?;
            compute.push_descriptor_set(0, &writes)?;
            compute.dispatch([1, 1, 1])?;
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[patched]));
        }
        Ok(())
    }
}

pub(super) fn dispatch_offset(level: u32) -> vk::DeviceSize {
    size_of::<u32>() as u64 + u64::from(level) * size_of::<vk::DispatchIndirectCommand>() as u64
}

#[test]
fn patch_counts_exclude_ordinary_late_blends_and_inactive_redraws() {
    let mut commands = TransmissionCommands {
        indices: vk::DescriptorBufferInfo::default().range((1 + 3) * 4),
        late: vk::DescriptorBufferInfo::default().range(5 * 20),
        redraw: Some(vk::DescriptorBufferInfo::default().range(2 * 20)),
    };
    let extent = vk::Extent2D { width: 801, height: 451 };
    assert_eq!(commands.parameters(extent, 10), [3, 2, 801, 451, 10]);
    commands.redraw = None;
    assert_eq!(commands.parameters(extent, 10), [3, 0, 801, 451, 10]);
}

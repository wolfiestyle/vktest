use super::*;
use crate::renderer::{SH_COEFFICIENT_COUNT_ID, ShIrradiance};

/// Representation baked for the diffuse component of an environment light.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum DiffuseIrradiance {
    Cubemap,
    /// Nine RGB coefficients for bands 0–2, with compact hotspots evaluated separately.
    #[default]
    Sh2,
    /// Eighteen RGB coefficients for bands 0–2 and 4, with compact hotspots evaluated separately.
    Sh4,
}

impl DiffuseIrradiance {
    /// All supported diffuse irradiance representations.
    pub const ALL: [Self; 3] = [Self::Cubemap, Self::Sh2, Self::Sh4];
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BakeParams {
    groups_per_layer: u32,
    projection: u32,
    pass: u32,
}

#[repr(u32)]
enum BakePass {
    MeasureLuminance,
    ReduceLuminance,
    Project,
    Reduce,
}

impl Baker {
    pub(crate) fn project_diffuse_irradiance(
        engine: &VulkanEngine, source: &Texture, panorama: Option<PanoramaProjection>, mode: DiffuseIrradiance,
    ) -> VulkanResult<ShIrradiance> {
        let started = Instant::now();
        let device = engine.device();
        let count = match mode {
            DiffuseIrradiance::Cubemap => unreachable!("SH projection requires a coefficient count"),
            DiffuseIrradiance::Sh2 => 9,
            DiffuseIrradiance::Sh4 => 18,
        };
        let projection = match panorama {
            None => 0,
            Some(PanoramaProjection::Legacy) => 1,
            Some(PanoramaProjection::OpenExr) => 2,
        };
        source.validate_linear_sampled(
            device,
            if panorama.is_some() {
                vk::ImageViewType::TYPE_2D
            } else {
                vk::ImageViewType::CUBE
            },
            "Baker::project_diffuse_irradiance",
            "source",
        )?;
        let props = source.image().props();
        let texels_per_layer = u64::from(props.width) * u64::from(props.height);
        let groups_per_layer = texels_per_layer.div_ceil(1024).clamp(1, 4096) as u32;
        // Store hotspot energy and direction after the sky coefficients. The partials also keep SH for the excess.
        let output_count = count + 2;
        let partial_count = output_count + count;
        // The final vec4 stores the brightness threshold shared by all projection workgroups.
        let partials = device.allocate_gpu_buffer(
            (u64::from(groups_per_layer * props.layers * partial_count) + 1) * 16,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let source_view = source.array_view()?;
        let source_info = source.info.image_view(*source_view);
        let partial_info = partials.descriptor();
        let mut coefficients = Texture::new_empty_with_name(
            device,
            ImageParams {
                width: output_count,
                height: 1,
                format: vk::Format::R32G32B32A32_SFLOAT,
                ..Default::default()
            },
            vk::ImageCreateFlags::empty(),
            None,
            Some("Diffuse irradiance SH"),
        )?;

        let sampler = engine.get_sampler(vk::Filter::NEAREST.into())?;
        let kinds = [
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_IMAGE,
        ];
        let bindings = std::array::from_fn::<_, 3, _>(|index| {
            let binding = vk::DescriptorSetLayoutBinding::default()
                .binding(index as u32)
                .descriptor_type(kinds[index])
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE);
            if index == 0 {
                binding.immutable_samplers(slice::from_ref(&sampler))
            } else {
                binding
            }
        });
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        let shader_info = vk::ShaderModuleCreateInfo::default().code(include_spirv!("src/shaders/irradiance_sh.comp.glsl", comp, glsl));
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<BakeParams>() as u32);
        // SAFETY: The descriptor bindings and constant range match the bundled shader.
        let (layout, shader) = unsafe { (layout_info.create_owned(device)?, shader_info.create_owned(device)?) };
        let coefficient_count = vk::SpecializationMapEntry::default()
            .constant_id(SH_COEFFICIENT_COUNT_ID)
            .size(size_of::<u32>());
        let builder = Pipeline::builder_compute(*shader)
            .descriptor_layout(&layout)
            .push_constants(slice::from_ref(&push_range))
            .spec_constants(slice::from_ref(&coefficient_count), bytemuck::bytes_of(&count));
        // SAFETY: The layout, shader and immutable sampler belong to this device.
        let pipeline = unsafe { builder.build(engine) }?;

        let mut commands = device.begin_one_time_commands()?;
        let cmd_buffer = commands.buffer();
        let label = device.command_label(cmd_buffer, c"Bake diffuse irradiance SH", BAKE_LABEL_COLOR);
        // SAFETY: The recording is exclusive and the resource bindings remain live until submission completes.
        unsafe {
            coefficients.transition_layout(cmd_buffer, vk::ImageLayout::GENERAL);
            let mut compute = commands.compute();
            compute.bind_pipeline(&pipeline)?;
            compute.push_descriptor_set(
                0,
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .descriptor_type(kinds[0])
                        .image_info(slice::from_ref(&source_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(1)
                        .descriptor_type(kinds[1])
                        .buffer_info(slice::from_ref(&partial_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(2)
                        .descriptor_type(kinds[2])
                        .image_info(slice::from_ref(&coefficients.info)),
                ],
            )?;
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            let tile_groups = [groups_per_layer, 1, props.layers];
            let passes = [
                (BakePass::MeasureLuminance, tile_groups),
                (BakePass::ReduceLuminance, [1, 1, 1]),
                (BakePass::Project, tile_groups),
                (BakePass::Reduce, [output_count, 1, 1]),
            ];
            for (index, (pass, groups)) in passes.into_iter().enumerate() {
                if index != 0 {
                    device.cmd_pipeline_barrier(
                        cmd_buffer,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    );
                }
                compute.push_constant_block(&BakeParams { groups_per_layer, projection, pass: pass as u32 })?;
                compute.dispatch(groups)?;
            }
            coefficients.transition_layout(cmd_buffer, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        }
        drop(label);
        commands.submit_and_wait()?;
        tracing::info!(elapsed = ?started.elapsed(), ?mode, "Generated diffuse irradiance coefficients with hotspot detection");
        Ok(ShIrradiance { coefficients, count })
    }
}

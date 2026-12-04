use crate::create::{CreateFromInfo, VkOwned};
use crate::device::{ImageParams, VulkanDevice};
use crate::engine::{SamplerOptions, VulkanEngine};
use crate::pipeline::Pipeline;
use crate::texture::Texture;
use crate::types::*;
use ash::vk;
use inline_spirv::include_spirv;
use std::mem::size_of;
use std::slice;
use std::sync::Arc;

pub struct Baker {
    device: Arc<VulkanDevice>,
    irrmap_pipeline: Pipeline,
    _irrmap_desc_layout: VkOwned<vk::DescriptorSetLayout>,
    prefilter_pipeline: Pipeline,
    _prefilter_desc_layout: VkOwned<vk::DescriptorSetLayout>,
    brdf_pipeline: Pipeline,
    _brdf_desc_layout: VkOwned<vk::DescriptorSetLayout>,
    eq2cube_pipeline: Pipeline,
    _eq2cube_desc_layout: VkOwned<vk::DescriptorSetLayout>,
}

const IRRMAP_SIZE: u32 = 32;
const IRRMAP_WG: u32 = IRRMAP_SIZE / 16;
const PREFILTERED_SIZE: u32 = 256;
const PREFILTERED_WG: u32 = PREFILTERED_SIZE / 8;
const PREFILTERED_MIP_LEVELS: u32 = PREFILTERED_SIZE.ilog2() + 1;
const BRDFLUT_SIZE: u32 = 256;
const BRDFLUT_WG: u32 = BRDFLUT_SIZE / 16;
const EQ2CUBE_WG_SIZE: u32 = 16;
const BAKE_LABEL_COLOR: [f32; 4] = [0.55, 0.35, 0.75, 1.0];

impl Baker {
    pub fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        let (irrmap_pipeline, irrmap_desc_layout) = Self::create_irrmap_pipeline(engine)?;
        let (prefilter_pipeline, prefilter_desc_layout) = Self::create_prefilter_pipeline(engine)?;
        let (brdf_pipeline, brdf_desc_layout) = Self::create_brdf_lut_pipeline(engine)?;
        let (eq2cube_pipeline, eq2cube_desc_layout) = Self::create_eq2cube_pipeline(engine)?;
        Ok(Self {
            device: engine.device.clone(),
            irrmap_pipeline,
            _irrmap_desc_layout: irrmap_desc_layout,
            prefilter_pipeline,
            _prefilter_desc_layout: prefilter_desc_layout,
            brdf_pipeline,
            _brdf_desc_layout: brdf_desc_layout,
            eq2cube_pipeline,
            _eq2cube_desc_layout: eq2cube_desc_layout,
        })
    }

    fn create_irrmap_pipeline(engine: &VulkanEngine) -> VulkanResult<(Pipeline, VkOwned<vk::DescriptorSetLayout>)> {
        let device = &engine.device;
        let info = vk::ShaderModuleCreateInfo::default().code(include_spirv!("src/shaders/irrmap.comp.glsl", comp, glsl));
        // SAFETY: The embedded compute shader was compiled to SPIR-V at build time.
        let irrmap_shader = unsafe { info.create_owned(device) }?;
        let sampler = engine.get_sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE.into())?;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(slice::from_ref(&sampler)),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        // SAFETY: The local binding array supplies the count and any immutable samplers belong to this device.
        let mut desc_layout = unsafe { info.create_owned(device) }?;
        desc_layout.set_debug_name("Baker irrmap desc layout");
        let builder = Pipeline::builder_compute(*irrmap_shader).descriptor_layout(&desc_layout);
        // SAFETY: The live layouts and shader are from this device and the ranges match the shader interface.
        let irrmap_pipeline = unsafe { builder.build(engine) }?;
        Ok((irrmap_pipeline, desc_layout))
    }

    fn create_prefilter_pipeline(engine: &VulkanEngine) -> VulkanResult<(Pipeline, VkOwned<vk::DescriptorSetLayout>)> {
        let device = &engine.device;
        let info = vk::ShaderModuleCreateInfo::default().code(include_spirv!("src/shaders/prefilter.comp.glsl", comp, glsl));
        // SAFETY: The embedded compute shader was compiled to SPIR-V at build time.
        let prefilter_shader = unsafe { info.create_owned(device) }?;
        let sampler = engine.get_sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE.into())?;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(slice::from_ref(&sampler)),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        // SAFETY: The local binding array supplies the count and any immutable samplers belong to this device.
        let mut desc_layout = unsafe { info.create_owned(device) }?;
        desc_layout.set_debug_name("Baker prefilter desc layout");
        let push_constants = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: size_of::<u32>() as _,
        };
        let spec_constants = vk::SpecializationMapEntry {
            constant_id: 1,
            offset: 0,
            size: size_of::<u32>(),
        };
        let builder = Pipeline::builder_compute(*prefilter_shader)
            .descriptor_layout(&desc_layout)
            .push_constants(slice::from_ref(&push_constants))
            .spec_constants(slice::from_ref(&spec_constants), bytemuck::bytes_of(&PREFILTERED_MIP_LEVELS));
        // SAFETY: The live layouts and shader are from this device and the ranges match the shader interface.
        let prefilter_pipeline = unsafe { builder.build(engine) }?;
        Ok((prefilter_pipeline, desc_layout))
    }

    fn create_brdf_lut_pipeline(engine: &VulkanEngine) -> VulkanResult<(Pipeline, VkOwned<vk::DescriptorSetLayout>)> {
        let device = &engine.device;
        let info = vk::ShaderModuleCreateInfo::default().code(include_spirv!("src/shaders/brdf_lut.comp.glsl", comp, glsl));
        // SAFETY: The embedded compute shader was compiled to SPIR-V at build time.
        let brdf_shader = unsafe { info.create_owned(device) }?;
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        // SAFETY: The local binding array supplies the count and any immutable samplers belong to this device.
        let mut desc_layout = unsafe { info.create_owned(device) }?;
        desc_layout.set_debug_name("Baker BRDF LUT desc layout");
        let builder = Pipeline::builder_compute(*brdf_shader).descriptor_layout(&desc_layout);
        // SAFETY: The live layouts and shader are from this device and the ranges match the shader interface.
        let brdf_pipeline = unsafe { builder.build(engine) }?;
        Ok((brdf_pipeline, desc_layout))
    }

    fn create_eq2cube_pipeline(engine: &VulkanEngine) -> VulkanResult<(Pipeline, VkOwned<vk::DescriptorSetLayout>)> {
        let device = &engine.device;
        let info = vk::ShaderModuleCreateInfo::default().code(include_spirv!("src/shaders/equirect2cube.comp.glsl", comp, glsl));
        // SAFETY: The embedded compute shader was compiled to SPIR-V at build time.
        let eq2cube_shader = unsafe { info.create_owned(device) }?;
        let sampler = engine.get_sampler(SamplerOptions {
            wrap_u: vk::SamplerAddressMode::REPEAT,
            wrap_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            ..Default::default()
        })?;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(slice::from_ref(&sampler)),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        // SAFETY: The local binding array supplies the count and any immutable samplers belong to this device.
        let mut desc_layout = unsafe { info.create_owned(device) }?;
        desc_layout.set_debug_name("Baker eq2cube desc layout");
        let builder = Pipeline::builder_compute(*eq2cube_shader).descriptor_layout(&desc_layout);
        // SAFETY: The live layouts and shader are from this device and the ranges match the shader interface.
        let eq2cube_pipeline = unsafe { builder.build(engine) }?;
        Ok((eq2cube_pipeline, desc_layout))
    }

    pub fn generate_irradiance_map(&self, cubemap: &Texture) -> VulkanResult<Texture> {
        cubemap.validate_linear_sampled(&self.device, vk::ImageViewType::CUBE)?;
        eprintln!("generating irradiance map..");
        let params = ImageParams {
            width: IRRMAP_SIZE,
            height: IRRMAP_SIZE,
            layers: 6,
            format: vk::Format::R16G16B16A16_SFLOAT,
            ..Default::default()
        };
        let mut irrmap = Texture::new_empty_with_name(
            &self.device,
            params,
            vk::ImageCreateFlags::CUBE_COMPATIBLE,
            vk::Sampler::null(),
            Some("Irradiance map"),
        )?;
        let commands = self.device.begin_one_time_commands()?;
        let cmd_buffer = commands.buffer();
        let label = self.device.command_label(cmd_buffer, c"Bake irradiance map", BAKE_LABEL_COLOR);
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { irrmap.transition_layout(cmd_buffer, vk::ImageLayout::GENERAL) };
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd_buffer, vk::PipelineBindPoint::COMPUTE, *self.irrmap_pipeline);
            self.device.pushdesc_fn().cmd_push_descriptor_set(
                cmd_buffer,
                vk::PipelineBindPoint::COMPUTE,
                *self.irrmap_pipeline.layout,
                0,
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&cubemap.info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(slice::from_ref(&irrmap.info)),
                ],
            );
            self.device.cmd_dispatch(cmd_buffer, IRRMAP_WG, IRRMAP_WG, 6);
        }
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { irrmap.transition_layout(cmd_buffer, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) };
        drop(label);
        commands.submit_and_wait()?;
        Ok(irrmap)
    }

    pub fn generate_prefilter_map(&self, cubemap: &Texture) -> VulkanResult<Texture> {
        cubemap.validate_linear_sampled(&self.device, vk::ImageViewType::CUBE)?;
        eprintln!("generating prefiltered map..");
        let params = ImageParams {
            width: PREFILTERED_SIZE,
            height: PREFILTERED_SIZE,
            layers: 6,
            mip_levels: PREFILTERED_MIP_LEVELS,
            format: vk::Format::R16G16B16A16_SFLOAT,
            ..Default::default()
        };
        let mut prefmap = Texture::new_empty_with_name(
            &self.device,
            params,
            vk::ImageCreateFlags::CUBE_COMPATIBLE,
            vk::Sampler::null(),
            Some("Prefiltered map"),
        )?;
        let commands = self.device.begin_one_time_commands()?;
        let cmd_buffer = commands.buffer();
        let label = self.device.command_label(cmd_buffer, c"Bake specular prefilter", BAKE_LABEL_COLOR);
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { prefmap.transition_layout(cmd_buffer, vk::ImageLayout::GENERAL) };
        let mip_infos = (0..PREFILTERED_MIP_LEVELS)
            .map(|level| {
                // SAFETY: The newly allocated cube has six layers and the loop stays within its mip chain.
                let image_view = unsafe {
                    prefmap.image().create_view_subresource(
                        &self.device,
                        vk::ImageViewType::CUBE,
                        vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: level,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 6,
                        },
                    )
                }?;
                Ok(vk::DescriptorImageInfo {
                    image_view,
                    ..prefmap.info
                })
            })
            .collect::<Result<Vec<_>, VkError>>()?;
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd_buffer, vk::PipelineBindPoint::COMPUTE, *self.prefilter_pipeline);
            self.device.pushdesc_fn().cmd_push_descriptor_set(
                cmd_buffer,
                vk::PipelineBindPoint::COMPUTE,
                *self.prefilter_pipeline.layout,
                0,
                &[vk::WriteDescriptorSet::default()
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(slice::from_ref(&cubemap.info))],
            );
            let mut wg_size = PREFILTERED_WG;
            for level in 0..PREFILTERED_MIP_LEVELS {
                self.device.cmd_push_constants(
                    cmd_buffer,
                    *self.prefilter_pipeline.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&level),
                );
                self.device.pushdesc_fn().cmd_push_descriptor_set(
                    cmd_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    *self.prefilter_pipeline.layout,
                    0,
                    &[vk::WriteDescriptorSet::default()
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(slice::from_ref(&mip_infos[level as usize]))],
                );
                self.device.cmd_dispatch(cmd_buffer, wg_size, wg_size, 6);
                wg_size = 1.max(wg_size / 2);
            }
        }
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { prefmap.transition_layout(cmd_buffer, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) };
        drop(label);
        commands.submit_and_wait()?;
        for info in mip_infos {
            unsafe { self.device.destroy_image_view(info.image_view, None) };
        }
        Ok(prefmap)
    }

    pub fn generate_brdf_lut(&self) -> VulkanResult<Texture> {
        eprintln!("generating BRDF lut..");
        let params = ImageParams {
            width: BRDFLUT_SIZE,
            height: BRDFLUT_SIZE,
            format: vk::Format::R16G16_UNORM,
            ..Default::default()
        };
        let mut brdf_lut = Texture::new_empty_with_name(
            &self.device,
            params,
            vk::ImageCreateFlags::empty(),
            vk::Sampler::null(),
            Some("BRDF lut"),
        )?;
        let commands = self.device.begin_one_time_commands()?;
        let cmd_buffer = commands.buffer();
        let label = self.device.command_label(cmd_buffer, c"Bake BRDF LUT", BAKE_LABEL_COLOR);
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { brdf_lut.transition_layout(cmd_buffer, vk::ImageLayout::GENERAL) };
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd_buffer, vk::PipelineBindPoint::COMPUTE, *self.brdf_pipeline);
            self.device.pushdesc_fn().cmd_push_descriptor_set(
                cmd_buffer,
                vk::PipelineBindPoint::COMPUTE,
                *self.brdf_pipeline.layout,
                0,
                &[vk::WriteDescriptorSet::default()
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(slice::from_ref(&brdf_lut.info))],
            );
            self.device.cmd_dispatch(cmd_buffer, BRDFLUT_WG, BRDFLUT_WG, 1);
        }
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { brdf_lut.transition_layout(cmd_buffer, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) };
        drop(label);
        commands.submit_and_wait()?;
        Ok(brdf_lut)
    }

    pub fn equirect_to_cubemap(&self, equirect: &Texture, gen_mipmaps: bool, max_size: Option<u32>) -> VulkanResult<Texture> {
        equirect.validate_linear_sampled(&self.device, vk::ImageViewType::TYPE_2D)?;
        let mut size = equirect.image().props().size().min_element();
        if let Some(max) = max_size {
            size = size.min(max);
        }
        if size == 0 {
            return Err(VkError::InvalidArgument("Cubemap face size must be nonzero"));
        }
        eprintln!("converting equirect to cubemap ({size}x{size})..");
        let params = ImageParams {
            width: size,
            height: size,
            layers: 6,
            mip_levels: if gen_mipmaps { size.ilog2() + 1 } else { 1 },
            format: vk::Format::R16G16B16A16_SFLOAT,
            ..Default::default()
        };
        let mut cubemap = Texture::new_empty_with_name(
            &self.device,
            params,
            vk::ImageCreateFlags::CUBE_COMPATIBLE,
            vk::Sampler::null(),
            Some("Cubemap image"),
        )?;
        let commands = self.device.begin_one_time_commands()?;
        let cmd_buffer = commands.buffer();
        let label = self
            .device
            .command_label(cmd_buffer, c"Convert HDR panorama to cubemap", BAKE_LABEL_COLOR);
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { cubemap.transition_layout(cmd_buffer, vk::ImageLayout::GENERAL) };
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd_buffer, vk::PipelineBindPoint::COMPUTE, *self.eq2cube_pipeline);
            self.device.pushdesc_fn().cmd_push_descriptor_set(
                cmd_buffer,
                vk::PipelineBindPoint::COMPUTE,
                *self.eq2cube_pipeline.layout,
                0,
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&equirect.info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(slice::from_ref(&cubemap.info)),
                ],
            );
            let wg_size = size.div_ceil(EQ2CUBE_WG_SIZE);
            self.device.cmd_dispatch(cmd_buffer, wg_size, wg_size, 6);
        }
        if gen_mipmaps {
            // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
            unsafe { cubemap.transition_layout(cmd_buffer, vk::ImageLayout::TRANSFER_DST_OPTIMAL) };
            unsafe {
                self.device.generate_mipmaps(cmd_buffer, **cubemap.image(), params);
            }
            cubemap.info.image_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        } else {
            // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
            unsafe { cubemap.transition_layout(cmd_buffer, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) };
        }
        drop(label);
        commands.submit_and_wait()?;
        Ok(cubemap)
    }
}

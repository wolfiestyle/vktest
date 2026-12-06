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
use std::time::Instant;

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
        let started = Instant::now();
        cubemap.validate_linear_sampled(&self.device, vk::ImageViewType::CUBE, "Baker::generate_irradiance_map", "cubemap")?;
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
            None,
            Some("Irradiance map"),
        )?;
        let mut commands = self.device.begin_one_time_commands()?;
        let cmd_buffer = commands.buffer();
        let label = self.device.command_label(cmd_buffer, c"Bake irradiance map", BAKE_LABEL_COLOR);
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { irrmap.transition_layout(cmd_buffer, vk::ImageLayout::GENERAL) };
        // SAFETY: This bake records outside rendering and keeps the pipeline and images live until the wait.
        unsafe {
            let mut compute = commands.compute();
            compute.bind_pipeline(&self.irrmap_pipeline)?;
            compute.push_descriptor_set(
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
            )?;
            compute.dispatch([IRRMAP_WG, IRRMAP_WG, 6])?;
        }
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { irrmap.transition_layout(cmd_buffer, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) };
        drop(label);
        commands.submit_and_wait()?;
        tracing::info!(elapsed = ?started.elapsed(), "Generated irradiance map");
        Ok(irrmap)
    }

    pub fn generate_prefilter_map(&self, cubemap: &Texture) -> VulkanResult<Texture> {
        let started = Instant::now();
        cubemap.validate_linear_sampled(&self.device, vk::ImageViewType::CUBE, "Baker::generate_prefilter_map", "cubemap")?;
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
            None,
            Some("Prefiltered map"),
        )?;
        let mip_views = (0..PREFILTERED_MIP_LEVELS)
            .map(|level| {
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: level,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 6,
                };
                // SAFETY: The range fits the cube image, which outlives the views.
                unsafe { prefmap.image().create_view_subresource(vk::ImageViewType::CUBE, range) }
            })
            .collect::<VulkanResult<Vec<_>>>()?;
        let mut commands = self.device.begin_one_time_commands()?;
        let cmd_buffer = commands.buffer();
        let label = self.device.command_label(cmd_buffer, c"Bake specular prefilter", BAKE_LABEL_COLOR);
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { prefmap.transition_layout(cmd_buffer, vk::ImageLayout::GENERAL) };
        // SAFETY: The pipeline and mip views live through the wait. Each dispatch writes its own mip.
        unsafe {
            let mut compute = commands.compute();
            compute.bind_pipeline(&self.prefilter_pipeline)?;
            compute.push_descriptor_set(
                0,
                &[vk::WriteDescriptorSet::default()
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(slice::from_ref(&cubemap.info))],
            )?;
            let mut wg_size = PREFILTERED_WG;
            for (level, view) in (0..PREFILTERED_MIP_LEVELS).zip(&mip_views) {
                let mip_info = vk::DescriptorImageInfo {
                    image_view: **view,
                    ..prefmap.info
                };
                compute.push_constant_block(&level)?;
                compute.push_descriptor_set(
                    0,
                    &[vk::WriteDescriptorSet::default()
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(slice::from_ref(&mip_info))],
                )?;
                compute.dispatch([wg_size, wg_size, 6])?;
                wg_size = 1.max(wg_size / 2);
            }
        }
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { prefmap.transition_layout(cmd_buffer, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) };
        drop(label);
        commands.submit_and_wait()?;
        tracing::info!(elapsed = ?started.elapsed(), "Generated prefiltered environment map");
        Ok(prefmap)
    }

    pub fn generate_brdf_lut(&self) -> VulkanResult<Texture> {
        let started = Instant::now();
        let params = ImageParams {
            width: BRDFLUT_SIZE,
            height: BRDFLUT_SIZE,
            format: vk::Format::R16G16_UNORM,
            ..Default::default()
        };
        let mut brdf_lut = Texture::new_empty_with_name(&self.device, params, vk::ImageCreateFlags::empty(), None, Some("BRDF lut"))?;
        let mut commands = self.device.begin_one_time_commands()?;
        let cmd_buffer = commands.buffer();
        let label = self.device.command_label(cmd_buffer, c"Bake BRDF LUT", BAKE_LABEL_COLOR);
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { brdf_lut.transition_layout(cmd_buffer, vk::ImageLayout::GENERAL) };
        // SAFETY: The initialized storage image and pipeline remain live until the wait.
        unsafe {
            let mut compute = commands.compute();
            compute.bind_pipeline(&self.brdf_pipeline)?;
            compute.push_descriptor_set(
                0,
                &[vk::WriteDescriptorSet::default()
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(slice::from_ref(&brdf_lut.info))],
            )?;
            compute.dispatch([BRDFLUT_WG, BRDFLUT_WG, 1])?;
        }
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { brdf_lut.transition_layout(cmd_buffer, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) };
        drop(label);
        commands.submit_and_wait()?;
        tracing::info!(elapsed = ?started.elapsed(), "Generated BRDF lookup table");
        Ok(brdf_lut)
    }

    pub fn equirect_to_cubemap(&self, equirect: &Texture, gen_mipmaps: bool, max_size: Option<u32>) -> VulkanResult<Texture> {
        let started = Instant::now();
        equirect.validate_linear_sampled(&self.device, vk::ImageViewType::TYPE_2D, "Baker::equirect_to_cubemap", "equirect")?;
        let mut size = equirect.image().props().size().min_element();
        if let Some(max) = max_size {
            size = size.min(max);
        }
        if size == 0 {
            return Err(VkError::invalid_argument(
                "Baker::equirect_to_cubemap",
                "max_size",
                "cubemap face size must be nonzero",
            ));
        }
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
            None,
            Some("Cubemap image"),
        )?;
        let mut commands = self.device.begin_one_time_commands()?;
        let cmd_buffer = commands.buffer();
        let label = self
            .device
            .command_label(cmd_buffer, c"Convert HDR panorama to cubemap", BAKE_LABEL_COLOR);
        // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
        unsafe { cubemap.transition_layout(cmd_buffer, vk::ImageLayout::GENERAL) };
        // SAFETY: The panorama and storage image match the shader and remain live through the wait.
        unsafe {
            let mut compute = commands.compute();
            compute.bind_pipeline(&self.eq2cube_pipeline)?;
            compute.push_descriptor_set(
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
            )?;
            let wg_size = size.div_ceil(EQ2CUBE_WG_SIZE);
            compute.dispatch([wg_size, wg_size, 6])?;
        }
        if gen_mipmaps {
            // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
            unsafe { cubemap.transition_layout(cmd_buffer, vk::ImageLayout::TRANSFER_DST_OPTIMAL) };
            unsafe {
                cubemap.image().cmd_generate_mipmaps(cmd_buffer);
            }
            cubemap.info.image_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        } else {
            // SAFETY: The transfer pool guard gives this bake exclusive access for recording.
            unsafe { cubemap.transition_layout(cmd_buffer, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) };
        }
        drop(label);
        commands.submit_and_wait()?;
        tracing::info!(
            face_size = size,
            generate_mipmaps = gen_mipmaps,
            elapsed = ?started.elapsed(),
            "Converted equirectangular texture to cubemap"
        );
        Ok(cubemap)
    }
}

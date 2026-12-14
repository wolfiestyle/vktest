use crate::ImageState;
use crate::create::{CreateFromInfo, VkOwned};
use crate::device::{ComputeRecording, ImageParams, VulkanDevice};
use crate::engine::{SamplerOptions, VulkanEngine};
use crate::pipeline::Pipeline;
use crate::texture::Texture;
use crate::types::*;
use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::{UVec2, Vec3};
use inline_spirv::include_spirv;
use std::ffi::CStr;
use std::mem::size_of;
use std::slice;
use std::sync::Arc;
use std::time::Instant;

#[cfg(feature = "scene")]
mod irradiance_sh;
#[cfg(feature = "scene")]
pub use irradiance_sh::DiffuseIrradiance;

pub struct Baker {
    #[cfg(feature = "scene")]
    sh: [std::sync::OnceLock<(Pipeline, VkOwned<vk::DescriptorSetLayout>)>; 2],
    pub(crate) device: Arc<VulkanDevice>,
    irrmap_pipeline: Pipeline,
    _irrmap_desc_layout: VkOwned<vk::DescriptorSetLayout>,
    prefilter_pipeline: Pipeline,
    _prefilter_desc_layout: VkOwned<vk::DescriptorSetLayout>,
    brdf_pipeline: Pipeline,
    _brdf_desc_layout: VkOwned<vk::DescriptorSetLayout>,
    eq2cube_pipeline: Pipeline,
    _eq2cube_desc_layout: VkOwned<vk::DescriptorSetLayout>,
}

#[derive(Clone, Copy)]
pub(crate) enum PanoramaProjection {
    Legacy,
    OpenExr,
}

fn diffuse_source_projection(panorama: Option<PanoramaProjection>) -> u32 {
    match panorama {
        None => 0,
        Some(PanoramaProjection::Legacy) => 1,
        Some(PanoramaProjection::OpenExr) => 2,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IrradianceMapParams {
    bins_per_layer: [u32; 2],
    projection: u32,
    integrate: u32,
}

/// Parameters for a cloudless sky with a ground color and a broad sun glow.
/// All colors are linear RGB radiance.
#[derive(Debug, Clone, Copy)]
pub struct ProceduralSky {
    pub sky_color: Vec3,
    pub horizon_color: Vec3,
    pub ground_color: Vec3,
    /// Width of the haze-to-ground blend below the horizon, measured in the
    /// direction's vertical component.
    pub horizon_softness: f32,
    /// Direction from the scene toward the sun. The baker normalizes it.
    pub sun_direction: Vec3,
    pub sun_radiance: Vec3,
}

impl Default for ProceduralSky {
    fn default() -> Self {
        Self {
            sky_color: Vec3::new(0.085, 0.21, 0.50),
            horizon_color: Vec3::new(2.0, 2.45, 2.65),
            ground_color: Vec3::new(0.17, 0.15, 0.13),
            horizon_softness: 0.062,
            sun_direction: Vec3::new(-0.5, 0.7, 0.6),
            sun_radiance: Vec3::new(1.7, 1.45, 1.1),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SkyConstants {
    sky_color: [f32; 4],
    horizon_color: [f32; 4],
    ground_color_and_softness: [f32; 4],
    sun_direction: [f32; 4],
    sun_radiance: [f32; 4],
}

const IRRMAP_SIZE: u32 = 32;
const IRRMAP_WG_SIZE: u32 = 8;
const PREFILTERED_SIZE: u32 = 256;
const PREFILTERED_WG: u32 = PREFILTERED_SIZE / 8;
const PREFILTERED_MIP_LEVELS: u32 = PREFILTERED_SIZE.ilog2() + 1;
const BRDFLUT_SIZE: u32 = 256;
const BRDFLUT_WG: u32 = BRDFLUT_SIZE / 16;
const CUBEMAP_WG_SIZE: u32 = 16;
pub(crate) const CUBEMAP_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const BAKE_LABEL_COLOR: [f32; 4] = [0.55, 0.35, 0.75, 1.0];

/// Temporary descriptors, views and buffers referenced by a bake recording.
/// The owner also retains the Baker, source and outputs through completion.
pub(crate) struct BakeBatch {
    pub(crate) upload: crate::device::upload::TextureBatch,
    views: Vec<VkOwned<vk::ImageView>>,
    buffers: Vec<crate::VkBuffer>,
}

impl BakeBatch {
    /// # Safety
    /// The command buffer must be exclusively recording on a compute-capable
    /// family. Retain this batch and all input/output textures until completion.
    pub(crate) unsafe fn new(cmd: vk::CommandBuffer, compute_only: bool) -> Self {
        let mut upload = crate::device::upload::TextureBatch::new(cmd);
        upload.compute_only = compute_only;
        Self {
            upload,
            views: Vec::new(),
            buffers: Vec::new(),
        }
    }
}

impl Baker {
    pub fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        let (irrmap_pipeline, irrmap_desc_layout) = Self::create_irrmap_pipeline(engine)?;
        let (prefilter_pipeline, prefilter_desc_layout) = Self::create_prefilter_pipeline(engine)?;
        let (brdf_pipeline, brdf_desc_layout) = Self::create_brdf_lut_pipeline(engine)?;
        let (eq2cube_pipeline, eq2cube_desc_layout) = Self::create_eq2cube_pipeline(engine)?;
        Ok(Self {
            #[cfg(feature = "scene")]
            sh: Default::default(),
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
        let info = vk::ShaderModuleCreateInfo::default().code(include_spirv!("src/shaders/irradiance_cube.comp.glsl", comp, glsl));
        // SAFETY: The embedded compute shader was compiled to SPIR-V at build time.
        let irrmap_shader = unsafe { info.create_owned(device) }?;
        let sampler = engine.get_sampler(vk::Filter::NEAREST.into())?;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(slice::from_ref(&sampler)),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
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
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<IrradianceMapParams>() as u32);
        let builder = Pipeline::builder_compute(*irrmap_shader)
            .descriptor_layout(&desc_layout)
            .push_constants(slice::from_ref(&push_range));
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
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<u32>() as u32);
        let builder = Pipeline::builder_compute(*eq2cube_shader)
            .descriptor_layout(&desc_layout)
            .push_constants(slice::from_ref(&range));
        // SAFETY: The live layouts and shader are from this device and the ranges match the shader interface.
        let eq2cube_pipeline = unsafe { builder.build(engine) }?;
        Ok((eq2cube_pipeline, desc_layout))
    }

    pub fn generate_irradiance_map(&self, cubemap: &Texture) -> VulkanResult<Texture> {
        self.blocking(|batch| self.record_irradiance_map(batch, cubemap, None))
    }

    fn blocking(&self, record: impl FnOnce(&mut BakeBatch) -> VulkanResult<Texture>) -> VulkanResult<Texture> {
        let commands = self.device.begin_one_time_commands()?;
        // SAFETY: The pool guard owns the recording. Inputs are borrowed by
        // the caller and the result and batch live through the blocking wait.
        let mut batch = unsafe { BakeBatch::new(commands.buffer(), false) };
        let result = record(&mut batch)?;
        commands.submit_and_wait()?;
        Ok(result)
    }

    pub(crate) fn record_irradiance_map(
        &self, batch: &mut BakeBatch, source: &Texture, panorama: Option<PanoramaProjection>,
    ) -> VulkanResult<Texture> {
        let started = Instant::now();
        let (view_type, min_bins, max_bins) = if panorama.is_some() {
            (vk::ImageViewType::TYPE_2D, UVec2::ONE, UVec2::new(256, 128))
        } else {
            // The shared source quadrature subdivides small cube faces to at least 32 texels per side.
            (vk::ImageViewType::CUBE, UVec2::splat(32), UVec2::splat(64))
        };
        source.validate_linear_sampled(&self.device, view_type, "Baker::generate_irradiance_map", "source")?;
        let source_props = source.image().props();
        let bins_per_layer = source_props.size().clamp(min_bins, max_bins);
        // Each bin stores the integrated RGB and its mean direction as two vec4s.
        let bin_count = u64::from(bins_per_layer.x * bins_per_layer.y * source_props.layers);
        let bins = self
            .device
            .allocate_gpu_buffer(bin_count * 32, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let bins_info = bins.descriptor();
        let source_view = source.array_view()?;
        let source_info = source.info.image_view(*source_view);
        let mut constants = IrradianceMapParams {
            bins_per_layer: bins_per_layer.to_array(),
            projection: diffuse_source_projection(panorama),
            integrate: 0,
        };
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
        let cmd_buffer = batch.upload.cmd;
        let label = self.device.command_label(cmd_buffer, c"Bake irradiance map", BAKE_LABEL_COLOR);
        // SAFETY: The batch owns this recording and the output image is new.
        unsafe { irrmap.transition_layout(cmd_buffer, ImageState::UNDEFINED, ImageState::COMPUTE_STORAGE_WRITE) };
        // SAFETY: This bake records outside rendering and keeps the pipeline and images live until completion.
        unsafe {
            let mut compute = ComputeRecording::new(&self.device, cmd_buffer);
            compute.bind_pipeline(&self.irrmap_pipeline)?;
            compute.push_descriptor_set(
                0,
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&source_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(slice::from_ref(&bins_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(slice::from_ref(&irrmap.info)),
                ],
            )?;
            compute.push_constant_block(&constants)?;
            compute.dispatch([
                bins_per_layer.x.div_ceil(IRRMAP_WG_SIZE),
                bins_per_layer.y.div_ceil(IRRMAP_WG_SIZE),
                source_props.layers,
            ])?;
            let barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ);
            self.device
                .cmd_pipeline_barrier2(cmd_buffer, &vk::DependencyInfo::default().memory_barriers(&[barrier]));
            constants.integrate = 1;
            compute.push_constant_block(&constants)?;
            compute.dispatch([IRRMAP_SIZE / IRRMAP_WG_SIZE, IRRMAP_SIZE / IRRMAP_WG_SIZE, 6])?;
        }
        // SAFETY: The batch owns this recording and the output image is new.
        unsafe { irrmap.transition_layout(cmd_buffer, ImageState::COMPUTE_STORAGE_WRITE, ImageState::SAMPLED) };
        drop(label);
        batch.buffers.push(bins);
        batch.views.push(source_view);
        tracing::debug!(elapsed = ?started.elapsed(), "Recorded irradiance map");
        Ok(irrmap)
    }

    pub fn generate_prefilter_map(&self, cubemap: &Texture) -> VulkanResult<Texture> {
        self.blocking(|batch| self.record_prefilter_map(batch, cubemap))
    }

    pub(crate) fn record_prefilter_map(&self, batch: &mut BakeBatch, cubemap: &Texture) -> VulkanResult<Texture> {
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
        let cmd_buffer = batch.upload.cmd;
        let label = self.device.command_label(cmd_buffer, c"Bake specular prefilter", BAKE_LABEL_COLOR);
        // SAFETY: The batch owns this recording and the output image is new.
        unsafe { prefmap.transition_layout(cmd_buffer, ImageState::UNDEFINED, ImageState::COMPUTE_STORAGE_WRITE) };
        // SAFETY: The pipeline and mip views live through completion. Each dispatch writes its own mip.
        unsafe {
            let mut compute = ComputeRecording::new(&self.device, cmd_buffer);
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
        // SAFETY: The batch owns this recording and the output image is new.
        unsafe { prefmap.transition_layout(cmd_buffer, ImageState::COMPUTE_STORAGE_WRITE, ImageState::SAMPLED) };
        drop(label);
        batch.views.extend(mip_views);
        tracing::debug!(elapsed = ?started.elapsed(), "Recorded prefiltered environment map");
        Ok(prefmap)
    }

    pub fn generate_brdf_lut(&self) -> VulkanResult<Texture> {
        self.blocking(|batch| self.record_brdf_lut(batch))
    }

    pub(crate) fn record_brdf_lut(&self, batch: &mut BakeBatch) -> VulkanResult<Texture> {
        let started = Instant::now();
        let params = ImageParams {
            width: BRDFLUT_SIZE,
            height: BRDFLUT_SIZE,
            format: vk::Format::R16G16_UNORM,
            ..Default::default()
        };
        let mut brdf_lut = Texture::new_empty_with_name(&self.device, params, vk::ImageCreateFlags::empty(), None, Some("BRDF lut"))?;
        let cmd_buffer = batch.upload.cmd;
        let label = self.device.command_label(cmd_buffer, c"Bake BRDF LUT", BAKE_LABEL_COLOR);
        // SAFETY: The batch owns this recording and the output image is new.
        unsafe { brdf_lut.transition_layout(cmd_buffer, ImageState::UNDEFINED, ImageState::COMPUTE_STORAGE_WRITE) };
        // SAFETY: The initialized storage image and pipeline remain live until completion.
        unsafe {
            let mut compute = ComputeRecording::new(&self.device, cmd_buffer);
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
        // SAFETY: The batch owns this recording and the output image is new.
        unsafe { brdf_lut.transition_layout(cmd_buffer, ImageState::COMPUTE_STORAGE_WRITE, ImageState::SAMPLED) };
        drop(label);
        tracing::debug!(elapsed = ?started.elapsed(), "Recorded BRDF lookup table");
        Ok(brdf_lut)
    }

    pub fn equirect_to_cubemap(&self, equirect: &Texture, gen_mipmaps: bool, max_size: Option<u32>) -> VulkanResult<Texture> {
        self.blocking(|batch| self.record_panorama(batch, equirect, PanoramaProjection::Legacy, gen_mipmaps, max_size))
    }

    pub(crate) fn record_panorama(
        &self, batch: &mut BakeBatch, equirect: &Texture, projection: PanoramaProjection, gen_mipmaps: bool, max_size: Option<u32>,
    ) -> VulkanResult<Texture> {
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
        // SAFETY: The panorama and pipeline are on this device and remain live through
        // completion. The shader reads the panorama and writes the base level of the cube.
        let cubemap = unsafe {
            write_cubemap(
                &self.device,
                batch,
                size,
                gen_mipmaps,
                c"Convert HDR panorama to cubemap",
                |compute, output| {
                    compute.bind_pipeline(&self.eq2cube_pipeline)?;
                    compute.push_constant_block(&u32::from(matches!(projection, PanoramaProjection::OpenExr)))?;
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
                                .image_info(slice::from_ref(output)),
                        ],
                    )
                },
            )
        }?;
        tracing::debug!(
            face_size = size,
            generate_mipmaps = gen_mipmaps,
            elapsed = ?started.elapsed(),
            "Recorded panorama conversion"
        );
        Ok(cubemap)
    }

    /// Generate a linear HDR sky cubemap with a full mip chain on the engine's device.
    pub fn generate_sky_cubemap(engine: &VulkanEngine, face_size: u32, sky: ProceduralSky) -> VulkanResult<Texture> {
        let started = Instant::now();
        let invalid = |argument, reason| VkError::invalid_argument("Baker::generate_sky_cubemap", argument, reason);
        if face_size == 0 {
            return Err(invalid("face_size", "cubemap face size must be nonzero"));
        }
        for color in [sky.sky_color, sky.horizon_color, sky.ground_color, sky.sun_radiance] {
            if !color.is_finite() || color.min_element() < 0.0 {
                return Err(invalid("sky", "colors must be finite and nonnegative"));
            }
        }
        if !sky.horizon_softness.is_finite() || !(0.0 < sky.horizon_softness && sky.horizon_softness <= 1.0) {
            return Err(invalid("sky.horizon_softness", "must be greater than zero and at most one"));
        }
        let sun_direction = sky
            .sun_direction
            .try_normalize()
            .ok_or_else(|| invalid("sky.sun_direction", "must be a normalizable direction"))?;
        let constants = SkyConstants {
            sky_color: sky.sky_color.extend(0.0).to_array(),
            horizon_color: sky.horizon_color.extend(0.0).to_array(),
            ground_color_and_softness: sky.ground_color.extend(sky.horizon_softness).to_array(),
            sun_direction: sun_direction.extend(0.0).to_array(),
            sun_radiance: sky.sun_radiance.extend(0.0).to_array(),
        };

        let device = engine.device();
        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE);
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(slice::from_ref(&binding));
        let push_constants = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<SkyConstants>() as u32);
        let shader_info = vk::ShaderModuleCreateInfo::default().code(include_spirv!("src/shaders/procedural_sky.comp.glsl", comp, glsl));
        // SAFETY: The shader, descriptor layout, and push constants match and are on the engine device.
        let (pipeline, _layout) = unsafe {
            let shader = shader_info.create_owned(device)?;
            let layout = layout_info.create_owned(device)?;
            let pipeline = Pipeline::builder_compute(*shader)
                .descriptor_layout(&layout)
                .push_constants(slice::from_ref(&push_constants))
                .build(engine)?;
            (pipeline, layout)
        };
        // SAFETY: The pipeline and layout remain live through completion. The shader
        // uses the supplied constants and writes the base level of the cube.
        let commands = device.begin_one_time_commands()?;
        let mut batch = unsafe { BakeBatch::new(commands.buffer(), false) };
        let cubemap = unsafe {
            write_cubemap(
                device,
                &mut batch,
                face_size,
                true,
                c"Generate procedural sky cubemap",
                |compute, output| {
                    compute.bind_pipeline(&pipeline)?;
                    compute.push_constant_block(&constants)?;
                    compute.push_descriptor_set(
                        0,
                        &[vk::WriteDescriptorSet::default()
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(slice::from_ref(output))],
                    )
                },
            )
        }?;
        commands.submit_and_wait()?;
        tracing::info!(face_size, elapsed = ?started.elapsed(), "Generated procedural sky cubemap");
        Ok(cubemap)
    }
}

/// # Safety
/// Bind a pipeline with 16 by 16 workgroups and descriptors that write each cubemap
/// face at mip zero. Keep the pipeline and any other referenced resources live until
/// execution completes.
unsafe fn write_cubemap(
    device: &Arc<VulkanDevice>, batch: &mut BakeBatch, face_size: u32, gen_mipmaps: bool, label: &CStr,
    bind: impl FnOnce(&mut ComputeRecording<'_>, &vk::DescriptorImageInfo) -> VulkanResult<()>,
) -> VulkanResult<Texture> {
    if !batch.upload.compute_only && gen_mipmaps && face_size > 1 && !device.supports_mipmap_blits(CUBEMAP_FORMAT) {
        return Err(VkError::invalid_argument(
            "write_cubemap",
            "gen_mipmaps",
            "cubemap format does not support linear mipmap blits",
        ));
    }
    let params = ImageParams {
        width: face_size,
        height: face_size,
        layers: 6,
        mip_levels: if gen_mipmaps { face_size.ilog2() + 1 } else { 1 },
        format: CUBEMAP_FORMAT,
        ..Default::default()
    };
    let mut cubemap = Texture::new_empty_with_name(device, params, vk::ImageCreateFlags::CUBE_COMPATIBLE, None, Some("Cubemap image"))?;
    let cmd_buffer = batch.upload.cmd;
    let label = device.command_label(cmd_buffer, label, BAKE_LABEL_COLOR);
    // SAFETY: The image and recording are exclusive to this bake. The caller binds
    // the resources used by the dispatch, and the blits use the checked format.
    unsafe {
        let base = params.subresource_range().level_count(1);
        device.transition_image_layout(
            cmd_buffer,
            cubemap.image().handle(),
            base,
            ImageState::UNDEFINED,
            ImageState::COMPUTE_STORAGE_WRITE,
        );
        let view = cubemap.image().create_view_subresource(vk::ImageViewType::CUBE, base)?;
        let output = cubemap.info.image_view(*view).image_layout(vk::ImageLayout::GENERAL);
        batch.views.push(view);
        let mut compute = ComputeRecording::new(device, cmd_buffer);
        bind(&mut compute, &output)?;
        let workgroups = face_size.div_ceil(CUBEMAP_WG_SIZE);
        compute.dispatch([workgroups, workgroups, 6])?;
        if params.mip_levels > 1 && batch.upload.compute_only {
            device.record_cube_mips(cubemap.image(), &mut batch.upload)?;
        } else {
            if params.mip_levels > 1 {
                let rest = params.subresource_range().base_mip_level(1).level_count(params.mip_levels - 1);
                device.transition_image_layout(
                    cmd_buffer,
                    cubemap.image().handle(),
                    rest,
                    ImageState::UNDEFINED,
                    ImageState::BLIT_DST,
                );
            }
            cubemap.image().cmd_generate_mipmaps(cmd_buffer, ImageState::COMPUTE_STORAGE_WRITE);
        }
        cubemap.info.image_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    }
    drop(label);
    Ok(cubemap)
}

use crate::basis_texture::BasisTexture;
use crate::camera::Camera;
use crate::create::{CreateFromInfo, VkOwned};
use crate::device::{CubeData, ImageData, MappedMemory, VkBuffer, VulkanDevice};
use crate::instance::DeviceSelection;
use crate::renderer::{LightData, MaterialUvTransforms};
use crate::swapchain::Swapchain;
use crate::texture::Texture;
use crate::types::{ErrorDescription, VkError, VulkanResult, WindowSize};
use ash::vk;
use glam::{Mat4, UVec2};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::slice;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const SWAPCHAIN_IMAGE_COUNT: u32 = 3;
pub const QUEUE_DEPTH: usize = 3;
pub const MAX_LIGHTS: usize = 16;

#[derive(Debug)]
pub struct VulkanEngine {
    pub(crate) device: Arc<VulkanDevice>,
    window_size: UVec2,
    swapchain_needs_recreate: bool,
    pub(crate) swapchain: ManuallyDrop<Swapchain>,
    pub(crate) reverse_depth: bool,
    main_cmd_buffers: CmdBufferRing,
    frame_state: Vec<FrameState>,
    current_frame: u64,
    pub(crate) default_texture: Texture,
    pub(crate) default_normalmap: Texture,
    pub(crate) pipeline_cache: VkOwned<vk::PipelineCache>,
    pbr_desc_layout: VkOwned<vk::DescriptorSetLayout>,
    default_uv_transforms: VkBuffer,
    samplers: Mutex<HashMap<SamplerOptions, VkOwned<vk::Sampler>>>,
    prev_frame_time: Instant,
    last_frame_time: Instant,
    cpu_time_start: Instant,
    cpu_time: Duration,
    gpu_time: u64,
    pub camera: Camera,
    pub projection: Mat4,
    pub view_proj: Mat4,
    pub lights: Vec<LightData>,
    pub(crate) uploaded_light_count: u32,
    pub(crate) light_buffer: UploadBuffer,
}

impl VulkanEngine {
    pub fn new<W>(window: &W, app_name: &str, device_selection: DeviceSelection) -> VulkanResult<Self>
    where
        W: HasDisplayHandle + HasWindowHandle + WindowSize,
    {
        let device = Arc::new(VulkanDevice::new(window, app_name, device_selection)?);
        let depth_format = device.find_depth_format(false)?;
        let msaa_samples = vk::SampleCountFlags::TYPE_4;
        let window_size = window.window_size().into();
        let swapchain = Swapchain::new(&device, window_size, SWAPCHAIN_IMAGE_COUNT, depth_format, msaa_samples, true)?;
        let reverse_depth = swapchain.has_float_depth();
        eprintln!(
            "color_format: {:?}, depth_format: {depth_format:?}, reverse_depth: {reverse_depth}",
            swapchain.format
        );

        let main_cmd_buffers = CmdBufferRing::new_with_level(&device, vk::CommandBufferLevel::PRIMARY)?;
        let frame_state = (0..QUEUE_DEPTH).map(|_| FrameState::new(&device)).collect::<Result<Vec<_>, _>>()?;

        let default_texture = Texture::new(
            &device,
            UVec2::ONE,
            vk::Format::R8G8B8A8_UNORM,
            ImageData::Single(&[255; 4]),
            vk::Sampler::null(),
            Default::default(),
        )?;
        let default_normalmap = Texture::new(
            &device,
            UVec2::ONE,
            vk::Format::R8G8B8A8_UNORM,
            ImageData::Single(&[128, 128, 255, 255]),
            vk::Sampler::null(),
            Default::default(),
        )?;

        // TODO: save/load cache data
        let pipeline_cache = vk::PipelineCacheCreateInfo::default().create_owned(&device)?;
        let image_desc_layout = Self::pbr_descriptor_layout(&device)?;
        let mut default_uv_transforms =
            device.allocate_cpu_buffer(size_of::<MaterialUvTransforms>() as _, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        default_uv_transforms
            .map()?
            .write_object(&MaterialUvTransforms::from_gltf(&gltf_import::Material::DEFAULT), 0);

        let camera = Camera::default();
        let now = Instant::now();

        let light_buffer = UploadBuffer::new(
            &device,
            (std::mem::size_of::<LightData>() * MAX_LIGHTS) as _,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            "LightData",
        )?;

        let mut this = Self {
            device,
            window_size,
            swapchain_needs_recreate: false,
            swapchain: ManuallyDrop::new(swapchain),
            reverse_depth,
            main_cmd_buffers,
            frame_state,
            current_frame: 0,
            default_texture,
            default_normalmap,
            samplers: Default::default(),
            pipeline_cache,
            pbr_desc_layout: image_desc_layout,
            default_uv_transforms,
            prev_frame_time: now,
            last_frame_time: now,
            cpu_time_start: now,
            cpu_time: Default::default(),
            gpu_time: 0,
            camera,
            projection: Mat4::IDENTITY,
            view_proj: Mat4::IDENTITY,
            lights: vec![],
            uploaded_light_count: 0,
            light_buffer,
        };

        let sampler = this.get_sampler(vk::Filter::NEAREST.into())?;
        this.default_texture.info.sampler = sampler;
        this.default_normalmap.info.sampler = sampler;

        Ok(this)
    }

    fn pbr_descriptor_layout(device: &Arc<VulkanDevice>) -> VulkanResult<VkOwned<vk::DescriptorSetLayout>> {
        let desc_layout = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&[
                // color
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                // metallic roughness
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                // normal
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                // emissive
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                // occlusion
                vk::DescriptorSetLayoutBinding::default()
                    .binding(4)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(5)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
            ])
            .create_owned(device)?;
        device.debug(|d| d.set_object_name(*desc_layout, "PBR desc layout"));
        Ok(desc_layout)
    }

    pub fn pbr_desc_layout(&self) -> vk::DescriptorSetLayout {
        *self.pbr_desc_layout
    }

    #[inline]
    pub fn instance(&self) -> &ash::Instance {
        &self.device.instance
    }

    #[inline]
    pub fn device(&self) -> &Arc<VulkanDevice> {
        &self.device
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let new_size = UVec2::new(width, height);
        eprintln!("window size: {new_size}");
        if new_size != self.window_size {
            self.window_size = new_size;
            self.swapchain_needs_recreate = true;
        }
    }

    /// Whether the last reported window size has a zero dimension.
    pub fn is_window_hidden(&self) -> bool {
        self.window_size.x == 0 || self.window_size.y == 0
    }

    /// Refreshes the swapchain before recording draw commands. Returns false when
    /// the surface has no drawable extent yet.
    pub fn prepare_frame(&mut self) -> VulkanResult<bool> {
        if self.swapchain_needs_recreate {
            match self.recreate_swapchain(self.swapchain.samples, self.swapchain.vsync) {
                Ok(()) => (),
                Err(VkError::SurfaceNotDrawable) => return Ok(false),
                Err(err) => return Err(err),
            }
        }
        Ok(true)
    }

    fn recreate_swapchain(&mut self, samples: vk::SampleCountFlags, vsync: bool) -> VulkanResult<()> {
        self.swapchain_needs_recreate = true;
        self.swapchain.recreate(self.window_size, samples, vsync)?;
        self.swapchain_needs_recreate = false;
        Ok(())
    }

    #[inline]
    pub fn get_msaa_samples(&self) -> u32 {
        self.swapchain.samples.as_raw()
    }

    /// Changes the active sample count. Retry on `SurfaceNotDrawable` after the surface recovers.
    pub fn set_msaa_samples(&mut self, samples: u32) -> VulkanResult<()> {
        if !samples.is_power_of_two() {
            return VkError::InvalidArgument("Sample count is not power of two").into();
        }
        let samples = vk::SampleCountFlags::from_raw(samples);
        if !self.device.dev_info.msaa_support.contains(samples) {
            return VkError::InvalidArgument("Unsupported sample count").into();
        }
        if samples != self.swapchain.samples {
            self.recreate_swapchain(samples, self.swapchain.vsync)?;
        }
        Ok(())
    }

    #[inline]
    pub fn is_vsync_on(&self) -> bool {
        self.swapchain.vsync
    }

    /// Changes the active VSync setting. Retry on `SurfaceNotDrawable` after the surface recovers.
    pub fn set_vsync(&mut self, vsync: bool) -> VulkanResult<()> {
        if vsync != self.swapchain.vsync {
            self.recreate_swapchain(self.swapchain.samples, vsync)?;
        }
        Ok(())
    }

    #[inline]
    pub fn get_frame_timestamp(&self) -> Instant {
        self.last_frame_time
    }

    #[inline]
    pub fn get_frame_time(&self) -> Duration {
        self.last_frame_time - self.prev_frame_time
    }

    #[inline]
    pub fn get_current_frame(&self) -> u64 {
        self.current_frame
    }

    #[inline]
    pub fn get_cpu_time(&self) -> Duration {
        self.cpu_time
    }

    pub fn get_gpu_time(&self) -> Duration {
        Duration::from_nanos((self.gpu_time as f64 * self.device.dev_info.timestamp_period as f64) as u64)
    }

    pub fn get_sampler(&self, mut params: SamplerOptions) -> VulkanResult<vk::Sampler> {
        use std::collections::hash_map::Entry;
        if let Some(aniso) = &mut params.anisotropy {
            *aniso = (*aniso).min(self.device.dev_info.max_aniso as u8);
        }
        match self.samplers.lock().unwrap().entry(params) {
            Entry::Occupied(entry) => Ok(**entry.get()),
            Entry::Vacant(entry) => {
                let sampler = params.create_sampler(&self.device)?;
                Ok(**entry.insert(sampler))
            }
        }
    }

    pub fn create_gltf_texture(&self, tex_data: &gltf_import::Texture, gltf: &gltf_import::GltfData) -> VulkanResult<Texture> {
        let sampler = self.get_sampler(SamplerOptions::from_gltf(tex_data))?;
        if let Some(id) = tex_data.basis_image {
            let basis = BasisTexture::read(&gltf[id].data, tex_data.srgb).and_then(|texture| {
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
        Texture::from_dynamicimage(&self.device, image, srgb, true, sampler)
    }

    pub fn create_cubemap(&self, width: u32, height: u32, cube_data: CubeData) -> VulkanResult<Texture> {
        let sampler = self.get_sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE.into())?;
        Texture::new(
            &self.device,
            [width, height].into(),
            vk::Format::R8G8B8A8_SRGB,
            ImageData::Cube(cube_data),
            sampler,
            Default::default(),
        )
    }

    pub fn create_resources_for_model(&self, gltf: &gltf_import::GltfData) -> VulkanResult<ModelResources> {
        let textures = gltf
            .textures
            .iter()
            .map(|tex| self.create_gltf_texture(tex, gltf))
            .collect::<Result<Vec<_>, _>>()?;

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
            let images = [
                material.color_tex,
                material.metallic_roughness_tex,
                material.normal_tex,
                material.emissive_tex,
                material.occlusion_tex,
            ]
            .map(|texture| texture.map(|tex| &textures[tex.id].info));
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
            desc_pool,
            _uv_transforms: uv_transforms,
            material_desc,
        })
    }

    pub fn write_pbr_descriptor_set(
        &self, descriptor: vk::DescriptorSet, color: Option<&vk::DescriptorImageInfo>, metal_rough: Option<&vk::DescriptorImageInfo>,
        normal: Option<&vk::DescriptorImageInfo>, emissive: Option<&vk::DescriptorImageInfo>, occlusion: Option<&vk::DescriptorImageInfo>,
    ) {
        let transform_info = vk::DescriptorBufferInfo {
            buffer: self.default_uv_transforms.handle,
            offset: 0,
            range: size_of::<MaterialUvTransforms>() as _,
        };
        self.write_pbr_descriptors(descriptor, [color, metal_rough, normal, emissive, occlusion], &transform_info);
    }

    fn write_pbr_descriptors(
        &self, descriptor: vk::DescriptorSet, images: [Option<&vk::DescriptorImageInfo>; 5], transforms: &vk::DescriptorBufferInfo,
    ) {
        let [color, metal_rough, normal, emissive, occlusion] = images;
        let desc_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(color.unwrap_or(&self.default_texture.info))),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(metal_rough.unwrap_or(&self.default_texture.info))),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(normal.unwrap_or(&self.default_normalmap.info))),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(emissive.unwrap_or(&self.default_texture.info))),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(occlusion.unwrap_or(&self.default_texture.info))),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(slice::from_ref(transforms)),
        ];
        unsafe {
            self.device.update_descriptor_sets(&desc_writes, &[]);
        }
    }

    fn record_primary_command_buffer(
        &self, cmd_buffer: vk::CommandBuffer, draw_cmds: &[DrawPayload], image_idx: usize, frame: &FrameState,
    ) -> VulkanResult<()> {
        let begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device
                .begin_command_buffer(cmd_buffer, &begin_info)
                .describe_err("Failed to begin recording command buffer")?;
            self.device.cmd_reset_query_pool(cmd_buffer, *frame.time_query, 0, 2);
        }

        // Match the acquire semaphore's wait stage so the transition waits for the image.
        self.device.transition_image_layout_with_src_stage(
            cmd_buffer,
            self.swapchain.images[image_idx],
            Swapchain::SUBRESOURCE_RANGE,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            Some(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT),
        );
        self.device.image_reuse_barrier(
            cmd_buffer,
            self.swapchain.depth_image.as_ref().expect("missing depth image").handle,
            self.swapchain.depth_format,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        );
        if let Some(image) = &self.swapchain.msaa_image {
            self.device.image_reuse_barrier(
                cmd_buffer,
                image.handle,
                self.swapchain.format,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
        }

        let color_attach = self.swapchain.color_attachment(image_idx);
        let depth_attach = self.swapchain.depth_attachment(self.reverse_depth);
        let render_info = vk::RenderingInfo::default()
            .flags(vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS)
            .render_area(self.swapchain.extent_rect())
            .layer_count(1)
            .color_attachments(slice::from_ref(&color_attach))
            .depth_attachment(&depth_attach);

        unsafe {
            self.device
                .cmd_write_timestamp(cmd_buffer, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *frame.time_query, 0);
            self.device.dynrender_fn.cmd_begin_rendering(cmd_buffer, &render_info);
            for cmdbuf in draw_cmds {
                self.device.cmd_execute_commands(cmd_buffer, slice::from_ref(&cmdbuf.cmd_buffer));
            }
            self.device.dynrender_fn.cmd_end_rendering(cmd_buffer);
            self.device
                .cmd_write_timestamp(cmd_buffer, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *frame.time_query, 1);
            self.device.transition_image_layout(
                cmd_buffer,
                self.swapchain.images[image_idx],
                Swapchain::SUBRESOURCE_RANGE,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
            );
            self.device
                .end_command_buffer(cmd_buffer)
                .describe_err("Failed to end recording command buffer")?;
        }
        Ok(())
    }

    pub fn begin_secondary_draw_commands(&self, cmd_buffer: vk::CommandBuffer, flags: vk::CommandBufferUsageFlags) -> VulkanResult<()> {
        let mut render_info = vk::CommandBufferInheritanceRenderingInfo::default()
            .color_attachment_formats(slice::from_ref(&self.swapchain.format))
            .depth_attachment_format(self.swapchain.depth_format)
            .rasterization_samples(self.swapchain.samples);
        let inherit_info = vk::CommandBufferInheritanceInfo::default().push_next(&mut render_info);
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE | flags)
            .inheritance_info(&inherit_info);
        unsafe {
            self.device
                .begin_command_buffer(cmd_buffer, &begin_info)
                .describe_err("Failed to begin recording secondary command buffer")?;
        }
        Ok(())
    }

    pub fn end_secondary_draw_commands(&self, cmd_buffer: vk::CommandBuffer) -> VulkanResult<vk::CommandBuffer> {
        unsafe {
            self.device
                .end_command_buffer(cmd_buffer)
                .describe_err("Failed to end recording secondary command buffer")?;
        }
        Ok(cmd_buffer)
    }

    pub fn update(&mut self) {
        self.cpu_time_start = Instant::now();
        let view = self.camera.get_view_transform();
        self.projection = self.camera.get_projection(self.swapchain.aspect(), self.reverse_depth);
        self.view_proj = self.projection * view;
        let lights = &self.lights[..self.lights.len().min(MAX_LIGHTS)];
        self.light_buffer[self.current_frame].map().unwrap().write_slice(lights, 0);
        self.uploaded_light_count = lights.len() as u32;
    }

    pub fn submit_draw_commands(&mut self, draw_commands: impl IntoIterator<Item = DrawPayload>) -> VulkanResult<bool> {
        if self.swapchain_needs_recreate {
            // Callers that skipped prepare_frame may have recorded with the old extent.
            self.prepare_frame()?;
            self.discard_draw_commands(draw_commands)?;
            return Ok(false);
        }
        let frame_idx = (self.current_frame % self.frame_state.len() as u64) as usize;
        let frame = &self.frame_state[frame_idx];
        let image_avail_sem = *frame.image_avail_sem;
        let in_flight_sem = *frame.in_flight_sem;
        let command_buffer = self.main_cmd_buffers[self.current_frame];
        // we have to sample time here so presentation doesn't get in the way
        self.cpu_time = Instant::now() - self.cpu_time_start;

        // wait for previous frame finished, so we can modify or reuse resources
        frame.wait_for_completion()?;

        // the swapchain image id is available before it's actually ready to use, but we still
        // need to wait for a free semaphore
        let (image_idx, acquire_suboptimal) = unsafe {
            let acquire_res = self
                .device
                .swapchain_fn
                .acquire_next_image(**self.swapchain, u64::MAX, image_avail_sem, vk::Fence::null());
            match acquire_res {
                Ok(image) => image,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.swapchain_needs_recreate = true;
                    self.discard_draw_commands(draw_commands)?;
                    return Ok(false);
                }
                Err(e) => return Err(VkError::VulkanMsg("Failed to acquire swapchain image", e)),
            }
        };
        let render_finish_sem = self.swapchain.render_finished_semaphore(image_idx as usize);

        // ..that's all the info we need to record a new command buffer
        unsafe {
            self.device
                .reset_command_buffer(command_buffer, Default::default())
                .describe_err("Failed to reset command buffer")?;
        }
        let draw_cmds: Vec<_> = draw_commands.into_iter().collect();
        self.record_primary_command_buffer(command_buffer, &draw_cmds, image_idx as _, frame)?;

        // cleanup previous frame resources
        let frame = &mut self.frame_state[frame_idx];
        frame.execute_on_finish();

        // get timestamp data
        let mut query_data = [0u64; 2];
        let query_res = unsafe {
            self.device
                .get_query_pool_results(*frame.time_query, 0, &mut query_data, vk::QueryResultFlags::TYPE_64)
        };
        if query_res.is_ok() {
            self.gpu_time = query_data[1].saturating_sub(query_data[0]);
        }
        self.prev_frame_time = self.last_frame_time;
        self.last_frame_time = Instant::now();

        // submit work for the next frame
        let next_frame = self.current_frame + 1;
        frame.wait_frame = next_frame;
        frame.payload.extend(draw_cmds);
        let signal_values = [0, next_frame];
        let signal_sems = [render_finish_sem, in_flight_sem];
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signal_values);
        let submit_info = vk::SubmitInfo::default()
            .wait_semaphores(slice::from_ref(&image_avail_sem))
            .wait_dst_stage_mask(&[vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT])
            .command_buffers(slice::from_ref(&command_buffer))
            .signal_semaphores(&signal_sems)
            .push_next(&mut timeline_info);
        unsafe {
            self.device
                .queue_submit(self.device.graphics_queue, slice::from_ref(&submit_info), vk::Fence::null())
                .describe_err("Failed to submit draw command buffer")?
        }

        self.current_frame += 1;
        self.uploaded_light_count = 0;

        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(slice::from_ref(&render_finish_sem))
            .swapchains(slice::from_ref(&*self.swapchain))
            .image_indices(slice::from_ref(&image_idx));
        let present_result = unsafe { self.device.swapchain_fn.queue_present(self.device.present_queue, &present_info) };
        match present_result {
            Ok(suboptimal) => {
                self.swapchain_needs_recreate = suboptimal || acquire_suboptimal;
                Ok(true)
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.swapchain_needs_recreate = true;
                Ok(false)
            }
            Err(err) => Err(VkError::VulkanMsg("Failed to present queue", err)),
        }
    }

    fn discard_draw_commands(&self, draw_commands: impl IntoIterator<Item = DrawPayload>) -> VulkanResult<()> {
        // Dropping an unsubmitted payload also drops its captures. Earlier graphics
        // submissions may still be using resources owned by those captures.
        if let Some(last_frame) = self.current_frame.checked_sub(1) {
            self.frame_state[(last_frame % self.frame_state.len() as u64) as usize].wait_for_completion()?;
        }
        drop(draw_commands);
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use gltf_import::GltfData;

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

impl Drop for VulkanEngine {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().unwrap();
            // swapchain must be destroyed before surface
            ManuallyDrop::drop(&mut self.swapchain);
        }
        // destroy surface while window is still valid (before other Arc<VulkanDevice> holders drop)
        self.device.destroy_surface();
    }
}

pub struct CmdBufferRing {
    pool: VkOwned<vk::CommandPool>,
    buffers: [vk::CommandBuffer; QUEUE_DEPTH + 1],
}

impl CmdBufferRing {
    #[inline]
    pub fn new(device: &Arc<VulkanDevice>) -> VulkanResult<Self> {
        Self::new_with_level(device, vk::CommandBufferLevel::SECONDARY)
    }

    fn new_with_level(device: &Arc<VulkanDevice>, level: vk::CommandBufferLevel) -> VulkanResult<Self> {
        let pool = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(device.dev_info.graphics_idx)
            .create_owned(device)?;
        device.debug(|d| d.set_object_name(*pool, "CmdBufferRing pool"));
        // we use N + 1 command buffers so we can write on them right away without waiting for the previous frame
        let buffers = vk::CommandBufferAllocateInfo::default()
            .command_pool(*pool)
            .level(level)
            .command_buffer_count(QUEUE_DEPTH as u32 + 1)
            .create(device)?;
        let buffers = buffers.try_into().unwrap();
        Ok(Self { pool, buffers })
    }

    pub fn get_current_buffer(&self, engine: &VulkanEngine) -> VulkanResult<vk::CommandBuffer> {
        let cmd_buffer = self[engine.current_frame];
        unsafe { engine.device.reset_command_buffer(cmd_buffer, Default::default())? };
        Ok(cmd_buffer)
    }
}

impl std::ops::Index<u64> for CmdBufferRing {
    type Output = vk::CommandBuffer;

    #[inline]
    fn index(&self, index: u64) -> &Self::Output {
        &self.buffers[(index % (QUEUE_DEPTH as u64 + 1)) as usize]
    }
}

impl std::fmt::Debug for CmdBufferRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CmdBufferRing")
            .field("pool", &self.pool)
            .field("buffers", &self.buffers)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
pub struct UploadBuffer {
    buffers: [VkBuffer; QUEUE_DEPTH + 1],
}

impl UploadBuffer {
    pub fn new(device: &Arc<VulkanDevice>, size: vk::DeviceSize, usage: vk::BufferUsageFlags, name: &str) -> VulkanResult<Self> {
        let buffers = (0..QUEUE_DEPTH + 1)
            .map(|_| device.allocate_cpu_buffer(size, usage))
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .unwrap();
        let this = Self { buffers };
        device.debug(|d| this.buffers.iter().for_each(|b| d.set_object_name(b.handle, name)));
        Ok(this)
    }

    #[inline]
    pub fn get_current_buffer(&self, engine: &VulkanEngine) -> &VkBuffer {
        &self[engine.current_frame]
    }

    #[inline]
    pub fn get_current_buffer_mut(&mut self, engine: &VulkanEngine) -> &mut VkBuffer {
        &mut self[engine.current_frame]
    }

    pub fn map(&mut self, engine: &VulkanEngine) -> VulkanResult<MappedMemory<'_>> {
        self.get_current_buffer_mut(engine).map()
    }

    pub fn descriptor(&self, engine: &VulkanEngine) -> vk::DescriptorBufferInfo {
        self.get_current_buffer(engine).descriptor()
    }

    pub fn descriptor_slice(&self, offset: u64, range: u64, engine: &VulkanEngine) -> vk::DescriptorBufferInfo {
        self.get_current_buffer(engine).descriptor_slice(offset, range)
    }
}

impl std::ops::Index<u64> for UploadBuffer {
    type Output = VkBuffer;

    #[inline]
    fn index(&self, index: u64) -> &Self::Output {
        &self.buffers[(index % (QUEUE_DEPTH as u64 + 1)) as usize]
    }
}

impl std::ops::IndexMut<u64> for UploadBuffer {
    #[inline]
    fn index_mut(&mut self, index: u64) -> &mut Self::Output {
        &mut self.buffers[(index % (QUEUE_DEPTH as u64 + 1)) as usize]
    }
}

#[allow(clippy::type_complexity)]
pub struct DrawPayload {
    pub cmd_buffer: vk::CommandBuffer,
    pub on_frame_finish: Option<Box<dyn FnOnce(&VulkanDevice) + Send + Sync>>,
}

impl std::fmt::Debug for DrawPayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DrawPayload")
            .field("cmd_buffer", &self.cmd_buffer)
            .field("on_frame_finish", &self.on_frame_finish.as_ref().map(|_| "..."))
            .finish()
    }
}

impl DrawPayload {
    #[inline]
    pub fn new(cmd_buffer: vk::CommandBuffer) -> Self {
        Self {
            cmd_buffer,
            on_frame_finish: None,
        }
    }

    #[inline]
    pub fn new_with_callback<F>(cmd_buffer: vk::CommandBuffer, on_frame_finish: F) -> Self
    where
        F: FnOnce(&VulkanDevice) + Send + Sync + 'static,
    {
        Self {
            cmd_buffer,
            on_frame_finish: Some(Box::new(on_frame_finish)),
        }
    }
}

struct FrameState {
    device: Arc<VulkanDevice>,
    image_avail_sem: VkOwned<vk::Semaphore>, // present -> image acquired
    in_flight_sem: VkOwned<vk::Semaphore>,   // queue submit -> frame finished
    time_query: VkOwned<vk::QueryPool>,
    wait_frame: u64,
    payload: Vec<DrawPayload>,
}

impl FrameState {
    fn new(device: &Arc<VulkanDevice>) -> VulkanResult<Self> {
        let image_avail_sem = vk::SemaphoreCreateInfo::default().create_owned(device)?;
        let mut timeline_info = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let in_flight_sem = vk::SemaphoreCreateInfo::default()
            .push_next(&mut timeline_info)
            .create_owned(device)?;
        let time_query = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2)
            .create_owned(device)?;
        unsafe {
            device.reset_query_pool(*time_query, 0, 2);
        }
        device.debug(|d| {
            d.set_object_name(*image_avail_sem, "Image available semaphore");
            d.set_object_name(*in_flight_sem, "In-flight semaphore");
            d.set_object_name(*time_query, "Timestamp QueryPool");
        });
        Ok(Self {
            device: Arc::clone(device),
            image_avail_sem,
            in_flight_sem,
            wait_frame: 0,
            payload: vec![],
            time_query,
        })
    }

    fn wait_for_completion(&self) -> VulkanResult<()> {
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(slice::from_ref(&self.in_flight_sem))
            .values(slice::from_ref(&self.wait_frame));
        unsafe {
            self.device
                .wait_semaphores(&wait_info, u64::MAX)
                .describe_err("Failed waiting semaphore")
        }
    }

    fn execute_on_finish(&mut self) {
        for pl in self.payload.drain(..) {
            if let Some(f) = pl.on_frame_finish {
                f(&self.device)
            }
        }
    }
}

impl std::fmt::Debug for FrameState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrameState")
            .field("image_avail_sem", &self.image_avail_sem)
            .field("in_flight_sem", &self.in_flight_sem)
            .field("wait_frame", &self.wait_frame)
            .field("time_query", &self.time_query)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SamplerOptions {
    pub mag_filter: vk::Filter,
    pub min_filter: vk::Filter,
    pub mipmap_mode: vk::SamplerMipmapMode,
    pub mipmapping: bool,
    pub wrap_u: vk::SamplerAddressMode,
    pub wrap_v: vk::SamplerAddressMode,
    pub anisotropy: Option<u8>,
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

    fn create_sampler(&self, device: &Arc<VulkanDevice>) -> VulkanResult<VkOwned<vk::Sampler>> {
        vk::SamplerCreateInfo::default()
            .mag_filter(self.mag_filter)
            .min_filter(self.min_filter)
            .address_mode_u(self.wrap_u)
            .address_mode_v(self.wrap_v)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .anisotropy_enable(self.anisotropy.is_some())
            .max_anisotropy(self.anisotropy.unwrap_or(1) as f32)
            .border_color(vk::BorderColor::INT_OPAQUE_BLACK)
            .unnormalized_coordinates(false)
            .compare_enable(false)
            .compare_op(vk::CompareOp::ALWAYS)
            .min_lod(0.0)
            // A positive clamp preserves the minification filter for base-level sampling.
            .max_lod(if self.mipmapping { vk::LOD_CLAMP_NONE } else { 0.25 })
            .mipmap_mode(if self.mipmapping {
                self.mipmap_mode
            } else {
                vk::SamplerMipmapMode::NEAREST
            })
            .create_owned(device)
    }
}

impl Default for SamplerOptions {
    fn default() -> Self {
        Self {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            mipmapping: true,
            wrap_u: vk::SamplerAddressMode::REPEAT,
            wrap_v: vk::SamplerAddressMode::REPEAT,
            anisotropy: None,
        }
    }
}

impl From<vk::Filter> for SamplerOptions {
    fn from(filter: vk::Filter) -> Self {
        Self {
            mag_filter: filter,
            min_filter: filter,
            ..Default::default()
        }
    }
}

impl From<vk::SamplerAddressMode> for SamplerOptions {
    fn from(wrap: vk::SamplerAddressMode) -> Self {
        Self {
            wrap_u: wrap,
            wrap_v: wrap,
            ..Default::default()
        }
    }
}

pub struct ModelResources {
    desc_pool: VkOwned<vk::DescriptorPool>,
    _uv_transforms: VkBuffer,
    pub textures: Vec<Texture>,
    pub material_desc: Vec<vk::DescriptorSet>,
}

impl ModelResources {
    pub fn desc_pool(&self) -> vk::DescriptorPool {
        *self.desc_pool
    }
}

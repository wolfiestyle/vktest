use super::*;
use crate::baker::BakeBatch;
use crate::create::{CreateFromInfo, VkOwned};
use crate::{GpuCompletion, GpuQueue, ImageState};

/// A submitted environment bake. Poll it on the originating renderer.
/// Dropping a pending bake waits for its GPU resources to become safe to release.
#[must_use]
pub struct PendingEnvironment {
    renderer: u64,
    started: Instant,
    frame: u64,
    completion: Option<GpuCompletion>,
    acquire: Option<vk::CommandBuffer>,
    _pools: Vec<VkOwned<vk::CommandPool>>,
    _batch: BakeBatch,
    _baker: Arc<Baker>,
    _panorama: Option<Texture>,
    output: Option<(Environment, Option<Texture>)>,
}

impl Drop for PendingEnvironment {
    fn drop(&mut self) {
        if let Some(point) = &self.completion {
            let _ = point.retire();
        }
    }
}

fn begin(device: &Arc<VulkanDevice>, role: GpuQueue, pools: &mut Vec<VkOwned<vk::CommandPool>>) -> VulkanResult<vk::CommandBuffer> {
    let info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(device.queue_family(role))
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: Private pool and primary for this recording, retained through completion.
    unsafe {
        let pool = info.create_owned(device)?;
        let cmd = pool.allocate_buffers(vk::CommandBufferLevel::PRIMARY, 1)?[0];
        device.begin_command_buffer(cmd, &begin)?;
        pools.push(pool);
        Ok(cmd)
    }
}

impl DiffuseEnvironment {
    pub(super) fn texture(&self) -> &Texture {
        match self {
            Self::Cubemap(t) => t,
            Self::Sh(sh) => &sh.coefficients,
        }
    }
}

/// Immutable snapshot of the pipelines and lighting settings for one bake.
/// Send this to an asset worker to stage pixels and record commands there.
pub struct EnvironmentBake {
    renderer: u64,
    frame: u64,
    pub(super) baker: Arc<Baker>,
    diffuse_irradiance: DiffuseIrradiance,
    bake_diffuse_irradiance_variants: bool,
    need_lut: bool,
}

impl EnvironmentBake {
    pub(super) fn record_lighting(
        &self, batch: &mut crate::baker::BakeBatch, skybox: Texture, panorama: Option<(&Texture, PanoramaProjection)>,
    ) -> VulkanResult<(Environment, Option<Texture>)> {
        let baker = &self.baker;
        let (source, projection) = panorama.map_or((&skybox, None), |(source, projection)| (source, Some(projection)));
        let mut bake_diffuse = |mode| match mode {
            DiffuseIrradiance::Cubemap => baker
                .record_irradiance_map(batch, source, projection)
                .map(DiffuseEnvironment::Cubemap),
            mode => baker
                .project_diffuse_irradiance(batch, source, projection, mode)
                .map(DiffuseEnvironment::Sh),
        };
        let irradiance = bake_diffuse(self.diffuse_irradiance)?;
        let alternate_irradiance = if self.bake_diffuse_irradiance_variants {
            DiffuseIrradiance::ALL
                .into_iter()
                .filter(|mode| *mode != self.diffuse_irradiance)
                .map(|mode| bake_diffuse(mode).map(|irradiance| (mode, irradiance)))
                .collect::<VulkanResult<_>>()?
        } else {
            Vec::new()
        };
        let prefiltered = baker.record_prefilter_map(batch, &skybox)?;
        let lut = self.need_lut.then(|| baker.record_brdf_lut(batch)).transpose()?;
        Ok((
            Environment {
                skybox,
                irradiance,
                alternate_irradiance,
                prefiltered,
            },
            lut,
        ))
    }

    /// Stage a panorama or cube and submit all lighting passes without a host wait.
    pub fn submit(self, data: EnvironmentData, options: EnvironmentOptions) -> VulkanResult<PendingEnvironment> {
        self.submit_inner(data, options, true)
    }

    pub(super) fn submit_inner(
        self, data: EnvironmentData, options: EnvironmentOptions, allow_compute: bool,
    ) -> VulkanResult<PendingEnvironment> {
        let started = Instant::now();
        let baker = &self.baker;
        let device = &baker.device;
        let compute = device.queue_family(GpuQueue::Compute);
        let graphics = device.queue_family(GpuQueue::Graphics);
        let dedicated = allow_compute && compute != graphics && device.supports_compute_cube_mips(data.cube_format());
        let role = if dedicated { GpuQueue::Compute } else { GpuQueue::Graphics };
        let mut pools = Vec::new();
        let cmd = begin(device, role, &mut pools)?;
        // SAFETY: The batch, inputs, scratch allocations, pipelines and outputs
        // are moved into the pending bake before the submission can escape.
        let mut batch = unsafe { BakeBatch::new(cmd, dedicated) };
        let input = data.upload(device, options.max_size, Some(&mut batch.upload))?;
        let (skybox, panorama) = match input {
            UploadedEnvironment::Panorama(source, projection) => {
                let cube = baker.record_panorama(&mut batch, &source, projection, true, options.max_size)?;
                (cube, Some((source, projection)))
            }
            UploadedEnvironment::Cubemap(cube) => (cube, None),
        };
        let (environment, lut) = self.record_lighting(&mut batch, skybox, panorama.as_ref().map(|(t, p)| (t, *p)))?;
        let acquire = if dedicated {
            let acquire = begin(device, GpuQueue::Graphics, &mut pools)?;
            let textures = [&environment.skybox, &environment.prefiltered, environment.irradiance.texture()]
                .into_iter()
                .chain(environment.alternate_irradiance.iter().map(|(_, v)| v.texture()))
                .chain(lut.iter());
            let prior = ImageState {
                access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                ..ImageState::SAMPLED
            };
            let (releases, acquires): (Vec<_>, Vec<_>) = textures
                .map(|texture| {
                    let image = texture.image();
                    prior.ownership_transfer(
                        ImageState::SAMPLED,
                        image.handle(),
                        image.props().subresource_range(),
                        compute,
                        graphics,
                    )
                })
                .unzip();
            // SAFETY: Every output has reached SHADER_READ_ONLY_OPTIMAL.
            // Poll submits the matching acquires with an ALL_COMMANDS wait.
            unsafe {
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&releases));
                device.cmd_pipeline_barrier2(acquire, &vk::DependencyInfo::default().image_memory_barriers(&acquires));
                device.end_command_buffer(acquire)?;
            }
            Some(acquire)
        } else {
            None
        };
        let mut pending = PendingEnvironment {
            renderer: self.renderer,
            started,
            frame: self.frame,
            completion: None,
            acquire,
            _pools: pools,
            _batch: batch,
            _baker: baker.clone(),
            _panorama: panorama.map(|(t, _)| t),
            output: Some((environment, lut)),
        };
        unsafe {
            device.end_command_buffer(cmd)?;
            pending.completion = Some(device.submit(role, &[cmd], &[])?);
        }
        tracing::info!(queue = ?role, elapsed = ?started.elapsed(), "Submitted environment bake");
        Ok(pending)
    }
}

impl SceneRenderer {
    /// Resolve the requested pipelines once and snapshot the settings for an asset worker.
    pub fn environment_bake(&mut self) -> VulkanResult<EnvironmentBake> {
        if self.baker.is_none() {
            self.baker = Some(Arc::new(Baker::new(&self.engine)?));
        }
        let baker = self.baker.as_ref().unwrap();
        for mode in [DiffuseIrradiance::Sh2, DiffuseIrradiance::Sh4] {
            if self.bake_diffuse_irradiance_variants || mode == self.diffuse_irradiance {
                baker.prepare_sh(&self.engine, mode)?;
            }
        }
        Ok(EnvironmentBake {
            renderer: self.id,
            frame: self.engine.get_current_frame(),
            baker: baker.clone(),
            diffuse_irradiance: self.diffuse_irradiance,
            bake_diffuse_irradiance_variants: self.bake_diffuse_irradiance_variants,
            need_lut: self.brdf_lut.is_none(),
        })
    }

    /// Poll without blocking. Returns the new environment once, after all
    /// writes and any graphics ownership acquisition have completed.
    pub fn poll_environment_bake(&mut self, pending: &mut PendingEnvironment) -> VulkanResult<Option<EnvironmentId>> {
        if pending.renderer != self.id {
            return Err(VkError::invalid_argument(
                "poll_environment_bake",
                "pending",
                "belongs to another renderer",
            ));
        }
        let point = pending
            .completion
            .as_ref()
            .ok_or_else(|| VkError::invalid_argument("poll_environment_bake", "pending", "already published"))?;
        if !point.is_complete()? {
            return Ok(None);
        }
        if let Some(cmd) = pending.acquire {
            // Defer the graphics wait until compute is done, so unrelated
            // frames are never queued behind the lighting bake.
            let wait = point.at(vk::PipelineStageFlags2::ALL_COMMANDS);
            pending.completion = Some(unsafe { self.device().submit_graphics(&[cmd], &[wait]) }?);
            pending.acquire = None;
            return Ok(None);
        }
        pending.completion = None;
        let (environment, lut) = pending.output.take().expect("unpublished bake");
        tracing::info!(
            frames = self.engine.get_current_frame().saturating_sub(pending.frame),
            elapsed = ?pending.started.elapsed(),
            "Completed environment bake"
        );
        Ok(Some(self.register_environment(environment, lut)))
    }
}

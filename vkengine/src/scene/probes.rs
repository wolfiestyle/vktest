//! Progressive, raster-only diffuse lighting for static scenes.
use super::mesh::{OpaqueScene, ProbeRenderer, ProbeView};
use super::{EnvironmentId, Scene};
use crate::device::{ImageParams, VkBuffer};
use crate::engine::offscreen::{FACE_BYTES, PROBE_SIZE, ProbeCapture};
use crate::renderer::{MeshLighting, ShIrradiance};
use crate::{CmdBufferRing, ComputePayload, CreateFromInfo, ImageState, Pipeline, Texture, VkOwned, VulkanEngine, VulkanResult};
use ash::vk;
use bytemuck_derive::{Pod, Zeroable};
use glam::{Mat4, UVec3, Vec3};
use inline_spirv::include_spirv;
use std::{slice, sync::Arc};

// At most 12^3 captures (20.25 MiB). The longest axis has eleven cells.
const MAX_AXIS: u32 = 12;
const PROJECT_BATCH: u32 = 32;
const BOUNCES: u32 = 2;

#[derive(Debug)]
struct UniformGrid {
    origin: Vec3,
    spacing: f32,
    dims: UVec3,
}

impl UniformGrid {
    fn fit(min: Vec3, max: Vec3) -> Option<Self> {
        let extent = max - min;
        let spacing = extent.max_element() / (MAX_AXIS - 1) as f32;
        if !spacing.is_finite() || spacing <= 0.0 || !extent.cmpge(Vec3::ZERO).all() {
            return None;
        }
        let cells = (extent / spacing).ceil().as_uvec3().clamp(UVec3::ONE, UVec3::splat(MAX_AXIS - 1));
        let origin = min + (extent - cells.as_vec3() * spacing) * 0.5;
        Some(Self {
            origin,
            spacing,
            dims: cells + 1,
        })
    }

    fn positions(&self) -> Vec<Vec3> {
        let mut positions = Vec::new();
        for z in 0..self.dims.z {
            for y in 0..self.dims.y {
                for x in 0..self.dims.x {
                    positions.push(self.origin + UVec3::new(x, y, z).as_vec3() * self.spacing);
                }
            }
        }
        positions
    }
}

// Match getCubemapDir, including the sign of the vertical face coordinate.
fn capture_matrices(position: Vec3, range: f32) -> [Mat4; 6] {
    let near = range * 0.0002;
    let scale = range / (range - near);
    let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z];
    [(x, y), (-x, y), (y, -z), (-y, z), (z, y), (-z, y)].map(|(dir, up)| {
        let row = |axis: Vec3| axis.extend(-axis.dot(position));
        let depth = row(dir);
        Mat4::from_rows(row(up.cross(dir)), row(-up), (depth - glam::Vec4::W * near) * scale, depth)
    })
}

#[derive(Default)]
struct Progress {
    captured: u32,
    pass: u32,
    projected: u32,
}

impl Progress {
    fn advance(&mut self, count: u32) {
        if self.captured < count {
            self.captured += 1;
        } else if self.pass <= BOUNCES {
            self.projected += PROJECT_BATCH.min(count - self.projected);
            if self.projected == count {
                self.pass += 1;
                self.projected = 0;
            }
        }
    }

    fn relight(&mut self) {
        self.pass = 0;
        self.projected = 0;
    }
}

pub(super) struct ProbeBake {
    geometry: Arc<VkBuffer>,
    environment: EnvironmentId,
    grid: UniformGrid,
    positions: Vec<Vec3>,
    range: f32,
    capture: ProbeRenderer,
    projection: Projection,
    progress: Progress,
}

impl ProbeBake {
    pub(super) fn matches(&self, scene: &OpaqueScene) -> bool {
        scene.geometry_key().is_some_and(|key| Arc::ptr_eq(key, &self.geometry))
    }

    pub(super) fn new(
        engine: &VulkanEngine, scene: &Scene, opaque: &OpaqueScene, environment: EnvironmentId,
    ) -> VulkanResult<Option<Self>> {
        let (Some(geometry), Some(bounds)) = (opaque.geometry_key(), scene.visible_bounds()) else {
            return Ok(None);
        };
        let Some(grid) = UniformGrid::fit(bounds.min, bounds.max) else {
            return Ok(None);
        };
        let positions = grid.positions();
        Ok(Some(Self {
            geometry: geometry.clone(),
            environment,
            range: (bounds.max - bounds.min).length() * 2.0,
            capture: ProbeRenderer::new(engine, opaque)?,
            projection: Projection::new(engine, &positions)?,
            progress: Progress::default(),
            positions,
            grid,
        }))
    }

    pub(super) fn status(&self) -> String {
        let p = &self.progress;
        let count = self.positions.len();
        if p.captured < count as u32 {
            format!("Capturing probes  {} / {count}", p.captured)
        } else if p.pass <= BOUNCES {
            let stage = if p.pass == 0 {
                "Skylight".into()
            } else {
                format!("Bounce {}", p.pass)
            };
            format!("{stage}  {} / {count}", p.projected)
        } else {
            format!("{count} probes, {BOUNCES} bounces complete")
        }
    }

    pub(super) fn submitted(&mut self) {
        self.progress.advance(self.positions.len() as u32);
    }

    pub(super) fn lighting(&self) -> Option<&ShIrradiance> {
        self.progress
            .pass
            .checked_sub(1)
            .map(|pass| &self.projection.volumes[pass as usize])
    }

    pub(super) fn record(
        &mut self, engine: &VulkanEngine, scene: &Scene, opaque: &OpaqueScene, lighting: MeshLighting<'_>, environment: EnvironmentId,
        sky: &Texture,
    ) -> VulkanResult<(Option<ProbeCapture>, Option<ComputePayload>)> {
        if self.environment != environment {
            self.environment = environment;
            self.progress.relight();
        }
        let p = &self.progress;
        if let Some(&position) = self.positions.get(p.captured as usize) {
            let matrices = capture_matrices(position, self.range);
            let capture = self.capture.capture(
                engine,
                opaque,
                &scene.meshes,
                lighting,
                ProbeView {
                    index: p.captured,
                    position,
                    matrices,
                },
                self.projection.samples.clone(),
            )?;
            return Ok((Some(capture), None));
        }
        if p.pass > BOUNCES {
            return Ok((None, None));
        }
        let params = Params {
            grid: self.grid.origin.extend(self.grid.spacing).to_array(),
            dimensions: self.grid.dims.as_vec3().extend(0.0).to_array(),
            first: p.projected,
            bounce: p.pass,
            size: PROBE_SIZE,
        };
        Ok((None, Some(self.projection.record(engine, sky, params)?)))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    grid: [f32; 4],
    dimensions: [f32; 4],
    first: u32,
    bounce: u32,
    size: u32,
}

// Projection indexes captures and positions only by stable ID. Grid metadata is
// forwarded for sampleProbeVolume, the sole spatial lookup in the shaders.
struct Projection {
    samples: Arc<VkBuffer>,
    positions: Arc<VkBuffer>,
    count: u32,
    volumes: [ShIrradiance; BOUNCES as usize + 1],
    commands: CmdBufferRing,
    pipeline: Arc<Pipeline>,
    layout: Arc<VkOwned<vk::DescriptorSetLayout>>,
}

impl Projection {
    fn new(engine: &VulkanEngine, positions: &[Vec3]) -> VulkanResult<Self> {
        let device = engine.device();
        let count = positions.len() as u32;
        let samples = device.allocate_gpu_buffer(
            u64::from(count) * 6 * FACE_BYTES,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let coords: Vec<_> = positions.iter().map(|p| p.extend(0.0).to_array()).collect();
        let mut positions = device.allocate_cpu_buffer(u64::from(count) * 16, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        positions.map()?.write_slice(&coords, 0);

        let volume = || -> VulkanResult<ShIrradiance> {
            let params = ImageParams {
                width: 11,
                height: count,
                format: vk::Format::R32G32B32A32_SFLOAT,
                ..Default::default()
            };
            let mut coefficients = Texture::new_empty(device, params, vk::ImageCreateFlags::empty(), None)?;
            // This descriptor is only exposed after the entire pass has been submitted.
            coefficients.info.image_layout = ImageState::SAMPLED.layout;
            Ok(ShIrradiance { coefficients, count: 9 })
        };
        let bindings = [0, 1, 2, 3, 4, 5].map(|binding| {
            let kind = match binding {
                0 | 1 => vk::DescriptorType::STORAGE_BUFFER,
                5 => vk::DescriptorType::STORAGE_IMAGE,
                _ => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            };
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(kind)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        let set = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        let shader = vk::ShaderModuleCreateInfo::default().code(include_spirv!("src/shaders/probe_project.comp.glsl", comp, glsl));
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<Params>() as u32);
        // SAFETY: Bindings and push constants match probe_project.comp.glsl.
        let (pipeline, layout) = unsafe {
            let layout = set.create_owned(device)?;
            let shader = shader.create_owned(device)?;
            let pipeline = Pipeline::builder_compute(*shader)
                .descriptor_layout(&layout)
                .push_constants(&[range])
                .build(engine)?;
            (pipeline, layout)
        };
        Ok(Self {
            samples: Arc::new(samples),
            positions: Arc::new(positions),
            count,
            volumes: [volume()?, volume()?, volume()?],
            commands: CmdBufferRing::new(device)?,
            pipeline: Arc::new(pipeline),
            layout: Arc::new(layout),
        })
    }

    fn record(&mut self, engine: &VulkanEngine, sky: &Texture, params: Params) -> VulkanResult<ComputePayload> {
        let mut commands = engine.compute_context().begin_compute(&mut self.commands)?;
        let cmd = commands.command_buffer();
        commands.bind_pipeline(&self.pipeline)?;
        commands.push_constant_block(&params)?;
        commands.keep_alive(self.layout.clone());
        commands.keep_alive(self.samples.clone());
        commands.keep_alive(self.positions.clone());
        let pass = params.bounce as usize;
        let output = &self.volumes[pass].coefficients;
        let direct = if pass == 0 {
            engine.default_texture()
        } else {
            &self.volumes[0].coefficients
        };
        let previous = if pass == 0 { direct } else { &self.volumes[pass - 1].coefficients };
        let sampler = engine.get_sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE.into())?;
        let buffers = [self.samples.descriptor(), self.positions.descriptor()];
        commands.keep_alive(output.storage.clone());
        let images = [sky, direct, previous].map(|texture| {
            commands.keep_alive(texture.storage.clone());
            texture.info.sampler(sampler)
        });
        let storage = output.info.image_layout(ImageState::COMPUTE_STORAGE_WRITE.layout);
        let writes = std::array::from_fn::<_, 6, _>(|i| {
            let write = vk::WriteDescriptorSet::default().dst_binding(i as u32);
            match i {
                0 | 1 => write
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(slice::from_ref(&buffers[i])),
                5 => write
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(slice::from_ref(&storage)),
                _ => write
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(slice::from_ref(&images[i - 2])),
            }
        });
        let batch = PROJECT_BATCH.min(self.count - params.first);
        // SAFETY: The engine barriers surround each batch, including prior frame reads
        // and capture copies. Discard old results on restart, publish only full passes.
        unsafe {
            if params.first == 0 {
                output
                    .image()
                    .cmd_transition_layout(cmd, ImageState::UNDEFINED, ImageState::COMPUTE_STORAGE_WRITE);
            }
            commands.push_descriptor_set(0, &writes)?;
            commands.dispatch([batch, 1, 1])?;
            if params.first + batch == self.count {
                output
                    .image()
                    .cmd_transition_layout(cmd, ImageState::COMPUTE_STORAGE_WRITE, ImageState::SAMPLED);
            }
        }
        commands.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_covers_flat_scene_with_x_fastest_ids() {
        let min = Vec3::new(-5.0, 2.0, -1.5);
        let max = Vec3::new(6.0, 2.0, 1.25);
        let grid = UniformGrid::fit(min, max).unwrap();
        let positions = grid.positions();
        assert_eq!(grid.dims, UVec3::new(12, 2, 4));
        assert!(positions[0].cmple(min).all());
        assert!(positions.last().unwrap().cmpge(max).all());
        assert_eq!(positions[1] - positions[0], Vec3::X);
        assert_eq!(positions[12] - positions[0], Vec3::Y);
        assert_eq!(positions[24] - positions[0], Vec3::Z);
        assert!(UniformGrid::fit(min, min).is_none());
    }

    #[test]
    fn face_projection_matches_cubemap_texel_orientation() {
        let position = Vec3::new(-7.0, 4.0, 2.0);
        let (u, v) = (0.25, -0.75);
        let dirs = [
            [1.0, -v, -u],
            [-1.0, -v, u],
            [u, 1.0, v],
            [u, -1.0, -v],
            [u, -v, 1.0],
            [-u, -v, -1.0],
        ];
        for (matrix, dir) in capture_matrices(position, 100.0).into_iter().zip(dirs) {
            let p = matrix * (position + Vec3::from_array(dir)).extend(1.0);
            assert!((p.x / p.w - u).abs() < 1e-5 && (p.y / p.w - v).abs() < 1e-5);
            assert!(p.z > 0.0 && p.z < p.w);
        }
    }

    #[test]
    fn only_complete_passes_are_published_and_relighting_skips_capture() {
        let mut p = Progress::default();
        let count = PROJECT_BATCH + 1;
        for _ in 0..count {
            p.advance(count);
        }
        for pass in 0..=BOUNCES {
            p.advance(count);
            assert_eq!(p.pass, pass);
            p.advance(count);
            assert_eq!(p.pass, pass + 1);
        }
        p.relight();
        assert_eq!(p.captured, count);
        assert_eq!((p.pass, p.projected), (0, 0));
    }

    #[cfg(all(feature = "winit", any(target_os = "windows", target_os = "linux")))]
    #[test]
    #[ignore = "requires a Vulkan device, validation layers and a window system"]
    #[allow(deprecated)]
    fn raster_probe_bake() -> Result<(), Box<dyn std::error::Error>> {
        use crate::model::{
            Aabb, Indices, MaterialDesc, MaterialId, MeshData, MeshId, MeshInstance, MeshPrimitive, ModelData, SceneData, Vertex,
        };
        use crate::scene::{Frame, SceneRenderer};
        #[cfg(target_os = "windows")]
        use winit::platform::windows::EventLoopBuilderExtWindows as _;
        #[cfg(target_os = "linux")]
        use winit::platform::x11::EventLoopBuilderExtX11 as _;
        use winit::{event_loop::EventLoop, window::Window};

        let _ = tracing_subscriber::fmt().with_max_level(tracing::Level::WARN).try_init();
        let events = EventLoop::builder().with_any_thread(true).build()?;
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_visible(false)
                    .with_inner_size(winit::dpi::PhysicalSize::new(128, 128)),
            )?,
        );
        let mut renderer = SceneRenderer::new(window, "Probe bake", Default::default())?;
        let bounds = Aabb {
            min: Vec3::new(-5.5, -1.0, 0.0),
            max: Vec3::new(5.5, 1.0, 0.0),
        };
        let model = renderer.upload_model(&ModelData {
            meshes: vec![MeshData {
                vertices: [[-5.5, -1.0, 0.0], [5.5, -1.0, 0.0], [5.5, 1.0, 0.0], [-5.5, 1.0, 0.0]]
                    .map(|position| Vertex {
                        position,
                        normal_tangent: [0, 0, 32767, 0],
                        ..Default::default()
                    })
                    .into(),
                indices: Indices::U16(vec![0, 1, 2, 0, 2, 3]),
                primitives: vec![MeshPrimitive {
                    indices: 0..6,
                    vertices: 0..4,
                    bounds: Some(bounds),
                    material: Some(MaterialId(0)),
                    ..Default::default()
                }],
                ..Default::default()
            }],
            materials: vec![MaterialDesc {
                metallic: 0.0,
                ..Default::default()
            }],
            scenes: vec![SceneData {
                instances: vec![MeshInstance {
                    mesh: MeshId(0),
                    transform: glam::Affine3A::IDENTITY,
                    name: None,
                    enabled: true,
                }],
                ..Default::default()
            }],
            ..Default::default()
        })?;
        let scene = renderer.scene_id(model, 0)?;
        let camera = crate::Camera::default();
        renderer.set_probes_enabled(true);
        let mut sky_mask = None;
        for (index, color) in [[255; 3], [0; 3]].into_iter().enumerate() {
            let environment = Some(renderer.create_uniform_environment(color)?);
            for _ in 0..if index == 0 { 90 } else { 14 } {
                renderer.render(Frame {
                    scene,
                    camera: &camera,
                    lights: &[],
                    environment,
                    background: Default::default(),
                    overlay: None,
                })?;
            }
            let bake = renderer.probes.as_ref().unwrap();
            assert_eq!(bake.progress.pass, BOUNCES + 1);
            // Probe 17 is just behind the wall. +Z hits it, -Z sees open sky.
            let device = renderer.device();
            let mut values = [[[0.0_f32; 4]; 9]; 3];
            let mut readback = device.allocate_cpu_buffer(size_of_val(&values) as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
            let commands = device.begin_one_time_commands()?;
            let cmd = commands.buffer();
            for (i, volume) in bake.projection.volumes.iter().enumerate() {
                let image = volume.coefficients.image();
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(i as u64 * size_of_val(&values[0]) as u64)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    )
                    .image_offset(vk::Offset3D { x: 0, y: 17, z: 0 })
                    .image_extent(vk::Extent3D {
                        width: 9,
                        height: 1,
                        depth: 1,
                    });
                // SAFETY: All three passes precede this copy on the graphics queue.
                unsafe {
                    image.cmd_transition_layout(cmd, ImageState::SAMPLED, ImageState::COPY_SRC);
                    device.cmd_copy_image_to_buffer(cmd, image.handle(), ImageState::COPY_SRC.layout, readback.handle(), &[region]);
                    image.cmd_transition_layout(cmd, ImageState::COPY_SRC, ImageState::SAMPLED);
                }
            }
            let host = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ);
            unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[host])) };
            commands.submit_and_wait()?;
            // SAFETY: The coherent mapping is read only after the copy and host barrier complete.
            unsafe { readback.map()?.read_bytes(bytemuck::cast_slice_mut(&mut values), 0) };
            for row in values {
                let mask = row.map(|c| c[3]);
                assert_eq!(*sky_mask.get_or_insert(mask), mask);
                // At the poles only the constant, z and 3z²-1 terms survive.
                let blocked = mask[0] + mask[2] + 2.0 * mask[6];
                let open = mask[0] - mask[2] + 2.0 * mask[6];
                assert!(blocked < 0.15 && open > 0.85, "{mask:?}");
            }
            let [direct, first, second] = values.map(|row| row[0][0]);
            if index == 0 {
                assert!(direct > 0.4 && direct < 0.9 && first > direct && second >= first, "{values:?}");
            } else {
                assert!(values.iter().flatten().all(|c| c[..3] == [0.0; 3]));
            }
        }
        renderer.set_probes_enabled(false);
        Ok(())
    }
}

//! egui rendering for vkengine's scene overlay interface.

use ash::vk;
use bytemuck::{Pod, Zeroable};
use egui::epaint::{ImageDelta, Primitive, Vertex};
use egui::{ClippedPrimitive, Context, FullOutput, PlatformOutput, TextureId, TexturesDelta, Ui, ViewportId};
use egui_winit::{EventResponse, State};
use glam::{Mat4, camera::rh::proj::vulkan};
use inline_spirv::include_spirv;
use std::collections::{HashMap, HashSet};
use std::mem::{offset_of, size_of};
use std::slice;
use std::sync::Arc;
use std::time::{Duration, Instant};
use vkengine::scene::{Overlay, OverlayContext};
use vkengine::{
    CmdBufferRing, CreateFromInfo, DrawPayload, FormatInfo, GraphicsPipelineTarget, ImageData, Pipeline, PipelineMode,
    RecordingDrawCommands, Shader, Texture, TextureOptions, UploadBuffer, VertexInput, VkBuffer, VkError, VkOwned, VulkanDevice,
    VulkanResult,
};
use winit::event::WindowEvent;
use winit::window::Window;

pub use egui;

const MIN_FRAME_TIME: Duration = Duration::from_micros(1_000_000 / 60);
const INITIAL_BUFFER_SIZE: u64 = 65536;

/// An egui renderer for a winit window. Forward events and build widgets on the event-loop thread.
pub struct EguiOverlay {
    device: Arc<VulkanDevice>,
    context: Context,
    winit_state: State,
    frame_output: Option<FullOutput>,
    platform_output: Option<PlatformOutput>,
    primitives: Vec<ClippedPrimitive>,
    textures: HashMap<TextureId, Texture>,
    textures_to_free: HashSet<TextureId>,
    shader: Shader,
    pipeline: Option<(GraphicsPipelineTarget, Arc<Pipeline>)>,
    set_layout: VkOwned<vk::DescriptorSetLayout>,
    push_constants: vk::PushConstantRange,
    buffers: UploadBuffer,
    buffers_dirty: bool,
    local_frame: u64,
    total_vert_size: vk::DeviceSize,
    cmd_buffers: CmdBufferRing,
    last_draw_time: Option<Instant>,
}

impl EguiOverlay {
    pub fn new(window: &Window, device: &Arc<VulkanDevice>) -> VulkanResult<Self> {
        // SAFETY: Both stage modules are built from the engine shaders at compile time.
        let shader = unsafe {
            Shader::new(
                device,
                include_spirv!("src/shaders/gui.vert.glsl", vert, glsl),
                include_spirv!("src/shaders/gui.frag.glsl", frag, glsl),
            )
        }?;
        let sampler = device.get_sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE.into())?;
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .immutable_samplers(slice::from_ref(&sampler))];
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        // SAFETY: The binding borrows the sampler obtained from this engine.
        let mut set_layout = unsafe { info.create_owned(device) }?;
        set_layout.set_debug_name("UiRenderer desc layout");
        let push_constants = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .size(size_of::<PushConstants>() as _);
        let buffers = UploadBuffer::new(
            device,
            INITIAL_BUFFER_SIZE,
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER,
            "UiRenderer buffer",
        )?;

        let cmd_buffers = CmdBufferRing::new(device)?;

        let context = egui::Context::default();
        let winit_state = State::new(context.clone(), ViewportId::ROOT, &window, None, None, None);

        Ok(Self {
            device: Arc::clone(device),
            context,
            winit_state,
            frame_output: None,
            platform_output: None,
            primitives: vec![],
            textures: Default::default(),
            textures_to_free: HashSet::new(),
            shader,
            pipeline: None,
            set_layout,
            push_constants,
            buffers,
            buffers_dirty: false,
            local_frame: 0,
            total_vert_size: 0,
            cmd_buffers,
            last_draw_time: None,
        })
    }

    pub fn event_input(&mut self, window: &Window, event: &WindowEvent) -> EventResponse {
        self.winit_state.on_window_event(window, event)
    }

    pub fn run(&mut self, window: &Window, run_ui: impl FnMut(&mut Ui)) {
        let now = Instant::now();
        if self.last_draw_time.is_none_or(|last_draw| now - last_draw >= MIN_FRAME_TIME) {
            self.last_draw_time = Some(now);
            let raw_input = self.winit_state.take_egui_input(window);
            let output = self.context.run_ui(raw_input, run_ui);
            if let Some(pending) = &mut self.frame_output {
                pending.append(output);
            } else {
                self.frame_output = Some(output);
            }
        }
        if let Some(output) = self.platform_output.take() {
            self.winit_state.handle_platform_output(window, output);
        }
    }

    /// Record a draw for the supplied target, including when driving `VulkanEngine` directly.
    pub fn draw(&mut self, context: &OverlayContext<'_>) -> VulkanResult<DrawPayload> {
        self.prepare_pipeline(context)?;
        if let Some(output) = &mut self.frame_output {
            let device = &self.device;
            let textures = &mut self.textures;
            apply_texture_updates(&mut output.textures_delta, |id, image| {
                Self::update_texture(device, textures, id, image)
            })?;
        }
        if let Some(mut output) = self.frame_output.take() {
            self.local_frame += 1;
            self.platform_output = Some(output.platform_output);
            self.primitives = self.context.tessellate(output.shapes, output.pixels_per_point);
            self.textures_to_free.extend(output.textures_delta.free.drain());
            self.buffers_dirty = true;
        }
        if self.buffers_dirty {
            self.update_buffers()?;
            self.buffers_dirty = false;
        }

        let mut recording = context.begin_draw(&mut self.cmd_buffers)?;
        let resources = UiDrawResources {
            pipeline: &self.pipeline.as_ref().unwrap().1,
            buffer: self.buffers.shared_buffer(self.local_frame),
            primitives: &self.primitives,
            textures: &self.textures,
            scale: self.context.pixels_per_point(),
            total_vert_size: self.total_vert_size,
        };
        resources.build_draw_commands(&mut recording, context)?;
        let payload = recording.finish()?;
        if self.textures_to_free.is_empty() {
            return Ok(payload);
        }

        // Draws between egui frames reuse these primitives, so keep their textures available.
        let referenced_textures: HashSet<_> = self
            .primitives
            .iter()
            .filter_map(|primitive| match &primitive.primitive {
                Primitive::Mesh(mesh) => Some(mesh.texture_id),
                Primitive::Callback(_) => None,
            })
            .collect();
        self.textures_to_free.retain(|id| {
            let referenced = referenced_textures.contains(id);
            if !referenced {
                self.textures.remove(id);
            }
            referenced
        });
        Ok(payload)
    }

    fn update_texture(
        device: &Arc<VulkanDevice>, textures: &mut HashMap<TextureId, Texture>, id: TextureId, image: &ImageDelta,
    ) -> VulkanResult<()> {
        let egui::ImageData::Color(img) = &image.image;
        let bytes = bytemuck::cast_slice::<egui::Color32, u8>(&img.pixels);
        let size = img.size.map(|v| v as u32).into();
        match image.pos {
            None => {
                let texture = Texture::new(
                    device,
                    size,
                    // egui filters and multiplies these gamma-encoded values in the fragment shader.
                    vk::Format::R8G8B8A8_UNORM,
                    ImageData::Single(bytes),
                    None,
                    TextureOptions {
                        gen_mipmaps: false,
                        swizzle: None,
                    },
                )?;
                textures.insert(id, texture);
            }
            Some(pos) => {
                if let Some(tex) = textures.get_mut(&id) {
                    tex.update(pos.map(|n| n as u32).into(), size, bytes)?;
                } else {
                    eprintln!("Error: received ImageDelta update on undefined texture {id:?}");
                }
            }
        }
        Ok(())
    }

    fn update_buffers(&mut self) -> VulkanResult<()> {
        // get combined buffer size for a single shared allocation
        let (total_verts, total_idx) = self.primitives.iter().fold((0, 0), |acc, prim| match &prim.primitive {
            Primitive::Mesh(mesh) => (acc.0 + mesh.vertices.len(), acc.1 + mesh.indices.len()),
            _ => acc,
        });
        let total_vert_size = total_verts * size_of::<Vertex>();
        let total_bytes = total_vert_size + total_idx * size_of::<u32>();
        self.total_vert_size = total_vert_size as _;
        // allocate more buffer space if necessary
        let buffer = self.buffers.for_overwrite(self.local_frame)?;
        let resized = buffer.ensure_capacity(total_bytes as _, false)?;
        if resized {
            buffer.set_debug_name("UiRenderer buffer");
        }
        // write vertices and indices on the same buffer
        let mut vert_offset = 0;
        let mut idx_offset = total_vert_size / size_of::<u32>();
        let mut mem = buffer.map()?;
        for prim in &self.primitives {
            match &prim.primitive {
                Primitive::Mesh(mesh) => {
                    mem.write_slice(&mesh.vertices, vert_offset);
                    mem.write_slice(&mesh.indices, idx_offset);
                    vert_offset += mesh.vertices.len();
                    idx_offset += mesh.indices.len();
                }
                Primitive::Callback(_) => (),
            }
        }
        Ok(())
    }

    fn prepare_pipeline(&mut self, context: &OverlayContext<'_>) -> VulkanResult<()> {
        if !Arc::ptr_eq(&self.device, context.device()) {
            return Err(VkError::InvalidArgument("UI renderer belongs to another device"));
        }
        let target = context.target();
        if self.pipeline.as_ref().is_none_or(|(current, _)| *current != target) {
            let pipeline = Self::create_pipeline(context, &self.shader, &self.set_layout, &self.push_constants)?;
            self.pipeline = Some((target, Arc::new(pipeline)));
        }
        Ok(())
    }

    fn create_pipeline(
        context: &OverlayContext<'_>, shader: &Shader, set_layout: &vk::DescriptorSetLayout, push_constants: &vk::PushConstantRange,
    ) -> VulkanResult<Pipeline> {
        let target_is_srgb = vk::Bool32::from(FormatInfo::is_srgb(context.target().color_format()));
        let specialization = vk::SpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: size_of::<vk::Bool32>(),
        };
        let builder = Pipeline::builder_graphics(shader)
            .vertex_input::<UiVertex>()
            .descriptor_layout(set_layout)
            .push_constants(slice::from_ref(push_constants))
            .mode(PipelineMode::Overlay)
            .spec_constants(slice::from_ref(&specialization), bytemuck::bytes_of(&target_is_srgb));
        // SAFETY: The live layouts and shader are from this device and the ranges match the shader interface.
        unsafe { context.build_pipeline(builder) }
    }
}

impl Overlay for EguiOverlay {
    fn record(&mut self, context: &OverlayContext<'_>) -> VulkanResult<Option<DrawPayload>> {
        self.draw(context).map(Some)
    }
}

impl Drop for EguiOverlay {
    fn drop(&mut self) {
        if let Some(output) = self.frame_output.take() {
            output.drop_without_applying_deltas();
        }
    }
}

struct UiDrawResources<'a> {
    pipeline: &'a Arc<Pipeline>,
    buffer: &'a Arc<VkBuffer>,
    primitives: &'a [ClippedPrimitive],
    textures: &'a HashMap<TextureId, Texture>,
    scale: f32,
    total_vert_size: vk::DeviceSize,
}

impl UiDrawResources<'_> {
    fn build_draw_commands(&self, recording: &mut RecordingDrawCommands<'_>, context: &OverlayContext<'_>) -> VulkanResult<()> {
        let cmd_buffer = recording.command_buffer();
        let device = context.device();
        // SAFETY: The recorder owns the slot and the label drops before recording ends.
        let _label = unsafe { device.begin_command_label(cmd_buffer, c"egui", [0.6, 0.2, 0.4, 1.0]) };
        recording.bind_pipeline(self.pipeline)?;
        unsafe {
            device.cmd_set_viewport(cmd_buffer, 0, &[context.viewport()]);
        }
        let extent = context.extent();
        let constants = PushConstants {
            proj: gui_projection(extent),
            scale: self.scale,
            _unused: Default::default(),
        };
        unsafe {
            self.pipeline
                .layout()
                .cmd_push_constants(cmd_buffer, vk::ShaderStageFlags::VERTEX, 0, bytemuck::bytes_of(&constants));
        }

        let mut buffers_bound = false;
        let mut vert_offset = 0;
        let mut idx_offset = 0;
        for prim in self.primitives {
            match &prim.primitive {
                Primitive::Mesh(mesh) => {
                    let n_vert = mesh.vertices.len() as i32;
                    let n_idx = mesh.indices.len() as u32;
                    if n_idx != 0
                        && let Some(scissor) = scissor_rect(prim.clip_rect, self.scale, extent)
                    {
                        if !buffers_bound {
                            recording.bind_vertex_buffer(self.buffer, 0, 0)?;
                            recording.bind_index_buffer(self.buffer, self.total_vert_size, vk::IndexType::UINT32)?;
                            buffers_bound = true;
                        }
                        let texture = self.textures.get(&mesh.texture_id).unwrap_or_else(|| context.default_texture());
                        recording.keep_texture_alive(texture);
                        let image = texture.info();
                        let desc_writes = vk::WriteDescriptorSet::default()
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(slice::from_ref(&image));
                        unsafe {
                            device.cmd_set_scissor(cmd_buffer, 0, &[scissor]);
                            self.pipeline.layout().cmd_push_descriptor_set(
                                cmd_buffer,
                                vk::PipelineBindPoint::GRAPHICS,
                                0,
                                slice::from_ref(&desc_writes),
                            );
                            device.cmd_draw_indexed(cmd_buffer, n_idx, 1, idx_offset, vert_offset, 0);
                        }
                    }
                    // The upload buffer includes meshes whose clip rectangles are empty.
                    vert_offset += n_vert;
                    idx_offset += n_idx;
                }
                Primitive::Callback(cb) => {
                    eprintln!("Unimplemented: paint callback: {cb:?}");
                }
            }
        }
        Ok(())
    }
}

#[repr(transparent)]
#[derive(Clone, Copy)]
struct UiVertex(Vertex);

impl VertexInput for UiVertex {
    fn binding_desc(binding: u32) -> vk::VertexInputBindingDescription {
        vk::VertexInputBindingDescription::default()
            .binding(binding)
            .stride(size_of::<Self>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX)
    }

    fn attr_desc(binding: u32) -> Vec<vk::VertexInputAttributeDescription> {
        [
            (vk::Format::R32G32_SFLOAT, offset_of!(Vertex, pos)),
            (vk::Format::R32G32_SFLOAT, offset_of!(Vertex, uv)),
            (vk::Format::R8G8B8A8_UNORM, offset_of!(Vertex, color)),
        ]
        .into_iter()
        .enumerate()
        .map(|(location, (format, offset))| {
            vk::VertexInputAttributeDescription::default()
                .binding(binding)
                .location(location as u32)
                .format(format)
                .offset(offset as u32)
        })
        .collect()
    }
}

fn apply_texture_updates(delta: &mut TexturesDelta, mut apply: impl FnMut(TextureId, &ImageDelta) -> VulkanResult<()>) -> VulkanResult<()> {
    for (&id, images) in &mut delta.set {
        let mut applied = 0;
        let result: VulkanResult<()> = images.iter().try_for_each(|image| {
            apply(id, image)?;
            applied += 1;
            Ok(())
        });
        // Preserve the failed update and any later patches for the next draw.
        images.drain(..applied);
        result?;
    }
    delta.set.clear();
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PushConstants {
    proj: Mat4,
    scale: f32,
    _unused: [f32; 3],
}

fn gui_projection(extent: vk::Extent2D) -> Mat4 {
    // GUI pixels start at the top, so pass the bottom bound before the top bound.
    vulkan::orthographic(0.0, extent.width as f32, extent.height as f32, 0.0, 0.0, 1.0)
}

fn scissor_rect(rect: egui::Rect, scale: f32, framebuffer: vk::Extent2D) -> Option<vk::Rect2D> {
    // Float-to-u32 conversion saturates at zero. Vulkan also bounds each far edge to i32::MAX.
    let to_pixel = |point: f32, limit: u32| ((point * scale).round() as u32).min(limit.min(i32::MAX as u32));
    let min_x = to_pixel(rect.min.x, framebuffer.width);
    let min_y = to_pixel(rect.min.y, framebuffer.height);
    let max_x = to_pixel(rect.max.x, framebuffer.width);
    let max_y = to_pixel(rect.max.y, framebuffer.height);
    if min_x >= max_x || min_y >= max_y {
        return None;
    }

    Some(vk::Rect2D {
        offset: vk::Offset2D {
            x: min_x as i32,
            y: min_y as i32,
        },
        extent: vk::Extent2D {
            width: max_x - min_x,
            height: max_y - min_y,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn describes_ui_vertex_attributes_in_shader_location_order() {
        let binding = UiVertex::binding_desc(2);
        assert_eq!(binding.binding, 2);
        assert_eq!(binding.stride as usize, size_of::<Vertex>());
        assert_eq!(binding.input_rate, vk::VertexInputRate::VERTEX);
        let attributes = UiVertex::attr_desc(binding.binding);
        let expected = [
            (vk::Format::R32G32_SFLOAT, offset_of!(Vertex, pos)),
            (vk::Format::R32G32_SFLOAT, offset_of!(Vertex, uv)),
            (vk::Format::R8G8B8A8_UNORM, offset_of!(Vertex, color)),
        ];
        assert_eq!(attributes.len(), expected.len());
        for (location, (attribute, (format, offset))) in attributes.iter().zip(expected).enumerate() {
            assert_eq!(attribute.binding, binding.binding);
            assert_eq!(attribute.location as usize, location);
            assert_eq!(attribute.format, format);
            assert_eq!(attribute.offset as usize, offset);
        }
    }
    use glam::Vec3;

    #[test]
    fn gui_projection_maps_pixels_top_to_bottom_in_the_positive_height_viewport() {
        let projection = gui_projection(vk::Extent2D { width: 800, height: 600 });

        for (pixel, ndc) in [
            (Vec3::ZERO, Vec3::new(-1.0, -1.0, 0.0)),
            (Vec3::new(400.0, 300.0, 0.0), Vec3::ZERO),
            (Vec3::new(800.0, 600.0, 0.0), Vec3::new(1.0, 1.0, 0.0)),
        ] {
            let projected = projection.project_point3(pixel);
            assert!(
                projected.abs_diff_eq(ndc, 1e-5),
                "expected {pixel:?} to project to {ndc:?}, got {projected:?}"
            );
        }
    }

    #[test]
    fn scissor_rect_rounds_each_edge_at_fractional_scale() {
        let rect = egui::Rect::from_min_max(egui::pos2(0.5, 1.0), egui::pos2(5.0, 4.0));
        let framebuffer = vk::Extent2D { width: 20, height: 10 };

        assert_eq!(
            scissor_rect(rect, 1.25, framebuffer),
            Some(vk::Rect2D {
                offset: vk::Offset2D { x: 1, y: 1 },
                extent: vk::Extent2D { width: 5, height: 4 },
            }),
        );
    }

    #[test]
    fn scissor_rect_clamps_to_the_framebuffer() {
        let rect = egui::Rect::from_min_max(egui::pos2(-4.0, -3.0), egui::pos2(30.0, 15.0));
        let framebuffer = vk::Extent2D { width: 20, height: 10 };
        let full_framebuffer = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: framebuffer,
        };

        assert_eq!(scissor_rect(rect, 1.25, framebuffer), Some(full_framebuffer));
        assert_eq!(scissor_rect(egui::Rect::EVERYTHING, 1.25, framebuffer), Some(full_framebuffer));
    }

    #[test]
    fn scissor_rect_skips_clips_with_no_visible_pixels() {
        let framebuffer = vk::Extent2D { width: 20, height: 10 };

        for (min, max) in [
            (egui::pos2(-5.0, 1.0), egui::pos2(-1.0, 4.0)),
            (egui::pos2(1.0, 11.0), egui::pos2(4.0, 15.0)),
            (egui::pos2(2.0, 3.0), egui::pos2(1.0, 4.0)),
            (egui::pos2(1.0, 2.0), egui::pos2(4.0, 2.1)),
        ] {
            let rect = egui::Rect::from_min_max(min, max);
            assert_eq!(scissor_rect(rect, 1.25, framebuffer), None, "{rect:?}");
        }
    }

    #[test]
    fn applies_texture_patches_in_order_when_ui_frames_are_combined() {
        let id = TextureId::Managed(1);
        let mut pending = FullOutput::default();
        pending.textures_delta.push(
            id,
            ImageDelta::full(egui::ColorImage::filled([2, 2], egui::Color32::BLACK), egui::TextureOptions::LINEAR),
        );
        let mut next = FullOutput::default();
        for pos in [[1, 0], [1, 1]] {
            next.textures_delta.push(
                id,
                ImageDelta::partial(
                    pos,
                    egui::ColorImage::filled([1, 1], egui::Color32::WHITE),
                    egui::TextureOptions::LINEAR,
                ),
            );
        }
        pending.append(next);

        let mut applied = Vec::new();
        apply_texture_updates(&mut pending.textures_delta, |id, delta| {
            applied.push((id, delta.pos));
            Ok(())
        })
        .unwrap();

        assert_eq!(applied, [(id, None), (id, Some([1, 0])), (id, Some([1, 1]))]);
        assert!(pending.textures_delta.is_empty());
    }

    #[test]
    fn retries_texture_uploads_from_the_failed_patch() {
        let id = TextureId::Managed(1);
        let mut delta = TexturesDelta::default();
        for pos in [[0, 0], [1, 0], [1, 1]] {
            delta.push(
                id,
                ImageDelta::partial(
                    pos,
                    egui::ColorImage::filled([1, 1], egui::Color32::WHITE),
                    egui::TextureOptions::LINEAR,
                ),
            );
        }
        let first_attempt = apply_texture_updates(&mut delta, |_, image| {
            if image.pos == Some([1, 0]) {
                return Err(VkError::InvalidArgument("test upload failure"));
            }
            Ok(())
        });
        let mut applied_on_retry = Vec::new();
        apply_texture_updates(&mut delta, |_, image| {
            applied_on_retry.push(image.pos);
            Ok(())
        })
        .unwrap();

        assert!(first_attempt.is_err());
        assert_eq!(applied_on_retry, [Some([1, 0]), Some([1, 1])]);
    }

    #[test]
    fn bundled_fonts_produce_an_atlas_upload_and_text_mesh() {
        let context = Context::default();
        let mut output = context.run_ui(egui::RawInput::default(), |ui| {
            ui.label("Vulkan test");
        });
        let mut uploaded_atlas = false;
        apply_texture_updates(&mut output.textures_delta, |id, image| {
            uploaded_atlas |= id == TextureId::default() && image.pos.is_none();
            Ok(())
        })
        .unwrap();
        let primitives = context.tessellate(output.shapes, output.pixels_per_point);
        output.textures_delta.clear();

        assert!(uploaded_atlas);
        assert!(primitives.iter().any(|primitive| {
            matches!(&primitive.primitive, Primitive::Mesh(mesh) if mesh.texture_id == TextureId::default() && !mesh.indices.is_empty())
        }));
    }
}

//! Test the late transmission batches against opaque depth without shading their materials.
use super::{BlendDraw, IndirectDraws, MeshDrawState, OpaqueSnapshot, Vertex};
use crate::create::{CreateFromInfo, VkOwned};
use crate::pipeline::ColorOutput;
use crate::{CmdBufferRing, DrawPayload, GraphicsPipelineTarget, Pipeline, PipelineMode, Shader, VulkanEngine, VulkanResult};
use ash::vk;
use inline_spirv::include_spirv;
use std::{collections::HashMap, slice, sync::Arc};

pub(super) struct Detector {
    commands: CmdBufferRing,
    target: Option<GraphicsPipelineTarget>,
    pipelines: HashMap<vk::PrimitiveTopology, Arc<Pipeline>>,
    layout: VkOwned<vk::DescriptorSetLayout>,
    shader: Shader,
}

impl Detector {
    pub(super) fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        let binding = |index, ty, stage| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(index)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(stage)
        };
        let bindings = [
            binding(0, vk::DescriptorType::UNIFORM_BUFFER, vk::ShaderStageFlags::VERTEX),
            binding(8, vk::DescriptorType::STORAGE_BUFFER, vk::ShaderStageFlags::VERTEX),
            binding(9, vk::DescriptorType::STORAGE_BUFFER, vk::ShaderStageFlags::FRAGMENT),
        ];
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        // SAFETY: The scene device supports fragment atomics and basic fragment subgroup operations.
        unsafe {
            Ok(Self {
                commands: CmdBufferRing::new(engine.device())?,
                target: None,
                pipelines: HashMap::new(),
                layout: info.create_owned(engine.device())?,
                shader: Shader::new(
                    engine.device(),
                    include_spirv!("src/shaders/transmission_visibility.vert.glsl", vert, glsl),
                    include_spirv!("src/shaders/transmission_visibility.frag.glsl", frag, glsl, vulkan1_1),
                )?,
            })
        }
    }

    fn build_pipeline(
        engine: &VulkanEngine, target: GraphicsPipelineTarget, shader: &Shader, layout: &VkOwned<vk::DescriptorSetLayout>,
        topology: vk::PrimitiveTopology,
    ) -> VulkanResult<Arc<Pipeline>> {
        // Transparent mode keeps the scene depth comparison and disables depth writes.
        let mut builder = Pipeline::builder_graphics(shader)
            .descriptor_layout(layout)
            .mode(PipelineMode::Transparent)
            .topology(topology)
            .dynamic_front_face()
            .dynamic_cull_mode()
            .vertex_input::<Vertex>();
        builder.attrib_desc.retain(|attr| attr.location == 0);
        // SAFETY: The visibility shaders use only position and the three frame bindings.
        unsafe { Ok(Arc::new(builder.build_with_color_output(engine, target, ColorOutput::Disabled)?)) }
    }

    pub(super) fn record(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, snapshot: &OpaqueSnapshot, draws: &[BlendDraw<'_>],
        indirect: &IndirectDraws,
    ) -> VulkanResult<DrawPayload> {
        if self.target != Some(target) {
            self.pipelines.clear();
            self.target = Some(target);
        }
        let device = engine.device();
        let mut recording = self.commands.begin_draw_for_target(engine, target)?;
        let cmd = recording.command_buffer();
        let label = device.command_label(cmd, c"Transmission visibility", [0.35, 0.65, 0.70, 1.0]);
        let rect = engine.scene_rect();
        let buffer = indirect.uploaded_commands(engine.get_current_frame());
        let flag = snapshot.visibility_descriptor();
        let mut state = MeshDrawState::default();
        let mut topology = None;
        let mut group = None;
        // SAFETY: The late payload retains the same geometry, transforms, indirect commands
        // and snapshot through completion. The primary clears the flag before rendering.
        unsafe {
            device.cmd_set_viewport(cmd, 0, &[engine.scene_viewport(rect)]);
            device.cmd_set_scissor(cmd, 0, &[rect]);
            for batch in indirect.transmission_batches() {
                let primitive = batch.pipeline.topology;
                if topology != Some(primitive) {
                    let pipeline = match self.pipelines.entry(primitive) {
                        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            entry.insert(Self::build_pipeline(engine, target, &self.shader, &self.layout, primitive)?)
                        }
                    };
                    recording.bind_pipeline(pipeline)?;
                    topology = Some(primitive);
                }
                if group != Some(batch.group) {
                    // Indirect commands follow the sorted draw list one for one.
                    let entry = draws[batch.draw_range().start as usize];
                    let (vertices, indices, ty) = entry.mesh.mesh.geometry.buffers();
                    device.cmd_bind_vertex_buffers(cmd, 0, &[vertices.handle()], &[0]);
                    device.cmd_bind_index_buffer(cmd, indices.handle(), 0, ty);
                    let [uniform, records] = entry.frame.transform_descriptors();
                    let writes = [
                        (0, vk::DescriptorType::UNIFORM_BUFFER, &uniform),
                        (8, vk::DescriptorType::STORAGE_BUFFER, &records),
                        (9, vk::DescriptorType::STORAGE_BUFFER, &flag),
                    ]
                    .map(|(binding, ty, info)| {
                        vk::WriteDescriptorSet::default()
                            .dst_binding(binding)
                            .descriptor_type(ty)
                            .buffer_info(slice::from_ref(info))
                    });
                    recording.push_descriptor_set(0, &writes)?;
                    group = Some(batch.group);
                }
                batch.record(device, cmd, buffer.handle(), &mut state, target);
            }
        }
        drop(label);
        recording.finish()
    }
}

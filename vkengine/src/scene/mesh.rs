use super::frustum::Frustum;
use super::material::ModelResources;
use crate::engine::offscreen::OpaqueSnapshot;
use crate::model::{Aabb, Vertex};
use crate::renderer::{
    IndirectDraw, IndirectDraws, MeshDrawState, MeshFrame, MeshFrameUpload, MeshGeometry, MeshGeometryBindings, MeshPipelineVariant,
    MeshPipelines,
};
use crate::{
    Camera, CmdBufferRing, DrawPayload, GraphicsPipelineTarget, LightData, MeshAlphaMode, MeshRenderData, MeshRenderer, MeshShading,
    Texture, VkError, VulkanEngine, VulkanResult,
};
use ash::vk;
use glam::{Affine3A, Vec3};
use std::collections::HashMap;
use std::sync::Arc;

/// An uploaded model's scenes and optional default scene index.
pub struct SceneModel {
    pub scenes: Vec<Scene>,
    pub default_scene: Option<usize>,
}

/// An uploaded scene with mesh instances, cameras, and lights.
pub struct Scene {
    pub name: Option<String>,
    pub meshes: Vec<SceneMesh>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<LightData>,
}

/// A mesh instance that keeps its material descriptors and textures alive.
pub struct SceneMesh {
    pub renderer: MeshRenderer<Vertex>,
    mesh: Arc<UploadedMesh>,
    visible_opaque: Vec<usize>,
    visible_blended: Vec<usize>,
    prepared_blend: Option<PreparedBlend>,
    pub name: String,
    /// Visibility flag for callers to check when scheduling draws.
    pub enabled: bool,
}

struct PreparedBlend {
    frame: (u64, u64),
    target: GraphicsPipelineTarget,
    renderer: Arc<()>,
    shader_frame: MeshFrame,
    draw_base: u32,
}

pub(crate) struct UploadedMesh {
    pub(super) name: Option<String>,
    geometry: Arc<MeshGeometry<Vertex>>,
    opaque: Vec<BoundedPrimitive>,
    blended: Vec<BoundedPrimitive>,
    materials: Arc<ModelResources>,
}

struct BoundedPrimitive {
    draw: MeshRenderData,
    bounds: Option<Aabb>,
}

impl UploadedMesh {
    /// # Safety
    /// Each draw must reference valid index, vertex, and extra UV ranges in this geometry
    /// and use a draw record owned by `resources`.
    pub(super) unsafe fn new(
        name: Option<String>, geometry: Arc<MeshGeometry<Vertex>>, primitives: impl IntoIterator<Item = (MeshRenderData, Option<Aabb>)>,
        resources: Arc<ModelResources>,
    ) -> Self {
        let (opaque, blended): (Vec<_>, Vec<_>) = primitives
            .into_iter()
            .map(|(draw, bounds)| BoundedPrimitive {
                draw,
                bounds: bounds.filter(Aabb::is_valid),
            })
            .partition(|primitive| !primitive.draw.uses_blending());
        Self {
            name,
            geometry,
            opaque,
            blended,
            materials: resources,
        }
    }
}

impl SceneMesh {
    pub(crate) fn new(
        engine: &VulkanEngine, mesh: Arc<UploadedMesh>, transform: Affine3A, name: String, enabled: bool,
    ) -> VulkanResult<Self> {
        // Empty meshes can still be placed in a scene. MeshRenderer requires a pipeline.
        let empty_mesh_pipeline = (mesh.opaque.is_empty() && mesh.blended.is_empty()).then_some(MeshPipelineVariant {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            shading: MeshShading::Pbr,
            alpha_mode: MeshAlphaMode::Opaque,
            blend_enabled: false,
            vertex_pbr: false,
        });
        let pipeline_keys = mesh
            .opaque
            .iter()
            .chain(&mesh.blended)
            .map(|primitive| primitive.draw.pipeline_key())
            .chain(empty_mesh_pipeline);
        let renderer = MeshRenderer::from_geometry(engine, Arc::clone(&mesh.geometry), transform, pipeline_keys)?;
        Ok(Self {
            renderer,
            visible_opaque: Vec::with_capacity(mesh.opaque.len()),
            visible_blended: Vec::with_capacity(mesh.blended.len()),
            prepared_blend: None,
            mesh,
            name,
            enabled,
        })
    }

    pub(super) fn instantiate(&self, engine: &VulkanEngine, transform: Affine3A) -> VulkanResult<Self> {
        Self::new(engine, Arc::clone(&self.mesh), transform, self.name.clone(), self.enabled)
    }

    pub(crate) fn primitive_count(&self) -> usize {
        self.mesh.opaque.len() + self.mesh.blended.len()
    }

    pub(crate) fn visible_primitive_count(&self) -> usize {
        self.visible_opaque.len() + self.visible_blended.len()
    }

    pub(super) fn has_visible_transmission(&self) -> bool {
        self.visible_blended
            .iter()
            .any(|&index| self.mesh.blended[index].draw.uses_scene_transmission())
    }

    pub(super) fn has_visible_non_transmissive_blends(&self) -> bool {
        self.visible_blended
            .iter()
            .any(|&index| !self.mesh.blended[index].draw.uses_scene_transmission())
    }

    /// Cull against the current camera, record visible opaque and masked draws, and prepare visible blended draws.
    pub fn render(&mut self, engine: &VulkanEngine, irrmap: &Texture, prefmap: &Texture, brdf_lut: &Texture) -> VulkanResult<DrawPayload> {
        let target = GraphicsPipelineTarget::from_engine(engine);
        match self.render_visible(engine, target, irrmap, prefmap, brdf_lut)? {
            Some(draw) => Ok(draw),
            None => {
                let result = self.renderer.empty_draw(engine, target);
                if result.is_err() {
                    self.prepared_blend = None;
                }
                result
            }
        }
    }

    fn validate_draw_source(&self, engine: &VulkanEngine) -> VulkanResult<()> {
        if !self.mesh.materials.belongs_to(engine) {
            return Err(crate::VkError::invalid_argument(
                "mesh draw validation",
                "engine",
                "mesh materials belong to another device",
            ));
        }
        // Callers can replace the public renderer. The uploaded ranges only apply to its original geometry.
        if !self.renderer.uses_geometry(&self.mesh.geometry) {
            return Err(crate::VkError::invalid_argument(
                "mesh draw validation",
                "self",
                "mesh draws belong to different geometry",
            ));
        }
        Ok(())
    }

    pub(super) fn cull(&mut self, engine: &VulkanEngine) -> VulkanResult<()> {
        self.prepared_blend = None;
        self.visible_opaque.clear();
        self.visible_blended.clear();
        self.validate_draw_source(engine)?;
        let frustum = Frustum::new(engine.view_proj * self.renderer.model);
        for (primitives, visible) in [
            (&self.mesh.opaque, &mut self.visible_opaque),
            (&self.mesh.blended, &mut self.visible_blended),
        ] {
            visible.extend(primitives.iter().enumerate().filter_map(|(index, primitive)| {
                primitive
                    .bounds
                    .as_ref()
                    .is_none_or(|bounds| frustum.intersects(bounds))
                    .then_some(index)
            }));
        }

        Ok(())
    }

    fn prepare_blend(&mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, shader_frame: &MeshFrame, draw_base: u32) {
        if !self.visible_blended.is_empty() {
            self.prepared_blend = Some(PreparedBlend {
                frame: engine.frame_id(),
                target,
                renderer: Arc::clone(self.renderer.identity()),
                shader_frame: shader_frame.clone(),
                draw_base,
            });
        }
    }

    pub(crate) fn render_visible(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, irrmap: &Texture, prefmap: &Texture, brdf_lut: &Texture,
    ) -> VulkanResult<Option<DrawPayload>> {
        self.cull(engine)?;
        if self.visible_primitive_count() == 0 {
            return Ok(None);
        }
        let opaque = self.visible_opaque.iter().map(|&index| &self.mesh.opaque[index].draw);
        let blended = self.visible_blended.iter().map(|&index| &self.mesh.blended[index].draw);
        let frame = self
            .renderer
            .prepare_frame(engine, target, opaque.clone().chain(blended).map(|draw| draw.record_index))?;
        let payload = if self.visible_opaque.is_empty() {
            None
        } else {
            // SAFETY: Model upload validated these ranges. Culling validated the draw source
            // and preparation uploaded a frame record for each draw in this order.
            let mut payload = unsafe {
                self.renderer.render_draws(
                    engine,
                    target,
                    opaque,
                    [irrmap, prefmap, brdf_lut],
                    self.mesh.materials.bindless_draw(),
                    &frame,
                )
            }?;
            payload.keep_alive(self.mesh.clone());
            Some(payload)
        };
        self.prepare_blend(engine, target, &frame, self.visible_opaque.len() as u32);
        Ok(payload)
    }
}

/// Records opaque and masked draws across the instances that share model resources.
pub(super) struct SceneOpaqueRenderer {
    commands: CmdBufferRing,
    frame_upload: MeshFrameUpload,
    indirect: IndirectDraws,
    pipelines: MeshPipelines,
    target: Option<GraphicsPipelineTarget>,
    binding_groups: HashMap<(MeshGeometryBindings, usize), usize>,
    batch_order: HashMap<(usize, MeshPipelineVariant, vk::CullModeFlags, vk::FrontFace), usize>,
    representatives: Vec<usize>,
    visible: Vec<(usize, IndirectDraw)>,
    blended: Vec<(usize, u32)>,
}

impl SceneOpaqueRenderer {
    pub(super) fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        Ok(Self {
            commands: CmdBufferRing::new(engine.device())?,
            frame_upload: MeshFrameUpload::default(),
            indirect: IndirectDraws::default(),
            pipelines: MeshPipelines::new(),
            target: None,
            binding_groups: HashMap::new(),
            batch_order: HashMap::new(),
            representatives: Vec::new(),
            visible: Vec::new(),
            blended: Vec::new(),
        })
    }

    pub(super) fn counts(&self) -> (usize, usize, usize) {
        self.indirect.counts()
    }

    pub(super) fn render(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, meshes: &mut [SceneMesh], culled: &[bool],
        lighting: [&Texture; 3],
    ) -> VulkanResult<Option<DrawPayload>> {
        self.frame_upload.clear();
        self.binding_groups.clear();
        self.batch_order.clear();
        self.representatives.clear();
        self.visible.clear();
        self.blended.clear();

        for (mesh_index, (mesh, &ready)) in meshes.iter_mut().zip(culled).enumerate() {
            if !ready || mesh.visible_primitive_count() == 0 {
                continue;
            }
            let transform = self.frame_upload.push_transform(engine, mesh.renderer.model)?;
            if !mesh.visible_opaque.is_empty() {
                // Placements can bring buffers from different models into this scene.
                // Key the actual bound buffers, including the optional per-mesh UV stream.
                let bindings = (mesh.mesh.geometry.bindings(), Arc::as_ptr(&mesh.mesh.materials) as usize);
                let group = *self.binding_groups.entry(bindings).or_insert_with(|| {
                    let group = self.representatives.len();
                    self.representatives.push(mesh_index);
                    group
                });
                let front_face = mesh.renderer.front_face();
                for &primitive in &mesh.visible_opaque {
                    let draw = mesh.mesh.opaque[primitive].draw;
                    let next_batch = self.batch_order.len();
                    let order = *self
                        .batch_order
                        .entry((group, draw.pipeline_key(), draw.cull_mode, front_face))
                        .or_insert(next_batch);
                    let frame_index = self.frame_upload.push_draw(draw.record_index, transform)?;
                    self.visible.push((
                        order,
                        IndirectDraw {
                            draw,
                            frame_index,
                            group,
                            front_face,
                        },
                    ));
                }
            }
            if let Some((&first, rest)) = mesh.visible_blended.split_first() {
                mesh.renderer.rebuild_pipeline_for_target(engine, target)?;
                let draw_base = self.frame_upload.push_draw(mesh.mesh.blended[first].draw.record_index, transform)?;
                for &primitive in rest {
                    self.frame_upload
                        .push_draw(mesh.mesh.blended[primitive].draw.record_index, transform)?;
                }
                self.blended.push((mesh_index, draw_base));
            }
        }

        // Binding groups and their batches follow first appearance. Preserve primitive order
        // within a batch using the frame record index assigned during collection.
        self.visible
            .sort_unstable_by_key(|(order, draw)| (draw.group, *order, draw.frame_index));
        self.indirect.build(
            self.visible.iter().map(|(_, draw)| *draw),
            engine.device().dev_info().indirect_draw_limit()?,
        );
        if self.visible.is_empty() && self.blended.is_empty() {
            return Ok(None);
        }
        let frame = self.frame_upload.upload(engine)?;
        let opaque = if self.indirect.batches.is_empty() {
            None
        } else {
            Some(self.record_opaque(engine, target, meshes, lighting, &frame)?)
        };
        for &(mesh, draw_base) in &self.blended {
            meshes[mesh].prepare_blend(engine, target, &frame, draw_base);
        }
        Ok(opaque)
    }

    fn record_opaque(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, meshes: &[SceneMesh], lighting: [&Texture; 3], frame: &MeshFrame,
    ) -> VulkanResult<DrawPayload> {
        if self.target != Some(target) {
            self.pipelines.clear();
            self.target = Some(target);
        }
        {
            let mut cache = engine.mesh_pipelines.lock().unwrap();
            for &(_, variant, _, _) in self.batch_order.keys() {
                if let std::collections::hash_map::Entry::Vacant(entry) = self.pipelines.entry(variant) {
                    entry.insert(cache.get_pipeline::<Vertex>(engine, target, variant, false)?);
                }
            }
        }
        let buffer = self.indirect.upload(engine)?;
        let mut recording = self.commands.begin_draw_for_target(engine, target)?;
        let label = engine
            .device()
            .command_label(recording.command_buffer(), c"Opaque and masked geometry", [0.2, 0.6, 0.4, 1.0]);
        let mut state = MeshDrawState::default();
        for batches in self.indirect.batches.chunk_by(|a, b| a.group == b.group) {
            let mesh = &meshes[self.representatives[batches[0].group]];
            recording.keep_alive(mesh.mesh.clone());
            // SAFETY: Culling validated each mesh's draw source. Each group shares geometry
            // bindings and model resources, and its commands address the uploaded frame.
            unsafe {
                mesh.renderer.record_indirect_group(
                    engine,
                    &mut recording,
                    target,
                    &self.pipelines,
                    batches,
                    &buffer,
                    lighting,
                    mesh.mesh.materials.bindless_draw(),
                    frame,
                    &mut state,
                )
            }?;
        }
        recording.keep_alive(buffer);
        drop(label);
        recording.finish()
    }
}

/// Records blended draws across mesh instances in back-to-front order.
pub struct BlendRenderer {
    cmd_buffers: CmdBufferRing,
    snapshot_cmd_buffers: Option<CmdBufferRing>,
}

#[derive(Default)]
pub(super) struct BlendPasses {
    pub(super) scene: Option<DrawPayload>,
    pub(super) snapshot: Option<DrawPayload>,
}

impl BlendRenderer {
    pub fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        Ok(Self {
            cmd_buffers: CmdBufferRing::new(engine.device())?,
            snapshot_cmd_buffers: None,
        })
    }

    /// Record the blended pass for visible meshes whose `SceneMesh::render` succeeded this frame.
    /// Returns an error if a mesh with visible blended draws has stale preparation.
    pub fn render<'a>(
        &mut self, engine: &VulkanEngine, meshes: impl IntoIterator<Item = &'a SceneMesh>, irrmap: &Texture, prefmap: &Texture,
        brdf_lut: &Texture,
    ) -> VulkanResult<Option<DrawPayload>> {
        self.render_for_target(
            engine,
            GraphicsPipelineTarget::from_engine(engine),
            meshes,
            [irrmap, prefmap, brdf_lut],
            None,
        )
        .map(|passes| passes.scene)
    }

    pub(super) fn render_for_target<'a>(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, meshes: impl IntoIterator<Item = &'a SceneMesh>,
        lighting: [&Texture; 3], snapshot: Option<&Arc<OpaqueSnapshot>>,
    ) -> VulkanResult<BlendPasses> {
        let view = engine.camera.get_view_transform();
        let mut draws = Vec::new();
        let frame = engine.frame_id();
        for mesh in meshes.into_iter().filter(|mesh| !mesh.visible_blended.is_empty()) {
            mesh.validate_draw_source(engine)?;
            let Some(prepared) = mesh.prepared_blend.as_ref().filter(|prepared| {
                prepared.frame == frame && prepared.target == target && Arc::ptr_eq(&prepared.renderer, mesh.renderer.identity())
            }) else {
                return Err(VkError::invalid_argument(
                    "BlendRenderer::render",
                    "meshes",
                    "blended mesh was not prepared for the current frame",
                ));
            };
            let model_view = view * mesh.renderer.model;
            draws.extend(mesh.visible_blended.iter().enumerate().map(|(i, &index)| {
                let primitive = &mesh.mesh.blended[index];
                let center = primitive
                    .bounds
                    .as_ref()
                    .map_or(Vec3::ZERO, |bounds| bounds.min * 0.5 + bounds.max * 0.5);
                let depth = -model_view.transform_point3(center).z;
                (depth, mesh, &primitive.draw, prepared.draw_base + i as u32)
            }));
        }
        if draws.is_empty() {
            return Ok(BlendPasses::default());
        }
        // Resolve coverage-opaque transmission before any alpha-blended draws.
        // Stable sorting preserves scene and primitive order for equal depths.
        let writes_depth =
            |draw: &MeshRenderData| snapshot.is_some() && draw.uses_scene_transmission() && draw.alpha_mode != MeshAlphaMode::Blend;
        draws.sort_by(|a, b| writes_depth(b.2).cmp(&writes_depth(a.2)).then_with(|| b.0.total_cmp(&a.0)));

        let snapshot_draw = if snapshot.is_some_and(|snapshot| snapshot.can_capture_blends(target.samples())) {
            let background_draws: Vec<_> = draws.iter().copied().filter(|entry| !entry.2.uses_scene_transmission()).collect();
            if background_draws.is_empty() {
                None
            } else {
                let commands = match &mut self.snapshot_cmd_buffers {
                    Some(commands) => commands,
                    None => self.snapshot_cmd_buffers.insert(CmdBufferRing::new(engine.device())?),
                };
                Some(Self::record_pass(commands, engine, target, lighting, &background_draws, None)?)
            }
        } else {
            None
        };
        let scene = Self::record_pass(&mut self.cmd_buffers, engine, target, lighting, &draws, snapshot)?;
        Ok(BlendPasses {
            scene: Some(scene),
            snapshot: snapshot_draw,
        })
    }

    fn record_pass(
        commands: &mut CmdBufferRing, engine: &VulkanEngine, target: GraphicsPipelineTarget, lighting: [&Texture; 3],
        draws: &[(f32, &SceneMesh, &MeshRenderData, u32)], snapshot: Option<&Arc<OpaqueSnapshot>>,
    ) -> VulkanResult<DrawPayload> {
        let mut recording = commands.begin_draw_for_target(engine, target)?;
        if let Some(snapshot) = snapshot {
            recording.keep_alive(snapshot.clone());
        }
        let cmd_buffer = recording.command_buffer();
        {
            let _label = engine
                .device()
                .command_label(cmd_buffer, c"Transparent geometry", [0.7, 0.45, 0.2, 1.0]);
            let mut state = MeshDrawState::default();
            for run in draws.chunk_by(|a, b| std::ptr::eq(a.1, b.1)) {
                recording.keep_alive(run[0].1.mesh.clone());
                // SAFETY: These draws were validated at upload and each mesh passed the source
                // and frame preparation checks. The guard retains the materials and is
                // recording on this engine.
                unsafe {
                    run[0].1.renderer.record_draws(
                        engine,
                        &mut recording,
                        run.iter().map(|entry| (entry.2, entry.3)),
                        lighting,
                        snapshot.map(Arc::as_ref),
                        run[0].1.mesh.materials.bindless_draw(),
                        &run[0].1.prepared_blend.as_ref().unwrap().shader_frame,
                        &mut state,
                    )
                }?;
            }
        }
        recording.finish()
    }
}

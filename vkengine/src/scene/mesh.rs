use super::culling::{CullCandidate, CullReadback, SceneCulling};
use super::frustum::Frustum;
use super::material::ModelResources;
use crate::device::VkBuffer;
use crate::engine::offscreen::OpaqueSnapshot;
use crate::model::{Aabb, Vertex};
use crate::renderer::{
    IndirectBatch, IndirectDraw, IndirectDraws, MeshDrawState, MeshFrame, MeshFrameUpload, MeshGeometry, MeshPipelineVariant, MeshPipelines,
};
use crate::{
    Camera, CmdBufferRing, ComputePayload, DrawPayload, GraphicsPipelineTarget, LightData, MeshAlphaMode, MeshRenderData, MeshRenderer,
    MeshShading, Texture, VkError, VulkanEngine, VulkanResult,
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

impl Scene {
    /// World-space bounds of the visible mesh instances with known bounds.
    pub fn visible_bounds(&self) -> Option<Aabb> {
        self.meshes
            .iter()
            .filter(|mesh| mesh.enabled)
            .flat_map(|mesh| {
                mesh.mesh
                    .opaque
                    .iter()
                    .chain(&mesh.mesh.blended)
                    .filter_map(|primitive| primitive.bounds?.transformed(mesh.renderer.model))
            })
            .reduce(Aabb::union)
    }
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

    fn cull(&mut self, engine: &VulkanEngine) -> VulkanResult<()> {
        self.prepared_blend = None;
        self.validate_draw_source(engine)?;
        let frustum = Frustum::new(engine.view_proj * self.renderer.model);
        Self::collect_visible(&frustum, &self.mesh.opaque, &mut self.visible_opaque);
        Self::collect_visible(&frustum, &self.mesh.blended, &mut self.visible_blended);
        Ok(())
    }

    pub(super) fn cull_blended(&mut self, engine: &VulkanEngine) -> VulkanResult<()> {
        self.prepared_blend = None;
        self.visible_blended.clear();
        self.validate_draw_source(engine)?;
        let frustum = Frustum::new(engine.view_proj * self.renderer.model);
        Self::collect_visible(&frustum, &self.mesh.blended, &mut self.visible_blended);
        Ok(())
    }

    fn collect_visible(frustum: &Frustum, primitives: &[BoundedPrimitive], visible: &mut Vec<usize>) {
        visible.clear();
        visible.extend(primitives.iter().enumerate().filter_map(|(index, primitive)| {
            primitive
                .bounds
                .as_ref()
                .is_none_or(|bounds| frustum.intersects(bounds))
                .then_some(index)
        }));
    }

    pub(super) fn visible_blended_count(&self) -> usize {
        self.visible_blended.len()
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

/// Scene-owned batch layout. Instance edits can replace the shader records without re-sorting the candidates.
pub(super) struct OpaqueScene {
    pub(super) total_primitives: usize,
    pub(super) blended_meshes: Vec<usize>,
    pub(super) check_instances: bool,
    layout: Option<OpaqueLayout>,
}

struct OpaqueLayout {
    instances: Vec<OpaqueInstance>,
    draw_records: Vec<(u32, u32)>,
    representatives: Vec<usize>,
    batches: Vec<IndirectBatch>,
    counts: (usize, usize, usize),
    candidates: Arc<VkBuffer>,
    records: Arc<VkBuffer>,
}

#[derive(PartialEq)]
struct OpaqueInstance {
    mesh_index: usize,
    transform: Affine3A,
    enabled: bool,
    front_face: vk::FrontFace,
}

impl OpaqueInstance {
    fn new(mesh_index: usize, mesh: &SceneMesh) -> Self {
        Self {
            mesh_index,
            transform: mesh.renderer.model,
            enabled: mesh.enabled,
            front_face: mesh.renderer.front_face(),
        }
    }
}

impl OpaqueScene {
    pub(super) fn new(engine: &VulkanEngine, meshes: &[SceneMesh]) -> VulkanResult<Self> {
        let mut total_primitives = 0;
        let mut blended_meshes = Vec::new();
        let mut instances = Vec::new();
        let mut binding_groups = HashMap::new();
        let mut representatives = Vec::new();
        let mut draws = Vec::new();
        for (mesh_index, mesh) in meshes.iter().enumerate() {
            total_primitives += mesh.primitive_count();
            if !mesh.mesh.blended.is_empty() {
                blended_meshes.push(mesh_index);
            }
            if mesh.mesh.opaque.is_empty() {
                continue;
            }
            mesh.validate_draw_source(engine)?;
            let transform_offset = MeshFrameUpload::instance_offset(instances.len())?;
            let instance = OpaqueInstance::new(mesh_index, mesh);
            // Placements can bring buffers from other models, including a distinct extra UV stream.
            let bindings = (mesh.mesh.geometry.bindings(), Arc::as_ptr(&mesh.mesh.materials) as usize);
            let group = *binding_groups.entry(bindings).or_insert_with(|| {
                let group = representatives.len();
                representatives.push(mesh_index);
                group
            });
            for primitive in &mesh.mesh.opaque {
                draws.push((group, instance.front_face, primitive, transform_offset));
            }
            instances.push(instance);
        }

        let layout = if draws.is_empty() {
            None
        } else {
            let mut indirect = IndirectDraws::default();
            // Keep each pipeline contiguous within a binding group. Preserve scene order when all state matches.
            draws.sort_by_key(|&(group, front_face, primitive, _)| {
                let variant = primitive.draw.pipeline_key();
                (
                    group,
                    (
                        variant.topology.as_raw(),
                        variant.shading as u32,
                        variant.alpha_mode as u32,
                        variant.blend_enabled,
                        variant.vertex_pbr,
                    ),
                    primitive.draw.cull_mode.as_raw(),
                    front_face.as_raw(),
                )
            });
            let candidates: Vec<_> = draws
                .iter()
                .map(|&(_, _, primitive, offset)| CullCandidate::new(primitive.draw, primitive.bounds, offset))
                .collect();
            let candidates = CullCandidate::upload(engine, &candidates)?;
            let draw_records: Vec<_> = draws
                .iter()
                .map(|&(_, _, primitive, offset)| (primitive.draw.record_index, offset))
                .collect();
            indirect.build(
                draws
                    .iter()
                    .enumerate()
                    .map(|(index, &(group, front_face, primitive, _))| IndirectDraw {
                        draw: primitive.draw,
                        frame_index: index as u32,
                        group,
                        front_face,
                    }),
                engine.device().dev_info().indirect_draw_limit()?,
                false,
            );
            let records = OpaqueLayout::upload_records(engine, &instances, &draw_records)?;
            Some(OpaqueLayout {
                instances,
                draw_records,
                representatives,
                counts: indirect.counts(),
                batches: indirect.into_batches(),
                candidates,
                records,
            })
        };
        Ok(Self {
            total_primitives,
            blended_meshes,
            check_instances: false,
            layout,
        })
    }

    pub(super) fn refresh(&mut self, engine: &VulkanEngine, meshes: &[SceneMesh]) -> VulkanResult<()> {
        if !self.check_instances {
            return Ok(());
        }
        if let Some(layout) = &mut self.layout {
            let edits = || {
                layout
                    .instances
                    .iter()
                    .map(|instance| OpaqueInstance::new(instance.mesh_index, &meshes[instance.mesh_index]))
            };
            if edits()
                .zip(&layout.instances)
                .any(|(edit, previous)| edit.front_face != previous.front_face)
            {
                *self = Self::new(engine, meshes)?;
            } else if edits().zip(&layout.instances).any(|(edit, previous)| edit != *previous) {
                let instances: Vec<_> = edits().collect();
                layout.records = OpaqueLayout::upload_records(engine, &instances, &layout.draw_records)?;
                layout.instances = instances;
            }
        }
        self.check_instances = false;
        Ok(())
    }
}

impl OpaqueLayout {
    fn upload_records(engine: &VulkanEngine, instances: &[OpaqueInstance], draw_records: &[(u32, u32)]) -> VulkanResult<Arc<VkBuffer>> {
        let mut upload = MeshFrameUpload::default();
        for instance in instances {
            upload.push_instance(instance.transform, instance.enabled)?;
        }
        for &(primitive, transform) in draw_records {
            upload.push_draw(primitive, transform)?;
        }
        upload.upload_static_records(engine)
    }
}

pub(super) struct OpaqueFrame {
    pub(super) draw: DrawPayload,
    pub(super) compute: ComputePayload,
    pub(super) visibility: CullReadback,
    pub(super) counts: (usize, usize, usize),
    pub(super) pipeline_bind_count: usize,
}

/// Records opaque and masked draws across the instances that share model resources.
pub(super) struct SceneOpaqueRenderer {
    commands: CmdBufferRing,
    culling: SceneCulling,
    opaque_uniforms: MeshFrameUpload,
    blend_upload: MeshFrameUpload,
    pipelines: MeshPipelines,
    target: Option<GraphicsPipelineTarget>,
}

impl SceneOpaqueRenderer {
    pub(super) fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        Ok(Self {
            commands: CmdBufferRing::new(engine.device())?,
            culling: SceneCulling::new(engine)?,
            opaque_uniforms: MeshFrameUpload::default(),
            blend_upload: MeshFrameUpload::default(),
            pipelines: MeshPipelines::new(),
            target: None,
        })
    }

    pub(super) fn prepare_blended(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, meshes: &mut [SceneMesh],
        prepared: impl Iterator<Item = usize> + Clone,
    ) -> VulkanResult<()> {
        self.blend_upload.clear();
        for index in prepared.clone() {
            let mesh = &mut meshes[index];
            mesh.renderer.rebuild_pipeline_for_target(engine, target)?;
            let transform = self.blend_upload.push_transform(mesh.renderer.model)?;
            for &primitive in &mesh.visible_blended {
                self.blend_upload
                    .push_draw(mesh.mesh.blended[primitive].draw.record_index, transform)?;
            }
        }
        if prepared.clone().next().is_some() {
            let frame = self.blend_upload.upload(engine)?;
            let mut draw_base = 0;
            for index in prepared {
                let mesh = &mut meshes[index];
                mesh.prepare_blend(engine, target, &frame, draw_base);
                draw_base += mesh.visible_blended.len() as u32;
            }
        }
        Ok(())
    }

    pub(super) fn render(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, meshes: &[SceneMesh], scene: &OpaqueScene,
        lighting: [&Texture; 3],
    ) -> VulkanResult<Option<OpaqueFrame>> {
        let Some(layout) = &scene.layout else {
            return Ok(None);
        };
        let counts = layout.counts;
        let culled = self.culling.record(engine, &layout.candidates, &layout.records, counts.0 as u32)?;
        let frame = self
            .opaque_uniforms
            .frame_with_static_records(engine, &layout.records, layout.instances.len())?;
        if self.target != Some(target) {
            self.pipelines.clear();
            self.target = Some(target);
        }
        {
            let mut cache = engine.mesh_pipelines.lock().unwrap();
            for batch in &layout.batches {
                if let std::collections::hash_map::Entry::Vacant(entry) = self.pipelines.entry(batch.pipeline) {
                    entry.insert(cache.get_pipeline::<Vertex>(engine, target, batch.pipeline, false)?);
                }
            }
        }
        let mut recording = self.commands.begin_draw_for_target(engine, target)?;
        let label = engine
            .device()
            .command_label(recording.command_buffer(), c"Opaque and masked geometry", [0.2, 0.6, 0.4, 1.0]);
        let mut state = MeshDrawState::default();
        for batches in layout.batches.chunk_by(|a, b| a.group == b.group) {
            let mesh = &meshes[layout.representatives[batches[0].group]];
            recording.keep_alive(mesh.mesh.clone());
            // SAFETY: The batch builder validated the draw source. Each group shares its geometry
            // and model resources, and the compute pass writes commands indexing these frame records.
            unsafe {
                mesh.renderer.record_indirect_group(
                    engine,
                    &mut recording,
                    target,
                    &self.pipelines,
                    batches,
                    &culled.indirect,
                    lighting,
                    mesh.mesh.materials.bindless_draw(),
                    &frame,
                    None,
                    &mut state,
                )
            }?;
        }
        recording.keep_alive(culled.indirect);
        drop(label);
        Ok(Some(OpaqueFrame {
            pipeline_bind_count: recording.pipeline_bind_count(),
            draw: recording.finish()?,
            compute: culled.pass,
            visibility: culled.readback,
            counts,
        }))
    }
}

/// Records blended draws across mesh instances in back-to-front order.
pub struct BlendRenderer {
    scene_pass: BlendPassRecorder,
    snapshot_pass: Option<BlendPassRecorder>,
    pipelines: MeshPipelines,
    target: Option<GraphicsPipelineTarget>,
    indirect_draws: bool,
}

struct BlendPassRecorder {
    commands: CmdBufferRing,
    indirect: IndirectDraws,
}

#[derive(Clone, Copy)]
struct BlendDraw<'a> {
    depth: f32,
    mesh: &'a SceneMesh,
    draw: &'a MeshRenderData,
    frame: &'a MeshFrame,
    frame_index: u32,
}

impl BlendDraw<'_> {
    fn shares_bindings(&self, other: &Self) -> bool {
        self.frame.shares_bindings(other.frame)
            && Arc::ptr_eq(&self.mesh.mesh.geometry, &other.mesh.mesh.geometry)
            && Arc::ptr_eq(&self.mesh.mesh.materials, &other.mesh.mesh.materials)
    }
}

#[derive(Default)]
pub(super) struct BlendPasses {
    pub(super) scene: Option<DrawPayload>,
    pub(super) snapshot: Option<DrawPayload>,
    pub(super) scene_counts: Option<(usize, usize, usize)>,
    pub(super) snapshot_counts: Option<(usize, usize, usize)>,
}

impl BlendRenderer {
    pub fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        Ok(Self {
            scene_pass: BlendPassRecorder::new(engine)?,
            snapshot_pass: None,
            pipelines: MeshPipelines::new(),
            target: None,
            indirect_draws: true,
        })
    }

    /// Select indirect batching or direct recording for subsequent blended passes.
    pub fn set_indirect_draws(&mut self, enabled: bool) {
        self.indirect_draws = enabled;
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
            false,
        )
        .map(|passes| passes.scene)
    }

    pub(super) fn render_for_target<'a>(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, meshes: impl IntoIterator<Item = &'a SceneMesh>,
        lighting: [&Texture; 3], snapshot: Option<&Arc<OpaqueSnapshot>>, collect_counts: bool,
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
                BlendDraw {
                    depth,
                    mesh,
                    draw: &primitive.draw,
                    frame: &prepared.shader_frame,
                    frame_index: prepared.draw_base + i as u32,
                }
            }));
        }
        if draws.is_empty() {
            return Ok(BlendPasses::default());
        }
        // Resolve coverage-opaque transmission before any alpha-blended draws.
        // Stable sorting preserves scene and primitive order for equal depths.
        let writes_depth =
            |draw: &MeshRenderData| snapshot.is_some() && draw.uses_scene_transmission() && draw.alpha_mode != MeshAlphaMode::Blend;
        draws.sort_by(|a, b| {
            writes_depth(b.draw)
                .cmp(&writes_depth(a.draw))
                .then_with(|| b.depth.total_cmp(&a.depth))
        });

        if self.target != Some(target) {
            self.pipelines.clear();
            self.target = Some(target);
        }
        let mut pipelines = self.indirect_draws.then_some(&mut self.pipelines);
        let count_indirect = self.indirect_draws && collect_counts;
        let mut snapshot_counts = None;
        let snapshot_draw = if snapshot.is_some_and(|snapshot| snapshot.can_capture_blends(target.samples())) {
            let background_draws: Vec<_> = draws
                .iter()
                .copied()
                .filter(|entry| !entry.draw.uses_scene_transmission())
                .collect();
            if background_draws.is_empty() {
                None
            } else {
                let pass = match &mut self.snapshot_pass {
                    Some(pass) => pass,
                    None => self.snapshot_pass.insert(BlendPassRecorder::new(engine)?),
                };
                let payload = pass.record(engine, target, lighting, &background_draws, None, pipelines.as_deref_mut())?;
                snapshot_counts = count_indirect.then(|| pass.indirect.counts());
                Some(payload)
            }
        } else {
            None
        };
        let scene = self.scene_pass.record(engine, target, lighting, &draws, snapshot, pipelines)?;
        Ok(BlendPasses {
            scene: Some(scene),
            snapshot: snapshot_draw,
            scene_counts: count_indirect.then(|| self.scene_pass.indirect.counts()),
            snapshot_counts,
        })
    }
}

impl BlendPassRecorder {
    fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        Ok(Self {
            commands: CmdBufferRing::new(engine.device())?,
            indirect: IndirectDraws::default(),
        })
    }

    fn record(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, lighting: [&Texture; 3], draws: &[BlendDraw<'_>],
        snapshot: Option<&Arc<OpaqueSnapshot>>, pipelines: Option<&mut MeshPipelines>,
    ) -> VulkanResult<DrawPayload> {
        let mut recording = self.commands.begin_draw_for_target(engine, target)?;
        if let Some(snapshot) = snapshot {
            recording.keep_alive(snapshot.clone());
        }
        let cmd_buffer = recording.command_buffer();
        {
            let _label = engine
                .device()
                .command_label(cmd_buffer, c"Transparent geometry", [0.7, 0.45, 0.2, 1.0]);
            let mut state = MeshDrawState::default();
            if let Some(pipelines) = pipelines {
                let mut representatives = Vec::new();
                self.indirect.build(
                    draws.chunk_by(BlendDraw::shares_bindings).enumerate().flat_map(|(group, run)| {
                        representatives.push(run[0]);
                        run.iter().map(move |entry| IndirectDraw {
                            draw: *entry.draw,
                            frame_index: entry.frame_index,
                            group,
                            front_face: entry.mesh.renderer.front_face(),
                        })
                    }),
                    engine.device().dev_info().indirect_draw_limit()?,
                    snapshot.is_some(),
                );
                let buffer = self.indirect.upload(engine)?;
                recording.keep_alive(buffer.clone());
                {
                    let mut cache = None;
                    for batch in &self.indirect.batches {
                        if let std::collections::hash_map::Entry::Vacant(entry) = pipelines.entry(batch.pipeline) {
                            let cache = cache.get_or_insert_with(|| engine.mesh_pipelines.lock().unwrap());
                            entry.insert(cache.get_pipeline::<Vertex>(engine, target, batch.pipeline, false)?);
                        }
                    }
                }
                for batches in self.indirect.batches.chunk_by(|a, b| a.group == b.group) {
                    let entry = representatives[batches[0].group];
                    recording.keep_alive(entry.mesh.mesh.clone());
                    // SAFETY: The ordered run shares geometry, materials, and frame records.
                    // Each command keeps the frame index from its validated draw.
                    unsafe {
                        entry.mesh.renderer.record_indirect_group(
                            engine,
                            &mut recording,
                            target,
                            pipelines,
                            batches,
                            &buffer,
                            lighting,
                            entry.mesh.mesh.materials.bindless_draw(),
                            entry.frame,
                            snapshot.map(Arc::as_ref),
                            &mut state,
                        )
                    }?;
                }
            } else {
                for run in draws.chunk_by(|a, b| std::ptr::eq(a.mesh, b.mesh)) {
                    let entry = run[0];
                    recording.keep_alive(entry.mesh.mesh.clone());
                    // SAFETY: Each mesh passed the source and frame preparation checks.
                    unsafe {
                        entry.mesh.renderer.record_draws(
                            engine,
                            &mut recording,
                            run.iter().map(|entry| (entry.draw, entry.frame_index)),
                            lighting,
                            snapshot.map(Arc::as_ref),
                            entry.mesh.mesh.materials.bindless_draw(),
                            entry.frame,
                            &mut state,
                        )
                    }?;
                }
            }
        }
        recording.finish()
    }
}

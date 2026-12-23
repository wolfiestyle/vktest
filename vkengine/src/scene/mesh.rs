use super::culling::{CullCandidate, CullReadback, SceneCulling};
use super::frustum::Frustum;
use super::material::ModelResources;
use super::sorting::{
    SortPlan,
    samples::{self, MeshSamples},
};
use crate::device::VkBuffer;
use crate::engine::offscreen::{OpaqueSnapshot, TransmissionCommands, TransmissionFrame};
use crate::model::{Aabb, Vertex};
use crate::renderer::{
    IndirectDraw, IndirectDraws, MeshBlend, MeshDrawState, MeshFrame, MeshFrameUpload, MeshGeometry, MeshLighting, MeshPipelineVariant,
    MeshPipelines,
};
use crate::{
    Camera, CmdBufferRing, ComputePayload, DrawPayload, GraphicsPipelineTarget, LightData, MeshAlphaMode, MeshRenderData, MeshRenderer,
    MeshShading, Texture, VkError, VulkanEngine, VulkanResult,
};
use ash::vk;
use glam::{Affine3A, Vec3};
use std::collections::HashMap;
use std::sync::Arc;

mod lod;
mod transmission_visibility;

/// An uploaded model's scenes and optional default scene index.
pub struct SceneModel {
    pub scenes: Vec<Scene>,
    pub default_scene: Option<usize>,
}

/// An uploaded scene with mesh instances, cameras, and lights.
#[derive(Default)]
pub struct Scene {
    pub name: Option<String>,
    pub meshes: Vec<SceneMesh>,
    pub(super) lod_groups: Vec<crate::model::LodGroup>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<LightData>,
}

impl Scene {
    /// World-space bounds of the visible mesh instances with known bounds.
    pub fn visible_bounds(&self) -> Option<Aabb> {
        self.meshes
            .iter()
            .filter(|mesh| mesh.is_visible() && mesh.lod_base)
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
    pub(super) mesh: Arc<UploadedMesh>,
    visible_opaque: Vec<usize>,
    visible_blended: Vec<usize>,
    prepared_blend: Option<PreparedBlend>,
    pub name: String,
    /// Application override. Use is_visible() to include node state.
    pub enabled: bool,
    pub(super) node_visible: bool,
    pub(super) lod_base: bool,
    pub(super) lod_visible: bool,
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
    samples: std::sync::Mutex<Option<MeshSamples>>,
    pub(super) bounds: Option<Aabb>,
    opaque: Vec<BoundedPrimitive>,
    blended: Vec<BoundedPrimitive>,
    materials: Arc<ModelResources>,
}

struct BoundedPrimitive {
    draw: MeshRenderData,
    bounds: Option<Aabb>,
}

impl UploadedMesh {
    pub(super) fn clear_samples(&self) {
        *self.samples.lock().unwrap() = None;
    }

    /// # Safety
    /// Each draw must reference valid index, vertex, and extra UV ranges in this geometry
    /// and use a draw record owned by `resources`.
    pub(super) unsafe fn new(
        name: Option<String>, geometry: Arc<MeshGeometry<Vertex>>, primitives: impl IntoIterator<Item = (MeshRenderData, Option<Aabb>)>,
        resources: Arc<ModelResources>, samples: Option<MeshSamples>,
    ) -> Self {
        let (opaque, blended): (Vec<_>, Vec<_>) = primitives
            .into_iter()
            .map(|(draw, bounds)| BoundedPrimitive {
                draw,
                bounds: bounds.filter(Aabb::is_valid),
            })
            .partition(|primitive| !primitive.draw.uses_blending());
        let bounds = opaque
            .iter()
            .chain(&blended)
            .map(|p| p.bounds)
            .reduce(|a, b| Some(a?.union(b?)))
            .flatten();
        Self {
            bounds,
            name,
            geometry,
            samples: std::sync::Mutex::new(samples),
            opaque,
            blended,
            materials: resources,
        }
    }
}

impl SceneMesh {
    /// Visibility before LOD selection and frustum culling.
    pub fn is_visible(&self) -> bool {
        self.enabled && self.node_visible
    }

    /// Whether this instance belongs to the selected level, independent of user visibility.
    pub fn lod_visible(&self) -> bool {
        self.lod_visible
    }

    pub(crate) fn new(
        engine: &VulkanEngine, mesh: Arc<UploadedMesh>, transform: Affine3A, name: String, enabled: bool,
    ) -> VulkanResult<Self> {
        // Empty meshes can still be placed in a scene. MeshRenderer requires a pipeline.
        let empty_mesh_pipeline = (mesh.opaque.is_empty() && mesh.blended.is_empty()).then_some(MeshPipelineVariant {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            shading: MeshShading::Pbr,
            alpha_mode: MeshAlphaMode::Opaque,
            blend: MeshBlend::Disabled,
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
            node_visible: true,
            lod_base: true,
            lod_visible: true,
        })
    }

    pub(super) fn instantiate(&self, engine: &VulkanEngine, transform: Affine3A) -> VulkanResult<Self> {
        let mut mesh = Self::new(engine, Arc::clone(&self.mesh), transform, self.name.clone(), self.enabled)?;
        mesh.lod_base = self.lod_base;
        mesh.node_visible = self.node_visible;
        mesh.lod_visible = self.lod_base;
        Ok(mesh)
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
        if !self.is_visible() || !self.lod_visible {
            self.visible_opaque.clear();
            self.visible_blended.clear();
            return Ok(());
        }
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

    pub(super) fn visible_blended_triangles(&self) -> u64 {
        self.visible_blended
            .iter()
            .map(|&i| u64::from(self.mesh.blended[i].draw.triangle_count()))
            .sum()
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
                    MeshLighting { irradiance: irrmap, prefiltered: prefmap, brdf: brdf_lut, sh: None },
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
    front_to_back: bool,
    layout: Option<OpaqueLayout>,
}

struct OpaqueLayout {
    sort: Option<SortPlan>,
    instances: Vec<OpaqueInstance>,
    draw_records: Vec<(u32, u32)>,
    representatives: Vec<usize>,
    indirect: IndirectDraws,
    counts: (usize, usize, usize),
    candidates: Arc<VkBuffer>,
    records: Arc<VkBuffer>,
    // Camera choices must not invalidate the probe baker's full-detail snapshot.
    lod: Option<lod::LodViews>,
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
            enabled: mesh.is_visible() && mesh.lod_base,
            front_face: mesh.renderer.front_face(),
        }
    }
}

// Associate each distinct uploaded primitive with one sample block, regardless
// of instance count. Only the current layout construction uses these addresses.
type SampleOffsets = HashMap<*const BoundedPrimitive, u32>;
fn gather_samples(meshes: &[SceneMesh], limit: usize) -> VulkanResult<(Vec<samples::Samples>, SampleOffsets)> {
    let mut seen = std::collections::HashSet::new();
    let mut groups = HashMap::new();
    for instance in meshes {
        let mesh = &instance.mesh;
        if !mesh.opaque.is_empty() && seen.insert(Arc::as_ptr(mesh)) {
            let vertex = mesh.geometry.buffers().0.handle();
            groups.entry(vertex).or_insert_with(Vec::new).push(mesh);
        }
    }
    let mut points = Vec::new();
    let mut offsets = HashMap::new();
    for group in groups.values() {
        let mut source = None;
        for mesh in group {
            let mut cached = mesh.samples.lock().unwrap();
            if cached.is_none() {
                if source.is_none() {
                    source = Some(samples::read_geometry(&mesh.geometry)?);
                }
                let (vertices, indices) = source.as_ref().unwrap();
                *cached = Some(samples::generate(vertices, indices, mesh.opaque.iter().map(|p| (p.draw, p.bounds))));
            }
            for &(i, block) in cached.as_ref().unwrap() {
                if points.len() == limit {
                    // A single storage binding cannot cover this scene. Use center depths.
                    return Ok((Vec::new(), HashMap::new()));
                }
                offsets.insert(std::ptr::from_ref(&mesh.opaque[i]), points.len() as u32);
                points.push(block);
            }
        }
    }
    Ok((points, offsets))
}

impl OpaqueScene {
    pub(super) fn new(engine: &VulkanEngine, meshes: &[SceneMesh], front_to_back: bool) -> VulkanResult<Self> {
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
                        variant.blend,
                        variant.vertex_pbr,
                    ),
                    primitive.draw.cull_mode.as_raw(),
                    front_face.as_raw(),
                )
            });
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
            let mut candidates: Vec<_> = draws
                .iter()
                .map(|&(_, _, p, offset)| CullCandidate::new(p.draw, p.bounds, offset))
                .collect();
            let sort = if front_to_back {
                SortPlan::new(engine, &indirect.batches, candidates.len(), |limit| {
                    let (samples, offsets) = gather_samples(meshes, limit)?;
                    for (candidate, &(_, _, p, _)) in candidates.iter_mut().zip(&draws) {
                        if let Some(&slot) = offsets.get(&std::ptr::from_ref(p)) {
                            candidate.set_samples(slot);
                        }
                    }
                    Ok(samples)
                })?
            } else {
                None
            };
            let candidates = CullCandidate::upload(engine, &candidates)?;
            let records = OpaqueLayout::upload_records(engine, &instances, &draw_records)?;
            Some(OpaqueLayout {
                sort,
                instances,
                draw_records,
                representatives,
                counts: indirect.counts(),
                indirect,
                candidates,
                records,
                lod: None,
            })
        };
        Ok(Self {
            total_primitives,
            blended_meshes,
            check_instances: false,
            front_to_back,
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
                *self = Self::new(engine, meshes, self.front_to_back)?;
            } else if edits().zip(&layout.instances).any(|(edit, previous)| edit != *previous) {
                let instances: Vec<_> = edits().collect();
                layout.records = OpaqueLayout::upload_records(engine, &instances, &layout.draw_records)?;
                layout.instances = instances;
                layout.lod = None;
            } else if let Some(lod) = &mut layout.lod {
                // Editing an alternative's enabled flag doesn't change the probe records.
                lod.current = None;
            }
        }
        self.check_instances = false;
        Ok(())
    }
}

#[cfg(test)]
thread_local! {
    static RECORD_UPLOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl OpaqueLayout {
    fn upload_records(engine: &VulkanEngine, instances: &[OpaqueInstance], draw_records: &[(u32, u32)]) -> VulkanResult<Arc<VkBuffer>> {
        #[cfg(test)]
        RECORD_UPLOADS.set(RECORD_UPLOADS.get() + 1);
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
    pipeline_key: Option<(GraphicsPipelineTarget, u32)>,
}

impl SceneOpaqueRenderer {
    pub(super) fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        Ok(Self {
            commands: CmdBufferRing::new(engine.device())?,
            culling: SceneCulling::new(engine)?,
            opaque_uniforms: MeshFrameUpload::default(),
            blend_upload: MeshFrameUpload::default(),
            pipelines: MeshPipelines::new(),
            pipeline_key: None,
        })
    }

    pub(super) fn disable_sorting(&mut self) {
        self.culling.disable_sorting();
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
        lighting: MeshLighting<'_>,
    ) -> VulkanResult<Option<OpaqueFrame>> {
        let Some(layout) = &scene.layout else {
            return Ok(None);
        };
        let counts = layout.counts;
        let records = layout.lod.as_ref().and_then(|lod| lod.current.as_ref()).unwrap_or(&layout.records);
        let culled = self
            .culling
            .record(engine, &layout.candidates, records, counts.0 as u32, layout.sort.as_ref())?;
        let frame = self
            .opaque_uniforms
            .frame_with_static_records(engine, records, layout.instances.len())?;
        let sh_coefficient_count = lighting.sh_coefficient_count();
        let pipeline_key = (target, sh_coefficient_count);
        if self.pipeline_key != Some(pipeline_key) {
            self.pipelines.clear();
            self.pipeline_key = Some(pipeline_key);
        }
        let pass = OpaquePass {
            engine,
            target,
            meshes,
            lighting,
        };
        let (draw, pipeline_bind_count) = layout.draw(pass, &frame, culled.indirect, &mut self.pipelines, &mut self.commands)?;
        Ok(Some(OpaqueFrame {
            pipeline_bind_count,
            draw,
            compute: culled.pass,
            visibility: culled.readback,
            counts,
        }))
    }
}

#[derive(Clone, Copy)]
struct OpaquePass<'a> {
    engine: &'a VulkanEngine,
    target: GraphicsPipelineTarget,
    meshes: &'a [SceneMesh],
    lighting: MeshLighting<'a>,
}

impl OpaqueLayout {
    fn draw(
        &self, pass: OpaquePass<'_>, frame: &MeshFrame, indirect: Arc<VkBuffer>, pipelines: &mut MeshPipelines,
        commands: &mut CmdBufferRing,
    ) -> VulkanResult<(DrawPayload, usize)> {
        let OpaquePass {
            engine,
            target,
            meshes,
            lighting,
        } = pass;
        let sh_coefficient_count = lighting.sh_coefficient_count();
        {
            let mut cache = engine.mesh_pipelines.lock().unwrap();
            for batch in &self.indirect.batches {
                if let std::collections::hash_map::Entry::Vacant(entry) = pipelines.entry(batch.pipeline) {
                    entry.insert(cache.get_pipeline::<Vertex>(engine, target, batch.pipeline, false, sh_coefficient_count)?);
                }
            }
        }
        let mut recording = commands.begin_draw_for_target(engine, target)?;
        let label = engine
            .device()
            .command_label(recording.command_buffer(), c"Opaque and masked geometry", [0.2, 0.6, 0.4, 1.0]);
        let mut state = MeshDrawState::default();
        for batches in self.indirect.batches.chunk_by(|a, b| a.group == b.group) {
            let mesh = &meshes[self.representatives[batches[0].group]];
            recording.keep_alive(mesh.mesh.clone());
            // SAFETY: The batch builder validated the draw source. Each group shares its geometry
            // and model resources, and the indirect buffer contains commands indexing these frame records.
            unsafe {
                mesh.renderer.record_indirect_group(
                    engine,
                    &mut recording,
                    target,
                    pipelines,
                    batches,
                    &indirect,
                    lighting,
                    mesh.mesh.materials.bindless_draw(),
                    frame,
                    None,
                    &mut state,
                )
            }?;
        }
        recording.keep_alive(indirect);
        drop(label);
        let binds = recording.pipeline_bind_count();
        Ok((recording.finish()?, binds))
    }
}

impl OpaqueScene {
    pub(super) fn geometry_key(&self) -> Option<&Arc<VkBuffer>> {
        self.layout.as_ref().map(|layout| &layout.records)
    }
}

pub(super) struct ProbeView {
    pub index: u32,
    pub position: Vec3,
    pub matrices: [glam::Mat4; 6],
}

pub(super) struct ProbeRenderer {
    indirect: Arc<VkBuffer>,
    target: Arc<crate::engine::offscreen::ProbeTarget>,
    faces: Vec<(CmdBufferRing, MeshFrameUpload)>,
    pipelines: MeshPipelines,
}

impl ProbeRenderer {
    pub(super) fn new(engine: &VulkanEngine, scene: &OpaqueScene) -> VulkanResult<Self> {
        let layout = scene.layout.as_ref().unwrap();
        Ok(Self {
            indirect: layout.indirect.static_commands(engine)?,
            target: Arc::new(crate::engine::offscreen::ProbeTarget::new(engine)?),
            faces: (0..6)
                .map(|_| Ok((CmdBufferRing::new(engine.device())?, MeshFrameUpload::default())))
                .collect::<VulkanResult<_>>()?,
            pipelines: MeshPipelines::new(),
        })
    }

    pub(super) fn capture(
        &mut self, engine: &VulkanEngine, scene: &OpaqueScene, meshes: &[SceneMesh], lighting: MeshLighting<'_>, view: ProbeView,
        samples: Arc<VkBuffer>,
    ) -> VulkanResult<crate::engine::offscreen::ProbeCapture> {
        let layout = scene.layout.as_ref().unwrap();
        let ProbeView {
            index: probe,
            position,
            matrices,
        } = view;
        let pass = OpaquePass {
            engine,
            target: self.target.target,
            meshes,
            lighting,
        };
        let mut faces = Vec::with_capacity(6);
        for ((commands, upload), matrix) in self.faces.iter_mut().zip(matrices) {
            let frame = upload.probe_frame(engine, &layout.records, layout.instances.len(), position, matrix)?;
            let (mut draw, _) = layout.draw(pass, &frame, self.indirect.clone(), &mut self.pipelines, commands)?;
            draw.keep_alive(self.target.clone());
            draw.keep_alive(samples.clone());
            faces.push(draw);
        }
        Ok(crate::engine::offscreen::ProbeCapture {
            target: self.target.clone(),
            faces,
            samples,
            probe,
        })
    }
}

/// Records blended draws across mesh instances in back-to-front order.
pub struct BlendRenderer {
    scene_pass: BlendPassRecorder,
    detector: Option<transmission_visibility::Detector>,
    snapshot_pass: Option<BlendPassRecorder>,
    pipelines: MeshPipelines,
    pipeline_key: Option<(GraphicsPipelineTarget, u32)>,
}

enum BlendPass<'a> {
    Layer,
    Scene(Option<&'a Arc<OpaqueSnapshot>>),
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
        // Packed meshes have distinct geometry objects even when all bound buffers match.
        self.frame.shares_bindings(other.frame)
            && self.mesh.mesh.geometry.bindings() == other.mesh.mesh.geometry.bindings()
            && Arc::ptr_eq(&self.mesh.mesh.materials, &other.mesh.mesh.materials)
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct BlendCounts {
    pub(super) draws: usize,
    pub(super) batches: usize,
    pub(super) singletons: usize,
    pub(super) pipeline_binds: usize,
}

#[derive(Default)]
pub(super) struct BlendPasses {
    pub(super) detection: Option<(DrawPayload, Arc<VkBuffer>)>,
    pub(super) scene: Option<DrawPayload>,
    pub(super) transmission: Option<TransmissionFrame>,
    pub(super) scene_counts: Option<BlendCounts>,
    pub(super) snapshot_counts: Option<BlendCounts>,
}

impl BlendRenderer {
    pub fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        Ok(Self {
            scene_pass: BlendPassRecorder::new(engine)?,
            detector: None,
            snapshot_pass: None,
            pipelines: MeshPipelines::new(),
            pipeline_key: None,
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
            MeshLighting { irradiance: irrmap, prefiltered: prefmap, brdf: brdf_lut, sh: None },
            None,
        )
        .map(|passes| passes.scene)
    }

    pub(super) fn render_for_target<'a>(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, meshes: impl IntoIterator<Item = &'a SceneMesh>,
        lighting: MeshLighting<'_>, snapshot: Option<&Arc<OpaqueSnapshot>>,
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

        let pipeline_key = (target, lighting.sh_coefficient_count());
        if self.pipeline_key != Some(pipeline_key) {
            self.pipelines.clear();
            self.pipeline_key = Some(pipeline_key);
        }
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
                let (payload, counts) = pass.record(engine, target, lighting, &background_draws, BlendPass::Layer, &mut self.pipelines)?;
                snapshot_counts = Some(counts);
                Some((payload, pass.indirect.command_descriptor(engine.get_current_frame())))
            }
        } else {
            None
        };
        let (scene, counts) = self
            .scene_pass
            .record(engine, target, lighting, &draws, BlendPass::Scene(snapshot), &mut self.pipelines)?;
        let mut passes = BlendPasses {
            scene_counts: Some(counts),
            snapshot_counts,
            ..Default::default()
        };
        if let Some(snapshot) = snapshot {
            let detector = match &mut self.detector {
                Some(detector) => detector,
                None => self.detector.insert(transmission_visibility::Detector::new(engine)?),
            };
            let (detection, indices, readback) = detector.record(engine, target, snapshot, &draws, &self.scene_pass.indirect)?;
            let (snapshot_blends, redraw) = snapshot_draw.unzip();
            let commands = TransmissionCommands {
                indices,
                late: self.scene_pass.indirect.command_descriptor(engine.get_current_frame()),
                redraw,
            };
            passes.detection = Some((detection, readback));
            passes.transmission = Some(TransmissionFrame {
                snapshot: Arc::clone(snapshot),
                snapshot_blends,
                late_draws: scene,
                commands,
            });
        } else {
            passes.scene = Some(scene);
        }
        Ok(passes)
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
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, lighting: MeshLighting<'_>, draws: &[BlendDraw<'_>],
        pass: BlendPass<'_>, pipelines: &mut MeshPipelines,
    ) -> VulkanResult<(DrawPayload, BlendCounts)> {
        let mut singletons = 0;
        let snapshot = match pass {
            BlendPass::Layer => None,
            BlendPass::Scene(snapshot) => snapshot,
        };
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
            let usage = match pass {
                BlendPass::Scene(None) => vk::BufferUsageFlags::empty(),
                BlendPass::Scene(Some(_)) | BlendPass::Layer => vk::BufferUsageFlags::STORAGE_BUFFER,
            };
            let buffer = self.indirect.upload(engine, usage)?;
            recording.keep_alive(buffer.clone());
            {
                let mut cache = None;
                let sh_coefficient_count = lighting.sh_coefficient_count();
                for batch in &mut self.indirect.batches {
                    if matches!(pass, BlendPass::Layer) {
                        batch.pipeline.blend = MeshBlend::Coverage;
                    }
                    singletons += usize::from(batch.draw_range().len() == 1);
                    // Snapshot pipelines are resolved separately by bind_draw_pipeline.
                    if batch.samples_snapshot {
                        continue;
                    }
                    if let std::collections::hash_map::Entry::Vacant(entry) = pipelines.entry(batch.pipeline) {
                        let cache = cache.get_or_insert_with(|| engine.mesh_pipelines.lock().unwrap());
                        entry.insert(cache.get_pipeline::<Vertex>(engine, target, batch.pipeline, false, sh_coefficient_count)?);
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
        }
        let counts = BlendCounts {
            draws: draws.len(),
            batches: self.indirect.batches.len(),
            singletons,
            pipeline_binds: recording.pipeline_bind_count(),
        };
        Ok((recording.finish()?, counts))
    }
}

#[cfg(all(test, feature = "winit", any(target_os = "windows", target_os = "linux")))]
mod transmission_tests;

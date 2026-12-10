use super::frustum::Frustum;
use super::material::ModelResources;
use crate::engine::offscreen::OpaqueSnapshot;
use crate::model::{Aabb, Vertex};
use crate::renderer::{MeshDrawState, MeshGeometry, MeshPipelineVariant};
use crate::{
    Camera, CmdBufferRing, DrawPayload, GraphicsPipelineTarget, LightData, MeshAlphaMode, MeshRenderData, MeshRenderer, MeshShading,
    Texture, VkBuffer, VkError, VulkanEngine, VulkanResult,
};
use ash::vk;
use glam::{Affine3A, Vec3};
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
    uniforms: Arc<VkBuffer>,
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
                // SAFETY: There are no draw ranges or material descriptors in this payload.
                let result = unsafe {
                    self.renderer.render_draws(
                        engine,
                        target,
                        std::iter::empty(),
                        [irrmap, prefmap, brdf_lut],
                        self.mesh.materials.bindless_draw(),
                    )
                };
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

    pub(crate) fn render_visible(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget, irrmap: &Texture, prefmap: &Texture, brdf_lut: &Texture,
    ) -> VulkanResult<Option<DrawPayload>> {
        self.prepared_blend = None;
        self.validate_draw_source(engine)?;
        let bindless = self.mesh.materials.bindless_draw();
        let frustum = Frustum::new(engine.view_proj * self.renderer.model);
        for (primitives, visible) in [
            (&self.mesh.opaque, &mut self.visible_opaque),
            (&self.mesh.blended, &mut self.visible_blended),
        ] {
            visible.clear();
            visible.extend(primitives.iter().enumerate().filter_map(|(index, primitive)| {
                primitive
                    .bounds
                    .as_ref()
                    .is_none_or(|bounds| frustum.intersects(bounds))
                    .then_some(index)
            }));
        }

        let payload = if self.visible_opaque.is_empty() {
            if !self.visible_blended.is_empty() {
                // The blended pass shares this instance's pipeline and object uniforms.
                self.renderer.prepare_draws(engine, target)?;
            }
            None
        } else {
            let draws = self.visible_opaque.iter().map(|&index| &self.mesh.opaque[index].draw);
            // SAFETY: These immutable draws were validated at upload for this geometry and materials.
            // The source check above ties them to the current renderer and device.
            let mut payload = unsafe {
                self.renderer
                    .render_draws(engine, target, draws, [irrmap, prefmap, brdf_lut], bindless)
            }?;
            payload.keep_alive(self.mesh.clone());
            Some(payload)
        };
        if !self.visible_blended.is_empty() {
            self.prepared_blend = Some(PreparedBlend {
                frame: engine.frame_id(),
                target,
                uniforms: Arc::clone(self.renderer.object_uniforms(engine)),
            });
        }
        Ok(payload)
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
            if !mesh.prepared_blend.as_ref().is_some_and(|prepared| {
                prepared.frame == frame
                    && prepared.target == target
                    && Arc::ptr_eq(&prepared.uniforms, mesh.renderer.object_uniforms(engine))
            }) {
                return Err(VkError::invalid_argument(
                    "BlendRenderer::render",
                    "meshes",
                    "blended mesh was not prepared for the current frame",
                ));
            }
            let model_view = view * mesh.renderer.model;
            draws.extend(mesh.visible_blended.iter().map(|&index| {
                let primitive = &mesh.mesh.blended[index];
                let center = primitive
                    .bounds
                    .as_ref()
                    .map_or(Vec3::ZERO, |bounds| bounds.min * 0.5 + bounds.max * 0.5);
                let depth = -model_view.transform_point3(center).z;
                (depth, mesh, &primitive.draw)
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
        draws: &[(f32, &SceneMesh, &MeshRenderData)], snapshot: Option<&Arc<OpaqueSnapshot>>,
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
                        run.iter().map(|entry| entry.2),
                        lighting,
                        snapshot.map(Arc::as_ref),
                        run[0].1.mesh.materials.bindless_draw(),
                        &mut state,
                    )
                }?;
            }
        }
        recording.finish()
    }
}

use super::ModelResources;
use super::frustum::Frustum;
use crate::model::{Aabb, Vertex};
use crate::renderer::MeshGeometry;
use crate::{
    Camera, CmdBufferRing, DrawPayload, LightData, MeshAlphaMode, MeshRenderData, MeshRenderer, Texture, VulkanDevice, VulkanEngine,
    VulkanResult,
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
    opaque: Vec<BoundedPrimitive>,
    blended: Vec<BoundedPrimitive>,
    visible_opaque: Vec<usize>,
    visible_blended: Vec<usize>,
    _resources: Arc<ModelResources>,
    pub name: String,
    /// Visibility flag for callers to check when scheduling draws.
    pub enabled: bool,
}

struct BoundedPrimitive {
    draw: MeshRenderData,
    bounds: Option<Aabb>,
}

impl SceneMesh {
    pub(crate) fn new(
        engine: &VulkanEngine, geometry: Arc<MeshGeometry<Vertex>>, transform: Affine3A, name: String,
        primitives: Vec<(MeshRenderData, Option<Aabb>)>, resources: Arc<ModelResources>,
    ) -> VulkanResult<Self> {
        let renderer = MeshRenderer::from_geometry(engine, geometry, transform, primitives.iter().map(|(draw, _)| draw.pipeline_key()))?;
        let (opaque, blended): (Vec<_>, Vec<_>) = primitives
            .into_iter()
            .map(|(draw, bounds)| BoundedPrimitive {
                draw,
                bounds: bounds.filter(Aabb::is_valid),
            })
            .partition(|primitive| primitive.draw.alpha_mode != MeshAlphaMode::Blend);
        Ok(Self {
            renderer,
            visible_opaque: Vec::with_capacity(opaque.len()),
            visible_blended: Vec::with_capacity(blended.len()),
            opaque,
            blended,
            _resources: resources,
            name,
            enabled: true,
        })
    }

    pub(crate) fn primitive_count(&self) -> usize {
        self.opaque.len() + self.blended.len()
    }

    pub(crate) fn visible_primitive_count(&self) -> usize {
        self.visible_opaque.len() + self.visible_blended.len()
    }

    /// Cull against the current camera, record visible opaque and masked draws, and prepare visible blended draws.
    pub fn render(&mut self, engine: &VulkanEngine, irrmap: &Texture, prefmap: &Texture, brdf_lut: &Texture) -> VulkanResult<DrawPayload> {
        match self.render_visible(engine, irrmap, prefmap, brdf_lut)? {
            Some(draw) => Ok(draw),
            None => self.renderer.render(engine, &[], irrmap, prefmap, brdf_lut),
        }
    }

    pub(crate) fn render_visible(
        &mut self, engine: &VulkanEngine, irrmap: &Texture, prefmap: &Texture, brdf_lut: &Texture,
    ) -> VulkanResult<Option<DrawPayload>> {
        let frustum = Frustum::new(engine.view_proj * self.renderer.model);
        for (primitives, visible) in [(&self.opaque, &mut self.visible_opaque), (&self.blended, &mut self.visible_blended)] {
            visible.clear();
            visible.extend(primitives.iter().enumerate().filter_map(|(index, primitive)| {
                primitive
                    .bounds
                    .as_ref()
                    .is_none_or(|bounds| frustum.intersects(bounds))
                    .then_some(index)
            }));
        }

        if self.visible_opaque.is_empty() {
            if !self.visible_blended.is_empty() {
                // The blended pass shares this instance's pipeline and object uniforms.
                self.renderer.prepare_draws(engine)?;
            }
            return Ok(None);
        }
        let draws = self.visible_opaque.iter().map(|&index| &self.opaque[index].draw);
        self.renderer.render_draws(engine, draws, irrmap, prefmap, brdf_lut).map(Some)
    }
}

/// Records blended draws across mesh instances in back-to-front order.
pub struct BlendRenderer {
    device: Arc<VulkanDevice>,
    cmd_buffers: CmdBufferRing,
}

impl BlendRenderer {
    pub fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        Ok(Self {
            device: Arc::clone(engine.device()),
            cmd_buffers: CmdBufferRing::new(engine.device())?,
        })
    }

    /// Record the blended pass for visible meshes whose `SceneMesh::render` succeeded this frame.
    pub fn render<'a>(
        &self, engine: &VulkanEngine, meshes: impl IntoIterator<Item = &'a SceneMesh>, irrmap: &Texture, prefmap: &Texture,
        brdf_lut: &Texture,
    ) -> VulkanResult<Option<DrawPayload>> {
        let view = engine.camera.get_view_transform();
        let mut draws = Vec::new();
        for mesh in meshes.into_iter().filter(|mesh| !mesh.visible_blended.is_empty()) {
            let model_view = view * mesh.renderer.model;
            draws.extend(mesh.visible_blended.iter().map(|&index| {
                let primitive = &mesh.blended[index];
                let center = primitive
                    .bounds
                    .as_ref()
                    .map_or(Vec3::ZERO, |bounds| bounds.min * 0.5 + bounds.max * 0.5);
                let depth = -model_view.transform_point3(center).z;
                (depth, mesh, &primitive.draw)
            }));
        }
        if draws.is_empty() {
            return Ok(None);
        }
        // Stable sorting preserves scene and primitive order for equal depths.
        draws.sort_by(|a, b| b.0.total_cmp(&a.0));

        let cmd_buffer = self.cmd_buffers.get_current_buffer(engine)?;
        engine.begin_secondary_draw_commands(cmd_buffer, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;
        {
            let _label = self
                .device
                .command_label(cmd_buffer, c"Transparent geometry", [0.7, 0.45, 0.2, 1.0]);
            for run in draws.chunk_by(|a, b| std::ptr::eq(a.1, b.1)) {
                run[0]
                    .1
                    .renderer
                    .record_draws(engine, cmd_buffer, run.iter().map(|entry| entry.2), irrmap, prefmap, brdf_lut);
            }
        }
        Ok(Some(DrawPayload::new(engine.end_secondary_draw_commands(cmd_buffer)?)))
    }
}

impl Drop for BlendRenderer {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().unwrap();
        }
    }
}

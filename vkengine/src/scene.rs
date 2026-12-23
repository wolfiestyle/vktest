//! Scene rendering for uploaded models. The caller owns the window and event loop.

mod bake;
pub(crate) mod basis_texture;
pub(crate) mod bindless;
pub use bake::{EnvironmentBake, PendingEnvironment};
mod attachment;
mod cluster;
mod culling;
mod detail;
mod environment;
mod frustum;
pub(crate) mod material;
mod mesh;
pub use attachment::{Attachment, DetachMode, RemovalPolicy};
mod nodes;
pub use nodes::{NodeRef, NodeState};
pub use vktest_shared::hierarchy::{LocalTransform, NodeId};
mod placement;
mod probes;
mod runtime;
pub use runtime::PrefabRef;
mod sorting;
pub(crate) mod upload;
pub use upload::ModelUploads;

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ash::vk;
use glam::Affine3A;

use crate::engine::offscreen::{HdrCompositor, presentation_target};
use crate::engine::{DEFAULT_MSAA_SAMPLES, DEFAULT_VSYNC};
use crate::model::{MeshId, ModelData};
use crate::renderer::{MeshLighting, ShIrradiance};
use crate::{
    Baker, Camera, ComputePayload, CubeData, DeviceSelection, DrawPayload, GraphicsPipelineTarget, ImageData, LightData, ProceduralSky,
    SkyboxRenderer, Texture, VkError, VulkanDevice, VulkanEngine, VulkanResult,
};

pub use crate::baker::DiffuseIrradiance;
use crate::baker::PanoramaProjection;
use crate::tonemap::ToneMapParams;
pub use crate::{ComputeContext, EXPOSURE_EV_RANGE, OverlayContext, ToneMapper};

pub const HDR_HEADROOM_RANGE: std::ops::RangeInclusive<f32> = 1.0..=16.0;
pub use environment::EnvironmentData;
use environment::UploadedEnvironment;
pub(crate) use mesh::UploadedMesh;
pub use mesh::{BlendRenderer, Scene, SceneMesh, SceneModel};
use placement::{Placements, world_transforms};
use upload::ModelAssets;

static NEXT_RENDERER_ID: AtomicU64 = AtomicU64::new(0);
const FRAME_PERFORMANCE_TARGET: &str = "vkengine::frame_performance";
const FRAME_PERFORMANCE_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelId {
    renderer: u64,
    index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SceneId {
    renderer: u64,
    model: Option<ModelId>,
    index: usize,
}

impl SceneId {
    /// Model-local scene index for legacy scenes, opaque world key otherwise.
    pub fn index(self) -> usize {
        self.index
    }
}

/// An occurrence of a prefab or individual mesh in one scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstanceId {
    scene: SceneId,
    id: u64,
}

/// Compatibility name for the mesh placement API.
pub type PlacementId = InstanceId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnvironmentId {
    renderer: u64,
    index: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct EnvironmentOptions {
    /// Maximum cubemap face size. `None` uses the source resolution.
    pub max_size: Option<u32>,
}

impl Default for EnvironmentOptions {
    fn default() -> Self {
        Self { max_size: Some(1024) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Background {
    /// Linear RGBA clear color.
    Clear([f32; 4]),
    /// Display a map from the selected lighting environment.
    Skybox(SkyboxView),
}

impl Default for Background {
    fn default() -> Self {
        Self::Clear([0.02, 0.02, 0.02, 1.0])
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SkyboxView {
    Environment { lod: f32 },
    Irradiance,
    Prefiltered { lod: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderSettings {
    pub msaa_samples: u32,
    pub vsync: bool,
    /// Sort opaque triangles within each indirect batch on the GPU. Defaults to off.
    pub front_to_back: bool,
    pub tone_mapper: ToneMapper,
    pub exposure_ev: f32,
    /// Use HDR where supported by default. An explicit request for HDR requires support.
    pub hdr_compositing: Option<bool>,
    /// Request extended-linear display output when the surface and scene compositor support it.
    pub hdr_display_output: bool,
    /// Manual peak brightness relative to reference white.
    pub hdr_headroom: f32,
}

impl RenderSettings {
    fn tone_mapping(self) -> VulkanResult<ToneMapParams> {
        if !EXPOSURE_EV_RANGE.contains(&self.exposure_ev) {
            return Err(VkError::invalid_argument(
                "RenderSettings",
                "exposure_ev",
                "Exposure must be between -8 and +8 EV",
            ));
        }
        if !HDR_HEADROOM_RANGE.contains(&self.hdr_headroom) {
            return Err(VkError::invalid_argument(
                "RenderSettings",
                "hdr_headroom",
                "HDR headroom must be between 1× and 16×",
            ));
        }
        Ok(ToneMapParams::new(self.tone_mapper, self.exposure_ev))
    }
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            msaa_samples: DEFAULT_MSAA_SAMPLES,
            vsync: DEFAULT_VSYNC,
            front_to_back: false,
            tone_mapper: ToneMapper::default(),
            exposure_ev: 0.0,
            hdr_compositing: None,
            hdr_display_output: false,
            hdr_headroom: 4.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FrameStats {
    pub frame_count: u64,
    pub timestamp: Instant,
    pub frame_time: Duration,
    /// CPU frame preparation and primary command recording, excluding the frame-slot wait and image acquisition.
    pub cpu_time: Duration,
    /// Zero until a GPU timing sample is available or when timestamps are unsupported.
    pub gpu_time: Duration,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PrimitiveVisibility {
    /// Transmission outcome for the same completed frame as the recorded counts.
    pub transmission: TransmissionPasses,
    /// Draws after optional clustering that passed frustum culling.
    pub visible: usize,
    /// All draws after optional clustering, including disabled instances.
    pub total: usize,
    /// Triangle instances after opaque culling and transparent preparation.
    /// Blends count once, before the GPU transmission visibility test.
    pub triangles: u64,
    /// GPU time for opaque culling and optional sorting, when timestamps are available.
    pub cull_time: Option<Duration>,
    /// Opaque and masked indirect batches recorded for this frame.
    pub opaque_batches: usize,
    /// Graphics pipeline binds for these batches.
    pub opaque_pipeline_binds: usize,
    /// Recorded blended and transmissive draws in the main scene pass, excluding snapshot redraws.
    /// GPU suppression of hidden transmission leaves the recorded counts unchanged.
    pub transparent_draws: usize,
    pub transparent_batches: usize,
    pub transparent_singletons: usize,
    pub transparent_pipeline_binds: usize,
    /// Extra blended draws recorded for the transmission snapshot.
    pub snapshot_blend_draws: usize,
    pub snapshot_blend_batches: usize,
    pub snapshot_blend_singletons: usize,
    pub snapshot_blend_pipeline_binds: usize,
}

/// Transmission outcome for a completed scene frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TransmissionPasses {
    #[default]
    Inactive,
    AlphaFallback,
    /// No transmissive geometry passed the GPU depth test. Attachment operations may still run.
    Culled,
    /// At least one fragment passed the depth test, enabling the snapshot and transmission draws.
    Snapshot {
        msaa_resolve: bool,
        blend_redraw: bool,
        mip_levels: u32,
    },
}

pub struct Frame<'a> {
    pub scene: SceneId,
    pub camera: &'a Camera,
    pub lights: &'a [LightData],
    pub environment: Option<EnvironmentId>,
    pub background: Background,
    pub overlay: Option<&'a mut dyn Overlay>,
}

/// Records an optional draw that executes after the scene in the same rendering scope.
pub trait Overlay {
    /// Called on the thread rendering the frame, after the render target is prepared.
    /// The draw shares the scene's color and depth attachments. Return `Ok(None)` to skip it.
    /// A recording error is logged and the scene is still submitted.
    fn record(&mut self, context: &OverlayContext<'_>) -> VulkanResult<Option<DrawPayload>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameOutcome {
    Presented,
    Skipped,
}

pub struct SceneMeshMut<'a> {
    pub name: &'a str,
    pub visible: &'a mut bool,
    pub transform: &'a mut Affine3A,
}

struct RegisteredModel {
    hierarchy: Option<Arc<vktest_shared::bindings::BoundHierarchy>>,
    resources: crate::model::PrefabResources,
    prefabs: Vec<Arc<runtime::PrefabAsset>>,
    rendered: SceneModel,
    assets: ModelAssets,
    placements: Vec<Placements>,
    opaque_scenes: Vec<Option<mesh::OpaqueScene>>,
}

struct Environment {
    skybox: Texture,
    irradiance: DiffuseEnvironment,
    alternate_irradiance: Vec<(DiffuseIrradiance, DiffuseEnvironment)>,
    prefiltered: Texture,
}

impl Environment {
    fn irradiance(&self, mode: DiffuseIrradiance) -> &DiffuseEnvironment {
        self.alternate_irradiance
            .iter()
            .find(|(baked_mode, _)| *baked_mode == mode)
            .map_or(&self.irradiance, |(_, irradiance)| irradiance)
    }
}

enum DiffuseEnvironment {
    Cubemap(Texture),
    Sh(ShIrradiance),
}

struct FramePerformanceWindow {
    started: Instant,
    presented_frames: u64,
}

struct CompletedVisibility {
    scene: SceneId,
    frame: u64,
    counts: PrimitiveVisibility,
}

/// Owns uploaded scenes, environments, and the standard scene passes. Keep the
/// window alive until after the renderer and any overlays have been dropped.
///
/// Enable `vkengine::frame_performance=trace` for once-per-second performance
/// summaries with presented FPS, the latest CPU and GPU timings, and culling counts.
pub struct SceneRenderer {
    id: u64,
    next_asset_index: usize,
    models: HashMap<usize, RegisteredModel>,
    worlds: HashMap<usize, runtime::World>,
    #[cfg(feature = "gltf")]
    retiring_uploads: crate::GpuRetirementQueue<ModelUploads>,
    environments: HashMap<usize, Environment>,
    retiring_environments: crate::GpuRetirementQueue<Environment>,
    baker: Option<Arc<Baker>>,
    diffuse_irradiance: DiffuseIrradiance,
    bake_diffuse_irradiance_variants: bool,
    brdf_lut: Option<Texture>,
    black_cubemap: Texture,
    neutral_brdf: Texture,
    skybox: Option<SkyboxRenderer>,
    hdr_compositor: Option<HdrCompositor>,
    blend_renderer: BlendRenderer,
    pool: yastl::Pool,
    opaque_renderer: mesh::SceneOpaqueRenderer,
    probes_enabled: bool,
    probes: Option<probes::ProbeBake>,
    mesh_visibility: Vec<bool>,
    last_presented_scene: Option<SceneId>,
    completed_visibility: Arc<Mutex<Option<CompletedVisibility>>>,
    frame_performance_window: Option<FramePerformanceWindow>,
    meshlet_settings: Option<meshoptimizer_rs::MeshletSettings>,
    cluster_colors: bool,
    settings: RenderSettings,
    engine: VulkanEngine,
}

impl SceneRenderer {
    pub fn new<W>(window: Arc<W>, app_name: &str, device_selection: DeviceSelection) -> VulkanResult<Self>
    where
        W: crate::WindowSurfaceOwner,
    {
        Self::new_with_settings(window, app_name, device_selection, RenderSettings::default())
    }

    /// Apply render settings before creating the swapchain or any rendering pipelines.
    /// Uses HDR compositing when the device supports the requested sample count.
    pub fn new_with_settings<W>(
        window: Arc<W>, app_name: &str, device_selection: DeviceSelection, settings: RenderSettings,
    ) -> VulkanResult<Self>
    where
        W: crate::WindowSurfaceOwner,
    {
        let tone_mapping = settings.tone_mapping()?;
        let mut engine = VulkanEngine::new_with_settings(window, app_name, device_selection, settings.msaa_samples, settings.vsync)?;
        engine.tone_mapping = tone_mapping;
        let samples = vk::SampleCountFlags::from_raw(settings.msaa_samples);
        let hdr_compositor = create_hdr_compositor(&engine, samples, settings.hdr_compositing)?;
        if hdr_compositor.is_some() {
            tracing::debug!("Enabled HDR scene compositing");
        } else if settings.hdr_compositing.is_none() {
            tracing::warn!(
                msaa_samples = settings.msaa_samples,
                "HDR scene compositing unavailable, using direct rendering"
            );
        }
        let black_cubemap = engine.create_cubemap(1, 1, CubeData::from_array([&[0, 0, 0, 255]; 6]))?;
        let blend_renderer = BlendRenderer::new(&engine)?;
        let opaque_renderer = mesh::SceneOpaqueRenderer::new(&engine)?;
        // A BRDF value of (0, 1) keeps the shader's IBL math finite even for a
        // perfect conductor. The black cubemap makes the resulting IBL zero.
        let neutral_brdf = Texture::new(
            engine.device(),
            [1, 1].into(),
            vk::Format::R8G8B8A8_UNORM,
            ImageData::Single(&[0, 255, 0, 255]),
            None,
            Default::default(),
        )?;
        let workers = std::thread::available_parallelism().map_or(1, |count| count.get().min(16));
        Ok(Self {
            id: NEXT_RENDERER_ID.fetch_add(1, Ordering::Relaxed),
            next_asset_index: 0,
            models: HashMap::new(),
            worlds: HashMap::new(),
            #[cfg(feature = "gltf")]
            retiring_uploads: Default::default(),
            environments: HashMap::new(),
            retiring_environments: Default::default(),
            baker: None,
            diffuse_irradiance: DiffuseIrradiance::default(),
            bake_diffuse_irradiance_variants: false,
            brdf_lut: None,
            black_cubemap,
            neutral_brdf,
            skybox: None,
            hdr_compositor,
            blend_renderer,
            pool: yastl::Pool::new(workers),
            opaque_renderer,
            probes_enabled: false,
            probes: None,
            mesh_visibility: Vec::new(),
            last_presented_scene: None,
            completed_visibility: Arc::new(Mutex::new(None)),
            frame_performance_window: None,
            meshlet_settings: Some(meshoptimizer_rs::MeshletSettings {
                max_vertices: 256,
                max_triangles: 256,
            }),
            cluster_colors: false,
            settings,
            engine,
        })
    }

    /// Keep original primitive ranges on subsequent uploads.
    pub fn disable_meshlets(&mut self) {
        self.meshlet_settings = None;
    }

    /// Override the default limits of 256 vertices and 256 triangles per meshlet on subsequent uploads.
    pub fn set_meshlet_size(&mut self, max_vertices: usize, max_triangles: usize) -> VulkanResult<()> {
        meshoptimizer_rs::build_meshlets_bound(0, max_vertices, max_triangles)
            .map_err(|_| VkError::invalid_argument("meshlet size", "limits", "expected 3–256 vertices and 1–512 triangles"))?;
        self.meshlet_settings = Some(meshoptimizer_rs::MeshletSettings {
            max_vertices,
            max_triangles,
        });
        Ok(())
    }

    /// Assign unlit debug colors to opaque and masked draws on subsequent uploads.
    pub fn set_cluster_colors(&mut self, enabled: bool) {
        self.cluster_colors = enabled;
    }

    /// CPU time spent partitioning geometry for this model.
    pub fn clustering_time(&self, model: ModelId) -> VulkanResult<Duration> {
        Ok(self.model(model)?.assets.clustering_time)
    }

    /// Validate and upload a native asset package and its scenes.
    pub fn upload_model(&mut self, data: &ModelData) -> VulkanResult<ModelId> {
        self.upload_model_with_textures(data, ModelUploads::default())
    }

    /// Reuse submitted textures and upload any remaining assets. The next
    /// frame waits on the GPU for texture sampling. Other uploads including
    /// geometry can still require synchronous transfers.
    pub fn upload_model_with_textures(&mut self, data: &ModelData, uploads: ModelUploads) -> VulkanResult<ModelId> {
        self.upload_package(data, uploads, true)
    }

    fn upload_package(&mut self, data: &ModelData, mut uploads: ModelUploads, legacy_scenes: bool) -> VulkanResult<ModelId> {
        if uploads.renderer.is_some_and(|id| id != self.id) {
            return Err(VkError::invalid_argument("model upload", "uploads", "belongs to another renderer"));
        }
        let (rendered, assets) = upload::upload_model(
            &self.engine,
            data,
            &mut uploads,
            self.meshlet_settings,
            self.cluster_colors,
            self.settings.front_to_back,
            legacy_scenes,
        )?;
        #[cfg(feature = "gltf")]
        if let Some(ring) = &mut uploads.ring {
            ring.acquire_for_graphics()?;
        }
        #[cfg(feature = "gltf")]
        if let Some(point) = uploads.last_completion().cloned() {
            // Material textures are first sampled by fragment shaders. Keep the
            // cache alive independently of the handle held by the next frame.
            self.engine.wait_before_frame(point.at(vk::PipelineStageFlags2::FRAGMENT_SHADER))?;
            self.retiring_uploads.retain_until(&point, uploads);
            self.retiring_uploads.collect()?;
        }
        let placements = (0..rendered.scenes.len()).map(|_| Placements::default()).collect();
        let opaque_scenes = (0..rendered.scenes.len()).map(|_| None).collect();
        Ok(self.register_model(RegisteredModel {
            hierarchy: data.hierarchy.clone(),
            resources: data.prefab_resources.clone(),
            prefabs: data
                .scenes
                .iter()
                .enumerate()
                .map(|(index, scene)| {
                    Arc::new(runtime::PrefabAsset {
                        scene: scene.clone(),
                        hierarchy: data.hierarchy.clone(),
                        roots: None,
                        index,
                    })
                })
                .collect(),
            rendered,
            assets,
            placements,
            opaque_scenes,
        }))
    }

    fn register_model(&mut self, model: RegisteredModel) -> ModelId {
        let id = ModelId {
            renderer: self.id,
            index: self.next_asset_index,
        };
        self.next_asset_index += 1;
        self.models.insert(id.index, model);
        id
    }

    /// Release model packages and their scenes after GPU work completes.
    /// Instances placed in other models retain their shared mesh resources.
    pub fn unload_models(&mut self, models: &[ModelId]) -> VulkanResult<()> {
        for &model in models {
            self.model(model)?;
        }
        if models.is_empty() {
            return Ok(());
        }
        self.device().device_wait_idle()?;
        for model in models {
            self.models.remove(&model.index);
        }
        self.forget_scenes(|scene| scene.model.is_some_and(|model| models.contains(&model)));
        Ok(())
    }

    fn forget_scenes(&mut self, removed: impl Fn(SceneId) -> bool) {
        if self.last_presented_scene.is_some_and(&removed) {
            self.last_presented_scene = None;
            self.probes = None;
        }
        let mut completed = self.completed_visibility.lock().unwrap();
        if completed.as_ref().is_some_and(|frame| removed(frame.scene)) {
            *completed = None;
        }
    }

    pub fn scenes(&self, model: ModelId) -> VulkanResult<&[Scene]> {
        Ok(&self.model(model)?.rendered.scenes)
    }

    pub fn default_scene(&self, model: ModelId) -> VulkanResult<SceneId> {
        self.scene_id(model, self.model(model)?.rendered.default_scene.unwrap_or(0))
    }

    pub fn scene_id(&self, model: ModelId, index: usize) -> VulkanResult<SceneId> {
        if index >= self.scenes(model)?.len() {
            return Err(VkError::invalid_argument("SceneRenderer::scene_id", "index", "unknown scene index"));
        }
        Ok(SceneId {
            renderer: self.id,
            model: Some(model),
            index,
        })
    }

    pub fn scene(&self, scene: SceneId) -> VulkanResult<&Scene> {
        if scene.renderer != self.id {
            return Err(VkError::invalid_argument(
                "SceneRenderer::scene",
                "scene",
                "belongs to another renderer",
            ));
        }
        match scene.model {
            Some(model) => self.scenes(model)?.get(scene.index),
            None => self.worlds.get(&scene.index).map(|world| &world.scene),
        }
        .ok_or(VkError::invalid_argument("SceneRenderer::scene", "scene", "unknown scene index"))
    }

    /// Place instances of the source scene's original meshes in the destination.
    /// The placement transform is applied to the source instances' current transforms.
    /// The destination keeps its cameras and lights, and existing live placements are excluded from the source.
    pub fn place_scene(&mut self, destination: SceneId, source: SceneId, transform: Affine3A) -> VulkanResult<PlacementId> {
        self.scene(destination)?;
        let scene = self.scene(source)?;
        let model = source
            .model
            .ok_or(VkError::invalid_argument("place_scene", "source", "expected an uploaded scene"))?;
        let placements = &self.model(model)?.placements[source.index];
        let source_meshes = &scene.meshes[..placements.original_len(scene.meshes.len())];
        let locals: Vec<_> = source_meshes.iter().map(|mesh| mesh.renderer.model).collect();
        let meshes = source_meshes
            .iter()
            .zip(world_transforms(transform, &locals)?)
            .map(|(mesh, world)| mesh.instantiate(&self.engine, world))
            .collect::<VulkanResult<Vec<_>>>()?;
        let groups = scene
            .lod_groups
            .iter()
            .filter(|group| group.levels[0].instances[0] < source_meshes.len())
            .cloned()
            .collect();
        self.append_placement(destination, transform, locals, meshes, groups)
    }

    /// Place one mesh from an uploaded package, including packages with no scenes.
    pub fn place_mesh(&mut self, destination: SceneId, source: ModelId, mesh: MeshId, transform: Affine3A) -> VulkanResult<PlacementId> {
        self.scene(destination)?;
        if !transform.is_finite() {
            return Err(VkError::invalid_argument(
                "SceneRenderer::place_mesh",
                "transform",
                "must be finite",
            ));
        }
        let asset = self.model(source)?.assets.meshes.get(mesh.0).ok_or(VkError::invalid_argument(
            "SceneRenderer::place_mesh",
            "mesh",
            "unknown mesh index",
        ))?;
        let name = asset.name.clone().unwrap_or_else(|| format!("Mesh {}", mesh.0));
        let instance = SceneMesh::new(&self.engine, Arc::clone(asset), transform, name, true)?;
        self.append_placement(destination, transform, vec![Affine3A::IDENTITY], vec![instance], Vec::new())
    }

    /// Move the whole placement relative to the transforms saved when it was created.
    pub fn set_placement_transform(&mut self, placement: PlacementId, transform: Affine3A) -> VulkanResult<()> {
        let (scene, placements, opaque) = self.scene_with_placements_mut(placement.scene)?;
        nodes::update(scene, placements, opaque, placement.id, nodes::Edit::Root(transform))
    }

    /// Recursively remove the placement and attached instances. Source assets remain available.
    pub fn remove_placement(&mut self, placement: PlacementId) -> VulkanResult<()> {
        let (scene, placements, opaque) = self.scene_with_placements_mut(placement.scene)?;
        let mut ids = vec![placement.id];
        let mut i = 0;
        while i < ids.len() {
            ids.extend_from_slice(&placements.get(ids[i])?.children);
            i += 1;
        }
        for id in ids.into_iter().rev() {
            if let Some(prefab) = &placements.get(id)?.prefab {
                scene.cameras.drain(prefab.cameras());
                scene.lights.drain(prefab.lights());
            }
            let range = placements.remove(id)?;
            detail::remove_groups(&mut scene.lod_groups, range.clone());
            // Instance renderers wait for GPU work using their command buffers before dropping.
            drop(scene.meshes.drain(range));
        }
        *opaque = None;
        Ok(())
    }

    fn append_placement(
        &mut self, destination: SceneId, transform: Affine3A, local_transforms: Vec<Affine3A>, meshes: Vec<SceneMesh>,
        mut groups: Vec<crate::model::LodGroup>,
    ) -> VulkanResult<PlacementId> {
        let (scene, placements, opaque) = self.scene_with_placements_mut(destination)?;
        if local_transforms.is_empty() {
            return Err(VkError::invalid_argument(
                "scene placement",
                "local_transforms",
                "placement needs at least one mesh instance",
            ));
        }
        let id = placements.append(scene.meshes.len(), local_transforms, transform, None)?;
        if meshes.iter().any(|mesh| !mesh.node_visible) {
            placements.get_mut(id)?.source_visibility = Some(meshes.iter().map(|mesh| mesh.node_visible).collect());
        }
        detail::offset_groups(&mut groups, scene.meshes.len());
        scene.lod_groups.extend(groups);
        scene.meshes.extend(meshes);
        *opaque = None;
        Ok(PlacementId { scene: destination, id })
    }

    /// Use the first camera in the scene when available, with a default view otherwise.
    pub fn initial_camera(&self, scene: SceneId) -> VulkanResult<Camera> {
        let scene = self.scene(scene)?;
        Ok(scene.cameras.first().copied().unwrap_or_else(|| {
            let mut camera = Camera {
                position: [0.0, 1.0, 2.0].into(),
                ..Default::default()
            };
            camera.look_at([0.0; 3].into());
            camera
        }))
    }

    pub fn scene_meshes_mut(&mut self, scene: SceneId) -> VulkanResult<impl ExactSizeIterator<Item = SceneMeshMut<'_>>> {
        let (scene, _, opaque) = self.scene_with_placements_mut(scene)?;
        // This API exposes mutable fields directly, so compare instance data the next time the scene renders.
        if let Some(opaque) = opaque {
            opaque.check_instances = true;
        }
        Ok(scene.meshes.iter_mut().map(|mesh| SceneMeshMut {
            name: &mesh.name,
            visible: &mut mesh.enabled,
            transform: &mut mesh.renderer.model,
        }))
    }

    fn scene_with_placements_mut(&mut self, scene: SceneId) -> VulkanResult<(&mut Scene, &mut Placements, &mut Option<mesh::OpaqueScene>)> {
        self.scene(scene)?;
        let Some(id) = scene.model else {
            let world = self.worlds.get_mut(&scene.index).unwrap();
            return Ok((&mut world.scene, &mut world.placements, &mut world.opaque));
        };
        let model = self.models.get_mut(&id.index).unwrap();
        Ok((
            &mut model.rendered.scenes[scene.index],
            &mut model.placements[scene.index],
            &mut model.opaque_scenes[scene.index],
        ))
    }

    fn model(&self, model: ModelId) -> VulkanResult<&RegisteredModel> {
        if model.renderer != self.id {
            return Err(VkError::invalid_argument(
                "SceneRenderer::model",
                "model",
                "belongs to another renderer",
            ));
        }
        self.models
            .get(&model.index)
            .ok_or(VkError::invalid_argument("SceneRenderer::model", "model", "unknown model index"))
    }

    pub fn load_environment(&mut self, path: impl AsRef<Path>, options: EnvironmentOptions) -> VulkanResult<EnvironmentId> {
        self.create_environment_from_data(EnvironmentData::from_file(path)?, options)
    }

    /// Get the selected diffuse irradiance mode.
    pub fn diffuse_irradiance(&self) -> DiffuseIrradiance {
        self.diffuse_irradiance
    }

    /// Select the diffuse representation for subsequent bakes and environments with comparison variants.
    /// Environments baked with a single mode retain their original representation.
    pub fn set_diffuse_irradiance(&mut self, mode: DiffuseIrradiance) {
        self.diffuse_irradiance = mode;
    }

    /// Bake all diffuse representations when creating an environment to allow switching at runtime.
    pub fn set_bake_diffuse_irradiance_variants(&mut self, enabled: bool) {
        self.bake_diffuse_irradiance_variants = enabled;
    }

    /// Upload a decoded environment file and bake its lighting maps.
    pub fn create_environment_from_data(&mut self, data: EnvironmentData, options: EnvironmentOptions) -> VulkanResult<EnvironmentId> {
        match data.upload(self.device(), options.max_size, None)? {
            UploadedEnvironment::Panorama(texture, projection) => self.bake_panorama(&texture, projection, options),
            UploadedEnvironment::Cubemap(texture) => self.create_environment_from_cubemap(texture),
        }
    }

    /// Bake lighting and skybox maps from a decoded, linear equirectangular image.
    pub fn create_environment(&mut self, image: &image::DynamicImage, options: EnvironmentOptions) -> VulkanResult<EnvironmentId> {
        let panorama = Texture::from_dynamicimage(self.engine.device(), image, false, false, None)?;
        self.bake_panorama(&panorama, PanoramaProjection::Legacy, options)
    }

    fn bake_panorama(
        &mut self, panorama: &Texture, projection: PanoramaProjection, options: EnvironmentOptions,
    ) -> VulkanResult<EnvironmentId> {
        let plan = self.environment_bake()?;
        let commands = self.device().begin_one_time_commands()?;
        let mut batch = unsafe { crate::baker::BakeBatch::new(commands.buffer(), false) };
        let skybox = plan
            .baker
            .record_panorama(&mut batch, panorama, projection, true, options.max_size)?;
        let (environment, lut) = plan.record_lighting(&mut batch, skybox, Some((panorama, projection)))?;
        commands.submit_and_wait()?;
        Ok(self.register_environment(environment, lut))
    }

    /// Generate an HDR sky cubemap and bake its lighting maps.
    pub fn create_procedural_environment(&mut self, face_size: u32, sky: ProceduralSky) -> VulkanResult<EnvironmentId> {
        let cubemap = Baker::generate_sky_cubemap(&self.engine, face_size, sky)?;
        self.create_environment_from_cubemap(cubemap)
    }

    /// Create a uniform environment from an sRGB color and bake its lighting maps.
    pub fn create_uniform_environment(&mut self, srgb: [u8; 3]) -> VulkanResult<EnvironmentId> {
        let [r, g, b] = srgb;
        let texel = [r, g, b, 255];
        let cubemap = self.engine.create_cubemap(1, 1, CubeData::from_array([&texel; 6]))?;
        self.create_environment_from_cubemap(cubemap)
    }

    /// Use an uploaded cubemap as the skybox and bake its lighting maps.
    ///
    /// The cubemap must belong to this renderer's device and be in a shader-readable
    /// layout with a filterable color format. The renderer takes ownership of the texture
    /// and uses its existing dimensions and mip levels. Supply a mip chain for best
    /// specular prefiltering results.
    pub fn create_environment_from_cubemap(&mut self, cubemap: Texture) -> VulkanResult<EnvironmentId> {
        cubemap.validate_linear_sampled(
            self.device(),
            vk::ImageViewType::CUBE,
            "SceneRenderer::create_environment_from_cubemap",
            "cubemap",
        )?;
        let plan = self.environment_bake()?;
        let commands = self.device().begin_one_time_commands()?;
        let mut batch = unsafe { crate::baker::BakeBatch::new(commands.buffer(), false) };
        let (environment, lut) = plan.record_lighting(&mut batch, cubemap, None)?;
        commands.submit_and_wait()?;
        Ok(self.register_environment(environment, lut))
    }

    fn register_environment(&mut self, environment: Environment, lut: Option<Texture>) -> EnvironmentId {
        if self.brdf_lut.is_none() {
            self.brdf_lut = lut;
        }
        let id = EnvironmentId {
            renderer: self.id,
            index: self.next_asset_index,
        };
        self.next_asset_index += 1;
        self.environments.insert(id.index, environment);
        id
    }

    /// Remove the environment immediately and retain its textures through the last submitted frame.
    pub fn unload_environment(&mut self, id: EnvironmentId) -> VulkanResult<()> {
        Self::environment(self.id, &self.environments, id)?;
        let old = self.environments.remove(&id.index).unwrap();
        if let Some(point) = self.engine.last_frame_completion() {
            self.retiring_environments.retain_until(point, old);
        }
        self.retiring_environments.collect()?;
        Ok(())
    }

    fn environment(renderer: u64, environments: &HashMap<usize, Environment>, id: EnvironmentId) -> VulkanResult<&Environment> {
        if id.renderer != renderer {
            return Err(VkError::invalid_argument(
                "SceneRenderer::environment",
                "environment",
                "belongs to another renderer",
            ));
        }
        environments.get(&id.index).ok_or(VkError::invalid_argument(
            "SceneRenderer::environment",
            "environment",
            "unknown environment index",
        ))
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.engine.resize(width, height);
    }

    pub fn is_window_hidden(&self) -> bool {
        self.engine.is_window_hidden()
    }

    pub fn settings(&self) -> RenderSettings {
        self.settings
    }

    /// Queue settings for the next drawable frame.
    pub fn set_settings(&mut self, settings: RenderSettings) -> VulkanResult<()> {
        let tone_mapping = settings.tone_mapping()?;
        let samples = self.engine.validate_msaa_samples(settings.msaa_samples)?;
        if settings.hdr_compositing == Some(false) {
            self.hdr_compositor = None;
        } else if let Some(compositor) = &self.hdr_compositor {
            validate_hdr_samples(compositor, samples, "SceneRenderer::set_settings")?;
        } else if settings.hdr_compositing != self.settings.hdr_compositing || settings.msaa_samples != self.settings.msaa_samples {
            self.hdr_compositor = create_hdr_compositor(&self.engine, samples, settings.hdr_compositing)?;
        }
        self.engine.tone_mapping = tone_mapping;
        if settings.front_to_back != self.settings.front_to_back {
            for world in self.worlds.values_mut() {
                world.opaque = None;
                if !settings.front_to_back {
                    for mesh in &world.scene.meshes {
                        mesh.mesh.clear_samples();
                    }
                }
            }
            for model in self.models.values_mut() {
                model.opaque_scenes.fill_with(|| None);
                if !settings.front_to_back {
                    for mesh in &model.assets.meshes {
                        mesh.clear_samples();
                    }
                    // A live placement can outlast its source model.
                    for scene in &model.rendered.scenes {
                        for mesh in &scene.meshes {
                            mesh.mesh.clear_samples();
                        }
                    }
                }
            }
            if !settings.front_to_back {
                self.opaque_renderer.disable_sorting();
            }
        }
        self.settings = settings;
        Ok(())
    }

    /// Enable HDR compositing or switch to direct-to-swapchain rendering.
    /// Enabling explicitly returns an error when the device lacks the required format or sample count.
    pub fn set_hdr_compositing(&mut self, enabled: bool) -> VulkanResult<()> {
        self.set_settings(RenderSettings {
            hdr_compositing: Some(enabled),
            ..self.settings
        })
    }

    pub fn hdr_compositing_enabled(&self) -> bool {
        self.hdr_compositor.is_some()
    }

    /// Whether the current swapchain is using extended-linear HDR presentation.
    pub fn hdr_display_output_enabled(&self) -> bool {
        self.engine.swapchain.hdr_output_enabled()
    }

    pub fn supported_msaa_samples(&self) -> impl Iterator<Item = u32> + use<> {
        let device_samples = self.engine.device().dev_info().msaa_support;
        let mask = self
            .hdr_compositor
            .as_ref()
            .map_or(device_samples, |compositor| device_samples & compositor.supported_samples)
            .as_raw();
        (0..=6).map(|i| 1 << i).filter(move |samples| samples & mask != 0)
    }

    /// Enable progressive diffuse probes. Disabling releases the cached captures.
    pub fn set_probes_enabled(&mut self, enabled: bool) {
        self.probes_enabled = enabled;
        if !enabled {
            self.probes = None;
        }
    }

    pub fn probes_enabled(&self) -> bool {
        self.probes_enabled
    }

    pub fn probe_status(&self) -> Option<String> {
        self.probes.as_ref().map(probes::ProbeBake::status)
    }

    pub fn stats(&self) -> FrameStats {
        FrameStats {
            frame_count: self.engine.get_current_frame(),
            timestamp: self.engine.get_frame_timestamp(),
            frame_time: self.engine.get_frame_time(),
            cpu_time: self.engine.get_cpu_time(),
            gpu_time: self.engine.get_gpu_time(),
        }
    }

    pub fn cached_mesh_pipeline_count(&self) -> usize {
        self.engine.cached_mesh_pipeline_count()
    }

    /// Return the culling counts for the latest completed sample of the currently presented scene.
    ///
    /// GPU visibility can take several submitted frames to become available.
    pub fn primitive_visibility(&self, scene: SceneId) -> Option<PrimitiveVisibility> {
        if self.last_presented_scene? != scene {
            return None;
        }
        self.completed_visibility
            .lock()
            .unwrap()
            .as_ref()
            .filter(|completed| completed.scene == scene)
            .map(|completed| completed.counts)
    }

    /// Return the latest completed transmission outcome, which can lag presentation by several frames.
    pub fn transmission_passes(&self, scene: SceneId) -> Option<TransmissionPasses> {
        self.primitive_visibility(scene).map(|sample| sample.transmission)
    }

    pub fn memory_info(&self) -> String {
        self.engine.device().get_memory_info()
    }

    /// The device used to create resources for this renderer, including overlays.
    pub fn device(&self) -> &Arc<VulkanDevice> {
        self.engine.device()
    }

    /// Completion of the last submitted frame, independent of presentation.
    pub fn last_frame_completion(&self) -> Option<&crate::GpuCompletion> {
        self.engine.last_frame_completion()
    }

    /// Add a GPU dependency to the next submitted frame.
    pub fn wait_before_frame(&mut self, dependency: crate::GpuDependency) -> VulkanResult<()> {
        self.engine.wait_before_frame(dependency)
    }

    pub fn render(&mut self, frame: Frame<'_>) -> VulkanResult<FrameOutcome> {
        self.render_with_compute(frame, [])
    }

    /// Access the compute recorder for passes submitted with [`Self::render_with_compute`].
    pub fn compute_context(&self) -> ComputeContext<'_> {
        self.engine.compute_context()
    }

    /// Runs one-shot compute passes in order before rendering the scene in the same submission.
    /// A frame skipped before submission drops its unsubmitted passes.
    pub fn render_with_compute(
        &mut self, frame: Frame<'_>, compute_passes: impl IntoIterator<Item = ComputePayload>,
    ) -> VulkanResult<FrameOutcome> {
        #[cfg(feature = "gltf")]
        self.retiring_uploads.collect()?;
        self.retiring_environments.collect()?;
        self.scene(frame.scene)?;
        let environment = frame
            .environment
            .map(|id| Self::environment(self.id, &self.environments, id))
            .transpose()?
            .map(|env| (env, env.irradiance(self.diffuse_irradiance)));
        let (clear_color, skybox_view) = match frame.background {
            Background::Clear(color) => (Some(color), None),
            Background::Skybox(view) => {
                let (env, irradiance) = environment.ok_or(VkError::invalid_argument(
                    "SceneRenderer::render_with_compute",
                    "frame.environment",
                    "a skybox requires an environment",
                ))?;
                let view = match view {
                    SkyboxView::Environment { lod } => (&env.skybox, lod, None),
                    SkyboxView::Irradiance => match irradiance {
                        DiffuseEnvironment::Cubemap(texture) => (texture, 0.0, None),
                        DiffuseEnvironment::Sh(texture) => (&self.black_cubemap, 0.0, Some(texture)),
                    },
                    SkyboxView::Prefiltered { lod } => (&env.prefiltered, lod, None),
                };
                (None, Some(view))
            }
        };
        let samples = vk::SampleCountFlags::from_raw(self.settings.msaa_samples);
        self.engine
            .request_hdr_output(self.settings.hdr_display_output && self.hdr_compositor.is_some())?;
        if !self.engine.prepare_frame_with_settings(samples, self.settings.vsync)? {
            return Ok(FrameOutcome::Skipped);
        }

        let engine = &mut self.engine;
        let mut composite = self
            .hdr_compositor
            .as_mut()
            .map(|compositor| compositor.record(engine, self.settings.hdr_headroom))
            .transpose()?;
        let swapchain_target = GraphicsPipelineTarget::from_engine(engine);
        let scene_target = composite.as_ref().map_or(swapchain_target, |frame| frame.scene.target);
        let overlay_target = if composite.is_some() {
            presentation_target(engine)
        } else {
            swapchain_target
        };
        let skybox = if let Some((cubemap, lod, sh)) = skybox_view {
            if self.skybox.is_none() {
                self.skybox = Some(SkyboxRenderer::new_for_target(engine, scene_target)?);
            }
            let skybox = self.skybox.as_mut().unwrap();
            skybox.lod = lod;
            Some((skybox, cubemap, sh))
        } else {
            None
        };

        engine.camera = *frame.camera;
        engine.lights.clear();
        engine
            .lights
            .extend_from_slice(&frame.lights[..frame.lights.len().min(crate::MAX_LIGHTS)]);
        engine.update();
        let engine = &*engine;

        let mut lighting = environment.map_or(
            MeshLighting {
                irradiance: &self.black_cubemap,
                prefiltered: &self.black_cubemap,
                brdf: &self.neutral_brdf,
                sh: None,
            },
            |(env, irradiance)| {
                let (irradiance, sh) = match irradiance {
                    DiffuseEnvironment::Cubemap(texture) => (texture, None),
                    DiffuseEnvironment::Sh(sh) => (&self.black_cubemap, Some(sh)),
                };
                MeshLighting {
                    irradiance,
                    prefiltered: &env.prefiltered,
                    brdf: self.brdf_lut.as_ref().unwrap(),
                    sh,
                }
            },
        );
        let (scene, opaque) = match frame.scene.model {
            Some(id) => {
                let model = self.models.get_mut(&id.index).unwrap();
                (
                    &mut model.rendered.scenes[frame.scene.index],
                    &mut model.opaque_scenes[frame.scene.index],
                )
            }
            None => {
                let world = self.worlds.get_mut(&frame.scene.index).unwrap();
                (&mut world.scene, &mut world.opaque)
            }
        };
        if opaque.is_none() {
            *opaque = Some(mesh::OpaqueScene::new(engine, &scene.meshes, self.settings.front_to_back)?);
        }
        let opaque = opaque.as_mut().unwrap();
        opaque.refresh(engine, &scene.meshes)?;
        if !scene.lod_groups.is_empty() {
            let changed = scene.select_lods(engine.view_proj);
            opaque.select_lods(engine, scene, changed)?;
        }
        let mut capture = None;
        let mut projection = None;
        if self.probes_enabled
            && let (Some(id), Some((env, _))) = (frame.environment, environment)
        {
            if self.probes.as_ref().is_none_or(|bake| !bake.matches(opaque)) {
                self.probes = probes::ProbeBake::new(engine, scene, opaque, id)?;
            }
            if let Some(bake) = &mut self.probes {
                (capture, projection) = bake.record(engine, scene, opaque, lighting, id, &env.skybox)?;
                if let Some(volume) = bake.lighting() {
                    lighting.sh = Some(volume);
                }
            }
        }
        let meshes = &mut scene.meshes;

        self.mesh_visibility.clear();
        let mut skybox_draw = None;
        let overlay_draw: Option<VulkanResult<DrawPayload>> = self.pool.scoped(|scope| {
            if let Some((skybox, cubemap, sh)) = skybox {
                let result = &mut skybox_draw;
                scope.execute(move || *result = Some(skybox.render_for_target(engine, scene_target, cubemap, sh)));
            }
            for &index in &opaque.blended_meshes {
                let mesh = &mut meshes[index];
                let visible = mesh.is_visible()
                    && mesh.lod_visible
                    && match mesh.cull_blended(engine) {
                        Ok(()) => mesh.visible_blended_count() != 0,
                        Err(error) => {
                            tracing::warn!(%error, "Skipping draw commands");
                            false
                        }
                    };
                self.mesh_visibility.push(visible);
            }
            frame
                .overlay
                .and_then(|overlay| overlay.record(&engine.draw_context(overlay_target)).transpose())
        });

        let prepared_indices = opaque
            .blended_meshes
            .iter()
            .zip(&self.mesh_visibility)
            .filter_map(|(&index, &ready)| ready.then_some(index));
        let trace_performance = tracing::enabled!(target: FRAME_PERFORMANCE_TARGET, tracing::Level::TRACE);
        let prepare_start = trace_performance.then(Instant::now);
        self.opaque_renderer
            .prepare_blended(engine, scene_target, meshes, prepared_indices.clone())?;
        let transparent_prepare_time = prepare_start.map(|start| start.elapsed());
        let prepared = prepared_indices.map(|index| &meshes[index]);
        let mut visibility = PrimitiveVisibility {
            total: opaque.total_primitives,
            visible: prepared.clone().map(SceneMesh::visible_blended_count).sum(),
            triangles: prepared.clone().map(SceneMesh::visible_blended_triangles).sum(),
            ..Default::default()
        };
        let gpu_opaque = self.opaque_renderer.render(engine, scene_target, meshes, opaque, lighting)?;
        let opaque_command_buffers = usize::from(gpu_opaque.is_some());
        let (opaque_indirect_counts, opaque_pipeline_binds) = gpu_opaque
            .as_ref()
            .map_or(((0, 0, 0), 0), |opaque| (opaque.counts, opaque.pipeline_bind_count));
        visibility.opaque_batches = opaque_indirect_counts.1;
        visibility.opaque_pipeline_binds = opaque_pipeline_binds;
        let frame_number = engine.get_current_frame();
        let has_visible_transmission = prepared.clone().any(SceneMesh::has_visible_transmission);
        let snapshot = match &mut self.hdr_compositor {
            Some(compositor) if has_visible_transmission => {
                Some(compositor.snapshot(engine, prepared.clone().any(SceneMesh::has_visible_non_transmissive_blends))?)
            }
            _ => None,
        };
        let record_start = trace_performance.then(Instant::now);
        let blended = self
            .blend_renderer
            .render_for_target(engine, scene_target, prepared, lighting, snapshot.as_ref());
        let transparent_record_time = record_start.map(|start| start.elapsed());
        let mut overlay_draw = overlay_draw;
        let log_draw = |result| match result {
            Ok(draw) => Some(draw),
            Err(err) => {
                tracing::warn!(error = %err, "Skipping draw commands");
                None
            }
        };
        let mut blended = blended.unwrap_or_else(|err| {
            tracing::warn!(error = %err, "Skipping blended draw commands");
            mesh::BlendPasses::default()
        });
        let fallback = snapshot.is_none() && has_visible_transmission && blended.scene.is_some();
        if let Some(frame) = &mut composite {
            frame.draws.extend(overlay_draw.take().and_then(log_draw));
            frame.transmission = blended.transmission.take();
        }
        visibility.transmission = match composite.as_ref().and_then(|frame| frame.transmission.as_ref()) {
            Some(pass) => TransmissionPasses::Snapshot {
                msaa_resolve: scene_target.samples() != vk::SampleCountFlags::TYPE_1,
                blend_redraw: pass.snapshot_blends.is_some(),
                mip_levels: pass.snapshot.mip_levels(),
            },
            None if fallback => TransmissionPasses::AlphaFallback,
            None => TransmissionPasses::Inactive,
        };
        let scene_blend_counts = blended.scene_counts;
        let snapshot_blend_counts = blended.snapshot_counts;
        if let Some(counts) = scene_blend_counts {
            visibility.transparent_draws = counts.draws;
            visibility.transparent_batches = counts.batches;
            visibility.transparent_singletons = counts.singletons;
            visibility.transparent_pipeline_binds = counts.pipeline_binds;
        }
        if let Some(counts) = snapshot_blend_counts {
            visibility.snapshot_blend_draws = counts.draws;
            visibility.snapshot_blend_batches = counts.batches;
            visibility.snapshot_blend_singletons = counts.singletons;
            visibility.snapshot_blend_pipeline_binds = counts.pipeline_binds;
        }
        // Publish both results together, including frames with glass but no opaque geometry.
        let (mut opaque_draw, opaque_compute, opaque_readback) = match gpu_opaque {
            Some(opaque) => (Some(opaque.draw), Some(opaque.compute), Some(opaque.visibility)),
            None => (None, None, None),
        };
        let (mut detection, transmission_readback) = blended.detection.unzip();
        let presented = opaque_draw.as_mut().or(detection.as_mut()).map(|draw| {
            let completed = self.completed_visibility.clone();
            let scene = frame.scene;
            let presented = Arc::new(AtomicBool::new(false));
            let was_presented = presented.clone();
            draw.on_complete(move |_| {
                if !was_presented.load(Ordering::Relaxed) {
                    return;
                }
                if let Some(readback) = opaque_readback {
                    match readback.read() {
                        Ok((visible, triangles, cull_time)) => {
                            visibility.visible += visible;
                            visibility.triangles += triangles;
                            visibility.cull_time = cull_time;
                        }
                        Err(error) => {
                            tracing::warn!(%error, "Reading opaque visibility failed");
                            return;
                        }
                    }
                }
                if let Some(buffer) = transmission_readback {
                    // SAFETY: The patch shader wrote word zero of this coherent upload.
                    // Its host barrier and the frame timeline wait precede this callback.
                    match unsafe { buffer.read_first_word() } {
                        Ok(0) => visibility.transmission = TransmissionPasses::Culled,
                        Ok(_) => {}
                        Err(error) => {
                            tracing::warn!(%error, "Reading transmission visibility failed");
                            return;
                        }
                    }
                }
                let mut completed = completed.lock().unwrap();
                if completed.as_ref().is_none_or(|previous| previous.frame < frame_number) {
                    *completed = Some(CompletedVisibility {
                        scene,
                        frame: frame_number,
                        counts: visibility,
                    });
                }
            });
            presented
        });
        let draws = opaque_draw
            .into_iter()
            .chain(skybox_draw.and_then(log_draw))
            // Test transmission against completed opaque depth in the same rendering scope.
            .chain(detection)
            .chain(blended.scene)
            .chain(overlay_draw.and_then(log_draw));
        let baking = capture.is_some() || projection.is_some();
        let compute_passes = compute_passes.into_iter().chain(projection).chain(opaque_compute);
        let presented_frame = self
            .engine
            .submit_frame_passes(compute_passes, draws, clear_color, composite, capture)?;
        // An out-of-date present can still have submitted the bake. Acquisition skips cannot.
        if baking && self.engine.get_current_frame() != frame_number {
            self.probes.as_mut().unwrap().submitted();
        }
        match presented_frame {
            true => {
                if let Some(presented) = presented {
                    presented.store(true, Ordering::Relaxed);
                } else {
                    *self.completed_visibility.lock().unwrap() = Some(CompletedVisibility {
                        scene: frame.scene,
                        frame: frame_number,
                        counts: visibility,
                    });
                }
                self.last_presented_scene = Some(frame.scene);
                self.log_frame_performance(
                    frame.scene,
                    opaque_indirect_counts,
                    opaque_command_buffers,
                    opaque_pipeline_binds,
                    scene_blend_counts,
                    snapshot_blend_counts,
                    transparent_prepare_time,
                    transparent_record_time,
                );
                Ok(FrameOutcome::Presented)
            }
            false => Ok(FrameOutcome::Skipped),
        }
    }

    fn log_frame_performance(
        &mut self, scene: SceneId, (indirect_draws, indirect_batches, singleton_batches): (usize, usize, usize),
        opaque_command_buffers: usize, opaque_pipeline_binds: usize, scene_blend_counts: Option<mesh::BlendCounts>,
        snapshot_blend_counts: Option<mesh::BlendCounts>, transparent_prepare_time: Option<Duration>,
        transparent_record_time: Option<Duration>,
    ) {
        if !tracing::enabled!(target: FRAME_PERFORMANCE_TARGET, tracing::Level::TRACE) {
            self.frame_performance_window = None;
            return;
        }

        let now = Instant::now();
        let Some(window) = self.frame_performance_window.as_mut() else {
            self.frame_performance_window = Some(FramePerformanceWindow {
                started: now,
                presented_frames: 0,
            });
            return;
        };
        window.presented_frames += 1;
        let elapsed = now.duration_since(window.started);
        if elapsed < FRAME_PERFORMANCE_INTERVAL {
            return;
        }

        let fps = (window.presented_frames as f64 / elapsed.as_secs_f64() * 10.0).round() / 10.0;
        *window = FramePerformanceWindow {
            started: now,
            presented_frames: 0,
        };
        let gpu_time = self.engine.gpu_time_sample();
        let completed = self.completed_visibility.lock().unwrap();
        let visibility = completed.as_ref().filter(|sample| sample.scene == scene);
        tracing::trace!(
            target: FRAME_PERFORMANCE_TARGET,
            renderer_id = self.id,
            fps,
            cpu_time = ?self.engine.get_cpu_time(),
            gpu_time = gpu_time.map(tracing::field::debug),
            gpu_timing = gpu_time.is_none().then_some("unavailable"),
            gpu_cull_time = visibility.and_then(|sample| sample.counts.cull_time).map(tracing::field::debug),
            submitted_triangles = visibility.map(|sample| sample.counts.triangles),
            visible_primitives = visibility.map(|sample| sample.counts.visible),
            total_primitives = visibility.map(|sample| sample.counts.total),
            indirect_draws,
            indirect_batches,
            singleton_batches,
            opaque_command_buffers,
            opaque_pipeline_binds,
            transparent_prepare_time = transparent_prepare_time.map(tracing::field::debug),
            transparent_record_time = transparent_record_time.map(tracing::field::debug),
            transparent_draws = scene_blend_counts.map(|counts| counts.draws),
            transparent_batches = scene_blend_counts.map(|counts| counts.batches),
            transparent_singletons = scene_blend_counts.map(|counts| counts.singletons),
            transparent_pipeline_binds = scene_blend_counts.map(|counts| counts.pipeline_binds),
            snapshot_blend_draws = snapshot_blend_counts.map(|counts| counts.draws),
            snapshot_blend_batches = snapshot_blend_counts.map(|counts| counts.batches),
            snapshot_blend_singletons = snapshot_blend_counts.map(|counts| counts.singletons),
            snapshot_blend_pipeline_binds = snapshot_blend_counts.map(|counts| counts.pipeline_binds),
            "Frame performance"
        );
    }
}

fn create_hdr_compositor(
    engine: &VulkanEngine, samples: vk::SampleCountFlags, requested: Option<bool>,
) -> VulkanResult<Option<HdrCompositor>> {
    if requested == Some(false) {
        return Ok(None);
    }
    let compositor = HdrCompositor::new_if_supported(engine, samples)?;
    if requested == Some(true) && compositor.is_none() {
        return Err(VkError::invalid_argument(
            "SceneRenderer",
            "hdr_compositing",
            "HDR compositing is unsupported at the current MSAA sample count",
        ));
    }
    Ok(compositor)
}

fn validate_hdr_samples(compositor: &HdrCompositor, samples: vk::SampleCountFlags, operation: &'static str) -> VulkanResult<()> {
    if !compositor.supported_samples.contains(samples) {
        return Err(VkError::invalid_argument(
            operation,
            "msaa_samples",
            "sample count is unsupported for HDR scene color",
        ));
    }
    Ok(())
}

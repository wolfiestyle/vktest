//! Scene rendering for uploaded models. The caller owns the window and event loop.

pub(crate) mod basis_texture;
mod frustum;
pub(crate) mod material;
mod mesh;
mod placement;
pub(crate) mod upload;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ash::vk;
use glam::Affine3A;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use crate::engine::{DEFAULT_MSAA_SAMPLES, DEFAULT_VSYNC};
use crate::model::{MeshId, ModelData};
use crate::{
    Baker, Camera, CubeData, DeviceSelection, DrawPayload, ImageData, LightData, SkyboxRenderer, Texture, VkError, VulkanEngine,
    VulkanResult, WindowSize,
};

pub use material::ModelResources;
pub(crate) use mesh::UploadedMesh;
pub use mesh::{BlendRenderer, Scene, SceneMesh, SceneModel};
use placement::{Placements, world_transforms};
use upload::ModelAssets;

static NEXT_RENDERER_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelId {
    renderer: u64,
    index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SceneId {
    model: ModelId,
    index: usize,
}

impl SceneId {
    pub fn index(self) -> usize {
        self.index
    }
}

/// A group of mesh instances placed into a scene after upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlacementId {
    scene: SceneId,
    id: u64,
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderSettings {
    pub msaa_samples: u32,
    pub vsync: bool,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            msaa_samples: DEFAULT_MSAA_SAMPLES,
            vsync: DEFAULT_VSYNC,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FrameStats {
    pub frame_count: u64,
    pub timestamp: Instant,
    pub frame_time: Duration,
    pub cpu_time: Duration,
    pub gpu_time: Duration,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PrimitiveVisibility {
    /// Primitives in enabled mesh instances that passed CPU frustum culling.
    pub visible: usize,
    /// All primitives in the scene, including those in disabled mesh instances.
    pub total: usize,
}

pub struct Frame<'a> {
    pub scene: SceneId,
    pub camera: &'a Camera,
    pub lights: &'a [LightData],
    pub environment: Option<EnvironmentId>,
    pub background: Background,
    #[cfg(feature = "egui")]
    pub overlay: Option<&'a mut EguiOverlay>,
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
    rendered: SceneModel,
    assets: ModelAssets,
    placements: Vec<Placements>,
}

struct Environment {
    skybox: Texture,
    irradiance: Texture,
    prefiltered: Texture,
}

/// Owns uploaded scenes, environments, and the standard scene passes. Keep the
/// window alive until after the renderer and any overlays have been dropped.
pub struct SceneRenderer {
    id: u64,
    models: Vec<RegisteredModel>,
    environments: Vec<Environment>,
    brdf_lut: Option<Texture>,
    black_cubemap: Texture,
    neutral_brdf: Texture,
    skybox: Option<(SkyboxRenderer, RenderTarget)>,
    blend_renderer: BlendRenderer,
    pool: yastl::Pool,
    mesh_draws: Vec<Option<VulkanResult<Option<DrawPayload>>>>,
    last_primitive_visibility: Option<(SceneId, PrimitiveVisibility)>,
    settings: RenderSettings,
    engine: VulkanEngine,
}

type RenderTarget = (vk::Format, vk::SampleCountFlags);

impl SceneRenderer {
    pub fn new<W>(window: &W, app_name: &str, device_selection: DeviceSelection) -> VulkanResult<Self>
    where
        W: HasDisplayHandle + HasWindowHandle + WindowSize,
    {
        Self::new_with_settings(window, app_name, device_selection, RenderSettings::default())
    }

    /// Apply render settings before creating the swapchain or any rendering pipelines.
    pub fn new_with_settings<W>(
        window: &W, app_name: &str, device_selection: DeviceSelection, settings: RenderSettings,
    ) -> VulkanResult<Self>
    where
        W: HasDisplayHandle + HasWindowHandle + WindowSize,
    {
        let engine = VulkanEngine::new_with_settings(window, app_name, device_selection, settings.msaa_samples, settings.vsync)?;
        let black_cubemap = engine.create_cubemap(1, 1, CubeData::from_array([&[0, 0, 0, 255]; 6]))?;
        let blend_renderer = BlendRenderer::new(&engine)?;
        // A BRDF value of (0, 1) keeps the shader's IBL math finite even for a
        // perfect conductor. The black cubemap makes the resulting IBL zero.
        let neutral_brdf = Texture::new(
            engine.device(),
            [1, 1].into(),
            vk::Format::R8G8B8A8_UNORM,
            ImageData::Single(&[0, 255, 0, 255]),
            engine.get_sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE.into())?,
            Default::default(),
        )?;
        let workers = std::thread::available_parallelism().map_or(1, |count| count.get().min(16));
        Ok(Self {
            id: NEXT_RENDERER_ID.fetch_add(1, Ordering::Relaxed),
            models: Vec::new(),
            environments: Vec::new(),
            brdf_lut: None,
            black_cubemap,
            neutral_brdf,
            skybox: None,
            blend_renderer,
            pool: yastl::Pool::new(workers),
            mesh_draws: Vec::new(),
            last_primitive_visibility: None,
            settings,
            engine,
        })
    }

    /// Validate and upload a native asset package and its scenes.
    pub fn upload_model(&mut self, data: &ModelData) -> VulkanResult<ModelId> {
        let (rendered, assets) = upload::upload_model(&self.engine, data)?;
        let placements = (0..rendered.scenes.len()).map(|_| Placements::default()).collect();
        Ok(self.register_model(RegisteredModel {
            rendered,
            assets,
            placements,
        }))
    }

    fn register_model(&mut self, model: RegisteredModel) -> ModelId {
        let id = ModelId {
            renderer: self.id,
            index: self.models.len(),
        };
        self.models.push(model);
        id
    }

    pub fn scenes(&self, model: ModelId) -> VulkanResult<&[Scene]> {
        Ok(&self.model(model)?.rendered.scenes)
    }

    pub fn default_scene(&self, model: ModelId) -> VulkanResult<SceneId> {
        self.scene_id(model, self.model(model)?.rendered.default_scene.unwrap_or(0))
    }

    pub fn scene_id(&self, model: ModelId, index: usize) -> VulkanResult<SceneId> {
        if index >= self.scenes(model)?.len() {
            return Err(VkError::InvalidArgument("unknown scene index"));
        }
        Ok(SceneId { model, index })
    }

    pub fn scene(&self, scene: SceneId) -> VulkanResult<&Scene> {
        self.scenes(scene.model)?
            .get(scene.index)
            .ok_or(VkError::InvalidArgument("unknown scene index"))
    }

    /// Place instances of the source scene's original meshes in the destination.
    /// The placement transform is applied to the source instances' current transforms.
    /// The destination keeps its cameras and lights, and existing live placements are excluded from the source.
    pub fn place_scene(&mut self, destination: SceneId, source: SceneId, transform: Affine3A) -> VulkanResult<PlacementId> {
        self.scene(destination)?;
        let scene = self.scene(source)?;
        let placements = &self.model(source.model)?.placements[source.index];
        let source_meshes = &scene.meshes[..placements.original_len(scene.meshes.len())];
        let locals: Vec<_> = source_meshes.iter().map(|mesh| mesh.renderer.model).collect();
        let meshes = source_meshes
            .iter()
            .zip(world_transforms(transform, &locals)?)
            .map(|(mesh, world)| mesh.instantiate(&self.engine, world))
            .collect::<VulkanResult<Vec<_>>>()?;
        self.append_placement(destination, locals, meshes)
    }

    /// Place one mesh from an uploaded package, including packages with no scenes.
    pub fn place_mesh(&mut self, destination: SceneId, source: ModelId, mesh: MeshId, transform: Affine3A) -> VulkanResult<PlacementId> {
        self.scene(destination)?;
        if !transform.is_finite() {
            return Err(VkError::InvalidArgument("non-finite placement transform"));
        }
        let asset = self
            .model(source)?
            .assets
            .meshes
            .get(mesh.0)
            .ok_or(VkError::InvalidArgument("unknown mesh index"))?;
        let name = asset.name.clone().unwrap_or_else(|| format!("Mesh {}", mesh.0));
        let instance = SceneMesh::new(&self.engine, Arc::clone(asset), transform, name, true)?;
        self.append_placement(destination, vec![Affine3A::IDENTITY], vec![instance])
    }

    /// Move the whole placement relative to the transforms saved when it was created.
    pub fn set_placement_transform(&mut self, placement: PlacementId, transform: Affine3A) -> VulkanResult<()> {
        let (scene, placements) = self.scene_with_placements_mut(placement.scene)?;
        let placement = placements.get(placement.id)?;
        let transforms = placement.transforms(transform)?;
        for (mesh, world) in scene.meshes[placement.range()].iter_mut().zip(transforms) {
            mesh.renderer.model = world;
        }
        Ok(())
    }

    /// Remove the placed instances. The source package remains available for future placements.
    pub fn remove_placement(&mut self, placement: PlacementId) -> VulkanResult<()> {
        let (scene, placements) = self.scene_with_placements_mut(placement.scene)?;
        let range = placements.remove(placement.id)?;
        // Instance renderers wait for GPU work using their command buffers before dropping.
        drop(scene.meshes.drain(range));
        Ok(())
    }

    fn append_placement(
        &mut self, destination: SceneId, local_transforms: Vec<Affine3A>, meshes: Vec<SceneMesh>,
    ) -> VulkanResult<PlacementId> {
        let (scene, placements) = self.scene_with_placements_mut(destination)?;
        let id = placements.append(scene.meshes.len(), local_transforms)?;
        scene.meshes.extend(meshes);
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
        let (scene, _) = self.scene_with_placements_mut(scene)?;
        Ok(scene.meshes.iter_mut().map(|mesh| SceneMeshMut {
            name: &mesh.name,
            visible: &mut mesh.enabled,
            transform: &mut mesh.renderer.model,
        }))
    }

    fn scene_with_placements_mut(&mut self, scene: SceneId) -> VulkanResult<(&mut Scene, &mut Placements)> {
        self.scene(scene)?;
        let model = &mut self.models[scene.model.index];
        Ok((&mut model.rendered.scenes[scene.index], &mut model.placements[scene.index]))
    }

    fn model(&self, model: ModelId) -> VulkanResult<&RegisteredModel> {
        if model.renderer != self.id {
            return Err(VkError::InvalidArgument("model belongs to another renderer"));
        }
        self.models.get(model.index).ok_or(VkError::InvalidArgument("unknown model index"))
    }

    pub fn load_environment(&mut self, path: impl AsRef<Path>, options: EnvironmentOptions) -> VulkanResult<EnvironmentId> {
        let path = path.as_ref();
        let image = image::open(path).map_err(|source| VkError::EnvironmentImage {
            path: path.to_owned(),
            source,
        })?;
        let panorama = Texture::from_dynamicimage(self.engine.device(), &image, false, false, Default::default())?;
        let baker = Baker::new(&self.engine)?;
        let skybox = baker.equirect_to_cubemap(&panorama, true, options.max_size)?;
        let irradiance = baker.generate_irradiance_map(&skybox)?;
        let prefiltered = baker.generate_prefilter_map(&skybox)?;
        if self.brdf_lut.is_none() {
            self.brdf_lut = Some(baker.generate_brdf_lut()?);
        }
        let id = EnvironmentId {
            renderer: self.id,
            index: self.environments.len(),
        };
        self.environments.push(Environment {
            skybox,
            irradiance,
            prefiltered,
        });
        Ok(id)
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
        self.engine.validate_msaa_samples(settings.msaa_samples)?;
        self.settings = settings;
        Ok(())
    }

    pub fn supported_msaa_samples(&self) -> impl Iterator<Item = u32> + use<> {
        let mask = self.engine.device().dev_info.msaa_support.as_raw();
        (0..=6).map(|i| 1 << i).filter(move |samples| samples & mask != 0)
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

    /// Return the culling counts if the last presented frame used this scene.
    pub fn primitive_visibility(&self, scene: SceneId) -> Option<PrimitiveVisibility> {
        self.last_primitive_visibility
            .filter(|&(last_scene, _)| last_scene == scene)
            .map(|(_, visibility)| visibility)
    }

    pub fn memory_info(&self) -> String {
        self.engine.device().get_memory_info()
    }

    #[cfg(feature = "egui")]
    pub fn create_egui_overlay(&self, window: &winit::window::Window) -> VulkanResult<EguiOverlay> {
        Ok(EguiOverlay {
            renderer: self.id,
            target: (self.engine.swapchain.format, self.engine.swapchain.samples),
            ui: crate::gui::UiRenderer::new(window, &self.engine)?,
        })
    }

    pub fn render(&mut self, frame: Frame<'_>) -> VulkanResult<FrameOutcome> {
        self.scene(frame.scene)?;
        let environment = match frame.environment {
            Some(id) if id.renderer != self.id => return Err(VkError::InvalidArgument("environment belongs to another renderer")),
            Some(id) => Some(&self.environments[id.index]),
            None => None,
        };
        let (clear_color, skybox_view) = match frame.background {
            Background::Clear(color) => (Some(color), None),
            Background::Skybox(view) => {
                let env = environment.ok_or(VkError::InvalidArgument("a skybox requires an environment"))?;
                let view = match view {
                    SkyboxView::Environment { lod } => (&env.skybox, lod),
                    SkyboxView::Irradiance => (&env.irradiance, 0.0),
                    SkyboxView::Prefiltered { lod } => (&env.prefiltered, lod),
                };
                (None, Some(view))
            }
        };
        #[cfg(feature = "egui")]
        if frame.overlay.as_ref().is_some_and(|overlay| overlay.renderer != self.id) {
            return Err(VkError::InvalidArgument("overlay belongs to another renderer"));
        }
        let samples = vk::SampleCountFlags::from_raw(self.settings.msaa_samples);
        if !self.engine.prepare_frame_with_settings(samples, self.settings.vsync)? {
            return Ok(FrameOutcome::Skipped);
        }

        let engine = &mut self.engine;
        let target = (engine.swapchain.format, engine.swapchain.samples);
        let skybox = if let Some((cubemap, lod)) = skybox_view {
            if self.skybox.is_none() {
                self.skybox = Some((SkyboxRenderer::new(engine)?, target));
            }
            let (skybox, pipeline_target) = self.skybox.as_mut().unwrap();
            if *pipeline_target != target {
                skybox.rebuild_pipeline(engine)?;
                *pipeline_target = target;
            }
            skybox.lod = lod;
            Some((skybox, cubemap))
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

        let (irradiance, prefiltered, brdf) = environment.map_or((&self.black_cubemap, &self.black_cubemap, &self.neutral_brdf), |env| {
            (&env.irradiance, &env.prefiltered, self.brdf_lut.as_ref().unwrap())
        });
        let meshes = &mut self.models[frame.scene.model.index].rendered.scenes[frame.scene.index].meshes;
        self.mesh_draws.resize_with(meshes.len(), || None);
        let mut skybox_draw = None;
        let overlay_draw: Option<VulkanResult<DrawPayload>> = self.pool.scoped(|scope| {
            for (mesh, result) in meshes.iter_mut().zip(&mut self.mesh_draws).filter(|(mesh, _)| mesh.enabled) {
                scope.execute(|| *result = Some(mesh.render_visible(engine, irradiance, prefiltered, brdf)));
            }
            if let Some((skybox, cubemap)) = skybox {
                let result = &mut skybox_draw;
                scope.execute(move || *result = Some(skybox.render(engine, cubemap)));
            }
            // egui-winit owns an AppKit event monitor on macOS.
            #[cfg(feature = "egui")]
            {
                frame.overlay.map(|overlay| overlay.draw(engine, target))
            }
            #[cfg(not(feature = "egui"))]
            None
        });

        let mut visibility = PrimitiveVisibility::default();
        for (mesh, draw) in meshes.iter().zip(&self.mesh_draws) {
            visibility.total += mesh.primitive_count();
            // Only scheduled meshes ran culling and refreshed their visible indices.
            if draw.is_some() {
                visibility.visible += mesh.visible_primitive_count();
            }
        }
        let prepared = meshes
            .iter()
            .zip(&self.mesh_draws)
            .filter_map(|(mesh, draw)| draw.as_ref().is_some_and(Result::is_ok).then_some(mesh));
        let blended = self.blend_renderer.render(engine, prepared, irradiance, prefiltered, brdf);
        let draws = self
            .mesh_draws
            .drain(..)
            .flatten()
            .filter_map(Result::transpose)
            .chain(skybox_draw)
            .chain(blended.transpose())
            .chain(overlay_draw)
            .filter_map(|result| match result {
                Ok(draw) => Some(draw),
                Err(err) => {
                    eprintln!("Skipping draw commands: {err}");
                    None
                }
            });
        match self.engine.submit_draw_commands_with_clear(draws, clear_color)? {
            true => {
                self.last_primitive_visibility = Some((frame.scene, visibility));
                Ok(FrameOutcome::Presented)
            }
            false => Ok(FrameOutcome::Skipped),
        }
    }
}

impl Drop for SceneRenderer {
    fn drop(&mut self) {
        // Scene textures and command buffers are referenced by submitted frames.
        unsafe { self.engine.device().device_wait_idle().unwrap() };
    }
}

/// An egui layer presented after the scene. Build widgets and forward window
/// events on the event-loop thread.
#[cfg(feature = "egui")]
pub struct EguiOverlay {
    renderer: u64,
    target: RenderTarget,
    ui: crate::gui::UiRenderer,
}

#[cfg(feature = "egui")]
impl EguiOverlay {
    pub fn event_input(&mut self, window: &winit::window::Window, event: &winit::event::WindowEvent) -> bool {
        self.ui.event_input(window, event).consumed
    }

    pub fn run(&mut self, window: &winit::window::Window, build: impl FnMut(&mut crate::gui::egui::Ui)) {
        self.ui.run(window, build);
        self.ui.event_output(window);
    }

    fn draw(&mut self, engine: &VulkanEngine, target: RenderTarget) -> VulkanResult<DrawPayload> {
        if self.target != target {
            self.ui.rebuild_pipeline(engine)?;
            self.target = target;
        }
        self.ui.draw(engine)
    }
}

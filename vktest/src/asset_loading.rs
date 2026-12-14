use async_executor::Executor;
use futures_channel::oneshot;
use futures_lite::future;
use glam::Vec3;
use std::collections::VecDeque;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, mpsc};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};
use vkengine::gltf::import::GltfImport;
use vkengine::gltf::{GltfImagePolicy, GltfTextureUpload, import_images_with_uploads};
use vkengine::model::ModelData;
use vkengine::scene::{EnvironmentData, EnvironmentId, EnvironmentOptions, ModelUploads, PendingEnvironment, SceneRenderer};
use vkengine::{VkError, VulkanResult};

// Count decoded models waiting for upload against the limit as well.
const MAX_STARTUP_MODEL_DECODES: usize = 2;
const TEXTURE_QUEUE_CAPACITY: usize = 32;
const UPLOAD_BUDGET: Duration = Duration::from_millis(4);

type DecodeTask = Pin<Box<dyn Future<Output = AssetResult>>>;
type AssetResult = Result<DecodedAsset, Box<dyn Error>>;

pub(crate) struct AssetLoads {
    executor: Arc<Executor<'static>>,
    shutdown: Option<oneshot::Sender<()>>,
    driver: Option<std::thread::JoinHandle<()>>,
    queue: VecDeque<AssetLoad>,
    baking: Option<(AssetRequest, BakeState)>,
    indicator: LoadingIndicator,
}

enum BakeState {
    Recording(async_executor::Task<VulkanResult<PendingEnvironment>>),
    Submitted(Box<PendingEnvironment>),
}

impl BakeState {
    fn poll(&mut self, renderer: &mut SceneRenderer) -> VulkanResult<Option<EnvironmentId>> {
        if let Self::Recording(task) = self {
            let mut cx = Context::from_waker(Waker::noop());
            match Pin::new(task).poll(&mut cx) {
                Poll::Pending => return Ok(None),
                Poll::Ready(result) => *self = Self::Submitted(Box::new(result?)),
            }
        }
        match self {
            Self::Submitted(pending) => renderer.poll_environment_bake(pending),
            Self::Recording(_) => unreachable!(),
        }
    }
}

struct AssetLoad {
    request: AssetRequest,
    decode: Option<DecodeTask>,
    textures: Option<TextureStream>,
}

struct TextureStream {
    requests: mpsc::Receiver<GltfTextureUpload>,
    complete: oneshot::Sender<VulkanResult<()>>,
}

pub(crate) struct AssetRequest {
    pub path: PathBuf,
    pub source: AssetSource,
    pub uploads: ModelUploads,
}

#[derive(Clone, Copy)]
pub(crate) enum AssetSource {
    PrimaryModel,
    Placement(Vec3),
    Skybox,
    Interactive,
}

impl AssetSource {
    pub(crate) fn is_startup(self) -> bool {
        !matches!(self, Self::Interactive)
    }
}

#[derive(Default, PartialEq, Eq)]
enum LoadingIndicator {
    #[default]
    Idle,
    Pending,
    Built,
    Presented,
}

pub(crate) enum ReadyAsset {
    Model(ModelData),
    Environment(EnvironmentId),
}

pub(crate) enum DecodedAsset {
    Model(ModelData),
    Environment(EnvironmentData),
}

impl Drop for AssetLoads {
    fn drop(&mut self) {
        // Stop scheduling continuations without waiting for outstanding file reads.
        self.queue.clear();
        self.shutdown.take();
        if let Some(driver) = self.driver.take() {
            let _ = driver.join();
        }
    }
}

impl AssetLoads {
    pub(crate) fn new() -> std::io::Result<Self> {
        let executor = Arc::new(Executor::new());
        let (shutdown, stop) = oneshot::channel();
        let runner = executor.clone();
        let driver = std::thread::Builder::new().name("asset coordinator".into()).spawn(move || {
            let _ = future::block_on(runner.run(stop));
        })?;
        Ok(Self {
            executor,
            shutdown: Some(shutdown),
            driver: Some(driver),
            queue: VecDeque::new(),
            baking: None,
            indicator: LoadingIndicator::Idle,
        })
    }

    pub(crate) fn enqueue(&mut self, path: PathBuf, source: AssetSource) {
        self.queue.push_back(AssetLoad {
            request: AssetRequest {
                path,
                source,
                uploads: ModelUploads::default(),
            },
            textures: None,
            decode: None,
        });
    }

    pub(crate) fn startup_pending(&self) -> bool {
        // Startup requests are queued before the event loop accepts interactive requests.
        self.queue.front().is_some_and(|load| load.request.source.is_startup())
            || self.baking.as_ref().is_some_and(|(request, _)| request.source.is_startup())
    }

    pub(crate) fn loading_path(&self) -> Option<&Path> {
        self.baking
            .as_ref()
            .map(|(request, _)| request.path.as_path())
            .or_else(|| self.queue.front().map(|load| load.request.path.as_path()))
    }

    pub(crate) fn indicator_built(&mut self) {
        if self.indicator == LoadingIndicator::Pending {
            self.indicator = LoadingIndicator::Built;
        }
    }

    pub(crate) fn frame_presented(&mut self) {
        if self.indicator == LoadingIndicator::Built {
            self.indicator = LoadingIndicator::Presented;
        }
    }

    /// Keep uploads on the render thread. Check the time between images so
    /// one large texture can exceed the budget without starving later frames.
    pub(crate) fn upload_ready(&mut self, renderer: &SceneRenderer) {
        if self.indicator != LoadingIndicator::Presented {
            return;
        }
        let started = Instant::now();
        for load in &mut self.queue {
            let Some(stream) = &load.textures else { continue };
            let mut drained = false;
            let mut requests = std::iter::from_fn(|| {
                if started.elapsed() >= UPLOAD_BUDGET {
                    return None;
                }
                match stream.requests.try_recv() {
                    Ok(texture) => Some(texture),
                    Err(mpsc::TryRecvError::Disconnected) => {
                        drained = true;
                        None
                    }
                    Err(mpsc::TryRecvError::Empty) => None,
                }
            });
            let uploads = &mut load.request.uploads;
            let result = renderer.upload_gltf_batch(uploads, &mut requests).map(|()| drained);
            if !matches!(result, Ok(false)) {
                let stream = load.textures.take().unwrap();
                let _ = stream.complete.send(result.map(|_| ()));
            }
            if started.elapsed() >= UPLOAD_BUDGET {
                break;
            }
        }
    }

    /// Poll GPU work from the event loop. Startup model integration can
    /// proceed while the skybox bakes. Interactive requests retain FIFO order.
    pub(crate) fn poll_ready(
        &mut self, renderer: &mut SceneRenderer, options: EnvironmentOptions, image_policy: GltfImagePolicy, show_indicator: bool,
    ) -> Option<(AssetRequest, Result<ReadyAsset, Box<dyn Error>>)> {
        if let Some((request, mut bake)) = self.baking.take() {
            match bake.poll(renderer) {
                Ok(Some(id)) => return Some((request, Ok(ReadyAsset::Environment(id)))),
                Err(e) => return Some((request, Err(e.into()))),
                Ok(None) => {
                    self.baking = Some((request, bake));
                    if !self
                        .queue
                        .front()
                        .is_some_and(|load| matches!(load.request.source, AssetSource::PrimaryModel | AssetSource::Placement(_)))
                    {
                        return None;
                    }
                }
            }
        }
        let (request, result) = self.poll(image_policy, show_indicator)?;
        let ready = match result {
            Ok(DecodedAsset::Model(model)) => Ok(ReadyAsset::Model(model)),
            Ok(DecodedAsset::Environment(data)) => match renderer.environment_bake() {
                Ok(plan) => {
                    let task = self.executor.spawn(compute(move || plan.submit(data, options)));
                    self.baking = Some((request, BakeState::Recording(task)));
                    return None;
                }
                Err(e) => Err(e.into()),
            },
            Err(e) => Err(e),
        };
        Some((request, ready))
    }

    pub(crate) fn poll(&mut self, image_policy: GltfImagePolicy, show_indicator: bool) -> Option<(AssetRequest, AssetResult)> {
        let startup = self.queue.front()?.request.source.is_startup();
        if self.indicator == LoadingIndicator::Idle {
            if startup {
                self.start_startup_decodes(image_policy);
            } else {
                self.queue
                    .front_mut()
                    .unwrap()
                    .start_decode(&self.executor, image_policy, usize::MAX);
            }
            self.indicator = if show_indicator {
                LoadingIndicator::Pending
            } else if startup {
                // Startup still presents the empty scene when the GUI is disabled.
                LoadingIndicator::Built
            } else {
                LoadingIndicator::Presented
            };
        }

        if self.indicator != LoadingIndicator::Presented {
            return None;
        }
        // CPU stages advance independently. Check only final results eligible
        // for GPU integration on this frame.
        // The primary model replaces the scene; placements depend on it and must
        // retain their order. A startup environment has no such dependency.
        let mut cx = Context::from_waker(Waker::noop());
        let (index, result) = self.queue.iter_mut().enumerate().find_map(|(index, load)| {
            if index != 0 && !matches!(load.request.source, AssetSource::Skybox) {
                return None;
            }
            match load.decode.as_mut()?.as_mut().poll(&mut cx) {
                Poll::Ready(result) => Some((index, result)),
                Poll::Pending => None,
            }
        })?;
        let load = self.queue.remove(index)?;
        if index == 0 {
            self.indicator = LoadingIndicator::Idle;
        }
        Some((load.request, result))
    }

    fn start_startup_decodes(&mut self, image_policy: GltfImagePolicy) {
        // Keep the environment from monopolizing the pool during large PNG imports.
        let concurrent = self
            .queue
            .iter()
            .any(|load| matches!(load.request.source, AssetSource::PrimaryModel | AssetSource::Placement(_)));
        // The skybox can decode while any number of placements are still queued.
        if let Some(skybox) = self
            .queue
            .iter_mut()
            .find(|load| matches!(load.request.source, AssetSource::Skybox))
        {
            skybox.start_decode(&self.executor, image_policy, if concurrent { 4 } else { usize::MAX });
        }
        let startup = self.queue.iter_mut().take_while(|load| load.request.source.is_startup());
        for load in startup
            .filter(|load| !matches!(load.request.source, AssetSource::Skybox))
            .take(MAX_STARTUP_MODEL_DECODES)
        {
            load.start_decode(&self.executor, image_policy, usize::MAX);
        }
    }
}

impl AssetLoad {
    fn start_decode(&mut self, executor: &Executor<'static>, image_policy: GltfImagePolicy, environment_limit: usize) {
        if self.decode.is_none() {
            let (send, receive) = mpsc::sync_channel(TEXTURE_QUEUE_CAPACITY);
            let (complete, completion) = oneshot::channel();
            self.textures = Some(TextureStream {
                requests: receive,
                complete,
            });
            let decode = self.request.start_decode(executor, image_policy, environment_limit, send);
            self.decode = Some(Box::pin(async move {
                // Only wait until all accepted textures have been submitted.
                // The renderer orders sampling on the GPU and retires staging.
                let asset = decode.await?;
                if matches!(asset, DecodedAsset::Model(_)) {
                    completion.await.map_err(|_| "texture upload queue closed")??;
                }
                Ok(asset)
            }));
        }
    }
}

impl AssetRequest {
    fn start_decode(
        &self, executor: &Executor<'static>, image_policy: GltfImagePolicy, environment_limit: usize,
        textures: mpsc::SyncSender<GltfTextureUpload>,
    ) -> DecodeTask {
        let kind = match self.source {
            AssetSource::PrimaryModel => AssetKind::Model("primary"),
            AssetSource::Placement(_) => AssetKind::Model("placement"),
            AssetSource::Skybox => AssetKind::Environment,
            AssetSource::Interactive => match AssetKind::from_path(&self.path) {
                Some(kind) => kind,
                None => return Box::pin(async { Err("Choose a .gltf, .glb, .exr, or .hdr file.".into()) }),
            },
        };
        let path = self.path.clone();
        let task = executor.spawn(async move {
            match kind {
                AssetKind::Model(role) => load_model(path, role, image_policy, textures).await.map(DecodedAsset::Model),
                AssetKind::Environment => {
                    compute(move || {
                        Ok(DecodedAsset::Environment(EnvironmentData::from_file_with_worker_limit(
                            path,
                            environment_limit,
                        )?))
                    })
                    .await
                }
            }
        });
        Box::pin(async move { task.await.map_err(Into::into) })
    }
}

// Only the coordinator waits on this channel. Rayon workers never block on
// another stage, even if the pool has just one thread.
async fn compute<T: Send + 'static>(work: impl FnOnce() -> VulkanResult<T> + Send + 'static) -> VulkanResult<T> {
    let (send, receive) = oneshot::channel();
    rayon::spawn(move || {
        if !send.is_canceled() {
            // An unwinding detached Rayon job would abort the process. Carry
            // the original panic across the channel to the awaiting task.
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
            let _ = send.send(outcome);
        }
    });
    match receive.await {
        Ok(Ok(result)) => result,
        Ok(Err(payload)) => std::panic::resume_unwind(payload),
        Err(_) => Err(VkError::Internal {
            operation: "asset loading",
            reason: "worker stopped unexpectedly",
        }),
    }
}

#[derive(Debug, PartialEq, Eq)]
enum AssetKind {
    Model(&'static str),
    Environment,
}

impl AssetKind {
    fn from_path(path: &Path) -> Option<Self> {
        let extension = path.extension()?.to_str()?;
        if extension.eq_ignore_ascii_case("gltf") || extension.eq_ignore_ascii_case("glb") {
            Some(Self::Model("interactive"))
        } else if extension.eq_ignore_ascii_case("exr") || extension.eq_ignore_ascii_case("hdr") {
            Some(Self::Environment)
        } else {
            None
        }
    }
}

async fn load_model(
    path: PathBuf, model_role: &'static str, image_policy: GltfImagePolicy, textures: mpsc::SyncSender<GltfTextureUpload>,
) -> VulkanResult<ModelData> {
    let started = Instant::now();
    let input = path.clone();
    let parsed = compute(move || Ok(Arc::new(GltfImport::from_file(input)?))).await?;
    tracing::debug!(path = %path.display(), elapsed = ?started.elapsed(), "Parsed glTF document and buffers");
    let mesh_source = parsed.clone();
    let image_source = parsed.clone();
    let (meshes, images) = future::zip(
        compute(move || Ok(mesh_source.import_meshes()?)),
        compute(move || {
            import_images_with_uploads(&image_source, |texture| {
                // A full queue must never block a Rayon worker. Any missed uploads
                // are handled by the normal model upload after import.
                let _ = textures.try_send(texture);
            })
        }),
    )
    .await;
    let (images, meshes) = (images?, meshes?);
    compute(move || {
        // Both jobs have returned and released their references. Move the
        // original buffers into the model without cloning them.
        let import = Arc::try_unwrap(parsed).map_err(|_| VkError::Internal {
            operation: "glTF import",
            reason: "document still in use",
        })?;
        let gltf = import.finish(images, meshes)?;
        if gltf.scenes.is_empty() {
            return Err(VkError::GltfNoScenes);
        }
        tracing::info!(
            path = %path.display(),
            model_role,
            meshes = gltf.meshes.len(),
            images = gltf.images.len(),
            materials = gltf.materials.len(),
            cameras = gltf.cameras.len(),
            lights = gltf.lights.len(),
            elapsed = ?started.elapsed(),
            "Imported glTF model"
        );
        let started = Instant::now();
        let model = ModelData::from_owned_gltf_with_image_policy(gltf, image_policy)?;
        tracing::info!(path = %path.display(), model_role, elapsed = ?started.elapsed(), "Converted glTF model");
        Ok(model)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::{AssetKind, AssetLoads, AssetSource, GltfImagePolicy};
    use std::path::Path;

    #[test]
    fn routes_dropped_assets_by_case_insensitive_extension() {
        for path in ["scene.gltf", "Scene.GLB"] {
            assert_eq!(AssetKind::from_path(Path::new(path)), Some(AssetKind::Model("interactive")));
        }
        for path in ["studio.EXR", "studio.hdr", "studio.HDR"] {
            assert_eq!(AssetKind::from_path(Path::new(path)), Some(AssetKind::Environment));
        }
        for path in ["scene", "scene.glb.zip", "scene.exr/texture.png"] {
            assert_eq!(AssetKind::from_path(Path::new(path)), None);
        }
    }

    #[test]
    fn waits_for_a_presented_frame_before_finishing_a_startup_load() {
        let invalid_model = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/invalid-index.gltf");
        let policy = GltfImagePolicy::Fallback;
        for show_indicator in [true, false] {
            let mut loads = AssetLoads::new().unwrap();
            loads.enqueue(invalid_model.clone(), AssetSource::PrimaryModel);
            assert!(loads.startup_pending());
            assert!(loads.poll(policy, show_indicator).is_none());
            if show_indicator {
                loads.frame_presented();
                assert!(loads.poll(policy, show_indicator).is_none());
                loads.indicator_built();
                assert!(loads.poll(policy, show_indicator).is_none());
            }
            loads.frame_presented();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            let (request, result) = loop {
                if let Some(done) = loads.poll(policy, show_indicator) {
                    break done;
                }
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            };
            assert_eq!(request.path, invalid_model);
            assert!(matches!(
                result.err().unwrap().downcast_ref::<super::VkError>(),
                Some(super::VkError::GltfImport(_))
            ));
            assert!(loads.loading_path().is_none());
            assert!(!loads.startup_pending());
        }
    }

    #[test]
    fn decodes_startup_assets_ahead_of_ordered_uploads() {
        let dir = tempfile::tempdir().unwrap();
        let primary = dir.path().join("primary.gltf");
        let skybox = dir.path().join("sky.hdr");
        let mut loads = AssetLoads::new().unwrap();
        loads.enqueue(primary.clone(), AssetSource::PrimaryModel);
        loads.enqueue(dir.path().join("first.gltf"), AssetSource::Placement(glam::Vec3::ZERO));
        loads.enqueue(dir.path().join("second.gltf"), AssetSource::Placement(glam::Vec3::ZERO));
        loads.enqueue(skybox, AssetSource::Skybox);
        loads.enqueue(dir.path().join("dropped.gltf"), AssetSource::Interactive);

        let policy = GltfImagePolicy::Fallback;
        assert!(loads.poll(policy, false).is_none());
        assert!(loads.queue[0].decode.is_some());
        assert!(loads.queue[1].decode.is_some());
        assert!(loads.queue[2].decode.is_none());
        assert!(loads.queue[3].decode.is_some());
        assert!(loads.queue[4].decode.is_none());

        loads.queue[0].decode = Some(Box::pin(async { Err("primary".into()) }));
        loads.frame_presented();
        let (request, _) = loads.poll(policy, false).unwrap();
        assert_eq!(request.path, primary);
        assert!(loads.poll(policy, false).is_none());
        assert!(loads.queue[1].decode.is_some());
        assert!(loads.queue[3].decode.is_none());
    }

    #[test]
    fn only_the_skybox_can_bypass_a_pending_primary() {
        let mut loads = AssetLoads::new().unwrap();
        for source in [
            AssetSource::PrimaryModel,
            AssetSource::Placement(glam::Vec3::ZERO),
            AssetSource::Skybox,
            AssetSource::Interactive,
        ] {
            loads.enqueue("test".into(), source);
            loads.queue.back_mut().unwrap().decode = Some(Box::pin(async { Err("ready".into()) }));
        }
        loads.queue[0].decode = Some(Box::pin(std::future::pending()));
        let policy = GltfImagePolicy::Fallback;
        assert!(loads.poll(policy, true).is_none());
        loads.indicator_built();
        assert!(loads.poll(policy, true).is_none());
        loads.frame_presented();
        let (request, _) = loads.poll(policy, true).unwrap();
        assert!(matches!(request.source, AssetSource::Skybox));
        assert!(loads.startup_pending());
        assert!(loads.poll(policy, true).is_none());
        loads.queue[0].decode = Some(Box::pin(async { Err("done".into()) }));
        assert!(matches!(loads.poll(policy, true).unwrap().0.source, AssetSource::PrimaryModel));
    }

    #[test]
    fn worker_panic_reaches_the_task_caller_with_its_payload() {
        use std::panic::{AssertUnwindSafe, catch_unwind, panic_any};

        struct Marker(u32);
        let loads = AssetLoads::new().unwrap();
        let task = loads.executor.spawn(super::compute::<()>(|| {
            rayon::join(|| panic_any(Marker(42)), || ());
            Ok(())
        }));
        let payload = catch_unwind(AssertUnwindSafe(|| super::future::block_on(task))).unwrap_err();
        assert_eq!(payload.downcast_ref::<Marker>().unwrap().0, 42);

        // The coordinator must still be able to deliver normal errors.
        let task = loads.executor.spawn(super::compute::<()>(|| Err(super::VkError::GltfNoScenes)));
        assert!(matches!(super::future::block_on(task), Err(super::VkError::GltfNoScenes)));
    }

    #[test]
    fn coordinator_finishes_model_without_frame_polls() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.gltf");
        std::fs::write(&path, r#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[]}]}"#).unwrap();
        let loads = AssetLoads::new().unwrap();
        let (send, receive) = std::sync::mpsc::channel();
        let task = loads.executor.spawn(async move {
            let model = super::load_model(path, "test", GltfImagePolicy::Fallback, std::sync::mpsc::sync_channel(1).0).await;
            send.send(model.map(|model| model.scenes.len())).unwrap();
        });
        assert_eq!(receive.recv_timeout(std::time::Duration::from_secs(10)).unwrap().unwrap(), 1);
        super::future::block_on(task);
    }

    #[test]
    #[ignore = "compares the async loader with sequential import of data/model.glb"]
    fn compare_staged_model() {
        use vkengine::model::TextureImage;
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/model.glb");
        let policy = GltfImagePolicy::Fallback;
        let import = super::GltfImport::from_file(&path).unwrap();
        let images = import.import_images();
        let meshes = import.import_meshes().unwrap();
        let reference = super::ModelData::from_owned_gltf_with_image_policy(import.finish(images, meshes).unwrap(), policy).unwrap();
        let loads = AssetLoads::new().unwrap();
        // Intentionally leave a one-item queue full until decoding finishes.
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        let actual = super::future::block_on(loads.executor.spawn(super::load_model(path, "test", policy, send))).unwrap();
        assert_eq!(receive.try_iter().count(), 1);
        actual.validate().unwrap();
        assert!(actual.meshes == reference.meshes);
        assert_eq!(actual.default_scene, reference.default_scene);
        assert_eq!(actual.images.len(), reference.images.len());
        for (a, b) in actual.images.iter().zip(&reference.images) {
            let (TextureImage::Pixels(a), TextureImage::Pixels(b)) = (a, b) else {
                panic!("expected decoded images")
            };
            assert_eq!(a.format, b.format);
            assert_eq!(a.size, b.size);
            assert!(a.bytes == b.bytes);
        }
        assert_eq!(format!("{:?}", actual.materials), format!("{:?}", reference.materials));
        assert_eq!(format!("{:?}", actual.textures), format!("{:?}", reference.textures));
        assert_eq!(format!("{:?}", actual.scenes), format!("{:?}", reference.scenes));
    }
}

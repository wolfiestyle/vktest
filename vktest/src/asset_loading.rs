use futures_channel::oneshot;
use glam::Vec3;
use std::collections::VecDeque;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use std::time::Instant;
use vkengine::gltf::GltfImagePolicy;
use vkengine::gltf::import::GltfData;
use vkengine::model::ModelData;
use vkengine::scene::EnvironmentData;
use vkengine::{VkError, VulkanResult};

// Count decoded models waiting for upload against the limit as well.
const MAX_STARTUP_MODEL_DECODES: usize = 2;

type DecodeTask = Pin<Box<dyn Future<Output = AssetResult>>>;
type AssetResult = Result<DecodedAsset, Box<dyn Error>>;

#[derive(Default)]
pub(crate) struct AssetLoads {
    queue: VecDeque<AssetLoad>,
    indicator: LoadingIndicator,
}

struct AssetLoad {
    request: AssetRequest,
    decode: Option<DecodeTask>,
}

pub(crate) struct AssetRequest {
    pub path: PathBuf,
    pub source: AssetSource,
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

pub(crate) enum DecodedAsset {
    Model(ModelData),
    Environment(EnvironmentData),
}

impl AssetLoads {
    pub(crate) fn enqueue(&mut self, path: PathBuf, source: AssetSource) {
        self.queue.push_back(AssetLoad {
            request: AssetRequest { path, source },
            decode: None,
        });
    }

    pub(crate) fn startup_pending(&self) -> bool {
        // Startup requests are queued before the event loop accepts interactive requests.
        self.queue.front().is_some_and(|load| load.request.source.is_startup())
    }

    pub(crate) fn loading_path(&self) -> Option<&Path> {
        self.queue.front().map(|load| load.request.path.as_path())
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

    pub(crate) fn poll(&mut self, image_policy: GltfImagePolicy, show_indicator: bool) -> Option<(AssetRequest, AssetResult)> {
        let startup = self.queue.front()?.request.source.is_startup();
        if self.indicator == LoadingIndicator::Idle {
            if startup {
                self.start_startup_decodes(image_policy);
            } else {
                self.queue.front_mut().unwrap().start_decode(image_policy, usize::MAX);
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
        // The event loop polls every frame while loading, so no separate executor
        // or wake-up thread is needed. Only poll tasks eligible for integration.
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
            skybox.start_decode(image_policy, if concurrent { 4 } else { usize::MAX });
        }
        let startup = self.queue.iter_mut().take_while(|load| load.request.source.is_startup());
        for load in startup
            .filter(|load| !matches!(load.request.source, AssetSource::Skybox))
            .take(MAX_STARTUP_MODEL_DECODES)
        {
            load.start_decode(image_policy, usize::MAX);
        }
    }
}

impl AssetLoad {
    fn start_decode(&mut self, image_policy: GltfImagePolicy, environment_limit: usize) {
        self.decode
            .get_or_insert_with(|| self.request.start_decode(image_policy, environment_limit));
    }
}

impl AssetRequest {
    fn start_decode(&self, image_policy: GltfImagePolicy, environment_limit: usize) -> DecodeTask {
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
        decode_task(move || match kind {
            AssetKind::Model(role) => load_model(&path, role, image_policy).map(DecodedAsset::Model),
            AssetKind::Environment => EnvironmentData::from_file_with_worker_limit(&path, environment_limit).map(DecodedAsset::Environment),
        })
    }
}

// Start eagerly so later placements can decode before earlier ones are applied.
fn decode_task(work: impl FnOnce() -> VulkanResult<DecodedAsset> + Send + std::panic::UnwindSafe + 'static) -> DecodeTask {
    let (send, receive) = oneshot::channel();
    rayon::spawn(move || {
        // A panic must only cancel this request, never abort the pool.
        let result = std::panic::catch_unwind(work);
        if let Ok(result) = result {
            let _ = send.send(result);
        }
    });
    Box::pin(async move {
        receive
            .await
            .map_err(|_| "The asset loader stopped unexpectedly.")?
            .map_err(Into::into)
    })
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

fn load_model(path: &Path, model_role: &str, image_policy: GltfImagePolicy) -> VulkanResult<ModelData> {
    let started = Instant::now();
    let gltf = GltfData::from_file(path)?;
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
            let mut loads = AssetLoads::default();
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
            assert!(result.is_err());
            assert!(loads.loading_path().is_none());
            assert!(!loads.startup_pending());
        }
    }

    #[test]
    fn decodes_startup_assets_ahead_of_ordered_uploads() {
        let dir = tempfile::tempdir().unwrap();
        let primary = dir.path().join("primary.gltf");
        let skybox = dir.path().join("sky.hdr");
        let mut loads = AssetLoads::default();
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
        let mut loads = AssetLoads::default();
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
}

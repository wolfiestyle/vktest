use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::thread::{self, JoinHandle};
use std::time::Instant;
use vkengine::gltf::GltfImagePolicy;
use vkengine::gltf::import::GltfData;
use vkengine::model::ModelData;
use vkengine::scene::EnvironmentData;
use vkengine::{VkError, VulkanResult};

#[derive(Default)]
pub(crate) struct AssetLoads {
    queue: VecDeque<PathBuf>,
    active: Option<AssetLoad>,
}

struct AssetLoad {
    path: PathBuf,
    worker: JoinHandle<VulkanResult<DecodedAsset>>,
    indicator: LoadingIndicator,
}

#[derive(PartialEq, Eq)]
enum LoadingIndicator {
    Pending,
    Built,
    Presented,
}

pub(crate) enum DecodedAsset {
    Model(ModelData),
    Environment(EnvironmentData),
}

impl AssetLoads {
    pub(crate) fn enqueue(&mut self, path: PathBuf) {
        self.queue.push_back(path);
    }

    pub(crate) fn loading_path(&self) -> Option<&Path> {
        self.active.as_ref().map(|load| load.path.as_path())
    }

    pub(crate) fn indicator_built(&mut self) {
        if let Some(load) = &mut self.active {
            if load.indicator == LoadingIndicator::Pending {
                load.indicator = LoadingIndicator::Built;
            }
        }
    }

    pub(crate) fn frame_presented(&mut self) {
        if let Some(load) = &mut self.active {
            if load.indicator == LoadingIndicator::Built {
                load.indicator = LoadingIndicator::Presented;
            }
        }
    }

    pub(crate) fn poll(
        &mut self, image_policy: GltfImagePolicy, allow_environment: bool, show_indicator: bool,
    ) -> Option<(PathBuf, Result<DecodedAsset, String>)> {
        if let Some(load) = &self.active {
            // Present the indicator before uploading, even if decoding finishes in one frame.
            if load.indicator != LoadingIndicator::Presented || !load.worker.is_finished() {
                return None;
            }
            let load = self.active.take().unwrap();
            let result = match load.worker.join() {
                Ok(result) => result.map_err(|error| error.to_string()),
                Err(_) => Err("The asset loader stopped unexpectedly.".to_owned()),
            };
            return Some((load.path, result));
        }

        let path = self.queue.pop_front()?;
        let kind = match AssetKind::from_path(&path) {
            Some(AssetKind::Environment) if !allow_environment => {
                return Some((path, Err("Environment lighting is disabled by --no-environment.".to_owned())));
            }
            Some(kind) => kind,
            None => return Some((path, Err("Choose a .gltf, .glb, .exr, or .hdr file.".to_owned()))),
        };
        let worker_path = path.clone();
        let worker = match thread::Builder::new().name("asset loader".to_owned()).spawn(move || match kind {
            AssetKind::Model => load_model(&worker_path, "interactive", image_policy).map(DecodedAsset::Model),
            AssetKind::Environment => EnvironmentData::from_file(&worker_path).map(DecodedAsset::Environment),
        }) {
            Ok(worker) => worker,
            Err(error) => return Some((path, Err(format!("Could not start the asset loader. {error}")))),
        };
        let indicator = if show_indicator {
            LoadingIndicator::Pending
        } else {
            LoadingIndicator::Presented
        };
        self.active = Some(AssetLoad { path, worker, indicator });
        None
    }
}

#[derive(Debug, PartialEq, Eq)]
enum AssetKind {
    Model,
    Environment,
}

impl AssetKind {
    fn from_path(path: &Path) -> Option<Self> {
        let extension = path.extension()?.to_str()?;
        if extension.eq_ignore_ascii_case("gltf") || extension.eq_ignore_ascii_case("glb") {
            Some(Self::Model)
        } else if extension.eq_ignore_ascii_case("exr") || extension.eq_ignore_ascii_case("hdr") {
            Some(Self::Environment)
        } else {
            None
        }
    }
}

pub(crate) fn load_model(path: &Path, model_role: &str, image_policy: GltfImagePolicy) -> VulkanResult<ModelData> {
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
    ModelData::from_owned_gltf_with_image_policy(gltf, image_policy)
}

#[cfg(test)]
mod tests {
    use super::{AssetKind, AssetLoads, GltfImagePolicy};
    use std::path::Path;

    #[test]
    fn routes_dropped_assets_by_case_insensitive_extension() {
        for path in ["scene.gltf", "Scene.GLB"] {
            assert_eq!(AssetKind::from_path(Path::new(path)), Some(AssetKind::Model));
        }
        for path in ["studio.EXR", "studio.hdr", "studio.HDR"] {
            assert_eq!(AssetKind::from_path(Path::new(path)), Some(AssetKind::Environment));
        }
        for path in ["scene", "scene.glb.zip", "scene.exr/texture.png"] {
            assert_eq!(AssetKind::from_path(Path::new(path)), None);
        }
    }

    #[test]
    fn waits_for_a_presented_indicator_before_finishing_a_load() {
        let mut loads = AssetLoads::default();
        let invalid_model = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/invalid-index.gltf");
        loads.enqueue(invalid_model.clone());
        let policy = GltfImagePolicy::Fallback;
        assert!(loads.poll(policy, true, true).is_none());
        while !loads.active.as_ref().unwrap().worker.is_finished() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        loads.frame_presented();
        assert!(loads.poll(policy, true, true).is_none());
        loads.indicator_built();
        assert!(loads.poll(policy, true, true).is_none());
        loads.frame_presented();
        let (path, result) = loads.poll(policy, true, true).unwrap();
        assert_eq!(path, invalid_model);
        assert!(result.is_err());
        assert!(loads.loading_path().is_none());
    }
}

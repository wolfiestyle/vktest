//! Independent runtime worlds and instances of immutable uploaded prefabs.
use super::*;
use crate::model::SceneData;
use std::ops::Range;
use vktest_shared::bindings::BoundHierarchy;
use vktest_shared::hierarchy::{Prefab, PrefabId};

#[derive(Default)]
pub(super) struct World {
    pub scene: Scene,
    pub placements: Placements,
    pub opaque: Option<mesh::OpaqueScene>,
}

/// A prefab in an uploaded package. Resolving this handle requires a live model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefabRef {
    model: ModelId,
    index: usize,
}

impl PrefabRef {
    pub fn index(self) -> usize {
        self.index
    }
}

pub(super) struct PrefabAsset {
    pub scene: SceneData,
    pub hierarchy: Option<Arc<BoundHierarchy>>,
    pub index: usize,
    pub roots: Option<Vec<NodeId>>,
}

pub(super) struct PrefabInstance {
    pub asset: Arc<PrefabAsset>,
    pub pose: Vec<NodeState>,
    pub camera_start: usize,
    pub camera_count: usize,
    pub light_start: usize,
    pub light_count: usize,
}

impl PrefabInstance {
    pub fn cameras(&self) -> Range<usize> {
        self.camera_start..self.camera_start + self.camera_count
    }

    pub fn lights(&self) -> Range<usize> {
        self.light_start..self.light_start + self.light_count
    }
}

impl PrefabAsset {
    // Compute and validate all edits before publishing any of them.
    pub fn transformed(&self, transform: Affine3A) -> VulkanResult<(Vec<Camera>, Vec<LightData>)> {
        let mut cameras = self.scene.cameras.clone();
        let mut lights = self.scene.lights.clone();
        if transform != Affine3A::IDENTITY {
            for camera in &mut cameras {
                let world = transform * Affine3A::from_rotation_translation(camera.rotation, camera.position);
                if !world.is_finite() || world.matrix3.determinant() == 0. {
                    return Err(VkError::invalid_argument("instance", "transform", "invalid camera transform"));
                }
                camera.set_transform(world);
                if !camera.rotation.is_finite() {
                    return Err(VkError::invalid_argument("instance", "transform", "invalid camera rotation"));
                }
            }
            for light in &mut lights {
                light.pos = transform.transform_point3(light.pos);
                light.direction = transform.transform_vector3(light.direction).normalize_or_zero();
                if !light.pos.is_finite() {
                    return Err(VkError::invalid_argument("instance", "transform", "invalid light position"));
                }
            }
        }
        Ok((cameras, lights))
    }
}

impl SceneRenderer {
    /// Create an empty world without uploading a model. IDs are never reused.
    pub fn create_scene(&mut self) -> SceneId {
        let index = self.next_asset_index;
        self.next_asset_index += 1;
        self.worlds.insert(index, World::default());
        SceneId {
            renderer: self.id,
            model: None,
            index,
        }
    }

    /// Release an independent scene and its instances after pending GPU work.
    pub fn destroy_scene(&mut self, scene: SceneId) -> VulkanResult<()> {
        self.destroy_scenes(&[scene])
    }

    pub fn destroy_scenes(&mut self, scenes: &[SceneId]) -> VulkanResult<()> {
        if scenes.is_empty() {
            return Ok(());
        }
        for &scene in scenes {
            self.world(scene)?;
        }
        self.device().device_wait_idle()?;
        for scene in scenes {
            self.worlds.remove(&scene.index);
        }
        self.forget_scenes(|id| scenes.contains(&id));
        Ok(())
    }

    pub(super) fn world(&self, scene: SceneId) -> VulkanResult<&World> {
        if scene.renderer != self.id || scene.model.is_some() {
            return Err(VkError::invalid_argument(
                "runtime scene",
                "scene",
                "expected a runtime scene from this renderer",
            ));
        }
        self.worlds
            .get(&scene.index)
            .ok_or(VkError::invalid_argument("runtime scene", "scene", "unknown runtime scene"))
    }

    /// Upload shared assets and prefab definitions without creating legacy render scenes.
    pub fn upload_prefabs(&mut self, data: &ModelData) -> VulkanResult<ModelId> {
        self.upload_prefabs_with_textures(data, ModelUploads::default())
    }

    pub fn upload_prefabs_with_textures(&mut self, data: &ModelData, uploads: ModelUploads) -> VulkanResult<ModelId> {
        self.upload_package(data, uploads, false)
    }

    /// Register an ordered view of disjoint document subtrees without uploading assets again.
    /// Each root keeps its own local transform and drops its former ancestors.
    pub fn define_prefab(&mut self, model: ModelId, roots: &[NodeId]) -> VulkanResult<PrefabRef> {
        let package = self.model(model)?;
        let hierarchy = package
            .hierarchy
            .as_ref()
            .ok_or_else(|| VkError::invalid_argument("define prefab", "model", "missing hierarchy"))?;
        if roots.is_empty() {
            return Err(VkError::invalid_argument("define prefab", "roots", "select at least one node"));
        }
        let view = hierarchy.hierarchy.select(roots)?;
        let names = |i: usize| package.assets.meshes.get(i).map(|mesh| mesh.name.clone());
        let scene = package.resources.build(hierarchy, view, &names)?;
        let index = package.prefabs.len();
        let asset = Arc::new(PrefabAsset {
            scene,
            hierarchy: Some(hierarchy.clone()),
            index,
            roots: Some(roots.to_vec()),
        });
        self.models.get_mut(&model.index).expect("validated model").prefabs.push(asset);
        Ok(PrefabRef { model, index })
    }

    pub fn prefab_count(&self, model: ModelId) -> VulkanResult<usize> {
        Ok(self.model(model)?.prefabs.len())
    }

    pub fn prefab(&self, model: ModelId, index: usize) -> VulkanResult<PrefabRef> {
        if index >= self.model(model)?.prefabs.len() {
            return Err(VkError::invalid_argument("prefab", "index", "unknown prefab index"));
        }
        Ok(PrefabRef { model, index })
    }

    pub fn default_prefab(&self, model: ModelId) -> VulkanResult<PrefabRef> {
        self.prefab(model, self.model(model)?.rendered.default_scene.unwrap_or(0))
    }

    /// Include the authored meshes, LOD groups, lights and cameras.
    pub fn instantiate(&mut self, destination: SceneId, source: PrefabRef, transform: Affine3A) -> VulkanResult<InstanceId> {
        let world = self.world(destination)?;
        let model = self.model(source.model)?;
        let asset = Arc::clone(&model.prefabs[source.index]);
        let locals: Vec<_> = asset.scene.instances.iter().map(|mesh| mesh.transform).collect();
        let pose = nodes::initial_pose(&asset, transform)?;
        let (cameras, lights) = nodes::views(&asset, &pose, transform)?;
        let meshes = if let Some(map) = &asset.scene.node_bindings {
            let worlds = map.meshes.iter().map(|&slot| pose[slot].world);
            upload::instantiate_meshes(&self.engine, &model.assets.meshes, &asset.scene, worlds)?
        } else {
            let transforms = world_transforms(transform, &locals)?;
            upload::instantiate_meshes(&self.engine, &model.assets.meshes, &asset.scene, transforms)?
        };
        let mut groups = asset.scene.lod_groups.clone();
        let prefab = PrefabInstance {
            asset,
            pose,
            camera_start: world.scene.cameras.len(),
            camera_count: cameras.len(),
            light_start: world.scene.lights.len(),
            light_count: lights.len(),
        };
        let (scene, placements, opaque) = self.scene_with_placements_mut(destination)?;
        let id = placements.append(scene.meshes.len(), locals, transform, Some(prefab))?;
        detail::offset_groups(&mut groups, scene.meshes.len());
        scene.lod_groups.extend(groups);
        scene.meshes.extend(meshes);
        scene.cameras.extend(cameras);
        scene.lights.extend(lights);
        *opaque = None;
        Ok(InstanceId { scene: destination, id })
    }

    /// The retained authored view, if the instance originated from a hierarchy.
    pub fn instance_prefab(&self, instance: InstanceId) -> VulkanResult<Option<Prefab<'_>>> {
        let entry = self.world(instance.scene)?.placements.get(instance.id)?;
        Ok(entry.prefab.as_ref().and_then(|p| {
            let hierarchy = &p.asset.hierarchy.as_ref()?.hierarchy;
            match &p.asset.roots {
                Some(roots) => hierarchy.select(roots).ok(),
                None => hierarchy.prefab(PrefabId(p.asset.index)),
            }
        }))
    }

    pub fn set_instance_transform(&mut self, instance: InstanceId, transform: Affine3A) -> VulkanResult<()> {
        self.set_placement_transform(instance, transform)
    }

    /// Local transform relative to the attachment target or the scene.
    pub fn instance_transform(&self, instance: InstanceId) -> VulkanResult<Affine3A> {
        Ok(self.instance_state(instance)?.local.to_affine())
    }

    pub fn remove_instance(&mut self, instance: InstanceId) -> VulkanResult<()> {
        self.remove_placement(instance)
    }
}

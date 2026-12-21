//! Compatibility adapter from native prefab views to flat renderer scenes.
use super::*;
use crate::model::NodeBindings;
use gltf_import::NodeLod;
use vktest_shared::bindings::BoundHierarchy;
use vktest_shared::hierarchy::{PosedNode, PrefabId};

pub(super) fn scenes(gltf: &GltfData, bound: &BoundHierarchy, groups: &[NodeLod]) -> VulkanResult<Vec<SceneData>> {
    let mut scenes = Vec::with_capacity(bound.hierarchy.prefab_count());
    for index in 0..bound.hierarchy.prefab_count() {
        let prefab = bound.hierarchy.prefab(PrefabId(index)).expect("in-range prefab");
        let pose = prefab.default_pose(None);
        let mut map = NodeBindings::from_pose(&pose);
        let mut scene = SceneData {
            name: prefab.name.map(str::to_owned),
            ..Default::default()
        };
        // Stable depth order restores the original breadth-first camera,
        // light and mesh order, including ties in transparent sorting.
        let mut order: Vec<_> = (0..pose.len()).collect();
        order.sort_by_key(|&slot| pose[slot].depth);
        let mut indices = HashMap::new();
        for slot in order {
            let entry = &pose[slot];
            let first = scene.instances.len();
            append_meshes(gltf, bound, entry, &mut scene)?;
            map.meshes.resize(scene.instances.len(), slot);
            if !groups.is_empty() {
                indices.insert(
                    entry.node,
                    lod::Location {
                        slot,
                        instances: first..scene.instances.len(),
                    },
                );
            }
            for binding in bound.cameras.for_node(entry.node) {
                map.cameras.push(slot);
                let camera = gltf
                    .cameras
                    .get(binding.resource.0)
                    .ok_or_else(|| VkError::invalid_argument("glTF scene conversion", "camera", "unknown camera index"))?;
                scene.cameras.push(Camera::from_gltf_transform(camera, entry.world));
            }
            for binding in bound.lights.for_node(entry.node) {
                map.lights.push(slot);
                let light = gltf
                    .lights
                    .get(binding.resource.0)
                    .ok_or_else(|| VkError::invalid_argument("glTF scene conversion", "light", "unknown light index"))?;
                scene.lights.push(LightData::from_gltf_transform(light, entry.world));
            }
        }
        lod::append(gltf, bound, groups, &mut scene, &pose, &indices, &mut map)?;
        scene.node_bindings = Some(std::sync::Arc::new(map));
        scenes.push(scene);
    }
    Ok(scenes)
}

pub(super) fn append_meshes(gltf: &GltfData, bound: &BoundHierarchy, entry: &PosedNode, scene: &mut SceneData) -> VulkanResult<()> {
    let source = bound.hierarchy.nodes()[entry.node.0].source;
    for binding in bound.meshes.for_node(entry.node) {
        let mesh = gltf
            .meshes
            .get(binding.resource.0)
            .ok_or_else(|| VkError::invalid_argument("glTF scene conversion", "mesh", "unknown mesh index"))?;
        scene.instances.push(MeshInstance {
            mesh: binding.resource,
            transform: entry.world,
            name: Some(mesh.name.clone().unwrap_or_else(|| format!("Node {}", source.0))),
            // The per-mesh override is independent of inherited node visibility.
            enabled: true,
        });
    }
    Ok(())
}

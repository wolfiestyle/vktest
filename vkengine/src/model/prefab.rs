//! Build flat render records for authored and application-selected views.
use super::*;
use crate::{VkError, VulkanResult};
use std::collections::{HashMap, HashSet};
use vktest_shared::bindings::BoundHierarchy;
use vktest_shared::hierarchy::{NodeId, PosedNode, Prefab, SourceNodeId};

#[derive(Debug, Clone)]
pub(crate) struct NodeLod {
    pub root: SourceNodeId,
    pub alternatives: Vec<SourceNodeId>,
    pub coverage: Option<Vec<f32>>,
}

#[derive(Debug, Default, Clone)]
pub struct PrefabResources {
    pub cameras: Vec<Camera>,
    pub lights: Vec<LightData>,
    /// A selected node requires all listed nodes in the same view.
    pub dependencies: Vec<(NodeId, Vec<NodeId>)>,
    pub(crate) groups: Vec<NodeLod>,
}

impl PrefabResources {
    pub(crate) fn build(
        &self, bound: &BoundHierarchy, prefab: Prefab<'_>, mesh_name: &impl Fn(usize) -> Option<Option<String>>,
    ) -> VulkanResult<SceneData> {
        let groups = &self.groups;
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
            append_meshes(mesh_name, bound, entry, &mut scene)?;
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
                let camera = self
                    .cameras
                    .get(binding.resource.0)
                    .ok_or_else(|| VkError::invalid_argument("prefab conversion", "camera", "unknown camera index"))?;
                let mut camera = *camera;
                camera.set_transform(entry.world);
                scene.cameras.push(camera);
            }
            for binding in bound.lights.for_node(entry.node) {
                map.lights.push(slot);
                let light = self
                    .lights
                    .get(binding.resource.0)
                    .ok_or_else(|| VkError::invalid_argument("prefab conversion", "light", "unknown light index"))?;
                scene.lights.push(LightData {
                    pos: entry.world.translation.into(),
                    direction: entry.world.transform_vector3(Vec3::NEG_Z).normalize_or_zero(),
                    ..*light
                });
            }
        }
        lod::append(mesh_name, bound, groups, &mut scene, &pose, &indices, &mut map)?;
        if !self.dependencies.is_empty() {
            let included: HashSet<_> = map.nodes.iter().map(|node| node.node).collect();
            for (owner, required) in &self.dependencies {
                if included.contains(owner) && required.iter().any(|id| !included.contains(id)) {
                    return Err(VkError::invalid_argument("prefab", "roots", "selection excludes a required node"));
                }
            }
        }
        scene.node_bindings = Some(std::sync::Arc::new(map));

        Ok(scene)
    }
}

pub(super) fn append_meshes(
    mesh_name: &impl Fn(usize) -> Option<Option<String>>, bound: &BoundHierarchy, entry: &PosedNode, scene: &mut SceneData,
) -> VulkanResult<()> {
    let source = bound.hierarchy.nodes()[entry.node.0].source;
    for binding in bound.meshes.for_node(entry.node) {
        let name =
            mesh_name(binding.resource.0).ok_or_else(|| VkError::invalid_argument("prefab conversion", "mesh", "unknown mesh index"))?;
        scene.instances.push(MeshInstance {
            mesh: binding.resource,
            transform: entry.world,
            name: Some(name.unwrap_or_else(|| format!("Node {}", source.0))),
            // The per-mesh override is independent of inherited node visibility.
            enabled: true,
        });
    }
    Ok(())
}

#[cfg(all(test, feature = "gltf"))]
mod tests {
    use super::*;
    #[test]
    fn selecting_a_skin_requires_its_joints_even_without_authored_scenes() {
        let data = gltf_import::GltfData::from_memory(
            br#"{
            "asset":{"version":"2.0"},
            "nodes":[{"skin":0},{"translation":[1,0,0]}],
            "skins":[{"joints":[1]}]
        }"#,
        )
        .unwrap();
        let model = ModelData::try_from(data).unwrap();
        assert!(model.scenes.is_empty());
        let bound = model.hierarchy.as_ref().unwrap();
        let select = |roots: &[NodeId]| {
            model
                .prefab_resources
                .build(bound, bound.hierarchy.select(roots).unwrap(), &|_| None)
        };
        assert!(select(&[NodeId(0)]).is_err());
        let scene = select(&[NodeId(1), NodeId(0)]).unwrap();
        let map = scene.node_bindings.unwrap();
        assert_eq!(map.nodes[0].node, NodeId(1));
        assert_eq!(map.nodes[1].node, NodeId(0));
    }
}

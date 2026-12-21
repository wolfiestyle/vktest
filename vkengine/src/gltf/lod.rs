use super::*;
use crate::model::{LodGroup, LodLevel, NodeBindings, NodeLink};
use glam::Affine3A;
use gltf_import::NodeLod;
use vktest_shared::bindings::BoundHierarchy;
use vktest_shared::hierarchy::{NodeId, PosedNode};

pub(super) struct Location {
    pub slot: usize,
    pub instances: std::ops::Range<usize>,
}

pub(super) fn append(
    gltf: &GltfData, bound: &BoundHierarchy, groups: &[NodeLod], scene: &mut SceneData, pose: &[PosedNode],
    indices: &HashMap<NodeId, Location>, map: &mut NodeBindings,
) -> VulkanResult<()> {
    let hierarchy = &bound.hierarchy;
    let resolve = |id| {
        hierarchy
            .resolve(id)
            .ok_or_else(|| VkError::invalid_argument("glTF LOD", "node", "unknown LOD node"))
    };
    for group in groups {
        let root = resolve(group.root)?;
        let Some(location) = indices.get(&root) else {
            continue;
        };
        let high: Vec<_> = (root.0..hierarchy.nodes()[root.0].subtree_end)
            .flat_map(|i| indices[&NodeId(i)].instances.clone())
            .collect();
        if high.is_empty() {
            continue;
        }
        // Without hints, halve the screen height at every switch and retain
        // the coarsest level at any distance.
        let threshold = |i: usize| {
            group.coverage.as_ref().map_or_else(
                || {
                    if i == group.alternatives.len() {
                        0.0
                    } else {
                        0.5f32.powi(i as i32 + 1)
                    }
                },
                |v| v[i],
            )
        };
        let mut levels = vec![LodLevel {
            min_coverage: threshold(0),
            instances: high,
        }];
        let parent = pose[location.slot].parent.map_or(Affine3A::IDENTITY, |slot| pose[slot].world);
        let start = scene.instances.len();
        let node_start = map.nodes.len();
        for (level, &root) in group.alternatives.iter().enumerate() {
            // An alternative is a sibling of the high node, not its child.
            let first = scene.instances.len();
            let offset = map.nodes.len();
            for entry in hierarchy.select(&[resolve(root)?])?.default_pose(Some(parent)) {
                let slot = map.nodes.len();
                let local_parent = entry.parent.map(|p| offset + p);
                map.nodes.push(NodeLink {
                    node: entry.node,
                    depth: pose[location.slot].depth + entry.depth,
                    parent: local_parent.or(pose[location.slot].parent),
                    visibility_parent: local_parent.or(Some(location.slot)),
                    visible: entry.visible && pose[location.slot].visible,
                });
                prefab::append_meshes(gltf, bound, &entry, scene)?;
                map.meshes.resize(scene.instances.len(), slot);
            }
            levels.push(LodLevel {
                min_coverage: threshold(level + 1),
                instances: (first..scene.instances.len()).collect(),
            });
        }
        if levels.iter().any(|l| l.instances.is_empty()) {
            // Non-geometry alternatives cannot replace a rendered mesh group.
            scene.instances.truncate(start);
            map.meshes.truncate(start);
            map.nodes.truncate(node_start);
        } else {
            scene.lod_groups.push(LodGroup { levels });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn asset(extras: &str, ids: &str) -> GltfData {
        let json = r#"{
        "asset": {"version":"2.0"},
        "extensionsUsed":["MSFT_lod"],
        "extensionsRequired":["MSFT_lod"],
        "buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}],
        "bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "nodes":[
          {"translation":[10,0,0],"children":[1]},
          {"translation":[1,0,0],"children":[2,3],"extras":EXTRAS,"extensions":{"MSFT_lod":{"ids":IDS}}},
          {"mesh":0},{"mesh":0},
          {"translation":[2,0,0],"children":[5]},
          {"translation":[3,0,0],"mesh":0}
        ],
        "scenes":[{"nodes":[0]},{"nodes":[2]}]
        }"#
        .replace("EXTRAS", extras)
        .replace("IDS", ids);
        GltfData::from_memory(json.as_bytes()).unwrap()
    }

    #[test]
    fn detached_subtree_inherits_parent_and_replaces_both_children() {
        let gltf = asset(r#"{"MSFT_screencoverage":[0.3,0.01]}"#, "[4]");
        let model = ModelData::try_from(gltf).unwrap();
        model.validate().unwrap();
        let scene = &model.scenes[0];
        let levels = &scene.lod_groups[0].levels;
        assert_eq!(levels[0].instances, [0, 1]);
        assert_eq!(levels[1].instances, [2]);
        assert_eq!(levels[0].min_coverage, 0.3);
        assert_eq!(levels[1].min_coverage, 0.01);
        assert_eq!(scene.instances[0].transform.translation.x, 11.);
        assert_eq!(scene.instances[2].transform.translation.x, 15.);
        assert!(model.scenes[1].lod_groups.is_empty());
    }

    #[test]
    fn lod_uses_preorder_membership_and_prefab_relative_parent() {
        let mut data = asset("{}", "[4]");
        // Put one high mesh below the other branch's depth. The high
        // level lists preorder membership in a breadth-first output array.
        data.nodes[2].children.push(import::NodeId(6));
        let mut leaf = data.nodes[3].clone();
        leaf.id = import::NodeId(6);
        leaf.parent = Some(import::NodeId(2));
        data.nodes.push(leaf);
        data.scenes[1].root_nodes = vec![import::NodeId(1)];
        let model = ModelData::try_from(data).unwrap();
        for (scene, offset) in model.scenes.iter().zip([10., 0.]) {
            let levels = &scene.lod_groups[0].levels;
            assert_eq!(levels[0].instances, [0, 2, 1]);
            assert_eq!(levels[1].instances, [3]);
            assert_eq!(scene.instances[0].transform.translation.x, offset + 1.);
            assert_eq!(scene.instances[3].transform.translation.x, offset + 5.);
        }
    }

    #[test]
    fn absent_or_invalid_hints_keep_the_last_level() {
        for extras in ["{}", r#"{"MSFT_screencoverage":[0.2,0.4]}"#] {
            let model = ModelData::try_from(asset(extras, "[4]")).unwrap();
            let levels = &model.scenes[0].lod_groups[0].levels;
            assert_eq!(levels[0].min_coverage, 0.5);
            assert_eq!(levels[1].min_coverage, 0.);
        }
    }

    #[test]
    fn rejects_invalid_node_links() {
        for ids in ["[]", "[1]", "[4,4]", "[5]", "[6]", "[0]", "[-1]"] {
            assert!(ModelData::try_from(asset("{}", ids)).is_err(), "{ids}");
        }
    }
}

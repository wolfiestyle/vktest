use super::*;
use crate::model::{LodGroup, LodLevel};
use glam::Affine3A;
use gltf_import::{NodeId, NodeLod};

pub(super) fn instance(gltf: &GltfData, node: &gltf_import::Node, transform: Affine3A) -> Option<MeshInstance> {
    let id = node.mesh?;
    let mesh = &gltf[id];
    Some(MeshInstance {
        mesh: id,
        transform,
        name: Some(mesh.name.clone().unwrap_or_else(|| format!("Node {}", node.id.0))),
        enabled: true,
    })
}

pub(super) fn append(gltf: &GltfData, groups: &[NodeLod], scene: &mut SceneData, indices: &HashMap<NodeId, Option<usize>>) {
    for group in groups {
        if !indices.contains_key(&group.root) {
            continue;
        }
        let mut stack = vec![group.root];
        let mut high = Vec::new();
        while let Some(id) = stack.pop() {
            if let Some(&Some(index)) = indices.get(&id) {
                high.push(index);
            }
            stack.extend(gltf[id].children.iter().rev());
        }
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
        let parent = gltf[group.root].parent.map_or(Affine3A::IDENTITY, |id| gltf[id].transform);
        let start = scene.instances.len();
        for (level, &root) in group.alternatives.iter().enumerate() {
            // An alternative is a sibling of the high node, not its child.
            let mut pending = vec![(root, parent)];
            let first = scene.instances.len();
            while let Some((id, parent)) = pending.pop() {
                let node = &gltf[id];
                let transform = parent * node.local_transform;
                scene.instances.extend(instance(gltf, node, transform));
                pending.extend(node.children.iter().rev().map(|&id| (id, transform)));
            }
            levels.push(LodLevel {
                min_coverage: threshold(level + 1),
                instances: (first..scene.instances.len()).collect(),
            });
        }
        if levels.iter().any(|l| l.instances.is_empty()) {
            // Non-geometry alternatives cannot replace a rendered mesh group.
            scene.instances.truncate(start);
        } else {
            scene.lod_groups.push(LodGroup { levels });
        }
    }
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

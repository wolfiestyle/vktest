use super::prefab::NodeLod;
use super::{SceneData, prefab};
use crate::model::{LodGroup, LodLevel, NodeBindings, NodeLink};
use crate::{VkError, VulkanResult};
use glam::Affine3A;
use std::collections::HashMap;
use vktest_shared::bindings::BoundHierarchy;
use vktest_shared::hierarchy::{NodeId, PosedNode};

pub(super) struct Location {
    pub slot: usize,
    pub instances: std::ops::Range<usize>,
}

pub(super) fn append(
    mesh_name: &impl Fn(usize) -> Option<Option<String>>, bound: &BoundHierarchy, groups: &[NodeLod], scene: &mut SceneData,
    pose: &[PosedNode], indices: &HashMap<NodeId, Location>, map: &mut NodeBindings,
) -> VulkanResult<()> {
    let hierarchy = &bound.hierarchy;
    let resolve = |id| {
        hierarchy
            .resolve(id)
            .ok_or_else(|| VkError::invalid_argument("prefab LOD", "node", "unknown LOD node"))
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
                prefab::append_meshes(mesh_name, bound, &entry, scene)?;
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

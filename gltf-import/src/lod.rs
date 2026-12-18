use crate::{GltfData, ImportError, ImportResult, NodeId};
use gltf::json::{Value, deserialize};
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct NodeLod {
    pub root: NodeId,
    /// Alternative subtrees replace the root under its original parent.
    pub alternatives: Vec<NodeId>,
    /// Optional MSFT_screencoverage, including the high level and final cutoff.
    pub coverage: Option<Vec<f32>>,
}

impl GltfData {
    /// Resolve node extension links separately from ordinary scene traversal.
    pub fn node_lods(&self) -> ImportResult<Vec<NodeLod>> {
        let mut groups = Vec::new();
        let mut roots = HashSet::new();
        for node in self.document.nodes() {
            let Some(ext) = node.extension_value("MSFT_lod") else { continue };
            let invalid = |reason| ImportError::InvalidLod {
                node: node.index(),
                reason,
            };
            let ids = ext["ids"]
                .as_array()
                .filter(|a| !a.is_empty())
                .ok_or_else(|| invalid("expected nonempty ids"))?;
            let mut alternatives = Vec::new();
            let mut seen = HashSet::new();
            for id in ids {
                let index = id
                    .as_u64()
                    .and_then(|i| usize::try_from(i).ok())
                    .filter(|&i| i < self.nodes.len() && i != node.index() && seen.insert(i))
                    .ok_or_else(|| invalid("invalid or repeated alternative"))?;
                roots.insert(NodeId(index));
                alternatives.push(NodeId(index));
            }
            let coverage = node
                .extras()
                .as_ref()
                .and_then(|extras| deserialize::from_str::<Value>(extras.get()).ok())
                .and_then(|extras| deserialize::from_value::<Vec<f32>>(extras["MSFT_screencoverage"].clone()).ok())
                .filter(|v| v.len() == ids.len() + 1 && v.iter().all(|x| (0.0..=1.0).contains(x)) && v.windows(2).all(|p| p[0] > p[1]));
            groups.push(NodeLod {
                root: NodeId(node.index()),
                alternatives,
                coverage,
            });
        }
        if !groups.is_empty() {
            // Detached roots cannot also be reached by ordinary traversal. A node
            // pointing back to its own detached ancestor would create a cycle.
            for &id in self
                .scenes
                .iter()
                .flat_map(|s| &s.root_nodes)
                .chain(self.nodes.iter().flat_map(|n| &n.children))
            {
                if roots.contains(&id) {
                    return Err(ImportError::InvalidLod {
                        node: id.0,
                        reason: "alternative also linked by the scene graph",
                    });
                }
            }
            let high: HashSet<_> = groups.iter().map(|g| g.root).collect();
            for group in &groups {
                let invalid = || ImportError::InvalidLod {
                    node: group.root.0,
                    reason: "nested or cyclic alternative",
                };
                if group.root.0 >= self.nodes.len() || roots.contains(&group.root) {
                    return Err(invalid());
                }
                let mut visited = HashSet::new();
                let mut current = self.nodes[group.root.0].parent;
                while let Some(id) = current {
                    if roots.contains(&id) || high.contains(&id) || !visited.insert(id) {
                        return Err(invalid());
                    }
                    current = self.nodes.get(id.0).and_then(|n| n.parent);
                }
            }
        }
        Ok(groups)
    }
}

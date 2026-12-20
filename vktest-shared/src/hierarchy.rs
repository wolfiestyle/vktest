//! Immutable, document-local forests and ordered views over their subtrees.
use glam::{Affine3A, Quat, Vec3};
use thiserror::Error;

/// Index in the input array, before linearization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SourceNodeId(pub usize);

/// Preorder index in a single hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefabId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LocalTransform {
    Trs { translation: Vec3, rotation: Quat, scale: Vec3 },
    Matrix(Affine3A),
}

impl Default for LocalTransform {
    fn default() -> Self {
        Self::Trs {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl LocalTransform {
    pub fn to_affine(self) -> Affine3A {
        match self {
            Self::Trs {
                translation,
                rotation,
                scale,
            } => Affine3A::from_scale_rotation_translation(scale, rotation, translation),
            Self::Matrix(matrix) => matrix,
        }
    }
}

#[derive(Debug, Clone)]
pub struct NodeData {
    pub name: Option<String>,
    pub local: LocalTransform,
    pub visible: bool,
}

impl Default for NodeData {
    fn default() -> Self {
        Self {
            name: None,
            local: LocalTransform::default(),
            visible: true,
        }
    }
}

#[derive(Debug, Default)]
pub struct SourceNode {
    pub data: NodeData,
    pub children: Vec<SourceNodeId>,
}

#[derive(Debug, Default)]
pub struct SourcePrefab {
    pub name: Option<String>,
    pub roots: Vec<SourceNodeId>,
}

#[derive(Debug)]
pub struct Node {
    pub source: SourceNodeId,
    pub parent: Option<NodeId>,
    /// Exclusive end of this node's subtree in preorder.
    pub subtree_end: usize,
    pub data: NodeData,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum HierarchyError {
    #[error("source node {parent:?} references missing child {child:?}")]
    InvalidChild { parent: SourceNodeId, child: SourceNodeId },
    #[error("source node {0:?} occurs more than once as a child")]
    MultipleParents(SourceNodeId),
    #[error("node hierarchy contains a cycle")]
    Cycle,
    #[error("prefab {prefab:?} references missing source node {root:?}")]
    InvalidRoot { prefab: PrefabId, root: SourceNodeId },
    #[error("missing default prefab {0:?}")]
    InvalidDefault(PrefabId),
    #[error("missing node {0:?}")]
    MissingNode(NodeId),
    #[error("overlapping prefab roots {0:?} and {1:?}")]
    Overlap(NodeId, NodeId),
}

#[derive(Debug)]
struct Selection {
    name: Option<String>,
    roots: Vec<NodeId>,
}

#[derive(Debug)]
pub struct Hierarchy {
    nodes: Vec<Node>,
    remap: Vec<NodeId>,
    prefabs: Vec<Selection>,
    default: Option<PrefabId>,
}

impl Hierarchy {
    /// Validate topology and preserve sibling order, including trees outside
    /// authored prefabs. The owning document validates resource references.
    pub fn build(mut source: Vec<SourceNode>, prefabs: Vec<SourcePrefab>, default: Option<PrefabId>) -> Result<Self, HierarchyError> {
        if let Some(id) = default
            && id.0 >= prefabs.len()
        {
            return Err(HierarchyError::InvalidDefault(id));
        }
        let mut has_parent = vec![false; source.len()];
        for (i, node) in source.iter().enumerate() {
            for &child in &node.children {
                let seen = has_parent.get_mut(child.0).ok_or(HierarchyError::InvalidChild {
                    parent: SourceNodeId(i),
                    child,
                })?;
                if *seen {
                    return Err(HierarchyError::MultipleParents(child));
                }
                *seen = true;
            }
        }

        // Explicit exit events close ranges without recursion on deep assets.
        enum Event {
            Enter(SourceNodeId, Option<NodeId>),
            Exit(NodeId),
        }
        let mut nodes: Vec<Node> = Vec::with_capacity(source.len());
        let mut remap = vec![NodeId(0); source.len()];
        let mut stack = Vec::new();
        for (i, _) in has_parent.iter().enumerate().filter(|(_, child)| !**child) {
            stack.push(Event::Enter(SourceNodeId(i), None));
            while let Some(event) = stack.pop() {
                match event {
                    Event::Enter(src, parent) => {
                        let id = NodeId(nodes.len());
                        remap[src.0] = id;
                        let SourceNode { data, children } = std::mem::take(&mut source[src.0]);
                        nodes.push(Node {
                            source: src,
                            parent,
                            subtree_end: 0,
                            data,
                        });
                        stack.push(Event::Exit(id));
                        stack.extend(children.into_iter().rev().map(|child| Event::Enter(child, Some(id))));
                    }
                    Event::Exit(id) => nodes[id.0].subtree_end = nodes.len(),
                }
            }
        }
        // With at most one incoming edge, any unreachable component contains a cycle.
        if nodes.len() != source.len() {
            return Err(HierarchyError::Cycle);
        }
        let mut forest = Self {
            nodes,
            remap,
            prefabs: Vec::with_capacity(prefabs.len()),
            default,
        };
        for (i, prefab) in prefabs.into_iter().enumerate() {
            let roots = prefab
                .roots
                .into_iter()
                .map(|root| {
                    forest
                        .resolve(root)
                        .ok_or(HierarchyError::InvalidRoot { prefab: PrefabId(i), root })
                })
                .collect::<Result<Vec<_>, _>>()?;
            forest.validate_roots(&roots)?;
            forest.prefabs.push(Selection { name: prefab.name, roots });
        }
        Ok(forest)
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn resolve(&self, source: SourceNodeId) -> Option<NodeId> {
        self.remap.get(source.0).copied()
    }

    pub fn children(&self, id: NodeId) -> impl Iterator<Item = NodeId> + '_ {
        let end = self.nodes[id.0].subtree_end;
        let mut next = id.0 + 1;
        std::iter::from_fn(move || {
            if next >= end {
                return None;
            }
            let child = NodeId(next);
            next = self.nodes[next].subtree_end;
            Some(child)
        })
    }

    pub fn default_prefab(&self) -> Option<PrefabId> {
        self.default
    }

    pub fn prefab_count(&self) -> usize {
        self.prefabs.len()
    }

    pub fn prefab(&self, id: PrefabId) -> Option<Prefab<'_>> {
        let selection = self.prefabs.get(id.0)?;
        Some(Prefab {
            hierarchy: self,
            name: selection.name.as_deref(),
            roots: &selection.roots,
        })
    }

    pub fn select<'a>(&'a self, roots: &'a [NodeId]) -> Result<Prefab<'a>, HierarchyError> {
        self.validate_roots(roots)?;
        Ok(Prefab {
            hierarchy: self,
            name: None,
            roots,
        })
    }

    fn validate_roots(&self, roots: &[NodeId]) -> Result<(), HierarchyError> {
        // Sort a copy only for interval validation. Traversal follows selection order.
        let mut sorted = roots.to_vec();
        sorted.sort_unstable();
        let mut previous = None;
        for root in sorted {
            let node = self.nodes.get(root.0).ok_or(HierarchyError::MissingNode(root))?;
            if let Some((id, end)) = previous
                && root.0 < end
            {
                return Err(HierarchyError::Overlap(id, root));
            }
            previous = Some((root, node.subtree_end));
        }
        Ok(())
    }
}

/// A borrowed view. Each selected root starts a new tree even if it has
/// a parent in the document.
#[derive(Debug, Clone, Copy)]
pub struct Prefab<'a> {
    hierarchy: &'a Hierarchy,
    pub name: Option<&'a str>,
    roots: &'a [NodeId],
}

/// One evaluated entry in a prefab's compact preorder array.
#[derive(Debug, Clone, Copy)]
pub struct PosedNode {
    pub node: NodeId,
    pub parent: Option<usize>,
    pub world: Affine3A,
    pub visible: bool,
    pub depth: usize,
}

impl<'a> Prefab<'a> {
    /// Evaluate authored locals once. Selected roots ignore their document
    /// ancestors. An optional external transform places the entire forest.
    pub fn default_pose(self, placement: Option<Affine3A>) -> Vec<PosedNode> {
        let mut pose: Vec<PosedNode> = Vec::new();
        for (node, parent) in self.entries() {
            let data = &self.hierarchy.nodes[node.0].data;
            let local = data.local.to_affine();
            let ancestor = parent.map(|slot| &pose[slot]);
            let transform = ancestor.map(|p| p.world).or(placement);
            pose.push(PosedNode {
                node,
                parent,
                world: transform.map_or(local, |world| world * local),
                visible: data.visible && ancestor.is_none_or(|p| p.visible),
                depth: ancestor.map_or(0, |p| p.depth + 1),
            });
        }
        pose
    }

    pub fn hierarchy(self) -> &'a Hierarchy {
        self.hierarchy
    }

    pub fn roots(self) -> &'a [NodeId] {
        self.roots
    }

    /// Yield document IDs and compact parent slots in evaluation order.
    pub fn entries(self) -> impl Iterator<Item = (NodeId, Option<usize>)> + 'a {
        let nodes = &self.hierarchy.nodes;
        let mut offset = 0;
        self.roots.iter().flat_map(move |&root| {
            let start = offset;
            let end = nodes[root.0].subtree_end;
            offset += end - root.0;
            (root.0..end).map(move |i| {
                let parent = if i == root.0 {
                    None
                } else {
                    nodes[i].parent.map(|p| start + (p.0 - root.0))
                };
                (NodeId(i), parent)
            })
        })
    }
}

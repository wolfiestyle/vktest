//! Document-local associations between spatial nodes and resources.
use crate::hierarchy::{Hierarchy, HierarchyError, NodeId, Prefab};
use crate::mesh::MeshId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CameraId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LightId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding<T> {
    pub node: NodeId,
    pub resource: T,
}

/// Immutable preorder index for one resource type. All IDs and views
/// passed to queries must belong to the same document.
#[derive(Debug)]
pub struct Bindings<T>(Vec<Binding<T>>);

impl<T> Bindings<T> {
    /// Preserve input order among bindings on the same node.
    pub fn new(hierarchy: &Hierarchy, mut entries: Vec<Binding<T>>) -> Result<Self, HierarchyError> {
        entries.sort_by_key(|entry| entry.node);
        if let Some(last) = entries.last()
            && last.node.0 >= hierarchy.nodes().len()
        {
            return Err(HierarchyError::MissingNode(last.node));
        }
        Ok(Self(entries))
    }

    pub fn as_slice(&self) -> &[Binding<T>] {
        &self.0
    }

    pub fn for_node(&self, node: NodeId) -> &[Binding<T>] {
        let start = self.0.partition_point(|entry| entry.node < node);
        let end = self.0.partition_point(|entry| entry.node <= node);
        &self.0[start..end]
    }

    /// Includes the root. Two binary searches, independent of subtree depth.
    pub fn for_subtree(&self, hierarchy: &Hierarchy, root: NodeId) -> &[Binding<T>] {
        let end = hierarchy.nodes()[root.0].subtree_end;
        let start = self.0.partition_point(|entry| entry.node < root);
        let stop = self.0.partition_point(|entry| entry.node.0 < end);
        &self.0[start..stop]
    }

    /// Visit disjoint ranges in the prefab's selected root order.
    pub fn for_prefab<'a>(&'a self, prefab: Prefab<'a>) -> impl Iterator<Item = &'a Binding<T>> {
        prefab
            .roots()
            .iter()
            .flat_map(move |&root| self.for_subtree(prefab.hierarchy(), root))
    }
}

/// Resources remain in the owning document's asset arrays.
#[derive(Debug)]
pub struct BoundHierarchy {
    pub hierarchy: Hierarchy,
    pub meshes: Bindings<MeshId>,
    pub cameras: Bindings<CameraId>,
    pub lights: Bindings<LightId>,
}

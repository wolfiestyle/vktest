use vktest_shared::bindings::{Binding, Bindings};
use vktest_shared::hierarchy::*;
use vktest_shared::mesh::MeshId;

fn node(children: &[usize]) -> SourceNode {
    SourceNode {
        children: children.iter().copied().map(SourceNodeId).collect(),
        ..Default::default()
    }
}

fn build(nodes: Vec<SourceNode>) -> Result<Hierarchy, HierarchyError> {
    Hierarchy::build(nodes, vec![], None)
}

#[test]
fn preorder_preserves_siblings_and_skips_descendants() {
    let h = build(vec![node(&[]), node(&[3, 0]), node(&[]), node(&[2]), node(&[])]).unwrap();
    let order: Vec<_> = h.nodes().iter().map(|n| (n.source.0, n.subtree_end)).collect();
    assert_eq!(order, [(1, 4), (3, 3), (2, 3), (0, 4), (4, 5)]);
    assert_eq!(h.children(NodeId(0)).collect::<Vec<_>>(), [NodeId(1), NodeId(3)]);
    assert_eq!(h.children(NodeId(2)).count(), 0);
    for (i, node) in h.nodes().iter().enumerate() {
        assert_eq!(h.resolve(node.source), Some(NodeId(i)));
        assert!(node.data.visible);
    }
    let view = h.select(&[NodeId(4), NodeId(1)]).unwrap();
    assert_eq!(
        view.entries().collect::<Vec<_>>(),
        [(NodeId(4), None), (NodeId(1), None), (NodeId(2), Some(1))]
    );
    assert_eq!(h.nodes()[1].parent, Some(NodeId(0)));
    assert_eq!(h.select(&[]).unwrap().entries().count(), 0);
}

#[test]
fn invalid_forests_and_views_are_rejected() {
    use HierarchyError::*;
    assert!(matches!(build(vec![node(&[1])]), Err(InvalidChild { .. })));
    assert!(matches!(build(vec![node(&[]), node(&[2]), node(&[1])]), Err(Cycle)));
    assert!(matches!(build(vec![node(&[0])]), Err(Cycle)));
    assert!(matches!(
        build(vec![node(&[2]), node(&[2]), node(&[])]),
        Err(MultipleParents(SourceNodeId(2)))
    ));
    assert!(matches!(build(vec![node(&[1, 1]), node(&[])]), Err(MultipleParents(_))));
    assert!(matches!(
        Hierarchy::build(vec![], vec![], Some(PrefabId(0))),
        Err(InvalidDefault(_))
    ));
    let missing = SourcePrefab {
        roots: vec![SourceNodeId(0)],
        ..Default::default()
    };
    assert!(matches!(Hierarchy::build(vec![], vec![missing], None), Err(InvalidRoot { .. })));
    let h = build(vec![node(&[1]), node(&[])]).unwrap();
    assert!(matches!(h.select(&[NodeId(1), NodeId(0)]), Err(Overlap(..))));
    assert!(matches!(h.select(&[NodeId(1), NodeId(1)]), Err(Overlap(..))));
    assert!(matches!(h.select(&[NodeId(2)]), Err(MissingNode(_))));
}

#[test]
fn default_pose_respects_selected_roots_and_inherited_visibility() {
    use glam::{Affine3A, Vec3};
    let mut nodes = vec![node(&[1]), node(&[2]), node(&[]), node(&[])];
    for source in &mut nodes {
        source.data.local = LocalTransform::Matrix(Affine3A::from_translation(Vec3::X));
    }
    nodes[0].data.visible = false;
    let h = build(nodes).unwrap();
    let pose = h.select(&[NodeId(0), NodeId(3)]).unwrap().default_pose(None);
    assert_eq!(pose.iter().map(|n| n.visible).collect::<Vec<_>>(), [false, false, false, true]);
    assert_eq!(pose[2].world.translation.x, 3.);
    let subtree = h
        .select(&[NodeId(1)])
        .unwrap()
        .default_pose(Some(Affine3A::from_translation(Vec3::X * 10.)));
    assert!(subtree.iter().all(|n| n.visible));
    assert_eq!(subtree[1].world.translation.x, 12.);
}

#[test]
fn deep_chain_uses_no_recursive_walk() {
    let depth = 50_000;
    let mut nodes: Vec<_> = (1..depth).map(|i| node(&[i])).collect();
    nodes.push(node(&[]));
    let h = build(nodes).unwrap();
    assert!(h.nodes().iter().all(|node| node.subtree_end == depth));
    assert_eq!(
        h.select(&[NodeId(0)]).unwrap().entries().last(),
        Some((NodeId(depth - 1), Some(depth - 2)))
    );
}

#[test]
fn bindings_preserve_same_node_order_and_select_exact_subtree_ranges() {
    let h = build(vec![node(&[1, 4]), node(&[2, 3]), node(&[]), node(&[]), node(&[])]).unwrap();
    let mesh = |node, id| Binding {
        node: NodeId(node),
        resource: MeshId(id),
    };
    let entries = vec![mesh(4, 0), mesh(1, 2), mesh(0, 1), mesh(3, 1), mesh(1, 0)];
    let meshes = Bindings::new(&h, entries).unwrap();
    assert_eq!(meshes.for_node(NodeId(1)), &[mesh(1, 2), mesh(1, 0)]);
    assert_eq!(meshes.for_subtree(&h, NodeId(1)), &[mesh(1, 2), mesh(1, 0), mesh(3, 1)]);
    assert_eq!(meshes.for_subtree(&h, NodeId(0)), meshes.as_slice());
    assert!(meshes.for_subtree(&h, NodeId(2)).is_empty());
    assert_eq!(meshes.for_subtree(&h, NodeId(4)), &[mesh(4, 0)]);
    let view = h.select(&[NodeId(4), NodeId(1)]).unwrap();
    assert_eq!(
        meshes.for_prefab(view).copied().collect::<Vec<_>>(),
        [mesh(4, 0), mesh(1, 2), mesh(1, 0), mesh(3, 1)]
    );
    assert!(Bindings::<MeshId>::new(&h, vec![]).unwrap().for_subtree(&h, NodeId(0)).is_empty());
    assert_eq!(
        Bindings::new(&h, vec![mesh(5, 0)]).unwrap_err(),
        HierarchyError::MissingNode(NodeId(5))
    );
}

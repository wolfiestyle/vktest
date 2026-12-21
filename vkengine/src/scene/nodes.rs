//! Instance-local node edits. Evaluate before publishing to the flat scene.
use super::runtime::PrefabAsset;
use super::*;
use crate::model::NodeBindings;
use glam::Vec3;

#[cfg(test)]
thread_local! {
    pub(crate) static EVALUATED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeRef {
    pub instance: InstanceId,
    pub node: NodeId,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeState {
    pub local: LocalTransform,
    pub visible: bool,
    pub enabled: bool,
    pub world: Affine3A,
    pub effective_visible: bool,
    pub effective_enabled: bool,
}

impl NodeState {
    pub(super) fn root(world: Affine3A) -> Self {
        Self {
            local: LocalTransform::Matrix(world),
            world,
            visible: true,
            enabled: true,
            effective_visible: true,
            effective_enabled: true,
        }
    }
    fn draws(self) -> bool {
        self.effective_visible && self.effective_enabled
    }
}

pub(super) enum Edit {
    Root(Affine3A),
    Link(Option<Attachment>, Affine3A),
    RootVisible(bool),
    RootEnabled(bool),
    Inherit,
    Transform(NodeId, LocalTransform),
    Visibility(NodeId, bool),
    Enabled(NodeId, bool),
}

fn invalid(reason: &'static str) -> VkError {
    VkError::invalid_argument("prefab node", "node", reason)
}

fn slot(map: &NodeBindings, id: NodeId) -> VulkanResult<usize> {
    map.nodes[..map.authored_len]
        .iter()
        .position(|n| n.node == id)
        .ok_or_else(|| invalid("node outside this prefab"))
}

pub(super) fn initial_pose(asset: &PrefabAsset, transform: Affine3A) -> VulkanResult<Vec<NodeState>> {
    let Some(map) = &asset.scene.node_bindings else {
        return Ok(Vec::new());
    };
    let hierarchy = &asset.hierarchy.as_ref().ok_or_else(|| invalid("missing hierarchy"))?.hierarchy;
    let mut pose: Vec<_> = map
        .nodes
        .iter()
        .map(|link| {
            let data = &hierarchy.nodes()[link.node.0].data;
            NodeState {
                local: data.local,
                visible: data.visible,
                enabled: true,
                world: Affine3A::IDENTITY,
                effective_visible: true,
                effective_enabled: true,
            }
        })
        .collect();
    evaluate(map, &mut pose, NodeState::root(transform), &[])?;
    Ok(pose)
}

fn evaluate(map: &NodeBindings, pose: &mut [NodeState], root: NodeState, previous: &[NodeState]) -> VulkanResult<()> {
    debug_assert!(previous.is_empty() || previous.len() == pose.len());
    if !root.world.is_finite() {
        return Err(invalid("non-finite instance transform"));
    }
    for (i, link) in map.nodes.iter().enumerate() {
        let (before, current) = pose.split_at_mut(i);
        let node = &mut current[0];
        let old = previous.get(i);
        let moved = old.is_none_or(|prior| node.local != prior.local) || link.parent.is_some_and(|p| before[p].world != previous[p].world);
        let flags_changed = old.is_none_or(|prior| node.visible != prior.visible || node.enabled != prior.enabled)
            || link.visibility_parent.is_some_and(|p| {
                before[p].effective_visible != previous[p].effective_visible || before[p].effective_enabled != previous[p].effective_enabled
            });
        if !moved && !flags_changed {
            continue;
        }
        if moved {
            let parent = link.parent.map_or(root.world, |p| before[p].world);
            node.world = parent * node.local.to_affine();
            if !node.world.is_finite() {
                return Err(invalid("non-finite world transform"));
            }
        }
        node.effective_visible = node.visible
            && link
                .visibility_parent
                .map_or(root.effective_visible, |p| before[p].effective_visible);
        node.effective_enabled = node.enabled
            && link
                .visibility_parent
                .map_or(root.effective_enabled, |p| before[p].effective_enabled);
        #[cfg(test)]
        EVALUATED.set(EVALUATED.get() + 1);
    }
    Ok(())
}

pub(super) fn views(asset: &PrefabAsset, pose: &[NodeState], transform: Affine3A) -> VulkanResult<(Vec<Camera>, Vec<LightData>)> {
    let scene = &asset.scene;
    let Some(map) = &scene.node_bindings else {
        return asset.transformed(transform);
    };
    let mut cameras = Vec::with_capacity(scene.cameras.len());
    let mut lights = Vec::with_capacity(scene.lights.len());
    for (&slot, &camera) in map.cameras.iter().zip(&scene.cameras) {
        let node = &pose[slot];
        if node.effective_enabled {
            let mut camera = camera;
            if node.world.matrix3.determinant() == 0. {
                return Err(invalid("singular camera transform"));
            }
            camera.set_transform(node.world);
            if !camera.rotation.is_finite() {
                return Err(invalid("invalid camera rotation"));
            }
            cameras.push(camera);
        }
    }
    for (&slot, &light) in map.lights.iter().zip(&scene.lights) {
        let node = &pose[slot];
        if node.draws() {
            lights.push(LightData {
                pos: node.world.translation.into(),
                direction: node.world.transform_vector3(Vec3::NEG_Z).normalize_or_zero(),
                ..light
            });
        }
    }
    Ok((cameras, lights))
}

pub(super) fn update(
    scene: &mut Scene, placements: &mut Placements, opaque: &mut Option<mesh::OpaqueScene>, id: u64, edit: Edit,
) -> VulkanResult<()> {
    update_forest(scene, placements, opaque, [(id, edit)])
}

struct Pending {
    id: u64,
    parent: Option<Attachment>,
    root: NodeState,
    pose: Vec<NodeState>,
    cameras: Vec<Camera>,
    lights: Vec<LightData>,
}

fn target_state(target: Attachment, placement: &placement::Placement, root: NodeState, pose: &[NodeState]) -> VulkanResult<NodeState> {
    match target {
        Attachment::Root(_) => Ok(root),
        Attachment::Node(target) => {
            let map = placement
                .prefab
                .as_ref()
                .and_then(|p| p.asset.scene.node_bindings.as_deref())
                .ok_or_else(|| invalid("missing pose layout"))?;
            Ok(pose[slot(map, target.node)?])
        }
    }
}

// Each edit starts a disjoint tree. Validate every affected pose and view
// before changing links or flat arrays, including when detaching siblings.
pub(super) fn update_forest(
    scene: &mut Scene, placements: &mut Placements, opaque: &mut Option<mesh::OpaqueScene>, edits: impl IntoIterator<Item = (u64, Edit)>,
) -> VulkanResult<()> {
    let mut queue = Vec::new();
    for (id, edit) in edits {
        let parent = match edit {
            Edit::Link(parent, _) => parent,
            _ => placements.get(id)?.parent,
        };
        let inherited = if let Some(target) = parent {
            let p = placements.get(target.instance().id)?;
            target_state(target, p, p.root, p.prefab.as_ref().map_or(&[], |p| p.pose.as_slice()))?
        } else {
            NodeState::root(Affine3A::IDENTITY)
        };
        queue.push((id, edit, parent, inherited));
    }
    let mut changes = Vec::new();
    while let Some((id, edit, parent, inherited)) = queue.pop() {
        let p = placements.get(id)?;
        let Some(change) = Pending::stage(id, p, edit, parent, inherited)? else {
            continue;
        };
        for &child in &p.children {
            let target = placements.get(child)?.parent.expect("linked child");
            let state = target_state(target, p, change.root, &change.pose)?;
            let old = target_state(target, p, p.root, p.prefab.as_ref().map_or(&[], |p| p.pose.as_slice()))?;
            if (state.world, state.effective_visible, state.effective_enabled) != (old.world, old.effective_visible, old.effective_enabled)
            {
                queue.push((child, Edit::Inherit, Some(target), state));
            }
        }
        changes.push(change);
    }
    for change in changes {
        change.publish(scene, placements, opaque)?;
    }
    Ok(())
}

impl Pending {
    fn stage(
        id: u64, p: &placement::Placement, edit: Edit, parent: Option<Attachment>, inherited: NodeState,
    ) -> VulkanResult<Option<Self>> {
        let mut root = p.root;
        let prefab = p.prefab.as_ref();
        let map = prefab.and_then(|p| p.asset.scene.node_bindings.as_deref());
        let previous = prefab.map_or(&[][..], |p| p.pose.as_slice());
        let mut pose = previous.to_vec();
        let index = |node| slot(map.ok_or_else(|| invalid("missing pose layout"))?, node);
        match edit {
            Edit::Link(_, value) | Edit::Root(value) => root.local = LocalTransform::Matrix(value),
            Edit::RootVisible(value) => root.visible = value,
            Edit::RootEnabled(value) => root.enabled = value,
            Edit::Transform(node, value) => pose[index(node)?].local = value,
            Edit::Visibility(node, value) => pose[index(node)?].visible = value,
            Edit::Enabled(node, value) => pose[index(node)?].enabled = value,
            Edit::Inherit => {}
        }
        root.world = inherited.world * root.local.to_affine();
        root.effective_visible = inherited.effective_visible && root.visible;
        root.effective_enabled = inherited.effective_enabled && root.enabled;
        if root == p.root && pose == previous && parent == p.parent {
            return Ok(None);
        }
        if !root.world.is_finite() {
            return Err(invalid("non-finite instance transform"));
        }
        if let Some(map) = map {
            evaluate(map, &mut pose, root, if root == p.root { previous } else { &[] })?;
        } else {
            let _ = p.transforms(root.world)?;
        }
        let (cameras, lights) = if let Some(prefab) = prefab.filter(|_| root.effective_enabled) {
            let (cameras, mut lights) = views(&prefab.asset, &pose, root.world)?;
            if !root.effective_visible {
                lights.clear();
            }
            (cameras, lights)
        } else {
            (vec![], vec![])
        };
        Ok(Some(Self {
            id,
            parent,
            root,
            pose,
            cameras,
            lights,
        }))
    }
    fn publish(self, scene: &mut Scene, placements: &mut Placements, opaque: &mut Option<mesh::OpaqueScene>) -> VulkanResult<()> {
        let Self {
            id,
            parent,
            root,
            pose,
            cameras,
            lights,
        } = self;
        let old = placements.get(id)?.parent;
        if old != parent {
            if let Some(old) = old {
                placements.get_mut(old.instance().id)?.children.retain(|&child| child != id);
            }
            if let Some(new) = parent {
                placements.get_mut(new.instance().id)?.children.push(id);
            }
        }
        let p = placements.get_mut(id)?;
        let meshes = &mut scene.meshes[p.range()];
        let mut changed = false;
        if let Some(prefab) = &p.prefab
            && let Some(map) = &prefab.asset.scene.node_bindings
        {
            for (mesh, &slot) in meshes.iter_mut().zip(&map.meshes) {
                let node = pose[slot];
                if prefab.pose[slot].world != node.world {
                    mesh.renderer.model = node.world;
                    changed = true;
                }
                changed |= mesh.node_visible != node.draws();
                mesh.node_visible = node.draws();
            }
        } else {
            for (index, (mesh, world)) in meshes.iter_mut().zip(p.transforms(root.world)?).enumerate() {
                if root.world != p.root.world {
                    mesh.renderer.model = world;
                    changed = true;
                }
                let visible = root.draws() && p.source_visibility.as_ref().is_none_or(|values| values[index]);
                changed |= mesh.node_visible != visible;
                mesh.node_visible = visible;
            }
        }
        if changed && let Some(opaque) = opaque {
            opaque.check_instances = true;
        }
        p.root = root;
        p.parent = parent;
        if let Some(prefab) = &mut p.prefab {
            let counts = (cameras.len(), lights.len());
            scene.cameras.splice(prefab.cameras(), cameras);
            scene.lights.splice(prefab.lights(), lights);
            prefab.pose = pose;
            if counts != (prefab.camera_count, prefab.light_count) {
                placements.resize_views(id, counts.0, counts.1);
            }
        }
        Ok(())
    }
}

impl SceneRenderer {
    pub fn instances(&self, scene: SceneId) -> VulkanResult<impl Iterator<Item = InstanceId> + '_> {
        Ok(self.world(scene)?.placements.ids().map(move |id| InstanceId { scene, id }))
    }

    /// Borrow authored nodes in prefab preorder, omitting internal LOD copies.
    pub fn instance_nodes(&self, instance: InstanceId) -> VulkanResult<impl ExactSizeIterator<Item = (NodeRef, usize, &NodeState)> + '_> {
        let placement = self.world(instance.scene)?.placements.get(instance.id)?;
        let (links, pose) = match &placement.prefab {
            Some(p) if let Some(map) = &p.asset.scene.node_bindings => (&map.nodes[..map.authored_len], p.pose.as_slice()),
            _ => (&[][..], &[][..]),
        };
        Ok(links
            .iter()
            .zip(pose)
            .map(move |(link, state)| (NodeRef { instance, node: link.node }, link.depth, state)))
    }

    /// Read current local and inherited state. IDs are native document IDs.
    pub fn node_state(&self, target: NodeRef) -> VulkanResult<NodeState> {
        let placement = self.world(target.instance.scene)?.placements.get(target.instance.id)?;
        let prefab = placement.prefab.as_ref().ok_or_else(|| invalid("expected a prefab instance"))?;
        let map = prefab
            .asset
            .scene
            .node_bindings
            .as_ref()
            .ok_or_else(|| invalid("missing pose layout"))?;
        Ok(prefab.pose[slot(map, target.node)?])
    }

    pub(super) fn edit_node(&mut self, instance: InstanceId, edit: Edit) -> VulkanResult<()> {
        let (scene, placements, opaque) = self.scene_with_placements_mut(instance.scene)?;
        update(scene, placements, opaque, instance.id, edit)
    }

    pub fn set_node_transform(&mut self, target: NodeRef, local: LocalTransform) -> VulkanResult<()> {
        self.edit_node(target.instance, Edit::Transform(target.node, local))
    }

    /// Authored visibility suppresses meshes and lights. Cameras keep tracking the pose.
    pub fn set_node_visible(&mut self, target: NodeRef, visible: bool) -> VulkanResult<()> {
        self.edit_node(target.instance, Edit::Visibility(target.node, visible))
    }

    /// Disable all subtree outputs, including cameras, without changing authored visibility.
    pub fn set_node_enabled(&mut self, target: NodeRef, enabled: bool) -> VulkanResult<()> {
        self.edit_node(target.instance, Edit::Enabled(target.node, enabled))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vktest_shared::bindings::{Bindings, BoundHierarchy};
    use vktest_shared::hierarchy::{Hierarchy, PrefabId, SourceNode, SourceNodeId, SourcePrefab};

    #[test]
    fn group_edits_validate_the_entire_chain_before_publishing() -> VulkanResult<()> {
        let scene = SceneId {
            renderer: 0,
            model: None,
            index: 0,
        };
        let mut world = runtime::World::default();
        let mut group = || world.placements.append(0, vec![], Affine3A::IDENTITY, None);
        let root = group()?;
        let middle = group()?;
        let leaf = group()?;
        let link = |id, local| Edit::Link(Some(Attachment::Root(InstanceId { scene, id })), local);
        let edit = |world: &mut runtime::World, id, edit| update(&mut world.scene, &mut world.placements, &mut world.opaque, id, edit);
        let offset = Affine3A::from_translation(Vec3::X);
        edit(&mut world, middle, link(root, offset))?;
        edit(&mut world, leaf, link(middle, offset))?;
        edit(&mut world, root, Edit::RootVisible(false))?;
        assert!(!world.placements.get(leaf)?.root.effective_visible);
        assert!(world.placements.get(leaf)?.root.visible);
        let overflow = Affine3A::from_scale(Vec3::splat(f32::MAX));
        assert!(edit(&mut world, root, Edit::Root(overflow)).is_err());
        assert_eq!(world.placements.get(root)?.root.world, Affine3A::IDENTITY);
        assert_eq!(world.placements.get(middle)?.root.world, offset);
        assert_eq!(world.placements.get(leaf)?.root.world, offset * offset);
        edit(&mut world, middle, Edit::Link(None, offset))?;
        assert!(world.placements.get(root)?.children.is_empty());
        assert!(world.placements.get(leaf)?.root.effective_visible);
        Ok(())
    }

    #[test]
    fn propagates_only_to_dependent_nodes() {
        let hierarchy = Hierarchy::build(
            vec![
                SourceNode {
                    children: vec![SourceNodeId(1)],
                    ..Default::default()
                },
                SourceNode::default(),
                SourceNode::default(),
            ],
            vec![SourcePrefab {
                name: None,
                roots: vec![SourceNodeId(0), SourceNodeId(2)],
            }],
            None,
        )
        .unwrap();
        let bound = Arc::new(BoundHierarchy {
            cameras: Bindings::new(&hierarchy, vec![]).unwrap(),
            lights: Bindings::new(&hierarchy, vec![]).unwrap(),
            meshes: Bindings::new(&hierarchy, vec![]).unwrap(),
            hierarchy,
        });
        let map = Arc::new(NodeBindings::from_prefab(&bound, PrefabId(0)).unwrap());
        let asset = PrefabAsset {
            index: 0,
            roots: None,
            hierarchy: Some(bound),
            scene: crate::model::SceneData {
                node_bindings: Some(map.clone()),
                ..Default::default()
            },
        };
        let old = initial_pose(&asset, Affine3A::IDENTITY).unwrap();
        let mut pose = old.clone();
        EVALUATED.set(0);
        pose[0].visible = false;
        evaluate(&map, &mut pose, NodeState::root(Affine3A::IDENTITY), &old).unwrap();
        assert_eq!(EVALUATED.get(), 2);
        assert!(pose[1].visible && !pose[1].effective_visible);
        assert_eq!(pose[2], old[2]);
        let before = pose.clone();
        pose[1].local = LocalTransform::Matrix(Affine3A::from_translation(Vec3::X));
        evaluate(&map, &mut pose, NodeState::root(Affine3A::IDENTITY), &before).unwrap();
        assert_eq!(EVALUATED.get(), 3);
        assert_eq!(pose[1].world.translation.x, 1.);
        assert!(!pose[1].effective_visible);
    }
}

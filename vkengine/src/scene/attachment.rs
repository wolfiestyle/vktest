//! Runtime links are independent of immutable document topology.
use super::*;
use nodes::Edit;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Attachment {
    Root(InstanceId),
    Node(NodeRef),
}

impl Attachment {
    pub(super) fn instance(self) -> InstanceId {
        match self {
            Self::Root(id) => id,
            Self::Node(target) => target.instance,
        }
    }
}

impl From<NodeRef> for Attachment {
    fn from(target: NodeRef) -> Self {
        Self::Node(target)
    }
}

impl From<InstanceId> for Attachment {
    fn from(id: InstanceId) -> Self {
        Self::Root(id)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetachMode {
    KeepLocal,
    KeepWorld,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemovalPolicy {
    Recursive,
    /// Reparent direct children to the scene, preserving their world transforms.
    DetachChildren,
}

impl SceneRenderer {
    /// Create a grouping root with no authored nodes or render records.
    pub fn create_group(&mut self, scene: SceneId, local: Affine3A) -> VulkanResult<InstanceId> {
        self.world(scene)?;
        if !local.is_finite() {
            return Err(VkError::invalid_argument("create group", "local", "non-finite transform"));
        }
        let (data, placements, _) = self.scene_with_placements_mut(scene)?;
        let id = placements.append(data.meshes.len(), Vec::new(), local, None)?;
        Ok(InstanceId { scene, id })
    }

    /// Local and inherited state at the implicit root, before any authored nodes.
    pub fn instance_state(&self, instance: InstanceId) -> VulkanResult<NodeState> {
        Ok(self.world(instance.scene)?.placements.get(instance.id)?.root)
    }

    pub fn instance_parent(&self, instance: InstanceId) -> VulkanResult<Option<Attachment>> {
        Ok(self.world(instance.scene)?.placements.get(instance.id)?.parent)
    }

    pub fn set_instance_visible(&mut self, instance: InstanceId, visible: bool) -> VulkanResult<()> {
        self.world(instance.scene)?;
        self.edit_node(instance, Edit::RootVisible(visible))
    }

    pub fn set_instance_enabled(&mut self, instance: InstanceId, enabled: bool) -> VulkanResult<()> {
        self.world(instance.scene)?;
        self.edit_node(instance, Edit::RootEnabled(enabled))
    }

    /// Attach or reparent with a transform relative to a node or instance root.
    pub fn attach(&mut self, child: InstanceId, target: impl Into<Attachment>, local: Affine3A) -> VulkanResult<()> {
        let target = target.into();
        let mut ancestor = target.instance();
        if child.scene != ancestor.scene {
            return Err(VkError::invalid_argument(
                "attach",
                "target",
                "instances belong to different scenes",
            ));
        }
        loop {
            if ancestor == child {
                return Err(VkError::invalid_argument("attach", "target", "attachment cycle"));
            }
            let Some(parent) = self.instance_parent(ancestor)? else { break };
            ancestor = parent.instance();
        }
        self.edit_node(child, Edit::Link(Some(target), local))
    }

    pub fn detach(&mut self, child: InstanceId, mode: DetachMode) -> VulkanResult<()> {
        let root = self.instance_state(child)?;
        let local = match mode {
            DetachMode::KeepWorld => root.world,
            DetachMode::KeepLocal => root.local.to_affine(),
        };
        self.edit_node(child, Edit::Link(None, local))
    }

    pub fn remove_instance_with_policy(&mut self, instance: InstanceId, policy: RemovalPolicy) -> VulkanResult<()> {
        if policy == RemovalPolicy::DetachChildren {
            self.world(instance.scene)?;
            let (scene, placements, opaque) = self.scene_with_placements_mut(instance.scene)?;
            let edits = placements
                .get(instance.id)?
                .children
                .iter()
                .map(|&id| Ok((id, Edit::Link(None, placements.get(id)?.root.world))))
                .collect::<VulkanResult<Vec<_>>>()?;
            nodes::update_forest(scene, placements, opaque, edits)?;
        }
        self.remove_instance(instance)
    }
}

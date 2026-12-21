use super::runtime::PrefabInstance;
use crate::{VkError, VulkanResult};
use glam::Affine3A;
use std::ops::Range;

#[derive(Default)]
pub(super) struct Placements {
    entries: Vec<Placement>,
    next_id: u64,
}

pub(super) struct Placement {
    pub(super) prefab: Option<PrefabInstance>,
    pub(super) root: super::NodeState,
    pub(super) parent: Option<super::Attachment>,
    pub(super) children: Vec<u64>,
    // Legacy scene copies have no pose to reconstruct authored visibility.
    pub(super) source_visibility: Option<Vec<bool>>,
    id: u64,
    start: usize,
    local_transforms: Vec<Affine3A>,
}

impl Placement {
    pub(super) fn range(&self) -> Range<usize> {
        self.start..self.start + self.local_transforms.len()
    }

    pub(super) fn transforms(&self, transform: Affine3A) -> VulkanResult<impl ExactSizeIterator<Item = Affine3A> + '_> {
        world_transforms(transform, &self.local_transforms)
    }
}

impl Placements {
    pub(super) fn ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.entries.iter().map(|entry| entry.id)
    }

    pub(super) fn original_len(&self, scene_len: usize) -> usize {
        self.entries.first().map_or(scene_len, |placement| placement.start)
    }

    pub(super) fn append(
        &mut self, start: usize, local_transforms: Vec<Affine3A>, transform: Affine3A, prefab: Option<PrefabInstance>,
    ) -> VulkanResult<u64> {
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or(VkError::PlacementIdsExhausted)?;
        self.entries.push(Placement {
            prefab,
            root: super::NodeState::root(transform),
            parent: None,
            children: Vec::new(),
            source_visibility: None,
            id,
            start,
            local_transforms,
        });
        Ok(id)
    }

    fn index(&self, id: u64) -> VulkanResult<usize> {
        self.entries
            .binary_search_by_key(&id, |placement| placement.id)
            .map_err(|_| VkError::invalid_argument("scene placement lookup", "id", "unknown scene placement"))
    }

    pub(super) fn get(&self, id: u64) -> VulkanResult<&Placement> {
        Ok(&self.entries[self.index(id)?])
    }

    pub(super) fn get_mut(&mut self, id: u64) -> VulkanResult<&mut Placement> {
        let index = self.index(id)?;
        Ok(&mut self.entries[index])
    }

    pub(super) fn resize_views(&mut self, id: u64, cameras: usize, lights: usize) {
        let index = self.index(id).expect("validated instance");
        let (before, after) = self.entries.split_at_mut(index + 1);
        let current = before[index].prefab.as_mut().expect("validated prefab");
        for next in after.iter_mut().filter_map(|p| p.prefab.as_mut()) {
            next.camera_start = next.camera_start - current.camera_count + cameras;
            next.light_start = next.light_start - current.light_count + lights;
        }
        current.camera_count = cameras;
        current.light_count = lights;
    }

    pub(super) fn remove(&mut self, id: u64) -> VulkanResult<Range<usize>> {
        let index = self.index(id)?;
        let removed = self.entries.remove(index);
        if let Some(parent) = removed.parent {
            self.get_mut(parent.instance().id)?.children.retain(|&child| child != id);
        }
        let range = removed.range();
        for placement in &mut self.entries[index..] {
            placement.start -= range.len();
            if let (Some(old), Some(next)) = (&removed.prefab, &mut placement.prefab) {
                next.camera_start -= old.camera_count;
                next.light_start -= old.light_count;
            }
        }
        Ok(range)
    }
}

pub(super) fn world_transforms(
    transform: Affine3A, local_transforms: &[Affine3A],
) -> VulkanResult<impl ExactSizeIterator<Item = Affine3A> + '_> {
    let transforms = local_transforms.iter().map(move |&local| transform * local);
    if !transform.is_finite() || transforms.clone().any(|world| !world.is_finite()) {
        return Err(VkError::invalid_argument(
            "scene placement",
            "transform",
            "placement and resulting world transforms must be finite",
        ));
    }
    Ok(transforms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn exhausted_placement_ids_leave_the_placement_list_unchanged() {
        let mut placements = Placements {
            next_id: u64::MAX - 1,
            ..Default::default()
        };
        let last = placements.append(0, vec![Affine3A::IDENTITY], Affine3A::IDENTITY, None).unwrap();
        assert!(matches!(
            placements.append(1, vec![Affine3A::IDENTITY], Affine3A::IDENTITY, None),
            Err(VkError::PlacementIdsExhausted)
        ));
        assert_eq!(placements.entries.len(), 1);
        assert_eq!(placements.get(last).unwrap().range(), 0..1);
    }

    #[test]
    fn removing_placements_keeps_other_ids_and_scene_order() {
        let mut placements = Placements::default();
        let first = placements.append(4, vec![Affine3A::IDENTITY; 2], Affine3A::IDENTITY, None).unwrap();
        let middle = placements.append(6, vec![Affine3A::IDENTITY; 3], Affine3A::IDENTITY, None).unwrap();
        let last = placements.append(9, vec![Affine3A::IDENTITY], Affine3A::IDENTITY, None).unwrap();
        assert_eq!(placements.original_len(10), 4);
        assert_eq!(placements.remove(middle).unwrap(), 6..9);
        assert_eq!(placements.get(first).unwrap().range(), 4..6);
        assert_eq!(placements.get(last).unwrap().range(), 6..7);
        assert!(placements.get(middle).is_err());
        assert!(placements.remove(middle).is_err());
        assert_eq!(placements.remove(first).unwrap(), 4..6);
        assert_eq!(placements.get(last).unwrap().range(), 4..5);
        assert_eq!(placements.original_len(5), 4);
        assert_eq!(placements.remove(last).unwrap(), 4..5);
        assert_eq!(placements.original_len(4), 4);
        let next = placements.append(4, vec![Affine3A::IDENTITY], Affine3A::IDENTITY, None).unwrap();
        assert!(next > last);
    }

    #[test]
    fn placement_transform_preserves_relative_mesh_transforms() {
        let mut placements = Placements::default();
        let id = placements
            .append(
                0,
                vec![Affine3A::IDENTITY, Affine3A::from_translation(Vec3::X)],
                Affine3A::IDENTITY,
                None,
            )
            .unwrap();
        let placement = placements.get(id).unwrap();
        let transform = Affine3A::from_translation(Vec3::Y) * Affine3A::from_scale(Vec3::splat(2.0));
        let positions: Vec<_> = placement
            .transforms(transform)
            .unwrap()
            .map(|world| world.transform_point3(Vec3::ZERO))
            .collect();
        assert_eq!(positions, [Vec3::Y, 2.0 * Vec3::X + Vec3::Y]);
        assert!(placement.transforms(Affine3A::from_translation(Vec3::splat(f32::NAN))).is_err());

        let large_local = [Affine3A::from_translation(Vec3::splat(f32::MAX))];
        assert!(world_transforms(transform, &large_local).is_err());
    }
}

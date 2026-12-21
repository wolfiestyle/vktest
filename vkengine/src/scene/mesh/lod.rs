//! Camera visibility for opaque and masked draws. Probe records stay immutable.
use super::*;

pub(super) struct LodViews {
    pub(super) current: Option<Arc<VkBuffer>>,
    // Record indices differ from scene indices when a mesh contains only blends.
    grouped: Vec<usize>,
    desired: Vec<bool>,
    slots: Vec<Slot>,
}

struct Slot {
    records: Arc<VkBuffer>,
    // A reusable slot may be several switches behind the current camera.
    enabled: Vec<bool>,
}

impl LodViews {
    fn new(scene: &Scene, instances: &[OpaqueInstance]) -> Self {
        let mut member = vec![false; scene.meshes.len()];
        for group in scene.lod_groups() {
            for level in &group.levels {
                for &index in &level.instances {
                    member[index] = true;
                }
            }
        }
        let grouped: Vec<_> = instances
            .iter()
            .enumerate()
            .filter_map(|(i, instance)| member[instance.mesh_index].then_some(i))
            .collect();
        Self {
            current: None,
            desired: vec![false; grouped.len()],
            grouped,
            slots: Vec::new(),
        }
    }

    fn select(
        &mut self, engine: &VulkanEngine, scene: &Scene, instances: &[OpaqueInstance], draws: &[(u32, u32)], base: &Arc<VkBuffer>,
    ) -> VulkanResult<Arc<VkBuffer>> {
        let mut full_detail = true;
        for (&index, desired) in self.grouped.iter().zip(&mut self.desired) {
            let instance = &instances[index];
            let mesh = &scene.meshes[instance.mesh_index];
            *desired = mesh.is_visible() && mesh.lod_visible;
            full_detail &= *desired == instance.enabled;
        }
        if full_detail {
            return Ok(base.clone());
        }
        // An exact match can be shared even while earlier frames still use it.
        if let Some(slot) = self.slots.iter().find(|slot| slot.enabled == self.desired) {
            return Ok(slot.records.clone());
        }
        // Frame payloads retain each buffer until completion. Preparation can
        // precede retirement, so grow lazily when every previous slot is busy.
        let index = match self.slots.iter().position(|slot| Arc::strong_count(&slot.records) == 1) {
            Some(index) => index,
            None => {
                let records = OpaqueLayout::upload_records(engine, instances, draws)?;
                self.slots.push(Slot {
                    records,
                    enabled: self.grouped.iter().map(|&i| instances[i].enabled).collect(),
                });
                self.slots.len() - 1
            }
        };
        let slot = &mut self.slots[index];
        let mut mapped = Arc::get_mut(&mut slot.records).unwrap().map()?;
        patch(&self.grouped, &mut slot.enabled, &self.desired, |offset, value| {
            mapped.write_bytes(bytemuck::bytes_of(&value), offset);
        });
        Ok(slot.records.clone())
    }
}

fn patch(grouped: &[usize], enabled: &mut [bool], desired: &[bool], mut write: impl FnMut(usize, f32)) {
    for ((&index, old), &new) in grouped.iter().zip(enabled).zip(desired) {
        if *old != new {
            write(MeshFrameUpload::enabled_offset(index), u32::from(new) as f32);
            *old = new;
        }
    }
}

impl OpaqueScene {
    pub(in crate::scene) fn select_lods(&mut self, engine: &VulkanEngine, scene: &Scene, changed: bool) -> VulkanResult<()> {
        let Some(layout) = &mut self.layout else { return Ok(()) };
        let lod = layout.lod.get_or_insert_with(|| LodViews::new(scene, &layout.instances));
        if changed || lod.current.is_none() {
            // Release our reference before checking for exclusive access. A failed
            // allocation or map leaves the selection invalid for the next frame.
            lod.current = None;
            lod.current = Some(lod.select(engine, scene, &layout.instances, &layout.draw_records, &layout.records)?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_only_flags_that_differ_in_the_reused_slot() {
        // The ungrouped record at index 1 must never be touched.
        let grouped = [0, 2, 3];
        let mut slot = [true, false, false];
        let mut writes = Vec::new();
        let mut apply = |desired: [bool; 3]| {
            patch(&grouped, &mut slot, &desired, |offset, value| writes.push((offset, value)));
            std::mem::take(&mut writes)
        };
        let flag = MeshFrameUpload::enabled_offset;
        assert_eq!(apply([false, true, false]), [(flag(0), 0.), (flag(2), 1.)]);
        assert!(apply([false, true, false]).is_empty());
        assert_eq!(apply([false, false, true]), [(flag(2), 0.), (flag(3), 1.)]);
        assert_eq!(apply([false; 3]), [(flag(3), 0.)]);
        assert_eq!(apply([true, false, false]), [(flag(0), 1.)]);
    }
}

#[cfg(all(test, feature = "winit", any(target_os = "windows", target_os = "linux")))]
mod gpu_test;

use crate::texture::TextureStorage;
use crate::{CreateFromInfo, Texture, VkError, VkOwned, VulkanDevice, VulkanResult};
use ash::vk;
use std::collections::{HashMap, HashSet, hash_map::Entry};
use std::slice;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy)]
pub(crate) struct TableCapacity {
    images: u32,
    samplers: u32,
}

impl TableCapacity {
    pub(crate) fn for_device(
        dynamic_indexing: bool, features: &vk::PhysicalDeviceVulkan12Features<'_>,
        limits: &vk::PhysicalDeviceDescriptorIndexingProperties<'_>, max_per_set: u32,
    ) -> Result<Self, &'static str> {
        for (supported, reason) in [
            (dynamic_indexing, "missing shaderSampledImageArrayDynamicIndexing"),
            (features.runtime_descriptor_array != vk::FALSE, "missing runtimeDescriptorArray"),
            (
                features.descriptor_binding_sampled_image_update_after_bind != vk::FALSE,
                "missing descriptorBindingSampledImageUpdateAfterBind",
            ),
            (
                features.descriptor_binding_partially_bound != vk::FALSE,
                "missing descriptorBindingPartiallyBound",
            ),
            (
                features.descriptor_binding_update_unused_while_pending != vk::FALSE,
                "missing descriptorBindingUpdateUnusedWhilePending",
            ),
        ] {
            if !supported {
                return Err(reason);
            }
        }

        // Reserve room for the other mesh bindings, including IBL and the transmission snapshot.
        let resources = limits
            .max_per_stage_update_after_bind_resources
            .saturating_sub(12)
            .min(limits.max_update_after_bind_descriptors_in_all_pools)
            // Some portability drivers require the total to be strictly below this limit.
            .min(max_per_set.saturating_sub(1));
        let samplers = 256
            .min(limits.max_per_stage_descriptor_update_after_bind_samplers.saturating_sub(4))
            .min(limits.max_descriptor_set_update_after_bind_samplers.saturating_sub(4))
            .min(resources / 8);
        let images = 4096
            .min(limits.max_per_stage_descriptor_update_after_bind_sampled_images.saturating_sub(4))
            .min(limits.max_descriptor_set_update_after_bind_sampled_images.saturating_sub(4))
            .min(resources - samplers);
        (images >= 2 && samplers >= 2)
            .then_some(Self { images, samplers })
            .ok_or("descriptor limits are too low for the required texture table")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TextureSlot {
    pub(super) image: u32,
    pub(super) sampler: u32,
    // Only the first reference in a lease writes and releases the image descriptor.
    owns_image: bool,
}

struct Slots {
    images: Vec<u32>,
    sampler_slots: Vec<u32>,
    samplers: HashMap<vk::Sampler, (u32, usize)>,
}

impl Slots {
    fn new(capacity: TableCapacity) -> Self {
        Self {
            images: (0..capacity.images).rev().collect(),
            sampler_slots: (0..capacity.samplers).rev().collect(),
            samplers: HashMap::new(),
        }
    }

    fn reserve(&mut self, images: &[vk::DescriptorImageInfo]) -> VulkanResult<Vec<TextureSlot>> {
        let mut views = images
            .iter()
            .map(|image| ((image.image_view, image.image_layout), None))
            .collect::<HashMap<_, _>>();
        let new_samplers = images
            .iter()
            .map(|image| image.sampler)
            .filter(|sampler| !self.samplers.contains_key(sampler))
            .collect::<HashSet<_>>();
        if views.len() > self.images.len() || new_samplers.len() > self.sampler_slots.len() {
            return Err(VkError::BindlessTextureTableFull {
                requested_images: views.len(),
                requested_samplers: new_samplers.len(),
                free_images: self.images.len(),
                free_samplers: self.sampler_slots.len(),
            });
        }
        Ok(images
            .iter()
            .map(|image| {
                let (sampler, users) = match self.samplers.entry(image.sampler) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => entry.insert((self.sampler_slots.pop().unwrap(), 0)),
                };
                *users += 1;
                let slot = views.get_mut(&(image.image_view, image.image_layout)).unwrap();
                TextureSlot {
                    owns_image: slot.is_none(),
                    image: *slot.get_or_insert_with(|| self.images.pop().unwrap()),
                    sampler: *sampler,
                }
            })
            .collect())
    }

    fn release(&mut self, slots: &[TextureSlot], samplers: &[vk::Sampler]) {
        for (slot, sampler) in slots.iter().zip(samplers) {
            if slot.owns_image {
                self.images.push(slot.image);
            }
            let Entry::Occupied(mut entry) = self.samplers.entry(*sampler) else {
                unreachable!("a slot lease retains its sampler");
            };
            let (_, users) = entry.get_mut();
            *users -= 1;
            if *users == 0 {
                self.sampler_slots.push(entry.remove().0);
            }
        }
    }
}

pub(crate) struct TextureTable {
    pool: VkOwned<vk::DescriptorPool>,
    layout: VkOwned<vk::DescriptorSetLayout>,
    set: vk::DescriptorSet,
    slots: Mutex<Slots>,
    pub(super) defaults: [TextureSlot; 2],
    _default_textures: [Arc<TextureStorage>; 2],
}

impl TextureTable {
    pub(crate) fn new(device: &Arc<VulkanDevice>, defaults: [&Texture; 2]) -> VulkanResult<Arc<Self>> {
        let device_info = device.dev_info();
        let capacity = device_info.bindless_capacity()?;
        let binding_types = [vk::DescriptorType::SAMPLER, vk::DescriptorType::SAMPLED_IMAGE];
        let counts = [capacity.samplers, capacity.images];
        let bindings = std::array::from_fn::<_, 2, _>(|index| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(index as u32)
                .descriptor_type(binding_types[index])
                .descriptor_count(counts[index])
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        });
        let flags = [vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING; 2];
        let mut binding_flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bindings)
            .push_next(&mut binding_flags);
        let mut support = vk::DescriptorSetLayoutSupport::default();
        // SAFETY: The layout description and its chained flags are live.
        unsafe { device.get_descriptor_set_layout_support(&layout_info, &mut support) };
        if support.supported == vk::FALSE {
            return Err(VkError::BindlessMaterialsUnsupported {
                device: device_info.name.clone(),
                reason: "driver rejected the shared material descriptor layout",
            });
        }

        let pool_sizes = std::array::from_fn::<_, 2, _>(|index| vk::DescriptorPoolSize {
            ty: binding_types[index],
            descriptor_count: counts[index],
        });
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: The layout features are enabled on this device and the pool covers one full set.
        let mut layout = unsafe { layout_info.create_owned(device) }?;
        let mut pool = unsafe { pool_info.create_owned(device) }?;
        let set = unsafe { pool.allocate_sets(&[*layout]) }?[0];
        layout.set_debug_name("Shared material texture layout");
        pool.set_debug_name("Shared material texture pool");
        device.debug(|debug| unsafe { debug.set_object_name(set, "Shared material textures") });
        let default_images = defaults.map(Texture::info);
        let mut slots = Slots::new(capacity);
        let default_slots = slots.reserve(&default_images)?;
        Self::write(device, set, &default_images, &default_slots, &mut HashSet::new());
        tracing::debug!(
            images = capacity.images,
            samplers = capacity.samplers,
            "Created shared material texture table"
        );
        Ok(Arc::new(Self {
            pool,
            layout,
            set,
            slots: Mutex::new(slots),
            defaults: [default_slots[0], default_slots[1]],
            _default_textures: defaults.map(|texture| texture.storage.clone()),
        }))
    }

    pub(crate) fn layout(&self) -> vk::DescriptorSetLayout {
        *self.layout
    }

    pub(crate) fn set(&self) -> vk::DescriptorSet {
        self.set
    }

    pub(super) fn device(&self) -> &Arc<VulkanDevice> {
        self.pool.device()
    }

    /// # Safety
    /// Images and samplers must be valid on this device. Keep their resources alive until
    /// the returned lease and any commands using it are dropped.
    pub(super) unsafe fn allocate(self: &Arc<Self>, images: &[vk::DescriptorImageInfo]) -> VulkanResult<TextureSlots> {
        let mut slots = self.slots.lock().unwrap();
        let mut existing_samplers = images
            .iter()
            .map(|image| image.sampler)
            .filter(|sampler| slots.samplers.contains_key(sampler))
            .collect();
        let entries = slots.reserve(images)?;
        Self::write(self.pool.device(), self.set, images, &entries, &mut existing_samplers);
        Ok(TextureSlots {
            table: Arc::clone(self),
            entries,
            samplers: images.iter().map(|image| image.sampler).collect(),
        })
    }

    fn write(
        device: &VulkanDevice, set: vk::DescriptorSet, images: &[vk::DescriptorImageInfo], slots: &[TextureSlot],
        written_samplers: &mut HashSet<vk::Sampler>,
    ) {
        let mut writes = Vec::with_capacity(slots.len());
        for (info, slot) in images.iter().zip(slots) {
            let write = vk::WriteDescriptorSet::default().dst_set(set).image_info(slice::from_ref(info));
            if slot.owns_image {
                writes.push(
                    write
                        .dst_binding(1)
                        .dst_array_element(slot.image)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE),
                );
            }
            if written_samplers.insert(info.sampler) {
                writes.push(
                    write
                        .dst_binding(0)
                        .dst_array_element(slot.sampler)
                        .descriptor_type(vk::DescriptorType::SAMPLER),
                );
            }
        }
        // SAFETY: The new slots are exclusively reserved and have no live leases referencing
        // them. Updates are serialized under the table lock, or occur before sharing the set.
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }
}

impl std::fmt::Debug for TextureTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextureTable").field("set", &self.set).finish_non_exhaustive()
    }
}

pub(super) struct TextureSlots {
    pub(super) table: Arc<TextureTable>,
    pub(super) entries: Vec<TextureSlot>,
    samplers: Vec<vk::Sampler>,
}

impl Drop for TextureSlots {
    fn drop(&mut self) {
        self.table.slots.lock().unwrap().release(&self.entries, &self.samplers);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn requires_bindless_features_and_enough_descriptor_slots() {
        let mut features = vk::PhysicalDeviceVulkan12Features::default()
            .runtime_descriptor_array(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_update_unused_while_pending(true);
        let limits = vk::PhysicalDeviceDescriptorIndexingProperties::default()
            .max_update_after_bind_descriptors_in_all_pools(4096)
            .max_per_stage_update_after_bind_resources(4096)
            .max_per_stage_descriptor_update_after_bind_sampled_images(4096)
            .max_descriptor_set_update_after_bind_sampled_images(4096)
            .max_per_stage_descriptor_update_after_bind_samplers(128)
            .max_descriptor_set_update_after_bind_samplers(128);
        assert!(TableCapacity::for_device(true, &features, &limits, 1024).is_ok());
        assert!(matches!(
            TableCapacity::for_device(true, &features, &limits, 2),
            Err("descriptor limits are too low for the required texture table")
        ));
        features.descriptor_binding_update_unused_while_pending = vk::FALSE;
        assert!(matches!(
            TableCapacity::for_device(true, &features, &limits, 1024),
            Err("missing descriptorBindingUpdateUnusedWhilePending")
        ));
    }

    #[test]
    fn repeated_views_share_one_image_slot_per_lease_with_independent_samplers() {
        let mut slots = Slots::new(TableCapacity { images: 100, samplers: 2 });
        let images = (0..10_000)
            .map(|i| {
                vk::DescriptorImageInfo::default()
                    .image_view(vk::ImageView::from_raw(1 + i % 100))
                    .sampler(vk::Sampler::from_raw(1 + (i / 100) % 2))
            })
            .collect::<Vec<_>>();
        let entries = slots.reserve(&images).unwrap();
        assert_eq!(entries.iter().filter(|entry| entry.owns_image).count(), 100);
        assert_eq!(entries[0].image, entries[100].image);
        assert_ne!(entries[0].sampler, entries[100].sampler);
        assert!(slots.images.is_empty());
        let samplers = images.iter().map(|image| image.sampler).collect::<Vec<_>>();
        slots.release(&entries, &samplers);
        assert_eq!(slots.images.len(), 100);
        assert_eq!(slots.images.iter().collect::<HashSet<_>>().len(), 100);
        assert_eq!(slots.sampler_slots.len(), 2);
        assert!(slots.samplers.is_empty());
    }

    #[test]
    fn reserves_whole_batches_and_reuses_slots_after_last_release() {
        let mut slots = Slots::new(TableCapacity { images: 3, samplers: 2 });
        let shared = vk::Sampler::from_raw(1);
        let second = vk::Sampler::from_raw(2);
        let third = vk::Sampler::from_raw(3);
        let image = |sampler: vk::Sampler| {
            vk::DescriptorImageInfo::default()
                .image_view(vk::ImageView::from_raw(sampler.as_raw()))
                .sampler(sampler)
        };
        let first_model = slots.reserve(&[image(shared), image(second)]).unwrap();

        assert!(matches!(
            slots.reserve(&[image(shared), image(second)]),
            Err(VkError::BindlessTextureTableFull {
                requested_images: 2,
                requested_samplers: 0,
                free_images: 1,
                free_samplers: 0,
            })
        ));
        let placed_model = slots.reserve(&[image(shared)]).unwrap();
        assert_eq!(placed_model[0].sampler, first_model[0].sampler);

        slots.release(&first_model[..1], &[shared]);
        assert!(matches!(
            slots.reserve(&[image(third)]),
            Err(VkError::BindlessTextureTableFull {
                requested_images: 1,
                requested_samplers: 1,
                free_images: 1,
                free_samplers: 0,
            })
        ));
        assert_eq!(slots.images.len(), 1);
        slots.release(&placed_model, &[shared]);
        let replacement = slots.reserve(&[image(third)]).unwrap();
        assert_eq!(replacement[0].image, placed_model[0].image);
        assert_eq!(replacement[0].sampler, first_model[0].sampler);
    }
}

use super::bindless::{TextureSlot, TextureSlots};
use crate::model::TextureId;
use crate::renderer::{BindlessDraw, MaterialUvTransforms};
use crate::{Texture, VkBuffer, VkError, VulkanEngine, VulkanResult};
use ash::vk;
use std::sync::Arc;
use bytemuck::{Pod, Zeroable};
use std::collections::HashSet;

/// GPU resources backing an uploaded model's material bindings.
pub(super) struct ModelResources {
    slots: TextureSlots,
    records: VkBuffer,
    missing_textures: HashSet<TextureId>,
    pub(super) _textures: Vec<Texture>,
}

// Matches BindlessMaterial in mesh_material.inc.glsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BindlessMaterial {
    uv_transforms: MaterialUvTransforms,
    image_indices: [u32; 8],
    sampler_indices: [u32; 8],
}

const _: () = {
    assert!(std::mem::offset_of!(BindlessMaterial, image_indices) == 224);
    assert!(std::mem::offset_of!(BindlessMaterial, sampler_indices) == 256);
    assert!(size_of::<BindlessMaterial>() == 288);
};

pub(super) struct MaterialBindings {
    pub uv_transforms: MaterialUvTransforms,
    pub textures: [Option<TextureId>; 7],
}

impl ModelResources {
    pub(super) fn new(
        engine: &VulkanEngine, textures: Vec<Texture>, bindings: &[MaterialBindings], missing_textures: HashSet<TextureId>,
    ) -> VulkanResult<Self> {
        let table = &engine.bindless_materials;
        if bindings.len() > engine.device().dev_info().max_storage_buffer_range as usize / size_of::<BindlessMaterial>() {
            return Err(VkError::invalid_argument(
                "model material upload",
                "bindings",
                "bindless material records exceed maxStorageBufferRange",
            ));
        }
        let mut indices = vec![None; textures.len()];
        let mut images = Vec::new();
        for id in bindings.iter().flat_map(|binding| binding.textures.into_iter().flatten()) {
            if indices[id.0].is_none() {
                indices[id.0] = Some(images.len());
                images.push(textures[id.0].info());
            }
        }
        // SAFETY: These textures were uploaded on this engine. ModelResources owns both
        // the textures and the lease and is retained by recorded draws.
        let slots = unsafe { table.allocate(&images) }?;
        let [white, normal] = table.defaults;
        let defaults = [white, white, normal, white, white, white, white];
        let records = bindings
            .iter()
            .map(|binding| {
                let texture_slots: [TextureSlot; 7] = std::array::from_fn(|index| {
                    binding.textures[index].map_or(defaults[index], |id| slots.entries[indices[id.0].unwrap()])
                });
                let mut record = BindlessMaterial {
                    uv_transforms: binding.uv_transforms,
                    image_indices: [0; 8],
                    sampler_indices: [0; 8],
                };
                for (index, slot) in texture_slots.into_iter().enumerate() {
                    record.image_indices[index] = slot.image;
                    record.sampler_indices[index] = slot.sampler;
                }
                record
            })
            .collect::<Vec<_>>();
        let mut records = engine
            .device()
            .create_buffer_from_data(&records, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        records.set_debug_name("Bindless model materials");
        Ok(Self { slots, records, missing_textures, _textures: textures })
    }

    pub(super) fn belongs_to(&self, engine: &VulkanEngine) -> bool {
        Arc::ptr_eq(self.slots.table.device(), engine.device())
    }

    pub(super) fn bindless_draw(&self) -> BindlessDraw<'_> {
        BindlessDraw {
            set: self.slots.table.set(),
            records: &self.records,
        }
    }

    pub(super) fn texture_is_missing(&self, id: TextureId) -> bool {
        self.missing_textures.contains(&id)
    }
}

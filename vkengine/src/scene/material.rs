use crate::model::TextureId;
use crate::renderer::MaterialUvTransforms;
use crate::{CreateFromInfo, Texture, VkBuffer, VkError, VkOwned, VulkanEngine, VulkanResult};
use ash::vk;
use std::collections::HashSet;

/// GPU resources backing an uploaded model's material bindings.
pub struct ModelResources {
    desc_pool: VkOwned<vk::DescriptorPool>,
    _uv_transforms: VkBuffer,
    _default_textures: [std::sync::Arc<crate::texture::TextureStorage>; 2],
    _additional_textures: Vec<Texture>,
    missing_textures: HashSet<TextureId>,
    pub textures: Vec<Texture>,
    pub material_desc: Vec<vk::DescriptorSet>,
}

pub(crate) struct MaterialBindings<'a> {
    pub name: &'a str,
    pub uv_transforms: MaterialUvTransforms,
    pub textures: [Option<TextureId>; 6],
}

impl ModelResources {
    pub(crate) fn new(
        engine: &VulkanEngine, textures: Vec<Texture>, bindings: &[MaterialBindings<'_>], missing_textures: HashSet<TextureId>,
    ) -> VulkanResult<Self> {
        let device = engine.device();
        let count = u32::try_from(bindings.len())
            .map_err(|_| VkError::invalid_argument("model material upload", "bindings", "too many model materials"))?;
        let image_count = count.checked_mul(6).ok_or(VkError::invalid_argument(
            "model material upload",
            "bindings",
            "too many model material texture bindings",
        ))?;
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: image_count,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: count,
            },
        ];
        let info = vk::DescriptorPoolCreateInfo::default().max_sets(count).pool_sizes(&pool_sizes);
        // SAFETY: The local pool sizes cover every binding of every material set.
        let mut desc_pool = unsafe { info.create_owned(device) }?;
        desc_pool.set_debug_name("Model materials pool");
        let layouts = vec![engine.pbr_desc_layout(); bindings.len()];
        // SAFETY: The layouts belong to the same device and the fresh pool is exclusively accessed.
        let material_desc = unsafe { desc_pool.allocate_sets(&layouts) }?;

        let transform_size = size_of::<MaterialUvTransforms>() as vk::DeviceSize;
        let stride = transform_size.next_multiple_of(device.dev_info().min_uniform_buffer_offset_alignment);
        let buffer_size = stride.checked_mul(u64::from(count)).ok_or(VkError::invalid_argument(
            "model material upload",
            "bindings",
            "model material UV buffer is too large",
        ))?;
        let stride_bytes = usize::try_from(stride)
            .map_err(|_| VkError::invalid_argument("model material upload", "bindings", "model material UV buffer is too large"))?;
        if usize::try_from(buffer_size).is_err() {
            return Err(VkError::invalid_argument(
                "model material upload",
                "bindings",
                "model material UV buffer is too large",
            ));
        }
        let mut uv_transforms = device.allocate_cpu_buffer(buffer_size, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        {
            let mut mapped = uv_transforms.map()?;
            for (index, binding) in bindings.iter().enumerate() {
                mapped.write_bytes(bytemuck::bytes_of(&binding.uv_transforms), index * stride_bytes);
            }
        }
        for (index, (binding, &descriptor)) in bindings.iter().zip(&material_desc).enumerate() {
            let transform_info = vk::DescriptorBufferInfo {
                buffer: uv_transforms.handle(),
                offset: index as u64 * stride,
                range: transform_size,
            };
            let images = binding.textures.map(|id| id.map(|id| &textures[id.0].info));
            // SAFETY: This set was allocated above with the engine's PBR layout and has
            // never been bound. Model upload creates these sampled textures and their
            // samplers on this device. This owner retains the pool, textures, defaults,
            // and uniform buffer. Its aligned stride keeps each uniform range in bounds.
            unsafe { engine.write_pbr_descriptors(descriptor, images, &transform_info) };
            device.debug(|d| unsafe { d.set_object_name(descriptor, &format!("Descriptor material {}", binding.name)) });
        }
        Ok(Self {
            desc_pool,
            _uv_transforms: uv_transforms,
            _default_textures: [engine.default_texture().storage.clone(), engine.default_normalmap().storage.clone()],
            _additional_textures: Vec::new(),
            missing_textures,
            textures,
            material_desc,
        })
    }

    #[cfg(feature = "gltf")]
    pub(crate) fn hide_additional_textures(&mut self, count: usize) {
        self._additional_textures = self.textures.split_off(count);
    }

    pub(super) fn belongs_to(&self, engine: &VulkanEngine) -> bool {
        std::sync::Arc::ptr_eq(self.desc_pool.device(), engine.device())
    }

    pub(super) fn texture_is_missing(&self, id: TextureId) -> bool {
        self.missing_textures.contains(&id)
    }

    pub fn desc_pool(&self) -> vk::DescriptorPool {
        *self.desc_pool
    }
}

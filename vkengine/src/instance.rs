use crate::debug::DebugUtilsInstance;
use crate::types::*;
use crate::window_surface;
use ash::vk;
use ash::{ext, khr};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::collections::BTreeSet;
use std::convert::identity;
use std::ffi::{CStr, CString};
#[cfg(debug_assertions)]
use std::mem::ManuallyDrop;
#[cfg(feature = "scene")]
use std::num::NonZeroU32;

const VALIDATION_ENABLED: bool = cfg!(debug_assertions);
const DEBUG_UTILS_REQUESTED: bool = cfg!(any(debug_assertions, profile_gpu_markers, feature = "gpu-markers"));
const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";
const DEVICE_EXTENSIONS: [(&CStr, bool); 3] = [
    (khr::swapchain::NAME, true),
    (khr::portability_subset::NAME, false),
    (khr::push_descriptor::NAME, true),
];
pub(crate) const VULKAN_VERSION: u32 = vk::API_VERSION_1_3;

pub(crate) struct VulkanInstance {
    entry: ash::Entry,
    instance: ash::Instance,
    pub surface_utils: khr::surface::Instance,
    pub(crate) swapchain_colorspace_enabled: bool,
    #[cfg(any(debug_assertions, profile_gpu_markers, feature = "gpu-markers"))]
    pub(crate) debug_utils_enabled: bool,
    #[cfg(debug_assertions)]
    debug_utils: ManuallyDrop<DebugUtilsInstance>,
}

impl VulkanInstance {
    pub fn new<W: HasDisplayHandle>(window: &W, app_name: &str) -> VulkanResult<Self> {
        let app_name = CString::new(app_name)
            .map_err(|_| VkError::invalid_argument("VulkanEngine::new", "app_name", "must not contain a NUL byte"))?;
        let entry = unsafe { ash::Entry::load()? };
        if VALIDATION_ENABLED {
            Self::check_validation_support(&entry)?;
        }
        let engine_name = CString::new(env!("CARGO_PKG_NAME")).unwrap();
        let (instance, _debug_utils_enabled, swapchain_colorspace_enabled) =
            Self::create_instance(&entry, window, &app_name, &engine_name)?;
        let surface_utils = khr::surface::Instance::new(&entry, &instance);

        Ok(Self {
            #[cfg(any(debug_assertions, profile_gpu_markers, feature = "gpu-markers"))]
            debug_utils_enabled: _debug_utils_enabled,
            #[cfg(debug_assertions)]
            debug_utils: ManuallyDrop::new(DebugUtilsInstance::new(&entry, &instance)),
            entry,
            instance,
            surface_utils,
            swapchain_colorspace_enabled,
        })
    }

    fn check_validation_support(entry: &ash::Entry) -> VulkanResult<()> {
        let supported_layers = unsafe {
            entry
                .enumerate_instance_layer_properties()
                .describe_err("Failed to enumerate instance layer properties")?
        };
        supported_layers
            .iter()
            .map(|layer| layer.layer_name_as_c_str().unwrap_or_default())
            .any(|name| name == VALIDATION_LAYER)
            .then_some(())
            .ok_or(VkError::ValidationLayerUnavailable)
    }

    fn create_instance<W: HasDisplayHandle>(
        entry: &ash::Entry, window: &W, app_name: &CStr, engine_name: &CStr,
    ) -> VulkanResult<(ash::Instance, bool, bool)> {
        let version = unsafe { entry.try_enumerate_instance_version()?.unwrap_or(vk::API_VERSION_1_0) };
        if version < VULKAN_VERSION {
            tracing::debug!(
                available_version = %VkVersion(version),
                required_version = %VkVersion(VULKAN_VERSION),
                "Vulkan instance version is below the minimum"
            );
            return Err(vk::Result::ERROR_INCOMPATIBLE_DRIVER.into());
        }

        let mut extension_names = window_surface::enumerate_required_extensions(window.display_handle()?.as_raw())
            .describe_err("Unsupported display platform")?
            .to_vec();
        let supported_extensions = unsafe { entry.enumerate_instance_extension_properties(None) }
            .describe_err("Failed to enumerate instance extension properties")?;
        let supports_extension = |name: &CStr| {
            supported_extensions
                .iter()
                .any(|extension| extension.extension_name_as_c_str() == Ok(name))
        };
        let mut flags = vk::InstanceCreateFlags::empty();
        if supports_extension(khr::portability_enumeration::NAME) {
            extension_names.push(khr::portability_enumeration::NAME.as_ptr());
            flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        let swapchain_colorspace_enabled = supports_extension(ext::swapchain_colorspace::NAME);
        if swapchain_colorspace_enabled {
            extension_names.push(ext::swapchain_colorspace::NAME.as_ptr());
        }
        // Validation can provide the extension itself when enabled.
        let debug_utils_enabled = VALIDATION_ENABLED || (DEBUG_UTILS_REQUESTED && supports_extension(ext::debug_utils::NAME));
        if debug_utils_enabled {
            extension_names.push(ext::debug_utils::NAME.as_ptr());
        } else if DEBUG_UTILS_REQUESTED {
            tracing::warn!(extension = "VK_EXT_debug_utils", "Vulkan debug labels are disabled");
        }
        tracing::debug!(
            extensions = %std::fmt::from_fn(|f| {
                // SAFETY: The window backend and Ash provide static, nul-terminated extension names.
                let names = extension_names.iter().map(|&name| unsafe { CStr::from_ptr(name) });
                f.debug_list().entries(names).finish()
            }),
            "Enabling Vulkan instance extensions"
        );

        let layer_names = [VALIDATION_LAYER.as_ptr()];

        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .application_version(vk::make_api_version(0, 1, 0, 0))
            .engine_name(engine_name)
            .engine_version(vk::make_api_version(0, 1, 0, 0))
            .api_version(VULKAN_VERSION);

        let mut dbg_messenger_ci = DebugUtilsInstance::create_debug_messenger_ci();
        let mut instance_ci = vk::InstanceCreateInfo::default()
            .flags(flags)
            .application_info(&app_info)
            .enabled_extension_names(&extension_names);
        if VALIDATION_ENABLED {
            instance_ci = instance_ci.enabled_layer_names(&layer_names).push_next(&mut dbg_messenger_ci);
            tracing::debug!(layer = ?VALIDATION_LAYER, "Enabling Vulkan instance layer");
        }

        let instance = unsafe { entry.create_instance(&instance_ci, None) }.describe_err("Failed to create instance")?;
        Ok((instance, debug_utils_enabled, swapchain_colorspace_enabled))
    }

    /// # Safety
    /// The window and display must remain valid until the returned surface is destroyed.
    /// Both handles must refer to the same connection, and platform thread rules apply.
    pub(crate) unsafe fn create_surface<W>(&self, window: &W) -> VulkanResult<vk::SurfaceKHR>
    where
        W: HasDisplayHandle + HasWindowHandle,
    {
        unsafe {
            window_surface::create_surface(
                &self.entry,
                &self.instance,
                window.display_handle()?.as_raw(),
                window.window_handle()?.as_raw(),
                None,
            )
            .describe_err("Failed to create surface")
        }
    }

    pub fn pick_physical_device(&self, surface: vk::SurfaceKHR, selection: DeviceSelection) -> VulkanResult<DeviceInfo> {
        let phys_devices = unsafe {
            self.instance
                .enumerate_physical_devices()
                .describe_err("Failed to enumerate physical devices")?
        };

        let dev_infos = phys_devices
            .into_iter()
            .map(|phys_dev| self.query_device_feature_support(phys_dev, surface))
            .filter(|result| !matches!(result, Err(VkError::UnsuitableDevice)))
            .collect::<Result<Vec<_>, _>>()?;

        let choose = |devices: Vec<DeviceInfo>| {
            if selection.is_empty() {
                devices
                    .into_iter()
                    .max_by_key(|dev| (dev.dev_type, !dev.extensions.contains(khr::portability_subset::NAME)))
            } else {
                devices.into_iter().find(|dev| selection.matches(dev))
            }
        };
        #[cfg(feature = "scene")]
        let (dev_infos, missing_scene_features): (Vec<_>, Vec<_>) = dev_infos
            .into_iter()
            .partition(|dev| dev.bindless_materials.is_ok() && dev.indirect_draw_limit.is_ok());
        if let Some(mut device) = choose(dev_infos) {
            // Stride alignment only affects rendering. Avoid querying legacy portability
            // properties on unused drivers, as newer validation layers don't recognize them.
            if device.extensions.contains(khr::portability_subset::NAME) {
                let mut portability = vk::PhysicalDevicePortabilitySubsetPropertiesKHR::default();
                let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut portability);
                unsafe { self.instance.get_physical_device_properties2(device.phys_dev, &mut props) };
                device.vertex_input_stride_alignment = portability.min_vertex_input_binding_stride_alignment.max(1);
            }
            return Ok(device);
        }
        #[cfg(feature = "scene")]
        if let Some(device) = choose(missing_scene_features) {
            device.bindless_capacity()?;
            device.indirect_draw_limit()?;
        }
        Err(VkError::NoSuitableDevice)
    }

    fn query_device_feature_support(&self, phys_dev: vk::PhysicalDevice, surface: vk::SurfaceKHR) -> VulkanResult<DeviceInfo> {
        // device info
        let props = unsafe { self.instance.get_physical_device_properties(phys_dev) };
        let dev_type = props.device_type.into();
        let name = props.device_name_as_c_str().unwrap_or_default().to_string_lossy().into_owned();
        if props.api_version < VULKAN_VERSION {
            tracing::debug!(
                device = %name,
                available_version = %VkVersion(props.api_version),
                required_version = %VkVersion(VULKAN_VERSION),
                "Skipping device below the minimum Vulkan version"
            );
            return Err(VkError::UnsuitableDevice);
        }
        let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
        #[cfg(feature = "scene")]
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        #[cfg(feature = "scene")]
        let mut descriptor_props = vk::PhysicalDeviceDescriptorIndexingProperties::default();
        #[cfg(feature = "scene")]
        let mut maintenance3 = vk::PhysicalDeviceMaintenance3Properties::default();
        unsafe {
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver_props);
            #[cfg(feature = "scene")]
            {
                props2 = props2
                    .push_next(&mut descriptor_props)
                    .push_next(&mut maintenance3)
                    .push_next(&mut subgroup);
            }
            self.instance.get_physical_device_properties2(phys_dev, &mut props2);
        }
        let driver = [
            driver_props.driver_name_as_c_str().unwrap_or_default().to_string_lossy(),
            driver_props.driver_info_as_c_str().unwrap_or_default().to_string_lossy(),
        ]
        .join(" ");
        let limits = &props.limits;
        let msaa_support = limits.framebuffer_color_sample_counts & limits.framebuffer_depth_sample_counts;

        // supported extensions
        let ext_list = unsafe {
            self.instance
                .enumerate_device_extension_properties(phys_dev)
                .describe_err("Failed to enumerate device extensions")?
        };
        let extensions: BTreeSet<_> = ext_list
            .iter()
            .map(|ext| ext.extension_name_as_c_str().unwrap_or_default().to_owned())
            .collect();
        let missing_ext: Vec<_> = DEVICE_EXTENSIONS
            .into_iter()
            .filter_map(|(name, required)| required.then_some(name))
            .filter(|&ext_name| !extensions.contains(ext_name))
            .collect();
        if !missing_ext.is_empty() {
            tracing::debug!(device = %name, missing_extensions = ?missing_ext, "Skipping device missing required extensions");
            return Err(VkError::UnsuitableDevice);
        }

        // features
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut portability = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut features12)
            .push_next(&mut features13);
        if extensions.contains(khr::portability_subset::NAME) {
            features = features.push_next(&mut portability);
        }
        unsafe { self.instance.get_physical_device_features2(phys_dev, &mut features) };
        #[cfg(feature = "scene")]
        if let Err(required_feature) = check_transmission_features(&features.features, &subgroup) {
            tracing::debug!(device = %name, required_feature, "Skipping device missing a required scene feature");
            return Err(VkError::UnsuitableDevice);
        }
        #[cfg(feature = "scene")]
        let dynamic_sampled_image_indexing = features.features.shader_sampled_image_array_dynamic_indexing != vk::FALSE;
        #[cfg(feature = "scene")]
        let indirect_draw_limit = indirect_draw_limit(&features.features, limits.max_draw_indirect_count);
        let texture_compression_bc = features.features.texture_compression_bc != vk::FALSE;
        let texture_compression_astc_ldr = features.features.texture_compression_astc_ldr != vk::FALSE;
        let texture_compression_etc2 = features.features.texture_compression_etc2 != vk::FALSE;
        if features.features.sampler_anisotropy == vk::FALSE {
            tracing::debug!(device = %name, required_feature = "samplerAnisotropy", "Skipping device missing a required feature");
            return Err(VkError::UnsuitableDevice);
        }
        if features.features.shader_storage_image_write_without_format == vk::FALSE {
            tracing::debug!(
                device = %name,
                required_feature = "shaderStorageImageWriteWithoutFormat",
                "Skipping device missing a required feature"
            );
            return Err(VkError::UnsuitableDevice);
        }
        if features12.timeline_semaphore == vk::FALSE {
            tracing::debug!(device = %name, required_feature = "timelineSemaphore", "Skipping device missing a required feature");
            return Err(VkError::UnsuitableDevice);
        }
        if features13.synchronization2 == vk::FALSE {
            tracing::debug!(device = %name, required_feature = "synchronization2", "Skipping device missing a required feature");
            return Err(VkError::UnsuitableDevice);
        }
        if features13.dynamic_rendering == vk::FALSE {
            tracing::debug!(device = %name, required_feature = "dynamicRendering", "Skipping device missing a required feature");
            return Err(VkError::UnsuitableDevice);
        }

        // queue families
        let queue_families = unsafe { self.instance.get_physical_device_queue_family_properties(phys_dev) };
        let mut graphics_idx = None;
        let mut present_idx = None;
        for (que_family, idx) in queue_families.iter().zip(0..) {
            if que_family.queue_count == 0 {
                continue;
            }
            if que_family.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE) {
                graphics_idx = Some(idx);
            }
            let present_supp = unsafe {
                self.surface_utils
                    .get_physical_device_surface_support(phys_dev, idx, surface)
                    .describe_err("Error querying surface support")?
            };
            if present_supp {
                present_idx = Some(idx);
            }
            if graphics_idx.is_some() && present_idx.is_some() {
                break;
            }
        }
        let (Some(graphics_idx), Some(present_idx)) = (graphics_idx, present_idx) else {
            tracing::debug!(device = %name, graphics_queue = ?graphics_idx, present_queue = ?present_idx, "Skipping device with incomplete queues");
            return Err(VkError::UnsuitableDevice);
        };
        let timestamp_valid_bits = queue_families[graphics_idx as usize].timestamp_valid_bits;
        let (compute_idx, transfer_idx) = worker_families(&queue_families, graphics_idx);
        let mut unique_families = vec![graphics_idx, present_idx, compute_idx, transfer_idx];
        unique_families.sort_unstable();
        unique_families.dedup();

        if extensions.contains(khr::portability_subset::NAME) && portability.image_view_format_swizzle == vk::FALSE {
            tracing::debug!(device = %name, required_feature = "imageViewFormatSwizzle", "Skipping device missing a required portability feature");
            return Err(VkError::UnsuitableDevice);
        }

        Ok(DeviceInfo {
            phys_dev,
            dev_type,
            name,
            driver,
            graphics_idx,
            present_idx,
            compute_idx,
            transfer_idx,
            unique_families,
            extensions,
            msaa_support,
            max_aniso: limits.max_sampler_anisotropy,
            min_uniform_buffer_offset_alignment: limits.min_uniform_buffer_offset_alignment,
            max_storage_buffer_range: limits.max_storage_buffer_range,
            max_vertex_input_bindings: limits.max_vertex_input_bindings,
            vertex_input_stride_alignment: 1,
            max_compute_work_group_count: limits.max_compute_work_group_count,
            max_framebuffer_extent: vk::Extent2D {
                width: limits.max_framebuffer_width,
                height: limits.max_framebuffer_height,
            },
            timestamp_period: limits.timestamp_period,
            timestamp_valid_bits,
            texture_compression_bc,
            texture_compression_astc_ldr,
            texture_compression_etc2,
            #[cfg(feature = "scene")]
            indirect_draw_limit,
            #[cfg(feature = "scene")]
            bindless_materials: crate::scene::bindless::TableCapacity::for_device(
                dynamic_sampled_image_indexing,
                &features12,
                &descriptor_props,
                maintenance3.max_per_set_descriptors,
            ),
        })
    }

    pub fn query_surface_info(&self, phys_dev: vk::PhysicalDevice, surface: vk::SurfaceKHR) -> VulkanResult<SurfaceInfo> {
        let surf_caps = unsafe {
            self.surface_utils
                .get_physical_device_surface_capabilities(phys_dev, surface)
                .describe_err("Failed to get surface capabilities")?
        };
        let surf_formats = unsafe {
            self.surface_utils
                .get_physical_device_surface_formats(phys_dev, surface)
                .describe_err("Failed to get surface formats")?
        };
        let present_modes = unsafe {
            self.surface_utils
                .get_physical_device_surface_present_modes(phys_dev, surface)
                .describe_err("Failed to get surface present modes")?
        };
        if surf_formats.is_empty() || present_modes.is_empty() {
            return Err(VkError::IncompleteSurfaceCapabilities {
                has_formats: !surf_formats.is_empty(),
                has_present_modes: !present_modes.is_empty(),
            });
        }

        Ok(SurfaceInfo {
            capabilities: surf_caps,
            formats: surf_formats,
            present_modes,
        })
    }

    pub fn create_logical_device(&self, dev_info: &DeviceInfo) -> VulkanResult<ash::Device> {
        let queue_prio = [1.0];
        let queues_ci: Vec<_> = dev_info
            .unique_families
            .iter()
            .map(|&idx| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(idx)
                    .queue_priorities(&queue_prio)
            })
            .collect();

        let features = vk::PhysicalDeviceFeatures::default()
            .sampler_anisotropy(true)
            .texture_compression_bc(dev_info.texture_compression_bc)
            .texture_compression_astc_ldr(dev_info.texture_compression_astc_ldr)
            .texture_compression_etc2(dev_info.texture_compression_etc2)
            .shader_storage_image_write_without_format(true);
        #[cfg(feature = "scene")]
        let features = {
            dev_info.bindless_capacity()?;
            dev_info.indirect_draw_limit()?;
            features
                .shader_sampled_image_array_dynamic_indexing(true)
                .fragment_stores_and_atomics(true)
                .multi_draw_indirect(true)
                .draw_indirect_first_instance(true)
        };

        let mut features12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        #[cfg(feature = "scene")]
        {
            features12 = features12
                .runtime_descriptor_array(true)
                .descriptor_binding_sampled_image_update_after_bind(true)
                .descriptor_binding_partially_bound(true)
                .descriptor_binding_update_unused_while_pending(true);
        }
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);

        let extension_names = DEVICE_EXTENSIONS
            .into_iter()
            .filter_map(|(name, required)| (required || dev_info.extensions.contains(name)).then_some(name));
        tracing::debug!(
            extensions = %std::fmt::from_fn(|f| f.debug_list().entries(extension_names.clone()).finish()),
            "Enabling Vulkan device extensions"
        );
        let extensions: Vec<_> = extension_names.map(CStr::as_ptr).collect();

        let mut portability_feats = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default().image_view_format_swizzle(true);

        let mut device_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues_ci)
            .enabled_features(&features)
            .enabled_extension_names(&extensions)
            .push_next(&mut features12)
            .push_next(&mut features13);

        if dev_info.extensions.contains(khr::portability_subset::NAME) {
            device_ci = device_ci.push_next(&mut portability_feats);
        }

        unsafe {
            self.instance
                .create_device(dev_info.phys_dev, &device_ci, None)
                .describe_err("Failed to create logical device")
        }
    }
}

impl Drop for VulkanInstance {
    fn drop(&mut self) {
        unsafe {
            // Debug utils must be destroyed before the instance
            #[cfg(debug_assertions)]
            ManuallyDrop::drop(&mut self.debug_utils);
            self.instance.destroy_instance(None);
        }
    }
}

impl std::ops::Deref for VulkanInstance {
    type Target = ash::Instance;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.instance
    }
}

impl std::fmt::Debug for VulkanInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanInstance").finish_non_exhaustive()
    }
}

// Scan the entire list, including families after the first graphics/present match.
fn worker_families(families: &[vk::QueueFamilyProperties], graphics: u32) -> (u32, u32) {
    use vk::QueueFlags as Q;
    let dedicated = |required, excluded| {
        families
            .iter()
            .position(|f| f.queue_count != 0 && f.queue_flags.contains(required) && !f.queue_flags.intersects(excluded))
            .map_or(graphics, |i| i as u32)
    };
    (dedicated(Q::COMPUTE, Q::GRAPHICS), dedicated(Q::TRANSFER, Q::GRAPHICS | Q::COMPUTE))
}

#[test]
fn worker_queue_selection() {
    use vk::QueueFlags as Q;
    let family = |queue_flags| vk::QueueFamilyProperties {
        queue_flags,
        queue_count: 1,
        ..Default::default()
    };
    let graphics = family(Q::GRAPHICS | Q::COMPUTE | Q::TRANSFER);
    let compute = family(Q::COMPUTE | Q::TRANSFER);
    let transfer = family(Q::TRANSFER);
    let empty = vk::QueueFamilyProperties {
        queue_count: 0,
        ..transfer
    };
    assert_eq!(worker_families(&[graphics], 0), (0, 0));
    assert_eq!(worker_families(&[compute, graphics, empty], 1), (0, 1));
    assert_eq!(worker_families(&[graphics, transfer], 0), (0, 1));
    assert_eq!(worker_families(&[graphics, empty, compute, transfer], 0), (2, 3));
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub phys_dev: vk::PhysicalDevice,
    pub name: String,
    pub driver: String,
    pub dev_type: DeviceType,
    pub graphics_idx: u32,
    pub present_idx: u32,
    /// Dedicated when available, otherwise the graphics family.
    pub compute_idx: u32,
    pub transfer_idx: u32,
    /// One logical queue is requested from each distinct family.
    pub unique_families: Vec<u32>,
    pub extensions: BTreeSet<CString>,
    pub msaa_support: vk::SampleCountFlags,
    pub max_aniso: f32,
    pub min_uniform_buffer_offset_alignment: vk::DeviceSize,
    pub max_storage_buffer_range: u32,
    pub max_vertex_input_bindings: u32,
    pub vertex_input_stride_alignment: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_framebuffer_extent: vk::Extent2D,
    pub timestamp_period: f32,
    /// Valid bits in a graphics queue timestamp, or zero when unsupported.
    pub timestamp_valid_bits: u32,
    pub texture_compression_bc: bool,
    pub texture_compression_astc_ldr: bool,
    pub texture_compression_etc2: bool,
    #[cfg(feature = "scene")]
    bindless_materials: Result<crate::scene::bindless::TableCapacity, &'static str>,
    #[cfg(feature = "scene")]
    indirect_draw_limit: Result<NonZeroU32, &'static str>,
}

impl DeviceInfo {
    #[cfg(feature = "scene")]
    pub(crate) fn bindless_capacity(&self) -> VulkanResult<crate::scene::bindless::TableCapacity> {
        self.bindless_materials.map_err(|reason| VkError::BindlessMaterialsUnsupported {
            device: self.name.clone(),
            reason,
        })
    }

    #[cfg(feature = "scene")]
    pub(crate) fn indirect_draw_limit(&self) -> VulkanResult<NonZeroU32> {
        self.indirect_draw_limit.map_err(|reason| VkError::IndirectDrawUnsupported {
            device: self.name.clone(),
            reason,
        })
    }

    pub fn get_max_samples(&self) -> vk::SampleCountFlags {
        let msb = self.msaa_support.as_raw().ilog2();
        vk::SampleCountFlags::from_raw(1 << msb)
    }
}

#[cfg(feature = "scene")]
fn check_transmission_features(
    features: &vk::PhysicalDeviceFeatures, subgroup: &vk::PhysicalDeviceSubgroupProperties<'_>,
) -> Result<(), &'static str> {
    if features.fragment_stores_and_atomics == vk::FALSE {
        return Err("fragmentStoresAndAtomics");
    }
    if !subgroup.supported_stages.contains(vk::ShaderStageFlags::FRAGMENT) {
        return Err("fragment shader subgroups");
    }
    if !subgroup.supported_operations.contains(vk::SubgroupFeatureFlags::BASIC) {
        return Err("basic subgroup operations");
    }
    Ok(())
}

#[cfg(feature = "scene")]
fn indirect_draw_limit(features: &vk::PhysicalDeviceFeatures, limit: u32) -> Result<NonZeroU32, &'static str> {
    if features.multi_draw_indirect == vk::FALSE {
        return Err("missing multiDrawIndirect");
    }
    if features.draw_indirect_first_instance == vk::FALSE {
        return Err("missing drawIndirectFirstInstance");
    }
    NonZeroU32::new(limit).ok_or("maxDrawIndirectCount is zero")
}

#[derive(Debug, Clone)]
pub(crate) struct SurfaceInfo {
    pub capabilities: vk::SurfaceCapabilitiesKHR,
    pub formats: Vec<vk::SurfaceFormatKHR>,
    pub present_modes: Vec<vk::PresentModeKHR>,
}

impl SurfaceInfo {
    pub(crate) fn find_sdr_surface_format(&self) -> Option<vk::SurfaceFormatKHR> {
        self.formats
            .iter()
            .find(|fmt| fmt.format == vk::Format::B8G8R8A8_SRGB && fmt.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
            .or_else(|| self.formats.iter().find(|fmt| fmt.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR))
            .copied()
    }

    pub(crate) fn find_hdr_surface_format(&self) -> Option<vk::SurfaceFormatKHR> {
        self.formats
            .iter()
            .find(|fmt| fmt.format == vk::Format::R16G16B16A16_SFLOAT && fmt.color_space == vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT)
            .copied()
    }

    pub fn find_present_mode(&self, vsync: bool) -> vk::PresentModeKHR {
        let wanted = if vsync {
            vk::PresentModeKHR::FIFO_RELAXED
        } else {
            vk::PresentModeKHR::IMMEDIATE
        };
        self.present_modes
            .iter()
            .cloned()
            .find(|&mode| mode == wanted)
            .unwrap_or(vk::PresentModeKHR::FIFO)
    }

    pub fn calc_extent(&self, width: u32, height: u32) -> Option<vk::Extent2D> {
        let max = self.capabilities.max_image_extent;
        if width == 0 || height == 0 || max.width == 0 || max.height == 0 {
            return None;
        }
        let extent = if self.capabilities.current_extent.width != u32::MAX {
            self.capabilities.current_extent
        } else {
            let min = self.capabilities.min_image_extent;
            vk::Extent2D {
                width: width.clamp(min.width, max.width),
                height: height.clamp(min.height, max.height),
            }
        };
        (extent.width != 0 && extent.height != 0).then_some(extent)
    }

    pub fn calc_image_count(&self, count: u32) -> u32 {
        if self.capabilities.max_image_count > 0 {
            count.clamp(self.capabilities.min_image_count, self.capabilities.max_image_count)
        } else {
            count.max(self.capabilities.min_image_count)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum DeviceType {
    #[default]
    Other,
    Cpu,
    IntegratedGpu,
    VirtualGpu,
    DiscreteGpu,
}

impl From<vk::PhysicalDeviceType> for DeviceType {
    fn from(dev_type: vk::PhysicalDeviceType) -> Self {
        match dev_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => DeviceType::DiscreteGpu,
            vk::PhysicalDeviceType::VIRTUAL_GPU => DeviceType::VirtualGpu,
            vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceType::IntegratedGpu,
            vk::PhysicalDeviceType::CPU => DeviceType::Cpu,
            _ => DeviceType::Other,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct DeviceSelection<'a> {
    name: Option<&'a str>,
    dev_type: Option<DeviceType>,
}

impl DeviceSelection<'_> {
    fn is_empty(&self) -> bool {
        self.name.is_none() && self.dev_type.is_none()
    }

    fn matches(&self, dev_info: &DeviceInfo) -> bool {
        [
            self.name.map(|name| dev_info.name.contains(name)),
            self.dev_type.map(|ty| dev_info.dev_type == ty),
        ]
        .into_iter()
        .flatten()
        .all(identity)
    }
}

impl<'a> From<&'a str> for DeviceSelection<'a> {
    #[inline]
    fn from(name: &'a str) -> Self {
        Self {
            name: Some(name),
            dev_type: None,
        }
    }
}

impl From<DeviceType> for DeviceSelection<'_> {
    #[inline]
    fn from(ty: DeviceType) -> Self {
        Self {
            name: None,
            dev_type: Some(ty),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct VkVersion(pub(crate) u32);

impl std::fmt::Display for VkVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}.{}.{}",
            vk::api_version_major(self.0),
            vk::api_version_minor(self.0),
            vk::api_version_patch(self.0)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "scene")]
    #[test]
    fn transmission_requires_fragment_atomics_and_basic_fragment_subgroups() {
        let features = vk::PhysicalDeviceFeatures::default().fragment_stores_and_atomics(true);
        let subgroup = vk::PhysicalDeviceSubgroupProperties::default()
            .supported_stages(vk::ShaderStageFlags::FRAGMENT)
            .supported_operations(vk::SubgroupFeatureFlags::BASIC);
        assert_eq!(check_transmission_features(&features, &subgroup), Ok(()));
        assert!(check_transmission_features(&Default::default(), &subgroup).is_err());
        assert!(check_transmission_features(&features, &subgroup.supported_stages(vk::ShaderStageFlags::COMPUTE)).is_err());
        assert!(check_transmission_features(&features, &subgroup.supported_operations(vk::SubgroupFeatureFlags::empty())).is_err());
    }

    #[test]
    fn prefers_the_srgb_surface_format_and_color_space_pair() {
        use vk::{ColorSpaceKHR, Format, SurfaceFormatKHR};

        let mut surface = SurfaceInfo {
            capabilities: vk::SurfaceCapabilitiesKHR::default(),
            formats: vec![
                SurfaceFormatKHR::default()
                    .format(Format::B8G8R8A8_UNORM)
                    .color_space(ColorSpaceKHR::SRGB_NONLINEAR),
                SurfaceFormatKHR::default()
                    .format(Format::B8G8R8A8_SRGB)
                    .color_space(ColorSpaceKHR::DISPLAY_P3_NONLINEAR_EXT),
                SurfaceFormatKHR::default()
                    .format(Format::B8G8R8A8_SRGB)
                    .color_space(ColorSpaceKHR::SRGB_NONLINEAR),
            ],
            present_modes: vec![],
        };

        let preferred = surface.find_sdr_surface_format().unwrap();
        assert_eq!(
            (preferred.format, preferred.color_space),
            (Format::B8G8R8A8_SRGB, ColorSpaceKHR::SRGB_NONLINEAR)
        );

        surface.formats.pop();
        let fallback = surface.find_sdr_surface_format().unwrap();
        assert_eq!(
            (fallback.format, fallback.color_space),
            (Format::B8G8R8A8_UNORM, ColorSpaceKHR::SRGB_NONLINEAR)
        );
    }

    #[test]
    fn hdr_presentation_requires_the_float_extended_linear_pair() {
        use vk::{ColorSpaceKHR, Format, SurfaceFormatKHR};
        let extended_linear = ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT;
        let mut surface = SurfaceInfo {
            capabilities: vk::SurfaceCapabilitiesKHR::default(),
            formats: vec![
                SurfaceFormatKHR {
                    format: Format::R16G16B16A16_SFLOAT,
                    color_space: ColorSpaceKHR::SRGB_NONLINEAR,
                },
                SurfaceFormatKHR {
                    format: Format::B8G8R8A8_SRGB,
                    color_space: extended_linear,
                },
            ],
            present_modes: vec![],
        };
        assert!(surface.find_hdr_surface_format().is_none());

        surface.formats.push(SurfaceFormatKHR {
            format: Format::R16G16B16A16_SFLOAT,
            color_space: extended_linear,
        });
        let hdr = surface.find_hdr_surface_format().unwrap();
        assert_eq!((hdr.format, hdr.color_space), (Format::R16G16B16A16_SFLOAT, extended_linear));
        assert_eq!(
            surface.find_sdr_surface_format().unwrap().color_space,
            ColorSpaceKHR::SRGB_NONLINEAR
        );
    }

    #[test]
    fn selects_the_present_mode_for_vsync_with_a_fifo_fallback() {
        use vk::PresentModeKHR as Mode;

        let mut surface = SurfaceInfo {
            capabilities: vk::SurfaceCapabilitiesKHR::default(),
            formats: vec![],
            present_modes: vec![Mode::FIFO, Mode::FIFO_RELAXED, Mode::IMMEDIATE],
        };

        assert_eq!(surface.find_present_mode(true), Mode::FIFO_RELAXED);
        assert_eq!(surface.find_present_mode(false), Mode::IMMEDIATE);

        surface.present_modes.truncate(1);
        assert_eq!(surface.find_present_mode(true), Mode::FIFO);
        assert_eq!(surface.find_present_mode(false), Mode::FIFO);
    }

    #[test]
    fn respects_surface_image_count_limits() {
        let mut surface = SurfaceInfo {
            capabilities: vk::SurfaceCapabilitiesKHR::default().min_image_count(2).max_image_count(4),
            formats: vec![],
            present_modes: vec![],
        };

        assert_eq!(surface.calc_image_count(1), 2);
        assert_eq!(surface.calc_image_count(3), 3);
        assert_eq!(surface.calc_image_count(5), 4);

        surface.capabilities.max_image_count = 0;
        assert_eq!(surface.calc_image_count(1), 2);
        assert_eq!(surface.calc_image_count(5), 5);
    }

    #[test]
    fn swapchain_extent_requires_a_drawable_window_and_surface() {
        let mut surface = SurfaceInfo {
            capabilities: vk::SurfaceCapabilitiesKHR::default()
                .current_extent(vk::Extent2D { width: 800, height: 600 })
                .min_image_extent(vk::Extent2D { width: 1, height: 1 })
                .max_image_extent(vk::Extent2D { width: 1024, height: 768 }),
            formats: vec![],
            present_modes: vec![],
        };
        assert_eq!(surface.calc_extent(0, 600), None);
        assert_eq!(surface.calc_extent(800, 0), None);
        assert_eq!(surface.calc_extent(800, 600), Some(vk::Extent2D { width: 800, height: 600 }));

        surface.capabilities.current_extent.height = 0;
        assert_eq!(surface.calc_extent(800, 600), None);

        surface.capabilities.current_extent = vk::Extent2D {
            width: u32::MAX,
            height: u32::MAX,
        };
        assert_eq!(surface.calc_extent(1200, 600), Some(vk::Extent2D { width: 1024, height: 600 }));
        surface.capabilities.max_image_extent.height = 0;
        assert_eq!(surface.calc_extent(800, 600), None);
    }
}

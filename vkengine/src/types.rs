use ash::vk;
use thiserror::Error;
#[cfg(feature = "winit")]
use winit::dpi::PhysicalSize;

pub type VulkanResult<T> = Result<T, VkError>;

impl<T> From<VkError> for VulkanResult<T> {
    fn from(value: VkError) -> Self {
        Self::Err(value)
    }
}

#[derive(Debug, Error)]
pub enum VkError {
    #[error("Failed to load Vulkan library: {0}")]
    LoadingFailed(#[from] ash::LoadingError),

    #[error("Vulkan error: {0}")]
    Vulkan(#[from] vk::Result),

    #[error("{0}: {1}")]
    VulkanMsg(&'static str, #[source] vk::Result),

    #[error("Memory allocation error: {0}")]
    MemoryAlloc(#[from] gpu_allocator::AllocationError),

    #[cfg(feature = "winit")]
    #[error("EventLoop error: {0}")]
    EventLoop(#[from] winit::error::EventLoopError),

    #[error("Raw window handle error: {0}")]
    WindowHandle(#[from] raw_window_handle::HandleError),

    /// An argument or receiver failed a precondition of the operation.
    #[error("{operation}: invalid `{argument}`: {reason}")]
    InvalidArgument {
        operation: &'static str,
        argument: &'static str,
        reason: &'static str,
    },

    #[error("Window surface has no drawable extent")]
    SurfaceNotDrawable,

    #[error("The Vulkan validation layer is unavailable")]
    ValidationLayerUnavailable,

    #[error("No suitable Vulkan device matches the selection")]
    NoSuitableDevice,

    #[cfg(feature = "scene")]
    #[error("Vulkan device {device} cannot use the required bindless materials: {reason}")]
    BindlessMaterialsUnsupported { device: String, reason: &'static str },

    #[cfg(feature = "scene")]
    #[error("Vulkan device {device} cannot use the required indexed indirect draws: {reason}")]
    IndirectDrawUnsupported { device: String, reason: &'static str },

    #[cfg(feature = "scene")]
    #[error(
        "Bindless texture table exhausted: model needs {requested_images} image slots and {requested_samplers} new sampler slots, but only {free_images} image and {free_samplers} sampler slots are free"
    )]
    BindlessTextureTableFull {
        requested_images: usize,
        requested_samplers: usize,
        free_images: usize,
        free_samplers: usize,
    },

    #[error("Incomplete surface capabilities (formats available: {has_formats}, present modes available: {has_present_modes})")]
    IncompleteSurfaceCapabilities { has_formats: bool, has_present_modes: bool },

    #[error("No candidate format supports {features:?} with {tiling:?} tiling")]
    NoSupportedFormat {
        tiling: vk::ImageTiling,
        features: vk::FormatFeatureFlags,
    },

    #[error("Format {format:?} does not support linear mipmap blits")]
    UnsupportedMipmapBlit { format: vk::Format },

    #[error("The allocation has no mapped host memory")]
    MemoryNotMapped,

    #[cfg(feature = "scene")]
    #[error("Scene placement IDs are exhausted")]
    PlacementIdsExhausted,

    #[cfg(feature = "gltf")]
    #[error("The glTF model has no scenes")]
    GltfNoScenes,

    #[cfg(feature = "gltf")]
    #[error("The glTF texture has no decodable image source")]
    GltfTextureMissingImageSource,

    #[cfg(feature = "scene")]
    #[error("Failed to reserve {bytes} bytes for a converted texture")]
    TextureConversionAllocation {
        bytes: usize,
        #[source]
        source: std::collections::TryReserveError,
    },

    /// An invariant in the engine failed.
    #[error("{operation}: internal error: {reason}")]
    Internal { operation: &'static str, reason: &'static str },

    #[cfg(feature = "gltf")]
    #[error("glTF import failed: {0}")]
    GltfImport(#[from] gltf_import::ImportError),
    #[cfg(feature = "scene")]
    #[error("invalid scene hierarchy: {0}")]
    Hierarchy(#[from] vktest_shared::hierarchy::HierarchyError),
    #[cfg(feature = "scene")]
    #[error("Failed to load environment {path}: {source}")]
    EnvironmentImage {
        path: std::path::PathBuf,
        #[source]
        source: image::ImageError,
    },

    #[cfg(feature = "scene")]
    #[error("Invalid model data: {0}")]
    Model(#[from] crate::model::ModelError),

    #[cfg(feature = "scene")]
    #[error("Failed to prepare model texture {texture:?}: {reason}")]
    ModelTexture { texture: crate::model::TextureId, reason: String },

    #[cfg(feature = "gltf")]
    #[error("glTF image {image}: {reason}")]
    GltfImage { image: usize, reason: String },

    #[error("Unsuitable device")]
    UnsuitableDevice, // used internally

    #[error("Unfinished job")]
    UnfinishedJob, // used internally
}

impl VkError {
    pub const fn invalid_argument(operation: &'static str, argument: &'static str, reason: &'static str) -> Self {
        Self::InvalidArgument {
            operation,
            argument,
            reason,
        }
    }

    pub(crate) const fn internal(operation: &'static str, reason: &'static str) -> Self {
        Self::Internal { operation, reason }
    }
}

pub trait ErrorDescription<M> {
    type Output;

    fn describe_err(self, msg: M) -> VulkanResult<Self::Output>;
}

impl<T> ErrorDescription<&'static str> for ash::prelude::VkResult<T> {
    type Output = T;

    fn describe_err(self, msg: &'static str) -> VulkanResult<Self::Output> {
        self.map_err(|err| VkError::VulkanMsg(msg, err))
    }
}

pub trait WindowSize {
    fn window_size(&self) -> [u32; 2];
}

#[cfg(feature = "winit")]
impl WindowSize for winit::window::Window {
    #[inline]
    fn window_size(&self) -> [u32; 2] {
        let PhysicalSize { width, height } = self.inner_size();
        [width, height]
    }
}

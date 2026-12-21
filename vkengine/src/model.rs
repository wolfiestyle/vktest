//! CPU-side assets and scenes for the mesh renderer.
//!
//! Model space is right-handed, with +Y up and one unit per meter. Cameras look
//! along local -Z. Importers resolve source coordinates and units before filling
//! these types. Mesh positions and bounds are local to the mesh, and scene
//! instances store transforms from mesh-local space to world space.
//!
//! Asset IDs are indices into their own model package. A scene can reference a
//! mesh any number of times. IDs from different packages have independent scope.

#[cfg(feature = "scene")]
mod lod;
#[cfg(feature = "scene")]
mod prefab;
mod validate;
#[cfg(feature = "gltf")]
pub(crate) use prefab::NodeLod;
#[cfg(feature = "scene")]
pub use prefab::PrefabResources;

use crate::{Camera, LightData, MeshAlphaMode, MeshShading, SamplerOptions, TextureOptions};
use ash::vk;
use glam::{Affine2, Affine3A, Vec3, Vec4};
pub use vktest_shared::mesh::{
    Aabb, Indices, MaterialId, MeshData, MeshId, MeshPrimitive, PrimitiveTopology, PrimitiveUvs, Vertex, VertexAttribs,
};
pub use vktest_shared::tangent::{pack_tangent_frame, unpack_tangent_frame};

pub use validate::ModelError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageId(pub usize);

#[derive(Debug, Default)]
pub struct ModelData {
    /// Shared authored topology, when available. Flat native scenes can omit it.
    pub hierarchy: Option<std::sync::Arc<vktest_shared::bindings::BoundHierarchy>>,
    /// Templates and dependency metadata used when selecting additional roots.
    #[cfg(feature = "scene")]
    pub prefab_resources: PrefabResources,
    pub meshes: Vec<MeshData>,
    pub materials: Vec<MaterialDesc>,
    /// Image payloads shared by texture entries in this model.
    pub images: Vec<TextureImage>,
    pub textures: Vec<TextureData>,
    pub scenes: Vec<SceneData>,
    /// Index into `scenes`. Asset-only packages may have no scenes.
    pub default_scene: Option<usize>,
    /// How to handle unavailable glTF image sources during upload.
    #[cfg(feature = "gltf")]
    pub gltf_image_policy: GltfImagePolicy,
    #[cfg(feature = "gltf")]
    pub gltf_image_diagnostics: GltfImageDiagnostics,
}

/// What to do when none of a glTF texture's declared image sources can be used.
#[cfg(feature = "gltf")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GltfImagePolicy {
    /// Use a checkerboard for missing base color and neutral defaults for other slots.
    #[default]
    Fallback,
    /// Return an error if no usable image source is available.
    Strict,
}

#[derive(Debug, Default, Clone)]
pub struct SceneData {
    /// Mapping from flat draw and view records to their authored pose slots.
    pub node_bindings: Option<std::sync::Arc<NodeBindings>>,
    pub name: Option<String>,
    pub instances: Vec<MeshInstance>,
    /// Mutually exclusive sets of mesh instances, ordered from fine to coarse.
    pub lod_groups: Vec<LodGroup>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<LightData>,
}

/// Parent-first evaluation layout shared by all instances of this scene.
#[derive(Debug, Default)]
pub struct NodeBindings {
    pub(crate) authored_len: usize,
    pub(crate) nodes: Vec<NodeLink>,
    pub(crate) meshes: Vec<usize>,
    pub(crate) cameras: Vec<usize>,
    pub(crate) lights: Vec<usize>,
}

#[derive(Debug)]
pub(crate) struct NodeLink {
    pub node: vktest_shared::hierarchy::NodeId,
    pub depth: usize,
    pub parent: Option<usize>,
    // Detached alternatives inherit the high root's visibility, but use its parent's transform.
    pub visibility_parent: Option<usize>,
    pub visible: bool,
}

impl NodeBindings {
    /// Bind flat arrays in prefab preorder, preserving same-node binding order.
    /// The glTF compatibility adapter supplies its own breadth-first order.
    pub fn from_prefab(bound: &vktest_shared::bindings::BoundHierarchy, id: vktest_shared::hierarchy::PrefabId) -> Option<Self> {
        let pose = bound.hierarchy.prefab(id)?.default_pose(None);
        let mut map = Self::from_pose(&pose);
        for (slot, entry) in pose.iter().enumerate() {
            map.meshes
                .extend(std::iter::repeat_n(slot, bound.meshes.for_node(entry.node).len()));
            map.cameras
                .extend(std::iter::repeat_n(slot, bound.cameras.for_node(entry.node).len()));
            map.lights
                .extend(std::iter::repeat_n(slot, bound.lights.for_node(entry.node).len()));
        }
        Some(map)
    }

    pub(crate) fn from_pose(pose: &[vktest_shared::hierarchy::PosedNode]) -> Self {
        let nodes = pose
            .iter()
            .map(|entry| NodeLink {
                node: entry.node,
                depth: entry.depth,
                parent: entry.parent,
                visibility_parent: entry.parent,
                visible: entry.visible,
            })
            .collect();
        Self {
            nodes,
            authored_len: pose.len(),
            ..Default::default()
        }
    }
}

impl SceneData {
    /// Default visibility after applying the mesh override and inherited node state.
    pub fn mesh_visible(&self, index: usize) -> bool {
        self.instances[index].enabled && self.node_bindings.as_ref().is_none_or(|map| map.nodes[map.meshes[index]].visible)
    }

    /// Lights contributing to the default pose, in authored scene order.
    pub fn visible_lights(&self) -> impl Iterator<Item = &LightData> {
        self.lights.iter().enumerate().filter_map(|(i, light)| {
            self.node_bindings
                .as_ref()
                .is_none_or(|map| map.nodes[map.lights[i]].visible)
                .then_some(light)
        })
    }
}

#[derive(Debug, Clone)]
pub struct LodGroup {
    pub levels: Vec<LodLevel>,
}

#[derive(Debug, Clone)]
pub struct LodLevel {
    /// Fraction of the viewport height. Below the last threshold the group disappears.
    pub min_coverage: f32,
    /// Indices into the owning scene. Each instance belongs to at most one level.
    pub instances: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct MeshInstance {
    pub mesh: MeshId,
    pub transform: Affine3A,
    pub name: Option<String>,
    pub enabled: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct TextureBinding {
    pub texture: TextureId,
    /// Applied to the local UV set selected by the primitive.
    pub transform: Affine2,
}

/// Material parameters and optional texture bindings. Missing bindings use the renderer's fallback for that slot.
#[derive(Debug, Clone)]
pub struct MaterialDesc {
    pub name: Option<String>,
    pub shading: MeshShading,
    pub alpha_mode: MeshAlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    /// Linear RGBA base-color factor.
    pub base_color: Vec4,
    pub metallic: f32,
    pub roughness: f32,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    /// Fraction of light transmitted by the dielectric part of the material.
    pub transmission_factor: f32,
    /// Dielectric index of refraction. Zero selects glTF's legacy full-reflection mode.
    pub ior: f32,
    /// Volume thickness in mesh coordinates. Zero selects thin-walled transmission.
    pub thickness_factor: f32,
    /// Distance in world coordinates at which transmitted white light reaches the attenuation color.
    pub attenuation_distance: f32,
    pub attenuation_color: Vec3,
    /// Linear RGB emissive factor.
    pub emissive: Vec3,
    /// Multiplier applied to the emissive factor during CPU material packing.
    pub emissive_strength: f32,
    /// Color texture bindings use sRGB for encoded color and linear alpha.
    pub base_color_texture: Option<TextureBinding>,
    pub emissive_texture: Option<TextureBinding>,
    /// Data texture bindings use linear sampling.
    pub metallic_roughness_texture: Option<TextureBinding>,
    pub normal_texture: Option<TextureBinding>,
    pub occlusion_texture: Option<TextureBinding>,
    pub transmission_texture: Option<TextureBinding>,
    /// Linear texture whose green channel scales the volume thickness.
    pub thickness_texture: Option<TextureBinding>,
}

impl MaterialDesc {
    pub(crate) fn texture_bindings(&self) -> [Option<TextureBinding>; 7] {
        [
            self.base_color_texture,
            self.metallic_roughness_texture,
            self.normal_texture,
            self.emissive_texture,
            self.occlusion_texture,
            self.transmission_texture,
            self.thickness_texture,
        ]
    }
}

impl Default for MaterialDesc {
    fn default() -> Self {
        Self {
            name: None,
            shading: MeshShading::Pbr,
            alpha_mode: MeshAlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            base_color: Vec4::ONE,
            metallic: 1.0,
            roughness: 1.0,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            transmission_factor: 0.0,
            ior: 1.5,
            thickness_factor: 0.0,
            attenuation_distance: f32::INFINITY,
            attenuation_color: Vec3::ONE,
            emissive: Vec3::ZERO,
            emissive_strength: 1.0,
            base_color_texture: None,
            emissive_texture: None,
            metallic_roughness_texture: None,
            normal_texture: None,
            occlusion_texture: None,
            transmission_texture: None,
            thickness_texture: None,
        }
    }
}

#[derive(Debug)]
pub struct TextureData {
    pub name: Option<String>,
    pub sampler: SamplerOptions,
    pub source: TextureSource,
    /// Selection for decoded pixels, including the pixel alternate of a Basis image.
    pub upload: TextureUploadOptions,
}

impl TextureData {
    /// Creates a texture that samples a pixel image from this model's image table.
    pub fn new(image: ImageId, sampler: SamplerOptions) -> Self {
        Self {
            name: None,
            sampler,
            source: TextureSource::Pixels(image),
            upload: TextureUploadOptions::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextureUploadOptions {
    pub format: TextureFormatSelection,
    pub mipmaps: TextureMipSelection,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TextureFormatSelection {
    /// Use the format declared by the image.
    #[default]
    Source,
    /// Try the source format first, then compatible formats for this sampler and mip chain.
    Automatic,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TextureMipSelection {
    /// Use the image's `TextureOptions::gen_mipmaps` setting.
    #[default]
    FromImage,
    /// Generate mipmaps when the sampler uses them.
    FromSampler,
    /// Upload only the base level.
    BaseOnly,
    /// Generate a complete mip chain.
    Generate,
}

/// Owned pixel or compressed image data.
#[derive(Debug)]
pub enum TextureImage {
    Pixels(TexturePixels),
    BasisKtx2(Vec<u8>),
}

#[derive(Debug)]
pub enum TextureSource {
    Pixels(ImageId),
    /// A Basis image with an optional pixel image to try if transcoding fails.
    BasisKtx2 {
        image: ImageId,
        fallback: Option<ImageId>,
        /// Expected transfer function when there is no material binding to infer it from.
        expected_srgb: Option<bool>,
    },
    /// The asset declared an image, but no usable source was available during import.
    #[cfg(feature = "gltf")]
    Missing(GltfImageFailure),
}

// Model validation checks the references. Only scene upload reads the resolved payloads.
#[cfg_attr(not(feature = "scene"), allow(dead_code))]
pub(crate) enum ResolvedTextureSource<'a> {
    Pixels(ImageId, &'a TexturePixels),
    BasisKtx2 {
        image: ImageId,
        bytes: &'a [u8],
        fallback: Option<(ImageId, &'a TexturePixels)>,
        expected_srgb: Option<bool>,
    },
    #[cfg(feature = "gltf")]
    Missing(&'a GltfImageFailure),
}

impl TextureSource {
    pub(crate) fn resolve<'a>(&'a self, images: &'a [TextureImage]) -> Result<ResolvedTextureSource<'a>, ImageId> {
        let pixels = |image: ImageId| match images.get(image.0) {
            Some(TextureImage::Pixels(pixels)) => Ok((image, pixels)),
            _ => Err(image),
        };
        match self {
            Self::Pixels(image) => {
                let (image, pixels) = pixels(*image)?;
                Ok(ResolvedTextureSource::Pixels(image, pixels))
            }
            Self::BasisKtx2 {
                image,
                fallback,
                expected_srgb,
            } => {
                let Some(TextureImage::BasisKtx2(bytes)) = images.get(image.0) else {
                    return Err(*image);
                };
                Ok(ResolvedTextureSource::BasisKtx2 {
                    image: *image,
                    bytes,
                    fallback: fallback.map(pixels).transpose()?,
                    expected_srgb: *expected_srgb,
                })
            }
            #[cfg(feature = "gltf")]
            Self::Missing(error) => Ok(ResolvedTextureSource::Missing(error)),
        }
    }
}

/// Image provenance and warnings collected during a glTF model load.
#[cfg(feature = "gltf")]
#[derive(Debug, Default)]
pub struct GltfImageDiagnostics {
    pub(crate) original_indices: std::collections::HashMap<ImageId, usize>,
    pub(crate) warnings: Vec<GltfImageFailure>,
}

#[cfg(feature = "gltf")]
#[derive(Debug)]
pub struct GltfImageFailure {
    pub image: usize,
    pub reason: String,
}

#[cfg(feature = "gltf")]
impl GltfImageFailure {
    pub(crate) fn report_once(&self, reported: &mut std::collections::HashSet<usize>) {
        if reported.insert(self.image) {
            tracing::warn!(image = self.image, reason = %self.reason, "Failed to load glTF image");
        }
    }
}

#[cfg(feature = "gltf")]
impl From<GltfImageFailure> for crate::VkError {
    fn from(failure: GltfImageFailure) -> Self {
        Self::GltfImage {
            image: failure.image,
            reason: failure.reason,
        }
    }
}

#[derive(Debug)]
pub struct TexturePixels {
    pub size: [u32; 2],
    /// Sampled format, including its transfer function. Importers can supply
    /// distinct texture entries when the same source serves color and data slots.
    pub format: vk::Format,
    /// Tightly packed level-zero texels or compressed blocks.
    pub bytes: bytes::Bytes,
    pub options: TextureOptions,
}

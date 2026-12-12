//! CPU-side assets and scenes for the mesh renderer.
//!
//! Model space is right-handed, with +Y up and one unit per meter. Cameras look
//! along local -Z. Importers resolve source coordinates and units before filling
//! these types. Mesh positions and bounds are local to the mesh, and scene
//! instances store transforms from mesh-local space to world space.
//!
//! Asset IDs are indices into their own model package. A scene can reference a
//! mesh any number of times. IDs from different packages have independent scope.

mod validate;

use crate::{Camera, LightData, MeshAlphaMode, MeshShading, SamplerOptions, TextureOptions};
use ash::vk;
use bytemuck_derive::{Pod, Zeroable};
use glam::{Affine2, Affine3A, Vec3, Vec4};
use std::ops::Range;

pub use validate::ModelError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MeshId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaterialId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageId(pub usize);

#[derive(Debug, Default)]
pub struct ModelData {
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

#[derive(Debug, Default)]
pub struct SceneData {
    pub name: Option<String>,
    pub instances: Vec<MeshInstance>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<LightData>,
}

#[derive(Debug, Clone)]
pub struct MeshInstance {
    pub mesh: MeshId,
    pub transform: Affine3A,
    pub name: Option<String>,
    pub enabled: bool,
}

#[derive(Debug, Default)]
pub struct MeshData {
    pub name: Option<String>,
    pub vertices: Vec<Vertex>,
    pub indices: Indices,
    /// UV pairs for sets 2 and above, grouped by vertex within each primitive.
    pub extra_uvs: Vec<[f32; 2]>,
    /// Linear UNORM roughness and metalness, aligned with vertices when present.
    pub vertex_pbr: Vec<[u8; 2]>,
    pub primitives: Vec<MeshPrimitive>,
}

#[derive(Debug)]
pub enum Indices {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl Default for Indices {
    fn default() -> Self {
        Self::U16(Vec::new())
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    /// Packed signed-normalized direction. The fourth component is unused.
    pub normal: [i16; 4],
    /// Packed signed-normalized direction with bitangent sign in the fourth component.
    pub tangent: [i16; 4],
    pub texcoord0: [f32; 2],
    pub texcoord1: [f32; 2],
    /// RGB uses gamma 2.2 encoding. Alpha is linear.
    pub color: [u8; 4],
}

impl Vertex {
    pub const INLINE_UVS: u8 = 2;
}

impl Default for Vertex {
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            normal: [0; 4],
            tangent: [0; 4],
            texcoord0: [0.0; 2],
            texcoord1: [0.0; 2],
            color: [u8::MAX; 4],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrimitiveTopology {
    Points,
    Lines,
    #[default]
    Triangles,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub(crate) fn is_valid(&self) -> bool {
        self.min.is_finite() && self.max.is_finite() && self.min.cmple(self.max).all()
    }

    #[cfg(feature = "scene")]
    pub(crate) fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[cfg(feature = "scene")]
    pub(crate) fn transformed(self, transform: Affine3A) -> Option<Self> {
        let center = transform.transform_point3(self.min * 0.5 + self.max * 0.5);
        let half = self.max * 0.5 - self.min * 0.5;
        let matrix = transform.matrix3;
        let extent = Vec3::from(matrix.x_axis.abs() * half.x + matrix.y_axis.abs() * half.y + matrix.z_axis.abs() * half.z);
        let bounds = Self {
            min: center - extent,
            max: center + extent,
        };
        bounds.is_valid().then_some(bounds)
    }
}

#[cfg(all(test, feature = "scene"))]
mod bounds_tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn transformed_bounds_cover_placed_instances() {
        let bounds = Aabb {
            min: Vec3::new(0.0, 0.0, -1.0),
            max: Vec3::new(1.0, 2.0, 1.0),
        };
        let placement = Affine3A::from_scale_rotation_translation(
            Vec3::new(-2.0, 1.0, 0.5),
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            Vec3::new(10.0, 5.0, 2.0),
        );
        let placed = bounds.transformed(placement).unwrap();
        assert!(placed.min.abs_diff_eq(Vec3::new(8.0, 3.0, 1.5), 1e-5));
        assert!(placed.max.abs_diff_eq(Vec3::new(10.0, 5.0, 2.5), 1e-5));
        let combined = bounds.union(placed);
        assert_eq!(combined.min, bounds.min);
        assert_eq!(combined.max, placed.max);
    }
}

#[derive(Debug, Clone, Default)]
pub struct MeshPrimitive {
    /// Range in the mesh index buffer. Each index is relative to `vertices.start`.
    pub indices: Range<u32>,
    /// Range in the mesh vertex buffer. Its start is the base vertex for this draw.
    pub vertices: Range<u32>,
    pub topology: PrimitiveTopology,
    /// Conservative local bounds for this draw. `None` leaves it eligible for drawing from any view.
    pub bounds: Option<Aabb>,
    /// `None` uses the default material.
    pub material: Option<MaterialId>,
    pub uvs: PrimitiveUvs,
    /// Whether the primitive provides meaningful normal and tangent attributes.
    pub has_normals: bool,
    pub has_tangents: bool,
    /// Use the mesh vertex PBR stream for this primitive.
    pub has_vertex_pbr: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PrimitiveUvs {
    /// Local UV set selected for each material texture slot.
    pub base_color: u8,
    pub metallic_roughness: u8,
    pub normal: u8,
    pub emissive: u8,
    pub occlusion: u8,
    pub transmission: u8,
    pub thickness: u8,
    /// Starting pair in `MeshData::extra_uvs` for the first vertex of this primitive.
    pub extra_offset: u32,
    /// Extra UV pairs per vertex, after the two inline sets.
    pub extra_count: u32,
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
    pub bytes: Vec<u8>,
    pub options: TextureOptions,
}

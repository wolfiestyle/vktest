use crate::types::{ImportError, ImportResult};
use gltf::json::{Value, deserialize::from_value, extensions::texture::TextureTransform};
pub use gltf::material::AlphaMode;
use gltf::material::{NormalTexture, OcclusionTexture};
use gltf::texture::{MagFilter, MinFilter, WrappingMode};

#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    /// Multiplier for the authored emissive factor.
    pub emissive_strength: f32,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub transmission_factor: f32,
    pub ior: f32,
    pub thickness_factor: f32,
    pub attenuation_distance: f32,
    pub attenuation_color: [f32; 3],
    pub color_tex: Option<TextureInfo>,
    pub metallic_roughness_tex: Option<TextureInfo>,
    pub normal_tex: Option<TextureInfo>,
    pub occlusion_tex: Option<TextureInfo>,
    pub emissive_tex: Option<TextureInfo>,
    pub transmission_tex: Option<TextureInfo>,
    pub thickness_tex: Option<TextureInfo>,
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub unlit: bool,
    pub name: Option<String>,
}

impl Material {
    pub const DEFAULT: Self = Self {
        base_color: [1.0; 4],
        metallic: 1.0,
        roughness: 1.0,
        emissive: [0.0; 3],
        emissive_strength: 1.0,
        normal_scale: 1.0,
        occlusion_strength: 1.0,
        transmission_factor: 0.0,
        ior: 1.5,
        thickness_factor: 0.0,
        attenuation_distance: f32::INFINITY,
        attenuation_color: [1.0; 3],
        color_tex: None,
        metallic_roughness_tex: None,
        normal_tex: None,
        occlusion_tex: None,
        emissive_tex: None,
        transmission_tex: None,
        thickness_tex: None,
        alpha_mode: AlphaMode::Opaque,
        alpha_cutoff: 0.5,
        double_sided: false,
        unlit: false,
        name: None,
    };
}

impl TryFrom<gltf::Material<'_>> for Material {
    type Error = ImportError;

    fn try_from(material: gltf::Material) -> ImportResult<Self> {
        let unlit = material.unlit();
        // Prefer unlit shading when an asset supplies both extensions.
        let emissive_strength = if unlit {
            Self::DEFAULT.emissive_strength
        } else {
            material.emissive_strength().unwrap_or(Self::DEFAULT.emissive_strength)
        };
        if !emissive_strength.is_finite() || emissive_strength < 0.0 {
            return Err(ImportError::InvalidEmissiveStrength(emissive_strength));
        }
        let pbr = material.pbr_metallic_roughness();
        let normal_info = material.normal_texture();
        let occl_info = material.occlusion_texture();
        let transmission = material.transmission();
        let volume = material.volume();
        Ok(Self {
            base_color: pbr.base_color_factor(),
            metallic: pbr.metallic_factor(),
            roughness: pbr.roughness_factor(),
            emissive: material.emissive_factor(),
            emissive_strength,
            normal_scale: normal_info.as_ref().map(NormalTexture::scale).unwrap_or(1.0),
            occlusion_strength: occl_info.as_ref().map(OcclusionTexture::strength).unwrap_or(1.0),
            transmission_factor: transmission.as_ref().map_or(0.0, |ext| ext.transmission_factor()),
            ior: material.ior().unwrap_or(Self::DEFAULT.ior),
            thickness_factor: volume.as_ref().map_or(Self::DEFAULT.thickness_factor, |ext| ext.thickness_factor()),
            attenuation_distance: volume
                .as_ref()
                .map_or(Self::DEFAULT.attenuation_distance, |ext| ext.attenuation_distance()),
            attenuation_color: volume
                .as_ref()
                .map_or(Self::DEFAULT.attenuation_color, |ext| ext.attenuation_color()),
            color_tex: pbr.base_color_texture().map(From::from),
            metallic_roughness_tex: pbr.metallic_roughness_texture().map(From::from),
            normal_tex: normal_info.map(TextureInfo::try_from).transpose()?,
            occlusion_tex: occl_info.map(TextureInfo::try_from).transpose()?,
            emissive_tex: material.emissive_texture().map(From::from),
            transmission_tex: transmission.and_then(|ext| ext.transmission_texture()).map(From::from),
            thickness_tex: volume.and_then(|ext| ext.thickness_texture()).map(From::from),
            alpha_mode: material.alpha_mode(),
            alpha_cutoff: material.alpha_cutoff().unwrap_or(0.5),
            double_sided: material.double_sided(),
            unlit,
            name: material.name().map(str::to_string),
        })
    }
}

impl Default for Material {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaterialId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UvTransform {
    pub offset: [f32; 2],
    pub rotation: f32,
    pub scale: [f32; 2],
}

impl UvTransform {
    pub const IDENTITY: Self = Self {
        offset: [0.0; 2],
        rotation: 0.0,
        scale: [1.0; 2],
    };

    pub fn affine(self) -> glam::Affine2 {
        // Positive glTF rotation is counterclockwise in UV space, where V points down.
        glam::Affine2::from_scale_angle_translation(self.scale.into(), -self.rotation, self.offset.into())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextureInfo {
    pub id: usize,
    pub uv_set: u32,
    pub transform: UvTransform,
}

impl TextureInfo {
    pub const fn new(id: usize, uv_set: u32) -> Self {
        Self {
            id,
            uv_set,
            transform: UvTransform::IDENTITY,
        }
    }

    // NormalTexture and OcclusionTexture expose this extension as raw JSON.
    fn with_transform(id: usize, uv_set: u32, extension: Option<&Value>) -> ImportResult<Self> {
        let Some(extension) = extension else {
            return Ok(Self::new(id, uv_set));
        };
        let transform: TextureTransform = from_value(extension.clone()).map_err(|err| ImportError::InvalidTexture {
            texture: id,
            reason: format!("invalid KHR_texture_transform: {err}"),
        })?;
        Ok(Self {
            id,
            uv_set: transform.tex_coord.unwrap_or(uv_set),
            transform: UvTransform {
                offset: transform.offset.0,
                rotation: transform.rotation.0,
                scale: transform.scale.0,
            },
        })
    }
}

impl From<gltf::texture::Info<'_>> for TextureInfo {
    fn from(info: gltf::texture::Info) -> Self {
        let id = info.texture().index();
        let uv_set = info.tex_coord();
        match info.texture_transform() {
            Some(transform) => Self {
                id,
                uv_set: transform.tex_coord().unwrap_or(uv_set),
                transform: UvTransform {
                    offset: transform.offset(),
                    rotation: transform.rotation(),
                    scale: transform.scale(),
                },
            },
            None => Self::new(id, uv_set),
        }
    }
}

impl TryFrom<NormalTexture<'_>> for TextureInfo {
    type Error = ImportError;

    fn try_from(info: NormalTexture<'_>) -> ImportResult<Self> {
        Self::with_transform(
            info.texture().index(),
            info.tex_coord(),
            info.extension_value("KHR_texture_transform"),
        )
    }
}

impl TryFrom<OcclusionTexture<'_>> for TextureInfo {
    type Error = ImportError;

    fn try_from(info: OcclusionTexture<'_>) -> ImportResult<Self> {
        Self::with_transform(
            info.texture().index(),
            info.tex_coord(),
            info.extension_value("KHR_texture_transform"),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageId(pub usize);

#[derive(Debug, Clone, PartialEq)]
pub struct Texture {
    /// Core glTF image, used as the fallback when an extension provides an alternate.
    pub image: Option<ImageId>,
    /// Alternate image declared by `KHR_texture_basisu`.
    pub basis_image: Option<ImageId>,
    /// Alternate image declared by `EXT_texture_webp`.
    pub webp_image: Option<ImageId>,
    /// Default transfer function for standalone uploads. Color slots take precedence for mixed-use textures.
    pub srgb: Option<bool>,
    pub mag_filter: MagFilter,
    pub min_filter: MinFilter,
    pub wrap_u: WrappingMode,
    pub wrap_v: WrappingMode,
    pub name: Option<String>,
}

impl Texture {
    pub(crate) fn from_gltf(tex: gltf::Texture<'_>, image_count: usize) -> ImportResult<Self> {
        let sampler = tex.sampler();
        let image = tex.source().map(|source| ImageId(source.index()));
        let extension_image = |name| {
            tex.extension_value(name)
                .map(|extension| {
                    extension
                        .get("source")
                        .and_then(|source| source.as_u64())
                        .and_then(|source| usize::try_from(source).ok())
                        .filter(|&source| source < image_count)
                        .map(ImageId)
                        .ok_or_else(|| ImportError::InvalidTexture {
                            texture: tex.index(),
                            reason: format!("invalid {name} image source in {extension}"),
                        })
                })
                .transpose()
        };
        let basis_image = extension_image("KHR_texture_basisu")?;
        let webp_image = extension_image("EXT_texture_webp")?;
        if image.is_none() && basis_image.is_none() && webp_image.is_none() {
            return Err(ImportError::InvalidTexture {
                texture: tex.index(),
                reason: "missing image source".into(),
            });
        }
        Ok(Self {
            image,
            basis_image,
            webp_image,
            srgb: None,
            mag_filter: sampler.mag_filter().unwrap_or(MagFilter::Linear),
            min_filter: sampler.min_filter().unwrap_or(MinFilter::LinearMipmapLinear),
            wrap_u: sampler.wrap_s(),
            wrap_v: sampler.wrap_t(),
            name: tex.name().map(str::to_string),
        })
    }
}

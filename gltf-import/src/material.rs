use crate::types::{ImportError, ImportResult};
use gltf::material::{AlphaMode, NormalTexture, OcclusionTexture};
use gltf::texture::{MagFilter, MinFilter, WrappingMode};

#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub color_tex: Option<TextureInfo>,
    pub metallic_roughness_tex: Option<TextureInfo>,
    pub normal_tex: Option<TextureInfo>,
    pub occlusion_tex: Option<TextureInfo>,
    pub emissive_tex: Option<TextureInfo>,
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub name: Option<String>,
}

impl Material {
    pub const DEFAULT: Self = Self {
        base_color: [1.0; 4],
        metallic: 1.0,
        roughness: 1.0,
        emissive: [0.0; 3],
        normal_scale: 1.0,
        occlusion_strength: 1.0,
        color_tex: None,
        metallic_roughness_tex: None,
        normal_tex: None,
        occlusion_tex: None,
        emissive_tex: None,
        alpha_mode: AlphaMode::Opaque,
        alpha_cutoff: 0.5,
        double_sided: false,
        name: None,
    };
}

impl From<gltf::Material<'_>> for Material {
    fn from(material: gltf::Material) -> Self {
        let pbr = material.pbr_metallic_roughness();
        let normal_info = material.normal_texture();
        let occl_info = material.occlusion_texture();
        Self {
            base_color: pbr.base_color_factor(),
            metallic: pbr.metallic_factor(),
            roughness: pbr.roughness_factor(),
            emissive: material.emissive_factor(),
            normal_scale: normal_info.as_ref().map(NormalTexture::scale).unwrap_or(1.0),
            occlusion_strength: occl_info.as_ref().map(OcclusionTexture::strength).unwrap_or(1.0),
            color_tex: pbr.base_color_texture().map(From::from),
            metallic_roughness_tex: pbr.metallic_roughness_texture().map(From::from),
            normal_tex: normal_info.map(From::from),
            occlusion_tex: occl_info.map(From::from),
            emissive_tex: material.emissive_texture().map(From::from),
            alpha_mode: material.alpha_mode(),
            alpha_cutoff: material.alpha_cutoff().unwrap_or(0.5),
            double_sided: material.double_sided(),
            name: material.name().map(str::to_string),
        }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureInfo {
    pub id: usize,
    pub uv_set: u32,
}

impl From<gltf::texture::Info<'_>> for TextureInfo {
    fn from(info: gltf::texture::Info) -> Self {
        Self {
            id: info.texture().index(),
            uv_set: info.tex_coord(),
        }
    }
}

impl From<gltf::material::NormalTexture<'_>> for TextureInfo {
    fn from(info: gltf::material::NormalTexture) -> Self {
        Self {
            id: info.texture().index(),
            uv_set: info.tex_coord(),
        }
    }
}

impl From<gltf::material::OcclusionTexture<'_>> for TextureInfo {
    fn from(info: gltf::material::OcclusionTexture) -> Self {
        Self {
            id: info.texture().index(),
            uv_set: info.tex_coord(),
        }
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
    /// Transfer function expected by the material slots that use this texture.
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

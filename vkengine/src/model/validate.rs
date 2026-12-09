use super::*;
use crate::FormatInfo;
use crate::format::{image_aspect_flags, is_ycbcr_format};
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ModelError {
    #[error("default scene index {0} is out of range")]
    DefaultScene(usize),
    #[error("scene {scene}, instance {instance} references missing mesh {mesh:?}")]
    MeshReference { scene: usize, instance: usize, mesh: MeshId },
    #[error("scene {scene}, instance {instance} has a non-finite transform")]
    InstanceTransform { scene: usize, instance: usize },
    #[error("mesh {mesh:?}, primitive {primitive} references missing material {material:?}")]
    MaterialReference {
        mesh: MeshId,
        primitive: usize,
        material: MaterialId,
    },
    #[error("mesh {mesh:?}, primitive {primitive}: {reason}")]
    Primitive {
        mesh: MeshId,
        primitive: usize,
        reason: &'static str,
    },
    #[error("material {material:?} references missing texture {texture:?}")]
    TextureReference { material: MaterialId, texture: TextureId },
    #[error("material {material:?} has a non-finite UV transform for texture {texture:?}")]
    TextureTransform { material: MaterialId, texture: TextureId },
    #[error("texture {texture:?} references a missing or incompatible image {image:?}")]
    TextureImageReference { texture: TextureId, image: ImageId },
    #[error("image {image:?}: {reason}")]
    Image { image: ImageId, reason: &'static str },
}

impl ModelData {
    /// Check package references and CPU-side geometry and texture data before upload.
    pub fn validate(&self) -> Result<(), ModelError> {
        if let Some(index) = self.default_scene.filter(|&index| index >= self.scenes.len()) {
            return Err(ModelError::DefaultScene(index));
        }
        for (scene, data) in self.scenes.iter().enumerate() {
            for (instance, data) in data.instances.iter().enumerate() {
                if data.mesh.0 >= self.meshes.len() {
                    return Err(ModelError::MeshReference {
                        scene,
                        instance,
                        mesh: data.mesh,
                    });
                }
                if !data.transform.is_finite() {
                    return Err(ModelError::InstanceTransform { scene, instance });
                }
            }
        }
        for (mesh, data) in self.meshes.iter().enumerate() {
            for (primitive, draw) in data.primitives.iter().enumerate() {
                if let Some(material) = draw.material.filter(|id| id.0 >= self.materials.len()) {
                    return Err(ModelError::MaterialReference {
                        mesh: MeshId(mesh),
                        primitive,
                        material,
                    });
                }
                data.validate_primitive(draw).map_err(|reason| ModelError::Primitive {
                    mesh: MeshId(mesh),
                    primitive,
                    reason,
                })?;
            }
        }
        for (index, data) in self.materials.iter().enumerate() {
            let material = MaterialId(index);
            for binding in data.texture_bindings().into_iter().flatten() {
                if binding.texture.0 >= self.textures.len() {
                    return Err(ModelError::TextureReference {
                        material,
                        texture: binding.texture,
                    });
                }
                if !binding.transform.is_finite() {
                    return Err(ModelError::TextureTransform {
                        material,
                        texture: binding.texture,
                    });
                }
            }
        }
        for (index, data) in self.textures.iter().enumerate() {
            data.source
                .resolve(&self.images)
                .map_err(|image| ModelError::TextureImageReference {
                    texture: TextureId(index),
                    image,
                })?;
        }
        for (index, image) in self.images.iter().enumerate() {
            image.validate().map_err(|reason| ModelError::Image {
                image: ImageId(index),
                reason,
            })?;
        }
        Ok(())
    }
}

impl MeshData {
    fn validate_primitive(&self, draw: &MeshPrimitive) -> Result<(), &'static str> {
        let vertex_range = draw.vertices.start as usize..draw.vertices.end as usize;
        let vertices = self
            .vertices
            .get(vertex_range)
            .ok_or("vertex range is outside the mesh vertex buffer")?;
        if draw.has_vertex_pbr && (self.vertex_pbr.is_empty() || self.vertex_pbr.len() != self.vertices.len()) {
            return Err("vertex PBR stream must contain one pair per mesh vertex");
        }
        if draw.vertices.start > i32::MAX as u32 {
            return Err("base vertex exceeds the signed draw offset");
        }
        let index_range = draw.indices.start as usize..draw.indices.end as usize;
        let indices = self
            .indices
            .in_range(index_range)
            .ok_or("index range is outside the mesh index buffer")?;
        let vertices_per_element = match draw.topology {
            PrimitiveTopology::Points => 1,
            PrimitiveTopology::Lines => 2,
            PrimitiveTopology::Triangles => 3,
        };
        if !indices.len().is_multiple_of(vertices_per_element) {
            return Err("index count does not contain whole points, lines, or triangles");
        }

        let uvs = draw.uvs;
        let uv_count = u32::from(Vertex::INLINE_UVS).saturating_add(uvs.extra_count).min(64);
        for selector in [
            uvs.base_color,
            uvs.metallic_roughness,
            uvs.normal,
            uvs.emissive,
            uvs.occlusion,
            uvs.transmission,
            uvs.thickness,
        ] {
            if u32::from(selector) >= uv_count {
                return Err("UV selector is outside the supported local UV sets");
            }
        }
        if uvs.extra_count != 0 {
            let end = (vertices.len() as u32)
                .checked_mul(uvs.extra_count)
                .and_then(|len| uvs.extra_offset.checked_add(len));
            if end.is_none_or(|end| end as usize > self.extra_uvs.len()) {
                return Err("extra UV range is outside the mesh UV buffer");
            }
        }

        if draw.bounds.is_some_and(|bounds| !bounds.is_valid()) {
            return Err("bounds must be finite with minimum coordinates at or below maximum coordinates");
        }
        for index in indices {
            let vertex = vertices
                .get(index as usize)
                .ok_or("local index is outside the primitive vertex range")?;
            let position = Vec3::from_array(vertex.position);
            if !position.is_finite() {
                return Err("indexed vertex position is non-finite");
            }
            if draw
                .bounds
                .is_some_and(|bounds| !bounds.min.cmple(position).all() || !position.cmple(bounds.max).all())
            {
                return Err("bounds do not enclose the indexed vertices");
            }
        }
        Ok(())
    }
}

impl Indices {
    fn in_range(&self, range: Range<usize>) -> Option<impl ExactSizeIterator<Item = u32> + '_> {
        let len = match self {
            Self::U16(indices) => indices.len(),
            Self::U32(indices) => indices.len(),
        };
        (range.start <= range.end && range.end <= len).then(|| {
            range.map(|index| match self {
                Self::U16(indices) => u32::from(indices[index]),
                Self::U32(indices) => indices[index],
            })
        })
    }
}

impl TextureImage {
    fn validate(&self) -> Result<(), &'static str> {
        match self {
            Self::Pixels(pixels) => pixels.validate(),
            Self::BasisKtx2(bytes) if bytes.is_empty() => Err("Basis KTX2 data is empty"),
            Self::BasisKtx2(_) => Ok(()),
        }
    }
}

impl TexturePixels {
    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        let [width, height] = self.size;
        if width == 0 || height == 0 {
            return Err("texture dimensions must be nonzero");
        }
        if image_aspect_flags(self.format) != vk::ImageAspectFlags::COLOR || is_ycbcr_format(self.format) {
            return Err("expected a single-plane color texture format");
        }
        let format = FormatInfo::try_from(self.format).map_err(|_| "unsupported texture format")?;
        if !format.float_sampled_color {
            return Err("material textures must use a format sampled as floating-point color");
        }
        let width = width.div_ceil(format.block_extent.width) as usize;
        let height = height.div_ceil(format.block_extent.height) as usize;
        let size = width.checked_mul(height).and_then(|blocks| blocks.checked_mul(format.size));
        if size != Some(self.bytes.len()) {
            return Err("texture byte count does not match its dimensions and format");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> ModelData {
        let mesh = MeshData {
            vertices: [Vec3::splat(100.0), Vec3::ZERO, Vec3::X, Vec3::Y]
                .map(|position| Vertex {
                    position: position.to_array(),
                    ..Vertex::default()
                })
                .into(),
            indices: Indices::U16(vec![0, 1, 2]),
            primitives: vec![MeshPrimitive {
                indices: 0..3,
                vertices: 1..4,
                bounds: Some(Aabb {
                    min: Vec3::ZERO,
                    max: Vec3::new(1.0, 1.0, 0.0),
                }),
                ..MeshPrimitive::default()
            }],
            ..MeshData::default()
        };
        let instance = MeshInstance {
            mesh: MeshId(0),
            transform: Affine3A::IDENTITY,
            name: None,
            enabled: true,
        };
        ModelData {
            meshes: vec![mesh],
            scenes: vec![SceneData {
                instances: vec![
                    instance.clone(),
                    MeshInstance {
                        transform: Affine3A::from_translation(Vec3::X),
                        ..instance
                    },
                ],
                ..SceneData::default()
            }],
            default_scene: Some(0),
            ..ModelData::default()
        }
    }

    #[test]
    fn accepts_shared_mesh_instances_and_asset_only_packages() {
        let mut model = model();
        assert_eq!(model.validate(), Ok(()));
        model.meshes[0].indices = Indices::U32(vec![0, 1, 2]);
        model.scenes.clear();
        assert_eq!(model.validate(), Err(ModelError::DefaultScene(0)));
        model.default_scene = None;
        assert_eq!(model.validate(), Ok(()));
    }

    #[test]
    fn rejects_dangling_mesh_material_and_texture_references() {
        let mut model = model();
        model.scenes[0].instances[1].mesh = MeshId(1);
        assert_eq!(
            model.validate(),
            Err(ModelError::MeshReference {
                scene: 0,
                instance: 1,
                mesh: MeshId(1)
            })
        );
        model.scenes[0].instances[1].mesh = MeshId(0);
        model.meshes[0].primitives[0].material = Some(MaterialId(0));
        assert_eq!(
            model.validate(),
            Err(ModelError::MaterialReference {
                mesh: MeshId(0),
                primitive: 0,
                material: MaterialId(0)
            })
        );
        model.materials.push(MaterialDesc {
            normal_texture: Some(TextureBinding {
                texture: TextureId(0),
                transform: Affine2::IDENTITY,
            }),
            ..MaterialDesc::default()
        });
        assert_eq!(
            model.validate(),
            Err(ModelError::TextureReference {
                material: MaterialId(0),
                texture: TextureId(0)
            })
        );
    }

    #[test]
    fn checks_ranges_local_indices_and_conservative_bounds() {
        let mut model = model();
        let mesh = &mut model.meshes[0];
        let mut draw = mesh.primitives[0].clone();
        draw.indices = 0..4;
        assert_eq!(mesh.validate_primitive(&draw), Err("index range is outside the mesh index buffer"));
        draw.indices = 0..3;
        draw.vertices = 1..5;
        assert_eq!(
            mesh.validate_primitive(&draw),
            Err("vertex range is outside the mesh vertex buffer")
        );
        draw.vertices = 1..3;
        assert_eq!(
            mesh.validate_primitive(&draw),
            Err("local index is outside the primitive vertex range")
        );
        draw.vertices = 1..4;
        draw.bounds.as_mut().unwrap().max.x = 0.5;
        assert_eq!(mesh.validate_primitive(&draw), Err("bounds do not enclose the indexed vertices"));
        draw.bounds = None;
        assert_eq!(mesh.validate_primitive(&draw), Ok(()));
    }

    #[test]
    fn validates_image_ids_and_basis_fallback_types() {
        let mut model = ModelData {
            images: vec![TextureImage::BasisKtx2(vec![1])],
            textures: vec![TextureData::new(ImageId(1), SamplerOptions::default())],
            ..Default::default()
        };
        assert_eq!(
            model.validate(),
            Err(ModelError::TextureImageReference {
                texture: TextureId(0),
                image: ImageId(1)
            })
        );
        model.textures[0].source = TextureSource::BasisKtx2 {
            image: ImageId(0),
            fallback: Some(ImageId(0)),
            expected_srgb: None,
        };
        assert_eq!(
            model.validate(),
            Err(ModelError::TextureImageReference {
                texture: TextureId(0),
                image: ImageId(0)
            })
        );
    }

    #[test]
    fn checks_extra_uv_ranges_and_selectors() {
        let mut model = model();
        let mesh = &mut model.meshes[0];
        let mut draw = mesh.primitives[0].clone();
        draw.uvs.normal = 2;
        assert_eq!(
            mesh.validate_primitive(&draw),
            Err("UV selector is outside the supported local UV sets")
        );
        draw.uvs.extra_count = 1;
        assert_eq!(mesh.validate_primitive(&draw), Err("extra UV range is outside the mesh UV buffer"));
        mesh.extra_uvs.resize(3, [0.0; 2]);
        assert_eq!(mesh.validate_primitive(&draw), Ok(()));
    }

    #[test]
    fn validates_texture_bytes_including_partial_compressed_blocks() {
        let mut pixels = TexturePixels {
            size: [5, 3],
            format: vk::Format::BC1_RGBA_SRGB_BLOCK,
            bytes: vec![0; 16],
            options: TextureOptions::default(),
        };
        assert_eq!(pixels.validate(), Ok(()));
        pixels.bytes.pop();
        assert_eq!(
            pixels.validate(),
            Err("texture byte count does not match its dimensions and format")
        );
    }

    #[test]
    fn rejects_texture_formats_not_sampled_as_float_color() {
        let mut pixels = TexturePixels {
            size: [1, 1],
            format: vk::Format::R8G8B8A8_UINT,
            bytes: vec![0; 4],
            options: TextureOptions::default(),
        };
        assert_eq!(
            pixels.validate(),
            Err("material textures must use a format sampled as floating-point color")
        );
        pixels.format = vk::Format::R8G8B8A8_UNORM;
        assert_eq!(pixels.validate(), Ok(()));
    }
}

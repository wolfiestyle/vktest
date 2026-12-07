use crate::import::BufferData;
use crate::mesh::Indices;
use draco_core::{DataType as DracoType, DecodeLimits, DecoderBuffer, Mesh, MeshDecoder, PointIndex};
use gltf::accessor::DataType;
use gltf::json::{self, Value, validation::Checked};
use gltf::mesh::{Mode, Primitive};
use gltf::{Accessor, Semantic};
use std::collections::{BTreeMap, HashSet};

pub(crate) const DRACO_EXTENSION: &str = "KHR_draco_mesh_compression";

/// Allow missing buffer views only when every core use of an accessor is compressed.
pub(crate) fn viewless_accessor_paths(root: &json::Root) -> HashSet<String> {
    if !root.extensions_used.iter().any(|name| name == DRACO_EXTENSION) {
        return HashSet::new();
    }

    let mut compressed = HashSet::new();
    let mut ordinary = HashSet::new();
    for primitive in root.meshes.iter().flat_map(|mesh| &mesh.primitives) {
        let extension = primitive.extensions.as_ref().and_then(|ext| ext.others.get(DRACO_EXTENSION));
        let attributes = extension.and_then(|ext| ext.get("attributes")).and_then(Value::as_object);
        for (semantic, accessor) in &primitive.attributes {
            let in_draco = matches!(semantic, Checked::Valid(semantic)
                if attributes.is_some_and(|attrs| attrs.contains_key(&semantic.to_string())));
            if in_draco { &mut compressed } else { &mut ordinary }.insert(accessor.value());
        }
        if let Some(accessor) = primitive.indices {
            if extension.is_some() { &mut compressed } else { &mut ordinary }.insert(accessor.value());
        }
        for target in primitive.targets.iter().flatten() {
            ordinary.extend(
                [target.positions, target.normals, target.tangents]
                    .into_iter()
                    .flatten()
                    .map(|accessor| accessor.value()),
            );
        }
    }
    for sampler in root.animations.iter().flat_map(|animation| &animation.samplers) {
        ordinary.extend([sampler.input.value(), sampler.output.value()]);
    }
    ordinary.extend(
        root.skins
            .iter()
            .filter_map(|skin| skin.inverse_bind_matrices.map(|accessor| accessor.value())),
    );
    compressed
        .difference(&ordinary)
        .map(|index| json::Path::new().field("accessors").index(*index).field("bufferView").0)
        .collect()
}

pub(crate) struct DracoPrimitive {
    attributes: BTreeMap<Semantic, (u32, bool)>,
    mesh: Mesh,
}

impl DracoPrimitive {
    pub(crate) fn decode(
        document: &gltf::Document, primitive: &Primitive<'_>, buffers: &[BufferData], vertex_count: usize,
    ) -> Result<Option<Self>, String> {
        let Some(extension) = primitive.extension_value(DRACO_EXTENSION) else {
            return Ok(None);
        };
        if !document.extensions_used().any(|name| name == DRACO_EXTENSION) {
            return Err(format!("{DRACO_EXTENSION} must be listed in extensionsUsed"));
        }
        let mode = primitive.mode();
        if !matches!(mode, Mode::Triangles | Mode::TriangleStrip) {
            return Err("Draco requires TRIANGLES or TRIANGLE_STRIP".into());
        }
        let view = extension
            .get("bufferView")
            .and_then(Value::as_u64)
            .and_then(|id| usize::try_from(id).ok())
            .and_then(|id| document.views().nth(id))
            .ok_or("missing or invalid Draco bufferView")?;
        if view.stride().is_some() {
            return Err("Draco bufferView must not have a byte stride".into());
        }
        let payload = BufferData::view_slice(buffers, &view).map_err(|error| error.to_string())?;
        let attribute_ids = extension
            .get("attributes")
            .and_then(Value::as_object)
            .ok_or("missing or invalid Draco attributes object")?;
        let accessors: BTreeMap<_, _> = primitive
            .attributes()
            .map(|(semantic, accessor)| (semantic.to_string(), (semantic, accessor)))
            .collect();
        let mut attributes = BTreeMap::new();
        let mut limits = DecodeLimits::default();
        if let Some(indices) = primitive.indices() {
            let max_faces = match mode {
                Mode::Triangles => indices.count() / 3,
                _ => indices.count().saturating_sub(2),
            };
            limits = limits.with_max_faces(limits.max_faces.min(max_faces as u64));
        }
        let mut mesh = Mesh::new();
        let mut decoder = DecoderBuffer::new(payload).with_limits(limits);
        MeshDecoder::new()
            .decode(&mut decoder, &mut mesh)
            .map_err(|error| format!("Draco decode failed: {error}"))?;
        if mesh.num_points() != vertex_count {
            return Err(format!("Draco decoded {} points, expected {vertex_count}", mesh.num_points()));
        }
        for (name, id) in attribute_ids {
            let (semantic, accessor) = accessors
                .get(name)
                .ok_or_else(|| format!("Draco attribute {name} has no glTF accessor"))?;
            let id = id
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| format!("invalid Draco attribute ID for {name}"))?;
            let attribute = mesh
                .attribute_by_unique_id(id)
                .ok_or_else(|| format!("missing Draco attribute {name} with ID {id}"))?;
            let data_type = match accessor.data_type() {
                DataType::I8 => DracoType::Int8,
                DataType::U8 => DracoType::Uint8,
                DataType::I16 => DracoType::Int16,
                DataType::U16 => DracoType::Uint16,
                DataType::U32 => DracoType::Uint32,
                DataType::F32 => DracoType::Float32,
            };
            if attribute.data_type() != data_type || usize::from(attribute.num_components()) != accessor.dimensions().multiplicity() {
                return Err(format!("Draco attribute {name} does not match its accessor layout"));
            }
            let valid_mapping = match attribute.explicit_mapping() {
                Some(mapping) => mapping.len() == vertex_count && mapping.iter().all(|entry| (entry.0 as usize) < attribute.size()),
                None => attribute.size() >= vertex_count,
            };
            let stride = usize::try_from(attribute.byte_stride()).unwrap_or_default();
            if stride != accessor.size() || attribute.size() > attribute.buffer().data().len() / stride || !valid_mapping {
                return Err(format!("invalid Draco point mapping for {name}"));
            }
            attributes.insert(semantic.clone(), (id, accessor.normalized()));
        }
        Ok(Some(Self { attributes, mesh }))
    }

    pub(crate) fn contains(&self, semantic: &Semantic) -> bool {
        self.attributes.contains_key(semantic)
    }

    pub(crate) fn read_attribute<const N: usize>(&self, semantic: &Semantic) -> Option<Vec<[f32; N]>> {
        let &(id, normalized) = self.attributes.get(semantic)?;
        let attribute = self.mesh.attribute_by_unique_id(id)?;
        let component_count = usize::from(attribute.num_components());
        let data_type = attribute.data_type();
        let scale = match (normalized, data_type) {
            (true, DracoType::Uint8) => 1.0 / f32::from(u8::MAX),
            (true, DracoType::Uint16) => 1.0 / f32::from(u16::MAX),
            _ => 1.0,
        };
        let bytes = attribute.buffer().data();
        let stride = attribute.byte_stride() as usize;
        let values = (0..self.mesh.num_points())
            .map(|point| {
                let start = attribute.mapped_index(PointIndex(point as u32)).0 as usize * stride;
                let value = &bytes[start..start + stride];
                std::array::from_fn(|component| {
                    if component >= component_count {
                        // RGB colors have implicit alpha.
                        return 1.0;
                    }
                    let scalar = match data_type {
                        DracoType::Float32 => f32::from_le_bytes(value[component * 4..][..4].try_into().unwrap()),
                        DracoType::Uint8 => f32::from(value[component]),
                        DracoType::Uint16 => f32::from(u16::from_le_bytes(value[component * 2..][..2].try_into().unwrap())),
                        _ => unreachable!("the mesh importer only reads float and unsigned vertex attributes"),
                    };
                    scalar * scale
                })
            })
            .collect();
        Some(values)
    }

    pub(crate) fn indices(&self, mode: Mode, accessor: Option<&Accessor<'_>>) -> Result<Indices, String> {
        let count = self
            .mesh
            .num_faces()
            .checked_mul(3)
            .filter(|count| u32::try_from(*count).is_ok())
            .ok_or("too many Draco indices")?;
        let points = self.mesh.faces().iter().flatten().map(|point| point.0);
        let index_type = accessor.map_or_else(
            || {
                if self.mesh.num_points() <= usize::from(u16::MAX) + 1 {
                    DataType::U16
                } else {
                    DataType::U32
                }
            },
            Accessor::data_type,
        );
        if let Some(accessor) = accessor {
            // Draco stores faces. A strip's accessor count describes strip indices, not triangle corners.
            if mode == Mode::Triangles && count != accessor.count() {
                return Err(format!("Draco decoded {count} indices, expected {}", accessor.count()));
            }
        }
        if index_type == DataType::U32 {
            return Ok(Indices::U32(points.collect()));
        }
        let max = if index_type == DataType::U8 {
            u32::from(u8::MAX)
        } else {
            u32::from(u16::MAX)
        };
        points
            .map(|index| {
                if index <= max {
                    Ok(index as u16)
                } else {
                    Err(format!("Draco index {index} exceeds the accessor component range"))
                }
            })
            .collect::<Result<_, _>>()
            .map(Indices::U16)
    }
}

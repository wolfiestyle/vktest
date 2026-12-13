use bytemuck_derive::{Pod, Zeroable};
use glam::{Affine3A, Vec3};
use std::ops::Range;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    /// SNORM16 quaternion tangent frame or standalone normal. See [`crate::tangent::pack_tangent_frame`].
    pub normal_tangent: [i16; 4],
    /// Local UV slot 0.
    pub texcoord0: [f32; 2],
    /// Local UV slot 1.
    pub texcoord1: [f32; 2],
    /// RGB uses gamma 2.2 encoding. Alpha is linear.
    pub color: [u8; 4],
}

impl Vertex {
    pub const INLINE_UVS: u32 = 2;
    pub const NUM_COLORS: u32 = 1;
}

impl Default for Vertex {
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            normal_tangent: [0; 4],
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Indices {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl Indices {
    pub fn len(&self) -> usize {
        match self {
            Self::U16(indices) => indices.len(),
            Self::U32(indices) => indices.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        (0..self.len()).map(|offset| self.at(offset))
    }

    pub fn in_range(&self, range: Range<usize>) -> Option<impl ExactSizeIterator<Item = u32> + '_> {
        (range.start <= range.end && range.end <= self.len()).then(|| range.map(|index| self.at(index)))
    }

    pub fn at(&self, offset: usize) -> u32 {
        match self {
            Self::U16(indices) => u32::from(indices[offset]),
            Self::U32(indices) => indices[offset],
        }
    }

    pub fn sequential(count: u32) -> Self {
        if count <= u32::from(u16::MAX) + 1 {
            Self::U16((0..count).map(|index| index as u16).collect())
        } else {
            Self::U32((0..count).collect())
        }
    }

    pub fn append(&mut self, incoming: Self) {
        match self {
            Self::U16(indices) => match incoming {
                Self::U16(incoming) => indices.extend(incoming),
                Self::U32(incoming) if indices.is_empty() => *self = Self::U32(incoming),
                Self::U32(incoming) => {
                    let mut wide = Vec::with_capacity(indices.len() + incoming.len());
                    wide.extend(indices.iter().copied().map(u32::from));
                    wide.extend(incoming);
                    *self = Self::U32(wide);
                }
            },
            Self::U32(indices) => match incoming {
                Self::U16(incoming) => indices.extend(incoming.into_iter().map(u32::from)),
                Self::U32(incoming) => indices.extend(incoming),
            },
        }
    }
}

impl Default for Indices {
    fn default() -> Self {
        Self::U16(Vec::new())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MeshId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaterialId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn is_valid(&self) -> bool {
        self.min.is_finite() && self.max.is_finite() && self.min.cmple(self.max).all()
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub fn transformed(self, transform: Affine3A) -> Option<Self> {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct VertexAttribs {
    pub position: bool,
    pub normal: bool,
    pub tangent: bool,
    pub texcoord: u32,
    pub color: u32,
}

#[derive(Debug, Clone, PartialEq, Default)]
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

#[derive(Debug, Clone, PartialEq, Default)]
pub struct MeshPrimitive {
    /// Range in the mesh index buffer. Each index is relative to `vertices.start`.
    pub indices: Range<u32>,
    /// Range in the mesh vertex buffer. Its start is the base vertex for this draw.
    pub vertices: Range<u32>,
    /// Attributes authored before any missing normals or tangents were generated.
    pub attributes: VertexAttribs,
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

impl MeshPrimitive {
    pub fn index_range(&self) -> Range<usize> {
        self.indices.start as usize..self.indices.end as usize
    }

    pub fn vertex_range(&self) -> Range<usize> {
        self.vertices.start as usize..self.vertices.end as usize
    }
}

impl MeshData {
    pub fn validate_primitive(&self, draw: &MeshPrimitive) -> Result<(), &'static str> {
        let vertex_range = draw.vertex_range();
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
        let index_range = draw.index_range();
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
        let uv_count = Vertex::INLINE_UVS.saturating_add(uvs.extra_count).min(64);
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

#[cfg(test)]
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

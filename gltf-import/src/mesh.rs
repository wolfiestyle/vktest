use crate::import::BufferData;
use crate::material::{Material, MaterialId, UvTransform};
use crate::types::{ImportError, ImportResult};
use bevy_mikktspace::{Geometry, TangentSpace, generate_tangents};
use bytemuck_derive::{Pod, Zeroable};
use glam::{Affine2, Vec3, Vec3A};
use gltf::accessor::{DataType, Dimensions};
use gltf::mesh::{BoundingBox, Mode, util::ReadIndices};
use gltf::{Accessor, Semantic, buffer::View};
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct VertexAttribs {
    pub position: bool,
    pub normal: bool,
    pub tangent: bool,
    pub texcoord: u32,
    pub color: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [i16; 4],
    pub tangent: [i16; 4],
    /// Local UV slot 0. See `Primitives::uv_sets` for texture selectors.
    pub texcoord0: [f32; 2],
    /// Local UV slot 1.
    pub texcoord1: [f32; 2],
    pub color: [u8; 4],
}

impl Vertex {
    pub const INLINE_UVS: u32 = 2;
    pub const NUM_COLORS: u32 = 1;
}

impl Default for Vertex {
    fn default() -> Self {
        Vertex {
            position: [0.0; 3],
            normal: [0; 4],
            tangent: [0; 4],
            texcoord0: [0.0; 2],
            texcoord1: [0.0; 2],
            color: [u8::MAX; 4],
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Primitives {
    pub index_offset: u32,
    pub index_count: u32,
    pub vertex_offset: u32,
    pub vertex_count: u32,
    /// Local-space minimum and maximum from the POSITION accessor.
    pub position_bounds: BoundingBox,
    /// Topology of the imported index buffer. Strips, loops, and fans are expanded into lists.
    pub mode: PrimitiveMode,
    /// Attributes supplied by the asset, before the importer fills missing data.
    pub attributes: VertexAttribs,
    pub material: Option<MaterialId>,
    /// Texture slots select local UVs. Slots 0 and 1 are in the vertex buffer.
    pub uv_sets: TextureUvSets,
    /// Start of this primitive's extra UV pairs in `MeshData::extra_uvs`.
    pub extra_uv_offset: u32,
    /// Number of UV pairs stored per vertex in the extra UV buffer.
    pub extra_uv_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TextureUvSets {
    pub base_color: u8,
    pub metallic_roughness: u8,
    pub normal: u8,
    pub emissive: u8,
    pub occlusion: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimitiveMode {
    Points,
    Lines,
    Triangles,
}

impl Primitives {
    pub fn index_range(&self) -> Range<usize> {
        let first = self.index_offset as usize;
        let last = first + self.index_count as usize;
        first..last
    }

    pub fn vertex_range(&self) -> Range<usize> {
        let first = self.vertex_offset as usize;
        let last = first + self.vertex_count as usize;
        first..last
    }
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

    fn at(&self, offset: usize) -> u32 {
        match self {
            Self::U16(indices) => u32::from(indices[offset]),
            Self::U32(indices) => indices[offset],
        }
    }

    fn sequential(count: u32) -> Self {
        if count <= u32::from(u16::MAX) + 1 {
            Self::U16((0..count).map(|index| index as u16).collect())
        } else {
            Self::U32((0..count).collect())
        }
    }

    fn expand(self, mode: Mode, count: usize) -> Self {
        if matches!(mode, Mode::Points | Mode::Lines | Mode::Triangles) {
            return self;
        }
        match self {
            Self::U16(indices) => Self::U16(expand_indices(&indices, mode, count)),
            Self::U32(indices) => Self::U32(expand_indices(&indices, mode, count)),
        }
    }

    fn append(&mut self, incoming: Self) {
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

#[derive(Debug, Clone, PartialEq, Default)]
pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Indices,
    /// Extra UV pairs in vertex order, with local sets 2 and above grouped per vertex.
    pub extra_uvs: Vec<[f32; 2]>,
    pub primitives: Vec<Primitives>,
    pub name: Option<String>,
    pub(crate) vert_offset: usize,
    pub(crate) idx_offset: usize,
}

impl MeshData {
    pub(crate) fn import_meshes(document: &gltf::Document, buffers: &[BufferData], materials: &[Material]) -> ImportResult<Vec<Self>> {
        let meshes = std::thread::scope(|scope| {
            let threads: Vec<_> = document
                .meshes()
                .map(|mesh| {
                    let mesh_id = mesh.index();
                    mesh.primitives()
                        .map(|prim| scope.spawn(move || PrimData::read_primitive(buffers, materials, mesh_id, prim)))
                        .collect::<Vec<_>>()
                })
                .collect();

            threads
                .into_iter()
                .zip(document.meshes())
                .map(|(prim_jhs, mesh)| {
                    // Join every worker even when a primitive failed, so a later
                    // worker panic cannot escape through the thread scope.
                    let prims: Vec<_> = prim_jhs
                        .into_iter()
                        .enumerate()
                        .map(|(primitive, jh)| {
                            jh.join().map_err(|_| ImportError::InvalidPrimitive {
                                mesh: mesh.index(),
                                primitive,
                                reason: "mesh import worker panicked".into(),
                            })?
                        })
                        .collect();
                    let mut data = MeshData {
                        name: mesh.name().map(str::to_string),
                        ..Default::default()
                    };
                    for (primitive, primdata) in prims.into_iter().enumerate() {
                        data.append_primitives(primdata?, mesh.index(), primitive)?;
                    }
                    Ok(data)
                })
                .collect::<Vec<_>>()
        });
        meshes.into_iter().collect()
    }

    fn append_primitives(&mut self, prims: PrimData, mesh: usize, primitive: usize) -> ImportResult<()> {
        let invalid = |reason: &str| ImportError::InvalidPrimitive {
            mesh,
            primitive,
            reason: reason.into(),
        };
        let vert_offset = self.vertices.len();
        let idx_offset = self.indices.len();
        let (vertex_offset, vertex_count) =
            mesh_range(vert_offset, prims.positions.len()).ok_or_else(|| invalid("vertex buffer exceeds the 32-bit index range"))?;
        let (index_offset, index_count) =
            mesh_range(idx_offset, prims.indices.len()).ok_or_else(|| invalid("index buffer exceeds the 32-bit index range"))?;
        let extra_uv_count = u32::try_from(prims.extra_uvs.len()).map_err(|_| invalid("extra UV count exceeds the 32-bit index range"))?;
        let extra_uv_offset = if prims.extra_uvs.is_empty() {
            0
        } else {
            let (offset, _) = prims
                .extra_uvs
                .len()
                .checked_mul(prims.positions.len())
                .and_then(|count| mesh_range(self.extra_uvs.len(), count))
                .ok_or_else(|| invalid("extra UV buffer exceeds the 32-bit index range"))?;
            for vertex in 0..prims.positions.len() {
                self.extra_uvs.extend(prims.extra_uvs.iter().map(|coords| coords[vertex]));
            }
            offset
        };

        let verts = prims
            .positions
            .into_iter()
            .zip(prims.normals)
            .zip(prims.tangents)
            .zip(prims.texcoords0)
            .zip(prims.texcoords1)
            .zip(prims.colors)
            .map(|(((((position, normal), tangent), texcoord0), texcoord1), color)| Vertex {
                position,
                normal: arr_extend(normal.map(f32_to_i16norm), 0),
                tangent: tangent.map(f32_to_i16norm),
                texcoord0,
                texcoord1,
                color,
            });
        self.vertices.extend(verts);
        self.indices.append(prims.indices);
        self.vert_offset = vert_offset;
        self.idx_offset = idx_offset;

        self.primitives.push(Primitives {
            index_offset,
            index_count,
            vertex_offset,
            vertex_count,
            position_bounds: prims.position_bounds,
            mode: prims.mode,
            attributes: prims.attributes,
            material: prims.material,
            uv_sets: prims.uv_sets,
            extra_uv_offset,
            extra_uv_count,
        });
        Ok(())
    }
}

fn mesh_range(offset: usize, count: usize) -> Option<(u32, u32)> {
    let offset = u32::try_from(offset).ok()?;
    let count = u32::try_from(count).ok()?;
    offset.checked_add(count)?;
    Some((offset, count))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MeshId(pub usize);

struct PrimData {
    mode: PrimitiveMode,
    attributes: VertexAttribs,
    material: Option<MaterialId>,
    uv_sets: TextureUvSets,
    position_bounds: BoundingBox,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    tangents: Vec<[f32; 4]>,
    texcoords0: Vec<[f32; 2]>,
    texcoords1: Vec<[f32; 2]>,
    extra_uvs: Vec<Vec<[f32; 2]>>,
    colors: Vec<[u8; 4]>,
    indices: Indices,
}

impl PrimData {
    fn read_primitive(buffers: &[BufferData], materials: &[Material], mesh: usize, prim: gltf::mesh::Primitive) -> ImportResult<Self> {
        let invalid = |reason| ImportError::InvalidPrimitive {
            mesh,
            primitive: prim.index(),
            reason,
        };
        let vert_count = prim
            .get(&Semantic::Positions)
            .ok_or_else(|| invalid("missing POSITION accessor".into()))?
            .count();
        let bounds = prim.bounding_box();
        let mut attribs = VertexAttribs::default();
        for (semantic, accessor) in prim.attributes() {
            if accessor.count() != vert_count {
                return Err(invalid(format!(
                    "{semantic:?} has {} elements, expected {vert_count}",
                    accessor.count()
                )));
            }
            // The reader uses fixed Rust types for some attributes when calculating byte ranges.
            let layout = (accessor.data_type(), accessor.dimensions());
            let compatible_layout = match semantic {
                Semantic::Positions | Semantic::Normals => layout == (DataType::F32, Dimensions::Vec3),
                Semantic::Tangents => layout == (DataType::F32, Dimensions::Vec4),
                Semantic::TexCoords(_) => matches!(layout, (DataType::F32 | DataType::U8 | DataType::U16, Dimensions::Vec2)),
                Semantic::Colors(0) => {
                    matches!(
                        layout,
                        (DataType::F32 | DataType::U8 | DataType::U16, Dimensions::Vec3 | Dimensions::Vec4)
                    )
                }
                _ => true,
            };
            if !compatible_layout {
                return Err(invalid(format!("{semantic:?} accessor has an unsupported element type")));
            }
            validate_accessor(&accessor, buffers).map_err(|reason| invalid(format!("unreadable {semantic:?} accessor: {reason}")))?;
            match semantic {
                Semantic::Positions => attribs.position = true,
                Semantic::Normals => attribs.normal = true,
                Semantic::Tangents => attribs.tangent = true,
                Semantic::TexCoords(n) => attribs.texcoord = attribs.texcoord.max(n + 1),
                Semantic::Colors(n) => attribs.color = attribs.color.max(n + 1),
                _ => (),
            }
        }
        // glTF tangents depend on the authored normals.
        attribs.tangent &= attribs.normal;
        let mode = prim.mode();
        let material = prim.material().index().map(MaterialId);
        let material_data = material.map(|id| &materials[id.0]).unwrap_or(&Material::DEFAULT);
        let mut uv_sets = TextureUvSets::default();
        let texture_slots = [
            ("base color", material_data.color_tex, &mut uv_sets.base_color),
            (
                "metallic-roughness",
                material_data.metallic_roughness_tex,
                &mut uv_sets.metallic_roughness,
            ),
            ("normal", material_data.normal_tex, &mut uv_sets.normal),
            ("emissive", material_data.emissive_tex, &mut uv_sets.emissive),
            ("occlusion", material_data.occlusion_tex, &mut uv_sets.occlusion),
        ];
        let mut source_sets = Vec::new();
        for (slot, texture, _) in &texture_slots {
            if let Some(texture) = texture {
                let uv_set = texture.uv_set;
                if prim.get(&Semantic::TexCoords(uv_set)).is_none() {
                    return Err(invalid(format!("{slot} texture requires missing TEXCOORD_{uv_set}")));
                }
                source_sets.push(uv_set);
            }
        }
        source_sets.sort_unstable();
        source_sets.dedup();
        let remapped = source_sets.last().is_some_and(|&set| set >= Vertex::INLINE_UVS);
        let inline_uvs = if remapped {
            [source_sets[0], source_sets.get(1).copied().unwrap_or(1)]
        } else {
            [0, 1]
        };
        for (_, texture, selector) in texture_slots {
            if let Some(texture) = texture {
                *selector = if remapped {
                    source_sets
                        .binary_search(&texture.uv_set)
                        .expect("each referenced UV set has a local slot") as u8
                } else {
                    texture.uv_set as u8
                };
            }
        }
        let tangent_uv_set = material_data.normal_tex.map_or(0, |texture| texture.uv_set);
        let tangent_uv_transform = material_data
            .normal_tex
            .map_or(UvTransform::IDENTITY, |texture| texture.transform)
            .affine();

        let reader = prim.reader(|buffer| buffers.get(buffer.index())?.data.get(..buffer.length()));

        let indices = if let Some(accessor) = prim.indices() {
            if accessor.dimensions() != Dimensions::Scalar || !matches!(accessor.data_type(), DataType::U8 | DataType::U16 | DataType::U32)
            {
                return Err(invalid("unreadable index accessor: expected unsigned scalar indices".into()));
            }
            validate_accessor(&accessor, buffers).map_err(|reason| invalid(format!("unreadable index accessor: {reason}")))?;
            let indices = match reader.read_indices().ok_or_else(|| invalid("unreadable index accessor".into()))? {
                ReadIndices::U8(indices) => Indices::U16(indices.map(u16::from).collect()),
                ReadIndices::U16(indices) => Indices::U16(indices.collect()),
                ReadIndices::U32(indices) => Indices::U32(indices.collect()),
            };
            if indices.len() != accessor.count() {
                return Err(invalid(format!("decoded {} indices, expected {}", indices.len(), accessor.count())));
            }
            indices
        } else {
            let count = u32::try_from(vert_count).map_err(|_| invalid("too many vertices to generate indices".into()))?;
            Indices::sequential(count)
        };
        let (list_mode, index_count) = list_topology(mode, indices.len()).map_err(invalid)?;
        if let Some((offset, index)) = indices.iter().enumerate().find(|&(_, index)| index as usize >= vert_count) {
            return Err(invalid(format!(
                "index {index} at element {offset} is outside the {vert_count} vertices"
            )));
        }
        let indices = indices.expand(mode, index_count);
        let mode = list_mode;
        let positions: Vec<_> = reader
            .read_positions()
            .ok_or_else(|| invalid("unreadable POSITION accessor".into()))?
            .collect();
        if positions.len() != vert_count {
            return Err(invalid(format!("decoded {} positions, expected {vert_count}", positions.len())));
        }
        let flat_normals = mode == PrimitiveMode::Triangles && !attribs.normal;
        let normals: Vec<_> = if attribs.normal {
            reader
                .read_normals()
                .ok_or_else(|| invalid("unreadable NORMAL accessor".into()))?
                .collect()
        } else if flat_normals {
            Vec::new()
        } else {
            vec![[0.0; 3]; vert_count]
        };
        let read_texcoords = |source| {
            if let Some(iter) = reader.read_tex_coords(source) {
                let coords: Vec<_> = iter.into_f32().collect();
                if coords.len() != vert_count {
                    return Err(invalid(format!(
                        "decoded {} TEXCOORD_{source} values, expected {vert_count}",
                        coords.len()
                    )));
                }
                Ok(coords)
            } else if prim.get(&Semantic::TexCoords(source)).is_some() {
                Err(invalid(format!("unreadable TEXCOORD_{source} accessor")))
            } else {
                Ok(vec![[0.0; 2]; vert_count])
            }
        };
        let texcoords0 = read_texcoords(inline_uvs[0])?;
        let texcoords1 = read_texcoords(inline_uvs[1])?;
        let extra_uvs = source_sets
            .iter()
            .skip(Vertex::INLINE_UVS as usize)
            .map(|&source| read_texcoords(source))
            .collect::<ImportResult<_>>()?;
        let tangents = if attribs.tangent {
            reader
                .read_tangents()
                .ok_or_else(|| invalid("unreadable TANGENT accessor".into()))?
                .collect()
        } else if flat_normals {
            Vec::new()
        } else {
            vec![[0.0; 4]; vert_count]
        };
        let colors = if let Some(iter) = reader.read_colors(0) {
            iter.into_rgba_f32().map(linear_to_srgb_approx).collect()
        } else {
            vec![[u8::MAX; 4]; vert_count]
        };

        let mut primdata = Self {
            mode,
            attributes: attribs,
            material,
            uv_sets,
            position_bounds: bounds,
            positions,
            normals,
            tangents,
            texcoords0,
            texcoords1,
            extra_uvs,
            colors,
            indices,
        };

        if primdata.colors.len() != vert_count
            || (!flat_normals && (primdata.normals.len() != vert_count || primdata.tangents.len() != vert_count))
        {
            return Err(invalid("decoded vertex attributes have inconsistent lengths".into()));
        }

        let source_indices = if flat_normals {
            let corner_count = u32::try_from(primdata.indices.len())
                .map_err(|_| invalid("triangle corner count exceeds the 32-bit index range".into()))?;
            tracing::debug!(triangle_corners = corner_count, "Generating flat normals");
            Some(primdata.split_triangle_corners(corner_count))
        } else {
            None
        };

        if mode == PrimitiveMode::Triangles && !attribs.tangent {
            let vert_count = primdata.positions.len();
            if prim.get(&Semantic::TexCoords(tangent_uv_set)).is_none() {
                tracing::debug!(vertices = vert_count, "Generating fallback tangents");
                primdata.generate_tangents_fallback();
            } else {
                tracing::debug!(vertices = vert_count, "Generating MikkTSpace tangents");
                let source_coords;
                let texcoords = match inline_uvs {
                    [source, _] if source == tangent_uv_set => &primdata.texcoords0,
                    [_, source] if source == tangent_uv_set => &primdata.texcoords1,
                    _ if material_data.normal_tex.is_some() => &primdata.extra_uvs[usize::from(uv_sets.normal) - inline_uvs.len()],
                    _ => {
                        // Preserve the authored UV0 tangent fallback when remapping displaced it.
                        let coords = read_texcoords(tangent_uv_set)?;
                        source_coords = match &source_indices {
                            Some(indices) => copy_corners(&coords, indices),
                            None => coords,
                        };
                        &source_coords
                    }
                };
                let mut geometry = TangentGeometry {
                    indices: &primdata.indices,
                    positions: &primdata.positions,
                    normals: &primdata.normals,
                    texcoords,
                    transform: tangent_uv_transform,
                    tangents: &mut primdata.tangents,
                };
                generate_tangents(&mut geometry).map_err(|err| invalid(format!("MikkTSpace tangent generation failed: {err}")))?;
            }
        }
        Ok(primdata)
    }

    fn split_triangle_corners(&mut self, corner_count: u32) -> Indices {
        let source_indices = std::mem::replace(&mut self.indices, Indices::sequential(corner_count));
        self.positions = copy_corners(&self.positions, &source_indices);
        self.texcoords0 = copy_corners(&self.texcoords0, &source_indices);
        self.texcoords1 = copy_corners(&self.texcoords1, &source_indices);
        for coords in &mut self.extra_uvs {
            *coords = copy_corners(coords, &source_indices);
        }
        self.colors = copy_corners(&self.colors, &source_indices);
        self.normals = self
            .positions
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|triangle| {
                let [a, b, c] = triangle.map(Vec3A::from_array);
                let normal = (b - a).cross(c - a).normalize_or_zero().to_array();
                [normal; 3]
            })
            .collect();
        self.tangents.resize(self.positions.len(), [0.0; 4]);
        source_indices
    }

    fn generate_tangents_fallback(&mut self) {
        for (tangent, &normal) in self.tangents.iter_mut().zip(&self.normals) {
            *tangent = orthogonal_tangent(normal).unwrap_or(Vec3::ZERO).extend(1.0).to_array();
        }
    }
}

fn validate_accessor(accessor: &Accessor<'_>, buffers: &[BufferData]) -> Result<(), String> {
    let count = accessor.count();
    if count == 0 || u32::try_from(count).is_err() {
        return Err("element count is outside the supported range".into());
    }

    let validate_range = |view: View<'_>, offset: usize, count: usize, element_size: usize| {
        let bytes = BufferData::view_slice(buffers, &view).map_err(|error| error.to_string())?;
        let stride = view.stride().unwrap_or(element_size);
        if stride < element_size {
            return Err(format!("element size exceeds the stride of buffer view {}", view.index()));
        }
        // Check the same endpoint calculation that the glTF reader performs.
        let end = (count - 1)
            .checked_mul(stride)
            .and_then(|last| offset.checked_add(last))
            .and_then(|last| last.checked_add(element_size));
        if end.is_none_or(|end| end > bytes.len()) {
            return Err(format!("element range is outside buffer view {}", view.index()));
        }
        Ok(())
    };

    if let Some(view) = accessor.view() {
        validate_range(view, accessor.offset(), count, accessor.size())?;
    }
    if let Some(sparse) = accessor.sparse() {
        let sparse_count = sparse.count();
        if sparse_count == 0 || sparse_count > count {
            return Err("sparse element count is outside the accessor range".into());
        }
        let indices = sparse.indices();
        validate_range(indices.view(), indices.offset(), sparse_count, indices.index_type().size())?;
        let values = sparse.values();
        validate_range(values.view(), values.offset(), sparse_count, accessor.size())?;
    }
    Ok(())
}

fn list_topology(mode: Mode, count: usize) -> Result<(PrimitiveMode, usize), String> {
    let (list_mode, list_count) = match mode {
        Mode::Points if count > 0 => (PrimitiveMode::Points, Some(count)),
        Mode::Lines if count > 0 && count.is_multiple_of(2) => (PrimitiveMode::Lines, Some(count)),
        Mode::LineLoop if count >= 2 => (PrimitiveMode::Lines, count.checked_mul(2)),
        Mode::LineStrip if count >= 2 => (PrimitiveMode::Lines, (count - 1).checked_mul(2)),
        Mode::Triangles if count > 0 && count.is_multiple_of(3) => (PrimitiveMode::Triangles, Some(count)),
        Mode::TriangleStrip | Mode::TriangleFan if count >= 3 => (PrimitiveMode::Triangles, (count - 2).checked_mul(3)),
        _ => {
            let expected = match mode {
                Mode::Points => "at least 1",
                Mode::Lines => "a positive multiple of 2",
                Mode::LineLoop | Mode::LineStrip => "at least 2",
                Mode::Triangles => "a positive multiple of 3",
                Mode::TriangleStrip | Mode::TriangleFan => "at least 3",
            };
            return Err(format!("{mode:?} has {count} indices or vertices, expected {expected}"));
        }
    };
    let list_count = list_count
        .filter(|&count| u32::try_from(count).is_ok())
        .ok_or_else(|| format!("{mode:?} expands to too many indices"))?;
    Ok((list_mode, list_count))
}

fn expand_indices<I: Copy>(indices: &[I], mode: Mode, count: usize) -> Vec<I> {
    let mut list = Vec::with_capacity(count);
    match mode {
        Mode::LineLoop | Mode::LineStrip => {
            for edge in indices.windows(2) {
                list.extend_from_slice(edge);
            }
            if mode == Mode::LineLoop {
                list.extend([indices[indices.len() - 1], indices[0]]);
            }
        }
        Mode::TriangleStrip => {
            for (face, &[a, b, c]) in indices.array_windows().enumerate() {
                list.extend(if face.is_multiple_of(2) { [a, b, c] } else { [a, c, b] });
            }
        }
        Mode::TriangleFan => {
            for &[a, b] in indices[1..].array_windows() {
                list.extend([a, b, indices[0]]);
            }
        }
        Mode::Points | Mode::Lines | Mode::Triangles => unreachable!("list topologies do not require expansion"),
    }
    list
}

fn orthogonal_tangent(normal: [f32; 3]) -> Option<Vec3> {
    let normal = Vec3::from_array(normal);
    let up = if normal.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
    up.cross(normal).try_normalize()
}

struct TangentGeometry<'a> {
    indices: &'a Indices,
    positions: &'a [[f32; 3]],
    normals: &'a [[f32; 3]],
    texcoords: &'a [[f32; 2]],
    transform: Affine2,
    tangents: &'a mut [[f32; 4]],
}

impl Geometry for TangentGeometry<'_> {
    fn num_faces(&self) -> usize {
        self.indices.len() / 3
    }

    fn num_vertices_of_face(&self, _face: usize) -> usize {
        3
    }

    fn position(&self, face: usize, vert: usize) -> [f32; 3] {
        self.positions[self.indices.at(face * 3 + vert) as usize]
    }

    fn normal(&self, face: usize, vert: usize) -> [f32; 3] {
        self.normals[self.indices.at(face * 3 + vert) as usize]
    }

    fn tex_coord(&self, face: usize, vert: usize) -> [f32; 2] {
        let uv = self.texcoords[self.indices.at(face * 3 + vert) as usize];
        self.transform.transform_point2(uv.into()).to_array()
    }

    fn set_tangent(&mut self, tangent_space: Option<TangentSpace>, face: usize, vert: usize) {
        let index = self.indices.at(face * 3 + vert) as usize;
        let tangent = &mut self.tangents[index];
        if let Some(tangent_space) = tangent_space {
            let [x, y, z, w] = tangent_space.tangent_encoded();
            *tangent = [x, y, z, -w]; // flip bitangent to match glTF coordinates
        } else if tangent[3] == 0.0 {
            // A different corner sharing this vertex may already have supplied a tangent.
            if let Some(axis) = orthogonal_tangent(self.normals[index]) {
                *tangent = axis.extend(1.0).to_array();
            }
        }
    }
}

fn copy_corners<T: Copy>(values: &[T], indices: &Indices) -> Vec<T> {
    indices.iter().map(|index| values[index as usize]).collect()
}

const I16_MAX_F: f32 = i16::MAX as f32;
const U8_MAX_F: f32 = u8::MAX as f32;

fn f32_to_i16norm(n: f32) -> i16 {
    (n * I16_MAX_F) as i16
}

fn arr_extend<T>([x, y, z]: [T; 3], w: T) -> [T; 4] {
    [x, y, z, w]
}

fn linear_to_srgb_approx([x, y, z, a]: [f32; 4]) -> [u8; 4] {
    let color = Vec3 { x, y, z };
    let srgb = color.powf(1.0 / 2.2).extend(a) * U8_MAX_F;
    srgb.to_array().map(|n| n as u8)
}

#[cfg(test)]
mod tests {
    use super::{Indices, mesh_range};

    #[test]
    fn checks_accumulated_mesh_ranges_at_the_u32_boundary() {
        let limit = u32::MAX as usize;
        assert_eq!(mesh_range(limit - 1, 1), Some((u32::MAX - 1, 1)));
        assert_eq!(mesh_range(limit, 1), None);
        if let Some(oversized) = limit.checked_add(1) {
            assert_eq!(mesh_range(oversized, 0), None);
            assert_eq!(mesh_range(0, oversized), None);
        }
    }

    #[test]
    fn generates_sequential_indices_at_the_u16_boundary() {
        let count = u32::from(u16::MAX) + 1;
        let Indices::U16(narrow) = Indices::sequential(count) else {
            panic!("the last index fits in a u16");
        };
        assert_eq!(narrow.len(), count as usize);
        assert_eq!(narrow.last(), Some(&u16::MAX));

        let Indices::U32(wide) = Indices::sequential(count + 1) else {
            panic!("the last index requires a u32");
        };
        assert_eq!(wide.len(), count as usize + 1);
        assert_eq!(wide.last(), Some(&count));
    }
}

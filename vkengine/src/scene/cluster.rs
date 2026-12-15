//! Split validated, packed triangle draws without changing their vertex or material records.
use crate::MeshRenderData;
use crate::model::{Aabb, Indices, MeshData, Vertex};
use ash::vk;
use glam::Vec3;
use meshoptimizer_rs::{Index, MeshletSettings, Positions, Workspace, build_meshlets_spatial_generic};

type Draw = (MeshRenderData, Option<Aabb>);

pub(super) fn partition(
    mesh: &MeshData, packed: &mut Indices, draws: Vec<Draw>, settings: MeshletSettings, workspace: &mut Workspace,
) -> Vec<Draw> {
    // A native mesh can reuse index ranges, including for different vertex bases.
    // Never rewrite indices another draw depends on.
    let mut ranges: Vec<_> = mesh.primitives.iter().enumerate().map(|(i, p)| (i, p.index_range())).collect();
    ranges.sort_unstable_by_key(|(_, r)| r.start);
    let mut shared = vec![false; ranges.len()];
    let mut end = 0;
    for (i, (id, range)) in ranges.iter().enumerate() {
        shared[*id] = range.start < end || ranges.get(i + 1).is_some_and(|(_, next)| next.start < range.end);
        end = end.max(range.end);
    }
    let mut output = Vec::with_capacity(draws.len());
    for (((mut draw, bounds), primitive), shared) in draws.into_iter().zip(&mesh.primitives).zip(shared) {
        if draw.topology != vk::PrimitiveTopology::TRIANGLE_LIST || draw.uses_blending() || bounds.is_none() {
            output.push((draw, bounds));
            continue;
        }
        let vertices = &mesh.vertices[primitive.vertex_range()];
        let start = draw.index_offset as usize;
        let mut range = start..start + draw.index_count as usize;
        if shared {
            let base = packed.len();
            let Some(end) = base.checked_add(range.len()).filter(|&end| u32::try_from(end).is_ok()) else {
                output.push((draw, bounds));
                continue;
            };
            match packed {
                Indices::U16(indices) => indices.extend_from_within(range),
                Indices::U32(indices) => indices.extend_from_within(range),
            }
            range = base..end;
            draw.index_offset = base as u32;
        }
        let result = match packed {
            Indices::U16(indices) => split(&mut indices[range], vertices, draw, settings, workspace, &mut output),
            Indices::U32(indices) => split(&mut indices[range], vertices, draw, settings, workspace, &mut output),
        };
        if let Err(error) = result {
            // Partitioning is optional. No indices have been changed if the builder fails.
            tracing::warn!(
                ?error,
                primitive = draw.record_index,
                "Keeping original draw after clustering failed"
            );
            output.push((draw, bounds));
        }
    }
    output
}

fn split<I: Index>(
    indices: &mut [I], vertices: &[Vertex], draw: MeshRenderData, settings: MeshletSettings, workspace: &mut Workspace, out: &mut Vec<Draw>,
) -> Result<(), meshoptimizer_rs::Error> {
    let positions = Positions::from_interleaved(bytemuck::cast_slice(vertices), vertices.len(), size_of::<Vertex>() / 4, 0)?;
    let built = build_meshlets_spatial_generic(indices, positions, settings, (settings.max_triangles / 4).max(1), 0.5, workspace)?;
    // The library's 8-bit vertex references limit individual meshlets. Preserve its
    // spatial order and expand local references into the original index format.
    let mut cursor = 0;
    for m in &built.meshlets {
        let start = cursor;
        let mut min = Vec3::INFINITY;
        let mut max = Vec3::NEG_INFINITY;
        let base = m.vertex_offset as usize;
        let refs = &built.vertices[base..base + m.vertex_count as usize];
        for index in refs {
            let p = Vec3::from_array(vertices[index.to_u32() as usize].position);
            min = min.min(p);
            max = max.max(p);
        }
        let offset = m.triangle_offset as usize;
        let count = m.triangle_count as usize * 3;
        for &local in &built.triangles[offset..offset + count] {
            indices[cursor] = refs[local as usize];
            cursor += 1;
        }
        let cluster = MeshRenderData {
            index_offset: draw.index_offset + start as u32,
            index_count: count as u32,
            ..draw
        };
        out.push((cluster, Some(Aabb { min, max })));
    }
    debug_assert_eq!(cursor, indices.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MeshAlphaMode,
        model::{MaterialDesc, MeshPrimitive},
        scene::upload::resolve_draw,
    };

    // Interleave two distant quads so that chopping the original index list
    // into pairs of triangles would produce bounds spanning both quads.
    fn fixture(wide: bool) -> (MeshData, Draw) {
        let mut vertices = vec![Vertex::default()];
        for x in [0., 100.] {
            for (dx, y) in [(0., 0.), (1., 0.), (0., 1.), (1., 1.)] {
                vertices.push(Vertex {
                    position: [x + dx, y, 0.],
                    ..Default::default()
                });
            }
        }
        let indices = vec![0u16, 1, 2, 4, 5, 6, 2, 1, 3, 6, 5, 7];
        let bounds = Some(Aabb {
            min: Vec3::ZERO,
            max: Vec3::new(101., 1., 0.),
        });
        let primitive = MeshPrimitive {
            indices: 0..12,
            vertices: 1..9,
            bounds,
            has_normals: true,
            ..Default::default()
        };
        let (mut draw, _) = resolve_draw(&primitive, &MaterialDesc::default()).unwrap();
        draw.record_index = 13;
        let mesh = MeshData {
            vertices,
            indices: if wide {
                Indices::U32(indices.into_iter().map(u32::from).collect())
            } else {
                Indices::U16(indices)
            },
            primitives: vec![primitive],
            ..Default::default()
        };
        (mesh, (draw, bounds))
    }

    #[test]
    fn preserves_triangles_winding_vertex_base_and_records() {
        for wide in [false, true] {
            let (mesh, (mut draw, bounds)) = fixture(wide);
            draw.alpha_mode = MeshAlphaMode::Mask;
            draw.index_offset = 3;
            let mut packed = match &mesh.indices {
                Indices::U16(v) => Indices::U16([&[7; 3][..], v].concat()),
                Indices::U32(v) => Indices::U32([&[7; 3][..], v].concat()),
            };
            let draws = partition(
                &mesh,
                &mut packed,
                vec![(draw, bounds)],
                MeshletSettings {
                    max_triangles: 2,
                    ..Default::default()
                },
                &mut Workspace::default(),
            );
            assert_eq!(packed.len(), 15);
            assert_eq!(packed.iter().take(3).collect::<Vec<_>>(), [7; 3]);
            assert_eq!(draws.len(), 2);
            let mut triangles = Vec::new();
            for (d, b) in draws {
                assert_eq!((d.vertex_offset, d.record_index, d.index_count), (1, 13, 6));
                let b = b.unwrap();
                assert_eq!(b.max.x - b.min.x, 1.);
                let indices = packed
                    .in_range(d.index_offset as usize..(d.index_offset + d.index_count) as usize)
                    .unwrap()
                    .collect::<Vec<_>>();
                for &index in &indices {
                    let position = Vec3::from_array(mesh.vertices[(index + d.vertex_offset) as usize].position);
                    assert!(position.cmpge(b.min).all() && position.cmple(b.max).all());
                }
                triangles.extend(indices.chunks_exact(3).map(|t| t.to_vec()));
            }
            triangles.sort();
            assert_eq!(triangles, [[0, 1, 2], [2, 1, 3], [4, 5, 6], [6, 5, 7]]);
        }
    }

    #[test]
    fn meshlet_vertex_limit_splits_draws_below_the_triangle_budget() {
        for wide in [false, true] {
            let (mesh, draw) = fixture(wide);
            let mut packed = mesh.indices.clone();
            let settings = MeshletSettings {
                max_vertices: 4,
                max_triangles: 8,
            };
            let draws = partition(&mesh, &mut packed, vec![draw], settings, &mut Workspace::default());
            assert_eq!(draws.len(), 2);
            let mut origins = Vec::new();
            for (i, (d, bounds)) in draws.iter().enumerate() {
                assert_eq!((d.index_offset, d.index_count, d.record_index), (i as u32 * 6, 6, 13));
                let bounds = bounds.unwrap();
                assert_eq!(bounds.max.x - bounds.min.x, 1.);
                origins.push(bounds.min.x as u32);
                for index in packed.in_range(i * 6..i * 6 + 6).unwrap() {
                    let p = Vec3::from_array(mesh.vertices[(index + d.vertex_offset) as usize].position);
                    assert!(p.cmpge(bounds.min).all() && p.cmple(bounds.max).all());
                }
            }
            origins.sort_unstable();
            assert_eq!(origins, [0, 100]);
        }
    }

    #[test]
    fn overlapping_draws_keep_independent_indices() {
        let (mut mesh, (draw, bounds)) = fixture(false);
        mesh.primitives.push(mesh.primitives[0].clone());
        let blend = MeshRenderData {
            alpha_mode: MeshAlphaMode::Blend,
            ..draw
        };
        let mut packed = mesh.indices.clone();
        let draws = partition(
            &mesh,
            &mut packed,
            vec![(draw, bounds), (blend, bounds)],
            MeshletSettings {
                max_triangles: 2,
                ..Default::default()
            },
            &mut Workspace::default(),
        );
        assert_eq!(draws.len(), 3);
        assert_eq!(draws[2].0.index_offset, 0);
        assert!(draws[..2].iter().all(|(d, _)| d.index_offset >= 12));
        assert!(packed.iter().take(12).eq(mesh.indices.iter()));
    }

    #[test]
    fn skips_unbounded_transmissive_and_non_triangle_draws() {
        let (mesh, (draw, bounds)) = fixture(true);
        for (d, b) in [
            (draw, None),
            (
                MeshRenderData {
                    has_transmission: true,
                    ..draw
                },
                bounds,
            ),
            (
                MeshRenderData {
                    topology: vk::PrimitiveTopology::LINE_LIST,
                    ..draw
                },
                bounds,
            ),
        ] {
            let mut packed = mesh.indices.clone();
            let draws = partition(
                &mesh,
                &mut packed,
                vec![(d, b)],
                MeshletSettings {
                    max_triangles: 1,
                    ..Default::default()
                },
                &mut Workspace::default(),
            );
            assert_eq!(draws.len(), 1);
            assert_eq!(draws[0].1, b);
            assert_eq!(packed, mesh.indices);
        }
    }
}

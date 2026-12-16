//! Local-space surface samples are shared by every instance of a primitive.
use super::*;
use crate::model::{Aabb, Indices, Vertex};
use crate::renderer::MeshGeometry;
use crate::{MeshAlphaMode, MeshRenderData};
use glam::Vec3;

// Each lane gets three UNORM16 coordinates relative to the local bounding box
// and an octahedral normal. 0xffff denotes a two-sided sample.
pub(in crate::scene) type Samples = [[u32; 2]; 32];
pub(in crate::scene) type MeshSamples = Vec<(usize, Samples)>;

fn encode_normal(n: Vec3) -> u32 {
    let v = n / n.abs().element_sum();
    let mut xy = v.truncate();
    if v.z < 0.0 {
        // Match the shader's >= 0 fold even for negative zero.
        let sign = xy.map(|x| if x >= 0.0 { 1.0 } else { -1.0 });
        xy = (1.0 - glam::Vec2::new(v.y.abs(), v.x.abs())) * sign;
    }
    let p = (xy * 126.0).round().as_ivec2() + glam::IVec2::splat(127);
    p.x as u32 | ((p.y as u32) << 8)
}

pub(in crate::scene) fn generate(
    vertices: &[Vertex], indices: &Indices, primitives: impl Iterator<Item = (MeshRenderData, Option<Aabb>)>,
) -> MeshSamples {
    let mut result = Vec::new();
    let mut areas = Vec::new();
    for (index, (draw, bounds)) in primitives.enumerate() {
        let Some(bounds) = bounds.filter(Aabb::is_valid) else { continue };
        if draw.alpha_mode != MeshAlphaMode::Opaque || draw.topology != vk::PrimitiveTopology::TRIANGLE_LIST {
            continue;
        }
        let triangle = |i: usize| {
            [0, 1, 2].map(|k| {
                let id = indices.at(draw.index_offset as usize + 3 * i + k) as usize;
                Vec3::from_array(vertices[draw.vertex_offset as usize + id].position)
            })
        };
        areas.clear();
        let mut total = 0.0;
        for i in 0..draw.triangle_count() as usize {
            let [a, b, c] = triangle(i);
            total += (b - a).cross(c - a).length();
            areas.push(total);
        }
        if total <= 0.0 || !total.is_finite() {
            continue;
        }
        let extent = (bounds.max - bounds.min).max(Vec3::splat(f32::MIN_POSITIVE));
        let samples = std::array::from_fn(|lane| {
            // Low-discrepancy area selection and uniform barycentric sampling.
            let i = lane as u32 + 1;
            let pick = (i.reverse_bits() as f32 / 4294967296.0) * total;
            let [a, b, c] = triangle(areas.partition_point(|&x| x <= pick).min(areas.len() - 1));
            let u = (i as f32 * 0.7548777).fract().sqrt();
            let v = (i as f32 * 0.5698403).fract();
            let point = a.lerp(b.lerp(c, v), u);
            let q = (((point - bounds.min) / extent).clamp(Vec3::ZERO, Vec3::ONE) * 65535.0)
                .round()
                .as_uvec3();
            let normal = if draw.cull_mode.contains(vk::CullModeFlags::BACK) {
                encode_normal((b - a).cross(c - a))
            } else {
                0xffff
            };
            [q.x | (q.y << 16), q.z | (normal << 16)]
        });
        result.push((index, samples));
    }
    result
}

// Only needed when enabling sorting for an already uploaded model. Read the
// packed buffers once per model, never once per mesh or per frame.
pub(in crate::scene) fn read_geometry(geometry: &MeshGeometry<Vertex>) -> VulkanResult<(Vec<Vertex>, Indices)> {
    fn read<T: bytemuck::Pod>(src: &VkBuffer) -> VulkanResult<Vec<T>> {
        let mut staging = src.device().allocate_cpu_buffer(src.size(), vk::BufferUsageFlags::TRANSFER_DST)?;
        src.copy_to(&staging, 0)?;
        let mut values = vec![T::zeroed(); src.size() as usize / size_of::<T>()];
        // SAFETY: The blocking copy completed and the packed source contains only initialized POD values.
        unsafe { staging.map()?.read_bytes(bytemuck::cast_slice_mut(&mut values), 0) };
        Ok(values)
    }
    let (vertices, indices, ty) = geometry.buffers();
    let indices = match ty {
        vk::IndexType::UINT16 => Indices::U16(read(indices)?),
        vk::IndexType::UINT32 => Indices::U32(read(indices)?),
        _ => unreachable!("scene upload uses u16 or u32 indices"),
    };
    Ok((read(vertices)?, indices))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{MaterialDesc, MeshPrimitive};
    use crate::scene::upload::resolve_draw;

    #[test]
    fn packed_samples_respect_offsets_area_and_normal_direction() {
        let vertices = [Vec3::ZERO, Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::ZERO, Vec3::Y, 3. * Vec3::X].map(|position| Vertex {
            position: position.to_array(),
            ..Default::default()
        });
        let primitive = MeshPrimitive {
            vertices: 1..7,
            indices: 3..9,
            ..Default::default()
        };
        let (draw, _) = resolve_draw(&primitive, &MaterialDesc::default()).unwrap();
        let bounds = Some(Aabb {
            min: Vec3::ZERO,
            max: Vec3::new(3., 1., 0.),
        });
        let mut masked = draw;
        masked.alpha_mode = MeshAlphaMode::Mask;
        let draws = [(draw, None), (masked, bounds), (draw, bounds)];
        let narrow = Indices::U16(vec![0, 0, 0, 0, 1, 2, 3, 4, 5]);
        let wide = Indices::U32(narrow.iter().collect());
        let result = generate(&vertices, &narrow, draws.into_iter());
        assert_eq!(result, generate(&vertices, &wide, draws.into_iter()));
        assert_eq!(result.len(), 1);
        let (index, samples) = result[0];
        assert_eq!(index, 2);
        assert_eq!(size_of::<Samples>(), 256);
        assert_eq!(samples.iter().filter(|p| p[1] >> 16 == encode_normal(Vec3::Z)).count(), 8);
        assert_eq!(samples.iter().filter(|p| p[1] >> 16 == encode_normal(-Vec3::Z)).count(), 24);
        assert!(samples.iter().all(|p| p[1] & 0xffff == 0));
        let zero = Indices::U16(vec![0; 9]);
        assert!(generate(&vertices, &zero, draws.into_iter()).is_empty());
    }
}

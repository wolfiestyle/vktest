//! Object-space tangent frames for R16G16B16A16_SNORM vertex attributes.
use glam::{Mat3, Quat, Vec3, Vec4};

const SCALE: f32 = i16::MAX as f32;

/// Pack a right-handed rotation in XYZW order. The sign of W stores the
/// glTF bitangent sign. W = 0 reserves XYZ for a standalone normal.
pub fn pack_tangent_frame(normal: [f32; 3], tangent: [f32; 4]) -> [i16; 4] {
    let n = Vec3::from(normal).normalize_or_zero();
    let t = Vec4::from(tangent);
    let b = n.cross(t.truncate()).normalize_or_zero();
    if t.w == 0.0 || b == Vec3::ZERO {
        return n.extend(0.0).to_array().map(|c| (c * SCALE).round() as i16);
    }
    let mut q = Quat::from_mat3(&Mat3::from_cols(b.cross(n), b, n)).normalize();
    // q and -q encode the same rotation. Keep W nonzero even at half turns.
    if (q.w < 0.0) != (t.w < 0.0) {
        q = -q;
    }
    q.w = q.w.abs().max(1.0 / SCALE).copysign(t.w);
    q.to_array().map(|c| (c * SCALE).round() as i16)
}

/// CPU equivalent of vertex fetch and the object-space shader decode.
pub fn unpack_tangent_frame(frame: [i16; 4]) -> ([f32; 3], [f32; 4]) {
    let v = Vec4::from(frame.map(|c| c as f32 / SCALE));
    if v.w == 0.0 {
        return (v.truncate().normalize_or_zero().to_array(), [0.0; 4]);
    }
    let q = Quat::from_array(v.to_array()).normalize();
    ((q * Vec3::Z).to_array(), (q * Vec3::X).extend(q.w.signum()).to_array())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn basis(n: Vec3) -> (Vec3, Vec3) {
        let s = if n.z >= 0.0 { 1.0 } else { -1.0 };
        let a = -1.0 / (s + n.z);
        let b = n.x * n.y * a;
        (
            Vec3::new(1.0 + s * n.x * n.x * a, s * b, -s * n.x),
            Vec3::new(b, s + n.y * n.y * a, -n.y),
        )
    }

    // Previous normal + signed angle codec, kept as a precision baseline.
    fn angle_round_trip(n: Vec3, t: Vec3, sign: f32) -> (Vec3, Vec3, f32) {
        let n = ((n.normalize() * SCALE).round() / SCALE).normalize();
        let (u, v) = basis(n);
        let turns = t.dot(v).atan2(t.dot(u)) / TAU;
        let code = (turns * SCALE).round() as i32;
        let w = sign * (code.rem_euclid(i16::MAX as i32) + 1) as f32 / SCALE;
        let (sin, cos) = ((w.abs() - 1.0 / SCALE) * TAU).sin_cos();
        (n, u * cos + v * sin, w.signum())
    }

    fn quaternion_round_trip(n: Vec3, t: Vec3, sign: f32) -> (Vec3, Vec3, f32) {
        let frame = pack_tangent_frame(n.to_array(), t.extend(sign).to_array());
        let (normal, tangent) = unpack_tangent_frame(frame);
        (Vec3::from(normal), Vec4::from(tangent).truncate(), tangent[3])
    }

    fn errors(n: Vec3, t: Vec3, sign: f32, decoded: (Vec3, Vec3, f32)) -> [f32; 3] {
        let (nn, tt, handedness) = decoded;
        assert_eq!(handedness, sign);
        assert!(nn.dot(tt).abs() < 1e-6);
        // acos(dot) loses small angles when the dot product rounds to one.
        let angle = |a: Vec3, b: Vec3| a.cross(b).length().atan2(a.dot(b)).to_degrees();
        [angle(n, nn), angle(t, tt), angle(sign * n.cross(t), sign * nn.cross(tt))]
    }

    #[test]
    fn angular_error() {
        measure("angle", angle_round_trip, [0.0016, 0.0059, 0.0059]);
        measure("quaternion", quaternion_round_trip, [0.0045; 3]);
    }

    fn measure(codec: &str, round_trip: impl Fn(Vec3, Vec3, f32) -> (Vec3, Vec3, f32), limits: [f32; 3]) {
        const COUNT: usize = 100_000;
        let mut samples = [const { Vec::new() }; 3];
        for i in 0..COUNT {
            // Fibonacci sphere with an independent rotation around each normal.
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / COUNT as f64;
            let r = (1.0 - z * z).sqrt();
            let (y, x) = (i as f64 * 2.399963229728653).sin_cos();
            let n = Vec3::new((r * x) as f32, (r * y) as f32, z as f32);
            let u = n.cross(Vec3::Z).normalize();
            let (sin, cos) = (i as f64 * std::f64::consts::SQRT_2).sin_cos();
            let t = u * cos as f32 + n.cross(u) * sin as f32;
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            for (values, error) in samples.iter_mut().zip(errors(n, t, sign, round_trip(n, t, sign))) {
                values.push(error);
            }
        }
        for ((name, limit), mut values) in ["normal", "tangent", "bitangent"].into_iter().zip(limits).zip(samples) {
            values.sort_unstable_by(f32::total_cmp);
            let mean = values.iter().copied().map(f64::from).sum::<f64>() / COUNT as f64;
            let p99 = values[COUNT * 99 / 100];
            let max = values[COUNT - 1];
            println!("{codec} {name} (degrees): mean {mean:.7}, p99 {p99:.7}, max {max:.7}");
            assert!(max < limit, "{name}: {max}");
        }
    }

    #[test]
    fn half_turns_preserve_handedness() {
        for axis in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(1.0, 2.0, 3.0).normalize()] {
            for w in [-0.25 / SCALE, 0.0, 0.25 / SCALE] {
                let q = Quat::from_xyzw(axis.x, axis.y, axis.z, w).normalize();
                let (n, t) = (q * Vec3::Z, q * Vec3::X);
                for sign in [-1.0, 1.0] {
                    let packed = pack_tangent_frame(n.to_array(), t.extend(sign).to_array());
                    assert_eq!(packed[3], sign as i16);
                    let decoded = quaternion_round_trip(n, t, sign);
                    assert!(errors(n, t, sign, decoded).into_iter().all(|e| e < 0.0047));
                }
            }
        }
        assert_eq!(unpack_tangent_frame([0; 4]), ([0.0; 3], [0.0; 4]));
        assert_eq!(unpack_tangent_frame([0, i16::MAX, 0, 0]), (Vec3::Y.to_array(), [0.0; 4]));
    }

    #[test]
    fn poles_equator_and_angle_wrap() {
        for n in [Vec3::Z, -Vec3::Z, Vec3::X, Vec3::new(0.6, 0.8, -0.00001)] {
            let (u, v) = basis(n);
            for turns in [0.0, -0.25 / SCALE, -1.0 / SCALE, 0.5] {
                let (sin, cos) = (turns * TAU).sin_cos();
                for sign in [-1.0, 1.0] {
                    let t = u * cos + v * sin;
                    assert!(
                        errors(n, t, sign, quaternion_round_trip(n, t, sign))
                            .into_iter()
                            .all(|e| e < 0.0045)
                    );
                    assert!(errors(n, t, sign, angle_round_trip(n, t, sign)).into_iter().all(|e| e < 0.0059));
                }
            }
        }
        assert_eq!(pack_tangent_frame(Vec3::Z.to_array(), [0.0; 4]), [0, 0, i16::MAX, 0]);
    }
}

use base64::{Engine as _, engine::general_purpose::STANDARD};
use glam::Vec3;
use gltf_import::{GltfData, ImportError, Indices, PrimitiveMode};

fn compressed_box() -> String {
    // Khronos glTF Sample Assets, Box/glTF-Draco/Box.bin, © 2017 Cesium, CC BY 4.0.
    // https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Box
    // https://creativecommons.org/licenses/by/4.0/
    const BOX: &str = "RFJBQ08CAgEBAAAACAwBCwAAA19bCgEBEFUEXOONRgL/AAAAAQABAAkDAAECAQEJAwAAAwEBAQADAwEwARADACSWEwokBAAAAAD/BwAAAAAAvwAAAL8AAAC/AACAPwsGAwEBAQEBQAEA/wAAAH8AAAD/AqFBCAAA";
    // Offset the original Draco payload and add an ordinary normalized UV accessor.
    let mut bytes = vec![0; 4];
    bytes.extend(STANDARD.decode(BOX).unwrap());
    bytes.extend([255, 127, 0, 0].repeat(24));
    let uri = STANDARD.encode(&bytes);
    format!(
        r#"{{
            "asset": {{"version": "2.0"}},
            "extensionsUsed": ["KHR_draco_mesh_compression"],
            "extensionsRequired": ["KHR_draco_mesh_compression"],
            "buffers": [{{"uri": "data:application/octet-stream;base64,{uri}", "byteLength": {length}}}],
            "bufferViews": [
                {{"buffer": 0, "byteOffset": 4, "byteLength": 118}},
                {{"buffer": 0, "byteOffset": 124, "byteLength": 96, "byteStride": 4}}
            ],
            "accessors": [
                {{"componentType": 5123, "count": 36, "type": "SCALAR"}},
                {{"componentType": 5126, "count": 24, "type": "VEC3"}},
                {{"componentType": 5126, "count": 24, "type": "VEC3", "min": [-0.501, -0.501, -0.501], "max": [0.501, 0.501, 0.501]}},
                {{"bufferView": 1, "componentType": 5121, "normalized": true, "count": 24, "type": "VEC2"}}
            ],
            "meshes": [{{"primitives": [{{
                "attributes": {{"POSITION": 2, "NORMAL": 1, "TEXCOORD_1": 3}},
                "indices": 0,
                "extensions": {{"KHR_draco_mesh_compression": {{
                    "bufferView": 0, "attributes": {{"POSITION": 1, "NORMAL": 0}}
                }}}}
            }}]}}]
        }}"#,
        length = bytes.len()
    )
}

#[test]
fn imports_required_draco_mesh_with_an_ordinary_attribute() {
    let model = GltfData::from_memory(compressed_box().as_bytes()).unwrap();
    let mesh = &model.meshes[0];
    assert_eq!(mesh.vertices.len(), 24);
    assert_eq!(mesh.primitives[0].mode, PrimitiveMode::Triangles);
    assert_eq!(mesh.primitives[0].index_count, 36);
    let Indices::U16(indices) = &mesh.indices else {
        panic!("expected 16-bit indices");
    };
    assert_eq!(indices.len(), 36);
    for triangle in indices.chunks_exact(3) {
        let vertices = [triangle[0], triangle[1], triangle[2]].map(|index| mesh.vertices[usize::from(index)]);
        let [a, b, c] = vertices.map(|vertex| Vec3::from_array(vertex.position));
        let face_normal = (b - a).cross(c - a).normalize();
        for vertex in vertices {
            assert!(vertex.position.iter().all(|value| (value.abs() - 0.5).abs() < 0.001));
            let [x, y, z, _] = vertex.normal.map(|component| f32::from(component) / f32::from(i16::MAX));
            assert!(face_normal.dot(Vec3::new(x, y, z)) > 0.99);
            assert_eq!(vertex.texcoord1[0], 1.0);
            assert!((vertex.texcoord1[1] - 127.0 / 255.0).abs() < f32::EPSILON);
        }
    }
}

#[test]
fn reports_truncated_draco_payload_with_primitive_context() {
    let json = compressed_box().replace("\"byteLength\": 118", "\"byteLength\": 10");
    let error = GltfData::from_memory(json.as_bytes()).unwrap_err();
    assert!(
        matches!(error, ImportError::InvalidPrimitive { mesh: 0, primitive: 0, ref reason }
        if reason.contains("Draco decode failed")),
        "{error}"
    );
}

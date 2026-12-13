use base64::{Engine as _, engine::general_purpose::STANDARD};
use gltf_import::{GltfData, ImportError, Indices, PrimitiveMode};

// The fixtures have axis-aligned frames. Allow for SNORM16 quantization.
fn axis(c: f32) -> i8 {
    assert!((c - c.round()).abs() < 0.00011);
    c.round() as i8
}

fn normal(vertex: &gltf_import::Vertex) -> [i8; 3] {
    gltf_import::unpack_tangent_frame(vertex.normal_tangent).0.map(axis)
}

fn tangent(vertex: &gltf_import::Vertex) -> [i8; 4] {
    gltf_import::unpack_tangent_frame(vertex.normal_tangent).1.map(axis)
}

fn triangle_model(indices: &[u8], count: usize, primitives: &str) -> String {
    triangle_model_with_uvs(indices, count, primitives, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
}

fn triangle_model_with_uvs(indices: &[u8], count: usize, primitives: &str, uvs: [[f32; 2]; 3]) -> String {
    triangle_model_with_accessors(&[(indices, count, 5121)], primitives, uvs)
}

fn triangle_model_with_accessors(index_accessors: &[(&[u8], usize, u32)], primitives: &str, uvs: [[f32; 2]; 3]) -> String {
    let positions = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let normals = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let mut bytes: Vec<_> = positions
        .into_iter()
        .chain(normals)
        .chain(uvs.into_iter().flatten())
        .flat_map(f32::to_le_bytes)
        .collect();
    let index_start = bytes.len();
    let mut accessors = String::new();
    for &(indices, count, component_type) in index_accessors {
        let start = bytes.len().next_multiple_of(4);
        bytes.resize(start, 0);
        bytes.extend_from_slice(indices);
        let offset = start - index_start;
        accessors.push_str(&format!(
            r#", {{"bufferView": 3, "byteOffset": {offset}, "componentType": {component_type}, "count": {count}, "type": "SCALAR"}}"#
        ));
    }
    let encoded = STANDARD.encode(&bytes);
    let length = bytes.len();
    let index_bytes = length - index_start;
    format!(
        r#"{{
            "asset": {{"version": "2.0"}},
            "buffers": [{{"uri": "data:application/octet-stream;base64,{encoded}", "byteLength": {length}}}],
            "bufferViews": [
                {{"buffer": 0, "byteLength": 36}},
                {{"buffer": 0, "byteOffset": 36, "byteLength": 36}},
                {{"buffer": 0, "byteOffset": 72, "byteLength": 24}},
                {{"buffer": 0, "byteOffset": 96, "byteLength": {index_bytes}}}
            ],
            "accessors": [
                {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]}},
                {{"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"}},
                {{"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"}}{accessors}
            ],
            "meshes": [{{"primitives": [{primitives}]}}]
        }}"#
    )
}

#[test]
fn reports_malformed_triangle_indices() {
    for (indices, count, attributes, expected) in [
        (&[0, 1, 2, 0][..], 4, "", "positive multiple of 3"),
        (&[0, 1, 99][..], 3, "", "index 99 at element 2"),
        (&[0, 1, 99][..], 3, r#", "NORMAL": 1, "TEXCOORD_0": 2"#, "index 99 at element 2"),
        (&[0, 1][..], 3, "", "unreadable index accessor"),
    ] {
        let primitive = format!(r#"{{"attributes": {{"POSITION": 0{attributes}}}, "indices": 3}}"#);
        let model = triangle_model(indices, count, &primitive);
        let error = GltfData::from_memory(model.as_bytes()).unwrap_err();
        assert!(
            matches!(&error, ImportError::InvalidPrimitive { mesh: 0, primitive: 0, reason } if reason.contains(expected)),
            "unexpected error: {error}"
        );
    }
}

#[test]
fn mesh_views_must_fit_the_declared_buffer_length() {
    let model = triangle_model(&[0, 1, 2], 3, r#"{"attributes":{"POSITION":0},"indices":3}"#);
    // The payload still has all 99 bytes, but the declaration excludes the last index.
    let model = model.replacen(r#""byteLength": 99"#, r#""byteLength": 98"#, 1);
    let error = GltfData::from_memory(model.as_bytes()).unwrap_err();
    assert!(
        matches!(&error, ImportError::InvalidPrimitive { mesh: 0, primitive: 0, reason } if reason.contains("Buffer view 3 is outside its buffer")),
        "{error}"
    );
}

#[test]
fn sparse_mesh_accessor_values_must_fit_their_buffer_view() {
    for (value_length, valid) in [(12, true), (11, false)] {
        let encoded = STANDARD.encode([0; 16]);
        let model = format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "buffers": [{{"uri": "data:application/octet-stream;base64,{encoded}", "byteLength": 16}}],
                "bufferViews": [
                    {{"buffer": 0, "byteLength": 1}},
                    {{"buffer": 0, "byteOffset": 4, "byteLength": {value_length}}}
                ],
                "accessors": [{{
                    "componentType": 5126, "count": 1, "type": "VEC3", "min": [0,0,0], "max": [0,0,0],
                    "sparse": {{
                        "count": 1, "indices": {{"bufferView": 0, "componentType": 5121}},
                        "values": {{"bufferView": 1}}
                    }}
                }}],
                "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "mode": 0}}]}}]
            }}"#
        );
        let result = GltfData::from_memory(model.as_bytes());
        if valid {
            assert_eq!(result.unwrap().meshes[0].vertices[0].position, [0.0; 3]);
        } else {
            assert!(
                matches!(result, Err(ImportError::InvalidPrimitive { ref reason, .. }) if reason.contains("element range is outside buffer view 1")),
                "{result:?}"
            );
        }
    }
}

#[test]
fn expands_mixed_primitive_modes_and_preserves_offsets() {
    let strip = [0u32, 1, 2, 0].map(u32::to_le_bytes).concat();
    let model = triangle_model_with_accessors(
        &[(&strip, 4, 5125)],
        r#"{"attributes":{"POSITION":0},"mode":0},
           {"attributes":{"POSITION":0},"mode":2},
           {"attributes":{"POSITION":0},"mode":3},
           {"attributes":{"POSITION":0,"NORMAL":1},"indices":3,"mode":5},
           {"attributes":{"POSITION":0},"mode":6}"#,
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
    );
    let data = GltfData::from_memory(model.as_bytes()).unwrap();
    let mesh = &data.meshes[0];
    let Indices::U32(indices) = &mesh.indices else {
        panic!("expected the authored u32 indices to promote the entire mesh");
    };

    let expected: [(PrimitiveMode, &[u32]); 5] = [
        (PrimitiveMode::Points, &[0, 1, 2]),
        (PrimitiveMode::Lines, &[0, 1, 1, 2, 2, 0]),
        (PrimitiveMode::Lines, &[0, 1, 1, 2]),
        (PrimitiveMode::Triangles, &[0, 1, 2, 1, 0, 2]),
        (PrimitiveMode::Triangles, &[0, 1, 2]),
    ];
    assert_eq!(mesh.primitives.len(), expected.len());
    let mut index_offset = 0;
    let vertex_offsets = [0, 0, 0, 3, 6];
    for (i, (primitive, (mode, expected_indices))) in mesh.primitives.iter().zip(expected).enumerate() {
        assert_eq!(primitive.topology, mode);
        assert_eq!(primitive.attributes.normal, i == 3);
        assert!(!primitive.attributes.tangent);
        assert_eq!(primitive.has_normals, mode == PrimitiveMode::Triangles);
        assert_eq!(primitive.has_tangents, mode == PrimitiveMode::Triangles);
        assert_eq!(primitive.indices.start, index_offset);
        assert_eq!(primitive.vertex_range(), vertex_offsets[i]..vertex_offsets[i] + 3);
        assert_eq!(&indices[primitive.index_range()], expected_indices);
        index_offset += expected_indices.len() as u32;
    }
    assert_eq!(normal(&mesh.vertices[mesh.primitives[4].vertex_range().start]), [0, 0, 1]);
}

#[test]
fn validates_counts_before_expanding_primitive_modes() {
    for (mode, count, expected) in [
        (1, 3, "multiple of 2"),
        (2, 1, "at least 2"),
        (3, 1, "at least 2"),
        (5, 2, "at least 3"),
        (6, 2, "at least 3"),
    ] {
        let primitive = format!(r#"{{"attributes":{{"POSITION":0}},"mode":{mode},"indices":3}}"#);
        let model = triangle_model(&[0, 1, 2][..count], count, &primitive);
        let error = GltfData::from_memory(model.as_bytes()).unwrap_err();
        assert!(
            matches!(&error, ImportError::InvalidPrimitive { reason, .. } if reason.contains(expected)),
            "{error}"
        );
    }
}

#[test]
fn widens_u8_and_keeps_authored_u16_and_u32_indices() {
    let u8_indices = [0, 2, 1];
    let u16_indices = [0u16, 2, 1].map(u16::to_le_bytes).concat();
    let u32_indices = [0u32, 2, 1].map(u32::to_le_bytes).concat();
    for (bytes, component_type, expected) in [
        (&u8_indices[..], 5121, Indices::U16(vec![0, 2, 1])),
        (&u16_indices, 5123, Indices::U16(vec![0, 2, 1])),
        (&u32_indices, 5125, Indices::U32(vec![0, 2, 1])),
    ] {
        let model = triangle_model_with_accessors(
            &[(bytes, 3, component_type)],
            r#"{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}"#,
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        );
        let data = GltfData::from_memory(model.as_bytes()).unwrap();
        assert_eq!(data.meshes[0].indices, expected);
        assert_eq!(data.meshes[0].vertices.len(), 3);
        assert!(data.meshes[0].vertices.iter().all(|v| normal(v) == [0, 0, 1]));
        assert!(data.meshes[0].vertices.iter().all(|v| tangent(v)[0] == 1));
    }
}

#[test]
fn generates_indices_normals_and_tangents_for_an_unindexed_triangle() {
    // The indexed primitive in the same fixture exercises normal generation with reversed winding.
    let model = triangle_model(
        &[0, 2, 1],
        3,
        r#"{"attributes": {"POSITION": 0, "TEXCOORD_0": 2}},
           {"attributes": {"POSITION": 0}, "indices": 3}"#,
    );
    let data = GltfData::from_memory(model.as_bytes()).unwrap();
    let mesh = &data.meshes[0];
    let unindexed = &mesh.primitives[0];
    assert_eq!(unindexed.bounds.unwrap().min.to_array(), [0.0, 0.0, 0.0]);
    assert_eq!(unindexed.bounds.unwrap().max.to_array(), [1.0, 1.0, 0.0]);
    let Indices::U16(indices) = &mesh.indices else {
        panic!("small generated and u8 indices should share a u16 buffer");
    };
    assert_eq!(indices[unindexed.index_range()], [0, 1, 2]);
    for vertex in &mesh.vertices[unindexed.vertex_range()] {
        assert_eq!(normal(vertex), [0, 0, 1]);
        assert_eq!(tangent(vertex), [1, 0, 0, -1]);
    }

    let reversed = &mesh.primitives[1];
    for vertex in &mesh.vertices[reversed.vertex_range()] {
        assert_eq!(normal(vertex), [0, 0, -1]);
    }
}

#[test]
fn generates_the_opposite_tangent_sign_for_mirrored_uvs() {
    let model = triangle_model_with_uvs(
        &[0, 1, 2],
        3,
        r#"{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}"#,
        [[0.0, 1.0], [1.0, 1.0], [0.0, 0.0]],
    );
    let data = GltfData::from_memory(model.as_bytes()).unwrap();

    for vertex in &data.meshes[0].vertices {
        assert_eq!(tangent(vertex), [1, 0, 0, 1]);
    }
}

#[test]
fn supplies_fallback_tangents_only_for_referenced_vertices_with_normals() {
    let model = triangle_model(
        &[0, 0, 1],
        3,
        r#"{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3},
           {"attributes": {"POSITION": 0, "TEXCOORD_0": 2}, "indices": 3}"#,
    );
    let data = GltfData::from_memory(model.as_bytes()).unwrap();
    let tangents: Vec<_> = data.meshes[0].vertices.iter().map(tangent).collect();
    let fallback = [0, -1, 0, 1];
    assert_eq!(tangents, [fallback, fallback, [0; 4], [0; 4], [0; 4], [0; 4]]);
}

#[test]
fn uses_a_tangent_orthogonal_to_the_normal_for_collapsed_uvs() {
    let model = triangle_model_with_uvs(
        &[0, 1, 2],
        3,
        r#"{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}"#,
        [[0.0, 0.0]; 3],
    );
    let data = GltfData::from_memory(model.as_bytes()).unwrap();

    for vertex in &data.meshes[0].vertices {
        assert_eq!(tangent(vertex), [0, -1, 0, 1]);
    }
}

#[test]
fn keeps_generated_tangents_on_vertices_shared_with_a_degenerate_triangle() {
    let model = triangle_model(
        &[0, 1, 2, 0, 0, 1],
        6,
        r#"{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}"#,
    );
    let data = GltfData::from_memory(model.as_bytes()).unwrap();

    for vertex in &data.meshes[0].vertices {
        assert_eq!(tangent(vertex), [1, 0, 0, -1]);
    }
}

#[test]
fn keeps_indices_local_to_each_primitive_in_a_shared_mesh() {
    let indices = [2, 0, 1, 1, 2, 0];
    let model = triangle_model(
        &indices,
        indices.len(),
        r#"{"attributes": {"POSITION": 0}},
           {"attributes": {"POSITION": 0}, "indices": 3}"#,
    );
    let data = GltfData::from_memory(model.as_bytes()).unwrap();
    let mesh = &data.meshes[0];
    let [first, second] = mesh.primitives.as_slice() else {
        panic!("expected two primitives, got {}", mesh.primitives.len());
    };

    assert_eq!(first.vertex_range(), 0..3);
    assert_eq!(second.vertex_range(), 3..9);
    assert_eq!(first.index_range(), 0..3);
    assert_eq!(second.index_range(), 3..9);
    assert_eq!(mesh.vertices.len(), 9);
    assert_eq!(mesh.indices.len(), 9);
    let Indices::U16(packed) = &mesh.indices else {
        panic!("small generated and u8 indices should share a u16 buffer");
    };
    assert_eq!(packed[first.index_range()], [0, 1, 2]);
    assert_eq!(packed[second.index_range()], [0, 1, 2, 3, 4, 5]);
    for (vertex, source) in mesh.vertices[second.vertex_range()].iter().zip(indices) {
        assert_eq!(vertex.position, mesh.vertices[usize::from(source)].position);
    }
}

#[test]
fn splits_corners_for_flat_normals_and_regenerates_tangents() {
    let positions: [[f32; 3]; 4] = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let authored_tangents = [[-1.0_f32, 0., 0., -1.]; 4];
    let uv0 = [[0., 0.], [1., 0.], [0., 1.], [0., 1.]];
    let uv1 = uv0.map(|[u, v]| [u + 2., v + 3.]);
    let uv2 = uv0.map(|[u, v]| [u + 4., v + 5.]);
    let colors = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 255, 255]];
    let mut bytes: Vec<_> = positions
        .into_iter()
        .flatten()
        .chain(authored_tangents.into_iter().flatten())
        .chain([uv0, uv1, uv2].into_iter().flatten().flatten())
        .flat_map(f32::to_le_bytes)
        .chain(colors.into_iter().flatten())
        .collect();
    let index_offset = bytes.len();
    let up = [0, 1, 0];
    let forward = [0, 0, 1];
    for (mode, indices, corners, face_normals) in [
        (4, &[0, 1, 2, 0, 3, 1][..], [0, 1, 2, 0, 3, 1], [forward, up]),
        (5, &[2, 0, 1, 3][..], [2, 0, 1, 0, 3, 1], [forward, up]),
        (6, &[0, 3, 1, 2][..], [3, 1, 0, 1, 2, 0], [up, forward]),
    ] {
        bytes.truncate(index_offset);
        bytes.extend_from_slice(indices);
        let encoded = STANDARD.encode(&bytes);
        let length = bytes.len();
        let count = indices.len();
        let model = format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "buffers": [{{"uri": "data:application/octet-stream;base64,{encoded}", "byteLength": {length}}}],
                "bufferViews": [
                    {{"buffer":0,"byteLength":48}},
                    {{"buffer":0,"byteOffset":48,"byteLength":64}},
                    {{"buffer":0,"byteOffset":112,"byteLength":32}},
                    {{"buffer":0,"byteOffset":144,"byteLength":32}},
                    {{"buffer":0,"byteOffset":176,"byteLength":32}},
                    {{"buffer":0,"byteOffset":208,"byteLength":16}},
                    {{"buffer":0,"byteOffset":{index_offset},"byteLength":{count}}}
                ],
                "accessors": [
                    {{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,0,0],"max":[1,1,1]}},
                    {{"bufferView":1,"componentType":5126,"count":4,"type":"VEC4"}},
                    {{"bufferView":2,"componentType":5126,"count":4,"type":"VEC2"}},
                    {{"bufferView":3,"componentType":5126,"count":4,"type":"VEC2"}},
                    {{"bufferView":4,"componentType":5126,"count":4,"type":"VEC2"}},
                    {{"bufferView":5,"componentType":5121,"count":4,"type":"VEC4","normalized":true}},
                    {{"bufferView":6,"componentType":5121,"count":{count},"type":"SCALAR"}}
                ],
                "images": [{{"uri":"data:image/png;base64,"}}],
                "textures": [{{"source":0}}],
                "materials": [{{
                    "pbrMetallicRoughness": {{
                        "baseColorTexture": {{"index":0}},
                        "metallicRoughnessTexture": {{"index":0,"texCoord":1}}
                    }},
                    "normalTexture": {{"index":0,"texCoord":2}}
                }}],
                "meshes": [{{"primitives":[{{
                    "attributes": {{"POSITION":0,"TANGENT":1,"TEXCOORD_0":2,"TEXCOORD_1":3,"TEXCOORD_2":4,"COLOR_0":5}},
                    "indices":6,"mode":{mode},"material":0
                }}]}}]
            }}"#
        );
        let data = GltfData::from_memory(model.as_bytes()).unwrap();
        let mesh = &data.meshes[0];
        let primitive = &mesh.primitives[0];
        assert_eq!(primitive.vertex_range(), 0..6);
        assert!(!primitive.attributes.tangent);
        assert_eq!(primitive.uvs.normal, 2);
        assert_eq!(primitive.uvs.extra_count, 1);
        assert_eq!(mesh.indices, Indices::U16((0..6).collect()));
        assert_eq!(mesh.extra_uvs, corners.map(|source| uv2[source]));
        for (corner, (&source, vertex)) in corners.iter().zip(&mesh.vertices).enumerate() {
            assert_eq!(vertex.position, positions[source]);
            assert_eq!(vertex.texcoord0, uv0[source]);
            assert_eq!(vertex.texcoord1, uv1[source]);
            assert_eq!(vertex.color, colors[source]);
            assert_eq!(normal(vertex), face_normals[corner / 3]);
            assert_eq!(&tangent(vertex)[..3], &[1, 0, 0]);
            assert_eq!(tangent(vertex)[3].abs(), 1);
        }

        // UV0 still feeds tangent generation when material textures only use UV1 and UV2.
        let displaced_uv0 = model
            .replace(
                r#""baseColorTexture": {"index":0}"#,
                r#""baseColorTexture": {"index":0,"texCoord":2}"#,
            )
            .replace(
                r#""normalTexture": {"index":0,"texCoord":2}"#,
                r#""occlusionTexture": {"index":0,"texCoord":2}"#,
            );
        let other = GltfData::from_memory(displaced_uv0.as_bytes()).unwrap();
        for (vertex, original) in other.meshes[0].vertices.iter().zip(&mesh.vertices) {
            assert_eq!(vertex.normal_tangent, original.normal_tangent);
        }
    }
}

#[test]
fn widens_indices_when_flat_corners_exceed_the_u16_range() {
    let indices = [0, 1, 2].repeat(usize::from(u16::MAX) / 3 + 1);
    let model = triangle_model(&indices, indices.len(), r#"{"attributes":{"POSITION":0},"indices":3}"#);
    let data = GltfData::from_memory(model.as_bytes()).unwrap();
    let mesh = &data.meshes[0];
    assert_eq!(mesh.vertices.len(), indices.len());
    let Indices::U32(indices) = &mesh.indices else {
        panic!("generated corner indices should require a u32 buffer");
    };
    assert_eq!(indices.last(), Some(&((mesh.vertices.len() - 1) as u32)));
}

#[test]
fn promotes_mixed_width_indices_and_shares_vertices() {
    let narrow = [0u16, 1, 2].map(u16::to_le_bytes).concat();
    let wide = [0u32, 2, 1, 1, 2, 0].map(u32::to_le_bytes).concat();
    for (first, second) in [(3, 4), (4, 3)] {
        let primitives = format!(
            r#"{{"attributes": {{"POSITION": 0, "NORMAL": 1}}, "indices": {first}}},
               {{"attributes": {{"POSITION": 0, "NORMAL": 1}}, "indices": {second}}}"#
        );
        let model = triangle_model_with_accessors(
            &[(&narrow, 3, 5123), (&wide, 6, 5125)],
            &primitives,
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        );
        let data = GltfData::from_memory(model.as_bytes()).unwrap();
        let mesh = &data.meshes[0];
        let Indices::U32(indices) = &mesh.indices else {
            panic!("mixed widths should use a u32 buffer");
        };
        let expected: [&[u32]; 2] = [&[0, 1, 2], &[0, 2, 1, 1, 2, 0]];
        let first_indices = expected[first - 3];
        let second_indices = expected[second - 3];
        assert_eq!(mesh.primitives[0].index_range(), 0..first_indices.len());
        assert_eq!(mesh.primitives[1].index_range(), first_indices.len()..9);
        assert_eq!(mesh.primitives[0].vertex_range(), 0..3);
        assert_eq!(mesh.primitives[1].vertex_range(), 0..3);
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(indices, &[first_indices, second_indices].concat());
    }
}

#[test]
fn shares_indices_across_vertex_ranges_but_expands_different_topologies_separately() {
    let model = triangle_model(
        &[0, 1, 2, 0],
        4,
        r#"{"attributes":{"POSITION":0},"indices":3,"mode":1},
           {"attributes":{"POSITION":0,"NORMAL":1},"indices":3,"mode":1},
           {"attributes":{"POSITION":0},"indices":3,"mode":2},
           {"attributes":{"POSITION":0},"indices":3,"mode":2}"#,
    );
    let data = GltfData::from_memory(model.as_bytes()).unwrap();
    let mesh = &data.meshes[0];
    assert_eq!(mesh.indices, Indices::U16(vec![0, 1, 2, 0, 0, 1, 1, 2, 2, 0, 0, 0]));
    assert_eq!(mesh.primitives[0].vertex_range(), 0..3);
    assert_eq!(mesh.primitives[1].vertex_range(), 3..6);
    assert_eq!(mesh.primitives[0].index_range(), 0..4);
    assert_eq!(mesh.primitives[1].index_range(), 0..4);
    assert_eq!(mesh.primitives[2].index_range(), 4..12);
    assert_eq!(mesh.primitives[3].index_range(), 4..12);
}

#[test]
fn validates_shared_indices_against_each_primitive_vertex_count() {
    let model = triangle_model(
        &[0, 1, 2],
        3,
        r#"{"attributes":{"POSITION":0},"indices":3,"mode":0},
           {"attributes":{"POSITION":4},"indices":3,"mode":0}"#,
    );
    // Accessor 4 views the same position data, but only exposes the first two vertices.
    let index_accessor = r#"{"bufferView": 3, "byteOffset": 0, "componentType": 5121, "count": 3, "type": "SCALAR"}"#;
    let model = model.replace(
        index_accessor,
        &format!(r#"{index_accessor}, {{"bufferView":0,"componentType":5126,"count":2,"type":"VEC3","min":[0,0,0],"max":[1,0,0]}}"#),
    );
    let error = GltfData::from_memory(model.as_bytes()).unwrap_err();
    assert!(matches!(
        error,
        ImportError::InvalidPrimitive { mesh: 0, primitive: 1, reason }
            if reason == "index 2 at element 2 is outside the 2 vertices"
    ));
}

#[test]
fn shares_generated_tangents_only_for_matching_triangle_inputs() {
    let model = triangle_model_with_accessors(
        &[(&[0, 1, 2], 3, 5121), (&[0, 2, 1], 3, 5121)],
        r#"{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3},
           {"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":4},
           {"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3}"#,
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
    );
    let data = GltfData::from_memory(model.as_bytes()).unwrap();
    let mesh = &data.meshes[0];
    assert_eq!(mesh.vertices.len(), 6);
    assert_eq!(mesh.primitives[0].vertex_range(), 0..3);
    assert_eq!(mesh.primitives[1].vertex_range(), 3..6);
    assert_eq!(mesh.primitives[2].vertex_range(), 0..3);
    assert_eq!(mesh.primitives[2].index_range(), 0..3);
}

#[test]
fn generates_tangents_from_the_transformed_normal_map_uv_set() {
    let model = triangle_model(
        &[0, 1, 2],
        3,
        r#"{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_1": 2}, "indices": 3, "material": 0}"#,
    )
    .replace(
        r#""meshes":"#,
        r#""extensionsUsed": ["KHR_texture_transform"],
           "images": [{"uri": "data:image/png;base64,"}],
           "textures": [{"source": 0}],
           "materials": [{
               "normalTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"texCoord": 1, "rotation": 1.57079632679}}}
           }],
           "meshes":"#,
    );
    let data = GltfData::from_memory(model.as_bytes()).unwrap();
    assert_eq!(data.meshes[0].primitives[0].uvs.normal, 1);
    assert!(data.meshes[0].extra_uvs.is_empty());
    for vertex in &data.meshes[0].vertices {
        let [x, y, z, _] = tangent(vertex);
        assert_eq!([x, y, z], [0, 1, 0]);
    }

    let missing_uv_set = model.replace(r#""TEXCOORD_1""#, r#""TEXCOORD_0""#);
    assert!(matches!(
        GltfData::from_memory(missing_uv_set.as_bytes()),
        Err(ImportError::InvalidPrimitive { reason, .. }) if reason.contains("missing TEXCOORD_1")
    ));

    for source in [2, 64] {
        let attributes = (0..=source)
            .map(|set| format!(r#""TEXCOORD_{set}": 2"#))
            .collect::<Vec<_>>()
            .join(", ");
        let remapped = model
            .replace(r#""TEXCOORD_1": 2"#, &attributes)
            .replace(r#""texCoord": 1"#, &format!(r#""texCoord": {source}"#))
            .replace(
                r#""normalTexture":"#,
                &format!(r#""occlusionTexture": {{"index": 0, "texCoord": {source}}}, "normalTexture":"#),
            );
        let remapped_data = GltfData::from_memory(remapped.as_bytes()).unwrap();
        let mesh = &remapped_data.meshes[0];
        assert_eq!(remapped_data.materials[0].normal_tex.unwrap().uv_set, source);
        assert_eq!(mesh.primitives[0].uvs.normal, 0);
        assert_eq!(mesh.primitives[0].uvs.occlusion, 0);
        for (vertex, original) in mesh.vertices.iter().zip(&data.meshes[0].vertices) {
            assert_eq!(vertex.texcoord0, original.texcoord1);
            assert_eq!(vertex.normal_tangent, original.normal_tangent);
        }

        let three_sets = remapped
            .replace(
                r#""occlusionTexture":"#,
                r#""pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 0, "texCoord": 1}},
                   "occlusionTexture":"#,
            )
            .replace(
                r#""primitives": ["#,
                r#""primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 3}, "#,
            );
        let three_sets_data = GltfData::from_memory(three_sets.as_bytes()).unwrap();
        let mesh = &three_sets_data.meshes[0];
        assert_eq!(mesh.primitives[0].uvs.extra_count, 0);
        let primitive = &mesh.primitives[1];
        assert_eq!(primitive.vertices.start, 3);
        assert_eq!(primitive.uvs.extra_offset, 0);
        assert_eq!(primitive.uvs.extra_count, 1);
        assert_eq!(primitive.uvs.normal, 2);
        assert_eq!(primitive.uvs.occlusion, 2);
        assert_eq!(mesh.extra_uvs, [[0., 0.], [1., 0.], [0., 1.]]);
        for (vertex, original) in mesh.vertices[primitive.vertex_range()].iter().zip(&data.meshes[0].vertices) {
            assert_eq!(vertex.normal_tangent, original.normal_tangent);
        }
    }
}

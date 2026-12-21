use base64::{DecodeError, Engine as _, engine::general_purpose::STANDARD};
use gltf_import::{GltfData, ImageData, ImageId, ImportError};
use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
use std::{io::Cursor, path::Path};

#[test]
fn rejects_invalid_emissive_strength() {
    for strength in ["-1", "1e39"] {
        let model = format!(
            r#"{{"asset": {{"version": "2.0"}}, "extensionsUsed": ["KHR_materials_emissive_strength"],
                "materials": [{{"extensions": {{"KHR_materials_emissive_strength": {{"emissiveStrength": {strength}}}}}}}]}}"#
        );
        let error = GltfData::from_memory(model.as_bytes()).unwrap_err();
        assert!(matches!(error, ImportError::InvalidEmissiveStrength(_)), "{error}");
    }
}

#[test]
fn reports_unrelated_viewless_accessors_when_draco_is_required() {
    let model = br#"{
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_draco_mesh_compression", "KHR_texture_basisu"],
        "extensionsRequired": ["KHR_texture_basisu", "KHR_draco_mesh_compression"],
        "accessors": [{"componentType": 5126, "count": 3, "type": "VEC3"}]
    }"#;

    let error = GltfData::from_memory(model).unwrap_err();
    assert!(matches!(&error, ImportError::Gltf(gltf::Error::Validation(_))), "{error}");
    assert!(error.to_string().contains("accessors[0].bufferView"), "{error}");
}

#[test]
fn warns_only_for_unsupported_optional_extensions() {
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Logs(Mutex<Vec<u8>>);

    impl std::io::Write for &Logs {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let logs = Arc::new(Logs::default());
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .with_writer(Arc::clone(&logs))
        .with_ansi(false)
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let model = br#"{
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_volume", "KHR_texture_basisu", "MSFT_texture_dds", "EXT_meshopt_compression"]
    }"#;
    GltfData::from_memory(model).unwrap();

    let bytes = logs.0.lock().unwrap();
    let output = std::str::from_utf8(&bytes).unwrap();
    assert_eq!(output.lines().count(), 1, "{output}");
    assert!(output.contains("WARN"), "{output}");
    assert!(output.contains("MSFT_texture_dds"), "{output}");
    assert!(output.contains("EXT_meshopt_compression"), "{output}");
    assert!(!output.contains("KHR_materials_volume"), "{output}");
    assert!(!output.contains("KHR_texture_basisu"), "{output}");
}

#[test]
fn lists_all_unsupported_required_extensions_in_one_error() {
    let model = br#"{
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_draco_mesh_compression", "KHR_texture_basisu", "MSFT_texture_dds", "EXT_meshopt_compression"],
        "extensionsRequired": ["KHR_draco_mesh_compression", "KHR_texture_basisu", "EXT_meshopt_compression", "MSFT_texture_dds"],
        "accessors": [{"componentType": 5126, "count": 3, "type": "VEC3"}]
    }"#;

    let error = GltfData::from_memory(model).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Unsupported required glTF extensions: EXT_meshopt_compression, MSFT_texture_dds"
    );
}

#[test]
fn reports_validation_errors_when_required_extensions_are_supported() {
    let model = br#"{
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_draco_mesh_compression", "KHR_texture_basisu"],
        "extensionsRequired": ["KHR_texture_basisu"],
        "accessors": [{"componentType": 5126, "count": 3, "type": "VEC3"}]
    }"#;

    let error = GltfData::from_memory(model).unwrap_err();
    assert!(matches!(&error, ImportError::Gltf(gltf::Error::Validation(_))), "{error}");
    assert!(error.to_string().contains("accessors[0].bufferView"), "{error}");
}

#[test]
fn decodes_embedded_buffer_data_uris() {
    let model = br#"{
        "asset": {"version": "2.0"},
        "buffers": [
            {"byteLength": 4, "uri": "data:application/octet-stream;base64,AAEs/w=="},
            {"byteLength": 4, "uri": "data:application/octet-stream,%00%01%2C%FF"}
        ]
    }"#;
    let data = GltfData::from_memory(model).unwrap();

    assert_eq!(data.buffers.len(), 2);
    for buffer in data.buffers {
        assert_eq!(buffer.data, [0, 1, b',', 255]);
    }
}

#[test]
fn reports_decode_errors_for_malformed_base64_data_uris() {
    for (encoded, expected) in [
        ("AAEs/w", DecodeError::InvalidPadding),
        ("AAEs!w==", DecodeError::InvalidByte(4, b'!')),
        (
            "AAEs/x==",
            DecodeError::InvalidLastSymbol {
                offset: 5,
                symbol: b'x',
                symbol_value: 49,
            },
        ),
    ] {
        let model = format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "buffers": [{{"byteLength": 4, "uri": "data:application/octet-stream;base64,{encoded}"}}]
            }}"#
        );
        let error = GltfData::from_memory(model.as_bytes()).unwrap_err();

        let ImportError::Base64(actual) = error else {
            panic!("expected a base64 decode error for {encoded}, got {error:?}");
        };
        assert_eq!(actual, expected, "{encoded}");
    }
}

#[test]
fn resolves_relative_buffer_uri_against_the_model_directory() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/external_buffer/model.gltf");
    let data = GltfData::from_file(path).unwrap();
    assert_eq!(data.buffers[0].data, include_bytes!("fixtures/external_buffer/payload bytes.txt"));

    let model = include_bytes!("fixtures/external_buffer/model.gltf");
    let error = GltfData::from_memory(model).unwrap_err();
    assert!(matches!(error, ImportError::ExternalFile(path) if path == Path::new("payload bytes.txt")));
}

#[test]
fn reports_a_buffer_shorter_than_its_declared_length() {
    let model = br#"{
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 4, "uri": "data:application/octet-stream;base64,AAEs"}]
    }"#;

    assert!(matches!(
        GltfData::from_memory(model),
        Err(ImportError::BufferSize {
            id: 0,
            actual: 3,
            expected: 4
        })
    ));
}

#[test]
fn decodes_embedded_images_and_marks_color_textures_as_srgb() {
    let pixel = Rgba([32, 64, 96, 128]);
    let mut png = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(RgbaImage::from_pixel(1, 1, pixel))
        .write_to(&mut png, ImageFormat::Png)
        .unwrap();
    let png = png.into_inner();
    let png_len = png.len();
    let png_uri = STANDARD.encode(&png);

    let mut buffer = vec![0; 4];
    buffer.extend_from_slice(&png);
    let buffer_len = buffer.len();
    let buffer_uri = STANDARD.encode(&buffer);
    let model = format!(
        r#"{{
            "asset": {{"version": "2.0"}},
            "buffers": [{{"byteLength": {buffer_len}, "uri": "data:application/octet-stream;base64,{buffer_uri}"}}],
            "bufferViews": [{{"buffer": 0, "byteOffset": 4, "byteLength": {png_len}}}],
            "images": [
                {{"uri": "data:image/png;base64,{png_uri}"}},
                {{"bufferView": 0, "mimeType": "image/png"}},
                {{"uri": "data:image/png;base64,{png_uri}"}}
            ],
            "textures": [{{"source": 2}}, {{"source": 0}}, {{"source": 1}}],
            "materials": [{{
                "pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}, "metallicRoughnessTexture": {{"index": 1}}}},
                "emissiveTexture": {{"index": 2}},
                "normalTexture": {{"index": 1}},
                "occlusionTexture": {{"index": 1}}
            }}]
        }}"#
    );
    let data = GltfData::from_memory(model.as_bytes()).unwrap();

    assert_eq!(data.images.iter().map(|image| image.srgb).collect::<Vec<_>>(), [false, true, true]);
    for image in &data.images {
        assert_eq!(image.mime_type.as_deref(), Some("image/png"));
        let ImageData::Decoded(decoded) = &image.data else {
            panic!("expected a decoded PNG, got {:?}", image.data);
        };
        let decoded = decoded.to_rgba8();
        assert_eq!(decoded.dimensions(), (1, 1));
        assert_eq!(*decoded.get_pixel(0, 0), pixel);
    }
}

#[test]
fn preserves_a_decode_error_on_the_failed_image() {
    let model = br#"{
        "asset": {"version": "2.0"},
        "images": [{"uri": "data:image/png;base64,AAEs/w=="}]
    }"#;
    let data = GltfData::from_memory(model).unwrap();

    let ImageData::Missing(error) = &data.images[0].data else {
        panic!("expected an image decode error, got {:?}", data.images[0].data);
    };
    assert!(matches!(error.as_ref(), ImportError::Image(_)));
}

#[test]
fn retains_the_basis_source_and_optional_core_fallback() {
    let mut png = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(RgbaImage::from_pixel(1, 1, Rgba([32, 64, 96, 128])))
        .write_to(&mut png, ImageFormat::Png)
        .unwrap();
    let png_uri = STANDARD.encode(png.into_inner());
    let model = format!(
        r#"{{
        "asset": {{"version": "2.0"}},
        "extensionsUsed": ["KHR_texture_basisu"],
        "images": [
            {{"uri": "data:image/png;base64,{png_uri}"}},
            {{"uri": "data:application/octet-stream;base64,q0tUWCAyMLsNChoK"}}
        ],
        "textures": [{{"source": 0, "extensions": {{"KHR_texture_basisu": {{"source": 1}}}}}}],
        "materials": [{{"pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}}}}]
    }}"#
    );
    let data = GltfData::from_memory(model.as_bytes()).unwrap();
    assert_eq!(data.textures[0].image, Some(ImageId(0)));
    assert_eq!(data.textures[0].basis_image, Some(ImageId(1)));
    assert_eq!(data.textures[0].srgb, Some(true));
    assert!(matches!(&data.images[0].data, ImageData::Decoded(_)));
    assert!(matches!(&data.images[1].data, ImageData::Ktx2(bytes) if bytes == b"\xABKTX 20\xBB\r\n\x1A\n"));
}

#[test]
fn imports_a_required_basis_source_from_a_buffer_view_without_a_core_source() {
    let model = br#"{
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_texture_basisu"],
        "extensionsRequired": ["KHR_texture_basisu"],
        "buffers": [{"byteLength": 4, "uri": "data:application/octet-stream;base64,AAEs/w=="}],
        "bufferViews": [{"buffer": 0, "byteLength": 4}],
        "images": [{"bufferView": 0, "mimeType": "image/ktx2"}],
        "textures": [{"extensions": {"KHR_texture_basisu": {"source": 0}}}],
        "materials": [{"normalTexture": {"index": 0}}]
    }"#;
    let data = GltfData::from_memory(model).unwrap();
    assert_eq!(data.textures[0].image, None);
    assert_eq!(data.textures[0].basis_image, Some(ImageId(0)));
    assert_eq!(data.textures[0].srgb, Some(false));
    assert!(matches!(&data.images[0].data, ImageData::Ktx2(bytes) if bytes == &[0, 1, b',', 255]));
}

#[test]
fn reports_an_out_of_range_basis_image_index() {
    let model = br#"{
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_texture_basisu"],
        "extensionsRequired": ["KHR_texture_basisu"],
        "textures": [{"extensions": {"KHR_texture_basisu": {"source": 9}}}]
    }"#;
    assert!(matches!(
        GltfData::from_memory(model),
        Err(ImportError::InvalidTexture { texture: 0, reason }) if reason.contains("9")
    ));
}

#[test]
fn imports_required_texture_transforms_per_material_slot() {
    let model = br#"{
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_texture_transform"],
        "extensionsRequired": ["KHR_texture_transform"],
        "images": [{"uri": "data:image/png;base64,"}],
        "textures": [{"source": 0}],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"scale": [30, 30]}}},
                "metallicRoughnessTexture": {"index": 0, "texCoord": 1}
            },
            "normalTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"texCoord": 1, "offset": [0, 1.5], "scale": [1, 4]}}},
            "occlusionTexture": {"index": 0, "texCoord": 1, "extensions": {"KHR_texture_transform": {"texCoord": 0, "rotation": 0.5}}},
            "emissiveTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"offset": [0.25, 0.75]}}}
        }]
    }"#;
    let data = GltfData::from_memory(model).unwrap();
    let material = &data.materials[0];
    assert_eq!(material.color_tex.unwrap().transform.scale, [30.0, 30.0]);
    assert_eq!(material.metallic_roughness_tex.unwrap(), gltf_import::TextureInfo::new(0, 1));
    let normal = material.normal_tex.unwrap();
    assert_eq!(normal.uv_set, 1);
    assert_eq!(normal.transform.offset, [0.0, 1.5]);
    assert_eq!(normal.transform.scale, [1.0, 4.0]);
    let occlusion = material.occlusion_tex.unwrap();
    assert_eq!(occlusion.uv_set, 0);
    assert_eq!(occlusion.transform.rotation, 0.5);
    assert_eq!(occlusion.transform.scale, [1.0, 1.0]);
    assert_eq!(material.emissive_tex.unwrap().transform.offset, [0.25, 0.75]);
}

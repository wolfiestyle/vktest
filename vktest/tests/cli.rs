use std::{fs, path::Path, process::Command};

#[test]
#[ignore = "requires a Vulkan device and a window system"]
fn exits_with_a_model_import_diagnostic_for_an_out_of_range_index() {
    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/invalid-index.gltf");
    let output = Command::new(env!("CARGO_BIN_EXE_vktest"))
        .env_remove("RUST_LOG")
        .env_remove("NO_COLOR")
        .env("CLICOLOR_FORCE", "1")
        .arg("--model")
        .arg(&model)
        .args(["--no-gui", "--window-size=640x400", "--msaa=1", "--frame-limit=1"])
        .output()
        .expect("failed to launch vktest");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(output.stdout.is_empty());
    assert!(!output.stderr.contains(&0x1b), "{stderr}");
    let mut parts = stderr.splitn(4, ' ');
    let date = parts.next().expect("missing log date");
    let time = parts.next().expect("missing log time");
    let offset = parts.next().expect("missing local offset");
    let (seconds, millis) = time.split_once('.').expect("missing milliseconds");
    assert_eq!(date.len(), 10, "{date}");
    assert_eq!(seconds.len(), 8, "{seconds}");
    assert!(millis.len() == 3 && millis.bytes().all(|digit| digit.is_ascii_digit()), "{millis}");
    assert!(
        matches!(
            offset.as_bytes(),
            [b'+' | b'-', b'0'..=b'9', b'0'..=b'9', b':', b'0'..=b'9', b'0'..=b'9']
        ),
        "{offset}"
    );
    assert_eq!(stderr.matches("Model operation failed").count(), 1, "{stderr}");
    assert!(stderr.contains("Model operation failed operation=\"load model\" path="), "{stderr}");
    assert!(stderr.contains("invalid-index.gltf"), "{stderr}");
    assert!(stderr.contains("index 3 at element 2 is outside the 3 vertices"), "{stderr}");
}

#[test]
#[ignore = "requires a Vulkan device and a window system"]
fn loads_startup_assets_before_counting_frames() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("scene.gltf");
    fs::write(
        &model,
        r#"{
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [2] }, { "nodes": [0, 1] }],
            "nodes": [{ "camera": 0 }, { "camera": 1 }, { "mesh": 0, "translation": [0, 0, -2] }],
            "cameras": [
                { "type": "orthographic", "orthographic": { "xmag": 1, "ymag": 1, "znear": 0.1, "zfar": 10 } },
                { "type": "perspective", "perspective": { "yfov": 0.8, "znear": 0.1 } }
            ],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "buffers": [{ "byteLength": 36, "uri": "data:application/octet-stream;base64,AACAvwAAgL8AAAAAAACAPwAAgL8AAAAAAAAAAAAAgD8AAAAA" }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0] }]
        }"#,
    )
    .unwrap();
    let skybox = dir.path().join("sky.hdr");
    let mut hdr = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n".to_vec();
    hdr.extend([128, 128, 128, 129].repeat(8));
    fs::write(&skybox, hdr).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_vktest"))
        .env("RUST_LOG", "info")
        .arg("--model")
        .arg(&model)
        .arg("--place")
        .arg(&model)
        .arg("0,0,0")
        .arg("--skybox")
        .arg(&skybox)
        // The FOV override only succeeds with camera 2 in scene 1.
        .args(["--scene=1", "--camera=2", "--camera-fov=50", "--skybox-size=16"])
        .args(["--window-size=640x400", "--msaa=1", "--frame-limit=1"])
        .output()
        .expect("failed to launch vktest");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr
            .split_once("Loaded asset")
            .is_some_and(|(startup, _)| startup.contains("Generated procedural sky cubemap")),
        "{stderr}"
    );
    assert!(!stderr.contains("Could not generate the default environment"), "{stderr}");
    assert_eq!(stderr.matches("Loaded asset").count(), 3, "{stderr}");
}

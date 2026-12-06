use std::{path::Path, process::Command};

#[test]
fn exits_with_a_model_import_diagnostic_for_an_out_of_range_index() {
    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/invalid-index.gltf");
    let output = Command::new(env!("CARGO_BIN_EXE_vktest"))
        .env_remove("RUST_LOG")
        .env_remove("NO_COLOR")
        .env("CLICOLOR_FORCE", "1")
        .arg("--model")
        .arg(&model)
        // Keep the subprocess headless even if a regression lets the model load.
        .arg("--skybox")
        .arg(&model)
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
        matches!(offset.as_bytes(), [b'+' | b'-', b'0'..=b'9', b'0'..=b'9', b':', b'0'..=b'9', b'0'..=b'9']),
        "{offset}"
    );
    assert_eq!(stderr.matches("Model operation failed").count(), 1, "{stderr}");
    assert!(stderr.contains("Model operation failed operation=\"load model\" path="), "{stderr}");
    assert!(stderr.contains("invalid-index.gltf"), "{stderr}");
    assert!(stderr.contains("index 3 at element 2 is outside the 3 vertices"), "{stderr}");
}

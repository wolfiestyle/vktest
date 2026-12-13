use super::*;
use std::io::Cursor;

fn assert_same(actual: &DynamicImage, expected: &DynamicImage) {
    assert_eq!(actual.color(), image::ColorType::Rgb32F);
    assert_eq!(actual.width(), expected.width());
    assert_eq!(actual.height(), expected.height());
    assert!(actual.as_bytes() == expected.as_bytes(), "RGB32F bytes differ");
}

#[test]
fn all_exponents_and_packet_boundaries_match_original() {
    for signature in ["#?RADIANCE", "#?RGBE"] {
        let mut data = format!("{signature}\nFORMAT=32-bit_rle_rgbe\n\n-Y 17 +X 256\n").into_bytes();
        for y in 0..17u8 {
            data.extend_from_slice(&[2, 2, 1, 0]);
            for value in [255, 1, y] {
                // Two maximum repeats, then two single literals.
                data.extend_from_slice(&[255, value, 255, value, 1, value, 1, value]);
            }
            data.push(128);
            data.extend(0..128u8);
            data.push(128);
            data.extend(128..=255u8);
        }
        let expected = legacy(Cursor::new(&data)).unwrap();
        assert_same(&decode(Cursor::new(&data), 4).unwrap(), &expected);
        // Exercise multiple workers and a short final batch even on single-core CI.
        let mut payload = data.as_slice();
        let (w, h) = decoder(&mut payload).unwrap().dimensions();
        let rows = index_rows(payload, w as usize, h as usize).unwrap().unwrap();
        let parallel = expand(&rows, w as usize, 5).unwrap();
        assert_same(&DynamicImage::ImageRgb32F(parallel), &expected);
    }
}

#[test]
fn legacy_pixels_after_modern_scanline_restart_the_decoder() {
    let mut data = b"#?RADIANCE\n\n-Y 2 +X 8\n".to_vec();
    data.extend_from_slice(&[2, 2, 0, 8, 136, 10, 136, 20, 136, 30, 136, 128]);
    data.extend_from_slice(&[128, 64, 32, 130, 1, 1, 1, 7]);
    assert_same(&decode(Cursor::new(&data), 4).unwrap(), &legacy(Cursor::new(&data)).unwrap());
}

#[test]
fn rejects_bad_width_empty_overlong_and_truncated_runs() {
    for row in [
        &[2, 2, 0, 9, 136, 1, 136, 2, 136, 3, 136, 4][..],
        &[2, 2, 0, 8, 0],
        &[2, 2, 0, 8, 137, 1],
        &[2, 2, 0, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        &[2, 2, 0, 8, 136],
        &[2, 2, 0, 8, 8, 1, 2],
        &[2, 2, 0, 8, 136, 1, 136, 2, 136, 3],
    ] {
        let mut data = b"#?RADIANCE\n\n-Y 1 +X 8\n".to_vec();
        data.extend_from_slice(row);
        assert!(decode(Cursor::new(data), 4).is_err());
    }
}

// Set HDR_DIR, then cargo test -p vkengine --lib profile_hdr -- --ignored --nocapture
#[test]
#[ignore = "compares Radiance maps in HDR_DIR with the original image decoder"]
fn profile_hdr() {
    let dir = std::env::var_os("HDR_DIR").expect("set HDR_DIR to a directory of .hdr files");
    let mut files = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("hdr")))
        .collect::<Vec<_>>();
    files.sort();
    assert!(!files.is_empty());
    for path in files {
        let start = Instant::now();
        let bytes = std::fs::read(&path).unwrap();
        let read = start.elapsed();
        let mut payload = bytes.as_slice();
        let (w, h) = decoder(&mut payload).unwrap().dimensions();
        assert!(index_rows(payload, w as usize, h as usize).unwrap().is_some());
        let run = |direct: bool| {
            let cursor = Cursor::new(&bytes);
            let start = Instant::now();
            let image = if direct {
                decode(cursor, usize::MAX)
            } else {
                DynamicImage::from_decoder(decoder(cursor).unwrap())
            }
            .unwrap();
            (image, start.elapsed())
        };
        let mut timings = [Vec::new(), Vec::new()];
        for i in 0..=5 {
            let (a, t1) = run(i % 2 == 0);
            let (b, t2) = run(i % 2 != 0);
            assert_same(&a, &b);
            if i != 0 {
                timings[i % 2].push(t1);
                timings[1 - i % 2].push(t2);
            }
        }
        for times in &mut timings {
            times.sort();
        }
        println!(
            "{} read={read:?} direct={:?} generic={:?}",
            path.display(),
            timings[0][2],
            timings[1][2]
        );
    }
}

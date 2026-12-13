//! Run with cargo test -p vkengine --lib profile_exr -- --ignored --nocapture.

use super::*;
use exr::prelude::{Encoding, Image, SpecificChannels, WritableImage};
use std::io::Cursor;
use std::time::Duration;

fn fixture(size: Vec2<usize>, encoding: Encoding, half: bool, alpha: bool) -> Vec<u8> {
    fn color(Vec2(x, y): Vec2<usize>) -> [f32; 4] {
        [x as f32 * 0.037, -(y as f32) * 0.031, (x ^ y) as f32, (x % 7) as f32 / 7.0]
    }

    macro_rules! encode {
        ($channels:expr) => {{
            let mut image = Image::from_channels(size, $channels);
            image.layer_data.encoding = encoding;
            image.layer_data.attributes.layer_position = Vec2(-11, 5);
            image.layer_data.attributes.environment_map = Some(EnvironmentMap::LatitudeLongitude);
            image.attributes.chromaticities = Some(Chromaticities {
                red: Vec2(0.64, 0.33),
                green: Vec2(0.30, 0.60),
                blue: Vec2(0.15, 0.06),
                white: Vec2(0.3127, 0.3290),
            });
            let mut out = Cursor::new(Vec::new());
            image.write().to_buffered(&mut out).unwrap();
            out.into_inner()
        }};
    }
    match (half, alpha) {
        (true, true) => encode!(SpecificChannels::rgba(|pos| {
            let [r, g, b, a] = color(pos).map(f16::from_f32);
            (r, g, b, a)
        })),
        (true, false) => encode!(SpecificChannels::rgb(|pos| {
            let [r, g, b, _] = color(pos).map(f16::from_f32);
            (r, g, b)
        })),
        (false, true) => encode!(SpecificChannels::rgba(|pos| {
            let [r, g, b, a] = color(pos);
            (r, g, b, a)
        })),
        (false, false) => encode!(SpecificChannels::rgb(|pos| {
            let [r, g, b, _] = color(pos);
            (r, g, b)
        })),
    }
}

fn compare(bytes: &[u8], direct_first: bool) -> (Duration, Duration) {
    let decode = |direct| {
        let start = Instant::now();
        let image = if direct {
            ExrImage::decode(Cursor::new(bytes), usize::MAX)
        } else {
            ExrImage::decode_generic(Reader::read_from_buffered(Cursor::new(bytes), false).unwrap())
        }
        .unwrap();
        (image, start.elapsed())
    };
    let (first, t1) = decode(direct_first);
    let (second, t2) = decode(!direct_first);
    assert_eq!(first.projection, second.projection);
    assert_eq!(first.chromaticities, second.chromaticities);
    assert_eq!(first.image.size, second.image.size);
    let (format1, data1) = first.image.pixels.texture_data();
    let (format2, data2) = second.image.pixels.texture_data();
    assert_eq!(format1, format2);
    assert_eq!(data1.len(), data2.len());
    if data1 != data2 {
        let index = data1.iter().zip(data2).position(|(a, b)| a != b).unwrap();
        panic!("EXR byte {index} differs: {} vs {}", data1[index], data2[index]);
    }
    if direct_first { (t1, t2) } else { (t2, t1) }
}

#[test]
fn direct_blocks_match_generic_decoder() {
    // Partial edge tiles and scanline blocks, with a nonzero data-window origin.
    for encoding in [Encoding::FAST_LOSSLESS, Encoding::SMALL_LOSSLESS, Encoding::UNCOMPRESSED] {
        for half in [true, false] {
            for alpha in [false, true] {
                let bytes = fixture(Vec2(134, 67), encoding, half, alpha);
                let reader = Reader::read_from_buffered(Cursor::new(&bytes), false).unwrap();
                let sample = if half { SampleType::F16 } else { SampleType::F32 };
                assert_eq!(ExrImage::block_layout(reader.headers()), Some((sample, alpha)));
                compare(&bytes, true);
            }
        }
    }
}

#[test]
fn truncated_block_is_a_decode_error() {
    let mut bytes = fixture(Vec2(134, 67), Encoding::SMALL_LOSSLESS, true, true);
    bytes.truncate(bytes.len() - 8);
    assert!(ExrImage::decode(Cursor::new(bytes), usize::MAX).is_err());
}

#[test]
#[ignore = "benchmarks EXR decoding against the generic reader"]
fn profile_exr() {
    fn bench(name: &str, bytes: &[u8]) {
        let reader = Reader::read_from_buffered(Cursor::new(bytes), false).unwrap();
        assert!(ExrImage::block_layout(reader.headers()).is_some());
        compare(bytes, false);
        let mut direct = Vec::new();
        let mut generic = Vec::new();
        for i in 0..5 {
            let (a, b) = compare(bytes, i % 2 == 0);
            direct.push(a);
            generic.push(b);
        }
        direct.sort();
        generic.sort();
        println!("{name}: direct={:?} generic={:?}", direct[2], generic[2]);
    }
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/skybox.exr");
    bench("4096x2048 skybox", &std::fs::read(path).unwrap());
    for half in [true, false] {
        for alpha in [false, true] {
            let bytes = fixture(Vec2(1024, 512), Encoding::SMALL_LOSSLESS, half, alpha);
            let channels = if alpha { "RGBA" } else { "RGB" };
            let kind = if half { "HALF" } else { "FLOAT" };
            bench(&format!("1024x512 {channels} {kind} ZIP16"), &bytes);
        }
    }
}

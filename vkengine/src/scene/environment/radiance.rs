use image::codecs::hdr::HdrDecoder;
use image::error::DecodingError;
use image::{DynamicImage, ImageDecoder, ImageError, ImageFormat, ImageResult, Rgb32FImage};
use std::io::{Read, Seek};
use std::thread;
use std::time::Instant;

fn decoder(mut reader: impl Read) -> ImageResult<HdrDecoder<impl Read>> {
    let mut signature = [0; 7];
    reader.read_exact(&mut signature)?;
    // Accept the alternate RGBE signature while keeping strict header validation.
    let prefix: &[u8] = match &signature {
        b"#?RGBE\n" => b"#?RADIANCE\n",
        b"#?RGBE\r" => b"#?RADIANCE\r",
        b"#?RADIA" => b"#?RADIA",
        _ => return Err(invalid("invalid Radiance HDR signature")),
    };
    let decoder = HdrDecoder::new(prefix.chain(reader))?;
    image::Limits::default().reserve(decoder.total_bytes())?;
    Ok(decoder)
}

fn invalid(message: &'static str) -> ImageError {
    ImageError::Decoding(DecodingError::new(ImageFormat::Hdr.into(), message))
}

pub(super) fn decode(mut reader: impl Read + Seek) -> ImageResult<DynamicImage> {
    let header = decoder(&mut reader)?;
    let (width, height) = header.dimensions();
    if !(8..=32767).contains(&width) || height == 0 {
        return DynamicImage::from_decoder(header);
    }
    drop(header);

    // At most a marker and four channels of one-byte literals per row.
    // Bound the read even if a small image is followed by unrelated data.
    let started = Instant::now();
    let limit = u64::from(height) * (4 + 8 * u64::from(width));
    let mut bytes = Vec::new();
    reader.by_ref().take(limit).read_to_end(&mut bytes)?;
    let read_time = started.elapsed();
    let start_index = Instant::now();
    let (w, h) = (width as usize, height as usize);
    let Some(rows) = index_rows(&bytes, w, h)? else {
        drop(bytes);
        return legacy(reader);
    };
    let index_time = start_index.elapsed();
    let start_decode = Instant::now();
    // Keep small images on the calling thread and leave cores for concurrent asset loads.
    let max_workers = thread::available_parallelism().map_or(1, usize::from).min(8);
    let workers = max_workers.min((w * h).div_ceil(256 * 1024));
    let batch = h.div_ceil(workers);
    let image = expand(&rows, w, batch)?;
    tracing::debug!(size = ?[width, height], workers = h.div_ceil(batch), ?read_time, ?index_time, decode_time = ?start_decode.elapsed(),
        elapsed = ?started.elapsed(), "Decoded Radiance RGBE scanlines");
    Ok(DynamicImage::ImageRgb32F(image))
}

fn legacy(mut reader: impl Read + Seek) -> ImageResult<DynamicImage> {
    tracing::debug!("Using generic Radiance HDR decoder");
    reader.rewind()?;
    DynamicImage::from_decoder(decoder(reader)?)
}

// A missing component-RLE marker selects the legacy interleaved decoder for
// the whole file. Once a marker is recognized, malformed runs are errors.
fn index_rows(mut bytes: &[u8], width: usize, height: usize) -> ImageResult<Option<Vec<&[u8]>>> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(height)
        .map_err(|_| invalid("HDR scanline index allocation failed"))?;
    for _ in 0..height {
        let Some((&[2, 2, hi, lo], tail)) = bytes.split_first_chunk::<4>() else {
            return Ok(None);
        };
        bytes = tail;
        if hi >= 128 {
            return Ok(None);
        }
        if u16::from_be_bytes([hi, lo]) as usize != width {
            return Err(invalid("HDR scanline width mismatch"));
        }
        let start = bytes;
        for _ in 0..4 {
            let mut remaining = width;
            while remaining != 0 {
                let Some((&tag, tail)) = bytes.split_first() else {
                    return Err(invalid("truncated HDR run"));
                };
                let (count, len) = if tag > 128 {
                    ((tag - 128) as usize, 1)
                } else {
                    (tag as usize, tag as usize)
                };
                if count == 0 || count > remaining {
                    return Err(invalid("invalid HDR run length"));
                }
                bytes = tail.get(len..).ok_or_else(|| invalid("truncated HDR run data"))?;
                remaining -= count;
            }
        }
        rows.push(&start[..start.len() - bytes.len()]);
    }
    Ok(Some(rows))
}

fn expand(rows: &[&[u8]], width: usize, batch: usize) -> ImageResult<Rgb32FImage> {
    // RGBE stores a shared power of two. Exponent zero denotes black.
    let scales: [f32; 256] = std::array::from_fn(|e| if e == 0 { 0.0 } else { 2f64.powi(e as i32 - 136) as f32 });
    // The header decoder already checked the full RGB32F byte count.
    let mut output =
        bytemuck::allocation::try_zeroed_vec::<f32>(width * rows.len() * 3).map_err(|_| invalid("HDR pixel allocation failed"))?;
    let pixels = output.as_chunks_mut::<3>().0;
    let decode_rows = |src: &[&[u8]], dst: &mut [[f32; 3]]| {
        let mut planes = vec![0u8; 4 * width];
        for (mut bytes, row) in src.iter().copied().zip(dst.chunks_exact_mut(width)) {
            // index_rows verified every packet and all four plane lengths.
            for plane in planes.chunks_exact_mut(width) {
                let mut x = 0;
                while x < width {
                    let n = bytes[0] as usize;
                    if n > 128 {
                        plane[x..x + n - 128].fill(bytes[1]);
                        x += n - 128;
                        bytes = &bytes[2..];
                    } else {
                        plane[x..x + n].copy_from_slice(&bytes[1..1 + n]);
                        x += n;
                        bytes = &bytes[1 + n..];
                    }
                }
            }
            let (r, gbe) = planes.split_at(width);
            let (g, be) = gbe.split_at(width);
            let (b, e) = be.split_at(width);
            for i in 0..width {
                let k = scales[e[i] as usize];
                row[i] = [r[i] as f32 * k, g[i] as f32 * k, b[i] as f32 * k];
            }
        }
    };
    thread::scope(|scope| -> ImageResult<()> {
        let mut jobs = rows.chunks(batch).zip(pixels.chunks_mut(batch * width));
        let (first, dest) = jobs.next().unwrap();
        for (src, dst) in jobs {
            let decode_rows = &decode_rows;
            thread::Builder::new().spawn_scoped(scope, move || decode_rows(src, dst))?;
        }
        decode_rows(first, dest);
        Ok(())
    })?;
    Rgb32FImage::from_raw(width as u32, rows.len() as u32, output).ok_or_else(|| invalid("invalid HDR dimensions"))
}

#[cfg(test)]
mod tests;

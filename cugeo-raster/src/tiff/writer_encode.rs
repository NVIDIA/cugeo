// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use self::writer_session::{writer_copy, writer_format, writer_vec, writer_zeroed, WriterVec};

#[derive(Clone, Copy)]
struct BlockGrid {
    width: usize,
    height: usize,
    across: usize,
    down: usize,
    tiled: bool,
}

struct PackedBlock {
    bytes: WriterVec<u8>,
    source_bytes: usize,
}

struct EncodedChunkStats {
    byte_count: u64,
    peak_staging_bytes: usize,
    codec_encode_ns: u64,
    encoded_write_ns: u64,
}

/// Heap allocation requests retained by miniz_oxide 0.9.1's level-six
/// compressor on LP64, separate from its public stack record. Dependency
/// allocation tests freeze this value independently of the admission code.
const DEFLATE_ENCODER_HEAP_REQUESTED_BYTES: usize = 253_614;

/// Pinned weezl 0.1.12 TIFF MSB8 streaming workspace reservation on LP64.
/// At most 3839 additions precede a dictionary reset. Retained capacities
/// can coexist across resets: 4096 50-byte simple nodes, 256 512-byte full
/// nodes, 4128 two-byte keys and one 96-byte state. Vec growth can also keep
/// the old 2048-node simple allocation alive beside its replacement. The
/// caller-supplied stream buffer and input are admitted separately.
const LZW_ENCODER_WORKSPACE_RESERVATION_BYTES: usize =
    4096 * 50 + 256 * 512 + 4128 * 2 + 96 + 2048 * 50;

/// Copies all bands of selected pixels into exact-length native-endian BIP rows.
/// Coordinates and the positive x step are in source pixels. Preflight errors
/// leave the destination unchanged; no destination borrow survives the call.
trait WriterBlockSource {
    fn copy_sampled_row(
        &mut self,
        source_y: usize,
        source_x: usize,
        x_step: usize,
        pixels: usize,
        destination: &mut [u8],
    ) -> Result<()>;
}

impl<S: WriterBlockSource + ?Sized> WriterBlockSource for &mut S {
    fn copy_sampled_row(
        &mut self,
        source_y: usize,
        source_x: usize,
        x_step: usize,
        pixels: usize,
        destination: &mut [u8],
    ) -> Result<()> {
        (**self).copy_sampled_row(source_y, source_x, x_step, pixels, destination)
    }
}

impl WriterBlockSource for writer_staging::WriterStaging {
    fn copy_sampled_row(
        &mut self,
        y: usize,
        x: usize,
        step: usize,
        pixels: usize,
        destination: &mut [u8],
    ) -> Result<()> {
        writer_staging::WriterStaging::copy_sampled_row(self, y, x, step, pixels, destination)
    }
}

impl WriterBlockSource for &NativeRaster<'_> {
    fn copy_sampled_row(
        &mut self,
        source_y: usize,
        source_x: usize,
        x_step: usize,
        pixels: usize,
        destination: &mut [u8],
    ) -> Result<()> {
        if pixels == 0 || x_step == 0 || source_y >= self.height() {
            return Err(Error::InvalidArgument("invalid writer sampled row".into()));
        }
        let last_x = (pixels - 1)
            .checked_mul(x_step)
            .and_then(|n| source_x.checked_add(n))
            .filter(|x| *x < self.width())
            .ok_or_else(|| {
                Error::InvalidArgument("writer sampled row exceeds source width".into())
            })?;
        let element = self.sample_type().size();
        let pixel_bytes = self
            .bands()
            .checked_mul(element)
            .ok_or_else(|| Error::ResourceLimit("writer pixel byte count overflows".into()))?;
        let bytes = pixels
            .checked_mul(pixel_bytes)
            .ok_or_else(|| Error::ResourceLimit("writer row byte count overflows".into()))?;
        if destination.len() != bytes {
            return Err(Error::Buffer(
                "writer sampled row destination extent differs".into(),
            ));
        }
        let row_offset = source_y
            .checked_mul(self.row_stride())
            .ok_or_else(|| Error::Buffer("writer source row offset overflows".into()))?;
        let end = last_x
            .checked_mul(self.pixel_stride())
            .and_then(|n| row_offset.checked_add(n))
            .and_then(|n| n.checked_add((self.bands() - 1).checked_mul(self.band_stride())?))
            .and_then(|n| n.checked_add(element))
            .ok_or_else(|| Error::Buffer("writer source sample extent overflows".into()))?;
        if end > self.extent_bytes() {
            return Err(Error::Buffer(
                "writer sampled row exceeds source extent".into(),
            ));
        }
        for (column, pixel) in destination.chunks_exact_mut(pixel_bytes).enumerate() {
            let source_offset = row_offset + (source_x + column * x_step) * self.pixel_stride();
            for (band, target) in pixel.chunks_exact_mut(element).enumerate() {
                // SAFETY: the checked maximum offset bounds each sample in
                // NativeRaster's retained positive-stride host allocation.
                let sample = unsafe {
                    std::slice::from_raw_parts(
                        self.as_ptr().add(source_offset + band * self.band_stride()),
                        element,
                    )
                };
                target.copy_from_slice(sample);
            }
        }
        Ok(())
    }
}

fn writer_samples_to_little_endian(bytes: &mut [u8], sample_type: NativeSampleType) {
    if cfg!(target_endian = "big") {
        for sample in bytes.chunks_exact_mut(sample_type.size()) {
            sample.reverse();
        }
    }
}

fn output_photometric(bands: &[WriteBandMetadata]) -> Result<(u16, WriterVec<u16>)> {
    let primary = if bands
        .iter()
        .take(3)
        .map(|band| band.color_interpretation)
        .eq([
            ColorInterpretation::Red,
            ColorInterpretation::Green,
            ColorInterpretation::Blue,
        ]) {
        3
    } else if bands
        .first()
        .is_some_and(|band| band.color_interpretation == ColorInterpretation::Gray)
    {
        1
    } else {
        return Err(Error::Unsupported(
            "TIFF output bands must begin with Gray or Red/Green/Blue in source order".into(),
        ));
    };
    let photometric = if primary == 3 { 2 } else { 1 };
    for (index, band) in bands.iter().enumerate() {
        if index < primary {
            let expected = if primary == 1 {
                ColorInterpretation::Gray
            } else {
                [
                    ColorInterpretation::Red,
                    ColorInterpretation::Green,
                    ColorInterpretation::Blue,
                ][index]
            };
            if band.color_interpretation != expected || band.extra_sample.is_some() {
                return Err(Error::InvalidArgument(
                    "primary TIFF color bands cannot declare ExtraSamples".into(),
                ));
            }
        } else {
            match (band.color_interpretation, band.extra_sample) {
                (ColorInterpretation::Undefined, Some(0))
                | (ColorInterpretation::Alpha, Some(1 | 2)) => {}
                _ => {
                    return Err(Error::Unsupported(
                        "extra TIFF bands require Undefined/0 or Alpha/1|2 metadata".into(),
                    ))
                }
            }
        }
    }
    let mut extra_samples = writer_vec(bands.len() - primary)?;
    for band in &bands[primary..] {
        extra_samples.push(band.extra_sample.expect("validated extra sample"))?;
    }
    Ok((photometric, extra_samples))
}

fn block_grid(profile: &RasterWriteProfile) -> Result<BlockGrid> {
    let (width, height, tiled) = match profile.block_layout {
        TiffWriteBlockLayout::Strips { rows_per_strip } => (profile.width, rows_per_strip, false),
        TiffWriteBlockLayout::Tiles { width, height } => (width, height, true),
    };
    let across = profile.width.div_ceil(width);
    let down = profile.height.div_ceil(height);
    across
        .checked_mul(down)
        .ok_or_else(|| Error::ResourceLimit("TIFF block count overflows size_t".into()))?;
    Ok(BlockGrid {
        width,
        height,
        across,
        down,
        tiled,
    })
}

fn gather_block<S: WriterBlockSource>(
    mut source: S,
    profile: &RasterWriteProfile,
    blocks: BlockGrid,
    block_x: usize,
    block_y: usize,
) -> Result<PackedBlock> {
    let x = block_x
        .checked_mul(blocks.width)
        .ok_or_else(|| Error::ResourceLimit("TIFF block x origin overflows".into()))?;
    let y = block_y
        .checked_mul(blocks.height)
        .ok_or_else(|| Error::ResourceLimit("TIFF block y origin overflows".into()))?;
    let actual_width = blocks.width.min(profile.width - x);
    let actual_height = blocks.height.min(profile.height - y);
    let stored_width = if blocks.tiled {
        blocks.width
    } else {
        actual_width
    };
    let stored_height = if blocks.tiled {
        blocks.height
    } else {
        actual_height
    };
    let element = profile.sample_type.size();
    let bytes = stored_width
        .checked_mul(stored_height)
        .and_then(|value| value.checked_mul(profile.bands.len()))
        .and_then(|value| value.checked_mul(element))
        .ok_or_else(|| Error::ResourceLimit("TIFF block byte count overflows size_t".into()))?;
    if bytes > MAX_CHUNK_BYTES {
        return Err(Error::Unsupported(format!(
            "TIFF block requires {bytes} bytes; limit is {MAX_CHUNK_BYTES}"
        )));
    }
    let mut packed = writer_zeroed(bytes)?;
    let stored_row_bytes = stored_width * profile.bands.len() * element;
    let actual_row_bytes = actual_width * profile.bands.len() * element;
    for row in 0..actual_height {
        let start = row * stored_row_bytes;
        let destination = &mut packed[start..start + actual_row_bytes];
        source.copy_sampled_row(y + row, x, 1, actual_width, destination)?;
        writer_samples_to_little_endian(destination, profile.sample_type);
    }
    let source_bytes = actual_width
        .checked_mul(actual_height)
        .and_then(|value| value.checked_mul(profile.bands.len()))
        .and_then(|value| value.checked_mul(element))
        .ok_or_else(|| Error::ResourceLimit("source block byte count overflows".into()))?;
    Ok(PackedBlock {
        bytes: packed,
        source_bytes,
    })
}

fn write_encoded_chunk(
    file: &mut File,
    compression: RasterWriteCompression,
    packed: &[u8],
) -> Result<EncodedChunkStats> {
    struct TimedOutput<'a> {
        file: &'a mut File,
        write_ns: u64,
    }
    impl Write for TimedOutput<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            let started = Instant::now();
            let result = self.file.write(bytes);
            self.write_ns = self.write_ns.saturating_add(elapsed_ns(started));
            result
        }
        fn flush(&mut self) -> std::io::Result<()> {
            let started = Instant::now();
            let result = self.file.flush();
            self.write_ns = self.write_ns.saturating_add(elapsed_ns(started));
            result
        }
    }
    match compression {
        RasterWriteCompression::None => {
            let write_started = Instant::now();
            file.write_all(packed)
                .map_err(|error| Error::Io(format!("write TIFF chunk: {error}")))?;
            Ok(EncodedChunkStats {
                byte_count: packed.len() as u64,
                peak_staging_bytes: packed.len(),
                codec_encode_ns: 0,
                encoded_write_ns: elapsed_ns(write_started),
            })
        }
        RasterWriteCompression::Lzw => {
            let encode_started = Instant::now();
            let mut buffer = writer_zeroed(packed.len().max(1))?;
            let _workspace =
                writer_session::writer_codec_workspace(LZW_ENCODER_WORKSPACE_RESERVATION_BYTES)?;
            let mut encoder =
                weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
            let mut output = TimedOutput { file, write_ns: 0 };
            let mut stream = encoder.into_stream(&mut output);
            stream.set_buffer(&mut buffer);
            let result = stream.encode_all(packed);
            result
                .status
                .map_err(|error| Error::Io(format!("encode/write TIFF LZW chunk: {error}")))?;
            Ok(EncodedChunkStats {
                byte_count: result.bytes_written as u64,
                peak_staging_bytes: packed
                    .len()
                    .checked_add(buffer.capacity_bytes())
                    .ok_or_else(|| Error::ResourceLimit("LZW staging extent overflows".into()))?,
                codec_encode_ns: elapsed_ns(encode_started).saturating_sub(output.write_ns),
                encoded_write_ns: output.write_ns,
            })
        }
        RasterWriteCompression::Deflate => {
            use miniz_oxide::deflate::core::{
                compress_to_output, create_comp_flags_from_zip_params, CompressorOxide, TDEFLFlush,
                TDEFLStatus,
            };
            let encode_started = Instant::now();
            let _heap =
                writer_session::writer_codec_workspace(DEFLATE_ENCODER_HEAP_REQUESTED_BYTES)?;
            let _stack_record =
                writer_session::writer_codec_stack_record(std::mem::size_of::<CompressorOxide>())?;
            let mut compressor = CompressorOxide::new(create_comp_flags_from_zip_params(6, 15, 0));
            let mut byte_count = 0_u64;
            let mut failure = None;
            let mut output = TimedOutput { file, write_ns: 0 };
            let (status, consumed) = compress_to_output(
                &mut compressor,
                packed,
                TDEFLFlush::Finish,
                |chunk| match output.write_all(chunk) {
                    Ok(()) => {
                        if let Some(total) = byte_count.checked_add(chunk.len() as u64) {
                            byte_count = total;
                            true
                        } else {
                            failure =
                                Some(Error::ResourceLimit("Deflate byte count overflows".into()));
                            false
                        }
                    }
                    Err(error) => {
                        failure = Some(Error::Io(format!("write TIFF Deflate chunk: {error}")));
                        false
                    }
                },
            );
            if let Some(error) = failure {
                return Err(error);
            }
            if status != TDEFLStatus::Done || consumed != packed.len() {
                return Err(Error::Io(
                    "Deflate encoder did not finish the input block".into(),
                ));
            }
            Ok(EncodedChunkStats {
                byte_count,
                peak_staging_bytes: packed.len(),
                codec_encode_ns: elapsed_ns(encode_started).saturating_sub(output.write_ns),
                encoded_write_ns: output.write_ns,
            })
        }
        RasterWriteCompression::Jpeg2000Lossless => unreachable!(),
    }
}

#[cfg(test)]
mod writer_block_source_tests {
    use super::*;

    #[test]
    fn profile_only_admission_uses_the_shared_crs_authority_without_pixels() {
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/data/crs_writer.json")).unwrap();
        let cases = reference["cases"].as_array().unwrap();
        assert!(!cases.is_empty());
        for case in cases {
            let mut profile = RasterWriteProfile::new(
                RasterWriteDriver::GeoTiff,
                19,
                17,
                NativeSampleType::U16,
                vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
            )
            .unwrap();
            profile.crs = Some(Crs::from_definition(case["definition"].as_str().unwrap()).unwrap());
            profile.transform = Some([0.0, 1.0, 0.0, 0.0, 0.0, -1.0]);
            profile.pixel_interpretation = PixelInterpretation::Area;
            let plan = RasterWritePlan::new_for_profile(profile).unwrap();
            let keys = &case["keys"];
            let expected = keys["2048"]
                .as_u64()
                .or_else(|| keys["3072"].as_u64())
                .unwrap();
            assert_eq!(
                plan.profile.crs.as_ref().unwrap().epsg(),
                Some(expected as u32)
            );
            assert_eq!(plan.logical_bytes(), 19 * 17 * 2);
        }
        let invalid = RasterWriteProfile::new(
            RasterWriteDriver::Cog,
            19,
            17,
            NativeSampleType::U16,
            vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
        )
        .unwrap();
        assert!(matches!(
            RasterWritePlan::new_for_profile(invalid),
            Err(Error::InvalidArgument(_))
        ));
        let huge = RasterWriteProfile::new(
            RasterWriteDriver::GeoTiff,
            usize::MAX,
            2,
            NativeSampleType::U16,
            vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
        )
        .unwrap();
        assert!(matches!(
            RasterWritePlan::new_for_profile(huge),
            Err(Error::ResourceLimit(_))
        ));
    }

    fn sample_bits(element: usize, band: usize, row: usize, column: usize) -> Vec<u8> {
        (0..element)
            .map(|byte| (band * 53 + row * 17 + column * 3 + byte * 29) as u8)
            .collect()
    }

    #[test]
    fn sampled_rows_preserve_exact_bits_and_source_destination_canaries() {
        for dtype in [
            NativeSampleType::U8,
            NativeSampleType::U16,
            NativeSampleType::I16,
            NativeSampleType::I32,
            NativeSampleType::F32,
            NativeSampleType::F64,
        ] {
            let element = dtype.size();
            let (width, height, bands) = (7, 3, 3);
            for (row, pixel, band) in [(48, 6, 1), (32, 2, 9), (16, 2, 64)] {
                let row_stride = row * element;
                let pixel_stride = pixel * element;
                let band_stride = band * element;
                let extent = (height - 1) * row_stride
                    + (width - 1) * pixel_stride
                    + (bands - 1) * band_stride
                    + element;
                let mut backing = vec![0xa5a5_a5a5_a5a5_a5a5_u64; (extent + 16).div_ceil(8)];
                let all = unsafe {
                    std::slice::from_raw_parts_mut(
                        backing.as_mut_ptr().cast::<u8>(),
                        backing.len() * 8,
                    )
                };
                let input = &mut all[8..8 + extent];
                for c in 0..bands {
                    for y in 0..height {
                        for x in 0..width {
                            let offset = y * row_stride + x * pixel_stride + c * band_stride;
                            input[offset..offset + element]
                                .copy_from_slice(&sample_bits(element, c, y, x));
                        }
                    }
                }
                let before = all.to_vec();
                let source = unsafe {
                    NativeRaster::from_raw(
                        all.as_ptr().add(8),
                        extent,
                        width,
                        height,
                        bands,
                        row_stride,
                        pixel_stride,
                        band_stride,
                        dtype,
                    )
                }
                .unwrap();
                let mut source = &source;
                let forwarded = &mut source;
                let count = 3 * bands * element;
                let mut output = vec![0xcc; count + 16];
                for y in [1, 2] {
                    forwarded
                        .copy_sampled_row(y, 1, 2, 3, &mut output[8..8 + count])
                        .unwrap();
                    let expected: Vec<u8> = [1, 3, 5]
                        .into_iter()
                        .flat_map(|x| (0..bands).flat_map(move |c| sample_bits(element, c, y, x)))
                        .collect();
                    assert_eq!(&output[8..8 + count], expected);
                    assert_eq!(&output[..8], &[0xcc; 8]);
                    assert_eq!(&output[8 + count..], &[0xcc; 8]);
                }
                assert_eq!(all, before);
            }
        }
    }

    #[test]
    fn sampled_row_preflight_errors_preserve_the_entire_destination() {
        let input = [0_u16; 24];
        let source = unsafe {
            NativeRaster::from_raw(
                input.as_ptr().cast(),
                48,
                4,
                2,
                3,
                24,
                6,
                2,
                NativeSampleType::U16,
            )
        }
        .unwrap();
        let mut source = &source;
        for (y, x, step, pixels) in [
            (2, 0, 1, 2),
            (0, 4, 1, 2),
            (0, 0, 0, 2),
            (0, 0, 1, 0),
            (0, 1, usize::MAX, 2),
            (0, 2, 2, 2),
        ] {
            let mut output = [0xcc; 12];
            assert!(matches!(
                source.copy_sampled_row(y, x, step, pixels, &mut output),
                Err(Error::InvalidArgument(_))
            ));
            assert_eq!(output, [0xcc; 12]);
        }
        for length in [11, 13] {
            let mut output = vec![0xcc; length];
            assert!(matches!(
                source.copy_sampled_row(0, 0, 1, 2, &mut output),
                Err(Error::Buffer(_))
            ));
            assert_eq!(output, vec![0xcc; length]);
        }
    }

    #[test]
    fn mutable_source_block_and_overview_gathers_preserve_edge_padding() {
        let (width, height) = (19_usize, 17_usize);
        let input: Vec<u16> = (0..width * height).map(|n| (n * 7) as u16).collect();
        let source = unsafe {
            NativeRaster::from_raw(
                input.as_ptr().cast(),
                input.len() * 2,
                width,
                height,
                1,
                width * 2,
                2,
                2,
                NativeSampleType::U16,
            )
        }
        .unwrap();
        let profile = RasterWriteProfile::new(
            RasterWriteDriver::Cog,
            width,
            height,
            NativeSampleType::U16,
            vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
        )
        .unwrap()
        .with_block_layout(TiffWriteBlockLayout::Tiles {
            width: 16,
            height: 16,
        });
        let blocks = block_grid(&profile).unwrap();
        let mut source = &source;
        let packed = gather_block(&mut source, &profile, blocks, 1, 1).unwrap();
        let expected: Vec<u8> = (0..16)
            .flat_map(|y| {
                (0..16).flat_map(move |x| {
                    if y == 0 && x < 3 {
                        ((16 * width + 16 + x) as u16 * 7).to_le_bytes()
                    } else {
                        [0, 0]
                    }
                })
            })
            .collect();
        assert_eq!(packed.bytes, expected);
        let packed =
            gather_nearest_overview_tile(&mut source, &profile, 4, 5, 5, blocks, 0, 0).unwrap();
        let expected: Vec<u8> = (0..16)
            .flat_map(|y| {
                (0..16).flat_map(move |x| {
                    if y < 5 && x < 5 {
                        ((y * 4 * width + x * 4) as u16 * 7).to_le_bytes()
                    } else {
                        [0, 0]
                    }
                })
            })
            .collect();
        assert_eq!(packed.bytes, expected);
    }
}

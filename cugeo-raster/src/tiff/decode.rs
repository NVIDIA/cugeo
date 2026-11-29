// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn copy_native_sample(
    bytes: &[u8],
    index: usize,
    endian: Endian,
    destination: &mut NativeRasterMut<'_>,
    row: usize,
    column: usize,
    band: usize,
) -> Result<()> {
    let element = destination.sample_type.size();
    let offset = index
        .checked_mul(element)
        .ok_or_else(|| Error::Io("TIFF sample offset overflows".into()))?;
    let end = offset
        .checked_add(element)
        .ok_or_else(|| Error::Io("TIFF sample end overflows".into()))?;
    if end > bytes.len() {
        return Err(Error::Io(format!(
            "TIFF chunk has {} bytes but sample requires {offset}..{end}",
            bytes.len()
        )));
    }
    let destination_offset = row
        .checked_mul(destination.row_stride)
        .and_then(|value| {
            column
                .checked_mul(destination.pixel_stride)?
                .checked_add(value)
        })
        .and_then(|value| {
            band.checked_mul(destination.band_stride)?
                .checked_add(value)
        })
        .ok_or_else(|| Error::Buffer("TIFF destination sample offset overflows".into()))?;
    let output = unsafe {
        std::slice::from_raw_parts_mut(destination.data.add(destination_offset), element)
    };
    if is_native_endian(destination.sample_type, endian) {
        output.copy_from_slice(&bytes[offset..end]);
    } else {
        for (output_byte, input_byte) in output.iter_mut().zip(bytes[offset..end].iter().rev()) {
            *output_byte = *input_byte;
        }
    }
    Ok(())
}

fn sample_type_name(image: &ImageInfo) -> String {
    if let Some(sample_type) = image.sample_type {
        return sample_type.name().into();
    }
    if image
        .bits_per_sample
        .iter()
        .all(|value| *value == image.bits_per_sample[0])
        && image
            .sample_format
            .iter()
            .all(|value| *value == image.sample_format[0])
    {
        let prefix = match image.sample_format[0] {
            1 => "uint",
            2 => "int",
            3 => "float",
            _ => "sample",
        };
        format!("{prefix}{}", image.bits_per_sample[0])
    } else {
        "mixed".into()
    }
}

fn validate_window(image: &ImageInfo, [x, y, width, height]: [usize; 4]) -> Result<()> {
    if width == 0 || height == 0 || x > image.width || y > image.height {
        return Err(Error::InvalidArgument(
            "TIFF source window must be non-empty and in bounds".into(),
        ));
    }
    if width > image.width - x || height > image.height - y {
        return Err(Error::InvalidArgument(
            "TIFF source window exceeds the image".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_native_layout(
    address: usize,
    extent: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    sample_type: NativeSampleType,
) -> Result<()> {
    if width == 0 || height == 0 || bands == 0 {
        return Err(Error::InvalidArgument(
            "native raster width, height, and bands must be nonzero".into(),
        ));
    }
    if address == 0 {
        return Err(Error::Buffer("null native raster pointer".into()));
    }
    let element = sample_type.size();
    if row_stride < element || pixel_stride < element || band_stride < element {
        return Err(Error::Buffer(
            "native raster strides must be positive and at least one element".into(),
        ));
    }
    if address % element != 0
        || row_stride % element != 0
        || pixel_stride % element != 0
        || band_stride % element != 0
    {
        return Err(Error::Buffer(
            "native raster pointer or stride is misaligned".into(),
        ));
    }
    let required = native_required_extent(
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        sample_type,
    )?;
    address
        .checked_add(required)
        .ok_or_else(|| Error::Buffer("native raster address range overflows size_t".into()))?;
    if required > extent {
        return Err(Error::Buffer(format!(
            "native raster layout needs {required} bytes but extent is {extent}"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn native_required_extent(
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    sample_type: NativeSampleType,
) -> Result<usize> {
    let element = sample_type.size();
    (height - 1)
        .checked_mul(row_stride)
        .and_then(|value| value.checked_add((width - 1).checked_mul(pixel_stride)?))
        .and_then(|value| value.checked_add((bands - 1).checked_mul(band_stride)?))
        .and_then(|value| value.checked_add(element))
        .ok_or_else(|| Error::Buffer("native raster byte range overflows size_t".into()))
}

fn is_native_endian(sample_type: NativeSampleType, endian: Endian) -> bool {
    sample_type == NativeSampleType::U8
        || (endian == Endian::Little && cfg!(target_endian = "little"))
        || (endian == Endian::Big && cfg!(target_endian = "big"))
}

fn decoded_chunk_bytes(
    image: &ImageInfo,
    stored_width: usize,
    stored_height: usize,
) -> Result<usize> {
    let sample_type = image.sample_type.ok_or_else(|| {
        Error::Unsupported("TIFF image has no supported native sample type".into())
    })?;
    let samples_per_pixel = if image.planar_configuration == 2 {
        1
    } else {
        image.bands
    };
    stored_width
        .checked_mul(stored_height)
        .and_then(|value| value.checked_mul(samples_per_pixel))
        .and_then(|value| value.checked_mul(sample_type.size()))
        .ok_or_else(|| Error::Io("TIFF decoded chunk size overflows size_t".into()))
}

fn canonical_tiff_bitstream(bytes: &[u8], fill_order: u16) -> Result<std::borrow::Cow<'_, [u8]>> {
    match fill_order {
        1 => Ok(std::borrow::Cow::Borrowed(bytes)),
        2 => {
            let mut canonical = Vec::new();
            canonical.try_reserve_exact(bytes.len()).map_err(|_| {
                Error::ResourceLimit("TIFF bit-order staging allocation failed".into())
            })?;
            canonical.extend(bytes.iter().map(|byte| byte.reverse_bits()));
            Ok(std::borrow::Cow::Owned(canonical))
        }
        _ => Err(Error::Unsupported(
            "unsupported meaning: TIFF FillOrder".into(),
        )),
    }
}

/// Reusable, per-read portable codec state. No state is shared globally and
/// the output allocation is bounded to one decoded TIFF chunk plus one byte
/// used to detect a stream that expands beyond the declared chunk geometry.
pub(crate) struct PortableTiffCodecs {
    lzw: Option<weezl::decode::Decoder>,
    deflate: Option<Box<miniz_oxide::inflate::stream::InflateState>>,
}

/// Exact fixed allocation requests made by the pinned codec owners on the
/// supported LP64 production ABI. weezl 0.1.12 retains one 112-byte decode
/// state, 4096 four-byte links, 4096 two-byte depths, and a 4096-byte rebuild
/// buffer. miniz_oxide 0.9.1 retains one public `InflateState` box. These
/// charges are separate from the per-chunk decoded arena and are frozen by
/// allocation-count/budget tests whenever either dependency changes.
const LZW_OWNER_STATE_REQUESTED_BYTES: usize = 112 + 4096 * 4 + 4096 * 2 + 4096;
const LZW_OWNER_STATE_ALLOCATION_COUNT: usize = 4;
const DEFLATE_OWNER_STATE_REQUESTED_BYTES: usize =
    std::mem::size_of::<miniz_oxide::inflate::stream::InflateState>();
const DEFLATE_OWNER_STATE_ALLOCATION_COUNT: usize = 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PortableCodecRequirements {
    lzw: bool,
    deflate: bool,
}

impl PortableCodecRequirements {
    pub(crate) const fn for_compression(compression: u16) -> Self {
        Self {
            lzw: compression == 5,
            deflate: compression == 8 || compression == 32946,
        }
    }

    pub(crate) fn include(&mut self, compression: u16) {
        let other = Self::for_compression(compression);
        self.lzw |= other.lzw;
        self.deflate |= other.deflate;
    }

    pub(crate) const fn is_empty(self) -> bool {
        !self.lzw && !self.deflate
    }

    pub(crate) const fn owner_state_requested_bytes(self) -> usize {
        (if self.lzw {
            LZW_OWNER_STATE_REQUESTED_BYTES
        } else {
            0
        }) + if self.deflate {
            DEFLATE_OWNER_STATE_REQUESTED_BYTES
        } else {
            0
        }
    }

    pub(crate) const fn owner_state_allocation_count(self) -> usize {
        (if self.lzw {
            LZW_OWNER_STATE_ALLOCATION_COUNT
        } else {
            0
        }) + if self.deflate {
            DEFLATE_OWNER_STATE_ALLOCATION_COUNT
        } else {
            0
        }
    }
}

/// Allocation-free codec failure detail used by the reusable read-many path.
/// Scalar reads convert this to the public, owned error after decoding stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PortableCodecFailure {
    ScratchExtent,
    PositionOverflow,
    LzwStream { input: usize, output: usize },
    DeflateStream { input: usize, output: usize },
    UnsupportedCompression(u16),
    PredictorExtent { actual: usize, expected: usize },
    PredictorScratchExtent { actual: usize, expected: usize },
    PredictorSampleSize(usize),
    FloatingPredictorSampleType(NativeSampleType),
}

impl PortableCodecFailure {
    fn into_error(self, chunk_index: usize, decoded_len: usize) -> Error {
        match self {
            Self::ScratchExtent => Error::Internal(
                "portable TIFF codec scratch does not match its planned extent".into(),
            ),
            Self::PositionOverflow => Error::Io(format!(
                "TIFF codec position overflow while decoding chunk {chunk_index}"
            )),
            Self::LzwStream { input, output } => Error::Io(format!(
                "TIFF LZW chunk {chunk_index} failed after {input} input bytes and {output} output bytes; expected {decoded_len}"
            )),
            Self::DeflateStream { input, output } => Error::Io(format!(
                "TIFF Deflate chunk {chunk_index} failed after {input} input bytes and {output} output bytes; expected {decoded_len}"
            )),
            Self::UnsupportedCompression(compression) => Error::Unsupported(format!(
                "portable TIFF codec does not support compression {compression}"
            )),
            Self::PredictorExtent { actual, expected } => Error::Io(format!(
                "TIFF predictor received {actual} bytes but expected {expected}"
            )),
            Self::PredictorScratchExtent { actual, expected } => Error::Internal(format!(
                "TIFF floating-point predictor scratch has {actual} bytes but expected {expected}"
            )),
            Self::PredictorSampleSize(element) => Error::Unsupported(format!(
                "TIFF horizontal predictor is unsupported for {element}-byte samples"
            )),
            Self::FloatingPredictorSampleType(sample_type) => Error::Unsupported(format!(
                "TIFF floating-point predictor is unsupported for {} samples",
                sample_type.name()
            )),
        }
    }
}

impl PortableTiffCodecs {
    pub(crate) fn new_if_needed(requirements: PortableCodecRequirements) -> Option<Self> {
        (!requirements.is_empty()).then(|| Self::new(requirements))
    }

    pub(crate) fn new(requirements: PortableCodecRequirements) -> Self {
        Self {
            lzw: requirements
                .lzw
                .then(|| weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)),
            deflate: requirements.deflate.then(|| {
                miniz_oxide::inflate::stream::InflateState::new_boxed(miniz_oxide::DataFormat::Zlib)
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_chunk(
        &mut self,
        image: &ImageInfo,
        chunk_index: usize,
        compressed: &[u8],
        decoded_len: usize,
        stored_width: usize,
        stored_height: usize,
        endian: Endian,
    ) -> Result<Vec<u8>> {
        if decoded_len > MAX_CHUNK_BYTES {
            return Err(Error::Unsupported(format!(
                "TIFF decoded chunk is {decoded_len} bytes; limit is {MAX_CHUNK_BYTES}"
            )));
        }
        let scratch_len = portable_codec_payload_bytes(image, decoded_len, stored_width)?;
        let mut decoded = Vec::new();
        decoded
            .try_reserve_exact(scratch_len)
            .map_err(|_| Error::ResourceLimit("TIFF codec scratch allocation failed".into()))?;
        decoded.resize(scratch_len, 0);
        self.decode_chunk_into(
            image,
            compressed,
            &mut decoded,
            decoded_len,
            stored_width,
            stored_height,
            endian,
        )
        .map_err(|failure| failure.into_error(chunk_index, decoded_len))?;
        decoded.truncate(decoded_len);
        Ok(decoded)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_chunk_into(
        &mut self,
        image: &ImageInfo,
        compressed: &[u8],
        decoded: &mut [u8],
        decoded_len: usize,
        stored_width: usize,
        stored_height: usize,
        endian: Endian,
    ) -> std::result::Result<(), PortableCodecFailure> {
        let expected_scratch =
            portable_codec_payload_bytes_infallible(image, decoded_len, stored_width)
                .ok_or(PortableCodecFailure::PositionOverflow)?;
        if decoded.len() != expected_scratch {
            return Err(PortableCodecFailure::ScratchExtent);
        }
        let guarded_len = decoded_len
            .checked_add(1)
            .ok_or(PortableCodecFailure::PositionOverflow)?;
        let (decoded_and_guard, predictor_scratch) = decoded.split_at_mut(guarded_len);
        match image.compression {
            5 => {
                let lzw = self
                    .lzw
                    .as_mut()
                    .expect("LZW codec requirement was retained by the plan");
                lzw.reset();
                let mut input_offset = 0usize;
                let mut output_offset = 0usize;
                loop {
                    let result = lzw.decode_bytes(
                        &compressed[input_offset..],
                        &mut decoded_and_guard[output_offset..],
                    );
                    input_offset = input_offset
                        .checked_add(result.consumed_in)
                        .ok_or(PortableCodecFailure::PositionOverflow)?;
                    output_offset = output_offset
                        .checked_add(result.consumed_out)
                        .ok_or(PortableCodecFailure::PositionOverflow)?;
                    match result.status {
                        Ok(weezl::LzwStatus::Done) if output_offset == decoded_len => break,
                        Ok(weezl::LzwStatus::Ok)
                            if result.consumed_in != 0 || result.consumed_out != 0 => {}
                        _ => {
                            return Err(PortableCodecFailure::LzwStream {
                                input: input_offset,
                                output: output_offset,
                            })
                        }
                    }
                }
            }
            8 | 32946 => {
                let deflate = self
                    .deflate
                    .as_mut()
                    .expect("Deflate codec requirement was retained by the plan");
                deflate.reset(miniz_oxide::DataFormat::Zlib);
                let result = miniz_oxide::inflate::stream::inflate(
                    deflate,
                    compressed,
                    decoded_and_guard,
                    miniz_oxide::MZFlush::Finish,
                );
                if result.status != Ok(miniz_oxide::MZStatus::StreamEnd)
                    || result.bytes_written != decoded_len
                {
                    return Err(PortableCodecFailure::DeflateStream {
                        input: result.bytes_consumed,
                        output: result.bytes_written,
                    });
                }
            }
            other => return Err(PortableCodecFailure::UnsupportedCompression(other)),
        }
        let decoded = &mut decoded_and_guard[..decoded_len];
        match image.predictor {
            1 => {}
            2 => reverse_horizontal_predictor(
                decoded,
                image
                    .sample_type
                    .expect("portable TIFF support validated the sample type"),
                image.planar_configuration == 2,
                image.bands,
                stored_width,
                stored_height,
                endian,
            )?,
            3 => reverse_floating_point_predictor(
                decoded,
                predictor_scratch,
                image
                    .sample_type
                    .expect("portable TIFF support validated the sample type"),
                image.planar_configuration == 2,
                image.bands,
                stored_width,
                stored_height,
                endian,
            )?,
            _ => unreachable!("portable TIFF support validated the predictor"),
        }
        Ok(())
    }
}

fn floating_predictor_row_bytes_infallible(
    predictor: u16,
    sample_type: NativeSampleType,
    planar_separate: bool,
    bands: usize,
    width: usize,
) -> Option<usize> {
    if predictor != 3 {
        return Some(0);
    }
    let samples_per_pixel = if planar_separate { 1 } else { bands };
    width
        .checked_mul(samples_per_pixel)
        .and_then(|value| value.checked_mul(sample_type.size()))
}

pub(crate) fn floating_predictor_row_bytes(
    predictor: u16,
    sample_type: NativeSampleType,
    planar_separate: bool,
    bands: usize,
    width: usize,
) -> Result<usize> {
    floating_predictor_row_bytes_infallible(predictor, sample_type, planar_separate, bands, width)
        .ok_or_else(|| {
            Error::ResourceLimit("TIFF floating-point predictor row size overflows".into())
        })
}

fn portable_codec_payload_bytes_infallible(
    image: &ImageInfo,
    decoded_len: usize,
    stored_width: usize,
) -> Option<usize> {
    decoded_len
        .checked_add(1)?
        .checked_add(if image.predictor == 3 {
            floating_predictor_row_bytes_infallible(
                image.predictor,
                image.sample_type?,
                image.planar_configuration == 2,
                image.bands,
                stored_width,
            )?
        } else {
            0
        })
}

pub(crate) fn portable_codec_payload_bytes(
    image: &ImageInfo,
    decoded_len: usize,
    stored_width: usize,
) -> Result<usize> {
    portable_codec_payload_bytes_infallible(image, decoded_len, stored_width)
        .ok_or_else(|| Error::ResourceLimit("TIFF codec scratch size overflows".into()))
}

#[cfg(test)]
mod portable_codec_owner_tests {
    use super::*;

    fn floating_predictor_encode(
        native: &[u8],
        sample_type: NativeSampleType,
        planar_separate: bool,
        bands: usize,
        width: usize,
        height: usize,
        endian: Endian,
    ) -> Vec<u8> {
        let element = sample_type.size();
        let stride = if planar_separate { 1 } else { bands };
        let row_samples = width * stride;
        let row_bytes = row_samples * element;
        assert_eq!(native.len(), row_bytes * height);
        let mut encoded = vec![0; native.len()];
        for (source, destination) in native
            .chunks_exact(row_bytes)
            .zip(encoded.chunks_exact_mut(row_bytes))
        {
            for sample in 0..row_samples {
                for plane in 0..element {
                    let source_byte = match endian {
                        Endian::Little => element - plane - 1,
                        Endian::Big => plane,
                    };
                    destination[plane * row_samples + sample] =
                        source[sample * element + source_byte];
                }
            }
            for index in (stride..row_bytes).rev() {
                destination[index] = destination[index].wrapping_sub(destination[index - stride]);
            }
        }
        encoded
    }

    #[test]
    fn uncompressed_requirements_construct_no_codec_owner() {
        let requirements = PortableCodecRequirements::for_compression(1);
        assert!(requirements.is_empty());
        assert_eq!(requirements.owner_state_requested_bytes(), 0);
        assert_eq!(requirements.owner_state_allocation_count(), 0);
        assert!(PortableTiffCodecs::new_if_needed(requirements).is_none());
    }

    #[test]
    fn pinned_codec_owner_charges_match_the_lp64_contract() {
        let lzw = PortableCodecRequirements::for_compression(5);
        assert_eq!(lzw.owner_state_requested_bytes(), 28_784);
        assert_eq!(lzw.owner_state_allocation_count(), 4);
        let lzw_owner = PortableTiffCodecs::new_if_needed(lzw).unwrap();
        assert!(lzw_owner.lzw.is_some());
        assert!(lzw_owner.deflate.is_none());

        let deflate = PortableCodecRequirements::for_compression(8);
        assert_eq!(deflate.owner_state_requested_bytes(), 43_296);
        assert_eq!(deflate.owner_state_allocation_count(), 1);
        let deflate_owner = PortableTiffCodecs::new_if_needed(deflate).unwrap();
        assert!(deflate_owner.lzw.is_none());
        assert!(deflate_owner.deflate.is_some());

        let mut both = PortableCodecRequirements::default();
        both.include(5);
        both.include(32946);
        assert_eq!(both.owner_state_requested_bytes(), 72_080);
        assert_eq!(both.owner_state_allocation_count(), 5);
        let both_owner = PortableTiffCodecs::new_if_needed(both).unwrap();
        assert!(both_owner.lzw.is_some());
        assert!(both_owner.deflate.is_some());
    }

    #[test]
    fn floating_predictor_reconstructs_byte_planes_for_endian_and_planar_modes() {
        for (sample_type, planar_separate, bands, endian, words) in [
            (
                NativeSampleType::F32,
                false,
                3,
                Endian::Little,
                vec![
                    0x0000_0000u64,
                    0x8000_0000,
                    0x3f80_0000,
                    0x7fc0_1234,
                    0xbf00_0000,
                    0x7f80_0000,
                    0x3eaa_aaab,
                    0xff80_0000,
                    0x0000_0001,
                    0x7f7f_ffff,
                    0x0080_0000,
                    0x4049_0fdb,
                ],
            ),
            (
                NativeSampleType::F64,
                true,
                4,
                Endian::Big,
                vec![
                    0x0000_0000_0000_0000,
                    0x8000_0000_0000_0000,
                    0x3ff0_0000_0000_0000,
                    0x7ff8_0000_0000_1234,
                    0xbfe0_0000_0000_0000,
                    0x7ff0_0000_0000_0000,
                ],
            ),
        ] {
            let element = sample_type.size();
            let mut expected = Vec::with_capacity(words.len() * element);
            for word in words {
                let word = word.to_ne_bytes();
                let native = if cfg!(target_endian = "little") {
                    &word[..element]
                } else {
                    &word[8 - element..]
                };
                if (endian == Endian::Little && cfg!(target_endian = "big"))
                    || (endian == Endian::Big && cfg!(target_endian = "little"))
                {
                    expected.extend(native.iter().rev());
                    continue;
                }
                let file_order = native;
                expected.extend_from_slice(file_order);
            }
            let width = if planar_separate { 3 } else { 2 };
            let height =
                expected.len() / (width * if planar_separate { 1 } else { bands } * element);
            let mut encoded = floating_predictor_encode(
                &expected,
                sample_type,
                planar_separate,
                bands,
                width,
                height,
                endian,
            );
            let mut scratch = vec![0; width * if planar_separate { 1 } else { bands } * element];
            reverse_floating_point_predictor(
                &mut encoded,
                &mut scratch,
                sample_type,
                planar_separate,
                bands,
                width,
                height,
                endian,
            )
            .unwrap();
            assert_eq!(encoded, expected);
        }
    }

    #[test]
    fn floating_predictor_rejects_malformed_extents_and_non_float_samples() {
        let mut bytes = vec![0; 16];
        let mut scratch = vec![0; 8];
        assert_eq!(
            reverse_floating_point_predictor(
                &mut bytes,
                &mut scratch,
                NativeSampleType::F32,
                false,
                1,
                2,
                2,
                Endian::Little,
            ),
            Ok(())
        );

        let mut short_bytes = vec![0; 15];
        assert!(matches!(
            reverse_floating_point_predictor(
                &mut short_bytes,
                &mut scratch,
                NativeSampleType::F32,
                false,
                1,
                2,
                2,
                Endian::Little,
            ),
            Err(PortableCodecFailure::PredictorExtent { .. })
        ));

        let mut short_scratch = vec![0; 7];
        assert!(matches!(
            reverse_floating_point_predictor(
                &mut bytes,
                &mut short_scratch,
                NativeSampleType::F32,
                false,
                1,
                2,
                2,
                Endian::Little,
            ),
            Err(PortableCodecFailure::PredictorScratchExtent { .. })
        ));

        assert_eq!(
            reverse_floating_point_predictor(
                &mut bytes,
                &mut scratch,
                NativeSampleType::U16,
                false,
                1,
                4,
                2,
                Endian::Little,
            ),
            Err(PortableCodecFailure::FloatingPredictorSampleType(
                NativeSampleType::U16
            ))
        );
    }
}

fn reverse_horizontal_predictor(
    bytes: &mut [u8],
    sample_type: NativeSampleType,
    planar_separate: bool,
    bands: usize,
    width: usize,
    height: usize,
    endian: Endian,
) -> std::result::Result<(), PortableCodecFailure> {
    let element = sample_type.size();
    let samples_per_pixel = if planar_separate { 1 } else { bands };
    let row_samples = width
        .checked_mul(samples_per_pixel)
        .ok_or(PortableCodecFailure::PositionOverflow)?;
    let expected = row_samples
        .checked_mul(height)
        .and_then(|value| value.checked_mul(element))
        .ok_or(PortableCodecFailure::PositionOverflow)?;
    if bytes.len() != expected {
        return Err(PortableCodecFailure::PredictorExtent {
            actual: bytes.len(),
            expected,
        });
    }
    for row in 0..height {
        for sample in samples_per_pixel..row_samples {
            let current = (row * row_samples + sample) * element;
            let prior = current - samples_per_pixel * element;
            match element {
                1 => bytes[current] = bytes[current].wrapping_add(bytes[prior]),
                2 => {
                    let value = endian
                        .u16(&bytes[current..current + 2])
                        .wrapping_add(endian.u16(&bytes[prior..prior + 2]));
                    let encoded = match endian {
                        Endian::Little => value.to_le_bytes(),
                        Endian::Big => value.to_be_bytes(),
                    };
                    bytes[current..current + 2].copy_from_slice(&encoded);
                }
                4 => {
                    let value = endian
                        .u32(&bytes[current..current + 4])
                        .wrapping_add(endian.u32(&bytes[prior..prior + 4]));
                    let encoded = match endian {
                        Endian::Little => value.to_le_bytes(),
                        Endian::Big => value.to_be_bytes(),
                    };
                    bytes[current..current + 4].copy_from_slice(&encoded);
                }
                _ => return Err(PortableCodecFailure::PredictorSampleSize(element)),
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn reverse_floating_point_predictor(
    bytes: &mut [u8],
    scratch: &mut [u8],
    sample_type: NativeSampleType,
    planar_separate: bool,
    bands: usize,
    width: usize,
    height: usize,
    endian: Endian,
) -> std::result::Result<(), PortableCodecFailure> {
    if !matches!(sample_type, NativeSampleType::F32 | NativeSampleType::F64) {
        return Err(PortableCodecFailure::FloatingPredictorSampleType(
            sample_type,
        ));
    }
    let element = sample_type.size();
    let samples_per_pixel = if planar_separate { 1 } else { bands };
    let row_samples = width
        .checked_mul(samples_per_pixel)
        .ok_or(PortableCodecFailure::PositionOverflow)?;
    let row_bytes = row_samples
        .checked_mul(element)
        .ok_or(PortableCodecFailure::PositionOverflow)?;
    let expected = row_bytes
        .checked_mul(height)
        .ok_or(PortableCodecFailure::PositionOverflow)?;
    if bytes.len() != expected {
        return Err(PortableCodecFailure::PredictorExtent {
            actual: bytes.len(),
            expected,
        });
    }
    if scratch.len() != row_bytes {
        return Err(PortableCodecFailure::PredictorScratchExtent {
            actual: scratch.len(),
            expected: row_bytes,
        });
    }

    for row in bytes.chunks_exact_mut(row_bytes) {
        // TIFF Predictor 3 first applies byte-wise horizontal accumulation to
        // the complete byte-plane row. The stride is the number of samples per
        // pixel (one for separate-planar data), not the scalar byte width.
        for index in samples_per_pixel..row_bytes {
            row[index] = row[index].wrapping_add(row[index - samples_per_pixel]);
        }
        scratch.copy_from_slice(row);
        for sample in 0..row_samples {
            for output_byte in 0..element {
                let plane = match endian {
                    Endian::Little => element - output_byte - 1,
                    Endian::Big => output_byte,
                };
                row[sample * element + output_byte] = scratch[plane * row_samples + sample];
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_selected_chunk_layout(
    image: &ImageInfo,
    [window_x, window_y, window_width, window_height]: [usize; 4],
    block_width: usize,
    block_height: usize,
    blocks_across: usize,
    blocks_down: usize,
    blocks_per_plane: usize,
    sample_type: NativeSampleType,
) -> Result<()> {
    let planes = if image.planar_configuration == 2 {
        image.bands
    } else {
        1
    };
    let samples_per_pixel = if image.planar_configuration == 2 {
        1
    } else {
        image.bands
    };
    let stored_width = image.tile_width.unwrap_or(image.width);
    for plane in 0..planes {
        for block_y in 0..blocks_down {
            let source_y = block_y * block_height;
            let actual_height = block_height.min(image.height - source_y);
            if source_y >= window_y + window_height || source_y + actual_height <= window_y {
                continue;
            }
            let stored_height = if image.is_tiled() {
                block_height
            } else {
                actual_height
            };
            let required = stored_width
                .checked_mul(stored_height)
                .and_then(|value| value.checked_mul(samples_per_pixel))
                .and_then(|value| value.checked_mul(sample_type.size()))
                .ok_or_else(|| Error::Io("TIFF chunk storage size overflows size_t".into()))?;
            for block_x in 0..blocks_across {
                let source_x = block_x * block_width;
                let actual_width = block_width.min(image.width - source_x);
                if source_x >= window_x + window_width || source_x + actual_width <= window_x {
                    continue;
                }
                let chunk_index = plane * blocks_per_plane + block_y * blocks_across + block_x;
                let declared = usize::try_from(image.chunk_byte_counts[chunk_index])
                    .map_err(|_| Error::Io("TIFF chunk byte count exceeds size_t".into()))?;
                if declared < required {
                    return Err(Error::Io(format!(
                        "TIFF chunk {chunk_index} declares {declared} bytes but its uncompressed row layout requires {required}"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn packed_direct_strategy(
    image: &ImageInfo,
    [x, _, width, _]: [usize; 4],
    block_width: usize,
    _block_height: usize,
    endian: Endian,
    destination: &ReadDestination,
) -> Option<IoStrategy> {
    let native_endian = image
        .sample_type
        .is_some_and(|sample_type| is_native_endian(sample_type, endian));
    if host_read_unsupported_reason(image).is_some()
        || image.compression != 1
        || image.planar_configuration != 1
        || !native_endian
        || !destination.residency.is_host_accessible()
        || destination.layout_class != LayoutClass::Bip
        || destination.band_stride != image.sample_type?.size()
        || destination.pixel_stride != image.bands.checked_mul(image.sample_type?.size())?
        || destination.row_stride < destination.width.checked_mul(destination.pixel_stride)?
    {
        return None;
    }
    let block_x0 = x / block_width;
    let block_x1 = (x + width - 1) / block_width;
    for block_x in block_x0..=block_x1 {
        let source_x = block_x * block_width;
        let actual_width = block_width.min(image.width - source_x);
        let intersect_x0 = source_x.max(x);
        let intersect_x1 = (source_x + actual_width).min(x + width);
        if intersect_x0 != source_x || intersect_x1 - intersect_x0 != block_width {
            return None;
        }
    }
    if width == block_width
        && destination.row_stride == destination.width.checked_mul(destination.pixel_stride)?
    {
        Some(IoStrategy::DirectPread)
    } else if cfg!(target_os = "linux") {
        Some(IoStrategy::DirectPreadvScatter)
    } else {
        None
    }
}

fn can_read_chunk_direct(
    image: &ImageInfo,
    endian: Endian,
    destination: &ReadDestination,
    source_x: usize,
    stored_width: usize,
    intersect_x0: usize,
    intersect_x1: usize,
) -> bool {
    let Some(sample_type) = image.sample_type else {
        return false;
    };
    let element = sample_type.size();
    let Some(pixel_stride) = image.bands.checked_mul(element) else {
        return false;
    };
    if image.planar_configuration != 1
        || image.compression != 1
        || !is_native_endian(sample_type, endian)
        || destination.band_stride != element
        || destination.pixel_stride != pixel_stride
        || destination.row_stride < destination.width.saturating_mul(pixel_stride)
        || intersect_x0 != source_x
        || intersect_x1 - intersect_x0 != stored_width
    {
        return false;
    }
    let Some(source_row_bytes) = stored_width.checked_mul(pixel_stride) else {
        return false;
    };
    destination.row_stride == source_row_bytes || cfg!(target_os = "linux")
}

pub(crate) fn host_read_unsupported_reason(image: &ImageInfo) -> Option<String> {
    if image.sample_type.is_none() {
        return Some(format!(
            "native host reads do not support TIFF sample layout bits={:?} formats={:?}",
            image.bits_per_sample, image.sample_format
        ));
    }
    if !matches!(image.compression, 1 | 5 | 8 | 32946) {
        return Some(format!(
            "native host reads do not support TIFF compression {}",
            image.compression_name()
        ));
    }
    if image.orientation != 1 {
        return Some(format!(
            "native host reads currently require top-left orientation; found {}",
            image.orientation
        ));
    }
    if !matches!(image.predictor, 1..=3) {
        return Some(format!(
            "native host reads support TIFF predictors 1, 2, and 3; found {}",
            image.predictor
        ));
    }
    if image.predictor == 2
        && image
            .sample_type
            .is_some_and(|sample_type| !matches!(sample_type.size(), 1 | 2 | 4))
    {
        return Some("TIFF horizontal predictor is supported only for 8/16/32-bit samples".into());
    }
    if image.predictor == 3
        && (image.sample_format.iter().any(|value| *value != 3)
            || image.sample_type.is_some_and(|sample_type| {
                !matches!(sample_type, NativeSampleType::F32 | NativeSampleType::F64)
            }))
    {
        return Some(
            "TIFF floating-point predictor is supported only for homogeneous Float32/Float64 samples"
                .into(),
        );
    }
    if !matches!(image.planar_configuration, 1 | 2) {
        return Some(format!(
            "TIFF planar configuration {} is unsupported",
            image.planar_configuration
        ));
    }
    None
}

const MAX_IO_VECTORS_PER_CALL: usize = 1024;

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(any(feature = "nvjpeg2k", test))]
fn same_native_identity(left: &NativeInfo, right: &NativeInfo) -> bool {
    left.container == right.container
        && left.color_interpretations == right.color_interpretations
        && left.mask_validity == right.mask_validity
        && left.codestream == right.codestream
        && left.metadata_authority == right.metadata_authority
        && left.write_metadata == right.write_metadata
        && left.metadata == right.metadata
        && same_georeference(left.georeference.as_deref(), right.georeference.as_deref())
}

#[cfg(any(feature = "nvjpeg2k", test))]
fn same_georeference(left: Option<&Georeference>, right: Option<&Georeference>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => {
            left.transform() == right.transform()
                && left.crs() == right.crs()
                && left.pixel_interpretation() == right.pixel_interpretation()
                && match (left.nodata(), right.nodata()) {
                    (None, None) => true,
                    (Some(left), Some(right)) => left == right || (left.is_nan() && right.is_nan()),
                    _ => false,
                }
                && left.rpc() == right.rpc()
        }
        _ => false,
    }
}

fn read_box_header(
    reader: &dyn ReadAt,
    offset: u64,
    parent_end: u64,
    label: &str,
) -> Result<BoxHeader> {
    checked_range(offset, 8, parent_end, label)?;
    let mut bytes = [0u8; 16];
    reader.read_exact_at(offset, &mut bytes[..8])?;
    let short_length = u32::from_be_bytes(bytes[0..4].try_into().unwrap()) as u64;
    let kind = bytes[4..8].try_into().unwrap();
    let (header_length, length) = match short_length {
        0 => (8, parent_end - offset),
        1 => {
            checked_range(offset, 16, parent_end, label)?;
            reader.read_exact_at(offset + 8, &mut bytes[8..16])?;
            (16, u64::from_be_bytes(bytes[8..16].try_into().unwrap()))
        }
        value => (8, value),
    };
    if length < header_length {
        return Err(Error::Io(format!(
            "{label} length {length} is smaller than its {header_length}-byte header"
        )));
    }
    let end = offset
        .checked_add(length)
        .ok_or_else(|| Error::Io(format!("{label} end overflows")))?;
    if end > parent_end {
        return Err(Error::Io(format!(
            "{label} end {end} exceeds containing range {parent_end}"
        )));
    }
    Ok(BoxHeader {
        kind,
        payload_offset: offset + header_length,
        payload_length: length - header_length,
        end,
    })
}

fn sample_precision(value: u8) -> Result<u8> {
    if value & 0x80 != 0 {
        return Err(Error::Unsupported(
            "signed JPEG2000 components are unsupported".into(),
        ));
    }
    let precision = (value & 0x7f) + 1;
    if !(1..=16).contains(&precision) {
        return Err(Error::Unsupported(format!(
            "JPEG2000 component precision {precision} is unsupported"
        )));
    }
    Ok(precision)
}

pub(crate) fn validate_component_contract(components: usize, precision: u8) -> Result<()> {
    if components == 0 {
        return Err(Error::Unsupported(format!(
            "JPEG2000 component count must be nonzero, got {components}"
        )));
    }
    if !(1..=16).contains(&precision) {
        return Err(Error::Unsupported(format!(
            "JPEG2000 component precision {precision} is outside 1..=16"
        )));
    }
    Ok(())
}

fn dtype_for_precision(precision: u8) -> Result<DataType> {
    match precision {
        1..=8 => Ok(DataType::U8),
        9..=16 => Ok(DataType::U16),
        _ => Err(Error::Unsupported(format!(
            "JPEG2000 component precision {precision} is unsupported"
        ))),
    }
}

#[cfg(feature = "nvimagecodec")]
fn validate_codec_info(native: &CodestreamInfo, codec: &NvImageCodecInfo) -> Result<()> {
    let name = codec.codec.to_ascii_lowercase();
    if name != "jpeg2k" && name != "jpeg2000" && name != "jp2" {
        return Err(Error::Unsupported(format!(
            "nvImageCodec selected codec {:?}, not JPEG2000",
            codec.codec
        )));
    }
    if codec.width as usize != native.width
        || codec.height as usize != native.height
        || codec.channels as usize != native.components
        || codec.precision != native.precision as u32
    {
        return Err(Error::Io(
            "nvImageCodec and native JPEG2000 image descriptions disagree".into(),
        ));
    }
    let expected_type = match dtype_for_precision(native.precision)? {
        DataType::U8 => NVIMGCODEC_UINT8,
        DataType::U16 => NVIMGCODEC_UINT16,
        DataType::F32 => unreachable!(),
    };
    if codec.sample_type != expected_type {
        return Err(Error::Unsupported(format!(
            "nvImageCodec JPEG2000 sample type 0x{:x} contradicts precision {}",
            codec.sample_type, native.precision
        )));
    }
    Ok(())
}

#[cfg(feature = "nvimagecodec")]
fn validate_window(window: Window, width: usize, height: usize) -> Result<()> {
    if window.x() > width
        || window.y() > height
        || window.width() > width - window.x()
        || window.height() > height - window.y()
    {
        return Err(Error::InvalidArgument(format!(
            "JPEG2000 window {:?} exceeds {}x{} image",
            window.as_array(),
            width,
            height
        )));
    }
    Ok(())
}

fn checked_range(offset: u64, length: u64, end: u64, label: &str) -> Result<()> {
    let range_end = offset
        .checked_add(length)
        .ok_or_else(|| Error::Io(format!("{label} range overflows")))?;
    if range_end > end {
        return Err(Error::Io(format!(
            "{label} range {offset}..{range_end} exceeds {end}"
        )));
    }
    Ok(())
}

fn be_u16(bytes: &[u8], offset: usize) -> Result<u16> {
    bytes
        .get(offset..offset + 2)
        .map(|value| u16::from_be_bytes(value.try_into().unwrap()))
        .ok_or_else(|| Error::Io("JPEG2000 SIZ field is truncated".into()))
}

fn be_u32(bytes: &[u8], offset: usize) -> Result<u32> {
    bytes
        .get(offset..offset + 4)
        .map(|value| u32::from_be_bytes(value.try_into().unwrap()))
        .ok_or_else(|| Error::Io("JPEG2000 SIZ field is truncated".into()))
}

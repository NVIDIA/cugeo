// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn validate_format_component_count(components: usize) -> Result<()> {
    if components > 16384 {
        return Err(Error::Io(format!(
            "JPEG2000 format component count {components} exceeds 16384"
        )));
    }
    Ok(())
}

fn validate_jp2_file_type(reader: &dyn ReadAt, header: BoxHeader) -> Result<()> {
    if header.payload_length < 8 || (header.payload_length - 8) % 4 != 0 {
        return Err(Error::Io("JP2 file-type box has an invalid length".into()));
    }
    let mut value = [0u8; 4];
    reader.read_exact_at(header.payload_offset, &mut value)?;
    let mut jp2_compatible = value == *b"jp2 ";
    let mut offset = header.payload_offset + 8;
    while offset < header.end {
        reader.read_exact_at(offset, &mut value)?;
        jp2_compatible |= value == *b"jp2 ";
        offset += 4;
    }
    if !jp2_compatible {
        return Err(Error::Unsupported(
            "JP2 file-type box does not declare jp2 compatibility".into(),
        ));
    }
    Ok(())
}

fn parse_jp2_header(
    reader: &dyn ReadAt,
    parent: BoxHeader,
) -> Result<(
    CodestreamInfo,
    ChannelValidity,
    WriterVec<ColorInterpretation>,
)> {
    let mut offset = parent.payload_offset;
    let mut image_header = None;
    let mut component_bits = None;
    let mut channel_definitions = None;
    let mut color_declaration = None;
    let mut uninspected = false;
    while offset < parent.end {
        let child = read_box_header(reader, offset, parent.end, "JP2 header child box")?;
        match &child.kind {
            b"ihdr" => {
                if image_header.is_some() || child.payload_length != 14 {
                    return Err(Error::Io("duplicate or malformed JP2 image header".into()));
                }
                let mut bytes = [0u8; 14];
                reader.read_exact_at(child.payload_offset, &mut bytes)?;
                let height = u32::from_be_bytes(bytes[0..4].try_into().unwrap()) as usize;
                let width = u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize;
                let components = u16::from_be_bytes(bytes[8..10].try_into().unwrap()) as usize;
                if width == 0 || height == 0 || components == 0 {
                    return Err(Error::Io(
                        "JP2 image dimensions/components must be nonzero".into(),
                    ));
                }
                validate_format_component_count(components)?;
                image_header = Some((width, height, components, bytes[10]));
            }
            b"bpcc" => {
                if component_bits.is_some() {
                    return Err(Error::Io(
                        "JP2 contains duplicate bits-per-component boxes".into(),
                    ));
                }
                component_bits = Some(child);
            }
            b"cdef" => {
                if channel_definitions.replace(child).is_some() {
                    return Err(Error::Io(
                        "JP2 contains duplicate channel definitions".into(),
                    ));
                }
            }
            b"pclr" | b"cmap" => {
                return Err(Error::Unsupported(
                    "JP2 palette and component mapping are unsupported".into(),
                ));
            }
            b"colr" => color_declaration = Some(child),
            b"res " => {}
            _ => uninspected = true,
        }
        offset = child.end;
    }
    let (width, height, components, packed_bits) =
        image_header.ok_or_else(|| Error::Io("JP2 image header is missing".into()))?;
    let (mut channels, associations) = if let Some(header) = channel_definitions {
        let (channels, associations) = inspect_channel_definitions(reader, header, components)?;
        if channels != ChannelValidity::Color {
            return Err(Error::Unsupported(
                match channels {
                    ChannelValidity::Alpha => "unsupported meaning: JPEG2000 alpha validity",
                    ChannelValidity::Unspecified => {
                        "unsupported meaning: JPEG2000 channel validity is unspecified"
                    }
                    ChannelValidity::Color => unreachable!(),
                }
                .into(),
            ));
        }
        (channels, associations)
    } else {
        {
            let mut associations = writer_vec(components)?;
            for association in 1..=components {
                associations.push(association)?;
            }
            (ChannelValidity::Color, associations)
        }
    };
    let colors = jp2_color_interpretations(reader, color_declaration, &associations)?;
    if uninspected {
        channels = ChannelValidity::Unspecified;
    }
    let declarations = if packed_bits == 0xff {
        let declaration = component_bits.ok_or_else(|| {
            Error::Io("JP2 image header requires a bits-per-component box".into())
        })?;
        if declaration.payload_length != components as u64 {
            return Err(Error::Io(
                "JP2 bits-per-component count disagrees with component count".into(),
            ));
        }
        let mut values = writer_zeroed(components)?;
        reader.read_exact_at(declaration.payload_offset, &mut values)?;
        values
    } else {
        if component_bits.is_some() {
            return Err(Error::Io(
                "JP2 has a redundant bits-per-component box".into(),
            ));
        }
        writer_repeat(packed_bits, components)?
    };
    let first = declarations[0];
    if declarations.iter().any(|value| *value != first) {
        return Err(Error::Unsupported(
            "JPEG2000 components with different type/precision are unsupported".into(),
        ));
    }
    let precision = sample_precision(first)?;
    validate_component_contract(components, precision)?;
    Ok((
        CodestreamInfo {
            reversibility: None,
            width,
            height,
            components,
            precision,
            x_origin: 0,
            y_origin: 0,
            x_limit: width,
            y_limit: height,
            resolution_levels: 1,
            tile_width: width,
            tile_height: height,
            tile_x_origin: 0,
            tile_y_origin: 0,
            tiles_x: 1,
            tiles_y: 1,
        },
        channels,
        colors,
    ))
}

fn jp2_color_interpretations(
    reader: &dyn ReadAt,
    declaration: Option<BoxHeader>,
    associations: &[usize],
) -> Result<WriterVec<ColorInterpretation>> {
    let Some(header) = declaration else {
        return writer_repeat(ColorInterpretation::Undefined, associations.len());
    };
    if header.payload_length != 7 {
        return writer_repeat(ColorInterpretation::Unknown, associations.len());
    }
    let mut bytes = [0; 7];
    reader.read_exact_at(header.payload_offset, &mut bytes)?;
    if bytes[0] != 1 {
        return writer_repeat(ColorInterpretation::Unknown, associations.len());
    }
    let color_space = u32::from_be_bytes(bytes[3..].try_into().unwrap());
    let mut colors = writer_vec(associations.len())?;
    for association in associations {
        colors.push(match color_space {
            17 if associations.len() <= 2 => ColorInterpretation::Gray,
            17 => ColorInterpretation::Undefined,
            16 => match association {
                1 => ColorInterpretation::Red,
                2 => ColorInterpretation::Green,
                3 => ColorInterpretation::Blue,
                _ => ColorInterpretation::Undefined,
            },
            _ => ColorInterpretation::Unknown,
        })?;
    }
    Ok(colors)
}

fn parse_codestream(reader: &dyn ReadAt, offset: u64, length: u64) -> Result<CodestreamInfo> {
    checked_range(offset, length, reader.length(), "JPEG2000 codestream")?;
    if length < 42 {
        return Err(Error::Io(
            "JPEG2000 codestream SIZ marker is truncated".into(),
        ));
    }
    let mut prefix = [0u8; 6];
    reader.read_exact_at(offset, &mut prefix)?;
    if prefix[0..4] != [0xff, 0x4f, 0xff, 0x51] {
        return Err(Error::Io(
            "JPEG2000 codestream does not begin with SOC and SIZ markers".into(),
        ));
    }
    let siz_length = u16::from_be_bytes(prefix[4..6].try_into().unwrap()) as usize;
    if siz_length < 41 {
        return Err(Error::Io("JPEG2000 SIZ marker length is invalid".into()));
    }
    let marker_bytes = 4u64
        .checked_add(siz_length as u64)
        .ok_or_else(|| Error::Io("JPEG2000 SIZ marker length overflows".into()))?;
    if marker_bytes > length {
        return Err(Error::Io("JPEG2000 SIZ marker exceeds codestream".into()));
    }
    let mut bytes = writer_zeroed::<u8>(siz_length)?;
    reader.read_exact_at(offset + 4, &mut bytes)?;
    let xsiz = be_u32(&bytes, 4)?;
    let ysiz = be_u32(&bytes, 8)?;
    let xosiz = be_u32(&bytes, 12)?;
    let yosiz = be_u32(&bytes, 16)?;
    let xtsiz = be_u32(&bytes, 20)?;
    let ytsiz = be_u32(&bytes, 24)?;
    let xtosiz = be_u32(&bytes, 28)?;
    let ytosiz = be_u32(&bytes, 32)?;
    if xsiz <= xosiz || ysiz <= yosiz {
        return Err(Error::Io("JPEG2000 SIZ image extent is invalid".into()));
    }
    let components = be_u16(&bytes, 36)? as usize;
    validate_format_component_count(components)?;
    validate_component_contract(components, 1)?;
    let expected = 38usize
        .checked_add(
            components
                .checked_mul(3)
                .ok_or_else(|| Error::Io("JPEG2000 SIZ component table length overflows".into()))?,
        )
        .ok_or_else(|| Error::Io("JPEG2000 SIZ length overflows".into()))?;
    if siz_length != expected {
        return Err(Error::Io(format!(
            "JPEG2000 SIZ length {siz_length} disagrees with {components} components"
        )));
    }
    let mut precision = None;
    for component in 0..components {
        let index = 38 + component * 3;
        let component_precision = sample_precision(bytes[index])?;
        if bytes[index + 1] != 1 || bytes[index + 2] != 1 {
            return Err(Error::Unsupported(
                "subsampled JPEG2000 components are unsupported".into(),
            ));
        }
        if precision
            .replace(component_precision)
            .is_some_and(|value| value != component_precision)
        {
            return Err(Error::Unsupported(
                "JPEG2000 components with different type/precision are unsupported".into(),
            ));
        }
    }
    let precision = precision.unwrap();
    validate_component_contract(components, precision)?;
    if xtsiz == 0 || ytsiz == 0 {
        return Err(Error::Io("JPEG2000 SIZ tile dimensions are invalid".into()));
    }
    if xtosiz > xosiz
        || ytosiz > yosiz
        || xtosiz.saturating_add(xtsiz) <= xosiz
        || ytosiz.saturating_add(ytsiz) <= yosiz
    {
        return Err(Error::Io("JPEG2000 SIZ tile origin is invalid".into()));
    }
    let (resolution_levels, reversibility) =
        parse_main_resolution_levels(reader, offset + marker_bytes, offset + length, components)?;
    Ok(CodestreamInfo {
        reversibility,
        width: usize::try_from(xsiz - xosiz)
            .map_err(|_| Error::Unsupported("JPEG2000 width exceeds size_t".into()))?,
        height: usize::try_from(ysiz - yosiz)
            .map_err(|_| Error::Unsupported("JPEG2000 height exceeds size_t".into()))?,
        components,
        precision,
        x_origin: xosiz as usize,
        y_origin: yosiz as usize,
        x_limit: xsiz as usize,
        y_limit: ysiz as usize,
        resolution_levels,
        tile_width: xtsiz as usize,
        tile_height: ytsiz as usize,
        tile_x_origin: xtosiz as usize,
        tile_y_origin: ytosiz as usize,
        tiles_x: usize::try_from((xsiz - xtosiz).div_ceil(xtsiz))
            .map_err(|_| Error::Unsupported("JPEG2000 tile count exceeds size_t".into()))?,
        tiles_y: usize::try_from((ysiz - ytosiz).div_ceil(ytsiz))
            .map_err(|_| Error::Unsupported("JPEG2000 tile count exceeds size_t".into()))?,
    })
}

fn parse_main_resolution_levels(
    reader: &dyn ReadAt,
    mut offset: u64,
    end: u64,
    components: usize,
) -> Result<(u32, Option<&'static str>)> {
    let mut default_levels = None;
    let mut reversible = None;
    let mut comment_reversibility = None;
    let mut component_levels = writer_repeat(None, components)?;
    let mut component_coding_override = false;
    let mut saw_sot = false;
    while offset + 2 <= end {
        let mut marker = [0u8; 2];
        reader.read_exact_at(offset, &mut marker)?;
        if marker[0] != 0xff {
            return Err(Error::Io(
                "JPEG2000 main header marker prefix is invalid".into(),
            ));
        }
        match marker[1] {
            0x90 => {
                saw_sot = true;
                break;
            }
            0x52 => {
                let mut header = [0u8; 10];
                checked_range(offset, header.len() as u64, end, "JPEG2000 COD marker")?;
                reader.read_exact_at(offset, &mut header)?;
                let length = u16::from_be_bytes([header[2], header[3]]) as u64;
                if length < 12 || offset + 2 + length > end {
                    return Err(Error::Io("JPEG2000 COD marker is truncated".into()));
                }
                if default_levels.replace(u32::from(header[9]) + 1).is_some() {
                    return Err(Error::Io(
                        "JPEG2000 main header contains duplicate COD markers".into(),
                    ));
                }
                let mut transform = [0];
                reader.read_exact_at(offset + 13, &mut transform)?;
                reversible = match transform[0] {
                    0 => Some(false),
                    1 => Some(true),
                    _ => None,
                };
                offset += 2 + length;
            }
            0x64 => {
                let mut size = [0; 2];
                checked_range(offset + 2, 2, end, "JPEG2000 COM marker")?;
                reader.read_exact_at(offset + 2, &mut size)?;
                let size = usize::from(u16::from_be_bytes(size));
                if size < 4 || offset + 2 + size as u64 > end {
                    return Err(Error::Io("JPEG2000 COM marker is truncated".into()));
                }
                let mut value = writer_zeroed::<u8>(size - 2)?;
                reader.read_exact_at(offset + 4, &mut value)?;
                if value[..2] == [0, 1] {
                    if let Ok(text) = std::str::from_utf8(&value[2..]) {
                        if text.starts_with("Created by OpenJPEG") {
                            if text.contains("LOSSLESS settings used") {
                                comment_reversibility = Some("LOSSLESS");
                            } else if text.contains("LOSSY settings used") {
                                comment_reversibility = Some("LOSSY");
                            }
                        } else if text.starts_with("Kdu-Layer-Info") {
                            comment_reversibility =
                                Some(if text.lines().any(|line| line.starts_with("-256.0")) {
                                    "LOSSLESS"
                                } else {
                                    "LOSSY"
                                });
                        }
                    }
                }
                offset += 2 + size as u64;
            }
            0x53 => {
                component_coding_override = true;
                let component_bytes = if components < 257 { 1usize } else { 2usize };
                let minimum_length = 2usize + component_bytes + 1 + 5;
                let mut length_bytes = [0u8; 2];
                checked_range(offset + 2, 2, end, "JPEG2000 COC marker")?;
                reader.read_exact_at(offset + 2, &mut length_bytes)?;
                let length = u16::from_be_bytes(length_bytes) as usize;
                if length < minimum_length || offset + 2 + length as u64 > end {
                    return Err(Error::Io("JPEG2000 COC marker is truncated".into()));
                }
                let mut header = [0u8; 4];
                reader.read_exact_at(offset + 4, &mut header[..component_bytes + 2])?;
                let component = if component_bytes == 1 {
                    usize::from(header[0])
                } else {
                    usize::from(u16::from_be_bytes([header[0], header[1]]))
                };
                if component >= components {
                    return Err(Error::Io(format!(
                        "JPEG2000 COC component {component} exceeds component count {components}"
                    )));
                }
                if component_levels[component]
                    .replace(u32::from(header[component_bytes + 1]) + 1)
                    .is_some()
                {
                    return Err(Error::Io(format!(
                        "JPEG2000 main header contains duplicate COC markers for component {component}"
                    )));
                }
                offset += 2 + length as u64;
            }
            _ => {
                let mut length = [0u8; 2];
                checked_range(offset + 2, 2, end, "JPEG2000 main header marker")?;
                reader.read_exact_at(offset + 2, &mut length)?;
                let length = u16::from_be_bytes(length) as u64;
                if length < 2 || offset + 2 + length > end {
                    return Err(Error::Io("JPEG2000 main header marker is truncated".into()));
                }
                offset += 2 + length;
            }
        }
    }
    if !saw_sot {
        return Err(Error::Io(
            "JPEG2000 main header SOT marker is missing".into(),
        ));
    }
    let default_levels = default_levels
        .ok_or_else(|| Error::Io("JPEG2000 main header COD marker is missing".into()))?;
    if component_levels
        .into_iter()
        .flatten()
        .any(|levels| levels != default_levels)
    {
        return Err(Error::Unsupported(
            "JPEG2000 components with different resolution ladders are unsupported".into(),
        ));
    }
    let reversibility =
        if !component_coding_override && tiles_use_default_metadata(reader, offset, end)? {
            match reversible {
                Some(false) => Some("LOSSY"),
                Some(true) => Some(comment_reversibility.unwrap_or("LOSSLESS (possibly)")),
                None => None,
            }
        } else {
            None
        };
    Ok((default_levels, reversibility))
}

fn tiles_use_default_metadata(reader: &dyn ReadAt, mut offset: u64, end: u64) -> Result<bool> {
    let mut saw_tile = false;
    while offset + 2 <= end {
        let mut marker = [0; 2];
        reader.read_exact_at(offset, &mut marker)?;
        if marker == [0xff, 0xd9] {
            return Ok(saw_tile && offset + 2 == end);
        }
        if marker != [0xff, 0x90] || end - offset < 12 {
            return Ok(false);
        }
        let mut sot = [0; 12];
        reader.read_exact_at(offset, &mut sot)?;
        let size = u64::from(u32::from_be_bytes(sot[6..10].try_into().unwrap()));
        if sot[2..4] != [0, 10] || size < 14 || size > end - offset {
            return Ok(false);
        }
        let tile_end = offset + size;
        let mut header = offset + 12;
        let mut saw_data = false;
        while header + 2 <= tile_end {
            reader.read_exact_at(header, &mut marker)?;
            if marker == [0xff, 0x93] {
                saw_data = true;
                break;
            }
            if marker[0] != 0xff || matches!(marker[1], 0x52 | 0x53 | 0x64) || tile_end - header < 4
            {
                return Ok(false);
            }
            let mut length = [0; 2];
            reader.read_exact_at(header + 2, &mut length)?;
            let length = u64::from(u16::from_be_bytes(length));
            if length < 2 || length + 2 > tile_end - header {
                return Ok(false);
            }
            header += length + 2;
        }
        if !saw_data {
            return Ok(false);
        }
        saw_tile = true;
        // Psot bounds the tile-part; packet data is never decoded or scanned.
        offset = tile_end;
    }
    Ok(false)
}

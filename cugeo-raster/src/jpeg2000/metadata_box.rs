// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn parse_cugeo_raster_jp2_metadata(bytes: &[u8]) -> Result<ParsedWriteMetadata> {
    let mut cursor = 0_usize;
    let take = |cursor: &mut usize, count: usize| -> Result<&[u8]> {
        let end = cursor
            .checked_add(count)
            .ok_or_else(|| Error::Io("cugeo-raster JP2 metadata offset overflows".into()))?;
        let value = bytes
            .get(*cursor..end)
            .ok_or_else(|| Error::Io("cugeo-raster JP2 metadata is truncated".into()))?;
        *cursor = end;
        Ok(value)
    };
    if take(&mut cursor, 8)? != CUGEO_RASTER_JP2_METADATA_MAGIC {
        return Err(Error::Io(
            "cugeo-raster JP2 metadata magic is invalid".into(),
        ));
    }
    let read_u32 = |cursor: &mut usize| -> Result<u32> {
        Ok(u32::from_le_bytes(take(cursor, 4)?.try_into().unwrap()))
    };
    let read_f64 = |cursor: &mut usize| -> Result<f64> {
        Ok(f64::from_bits(u64::from_le_bytes(
            take(cursor, 8)?.try_into().unwrap(),
        )))
    };
    if read_u32(&mut cursor)? != 1 {
        return Err(Error::Unsupported(
            "cugeo-raster JP2 metadata version is unsupported".into(),
        ));
    }
    let sample_type = match read_u32(&mut cursor)? {
        1 => NativeSampleType::U8,
        2 => NativeSampleType::U16,
        value => {
            return Err(Error::Unsupported(format!(
                "cugeo-raster JP2 sample type code {value} is unsupported"
            )))
        }
    };
    let band_count = usize::try_from(read_u32(&mut cursor)?)
        .map_err(|_| Error::Unsupported("cugeo-raster JP2 band count exceeds size_t".into()))?;
    validate_component_contract(band_count, sample_type.size() as u8 * 8)?;
    let nodata = match read_u32(&mut cursor)? {
        0 => {
            if read_f64(&mut cursor)?.to_bits() != 0 {
                return Err(Error::Io("absent JP2 nodata has nonzero storage".into()));
            }
            None
        }
        1 => {
            let value = read_f64(&mut cursor)?;
            if value.is_infinite() {
                return Err(Error::Io("cugeo-raster JP2 nodata is infinite".into()));
            }
            Some(value)
        }
        value => return Err(Error::Io(format!("invalid JP2 nodata status {value}"))),
    };
    let rpc_present = read_u32(&mut cursor)?;
    if read_u32(&mut cursor)? != 0 {
        return Err(Error::Io(
            "cugeo-raster JP2 metadata reserved value is nonzero".into(),
        ));
    }
    let rpc_bytes = match rpc_present {
        0 => 0,
        1 => crate::GEOTIFF_RPC_VALUE_COUNT * 8,
        value => return Err(Error::Io(format!("invalid JP2 RPC status {value}"))),
    };
    let expected_end = band_count
        .checked_mul(36)
        .and_then(|length| length.checked_add(cursor))
        .and_then(|length| length.checked_add(rpc_bytes))
        .ok_or_else(|| Error::Io("cugeo-raster JP2 metadata length overflows".into()))?;
    if expected_end != bytes.len() {
        return Err(Error::Io(
            "cugeo-raster JP2 metadata band/RPC count disagrees with payload length".into(),
        ));
    }
    let mut bands = writer_vec(band_count)?;
    for _ in 0..band_count {
        let color_interpretation = match read_u32(&mut cursor)? {
            1 => ColorInterpretation::Gray,
            2 => ColorInterpretation::Red,
            3 => ColorInterpretation::Green,
            4 => ColorInterpretation::Blue,
            5 => ColorInterpretation::Alpha,
            7 => ColorInterpretation::Undefined,
            value => {
                return Err(Error::Unsupported(format!(
                    "cugeo-raster JP2 color interpretation code {value} is unsupported"
                )))
            }
        };
        let extra_present = read_u32(&mut cursor)?;
        let extra_value = read_u32(&mut cursor)?;
        let extra_sample = match extra_present {
            0 if extra_value == 0 => None,
            1 => Some(u16::try_from(extra_value).map_err(|_| {
                Error::Io("cugeo-raster JP2 ExtraSamples value exceeds uint16".into())
            })?),
            _ => {
                return Err(Error::Io(
                    "invalid cugeo-raster JP2 ExtraSamples status".into(),
                ))
            }
        };
        let scale_present = read_u32(&mut cursor)?;
        let scale_value = read_f64(&mut cursor)?;
        let scale = optional_owned_float(scale_present, scale_value, "scale")?;
        let offset_present = read_u32(&mut cursor)?;
        let offset_value = read_f64(&mut cursor)?;
        let offset = optional_owned_float(offset_present, offset_value, "offset")?;
        bands.push(Jpeg2000BandMetadata {
            color_interpretation,
            extra_sample,
            scale,
            offset,
        })?;
    }
    let rpc = match rpc_present {
        0 => None,
        1 => {
            let mut values = [0_f64; crate::GEOTIFF_RPC_VALUE_COUNT];
            for value in &mut values {
                *value = read_f64(&mut cursor)?;
            }
            Some(
                RpcMetadata::from_geotiff_tag(&values)
                    .map_err(|error| Error::Io(format!("invalid JP2 RPC metadata: {error}")))?,
            )
        }
        value => return Err(Error::Io(format!("invalid JP2 RPC status {value}"))),
    };
    if cursor != bytes.len() {
        return Err(Error::Io(
            "cugeo-raster JP2 metadata contains trailing bytes".into(),
        ));
    }
    let (bands, lease) = bands.into_parts();
    Ok(ParsedWriteMetadata {
        value: Jpeg2000WriteMetadata {
            sample_type,
            bands,
            nodata,
            rpc,
        },
        _bands_lease: lease,
    })
}

fn optional_owned_float(status: u32, value: f64, label: &str) -> Result<Option<f64>> {
    match status {
        0 if value.to_bits() == 0 => Ok(None),
        1 if value.is_finite() => Ok(Some(value)),
        _ => Err(Error::Io(format!(
            "invalid cugeo-raster JP2 {label} metadata status"
        ))),
    }
}

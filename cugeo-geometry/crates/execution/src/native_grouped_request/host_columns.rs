// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::host_geoarrow::HostGeoArrow;
use super::*;

pub(super) enum HostColumnStorage {
    Boolean {
        values: Vec<u8>,
        validity: Option<Vec<u8>>,
    },
    Int32 {
        values: Vec<i32>,
        validity: Option<Vec<u8>>,
    },
    Int64 {
        values: Vec<i64>,
        validity: Option<Vec<u8>>,
    },
    Decimal64 {
        values: Vec<i64>,
        scale: u8,
        validity: Option<Vec<u8>>,
    },
    Decimal128 {
        values: Vec<i128>,
        scale: u8,
        validity: Option<Vec<u8>>,
    },
    Float64 {
        values: Vec<f64>,
        validity: Option<Vec<u8>>,
    },
    Text {
        offsets: Vec<i64>,
        chars: Vec<u8>,
        validity: Option<Vec<u8>>,
    },
    Binary {
        offsets: Vec<i64>,
        bytes: Vec<u8>,
        validity: Option<Vec<u8>>,
        /// CANONICAL for Binary; GEOMETRY_SIDECAR (EWKB) or GEOMETRY_WKB
        /// (ISO WKB) for Geometry, as the result field publishes it.
        layout: u32,
    },
    /// A GEOMETRY_GEOARROW Geometry column as the host export packs it:
    /// every level's offsets, then every ordinate array, back to back.
    GeoArrow {
        geometry_type: u32,
        rows: usize,
        offsets: Vec<i64>,
        values: Vec<f64>,
        validity: Option<Vec<u8>>,
    },
}

impl HostColumnStorage {
    pub(super) fn from_layout(
        field: &Field,
        layout: &CugeoGeometryCudfHostColumnLayout,
        rows: usize,
    ) -> Result<Self, NativeGroupedRequestError> {
        let type_metadata =
            crate::data::c_abi::logical_type_metadata(&field.value_type).map_err(|error| {
                NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_result_get_host_layout",
                    error.to_string(),
                )
            })?;
        let expected_name_len = u64::try_from(field.name.len()).map_err(|_| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_result_get_host_layout",
                "canonical result field name is not representable by the native ABI",
            )
        })?;
        let name_len = usize::try_from(layout.field_name.size).ok();
        let name_matches = unsafe {
            layout.field_name.size == expected_name_len
                && (layout.field_name.size == 0
                    || (!layout.field_name.data.is_null()
                        && name_len.is_some_and(|name_len| {
                            std::slice::from_raw_parts(layout.field_name.data, name_len)
                                == field.name.as_bytes()
                        })))
        };
        let expected_rows = u64::try_from(rows).map_err(|_| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_result_get_host_layout",
                "result row count is not representable by the native ABI",
            )
        })?;
        if layout.struct_size != size_of::<CugeoGeometryCudfHostColumnLayout>() as u32
            || layout.field_id != field.id.0
            || layout.nullable != u32::from(field.value_type.nullable)
            || layout.row_count != expected_rows
            || layout.logical_type != type_metadata.logical_type
            || layout.decimal_precision != type_metadata.decimal_precision
            || layout.decimal_scale != type_metadata.decimal_scale
            || layout.time_unit != type_metadata.time_unit
            || layout.timestamp_adjusted_to_utc != type_metadata.timestamp_adjusted_to_utc
            || layout.type_digest != type_metadata.type_digest
            || (layout.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW
                && layout.geometry_type != 0)
            || layout.reserved != [0; 4]
            || !name_matches
        {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_result_get_host_layout",
                "host column identity differs from the canonical result field",
            ));
        }
        let validity = if field.value_type.nullable {
            Some(exact_byte_buffer(layout.validity_bytes, rows, "validity")?)
        } else if layout.validity_bytes == 0 {
            None
        } else {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_result_get_host_layout",
                "nonnullable host column unexpectedly declares validity bytes",
            ));
        };
        match &field.value_type.data {
            cugeo_geometry_plan::DataType::Boolean
                if fixed_width_layout_matches::<u8>(layout, rows)? =>
            {
                Ok(Self::Boolean {
                    values: vec![0; rows],
                    validity,
                })
            }
            cugeo_geometry_plan::DataType::Int32 | cugeo_geometry_plan::DataType::Date
                if fixed_width_layout_matches::<i32>(layout, rows)? =>
            {
                Ok(Self::Int32 {
                    values: vec![0; rows],
                    validity,
                })
            }
            cugeo_geometry_plan::DataType::Int64
            | cugeo_geometry_plan::DataType::Timestamp { .. }
            | cugeo_geometry_plan::DataType::Duration { .. }
                if fixed_width_layout_matches::<i64>(layout, rows)? =>
            {
                Ok(Self::Int64 {
                    values: vec![0; rows],
                    validity,
                })
            }
            cugeo_geometry_plan::DataType::Decimal { precision, scale }
                if *scale <= *precision
                    && crate::data::c_abi::decimal_value_bytes(i32::from(*precision))
                        == Some(8)
                    && fixed_width_layout_matches::<i64>(layout, rows)? =>
            {
                Ok(Self::Decimal64 {
                    values: vec![0; rows],
                    scale: *scale,
                    validity,
                })
            }
            cugeo_geometry_plan::DataType::Decimal { precision, scale }
                if *scale <= *precision
                    && crate::data::c_abi::decimal_value_bytes(i32::from(*precision))
                        == Some(16)
                    && fixed_width_layout_matches::<i128>(layout, rows)? =>
            {
                Ok(Self::Decimal128 {
                    values: vec![0; rows],
                    scale: *scale,
                    validity,
                })
            }
            cugeo_geometry_plan::DataType::Float64
                if fixed_width_layout_matches::<f64>(layout, rows)? =>
            {
                Ok(Self::Float64 {
                    values: vec![0.0; rows],
                    validity,
                })
            }
            cugeo_geometry_plan::DataType::Geometry(_)
            | cugeo_geometry_plan::DataType::Geography(_)
                if layout.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW =>
            {
                let error = |detail: &'static str| {
                    NativeGroupedRequestError::contract(
                        "cugeo_geometry_cudf_result_get_host_layout",
                        detail,
                    )
                };
                if super::host_geoarrow::geoarrow_shape(layout.geometry_type).is_none()
                    || layout.text_chars_bytes != 0
                    || layout.text_offsets_bytes % size_of::<i64>() as u64 != 0
                    || layout.values_bytes % size_of::<f64>() as u64 != 0
                {
                    return Err(error(
                        "host column physical layout differs from the canonical result type",
                    ));
                }
                let entries = |bytes: u64, width: usize| {
                    usize::try_from(bytes / width as u64)
                        .map_err(|_| error("GeoArrow buffer extent is not host-addressable"))
                };
                Ok(Self::GeoArrow {
                    geometry_type: layout.geometry_type,
                    rows,
                    offsets: vec![0; entries(layout.text_offsets_bytes, size_of::<i64>())?],
                    values: vec![0.0; entries(layout.values_bytes, size_of::<f64>())?],
                    validity,
                })
            }
            cugeo_geometry_plan::DataType::Text { .. }
            | cugeo_geometry_plan::DataType::Numeric
            | cugeo_geometry_plan::DataType::Binary
            | cugeo_geometry_plan::DataType::Geometry(_)
            | cugeo_geometry_plan::DataType::Geography(_) => {
                let (binary, layout_matches) = match field.value_type.data {
                    cugeo_geometry_plan::DataType::Binary => {
                        (true, layout.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL)
                    }
                    cugeo_geometry_plan::DataType::Geometry(_)
                    | cugeo_geometry_plan::DataType::Geography(_) => (
                        true,
                        matches!(
                            layout.layout,
                            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR
                                | CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB
                        ),
                    ),
                    _ => (false, layout.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT),
                };
                let offset_count = rows.checked_add(1).ok_or_else(|| {
                    NativeGroupedRequestError::contract(
                        "cugeo_geometry_cudf_result_get_host_layout",
                        "text offset count overflows the host address space",
                    )
                })?;
                if !layout_matches
                    || layout.values_bytes != 0
                    || layout.text_offsets_bytes
                        != checked_byte_extent(offset_count, size_of::<i64>(), "text offset")?
                {
                    return Err(NativeGroupedRequestError::contract(
                        "cugeo_geometry_cudf_result_get_host_layout",
                        "host column physical layout differs from the canonical result type",
                    ));
                }
                let chars = usize::try_from(layout.text_chars_bytes).map_err(|_| {
                    NativeGroupedRequestError::contract(
                        "cugeo_geometry_cudf_result_get_host_layout",
                        "text character extent is not host-addressable",
                    )
                })?;
                Ok(if binary {
                    Self::Binary {
                        offsets: vec![0; offset_count],
                        bytes: vec![0; chars],
                        validity,
                        layout: layout.layout,
                    }
                } else {
                    Self::Text {
                        offsets: vec![0; offset_count],
                        chars: vec![0; chars],
                        validity,
                    }
                })
            }
            _ => Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_result_get_host_layout",
                "host column physical layout differs from the canonical result type",
            )),
        }
    }

    /// The encoding of a Geometry column's bytes as [`Self::into_values`]
    /// gives them: ISO WKB for GEOMETRY_WKB and GEOMETRY_GEOARROW, EWKB for
    /// GEOMETRY_SIDECAR; None for every other storage.
    pub(super) fn geometry_encoding(&self) -> Option<crate::file_query::ResultGeometryEncoding> {
        match self {
            Self::Binary {
                layout: CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
                ..
            }
            | Self::GeoArrow { .. } => Some(crate::file_query::ResultGeometryEncoding::IsoWkb),
            Self::Binary {
                layout: CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
                ..
            } => Some(crate::file_query::ResultGeometryEncoding::Ewkb),
            _ => None,
        }
    }

    pub(super) fn into_values(
        self,
    ) -> Result<(HostColumnValues, Option<Vec<u8>>), NativeGroupedRequestError> {
        match self {
            Self::Boolean { values, validity } => {
                if values.iter().any(|value| *value > 1) {
                    return Err(NativeGroupedRequestError::contract(
                        "cugeo_geometry_cudf_result_to_host",
                        "native boolean output is neither 0 nor 1",
                    ));
                }
                Ok((HostColumnValues::Boolean(values.into()), validity))
            }
            Self::Int32 { values, validity } => {
                Ok((HostColumnValues::Int32(values.into()), validity))
            }
            Self::GeoArrow {
                geometry_type,
                rows,
                offsets,
                values,
                validity,
            } => {
                let column = HostGeoArrow::from_packed(geometry_type, rows, offsets, values)?;
                let values = (0..rows)
                    .map(|row| {
                        if validity.as_ref().is_some_and(|validity| validity[row] == 0) {
                            Vec::new()
                        } else {
                            column.iso_wkb(row)
                        }
                    })
                    .collect::<Vec<_>>();
                Ok((HostColumnValues::Binary(values.into()), validity))
            }
            Self::Binary {
                offsets,
                bytes,
                validity,
                ..
            } => {
                let values = offset_ranges(&offsets, bytes.len())?
                    .map(|range| bytes[range].to_vec())
                    .collect::<Vec<_>>();
                Ok((HostColumnValues::Binary(values.into()), validity))
            }
            Self::Int64 { values, validity } => {
                Ok((HostColumnValues::Int64(values.into()), validity))
            }
            Self::Decimal64 {
                values,
                scale,
                validity,
            } => Ok((
                HostColumnValues::Text(
                    values
                        .into_iter()
                        .map(|value| decimal_text(i128::from(value), scale))
                        .collect::<Vec<_>>()
                        .into(),
                ),
                validity,
            )),
            Self::Decimal128 {
                values,
                scale,
                validity,
            } => Ok((
                HostColumnValues::Text(
                    values
                        .into_iter()
                        .map(|value| decimal_text(value, scale))
                        .collect::<Vec<_>>()
                        .into(),
                ),
                validity,
            )),
            Self::Float64 { values, validity } => {
                Ok((HostColumnValues::Float64(values.into()), validity))
            }
            Self::Text {
                offsets,
                chars,
                validity,
            } => {
                let values = offset_ranges(&offsets, chars.len())?
                    .map(|range| {
                        std::str::from_utf8(&chars[range])
                            .map(str::to_owned)
                            .map_err(|_| {
                                NativeGroupedRequestError::contract(
                                    "cugeo_geometry_cudf_result_to_host",
                                    "native text output is not valid UTF-8",
                                )
                            })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((HostColumnValues::Text(values.into()), validity))
            }
        }
    }
}

/// The byte range of every row of exported Int64 offsets over `len` bytes,
/// after checking that the offsets start at zero, end at `len` and never
/// decrease.
pub(super) fn offset_ranges(
    offsets: &[i64],
    len: usize,
) -> Result<impl Iterator<Item = std::ops::Range<usize>> + '_, NativeGroupedRequestError> {
    let error = |detail: &'static str| {
        NativeGroupedRequestError::contract("cugeo_geometry_cudf_result_to_host", detail)
    };
    if offsets.first().copied() != Some(0) || offsets.last().copied() != i64::try_from(len).ok() {
        return Err(error(
            "offsets do not exactly bound the exported byte buffer",
        ));
    }
    if offsets.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(error("offsets are not monotonic"));
    }
    // Nonnegative and bounded by `len` (checked above), so the casts are exact.
    Ok(offsets
        .windows(2)
        .map(|pair| pair[0] as usize..pair[1] as usize))
}

/// The text of a Decimal's unscaled `value` at `scale`: an optional minus,
/// the integer digits ("0" when none) and `scale` fraction digits.
pub(crate) fn decimal_text(value: i128, scale: u8) -> String {
    let digits = value.unsigned_abs().to_string();
    let scale = usize::from(scale);
    let mut text = String::with_capacity(
        digits
            .len()
            .saturating_add(usize::from(value < 0))
            .saturating_add(usize::from(scale > 0))
            .saturating_add(scale.saturating_sub(digits.len())),
    );
    if value < 0 {
        text.push('-');
    }
    if scale == 0 {
        text.push_str(&digits);
    } else if digits.len() > scale {
        let integer_end = digits.len() - scale;
        text.push_str(&digits[..integer_end]);
        text.push('.');
        text.push_str(&digits[integer_end..]);
    } else {
        text.push_str("0.");
        text.extend(std::iter::repeat_n('0', scale - digits.len()));
        text.push_str(&digits);
    }
    text
}

pub(super) fn checked_byte_extent(
    elements: usize,
    width: usize,
    subject: &'static str,
) -> Result<u64, NativeGroupedRequestError> {
    let bytes = elements.checked_mul(width).ok_or_else(|| {
        NativeGroupedRequestError::contract(
            "cugeo_geometry_cudf_result_get_host_layout",
            format!("{subject} byte extent overflows the host address space"),
        )
    })?;
    u64::try_from(bytes).map_err(|_| {
        NativeGroupedRequestError::contract(
            "cugeo_geometry_cudf_result_get_host_layout",
            format!("{subject} byte extent is not representable by the native ABI"),
        )
    })
}

fn fixed_width_layout_matches<T>(
    layout: &CugeoGeometryCudfHostColumnLayout,
    rows: usize,
) -> Result<bool, NativeGroupedRequestError> {
    Ok(layout.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH
        && layout.values_bytes == checked_byte_extent(rows, size_of::<T>(), "fixed-width value")?
        && layout.text_offsets_bytes == 0
        && layout.text_chars_bytes == 0)
}

fn exact_byte_buffer(
    actual: u64,
    expected: usize,
    subject: &'static str,
) -> Result<Vec<u8>, NativeGroupedRequestError> {
    if actual != checked_byte_extent(expected, 1, subject)? {
        return Err(NativeGroupedRequestError::contract(
            "cugeo_geometry_cudf_result_get_host_layout",
            format!("{subject} byte extent differs from the row count"),
        ));
    }
    Ok(vec![0; expected])
}

pub(super) fn host_column_desc(
    field: &Field,
    row_count: u64,
    storage: &mut HostColumnStorage,
) -> Result<CugeoGeometryCudfMutableHostColumnDesc, NativeGroupedRequestError> {
    let type_metadata =
        crate::data::c_abi::logical_type_metadata(&field.value_type).map_err(|error| {
            NativeGroupedRequestError::contract("host result type", error.to_string())
        })?;
    let geometry_type = match storage {
        HostColumnStorage::GeoArrow { geometry_type, .. } => *geometry_type,
        _ => 0,
    };
    let (
        layout,
        values,
        values_bytes,
        text_offsets,
        text_offsets_bytes,
        text_chars,
        text_chars_bytes,
        validity,
    ) = match storage {
        HostColumnStorage::Boolean { values, validity }
            if matches!(field.value_type.data, DataType::Boolean) =>
        {
            (
                CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                pointer_or_null_mut(values).cast(),
                checked_byte_extent(values.len(), 1, "fixed-width value")?,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                0,
                validity,
            )
        }
        HostColumnStorage::Int32 { values, validity }
            if matches!(field.value_type.data, DataType::Int32 | DataType::Date) =>
        {
            (
                CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                pointer_or_null_mut(values).cast(),
                checked_byte_extent(values.len(), size_of::<i32>(), "fixed-width value")?,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                0,
                validity,
            )
        }
        HostColumnStorage::Binary {
            offsets,
            bytes,
            validity,
            layout,
        } if matches!(
            (&field.value_type.data, *layout),
            (DataType::Binary, CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL)
                | (
                    DataType::Geometry(_) | DataType::Geography(_),
                    CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR
                        | CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB
                )
        ) =>
        {
            (
                *layout,
                ptr::null_mut(),
                0,
                pointer_or_null_mut(offsets),
                checked_byte_extent(offsets.len(), size_of::<i64>(), "binary offset")?,
                pointer_or_null_mut(bytes),
                checked_byte_extent(bytes.len(), 1, "binary byte")?,
                validity,
            )
        }
        HostColumnStorage::GeoArrow {
            offsets,
            values,
            validity,
            ..
        } if matches!(
            field.value_type.data,
            DataType::Geometry(_) | DataType::Geography(_)
        ) =>
        {
            (
                CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
                pointer_or_null_mut(values).cast(),
                checked_byte_extent(values.len(), size_of::<f64>(), "GeoArrow ordinate")?,
                pointer_or_null_mut(offsets),
                checked_byte_extent(offsets.len(), size_of::<i64>(), "GeoArrow offset")?,
                ptr::null_mut(),
                0,
                validity,
            )
        }
        HostColumnStorage::Int64 { values, validity }
            if matches!(
                field.value_type.data,
                DataType::Int64 | DataType::Timestamp { .. } | DataType::Duration { .. }
            ) =>
        {
            (
                CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                pointer_or_null_mut(values).cast(),
                checked_byte_extent(values.len(), size_of::<i64>(), "fixed-width value")?,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                0,
                validity,
            )
        }
        HostColumnStorage::Decimal64 {
            values,
            scale,
            validity,
        } if matches!(
            field.value_type.data,
            DataType::Decimal {
                precision: 1..=18,
                scale: field_scale,
            } if field_scale == *scale
        ) =>
        {
            (
                CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                pointer_or_null_mut(values).cast(),
                checked_byte_extent(values.len(), size_of::<i64>(), "fixed-width value")?,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                0,
                validity,
            )
        }
        HostColumnStorage::Decimal128 {
            values,
            scale,
            validity,
        } if matches!(
            field.value_type.data,
            DataType::Decimal {
                precision: 19..=38,
                scale: field_scale,
            } if field_scale == *scale
        ) =>
        {
            (
                CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                pointer_or_null_mut(values).cast(),
                checked_byte_extent(values.len(), size_of::<i128>(), "fixed-width value")?,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                0,
                validity,
            )
        }
        HostColumnStorage::Float64 { values, validity }
            if matches!(field.value_type.data, DataType::Float64) =>
        {
            (
                CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                pointer_or_null_mut(values).cast(),
                checked_byte_extent(values.len(), size_of::<f64>(), "fixed-width value")?,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                0,
                validity,
            )
        }
        HostColumnStorage::Text {
            offsets,
            chars,
            validity,
        } if matches!(
            field.value_type.data,
            DataType::Text { .. } | DataType::Numeric
        ) =>
        {
            (
                CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT,
                ptr::null_mut(),
                0,
                pointer_or_null_mut(offsets),
                checked_byte_extent(offsets.len(), size_of::<i64>(), "text offset")?,
                pointer_or_null_mut(chars),
                checked_byte_extent(chars.len(), 1, "text character")?,
                validity,
            )
        }
        _ => {
            return Err(NativeGroupedRequestError::contract(
                "host result type",
                "host storage does not match the exact result logical type",
            ));
        }
    };
    Ok(CugeoGeometryCudfMutableHostColumnDesc {
        field_id: field.id.0,
        logical_type: type_metadata.logical_type,
        decimal_precision: type_metadata.decimal_precision,
        decimal_scale: type_metadata.decimal_scale,
        time_unit: type_metadata.time_unit,
        timestamp_adjusted_to_utc: type_metadata.timestamp_adjusted_to_utc,
        type_digest: type_metadata.type_digest,
        nullable: u32::from(field.value_type.nullable),
        layout,
        geometry_type,
        field_name: bytes(field.name.as_bytes()),
        row_count,
        values,
        values_bytes,
        text_offsets,
        text_offsets_bytes,
        text_chars,
        text_chars_bytes,
        validity: validity
            .as_mut()
            .map_or(ptr::null_mut(), |values| pointer_or_null_mut(values)),
        validity_bytes: validity
            .as_ref()
            .map(|values| checked_byte_extent(values.len(), 1, "validity"))
            .transpose()?
            .unwrap_or(0),
        ..CugeoGeometryCudfMutableHostColumnDesc::new()
    })
}

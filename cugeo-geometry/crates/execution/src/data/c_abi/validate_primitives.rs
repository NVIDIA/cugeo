// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn validate_header(
    struct_size: u32,

    expected: usize,
    subject: &'static str,
) -> Result<(), CAbiError> {
    if usize::try_from(struct_size).ok() != Some(expected) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            subject,
        ));
    }
    Ok(())
}

pub(super) fn validate_reserved(values: &[u64], subject: &'static str) -> Result<(), CAbiError> {
    if values.iter().any(|value| *value != 0) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ReservedNonzero,
            subject,
        ));
    }
    Ok(())
}

pub(super) fn validate_identity(
    identity: CugeoGeometryCudfIdentity,
    subject: &'static str,
) -> Result<(), CAbiError> {
    if identity.is_zero() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidIdentity,
            subject,
        ));
    }
    Ok(())
}

pub(super) fn validate_bool(value: u32, subject: &'static str) -> Result<(), CAbiError> {
    if value > 1 {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::NullabilityMismatch,
            subject,
        ));
    }
    Ok(())
}

pub(super) fn validate_row_count(value: u64, subject: &'static str) -> Result<(), CAbiError> {
    if value > CUGEO_GEOMETRY_CUDF_MAX_ROWS {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            subject,
        ));
    }
    Ok(())
}

pub(super) fn validate_column_count(value: u64, element_size: usize) -> Result<(), CAbiError> {
    let extent = u64::try_from(element_size)
        .ok()
        .and_then(|element_size| value.checked_mul(element_size))
        .and_then(|bytes| usize::try_from(bytes).ok());
    if value > CUGEO_GEOMETRY_CUDF_MAX_ROWS || extent.is_none() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "column descriptor extent",
        ));
    }
    Ok(())
}

pub(super) fn validate_residency(value: u32) -> Result<(), CAbiError> {
    if !matches!(
        value,
        CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST | CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA
    ) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ResidencyMismatch,
            "residency",
        ));
    }
    Ok(())
}

pub(super) fn validate_shape(shape: u32, rows: u64) -> Result<(), CAbiError> {
    match shape {
        CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR if rows != 1 => Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "scalar row count",
        )),
        CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR
        | CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR
        | CUGEO_GEOMETRY_CUDF_SHAPE_RELATION => Ok(()),
        _ => Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::TypeMismatch,
            "result shape",
        )),
    }
}

pub(super) fn validate_contract_identity(
    contract: &CugeoGeometryCudfResultContractIdentity,
) -> Result<(), CAbiError> {
    if contract.algorithm != CUGEO_GEOMETRY_CUDF_DIGEST_SHA256
        || contract.result_contract.bytes.iter().all(|byte| *byte == 0)
        || contract
            .physical_program_seal
            .bytes
            .iter()
            .all(|byte| *byte == 0)
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ContractMismatch,
            "result contract identity",
        ));
    }
    Ok(())
}

/// The bytes of one stored value of a Decimal of `precision` (api.h): 8 up to
/// `CUGEO_GEOMETRY_CUDF_DECIMAL64_MAX_PRECISION`, 16 up to `CUGEO_GEOMETRY_CUDF_DECIMAL_MAX_PRECISION`,
/// and `None` for a precision outside 1 to `CUGEO_GEOMETRY_CUDF_DECIMAL_MAX_PRECISION`.
pub fn decimal_value_bytes(precision: i32) -> Option<u64> {
    match u32::try_from(precision).ok()? {
        0 => None,
        p if p <= CUGEO_GEOMETRY_CUDF_DECIMAL64_MAX_PRECISION => Some(8),
        p if p <= CUGEO_GEOMETRY_CUDF_DECIMAL_MAX_PRECISION => Some(16),
        _ => None,
    }
}

pub(super) fn fixed_width_extent(
    logical_type: u32,
    decimal_precision: i32,
    rows: u64,
) -> Result<u64, CAbiError> {
    let width = match logical_type {
        CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN => 1,
        CUGEO_GEOMETRY_CUDF_TYPE_INT32 | CUGEO_GEOMETRY_CUDF_TYPE_DATE => 4,
        CUGEO_GEOMETRY_CUDF_TYPE_INT64
        | CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
        | CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP
        | CUGEO_GEOMETRY_CUDF_TYPE_DURATION => 8,
        CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL => {
            decimal_value_bytes(decimal_precision).ok_or_else(|| {
                CAbiError::new(
                    CugeoGeometryCudfStatusCode::TypeMismatch,
                    "decimal precision",
                )
            })?
        }
        _ => {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "fixed-width logical type",
            ));
        }
    };
    rows.checked_mul(width).ok_or_else(|| {
        CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "fixed-width value extent",
        )
    })
}

pub(super) fn validate_required_name_span(
    span: CugeoGeometryCudfBytes,
    trusted: &[u8],
    subject: &'static str,
) -> Result<(), CAbiError> {
    validate_name_span(span, trusted, false, subject)
}

pub(super) fn validate_field_name_span(
    span: CugeoGeometryCudfBytes,
    trusted: &[u8],
    subject: &'static str,
) -> Result<(), CAbiError> {
    validate_name_span(span, trusted, true, subject)
}

fn validate_name_span(
    span: CugeoGeometryCudfBytes,
    trusted: &[u8],
    allow_empty: bool,
    subject: &'static str,
) -> Result<(), CAbiError> {
    validate_text_span(
        span,
        trusted,
        CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize,
        allow_empty,
        subject,
    )
}

/// Checks `span` against the bytes `trusted` it must name, in the order of the
/// native `require_bytes` (`backends/cudf/src/api_boundary.hpp`):
/// LIMIT_EXCEEDED above `maximum`, LENGTH_MISMATCH for a size without data or
/// data without a size, INVALID_ARGUMENT for an empty required span, then
/// LENGTH_MISMATCH when it names other bytes than `trusted`, and
/// INVALID_ARGUMENT for bytes that are not UTF-8.
pub(super) fn validate_text_span(
    span: CugeoGeometryCudfBytes,
    trusted: &[u8],
    maximum: usize,
    allow_empty: bool,
    subject: &'static str,
) -> Result<(), CAbiError> {
    if span.size > maximum as u64 {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            subject,
        ));
    }
    if (span.size == 0) != span.data.is_null() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            subject,
        ));
    }
    if !allow_empty && span.size == 0 {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            subject,
        ));
    }
    if usize::try_from(span.size).ok() != Some(trusted.len())
        || (!trusted.is_empty() && !ptr::eq(span.data, trusted.as_ptr()))
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            subject,
        ));
    }
    if std::str::from_utf8(trusted).is_err() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            subject,
        ));
    }
    Ok(())
}

pub(super) fn validate_array<T>(
    raw: *const T,
    count: u64,
    trusted: &[T],
    subject: &'static str,
) -> Result<(), CAbiError> {
    if usize::try_from(count).ok() != Some(trusted.len())
        || (trusted.is_empty() && !raw.is_null())
        || (!trusted.is_empty() && !ptr::eq(raw, trusted.as_ptr()))
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            subject,
        ));
    }
    Ok(())
}

pub(super) fn validate_array_mut<T>(
    raw: *mut T,
    count: u64,
    trusted: &[T],
    subject: &'static str,
) -> Result<(), CAbiError> {
    validate_array(raw.cast_const(), count, trusted, subject)
}

pub(super) fn validate_const_pointer_length(
    pointer: *const c_void,
    actual: u64,
    expected: u64,
    subject: &'static str,
) -> Result<(), CAbiError> {
    if actual != expected || (expected == 0) != pointer.is_null() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            subject,
        ));
    }
    Ok(())
}

pub(super) fn validate_mut_pointer_length(
    pointer: *mut c_void,
    actual: u64,
    expected: u64,
    subject: &'static str,
) -> Result<(), CAbiError> {
    validate_const_pointer_length(pointer.cast_const(), actual, expected, subject)
}

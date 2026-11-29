// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[cfg(feature = "cudf-request")]
fn parameter_payload(parameter: &crate::file_query::ParameterBinding) -> Result<(), CAbiError> {
    use crate::file_query::ParameterValue;
    let matches = match &parameter.value {
        None => true,
        Some(ParameterValue::Boolean(_)) => matches!(parameter.value_type.data, DataType::Boolean),
        Some(ParameterValue::Int32(_)) => matches!(parameter.value_type.data, DataType::Int32),
        Some(ParameterValue::Int64(_)) => matches!(parameter.value_type.data, DataType::Int64),
        Some(ParameterValue::Float64(_)) => matches!(parameter.value_type.data, DataType::Float64),
        Some(ParameterValue::Text(_)) => matches!(parameter.value_type.data, DataType::Text { .. }),
    };
    if matches {
        return Ok(());
    }
    Err(CAbiError::new(
        CugeoGeometryCudfStatusCode::TypeMismatch,
        "parameter payload type",
    ))
}

#[cfg(feature = "cudf-request")]
pub(crate) fn validate_parameter_bindings(
    parameters: &[crate::file_query::ParameterBinding],
    declared: &BTreeMap<String, ValueType>,
) -> Result<(), CAbiError> {
    if parameters.len() > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS as usize {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "parameter count",
        ));
    }
    let mut text_bytes = 0usize;
    for parameter in parameters {
        if parameter.name.is_empty()
            || parameter.name.len() > CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::InvalidArgument,
                "parameter name",
            ));
        }
        let text = match &parameter.value {
            Some(crate::file_query::ParameterValue::Text(value)) => value.len(),
            _ => 0,
        };
        text_bytes = text_bytes
            .saturating_add(parameter.name.len())
            .saturating_add(text);
        if text_bytes > CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES as usize {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::LimitExceeded,
                "parameter text",
            ));
        }
        parameter_payload(parameter)?;
    }
    let mut inventory: Vec<_> = parameters.iter().collect();
    inventory.sort_unstable_by(|left, right| left.name.cmp(&right.name));
    if inventory
        .windows(2)
        .any(|pair| pair[0].name == pair[1].name)
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::DuplicateField,
            "parameter name",
        ));
    }
    if inventory.len() != declared.len() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "declared parameter inventory",
        ));
    }
    for (name, expected) in declared {
        let index = inventory
            .binary_search_by(|value| value.name.cmp(name))
            .map_err(|_| {
                CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "declared parameter inventory",
                )
            })?;
        if inventory[index].value_type != *expected {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "declared parameter type",
            ));
        }
        if inventory[index].value.is_none() && !expected.nullable {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::NullabilityMismatch,
                "declared parameter validity",
            ));
        }
    }
    Ok(())
}

#[cfg(feature = "cudf-request")]
pub(crate) fn parameter_descriptors(
    parameters: &[crate::file_query::ParameterBinding],
    used: &[Vec<u8>],
) -> Result<Vec<CugeoGeometryCudfParameterValue>, CAbiError> {
    use crate::file_query::ParameterValue;
    for parameter in parameters {
        parameter_payload(parameter)?;
        if parameter.value.is_none()
            && !parameter.value_type.nullable
            && used
                .binary_search_by(|name| name.as_slice().cmp(parameter.name.as_bytes()))
                .is_err()
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::NullabilityMismatch,
                "parameter validity",
            ));
        }
    }
    parameters
        .iter()
        .filter(|parameter| {
            used.binary_search_by(|name| name.as_slice().cmp(parameter.name.as_bytes()))
                .is_ok()
        })
        .map(|parameter| {
            let logical_type = scalar_logical_type(&parameter.value_type.data)?;
            let (payload_type, bits, text) = match &parameter.value {
                None => (logical_type, 0, ""),
                Some(ParameterValue::Boolean(value)) => {
                    (CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, u64::from(*value), "")
                }
                Some(ParameterValue::Int32(value)) => {
                    (CUGEO_GEOMETRY_CUDF_TYPE_INT32, i64::from(*value) as u64, "")
                }
                Some(ParameterValue::Int64(value)) => {
                    (CUGEO_GEOMETRY_CUDF_TYPE_INT64, *value as u64, "")
                }
                Some(ParameterValue::Float64(value)) => {
                    (CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, *value, "")
                }
                Some(ParameterValue::Text(value)) => {
                    (CUGEO_GEOMETRY_CUDF_TYPE_TEXT, 0, value.as_str())
                }
            };
            if payload_type != logical_type {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::TypeMismatch,
                    "parameter payload type",
                ));
            }
            Ok(CugeoGeometryCudfParameterValue {
                logical_type,
                nullable: u32::from(parameter.value_type.nullable),
                type_digest: value_type_digest(&parameter.value_type)?,
                valid: u32::from(parameter.value.is_some()),
                name: CugeoGeometryCudfBytes {
                    data: parameter.name.as_ptr(),
                    size: parameter.name.len() as u64,
                },
                value_bits: bits,
                text: CugeoGeometryCudfBytes {
                    data: if text.is_empty() {
                        ptr::null()
                    } else {
                        text.as_ptr()
                    },
                    size: text.len() as u64,
                },
                ..CugeoGeometryCudfParameterValue::new()
            })
        })
        .collect()
}

/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_program_info_metadata(
    info: &CugeoGeometryCudfProgramInfo,
) -> Result<(), CAbiError> {
    validate_header(
        info.struct_size,
        size_of::<CugeoGeometryCudfProgramInfo>(),
        "program info",
    )?;
    if info.reserved0 != 0 || info.reserved.iter().any(|value| *value != 0) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ReservedNonzero,
            "program info",
        ));
    }
    if info.contract_digest != *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ContractMismatch,
            "program info contract digest",
        ));
    }
    if info.operation_count == 0
        || info.operation_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
        || info.reference_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "program info records",
        ));
    }
    validate_identity(info.program_identity, "program identity")?;
    validate_digest(info.physical_program_seal, "physical program seal")?;
    validate_digest(info.result_contract_digest, "result contract digest")?;
    validate_digest(info.bound_backend_digest, "bound backend digest")?;
    validate_digest(info.normalized_record_digest, "normalized record digest")
}

/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_execute_metadata(
    desc: &CugeoGeometryCudfExecuteDesc,
    inputs: &[CugeoGeometryCudfExecutionInput],
    input_ids: &[&[u8]],
    envelopes: &[CugeoGeometryCudfMemoryEnvelope],
    parameters: &[CugeoGeometryCudfParameterValue],
    parameter_names: &[&[u8]],
    parameter_text: &[&[u8]],
) -> Result<(), CAbiError> {
    validate_header(
        desc.struct_size,
        size_of::<CugeoGeometryCudfExecuteDesc>(),
        "execute",
    )?;
    validate_reserved(&desc.reserved, "execute")?;
    if desc.input_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
        || desc.envelope_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
        || desc.parameter_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "execute records",
        ));
    }
    validate_array(desc.inputs, desc.input_count, inputs, "execution inputs")?;
    validate_array(
        desc.envelopes,
        desc.envelope_count,
        envelopes,
        "execution envelopes",
    )?;
    validate_array(
        desc.parameters,
        desc.parameter_count,
        parameters,
        "execution parameters",
    )?;
    if input_ids.len() != inputs.len() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "execution input ids",
        ));
    }
    if parameter_names.len() != parameters.len() || parameter_text.len() != parameters.len() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "execution parameter spans",
        ));
    }
    validate_identity(desc.expected_program_identity, "expected program identity")?;
    validate_identity(desc.result_version, "result version")?;
    validate_identity(desc.result_owner, "result owner")?;
    validate_identity(desc.result_row_domain_version, "result row domain version")?;
    validate_identity(desc.result_row_domain_owner, "result row domain owner")?;
    validate_contract_identity(&desc.result_contract)?;
    let mut reads = BTreeSet::new();
    for (input, id) in inputs.iter().zip(input_ids) {
        validate_header(
            input.struct_size,
            size_of::<CugeoGeometryCudfExecutionInput>(),
            "execution input",
        )?;
        validate_reserved(&input.reserved, "execution input")?;
        validate_required_name_span(input.input_id, id, "execution input id")?;
        if input.table.is_null() {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::InvalidArgument,
                "execution table handle",
            ));
        }
        validate_identity(input.table_version, "execution table version")?;
        validate_identity(input.table_owner, "execution table owner")?;
        if !reads.insert(input.read_id) {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::DuplicateField,
                "execution input Read",
            ));
        }
    }
    if desc.envelope_count != 4 {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "execute envelope count",
        ));
    }
    for (index, envelope) in envelopes.iter().enumerate() {
        validate_header(
            envelope.struct_size,
            size_of::<CugeoGeometryCudfMemoryEnvelope>(),
            "memory envelope",
        )?;
        if envelope.reserved0 != 0 || envelope.reserved.iter().any(|value| *value != 0) {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ReservedNonzero,
                "memory envelope",
            ));
        }
        if envelope.domain != CUGEO_GEOMETRY_CUDF_MEMORY_INPUT + index as u32 {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ContractMismatch,
                "disjoint memory envelopes",
            ));
        }
    }
    let mut parameter_ids = BTreeSet::new();
    let mut parameter_bytes = 0usize;
    for ((parameter, name), text) in parameters.iter().zip(parameter_names).zip(parameter_text) {
        validate_header(
            parameter.struct_size,
            size_of::<CugeoGeometryCudfParameterValue>(),
            "parameter value",
        )?;
        validate_reserved(&parameter.reserved, "parameter value")?;
        validate_text_span(
            parameter.name,
            name,
            CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize,
            false,
            "parameter name",
        )?;
        validate_text_span(
            parameter.text,
            text,
            CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES as usize,
            true,
            "parameter text",
        )?;
        parameter_bytes = parameter_bytes
            .checked_add(name.len())
            .and_then(|bytes| bytes.checked_add(text.len()))
            .ok_or_else(|| {
                CAbiError::new(CugeoGeometryCudfStatusCode::LimitExceeded, "parameter text")
            })?;
        if parameter_bytes > CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES as usize {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::LimitExceeded,
                "parameter text",
            ));
        }
        validate_execute_parameter_payload(
            parameter.logical_type,
            parameter.valid,
            parameter.value_bits,
            text,
        )?;
        validate_logical_type_contract(
            parameter.logical_type,
            parameter.decimal_precision,
            parameter.decimal_scale,
            parameter.time_unit,
            parameter.timestamp_adjusted_to_utc,
            parameter.type_digest,
            parameter.nullable,
            false,
            "parameter logical type",
        )?;
        if !parameter_ids.insert(*name) {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::DuplicateField,
                "parameter name",
            ));
        }
    }
    Ok(())
}

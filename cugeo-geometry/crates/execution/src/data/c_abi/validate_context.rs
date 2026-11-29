// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[path = "build_component_schemas.rs"]
mod build_component_schemas;
use build_component_schemas::BUILD_COMPONENT_SCHEMA_IDENTITIES;

/// # Errors
/// Returns `ContractMismatch` unless the input is exactly 64 lowercase hexadecimal digits.
pub fn digest256_from_lower_hex(value: &str) -> Result<CugeoGeometryCudfDigest256, CAbiError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ContractMismatch,
            "lowercase SHA-256",
        ));
    }
    let mut bytes = [0u8; 32];
    for (output, pair) in bytes.iter_mut().zip(value.as_bytes().chunks_exact(2)) {
        *output = (hex_nibble(pair[0]) << 4) | hex_nibble(pair[1]);
    }
    Ok(CugeoGeometryCudfDigest256 { bytes })
}

pub(super) fn digest_lower_hex(value: CugeoGeometryCudfDigest256) -> [u8; 64] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = [0u8; 64];
    for (index, byte) in value.bytes.iter().copied().enumerate() {
        encoded[index * 2] = HEX[(byte >> 4) as usize];
        encoded[index * 2 + 1] = HEX[(byte & 0x0f) as usize];
    }
    encoded
}

pub(super) fn digest_from_lower_hex_bytes(value: &[u8]) -> Option<CugeoGeometryCudfDigest256> {
    if value.len() != 64
        || !value
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
    {
        return None;
    }
    let mut bytes = [0u8; 32];
    for (output, pair) in bytes.iter_mut().zip(value.chunks_exact(2)) {
        *output = (hex_nibble(pair[0]) << 4) | hex_nibble(pair[1]);
    }
    Some(CugeoGeometryCudfDigest256 { bytes })
}

const fn hex_nibble(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        _ => 0,
    }
}

/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_external_owner_metadata(
    desc: &CugeoGeometryCudfExternalOwnerDesc,
) -> Result<(), CAbiError> {
    validate_header(
        desc.struct_size,
        size_of::<CugeoGeometryCudfExternalOwnerDesc>(),
        "external owner",
    )?;
    validate_reserved(&desc.reserved, "external owner")?;
    if desc.release.is_none() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "external owner release callback",
        ));
    }
    Ok(())
}

/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_diagnostic_metadata(
    diagnostic: &CugeoGeometryCudfDiagnostic,
) -> Result<(), CAbiError> {
    validate_header(
        diagnostic.struct_size,
        size_of::<CugeoGeometryCudfDiagnostic>(),
        "diagnostic",
    )?;
    if diagnostic.reserved.iter().any(|value| *value != 0) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ReservedNonzero,
            "diagnostic",
        ));
    }
    let paired = match diagnostic.reason {
        CUGEO_GEOMETRY_CUDF_REASON_NONE => true,
        CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL => {
            diagnostic.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
        }
        CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED => {
            diagnostic.status != CUGEO_GEOMETRY_CUDF_SUCCESS
        }
        _ => false,
    };
    if !paired {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ContractMismatch,
            "diagnostic reason",
        ));
    }
    Ok(())
}

pub(super) fn validate_digest(
    digest: CugeoGeometryCudfDigest256,
    subject: &'static str,
) -> Result<(), CAbiError> {
    if digest.bytes.iter().all(|byte| *byte == 0) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ContractMismatch,
            subject,
        ));
    }
    Ok(())
}

/// Whether an operation produces a relation (as opposed to a scalar
/// expression or a requirement check). A stage's last relational operation
/// is the one its boundary describes.
fn is_relational_operation(kind: u32) -> bool {
    !matches!(
        kind,
        CUGEO_GEOMETRY_CUDF_OP_FIELD
            | CUGEO_GEOMETRY_CUDF_OP_LITERAL
            | CUGEO_GEOMETRY_CUDF_OP_PARAMETER
            | CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL
            | CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION
    )
}

/// A stage program operation names its outputs through its references when
/// no stage boundary lists them: an Aggregate that a later relational
/// operation of its stage consumes, or a Project that a later operation of
/// its stage other than FILTER, SORT, TOP_K or LIMIT (which keep the field
/// list) consumes.
pub(super) fn names_internal_outputs(kind: u32, later: impl IntoIterator<Item = u32>) -> bool {
    let mut later = later
        .into_iter()
        .filter(|later| is_relational_operation(*later));
    match kind {
        CUGEO_GEOMETRY_CUDF_OP_AGGREGATE => later.next().is_some(),
        CUGEO_GEOMETRY_CUDF_OP_PROJECT => later.any(|later| {
            !matches!(
                later,
                CUGEO_GEOMETRY_CUDF_OP_FILTER
                    | CUGEO_GEOMETRY_CUDF_OP_SORT
                    | CUGEO_GEOMETRY_CUDF_OP_TOP_K
                    | CUGEO_GEOMETRY_CUDF_OP_LIMIT
            )
        }),
        _ => false,
    }
}

/// Identity slots stage programs leave zero.
/// Stage-local ABI facts of a stage-implemented stage. What each
/// implementation owns is checked by the native stage executor.
pub(super) fn validate_stage_implementation(
    stage: &CugeoGeometryCudfProgramStage,
    last: bool,
) -> Result<(), CAbiError> {
    if !CUGEO_GEOMETRY_CUDF_STAGE_IMPLEMENTATION_VALUES.contains(&stage.implementation) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "stage implementation",
        ));
    }
    if !CUGEO_GEOMETRY_CUDF_STAGE_OUTPUT_KIND_VALUES.contains(&stage.output_kind) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "stage output kind",
        ));
    }
    let result = stage.implementation == CUGEO_GEOMETRY_CUDF_IMPL_RESULT;
    if result != (stage.output_kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT) || result != last {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "terminal result stage",
        ));
    }
    if stage.flags & !CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED != 0 || (result && stage.flags != 0) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "stage flags",
        ));
    }
    Ok(())
}

/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_build_identity_metadata(
    info: &CugeoGeometryCudfBuildIdentityInfo,
    components: &[CugeoGeometryCudfBuildComponent],
    names: &[&[u8]],
    versions: &[&[u8]],
) -> Result<(), CAbiError> {
    validate_header(
        info.struct_size,
        size_of::<CugeoGeometryCudfBuildIdentityInfo>(),
        "build identity",
    )?;
    if info.reserved0 != 0 || info.reserved.iter().any(|value| *value != 0) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ReservedNonzero,
            "build identity",
        ));
    }
    if info.contract_digest != *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ContractMismatch,
            "build identity contract digest",
        ));
    }
    // Descriptor-only builds report the ten build inputs; native builds
    // append the two loaded-SDK records.
    if info.component_count != CUGEO_GEOMETRY_CUDF_BUILD_SOURCE_CLOSURE
        && info.component_count != CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "build component count",
        ));
    }
    validate_array(
        info.components,
        u64::from(info.component_count),
        components,
        "build components",
    )?;
    if names.len() != components.len() || versions.len() != components.len() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "build component metadata",
        ));
    }
    for (index, ((component, name), version)) in
        components.iter().zip(names).zip(versions).enumerate()
    {
        validate_header(
            component.struct_size,
            size_of::<CugeoGeometryCudfBuildComponent>(),
            "build component",
        )?;
        if component.component_kind != index as u32 + CUGEO_GEOMETRY_CUDF_BUILD_LIBCUDF {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::InvalidArgument,
                "build component kind",
            ));
        }
        if component.reserved0 != 0 || component.reserved.iter().any(|value| *value != 0) {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ReservedNonzero,
                "build component",
            ));
        }
        validate_required_name_span(component.name, name, "build component name")?;
        validate_required_name_span(component.version, version, "build component version")?;
        if (6..10).contains(&index) && *version != BUILD_COMPONENT_SCHEMA_IDENTITIES[index - 6] {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ContractMismatch,
                "build component schema identity",
            ));
        }
        validate_digest(component.identity, "build component digest")?;
    }
    validate_digest(info.complete_backend_digest, "complete backend digest")
}

/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_context_desc_metadata(
    desc: &CugeoGeometryCudfContextDesc,
    provider: &[u8],
    profile: &[u8],
) -> Result<(), CAbiError> {
    validate_header(
        desc.struct_size,
        size_of::<CugeoGeometryCudfContextDesc>(),
        "context descriptor",
    )?;
    validate_reserved(&desc.reserved, "context descriptor")?;
    if desc.device_ordinal < 0 || desc.process_id != u64::from(std::process::id()) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ContextMismatch,
            "context device/process",
        ));
    }
    if desc.maximum_rows == 0 || desc.maximum_rows > CUGEO_GEOMETRY_CUDF_MAX_ROWS {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "context maximum rows",
        ));
    }
    validate_composite_envelope(
        desc.input_device_bytes,
        desc.spatial_device_bytes,
        desc.relational_device_bytes,
        desc.export_device_bytes,
        desc.composite_device_bytes,
    )?;
    if desc.device_memory_limit_bytes != 0
        && desc.device_memory_limit_bytes
            < u64::from(CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES)
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "device memory limit below the 1 GiB minimum",
        ));
    }
    match desc.pinned_host_policy {
        CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE if desc.pinned_host_bytes == 0 => {}
        CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE if desc.pinned_host_bytes > 0 => {}
        CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE | CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE => {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ContractMismatch,
                "pinned-host policy",
            ));
        }
        _ => {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::InvalidArgument,
                "pinned-host policy",
            ))
        }
    }
    validate_required_name_span(desc.spatial_provider, provider, "spatial provider")?;
    validate_required_name_span(desc.spatial_profile, profile, "spatial profile")?;
    validate_digest(
        desc.spatial_qualification_digest,
        "spatial qualification digest",
    )?;
    validate_digest(desc.complete_backend_digest, "complete backend digest")
}

/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_context_info_metadata(
    info: &CugeoGeometryCudfContextInfo,
) -> Result<(), CAbiError> {
    validate_header(
        info.struct_size,
        size_of::<CugeoGeometryCudfContextInfo>(),
        "context info",
    )?;
    validate_reserved(&info.reserved, "context info")?;
    if info.device_ordinal < 0
        || info.process_id != u64::from(std::process::id())
        || info.cuda_context == 0
        || info.execution_stream == 0
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ContextMismatch,
            "context info device/process",
        ));
    }
    if info.maximum_rows == 0 || info.maximum_rows > CUGEO_GEOMETRY_CUDF_MAX_ROWS {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "context info maximum rows",
        ));
    }
    validate_composite_envelope(
        info.input_device_bytes,
        info.spatial_device_bytes,
        info.relational_device_bytes,
        info.export_device_bytes,
        info.composite_device_bytes,
    )?;
    match info.pinned_host_policy {
        CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE if info.pinned_host_bytes == 0 => {}
        CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE if info.pinned_host_bytes > 0 => {}
        _ => {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ContractMismatch,
                "context info pinned-host policy",
            ))
        }
    }
    validate_identity(info.context_identity, "context identity")?;
    validate_digest(
        info.spatial_qualification_digest,
        "spatial qualification digest",
    )?;
    validate_digest(info.complete_backend_digest, "complete backend digest")
}

fn validate_composite_envelope(
    input: u64,
    spatial: u64,
    relational: u64,
    export: u64,
    composite: u64,
) -> Result<(), CAbiError> {
    let total = input
        .checked_add(spatial)
        .and_then(|value| value.checked_add(relational))
        .and_then(|value| value.checked_add(export))
        .ok_or_else(|| {
            CAbiError::new(
                CugeoGeometryCudfStatusCode::LimitExceeded,
                "composite device envelope",
            )
        })?;
    if composite == 0 || total > composite {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "composite device envelope",
        ));
    }
    Ok(())
}

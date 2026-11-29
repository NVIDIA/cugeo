// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owner callbacks, table descriptors, diagnostics and the Rust-against-native
//! status comparisons the parity tests share.

use super::*;

pub fn value_type_digest(value: &ValueType) -> CugeoGeometryCudfDigest256 {
    #[derive(Serialize)]
    struct Envelope<'a> {
        domain: &'static str,
        value: &'a ValueType,
    }

    let mut hash = Sha256::new();
    serde_json::to_writer(
        &mut hash,
        &Envelope {
            domain: "spatial-execution/value-type",
            value,
        },
    )
    .unwrap();
    CugeoGeometryCudfDigest256 {
        bytes: hash.finalize().into(),
    }
}

pub struct ContainedPanicState {
    pub calls: AtomicUsize,
    pub caught: AtomicBool,
}

pub unsafe extern "C" fn caller_contained_panic_callback(opaque: *mut c_void) {
    // SAFETY: the test passes a live `ContainedPanicState` pointer and does not
    // move or destroy it until the native owner has invoked this callback.
    let state = unsafe { &*(opaque.cast::<ContainedPanicState>()) };
    let caught = panic::catch_unwind(AssertUnwindSafe(|| {
        panic!("intentional caller-contained callback panic")
    }))
    .is_err();
    state.caught.store(caught, Ordering::Release);
    state.calls.fetch_add(1, Ordering::AcqRel);
}

/// Overwrites external input storage with 0xA5 once its owner callback has
/// run, so a result that still aliases released storage reads changed values
/// in the checks that follow. While the owner has not run, the storage is
/// still the native result's and nothing is written.
pub fn poison_released_input(
    cuda: &CudaDriver,
    context: usize,
    stream: usize,
    owner_calls: &AtomicUsize,
    extents: &[(u64, usize)],
) {
    if owner_calls.load(Ordering::Acquire) == 1 {
        for &(allocation, bytes) in extents.iter().filter(|(_, bytes)| *bytes > 0) {
            cuda.fill(context, stream, allocation, 0xA5, bytes);
        }
    }
}

pub unsafe extern "C" fn counting_owner_callback(opaque: *mut c_void) {
    // SAFETY: the live-test owner state remains pinned in this stack frame
    // until native result and consumer retirement invokes this callback.
    let calls = unsafe { &*opaque.cast::<AtomicUsize>() };
    calls.fetch_add(1, Ordering::AcqRel);
}

pub fn table_test_bytes(bytes: &'static [u8]) -> CugeoGeometryCudfBytes {
    CugeoGeometryCudfBytes {
        data: bytes.as_ptr(),
        size: bytes.len() as u64,
    }
}

pub static TABLE_TEST_INPUT: &[u8] = b"input";
pub static TABLE_TEST_ROW_DOMAIN: &[u8] = b"rows";
pub static TABLE_TEST_VALUE_FIELD: &[u8] = b"value";
pub static TABLE_TEST_GEOMETRY_FIELD: &[u8] = b"geom";
pub fn table_test_digest(byte: u8) -> CugeoGeometryCudfDigest256 {
    CugeoGeometryCudfDigest256 { bytes: [byte; 32] }
}

pub fn table_test_cuda() -> CugeoGeometryCudfCudaAccess {
    CugeoGeometryCudfCudaAccess {
        device_ordinal: 0,
        producer_kind: CUGEO_GEOMETRY_CUDF_PRODUCER_READY,
        cuda_context: 1,
        producer_handle: 0,
        context_identity: CugeoGeometryCudfIdentity::new(20, 21),
        producer_identity: CugeoGeometryCudfIdentity::ZERO,
        ..CugeoGeometryCudfCudaAccess::new()
    }
}

pub fn table_test_validity() -> CugeoGeometryCudfValidityDesc {
    CugeoGeometryCudfValidityDesc {
        encoding: CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID,
        data: ptr::null(),
        byte_length: 0,
        bit_offset: 0,
        ..CugeoGeometryCudfValidityDesc::new()
    }
}

pub fn table_test_column() -> CugeoGeometryCudfColumnDesc {
    CugeoGeometryCudfColumnDesc {
        field_id: 1,
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: value_type_digest(&ValueType::int64(false)),
        nullable: 0,
        residency: CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST,
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        field_name: table_test_bytes(TABLE_TEST_VALUE_FIELD),
        row_count: 2,
        // Both validators check only this pointer/extent relationship.
        values: ptr::dangling::<c_void>(),
        values_bytes: 16,
        text_offsets: ptr::null(),
        text_offsets_bytes: 0,
        text_chars: ptr::null(),
        text_chars_bytes: 0,
        validity: table_test_validity(),
        column_version: CugeoGeometryCudfIdentity::new(10, 11),
        column_owner: CugeoGeometryCudfIdentity::new(12, 13),
        storage_owner: ptr::null_mut(),
        cuda: ptr::null(),
        ..CugeoGeometryCudfColumnDesc::new()
    }
}

pub fn table_test_desc(columns: &[CugeoGeometryCudfColumnDesc]) -> CugeoGeometryCudfTableDesc {
    CugeoGeometryCudfTableDesc {
        input_id: table_test_bytes(TABLE_TEST_INPUT),
        row_domain_name: table_test_bytes(TABLE_TEST_ROW_DOMAIN),
        row_count: 2,
        column_count: columns.len() as u64,
        columns: columns.as_ptr(),
        table_version: CugeoGeometryCudfIdentity::new(1, 2),
        table_owner: CugeoGeometryCudfIdentity::new(3, 4),
        row_domain_version: CugeoGeometryCudfIdentity::new(5, 6),
        row_domain_owner: CugeoGeometryCudfIdentity::new(7, 8),
        ..CugeoGeometryCudfTableDesc::new()
    }
}

pub fn owned_table_test_desc() -> CugeoGeometryCudfOwnedInputDesc {
    let domain = Arc::new(RowDomain::try_new("owned rows", 2).unwrap());
    let values = BoundColumn::try_new_host(
        domain.clone(),
        ValueType::int64(true),
        HostColumnValues::Int64(Arc::from([4_i64, 8_i64])),
        HostValidity::bytes(Arc::<[u8]>::from([1, 0])),
    )
    .unwrap();
    let table = BoundTable::try_new(
        InputId::try_new("owned input").unwrap(),
        domain,
        vec![(
            Field {
                id: FieldId(71),
                name: "owned value".into(),
                value_type: ValueType::int64(true),
            },
            values,
        )],
    )
    .unwrap();
    let input = BoundInput::try_new(table, vec![]).unwrap();
    CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&input).unwrap()
}

pub fn table_test_rust_status(result: Result<(), CAbiError>) -> i32 {
    result.map_or_else(
        |error| error.code() as i32,
        |()| CUGEO_GEOMETRY_CUDF_SUCCESS,
    )
}

pub fn assert_table_test_parity(
    case: &str,
    expected: i32,
    rust_status: i32,
    native_status: i32,
    diagnostic: &CugeoGeometryCudfDiagnostic,
) {
    assert_eq!(rust_status, expected, "{case}: unexpected Rust status");
    assert_eq!(native_status, expected, "{case}: unexpected native status");
    assert_eq!(diagnostic.status, expected, "{case}: diagnostic status");
    assert_eq!(
        diagnostic.reason, CUGEO_GEOMETRY_CUDF_REASON_NONE,
        "{case}: diagnostic reason"
    );
    assert_eq!(diagnostic.reserved, [0; 2], "{case}: diagnostic reserved");
    assert_eq!(
        diagnostic.message[CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES as usize - 1],
        0,
        "{case}: diagnostic termination"
    );
}

pub fn diagnostic() -> CugeoGeometryCudfDiagnostic {
    CugeoGeometryCudfDiagnostic {
        status: -1,
        reason: u32::MAX,
        message: [1; CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES as usize],
        reserved: [u64::MAX; 2],
        ..CugeoGeometryCudfDiagnostic::new()
    }
}

pub fn assert_current_resource_sentinel(telemetry: CugeoGeometryCudfTestCurrentResourceTelemetry) {
    assert_eq!(
        telemetry.struct_size,
        size_of::<CugeoGeometryCudfTestCurrentResourceTelemetry>() as u32
    );

    assert_eq!(
        telemetry.live_bytes,
        CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES
    );
    assert!(telemetry.peak_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
    assert!(telemetry.total_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
    assert_eq!(telemetry.live_allocations, 1);
    assert!(telemetry.peak_allocations >= 1);
    assert!(telemetry.total_allocations >= 1);
    assert_eq!(
        telemetry.sentinel_bytes,
        CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES
    );
}

#[cfg(feature = "cudf-request")]
pub fn assert_current_resource_sentinel_retired(
    telemetry: CugeoGeometryCudfTestCurrentResourceTelemetry,
) {
    assert_eq!(
        telemetry.struct_size,
        size_of::<CugeoGeometryCudfTestCurrentResourceTelemetry>() as u32
    );

    assert_eq!(telemetry.live_bytes, 0);
    assert!(telemetry.peak_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
    assert!(telemetry.total_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
    assert_eq!(telemetry.live_allocations, 0);
    assert!(telemetry.peak_allocations >= 1);
    assert!(telemetry.total_allocations >= 1);
    assert_eq!(
        telemetry.sentinel_bytes,
        CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES
    );
}

pub fn assert_context_telemetry_header(
    telemetry: &CugeoGeometryCudfTestContextMemoryTelemetry,
    composite_device_bytes: u64,
) {
    assert_eq!(
        telemetry.struct_size,
        size_of::<CugeoGeometryCudfTestContextMemoryTelemetry>() as u32
    );

    assert_eq!(telemetry.reserved, [0; 4]);
    assert_eq!(
        telemetry.admitted_device_bytes + telemetry.available_device_bytes,
        composite_device_bytes
    );
}

pub fn program_info(fill: u64) -> CugeoGeometryCudfProgramInfo {
    CugeoGeometryCudfProgramInfo {
        contract_digest: [fill as u8; 64],
        reserved0: fill as u32,
        operation_count: fill,
        reference_count: fill,
        program_identity: CugeoGeometryCudfIdentity::new(fill, fill),
        physical_program_seal: CugeoGeometryCudfDigest256 {
            bytes: [fill as u8; 32],
        },
        result_contract_digest: CugeoGeometryCudfDigest256 {
            bytes: [fill as u8; 32],
        },
        bound_backend_digest: CugeoGeometryCudfDigest256 {
            bytes: [fill as u8; 32],
        },
        normalized_record_digest: CugeoGeometryCudfDigest256 {
            bytes: [fill as u8; 32],
        },
        reserved: [fill; 4],
        ..CugeoGeometryCudfProgramInfo::new()
    }
}

pub fn read_source_contract_words(shape: u32, input: &[u8], row_domain: &[u8]) -> [u64; 4] {
    let mut hash = Sha256::new();
    hash.update(b"spatial-execution/read-source-contract\0");
    hash.update(u64::from(shape).to_le_bytes());
    hash.update((input.len() as u64).to_le_bytes());
    hash.update(input);
    hash.update((row_domain.len() as u64).to_le_bytes());
    hash.update(row_domain);
    let digest = hash.finalize();
    std::array::from_fn(|word| {
        u64::from_le_bytes(digest[word * 8..word * 8 + 8].try_into().unwrap())
    })
}

pub fn assert_failure_cleared(
    info: &CugeoGeometryCudfProgramInfo,
    diagnostic: &CugeoGeometryCudfDiagnostic,
    status: i32,
) {
    assert_eq!(
        info.struct_size,
        size_of::<CugeoGeometryCudfProgramInfo>() as u32
    );

    assert_eq!(info.contract_digest, [0; 64]);
    assert_eq!(info.reserved0, 0);
    assert_eq!(info.operation_count, 0);
    assert_eq!(info.reference_count, 0);
    assert_eq!(info.program_identity, CugeoGeometryCudfIdentity::ZERO);
    assert_eq!(info.physical_program_seal.bytes, [0; 32]);
    assert_eq!(info.result_contract_digest.bytes, [0; 32]);
    assert_eq!(info.bound_backend_digest.bytes, [0; 32]);
    assert_eq!(info.normalized_record_digest.bytes, [0; 32]);
    assert_eq!(info.reserved, [0; 4]);
    assert_eq!(diagnostic.status, status);
    assert_eq!(diagnostic.reason, CUGEO_GEOMETRY_CUDF_REASON_NONE);
    assert_eq!(diagnostic.reserved, [0; 2]);
    assert_eq!(
        diagnostic.message[CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES as usize - 1],
        0
    );
}

#[allow(clippy::too_many_arguments)]
pub fn rust_status(
    owned: &CugeoGeometryCudfOwnedProgramDesc,
    desc: &CugeoGeometryCudfProgramDesc,
    stages: &[CugeoGeometryCudfProgramStage],
    boundaries: &[CugeoGeometryCudfProgramBoundary],
    fields: &[CugeoGeometryCudfProgramField],
    operations: &[CugeoGeometryCudfProgramOperation],
    references: &[CugeoGeometryCudfProgramReference],
    semantics: &[CugeoGeometryCudfSemanticRecord],
) -> i32 {
    let field_names = owned.field_name_bytes();
    let operation_names = owned.operation_name_bytes();
    let operation_details = owned.operation_detail_bytes();
    let semantic_text0 = owned.semantic_text0_bytes();
    let semantic_text1 = owned.semantic_text1_bytes();
    validate_program_metadata(
        desc,
        CugeoGeometryCudfProgramMetadata {
            stages,
            stage_inputs: owned.stage_inputs(),
            boundaries,
            fields,
            field_names: &field_names,
            operations,
            references,
            semantic_names: &operation_names,
            semantic_details: &operation_details,
            semantics,
            semantic_text0: &semantic_text0,
            semantic_text1: &semantic_text1,
            demands: owned.demands(),
        },
    )
    .map_or_else(|error| error.code() as i32, |_| CUGEO_GEOMETRY_CUDF_SUCCESS)
}

#[allow(clippy::too_many_arguments)]
pub fn rust_status_with_semantic_text(
    owned: &CugeoGeometryCudfOwnedProgramDesc,
    desc: &CugeoGeometryCudfProgramDesc,
    operations: &[CugeoGeometryCudfProgramOperation],
    semantics: &[CugeoGeometryCudfSemanticRecord],
    semantic_text0: &[&[u8]],
    semantic_text1: &[&[u8]],
) -> i32 {
    let field_names = owned.field_name_bytes();
    let operation_names = owned.operation_name_bytes();
    let operation_details = owned.operation_detail_bytes();
    validate_program_metadata(
        desc,
        CugeoGeometryCudfProgramMetadata {
            stages: owned.stages(),
            stage_inputs: owned.stage_inputs(),
            boundaries: owned.boundaries(),
            fields: owned.fields(),
            field_names: &field_names,
            operations,
            references: owned.references(),
            semantic_names: &operation_names,
            semantic_details: &operation_details,
            semantics,
            semantic_text0,
            semantic_text1,
            demands: owned.demands(),
        },
    )
    .map_or_else(|error| error.code() as i32, |_| CUGEO_GEOMETRY_CUDF_SUCCESS)
}

pub fn assert_status_parity(
    case: &str,
    native: &NativeApi,
    owned: &CugeoGeometryCudfOwnedProgramDesc,
    desc: &CugeoGeometryCudfProgramDesc,
    stages: &[CugeoGeometryCudfProgramStage],
    operations: &[CugeoGeometryCudfProgramOperation],
    semantics: &[CugeoGeometryCudfSemanticRecord],
) {
    let rust = rust_status(
        owned,
        desc,
        stages,
        owned.boundaries(),
        owned.fields(),
        operations,
        owned.references(),
        semantics,
    );
    assert_ne!(
        rust, CUGEO_GEOMETRY_CUDF_SUCCESS,
        "{case}: mutation must be rejected by Rust"
    );
    let mut info = program_info(0xa5);
    let mut diag = diagnostic();
    let native_status = native.compile(desc, &desc.required_backend_digest, &mut info, &mut diag);
    assert!(
        native_status == rust,
        "{case}: Rust/native rejection status diverged (Rust={rust}, native={native_status})"
    );
    assert_failure_cleared(&info, &diag, native_status);
}

#[allow(clippy::too_many_arguments)]
pub fn assert_record_status_parity(
    case: &str,
    native: &NativeApi,
    owned: &CugeoGeometryCudfOwnedProgramDesc,
    desc: &CugeoGeometryCudfProgramDesc,
    stages: &[CugeoGeometryCudfProgramStage],
    boundaries: &[CugeoGeometryCudfProgramBoundary],
    fields: &[CugeoGeometryCudfProgramField],
    operations: &[CugeoGeometryCudfProgramOperation],
    references: &[CugeoGeometryCudfProgramReference],
    semantics: &[CugeoGeometryCudfSemanticRecord],
) {
    let rust = rust_status(
        owned, desc, stages, boundaries, fields, operations, references, semantics,
    );
    assert_ne!(
        rust, CUGEO_GEOMETRY_CUDF_SUCCESS,
        "{case}: mutation must be rejected by Rust"
    );
    let mut info = program_info(0xa5);
    let mut diag = diagnostic();
    let native_status = native.compile(desc, &desc.required_backend_digest, &mut info, &mut diag);
    assert_eq!(
        native_status, rust,
        "{case}: Rust/native rejection status diverged (Rust={rust}, native={native_status})"
    );
    assert_failure_cleared(&info, &diag, native_status);
}

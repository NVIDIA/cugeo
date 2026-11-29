// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::ABI_VERSION;
use std::ffi::{c_char, c_void};
use std::ptr;

const SUCCESS: u32 = 0;
const INVALID_ARGUMENT: u32 = 1;
const BUFFER_ERROR: u32 = 3;
const COMPOSITE_COORDINATE_FAILURE: u8 = 19;

#[repr(C)]
struct CError {
    abi_size: u32,
    code: u32,
    message: [c_char; 512],
}

impl CError {
    fn new() -> Self {
        Self {
            abi_size: std::mem::size_of::<Self>() as u32,
            code: 0,
            message: [0; 512],
        }
    }

    fn message(&self) -> String {
        String::from_utf8(
            self.message
                .iter()
                .map(|value| value.to_ne_bytes()[0])
                .take_while(|value| *value != 0)
                .collect(),
        )
        .unwrap()
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CRaster {
    abi_size: u32,
    dtype: u32,
    data: *mut c_void,
    extent_bytes: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride_bytes: usize,
    pixel_stride_bytes: usize,
    band_stride_bytes: usize,
}

impl Default for CRaster {
    fn default() -> Self {
        Self {
            abi_size: 0,
            dtype: 0,
            data: ptr::null_mut(),
            extent_bytes: 0,
            width: 0,
            height: 0,
            bands: 0,
            row_stride_bytes: 0,
            pixel_stride_bytes: 0,
            band_stride_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone)]
struct CReducerOptions {
    abi_size: u32,
    flags: u32,
    kind: u32,
    bands: u32,
    dtype: u32,
    key_dtype: u32,
    accumulation_precision: u32,
    output_precision: u32,
    variance_mode: u32,
    key_direction: u32,
    tie_time: u32,
    tie_ordinal: u32,
    qa_direction: u32,
    score_direction: u32,
    metric_direction: u32,
    has_target_timestamp: u32,
    quantile: f64,
    target_timestamp: i64,
    fill: f64,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone)]
struct CCompositeOptions {
    abi_size: u32,
    flags: u32,
    output_width: usize,
    output_height: usize,
    output_bands: usize,
    output_dtype: u32,
    candidate_dtype: u32,
    candidate_bands: usize,
    output_transform: [f64; 6],
    has_output_epsg: u32,
    output_epsg: u32,
    scene_order: u32,
    duplicate_scenes: u32,
    upstream_failures: u32,
    products: u32,
    has_max_workspace_bytes: u32,
    max_workspace_bytes: usize,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CTile {
    abi_size: u32,
    flags: u32,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    reserved: [u64; 4],
}

#[repr(C)]
struct CCandidate {
    abi_size: u32,
    flags: u32,
    values: CRaster,
    validity: *const u8,
    validity_bytes: usize,
    status: *const u8,
    status_bytes: usize,
    key: *const f64,
    key_bytes: usize,
    qa_class: *const u32,
    qa_class_bytes: usize,
    score: *const f64,
    score_bytes: usize,
    metric: *const f64,
    metric_bytes: usize,
    scene_id: u64,
    timestamp: i64,
    scene_ordinal: u64,
    reserved: [u64; 4],
}

#[repr(C)]
struct COutput {
    abi_size: u32,
    flags: u32,
    destination: CRaster,
    validity: *mut u8,
    validity_bytes: usize,
    status: *mut u8,
    status_bytes: usize,
    count: *mut u64,
    count_bytes: usize,
    scene_id: *mut u64,
    scene_id_bytes: usize,
    timestamp: *mut i64,
    timestamp_bytes: usize,
    scene_ordinal: *mut u64,
    scene_ordinal_bytes: usize,
    selected_key: *mut f64,
    selected_key_bytes: usize,
    uncertainty: CRaster,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CComputeReceiptV2 {
    abi_size: u32,
    flags: u32,
    schema_version: u32,
    backend: u32,
    phase: u32,
    cuda_backend_built: u32,
    source_present: u32,
    destination_present: u32,
    completion_observed: u32,
    semantic_conversion_bytes_exact: u32,
    memory_scope: u32,
    library_allocation_count_exact: u32,
    library_allocated_bytes_exact: u32,
    active_memory_high_water_exact: u32,
    source_layout: u32,
    source_route: u32,
    destination_layout: u32,
    destination_route: u32,
    candidate_dtype: u32,
    output_dtype: u32,
    bands: u64,
    passes: u64,
    source_element_bytes: u64,
    source_row_stride_bytes: u64,
    source_pixel_stride_bytes: u64,
    source_band_stride_bytes: u64,
    source_logical_bytes: u64,
    source_addressed_bytes: u64,
    destination_element_bytes: u64,
    destination_row_stride_bytes: u64,
    destination_pixel_stride_bytes: u64,
    destination_band_stride_bytes: u64,
    destination_logical_bytes: u64,
    destination_addressed_bytes: u64,
    f64_source_submissions: u64,
    single_band_submissions: u64,
    bip_submissions: u64,
    bsq_submissions: u64,
    bil_submissions: u64,
    general_submissions: u64,
    layout_conversion_bytes: u64,
    copy_bytes: u64,
    native_to_f64_input_bytes: u64,
    native_to_f64_output_bytes: u64,
    accumulator_to_native_input_bytes: u64,
    accumulator_to_native_output_bytes: u64,
    host_to_device_transfer_bytes: u64,
    device_to_host_transfer_bytes: u64,
    device_to_device_copy_bytes: u64,
    caller_state_bytes: u64,
    caller_state_extent_bytes: u64,
    caller_scratch_bytes: u64,
    caller_scratch_extent_bytes: u64,
    library_allocation_count: u64,
    library_allocated_bytes: u64,
    active_memory_high_water_bytes: u64,
    cuda_event_count: u64,
    enqueue_time_ns: u64,
    completion_time_ns: u64,
    reserved: [u64; 8],
}

impl CComputeReceiptV2 {
    fn new() -> Self {
        // SAFETY: this C record contains only integer fields and zero is a
        // valid initialized input value for every field.
        let mut value: Self = unsafe { std::mem::zeroed() };
        value.abi_size = std::mem::size_of::<Self>() as u32;
        value
    }
}

#[repr(C)]
struct CReducer {
    _private: [u8; 0],
}
#[repr(C)]
struct CPlan {
    _private: [u8; 0],
}
#[repr(C)]
struct CSession {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn cugeo_raster_reducer_create(
        options: *const CReducerOptions,
        output: *mut *mut CReducer,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_reducer_release(reducer: *mut CReducer);
    fn cugeo_raster_composite_plan_create(
        options: *const CCompositeOptions,
        reducer: *const CReducer,
        output: *mut *mut CPlan,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_composite_plan_release(plan: *mut CPlan);
    fn cugeo_raster_composite_plan_receipt_v2(
        plan: *const CPlan,
        buffer: *mut c_char,
        capacity: usize,
        required: *mut usize,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_composite_plan_compute_receipt_v2(
        plan: *const CPlan,
        receipt: *mut CComputeReceiptV2,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_composite_plan_state_bytes(
        plan: *const CPlan,
        tile: *const CTile,
        bytes: *mut usize,
        alignment: *mut usize,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_composite_host_begin(
        plan: *const CPlan,
        tile: *const CTile,
        workspace: *mut c_void,
        workspace_bytes: usize,
        output: *mut *mut CSession,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_composite_host_accumulate(
        session: *mut CSession,
        candidate: *const CCandidate,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_composite_host_next_pass(session: *mut CSession, error: *mut CError) -> u32;
    fn cugeo_raster_composite_host_finalize(
        session: *mut CSession,
        output: *const COutput,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_composite_host_receipt(
        session: *const CSession,
        buffer: *mut c_char,
        capacity: usize,
        required: *mut usize,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_composite_host_receipt_v2(
        session: *const CSession,
        buffer: *mut c_char,
        capacity: usize,
        required: *mut usize,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_composite_host_compute_receipt_v2(
        session: *const CSession,
        receipt: *mut CComputeReceiptV2,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_composite_host_session_release(session: *mut CSession);
}

fn reducer_options(kind: u32, bands: u32) -> CReducerOptions {
    CReducerOptions {
        abi_size: std::mem::size_of::<CReducerOptions>() as u32,
        flags: 0,
        kind,
        bands,
        dtype: 2,
        key_dtype: 2,
        accumulation_precision: 1,
        output_precision: 1,
        variance_mode: 1,
        key_direction: 1,
        tie_time: 1,
        tie_ordinal: 1,
        qa_direction: 1,
        score_direction: 2,
        metric_direction: 1,
        has_target_timestamp: 0,
        quantile: 0.5,
        target_timestamp: 0,
        fill: 99.0,
        reserved: [0; 4],
    }
}

fn plan_options(width: usize, bands: usize, products: u32) -> CCompositeOptions {
    CCompositeOptions {
        abi_size: std::mem::size_of::<CCompositeOptions>() as u32,
        flags: 0,
        output_width: width,
        output_height: 1,
        output_bands: bands,
        output_dtype: 2,
        candidate_dtype: 2,
        candidate_bands: bands,
        output_transform: [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        has_output_epsg: 0,
        output_epsg: 0,
        scene_order: 2,
        duplicate_scenes: 2,
        upstream_failures: 2,
        products,
        has_max_workspace_bytes: 0,
        max_workspace_bytes: 0,
        reserved: [0; 4],
    }
}

fn tile(width: usize) -> CTile {
    CTile {
        abi_size: std::mem::size_of::<CTile>() as u32,
        flags: 0,
        x: 0,
        y: 0,
        width,
        height: 1,
        reserved: [0; 4],
    }
}

unsafe fn create_reducer(options: &CReducerOptions) -> *mut CReducer {
    let mut output = ptr::null_mut();
    let mut error = CError::new();
    let code = cugeo_raster_reducer_create(options, &mut output, &mut error);
    assert_eq!(code, SUCCESS, "{}", error.message());
    output
}

unsafe fn create_plan(reducer: *const CReducer, options: &CCompositeOptions) -> *mut CPlan {
    let mut output = ptr::null_mut();
    let mut error = CError::new();
    let code = cugeo_raster_composite_plan_create(options, reducer, &mut output, &mut error);
    assert_eq!(code, SUCCESS, "{}", error.message());
    output
}

unsafe fn begin(plan: *const CPlan, tile: &CTile) -> (*mut CSession, Vec<u64>) {
    let mut bytes = 0;
    let mut alignment = 0;
    let mut error = CError::new();
    assert_eq!(
        cugeo_raster_composite_plan_state_bytes(plan, tile, &mut bytes, &mut alignment, &mut error),
        SUCCESS,
        "{}",
        error.message()
    );
    assert_eq!(alignment, 8);
    let mut workspace = vec![0xabab_abab_abab_ababu64; bytes.div_ceil(8)];
    let mut session = ptr::null_mut();
    assert_eq!(
        cugeo_raster_composite_host_begin(
            plan,
            tile,
            workspace.as_mut_ptr().cast(),
            workspace.len() * 8,
            &mut session,
            &mut error,
        ),
        SUCCESS,
        "{}",
        error.message()
    );
    (session, workspace)
}

fn raster_u16(values: &mut [u16], width: usize, bands: usize) -> CRaster {
    CRaster {
        abi_size: std::mem::size_of::<CRaster>() as u32,
        dtype: 2,
        data: values.as_mut_ptr().cast(),
        extent_bytes: values.len() * 2,
        width,
        height: 1,
        bands,
        row_stride_bytes: width * bands * 2,
        pixel_stride_bytes: bands * 2,
        band_stride_bytes: 2,
    }
}

fn candidate(values: &mut [u16], width: usize, scene_id: u64, ordinal: u64) -> CCandidate {
    CCandidate {
        abi_size: std::mem::size_of::<CCandidate>() as u32,
        flags: 0,
        values: raster_u16(values, width, values.len() / width),
        validity: ptr::null(),
        validity_bytes: 0,
        status: ptr::null(),
        status_bytes: 0,
        key: ptr::null(),
        key_bytes: 0,
        qa_class: ptr::null(),
        qa_class_bytes: 0,
        score: ptr::null(),
        score_bytes: 0,
        metric: ptr::null(),
        metric_bytes: 0,
        scene_id,
        timestamp: ordinal as i64,
        scene_ordinal: ordinal,
        reserved: [0; 4],
    }
}

fn output(
    values: &mut [u16],
    width: usize,
    validity: &mut [u8],
    status: &mut [u8],
    count: &mut [u64],
) -> COutput {
    COutput {
        abi_size: std::mem::size_of::<COutput>() as u32,
        flags: 0,
        destination: raster_u16(values, width, values.len() / width),
        validity: validity.as_mut_ptr(),
        validity_bytes: validity.len(),
        status: status.as_mut_ptr(),
        status_bytes: status.len(),
        count: count.as_mut_ptr(),
        count_bytes: std::mem::size_of_val(count),
        scene_id: ptr::null_mut(),
        scene_id_bytes: 0,
        timestamp: ptr::null_mut(),
        timestamp_bytes: 0,
        scene_ordinal: ptr::null_mut(),
        scene_ordinal_bytes: 0,
        selected_key: ptr::null_mut(),
        selected_key_bytes: 0,
        uncertainty: CRaster::default(),
        reserved: [0; 4],
    }
}

unsafe fn receipt(session: *const CSession) -> String {
    let mut error = CError::new();
    let mut required = 0;
    assert_eq!(
        cugeo_raster_composite_host_receipt(session, ptr::null_mut(), 0, &mut required, &mut error,),
        SUCCESS
    );
    let mut value = vec![0u8; required];
    assert_eq!(
        cugeo_raster_composite_host_receipt(
            session,
            value.as_mut_ptr().cast(),
            value.len(),
            &mut required,
            &mut error,
        ),
        SUCCESS
    );
    String::from_utf8(value[..value.len() - 1].to_vec()).unwrap()
}

unsafe fn receipt_v2(session: *const CSession) -> String {
    let mut error = CError::new();
    let mut required = 0;
    assert_eq!(
        cugeo_raster_composite_host_receipt_v2(
            session,
            ptr::null_mut(),
            0,
            &mut required,
            &mut error,
        ),
        SUCCESS
    );
    let mut value = vec![0u8; required];
    assert_eq!(
        cugeo_raster_composite_host_receipt_v2(
            session,
            value.as_mut_ptr().cast(),
            value.len(),
            &mut required,
            &mut error,
        ),
        SUCCESS
    );
    String::from_utf8(value[..value.len() - 1].to_vec()).unwrap()
}

unsafe fn plan_receipt_v2(plan: *const CPlan) -> String {
    let mut error = CError::new();
    let mut required = 0;
    assert_eq!(
        cugeo_raster_composite_plan_receipt_v2(plan, ptr::null_mut(), 0, &mut required, &mut error,),
        SUCCESS
    );
    let mut value = vec![0u8; required];
    assert_eq!(
        cugeo_raster_composite_plan_receipt_v2(
            plan,
            value.as_mut_ptr().cast(),
            value.len(),
            &mut required,
            &mut error,
        ),
        SUCCESS
    );
    String::from_utf8(value[..value.len() - 1].to_vec()).unwrap()
}

#[test]
fn v1_descriptor_sizes_and_reducer_family_construction_are_frozen() {
    assert_eq!(ABI_VERSION, 8);
    assert_eq!(std::mem::size_of::<CReducerOptions>(), 120);
    assert_eq!(std::mem::size_of::<CCompositeOptions>(), 168);
    assert_eq!(std::mem::size_of::<CTile>(), 72);
    assert_eq!(std::mem::size_of::<CCandidate>(), 232);
    assert_eq!(std::mem::size_of::<COutput>(), 296);
    assert_eq!(std::mem::size_of::<CComputeReceiptV2>(), 456);
    assert_eq!(std::mem::offset_of!(CComputeReceiptV2, bands), 80);
    assert_eq!(
        std::mem::offset_of!(CComputeReceiptV2, layout_conversion_bytes),
        240
    );
    assert_eq!(std::mem::offset_of!(CComputeReceiptV2, reserved), 392);

    unsafe {
        for kind in 1..=16 {
            let reducer = create_reducer(&reducer_options(kind, 1));
            cugeo_raster_reducer_release(reducer);
        }
        let mut bad = reducer_options(1, 1);
        let mut handle = 1usize as *mut CReducer;
        let mut error = CError::new();
        bad.abi_size -= 1;
        assert_eq!(
            cugeo_raster_reducer_create(&bad, &mut handle, &mut error),
            INVALID_ARGUMENT
        );
        assert!(handle.is_null());
        bad = reducer_options(1, 1);
        bad.flags = 1;
        assert_eq!(
            cugeo_raster_reducer_create(&bad, &mut handle, &mut error),
            INVALID_ARGUMENT
        );
        bad = reducer_options(1, 1);
        bad.reserved[2] = 1;
        assert_eq!(
            cugeo_raster_reducer_create(&bad, &mut handle, &mut error),
            INVALID_ARGUMENT
        );
        assert_eq!(
            cugeo_raster_reducer_create(ptr::null(), &mut handle, &mut error),
            INVALID_ARGUMENT
        );
        assert!(handle.is_null());
    }
}

#[test]
fn state_query_and_begin_reject_bad_schema_tile_extent_and_alignment_without_writes() {
    unsafe {
        let reducer = create_reducer(&reducer_options(1, 1));
        let plan = create_plan(reducer, &plan_options(2, 1, 0));
        let plan_receipt = plan_receipt_v2(plan);
        assert!(plan_receipt.contains("\"schema_version\":2"));
        assert!(plan_receipt.contains("\"route_source\":\"validated-runtime-strides\""));
        assert!(plan_receipt.contains("\"hidden_layout_conversion\":false"));
        let mut typed_plan_receipt = CComputeReceiptV2::new();
        assert_eq!(
            cugeo_raster_composite_plan_compute_receipt_v2(
                plan,
                &mut typed_plan_receipt,
                &mut CError::new(),
            ),
            SUCCESS
        );
        assert_eq!(typed_plan_receipt.schema_version, 2);
        assert_eq!(typed_plan_receipt.backend, 0);
        assert_eq!(typed_plan_receipt.phase, 1);
        assert_eq!(typed_plan_receipt.candidate_dtype, 2);
        assert_eq!(typed_plan_receipt.output_dtype, 2);
        assert_eq!(typed_plan_receipt.bands, 1);
        assert_eq!(typed_plan_receipt.passes, 1);
        assert_eq!(typed_plan_receipt.source_present, 0);
        assert_eq!(typed_plan_receipt.destination_present, 0);
        assert_eq!(typed_plan_receipt.layout_conversion_bytes, 0);

        let mut invalid_receipt = CComputeReceiptV2::new();
        invalid_receipt.flags = 1;
        invalid_receipt.candidate_dtype = 99;
        let unchanged = invalid_receipt;
        assert_eq!(
            cugeo_raster_composite_plan_compute_receipt_v2(
                plan,
                &mut invalid_receipt,
                &mut CError::new(),
            ),
            INVALID_ARGUMENT
        );
        assert_eq!(invalid_receipt, unchanged);
        let mut bytes = 123;
        let mut alignment = 123;
        let mut error = CError::new();
        let mut bad_tile = tile(2);
        bad_tile.flags = 1;
        assert_eq!(
            cugeo_raster_composite_plan_state_bytes(
                plan,
                &bad_tile,
                &mut bytes,
                &mut alignment,
                &mut error,
            ),
            INVALID_ARGUMENT
        );
        assert_eq!((bytes, alignment), (0, 0));

        let good_tile = tile(2);
        assert_eq!(
            cugeo_raster_composite_plan_state_bytes(
                plan,
                &good_tile,
                &mut bytes,
                &mut alignment,
                &mut error,
            ),
            SUCCESS
        );
        let mut storage = vec![0xaau8; bytes + alignment];
        let before = storage.clone();
        let mut session = 1usize as *mut CSession;
        assert_eq!(
            cugeo_raster_composite_host_begin(
                plan,
                &good_tile,
                storage.as_mut_ptr().cast(),
                bytes - 1,
                &mut session,
                &mut error,
            ),
            BUFFER_ERROR
        );
        assert!(session.is_null());
        assert_eq!(storage, before);
        assert_eq!(
            cugeo_raster_composite_host_begin(
                plan,
                &good_tile,
                storage.as_mut_ptr().add(1).cast(),
                bytes,
                &mut session,
                &mut error,
            ),
            BUFFER_ERROR
        );
        assert_eq!(storage, before);
        let mut aligned = vec![0xabab_abab_abab_ababu64; bytes.div_ceil(8)];
        let aligned_before = aligned.clone();
        session = 1usize as *mut CSession;
        assert_eq!(
            cugeo_raster_composite_host_begin(
                plan,
                &good_tile,
                aligned.as_mut_ptr().cast(),
                usize::MAX,
                &mut session,
                &mut error,
            ),
            BUFFER_ERROR
        );
        assert!(session.is_null());
        assert_eq!(aligned, aligned_before);

        let mut mismatch = plan_options(2, 2, 0);
        let mut bad_plan = ptr::null_mut();
        assert_eq!(
            cugeo_raster_composite_plan_create(&mismatch, reducer, &mut bad_plan, &mut error),
            INVALID_ARGUMENT
        );
        assert!(bad_plan.is_null());
        mismatch = plan_options(2, 1, 0);
        mismatch.reserved[0] = 1;
        assert_eq!(
            cugeo_raster_composite_plan_create(&mismatch, reducer, &mut bad_plan, &mut error),
            INVALID_ARGUMENT
        );
        cugeo_raster_composite_plan_release(plan);
        cugeo_raster_reducer_release(reducer);
    }
}

#[test]
fn strided_streaming_output_and_validation_failure_are_transactional() {
    unsafe {
        let reducer = create_reducer(&reducer_options(1, 1));
        let plan = create_plan(reducer, &plan_options(2, 1, 0));
        let c_tile = tile(2);
        let (session, mut workspace) = begin(plan, &c_tile);
        let mut short_candidate = CCandidate {
            abi_size: std::mem::size_of::<CCandidate>() as u32,
            flags: 0,
            values: CRaster {
                abi_size: std::mem::size_of::<CRaster>() as u32,
                dtype: 2,
                data: workspace.as_mut_ptr().cast(),
                extent_bytes: 3,
                width: 2,
                height: 1,
                bands: 1,
                row_stride_bytes: 4,
                pixel_stride_bytes: 2,
                band_stride_bytes: 2,
            },
            validity: ptr::null(),
            validity_bytes: 0,
            status: ptr::null(),
            status_bytes: 0,
            key: ptr::null(),
            key_bytes: 0,
            qa_class: ptr::null(),
            qa_class_bytes: 0,
            score: ptr::null(),
            score_bytes: 0,
            metric: ptr::null(),
            metric_bytes: 0,
            scene_id: 1,
            timestamp: 0,
            scene_ordinal: 0,
            reserved: [0; 4],
        };
        assert_eq!(
            cugeo_raster_composite_host_accumulate(session, &short_candidate, &mut CError::new()),
            BUFFER_ERROR
        );
        short_candidate.values.data = ptr::null_mut();
        let mut invalid_status_values = [8u8; 2];
        let mut bad_status_candidate_values = [1u16, 2];
        let mut bad_status = candidate(&mut bad_status_candidate_values, 2, 2, 0);
        bad_status.status = invalid_status_values.as_mut_ptr();
        bad_status.status_bytes = invalid_status_values.len();
        assert_eq!(
            cugeo_raster_composite_host_accumulate(session, &bad_status, &mut CError::new()),
            INVALID_ARGUMENT
        );
        assert!(receipt(session).contains("\"candidate_submissions\":0"));
        let mut padded = [7u16, 777, 9];
        let mut input = candidate(&mut padded, 2, 10, 0);
        input.values.extent_bytes = 6;
        input.values.row_stride_bytes = 8;
        input.values.pixel_stride_bytes = 4;
        assert_eq!(
            cugeo_raster_composite_host_accumulate(session, &input, &mut CError::new()),
            SUCCESS
        );
        assert!(receipt(session).contains("\"candidate_submissions\":1"));

        let mut invalid = candidate(&mut padded, 2, 20, 1);
        invalid.values.extent_bytes = 3;
        assert_eq!(
            cugeo_raster_composite_host_accumulate(session, &invalid, &mut CError::new()),
            BUFFER_ERROR
        );
        assert!(receipt(session).contains("\"candidate_submissions\":1"));
        invalid = candidate(&mut padded, 2, 10, 1);
        assert_eq!(
            cugeo_raster_composite_host_accumulate(session, &invalid, &mut CError::new()),
            INVALID_ARGUMENT
        );
        assert!(receipt(session).contains("\"candidate_submissions\":1"));

        let mut destination = [0xaau16, 0xbbbb, 0xcccc];
        let mut shared = [0xddu8; 2];
        let mut unused_status = [0u8; 2];
        let mut count = [55u64; 2];
        let mut bad_output = output(
            &mut destination,
            2,
            &mut shared[..1],
            &mut unused_status,
            &mut count,
        );
        bad_output.status_bytes = 1;
        bad_output.destination.extent_bytes = 6;
        bad_output.destination.row_stride_bytes = 8;
        bad_output.destination.pixel_stride_bytes = 4;
        bad_output.flags = 1;
        assert_eq!(
            cugeo_raster_composite_host_finalize(session, &bad_output, &mut CError::new()),
            INVALID_ARGUMENT
        );
        bad_output.flags = 0;
        assert_eq!(
            cugeo_raster_composite_host_finalize(session, &bad_output, &mut CError::new()),
            BUFFER_ERROR
        );
        assert_eq!(destination, [0xaa, 0xbbbb, 0xcccc]);
        assert_eq!(shared, [0xdd; 2]);
        assert_eq!(count, [55; 2]);

        let mut validity = [0xfcu8];
        let mut status = [99u8; 2];
        let mut good_output = output(&mut destination, 2, &mut validity, &mut status, &mut count);
        good_output.destination.extent_bytes = 6;
        good_output.destination.row_stride_bytes = 8;
        good_output.destination.pixel_stride_bytes = 4;
        assert_eq!(
            cugeo_raster_composite_host_finalize(session, &good_output, &mut CError::new()),
            SUCCESS
        );
        assert_eq!(destination, [7, 0xbbbb, 9]);
        assert_eq!(validity, [0xff]);
        assert_eq!(status, [0, 0]);
        assert_eq!(count, [1, 1]);
        let dispatch = receipt_v2(session);
        assert!(dispatch.contains("\"schema_version\":2"));
        assert!(dispatch.contains("\"layout\":\"general-strided\""));
        assert!(dispatch.contains("\"route\":\"host-general-strided-generic\""));
        assert!(dispatch.contains("\"layout_conversion_bytes\":0"));
        assert!(dispatch.contains("\"copy_bytes\":0"));
        assert!(dispatch.contains("\"completion_observed\":true"));
        let mut typed_dispatch = CComputeReceiptV2::new();
        assert_eq!(
            cugeo_raster_composite_host_compute_receipt_v2(
                session,
                &mut typed_dispatch,
                &mut CError::new(),
            ),
            SUCCESS
        );
        assert_eq!(typed_dispatch.schema_version, 2);
        assert_eq!(typed_dispatch.backend, 1);
        assert_eq!(typed_dispatch.phase, 2);
        assert_eq!(typed_dispatch.source_present, 1);
        assert_eq!(typed_dispatch.destination_present, 1);
        assert_eq!(typed_dispatch.source_layout, 8);
        assert_eq!(typed_dispatch.source_route, 5);
        assert_eq!(typed_dispatch.destination_layout, 8);
        assert_eq!(typed_dispatch.destination_route, 5);
        assert_eq!(typed_dispatch.layout_conversion_bytes, 0);
        assert_eq!(typed_dispatch.copy_bytes, 0);
        assert_eq!(typed_dispatch.completion_observed, 1);
        assert_eq!(
            cugeo_raster_composite_host_accumulate(session, &input, &mut CError::new()),
            INVALID_ARGUMENT
        );

        cugeo_raster_composite_host_session_release(session);
        cugeo_raster_composite_plan_release(plan);
        cugeo_raster_reducer_release(reducer);
    }
}

#[test]
fn retained_upstream_status_uses_the_disjoint_composite_namespace() {
    unsafe {
        let reducer = create_reducer(&reducer_options(1, 1));
        let plan = create_plan(reducer, &plan_options(1, 1, 0));
        let (session, _workspace) = begin(plan, &tile(1));
        let mut values = [5_u16];
        let mut upstream = [4_u8];
        let mut input = candidate(&mut values, 1, 10, 0);
        input.status = upstream.as_mut_ptr();
        input.status_bytes = upstream.len();
        assert_eq!(
            cugeo_raster_composite_host_accumulate(session, &input, &mut CError::new()),
            SUCCESS
        );

        let mut destination = [77_u16];
        let mut validity = [0xfc_u8];
        let mut status = [99_u8];
        let mut count = [99_u64];
        let output = output(&mut destination, 1, &mut validity, &mut status, &mut count);
        assert_eq!(
            cugeo_raster_composite_host_finalize(session, &output, &mut CError::new()),
            SUCCESS
        );
        assert_eq!(destination, [99]);
        assert_eq!(validity, [0xfc]);
        assert_eq!(status, [COMPOSITE_COORDINATE_FAILURE]);
        assert_eq!(count, [0]);
        let receipt = receipt(session);
        assert!(receipt.contains("\"coordinate_failure\":1"));
        assert!(receipt.contains("\"output_no_observations\":1"));
        assert!(receipt.contains("\"output_numerical_failures\":0"));

        cugeo_raster_composite_host_session_release(session);
        cugeo_raster_composite_plan_release(plan);
        cugeo_raster_reducer_release(reducer);
    }
}

#[test]
fn multipass_replay_mismatch_does_not_advance_the_session() {
    unsafe {
        let reducer = create_reducer(&reducer_options(15, 1));
        let plan = create_plan(reducer, &plan_options(1, 1, 0));
        let (session, _workspace) = begin(plan, &tile(1));
        let mut first_value = [2u16];
        let mut second_value = [8u16];
        let first = candidate(&mut first_value, 1, 10, 0);
        let second = candidate(&mut second_value, 1, 20, 1);
        assert_eq!(
            cugeo_raster_composite_host_accumulate(session, &first, &mut CError::new()),
            SUCCESS
        );
        assert_eq!(
            cugeo_raster_composite_host_accumulate(session, &second, &mut CError::new()),
            SUCCESS
        );
        assert_eq!(
            cugeo_raster_composite_host_next_pass(session, &mut CError::new()),
            SUCCESS
        );
        assert_eq!(
            cugeo_raster_composite_host_accumulate(session, &second, &mut CError::new()),
            INVALID_ARGUMENT
        );
        assert_eq!(
            cugeo_raster_composite_host_accumulate(session, &first, &mut CError::new()),
            SUCCESS
        );
        assert_eq!(
            cugeo_raster_composite_host_accumulate(session, &second, &mut CError::new()),
            SUCCESS
        );
        let mut destination = [0u16];
        let mut validity = [0u8];
        let mut status = [9u8];
        let mut count = [0u64];
        let output = output(&mut destination, 1, &mut validity, &mut status, &mut count);
        assert_eq!(
            cugeo_raster_composite_host_finalize(session, &output, &mut CError::new()),
            SUCCESS
        );
        assert_eq!(destination, [2]);
        cugeo_raster_composite_host_session_release(session);
        cugeo_raster_composite_plan_release(plan);
        cugeo_raster_reducer_release(reducer);
    }
}

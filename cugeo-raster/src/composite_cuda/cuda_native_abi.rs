// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReplayToken {
    provenance: Provenance,
    signature: CandidateSignature,
    digest: [u64; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CandidateSignature {
    value_row_stride: usize,
    value_pixel_stride: usize,
    value_band_stride: usize,
    has_validity: bool,
    has_status: bool,
    has_key: bool,
    key_row_stride: usize,
    key_pixel_stride: usize,
    has_qa_class: bool,
    qa_row_stride: usize,
    qa_pixel_stride: usize,
    has_score: bool,
    score_row_stride: usize,
    score_pixel_stride: usize,
    has_metric: bool,
    metric_row_stride: usize,
    metric_pixel_stride: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CudaState {
    selected_values: *mut c_void,
    selected_pixel_stride_bytes: usize,
    selected_band_stride_bytes: usize,
    validity: *mut u8,
    selected: *mut u8,
    numerical_failure: *mut u8,
    status: *mut u8,
    retained_upstream_status: *mut u8,
    count: *mut u32,
    selected_ordinal: *mut u64,
    selected_scene_id: *mut u64,
    selected_timestamp: *mut i64,
    best_key: *mut f64,
    integer_sum: *mut u64,
    sum: *mut f64,
    mean: *mut f64,
    m2: *mut f64,
    best_distance: *mut f64,
    selected_qa_class: *mut u32,
    selected_score: *mut f64,
    selected_metric: *mut f64,
    radix_counters: *mut u32,
    radix_prefix: *mut u32,
    radix_rank: *mut u32,
    radix_zero_witness: *mut u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NativeCandidate {
    values: *const c_void,
    validity: *const u8,
    status: *const u8,
    key: *const f64,
    qa_class: *const u32,
    score: *const f64,
    metric: *const f64,
    value_row_stride_bytes: usize,
    value_pixel_stride_bytes: usize,
    value_band_stride_bytes: usize,
    key_row_stride_bytes: usize,
    key_pixel_stride_bytes: usize,
    qa_row_stride_bytes: usize,
    qa_pixel_stride_bytes: usize,
    score_row_stride_bytes: usize,
    score_pixel_stride_bytes: usize,
    metric_row_stride_bytes: usize,
    metric_pixel_stride_bytes: usize,
    ordinal: u64,
    scene_id: u64,
    timestamp: i64,
}

#[repr(C)]
struct InitializeParams {
    state: CudaState,
    width: usize,
    height: usize,
    bands: usize,
    dtype: u32,
    reserved: u32,
}

#[repr(C)]
struct StatusValidationParams {
    status: *const u8,
    pixels: usize,
    error: *mut u32,
}

#[repr(C)]
struct AccumulateParams {
    state: CudaState,
    candidate: NativeCandidate,
    width: usize,
    height: usize,
    bands: usize,
    dtype: u32,
    reducer: u32,
    time_tie: u32,
    ordinal_tie: u32,
    qa_direction: u32,
    score_direction: u32,
    metric_direction: u32,
    has_target_timestamp: u32,
    dispatch: u32,
    target_timestamp: i64,
    validation_error: *const u32,
}

#[repr(C)]
struct RadixParams {
    state: CudaState,
    candidate: NativeCandidate,
    width: usize,
    height: usize,
    dtype: u32,
    shift: u32,
    first_pass: u32,
    reserved: u32,
    quantile: f64,
    validation_error: *const u32,
}

#[repr(C)]
struct MedoidParams {
    state: CudaState,
    candidate: NativeCandidate,
    width: usize,
    height: usize,
    bands: usize,
    dtype: u32,
    time_tie: u32,
    ordinal_tie: u32,
    dispatch: u32,
    validation_error: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NativeOutput {
    values: *mut c_void,
    value_row_stride_bytes: usize,
    value_pixel_stride_bytes: usize,
    value_band_stride_bytes: usize,
    validity: *mut u8,
    status: *mut u8,
    count: *mut u64,
    selected_ordinal: *mut u64,
    selected_scene_id: *mut u64,
    selected_timestamp: *mut i64,
    quality: *mut f64,
    uncertainty: *mut f64,
}

#[repr(C)]
struct FinalizeParams {
    state: CudaState,
    output: NativeOutput,
    width: usize,
    height: usize,
    bands: usize,
    dtype: u32,
    output_dtype: u32,
    result: u32,
    dispatch: u32,
    fill: f64,
}

#[cfg(target_pointer_width = "64")]
const _: [(); 200] = [(); std::mem::size_of::<CudaState>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 168] = [(); std::mem::size_of::<NativeCandidate>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 232] = [(); std::mem::size_of::<InitializeParams>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 24] = [(); std::mem::size_of::<StatusValidationParams>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 448] = [(); std::mem::size_of::<AccumulateParams>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 416] = [(); std::mem::size_of::<RadixParams>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 416] = [(); std::mem::size_of::<MedoidParams>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 96] = [(); std::mem::size_of::<NativeOutput>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 344] = [(); std::mem::size_of::<FinalizeParams>()];

macro_rules! assert_offset_64 {
    ($type:ty, $field:ident, $offset:expr) => {
        #[cfg(target_pointer_width = "64")]
        const _: [(); $offset] = [(); std::mem::offset_of!($type, $field)];
    };
}

assert_offset_64!(CudaState, selected_values, 0);
assert_offset_64!(CudaState, selected_pixel_stride_bytes, 8);
assert_offset_64!(CudaState, selected_band_stride_bytes, 16);
assert_offset_64!(CudaState, validity, 24);
assert_offset_64!(CudaState, selected, 32);
assert_offset_64!(CudaState, numerical_failure, 40);
assert_offset_64!(CudaState, status, 48);
assert_offset_64!(CudaState, retained_upstream_status, 56);
assert_offset_64!(CudaState, count, 64);
assert_offset_64!(CudaState, selected_ordinal, 72);
assert_offset_64!(CudaState, selected_scene_id, 80);
assert_offset_64!(CudaState, selected_timestamp, 88);
assert_offset_64!(CudaState, best_key, 96);
assert_offset_64!(CudaState, integer_sum, 104);
assert_offset_64!(CudaState, sum, 112);
assert_offset_64!(CudaState, mean, 120);
assert_offset_64!(CudaState, m2, 128);
assert_offset_64!(CudaState, best_distance, 136);
assert_offset_64!(CudaState, selected_qa_class, 144);
assert_offset_64!(CudaState, selected_score, 152);
assert_offset_64!(CudaState, selected_metric, 160);
assert_offset_64!(CudaState, radix_counters, 168);
assert_offset_64!(CudaState, radix_prefix, 176);
assert_offset_64!(CudaState, radix_rank, 184);
assert_offset_64!(CudaState, radix_zero_witness, 192);

assert_offset_64!(NativeCandidate, values, 0);
assert_offset_64!(NativeCandidate, validity, 8);
assert_offset_64!(NativeCandidate, status, 16);
assert_offset_64!(NativeCandidate, key, 24);
assert_offset_64!(NativeCandidate, qa_class, 32);
assert_offset_64!(NativeCandidate, score, 40);
assert_offset_64!(NativeCandidate, metric, 48);
assert_offset_64!(NativeCandidate, value_row_stride_bytes, 56);
assert_offset_64!(NativeCandidate, value_pixel_stride_bytes, 64);
assert_offset_64!(NativeCandidate, value_band_stride_bytes, 72);
assert_offset_64!(NativeCandidate, key_row_stride_bytes, 80);
assert_offset_64!(NativeCandidate, key_pixel_stride_bytes, 88);
assert_offset_64!(NativeCandidate, qa_row_stride_bytes, 96);
assert_offset_64!(NativeCandidate, qa_pixel_stride_bytes, 104);
assert_offset_64!(NativeCandidate, score_row_stride_bytes, 112);
assert_offset_64!(NativeCandidate, score_pixel_stride_bytes, 120);
assert_offset_64!(NativeCandidate, metric_row_stride_bytes, 128);
assert_offset_64!(NativeCandidate, metric_pixel_stride_bytes, 136);
assert_offset_64!(NativeCandidate, ordinal, 144);
assert_offset_64!(NativeCandidate, scene_id, 152);
assert_offset_64!(NativeCandidate, timestamp, 160);

assert_offset_64!(InitializeParams, width, 200);
assert_offset_64!(InitializeParams, dtype, 224);
assert_offset_64!(StatusValidationParams, status, 0);
assert_offset_64!(StatusValidationParams, pixels, 8);
assert_offset_64!(StatusValidationParams, error, 16);
assert_offset_64!(AccumulateParams, candidate, 200);
assert_offset_64!(AccumulateParams, width, 368);
assert_offset_64!(AccumulateParams, dtype, 392);
assert_offset_64!(AccumulateParams, qa_direction, 408);
assert_offset_64!(AccumulateParams, has_target_timestamp, 420);
assert_offset_64!(AccumulateParams, dispatch, 424);
assert_offset_64!(AccumulateParams, target_timestamp, 432);
assert_offset_64!(AccumulateParams, validation_error, 440);
assert_offset_64!(RadixParams, candidate, 200);
assert_offset_64!(RadixParams, width, 368);
assert_offset_64!(RadixParams, dtype, 384);
assert_offset_64!(RadixParams, quantile, 400);
assert_offset_64!(RadixParams, validation_error, 408);
assert_offset_64!(MedoidParams, candidate, 200);
assert_offset_64!(MedoidParams, width, 368);
assert_offset_64!(MedoidParams, dtype, 392);
assert_offset_64!(MedoidParams, dispatch, 404);
assert_offset_64!(MedoidParams, validation_error, 408);

assert_offset_64!(NativeOutput, values, 0);
assert_offset_64!(NativeOutput, validity, 32);
assert_offset_64!(NativeOutput, count, 48);
assert_offset_64!(NativeOutput, selected_ordinal, 56);
assert_offset_64!(NativeOutput, selected_scene_id, 64);
assert_offset_64!(NativeOutput, selected_timestamp, 72);
assert_offset_64!(NativeOutput, quality, 80);
assert_offset_64!(NativeOutput, uncertainty, 88);
assert_offset_64!(FinalizeParams, output, 200);
assert_offset_64!(FinalizeParams, width, 296);
assert_offset_64!(FinalizeParams, dtype, 320);
assert_offset_64!(FinalizeParams, output_dtype, 324);
assert_offset_64!(FinalizeParams, result, 328);
assert_offset_64!(FinalizeParams, dispatch, 332);
assert_offset_64!(FinalizeParams, fill, 336);

extern "C" {
    fn cugeo_raster_composite_cuda_initialize(
        params: *const InitializeParams,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_composite_cuda_validate_status(
        params: *const StatusValidationParams,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_composite_cuda_accumulate(
        params: *const AccumulateParams,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_composite_cuda_radix_histogram(
        params: *const RadixParams,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_composite_cuda_radix_select(params: *const RadixParams, stream: usize)
        -> c_int;
    fn cugeo_raster_composite_cuda_begin_medoid_selection(
        params: *const InitializeParams,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_composite_cuda_medoid_accumulate(
        params: *const MedoidParams,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_composite_cuda_finalize(params: *const FinalizeParams, stream: usize) -> c_int;

    fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: c_uint) -> c_int;
    fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> c_int;
    #[cfg(test)]
    fn cudaEventSynchronize(event: *mut c_void) -> c_int;
    #[cfg(test)]
    fn cudaEventElapsedTime(milliseconds: *mut f32, start: *mut c_void, stop: *mut c_void)
        -> c_int;
    fn cudaEventDestroy(event: *mut c_void) -> c_int;
    fn cudaMemsetAsync(
        destination: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn cudaMemcpyAsync(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
        kind: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

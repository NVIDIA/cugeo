// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_RASTER_COMPOSITE_CUDA_H
#define CUGEO_RASTER_COMPOSITE_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Internal CUDA ABI shared with the Rust ownership/validation layer.  These
 * values intentionally match cugeo_raster_dtype. */
enum cugeo_raster_composite_cuda_dtype {
  CUGEO_RASTER_COMPOSITE_CUDA_UINT8 = 1,
  CUGEO_RASTER_COMPOSITE_CUDA_UINT16 = 2,
  CUGEO_RASTER_COMPOSITE_CUDA_FLOAT32 = 3,
  /* Output-only; aligned candidate imagery remains a v1 raster dtype. */
  CUGEO_RASTER_COMPOSITE_CUDA_FLOAT64 = 4
};

enum cugeo_raster_composite_cuda_reducer {
  CUGEO_RASTER_COMPOSITE_CUDA_FIRST = 1,
  CUGEO_RASTER_COMPOSITE_CUDA_LAST = 2,
  CUGEO_RASTER_COMPOSITE_CUDA_MIN = 3,
  CUGEO_RASTER_COMPOSITE_CUDA_MAX = 4,
  CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MIN = 5,
  CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MAX = 6,
  CUGEO_RASTER_COMPOSITE_CUDA_MOMENTS = 7,
  CUGEO_RASTER_COMPOSITE_CUDA_BEST_PIXEL = 8,
  CUGEO_RASTER_COMPOSITE_CUDA_GAP_FILL = 9
};

enum cugeo_raster_composite_cuda_time_tie {
  CUGEO_RASTER_COMPOSITE_CUDA_TIME_IGNORED = 0,
  CUGEO_RASTER_COMPOSITE_CUDA_TIME_EARLIEST = 1,
  CUGEO_RASTER_COMPOSITE_CUDA_TIME_LATEST = 2
};

enum cugeo_raster_composite_cuda_ordinal_tie {
  CUGEO_RASTER_COMPOSITE_CUDA_ORDINAL_LOWER = 0,
  CUGEO_RASTER_COMPOSITE_CUDA_ORDINAL_HIGHER = 1
};

enum cugeo_raster_composite_cuda_direction {
  CUGEO_RASTER_COMPOSITE_CUDA_MINIMIZE = 0,
  CUGEO_RASTER_COMPOSITE_CUDA_MAXIMIZE = 1
};

enum cugeo_raster_composite_cuda_result {
  CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SELECTED = 1,
  CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SUM = 2,
  CUGEO_RASTER_COMPOSITE_CUDA_RESULT_MEAN = 3,
  CUGEO_RASTER_COMPOSITE_CUDA_RESULT_VARIANCE = 4,
  CUGEO_RASTER_COMPOSITE_CUDA_RESULT_STDDEV = 5,
  CUGEO_RASTER_COMPOSITE_CUDA_RESULT_RADIX = 6,
  CUGEO_RASTER_COMPOSITE_CUDA_RESULT_COUNT = 7,
  CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SAMPLE_VARIANCE = 8,
  CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SAMPLE_STDDEV = 9
};

/* Internal memory-access route. Rust derives BIP only from a fully validated
 * memory::Layout; it is never copied from a public caller descriptor. The
 * generic route is the contract oracle for every other layout. */
enum cugeo_raster_composite_cuda_dispatch {
  CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC = 0,
  CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP = 1
};

/* Input-only status encoding.  These values match Rust CandidateStatus and
 * must never be written directly to a finalized composite status output. */
enum cugeo_raster_composite_cuda_candidate_status {
  CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_VALID = 0,
  CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_MASKED = 1,
  CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_OUTSIDE_SOURCE = 2,
  CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_SOURCE_NODATA = 3,
  CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_COORDINATE_FAILURE = 4,
  CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_TERRAIN_FAILURE = 5,
  CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_SENSOR_FAILURE = 6,
  CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_SOURCE_FAILURE = 7
};

/* Final output encoding.  Upstream reasons occupy a disjoint range so an
 * upstream CandidateStatus value can never alias a reducer failure. */
enum cugeo_raster_composite_cuda_output_status {
  CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_VALID = 0,
  CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_NO_OBSERVATIONS = 1,
  CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_NUMERICAL_FAILURE = 2,
  CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_MASKED = 16,
  CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_OUTSIDE_SOURCE = 17,
  CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_SOURCE_NODATA = 18,
  CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_COORDINATE_FAILURE = 19,
  CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_TERRAIN_FAILURE = 20,
  CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_SENSOR_FAILURE = 21,
  CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_SOURCE_FAILURE = 22
};

#define CUGEO_RASTER_COMPOSITE_CUDA_NO_SCENE_ID UINT64_MAX
#define CUGEO_RASTER_COMPOSITE_CUDA_NO_SCENE_ORDINAL UINT64_MAX
#define CUGEO_RASTER_COMPOSITE_CUDA_NO_TIMESTAMP INT64_MIN

/* selected_values uses the declared byte strides.  validity, selected, and
 * numerical_failure use one byte per pixel.  All double band arrays use packed
 * [pixel][band] indexing.  All remaining arrays use packed pixel indexing;
 * radix_counters contains 16 uint32_t counters per pixel.  Every allocation is
 * caller-owned and must remain live until stream completion.  Pointers unused
 * by a reducer may be null. */
typedef struct CugeoRasterCompositeCudaState {
  void *selected_values;
  size_t selected_pixel_stride_bytes;
  size_t selected_band_stride_bytes;
  uint8_t *validity;
  uint8_t *selected;
  uint8_t *numerical_failure;
  uint8_t *status;
  uint8_t *retained_upstream_status;
  uint32_t *count;
  uint64_t *selected_ordinal;
  uint64_t *selected_scene_id;
  int64_t *selected_timestamp;
  double *best_key;
  uint64_t *integer_sum;
  double *sum;
  double *mean;
  double *m2;
  double *best_distance;
  uint32_t *selected_qa_class;
  double *selected_score;
  double *selected_metric;
  uint32_t *radix_counters;
  uint32_t *radix_prefix;
  uint32_t *radix_rank;
  uint8_t *radix_zero_witness;
} CugeoRasterCompositeCudaState;

/* Candidate imagery accepts arbitrary positive row/pixel/band byte strides.
 * validity is an optional LSB-first bitmap and status is an optional packed
 * cugeo_raster_composite_cuda_candidate_status byte raster.  key, when required
 * by argbest, is a float64 scalar raster with arbitrary positive row/pixel
 * byte strides. */
typedef struct CugeoRasterCompositeCudaCandidate {
  const void *values;
  const uint8_t *validity;
  const uint8_t *status;
  const double *key;
  const uint32_t *qa_class;
  const double *score;
  const double *metric;
  size_t value_row_stride_bytes;
  size_t value_pixel_stride_bytes;
  size_t value_band_stride_bytes;
  size_t key_row_stride_bytes;
  size_t key_pixel_stride_bytes;
  size_t qa_row_stride_bytes;
  size_t qa_pixel_stride_bytes;
  size_t score_row_stride_bytes;
  size_t score_pixel_stride_bytes;
  size_t metric_row_stride_bytes;
  size_t metric_pixel_stride_bytes;
  uint64_t ordinal;
  uint64_t scene_id;
  int64_t timestamp;
} CugeoRasterCompositeCudaCandidate;

typedef struct CugeoRasterCompositeCudaInitializeParams {
  CugeoRasterCompositeCudaState state;
  size_t width;
  size_t height;
  size_t bands;
  uint32_t dtype;
  uint32_t reserved;
} CugeoRasterCompositeCudaInitializeParams;

/* Latches one when any status byte is outside the frozen CandidateStatus
 * range [0, 7].  error must point to one caller-owned uint32_t initialized to
 * zero on the same stream before validation.  The word remains caller-owned
 * until the session is drained. */
typedef struct CugeoRasterCompositeCudaStatusValidationParams {
  const uint8_t *status;
  size_t pixels;
  uint32_t *error;
} CugeoRasterCompositeCudaStatusValidationParams;

typedef struct CugeoRasterCompositeCudaAccumulateParams {
  CugeoRasterCompositeCudaState state;
  CugeoRasterCompositeCudaCandidate candidate;
  size_t width;
  size_t height;
  size_t bands;
  uint32_t dtype;
  uint32_t reducer;
  uint32_t time_tie;
  uint32_t ordinal_tie;
  uint32_t qa_direction;
  uint32_t score_direction;
  uint32_t metric_direction;
  uint32_t has_target_timestamp;
  uint32_t dispatch;
  int64_t target_timestamp;
  const uint32_t *validation_error;
} CugeoRasterCompositeCudaAccumulateParams;

/* Radix selection consumes candidate.key when present, otherwise
 * candidate.values band zero, as its scalar key.  The
 * shift is the low bit of the current high-to-low four-bit digit.  first_pass
 * is nonzero only for the most-significant digit replay and makes histogram
 * accumulation populate count.  Selection uses the exact lower rank
 * floor(quantile * (count - 1)); quantile must be finite and in [0, 1].
 * Float32 keys use the standard monotonic bit transform, reject non-finite
 * values, and canonicalize both signed zeros to +0. */
typedef struct CugeoRasterCompositeCudaRadixParams {
  CugeoRasterCompositeCudaState state;
  CugeoRasterCompositeCudaCandidate candidate;
  size_t width;
  size_t height;
  uint32_t dtype;
  uint32_t shift;
  uint32_t first_pass;
  uint32_t reserved;
  double quantile;
  const uint32_t *validation_error;
} CugeoRasterCompositeCudaRadixParams;

/* Medoid selection is the second pass.  state.mean/count come from the moments
 * pass.  cugeo_raster_composite_cuda_begin_medoid_selection resets only selection
 * and provenance state, retaining mean/count and numerical failures. */
typedef struct CugeoRasterCompositeCudaMedoidParams {
  CugeoRasterCompositeCudaState state;
  CugeoRasterCompositeCudaCandidate candidate;
  size_t width;
  size_t height;
  size_t bands;
  uint32_t dtype;
  uint32_t time_tie;
  uint32_t ordinal_tie;
  uint32_t dispatch;
  const uint32_t *validation_error;
} CugeoRasterCompositeCudaMedoidParams;

/* Output imagery accepts arbitrary positive strides.  validity is an optional
 * LSB-first bitmap; inactive high bits in its final byte are preserved.
 * status/count/provenance/quality are optional packed pixel arrays.
 * uncertainty is an optional packed [pixel][band] float64 array. */
typedef struct CugeoRasterCompositeCudaOutput {
  void *values;
  size_t value_row_stride_bytes;
  size_t value_pixel_stride_bytes;
  size_t value_band_stride_bytes;
  uint8_t *validity;
  uint8_t *status;
  uint64_t *count;
  uint64_t *selected_ordinal;
  uint64_t *selected_scene_id;
  int64_t *selected_timestamp;
  double *quality;
  double *uncertainty;
} CugeoRasterCompositeCudaOutput;

typedef struct CugeoRasterCompositeCudaFinalizeParams {
  CugeoRasterCompositeCudaState state;
  CugeoRasterCompositeCudaOutput output;
  size_t width;
  size_t height;
  size_t bands;
  uint32_t dtype;
  uint32_t output_dtype;
  uint32_t result;
  uint32_t dispatch;
  double fill;
} CugeoRasterCompositeCudaFinalizeParams;

/* All functions enqueue only on stream and return a cudaError_t value as int.
 * They do not allocate, synchronize, create events, or assume default-stream
 * ordering.  The Rust caller validates complete allocation extents, positive
 * strides, pass order, and current CUDA context before launch. Non-overlap is
 * a caller precondition without runtime alias validation. */
int cugeo_raster_composite_cuda_initialize(
    const CugeoRasterCompositeCudaInitializeParams *params, uintptr_t stream);
int cugeo_raster_composite_cuda_validate_status(
    const CugeoRasterCompositeCudaStatusValidationParams *params,
    uintptr_t stream);
int cugeo_raster_composite_cuda_accumulate(
    const CugeoRasterCompositeCudaAccumulateParams *params, uintptr_t stream);
int cugeo_raster_composite_cuda_radix_histogram(
    const CugeoRasterCompositeCudaRadixParams *params, uintptr_t stream);
int cugeo_raster_composite_cuda_radix_select(
    const CugeoRasterCompositeCudaRadixParams *params, uintptr_t stream);
int cugeo_raster_composite_cuda_begin_medoid_selection(
    const CugeoRasterCompositeCudaInitializeParams *params, uintptr_t stream);
int cugeo_raster_composite_cuda_medoid_accumulate(
    const CugeoRasterCompositeCudaMedoidParams *params, uintptr_t stream);
int cugeo_raster_composite_cuda_finalize(
    const CugeoRasterCompositeCudaFinalizeParams *params, uintptr_t stream);

#ifdef __cplusplus
}
#endif

#endif

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Typed CUDA frame graph for exact registered cross-datum compositions.

#include "cugeo/proj/frame.h"
#include "cugeo/proj/helmert.h"
#include "../common/abi_validation.cuh"
#include "../common/execution_release.hpp"
#include "../common/native_status.cuh"
#include "../common/runtime.cuh"
#include "../resources/device_memory.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <climits>
#include <cstdio>
#include <cstring>
#include <new>

extern "C" int cugeo_proj_cuda_enqueue(
    const cugeo_proj_transform_io *, const cugeo_proj_cuda_plan *, uintptr_t,
    uintptr_t, void *, int *, int, int, char *, size_t);
extern "C" int cugeo_proj_cuda_merge_statuses(
    const uint8_t *, size_t, uint8_t *, size_t, size_t, uintptr_t, uintptr_t,
    char *, size_t);
extern "C" int cugeo_proj_cuda_preload(const cugeo_proj_cuda_plan *, uintptr_t,
                                      const cugeo_proj_device_resource *,
                                      char *, size_t);
extern "C" cugeo_proj_error_code cugeo_proj_helmert_plan_from_profile_v1_impl(
    const cugeo_proj_helmert_profile_options_v1 *, cugeo_proj_helmert_plan_v1 *,
    cugeo_proj_error *);
extern "C" cugeo_proj_error_code cugeo_proj_helmert_enqueue_v1_impl(
    const cugeo_proj_helmert_plan_v1 *, const cugeo_proj_helmert_io_v1 *, uintptr_t,
    uintptr_t, cugeo_proj_error *);
extern "C" cugeo_proj_error_code cugeo_proj_helmert_preload_v1_impl(
    const cugeo_proj_helmert_plan_v1 *, uintptr_t, cugeo_proj_error *);

struct cugeo_proj_frame_plan {
  cugeo_proj_cuda_plan source_inverse;
  cugeo_proj_helmert_plan_v1 datum;
  cugeo_proj_cuda_plan target_forward;
  uint32_t direction;
};

struct cugeo_proj_frame_prepared {
  cugeo_proj_frame_plan plan;
  uintptr_t context;
  cugeo_proj_device_resource *resource;
};

struct cugeo_proj_frame_workspace {
  uintptr_t context;
  const cugeo_proj_frame_prepared *prepared;
  cugeo_proj_device_resource *resource;
  void *scratch;
  size_t scratch_bytes;
  size_t maximum_rows;
  cudaEvent_t event;
  std::atomic<bool> busy;
  bool captured;
  cudaStream_t stream;
};

namespace {

using cugeo_proj_abi::bitmap_ok;
using cugeo_proj_abi::bitmap_span;
using cugeo_proj_abi::buffer_ok;
using cugeo_proj_abi::buffer_span;
using cugeo_proj_abi::ByteSpan;
using cugeo_proj_abi::may_overlap;
using cugeo_proj_abi::pointer_in_context;
using cugeo_proj_abi::same_layout;
using cugeo_proj_abi::spans_overlap;
using cugeo_proj_abi::status_ok;
using cugeo_proj_abi::status_span;

constexpr const char *kExplain = R"json({
  "schema":"cugeo.proj.frame-plan.v1",
  "source_crs":"EPSG:2932 promoted to three-dimensional ellipsoidal height",
  "target_crs":"EPSG:32639 promoted to three-dimensional ellipsoidal height",
  "dimensions":3,
  "always_xy":true,
  "selected_operation":"Inverse of Qatar National Grid + QND95 to WGS 84 (1) + UTM zone 39N",
  "selected_operation_stages":[
    {"kind":"inverse-projection","operation":"EPSG:19919","method":"EPSG:9807"},
    {"kind":"geodetic-frame-transform","operation":"DERIVED_FROM(EPSG):1840","method":"EPSG:9606","convention":"position-vector"},
    {"kind":"forward-projection","operation":"EPSG:16039","method":"EPSG:9807"}
  ],
  "cuda_artifacts":["cuda-c-tmerc-general-fp64-v1","cuda-c-helmert-fp64-v1","cuda-c-poder-engsager6-v2"],
  "fallback":"forbidden"
})json";
constexpr const char *kInverseExplain = R"json({
  "schema":"cugeo.proj.frame-plan.v1",
  "source_crs":"EPSG:32639 promoted to three-dimensional ellipsoidal height",
  "target_crs":"EPSG:2932 promoted to three-dimensional ellipsoidal height",
  "dimensions":3,
  "always_xy":true,
  "selected_operation":"Inverse of UTM zone 39N + inverse QND95 to WGS 84 (1) + Qatar National Grid",
  "selected_operation_stages":[
    {"kind":"inverse-projection","operation":"EPSG:16039","method":"EPSG:9807"},
    {"kind":"inverse-geodetic-frame-transform","operation":"DERIVED_FROM(EPSG):1840","method":"EPSG:9606","convention":"position-vector"},
    {"kind":"forward-projection","operation":"EPSG:19919","method":"EPSG:9807"}
  ],
  "cuda_artifacts":["cuda-c-poder-engsager6-v2","cuda-c-helmert-fp64-v1","cuda-c-tmerc-general-fp64-v1"],
  "fallback":"forbidden"
})json";

struct Scratch {
  size_t lon_a, lat_a, lon_b, lat_b, height_b;
  size_t status_a, status_b, validity_a, validity_b, bytes;
};

bool add_size(size_t a, size_t b, size_t *out) {
  if (b > SIZE_MAX - a) return false;
  *out = a + b;
  return true;
}

bool mul_size(size_t a, size_t b, size_t *out) {
  if (a != 0 && b > SIZE_MAX / a) return false;
  *out = a * b;
  return true;
}

bool scratch_layout(size_t n, Scratch *s) {
  size_t d = 0;
  if (!mul_size(n, sizeof(double), &d)) return false;
  s->lon_a = 0;
  if (!add_size(s->lon_a, d, &s->lat_a) ||
      !add_size(s->lat_a, d, &s->lon_b) ||
      !add_size(s->lon_b, d, &s->lat_b) ||
      !add_size(s->lat_b, d, &s->height_b) ||
      !add_size(s->height_b, d, &s->status_a) ||
      !add_size(s->status_a, n, &s->status_b) ||
      !add_size(s->status_b, n, &s->validity_a) ||
      !cugeo_proj_bitmap_word_round(s->validity_a, &s->validity_a)) return false;
  size_t bitmap = 0;
  if (!cugeo_proj_bitmap_word_round(n / 8 + (n % 8 != 0), &bitmap)) return false;
  if (!add_size(s->validity_a, bitmap, &s->validity_b) ||
      !add_size(s->validity_b, bitmap, &s->bytes)) return false;
  return true;
}

cugeo_proj_error_code set_error(cugeo_proj_error *error, cugeo_proj_error_code code,
                             const char *message) {
  if (error != nullptr && error->abi_size == sizeof(cugeo_proj_error)) {
    error->code = code;
    std::snprintf(error->message, sizeof(error->message), "%s", message);
  }
  return code;
}

void clear_error(cugeo_proj_error *error) {
  if (error != nullptr && error->abi_size == sizeof(cugeo_proj_error)) {
    error->code = 0;
    error->message[0] = '\0';
  }
}

bool error_abi(cugeo_proj_error *error) {
  return error == nullptr || error->abi_size == sizeof(cugeo_proj_error);
}

bool overlap_ok(const cugeo_proj_transform_io_3d &io, size_t n) {
  const cugeo_proj_buffer *inputs[] = {&io.x, &io.y, &io.z};
  const cugeo_proj_buffer *outputs[] = {&io.out_x, &io.out_y, &io.out_z};
  bool any_exact = false;
  bool all_exact = true;
  for (size_t i = 0; i < 3; ++i) {
    const bool exact = same_layout(*inputs[i], *outputs[i]);
    any_exact |= exact;
    all_exact &= exact;
    for (size_t j = 0; j < 3; ++j) {
      if (may_overlap(*inputs[i], *outputs[j], n) && !(i == j && exact))
        return false;
      if (i < j && may_overlap(*outputs[i], *outputs[j], n)) return false;
    }
  }
  if (any_exact != all_exact) return false;

  const ByteSpan status = status_span(io.status, n);
  const ByteSpan causes = io.failure_causes == nullptr
                              ? ByteSpan{0, 0, false}
                              : status_span(*io.failure_causes, n);
  const ByteSpan input_validity = bitmap_span(io.input_validity, n);
  const ByteSpan output_validity = bitmap_span(io.output_validity, n);
  for (size_t i = 0; i < 3; ++i) {
    const ByteSpan input = buffer_span(*inputs[i], n);
    const ByteSpan output = buffer_span(*outputs[i], n);
    if (spans_overlap(status, input) || spans_overlap(status, output) ||
        spans_overlap(causes, input) || spans_overlap(causes, output) ||
        spans_overlap(input_validity, input) ||
        spans_overlap(input_validity, output) ||
        spans_overlap(output_validity, input) ||
        spans_overlap(output_validity, output))
      return false;
  }
  if (spans_overlap(status, input_validity) ||
      spans_overlap(status, output_validity) ||
      spans_overlap(causes, status) || spans_overlap(causes, input_validity) ||
      spans_overlap(causes, output_validity))
    return false;
  if (spans_overlap(input_validity, output_validity) &&
      (io.input_validity == nullptr || io.output_validity == nullptr ||
       io.input_validity->data != io.output_validity->data ||
       io.input_validity->bit_offset != io.output_validity->bit_offset))
    return false;
  return true;
}

bool context_ok(const cugeo_proj_transform_io_3d &io, uintptr_t expected_value,
                uintptr_t stream_value, size_t n) {
  CUcontext expected = reinterpret_cast<CUcontext>(expected_value);
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected)
    return false;
  if (stream_value != 0) {
    CUcontext stream_context = nullptr;
    if (cuStreamGetCtx(reinterpret_cast<CUstream>(stream_value),
                       &stream_context) != CUDA_SUCCESS ||
        stream_context != expected)
      return false;
  }
  if (n == 0) return true;
  const void *pointers[] = {
      io.x.data, io.y.data, io.z.data, io.out_x.data, io.out_y.data,
      io.out_z.data, io.status.data,
      io.failure_causes == nullptr ? nullptr : io.failure_causes->data,
      io.input_validity == nullptr ? nullptr : io.input_validity->data,
      io.output_validity == nullptr ? nullptr : io.output_validity->data};
  for (const void *pointer : pointers)
    if (!pointer_in_context(pointer, expected)) return false;
  return true;
}

cugeo_proj_buffer scratch_buffer(uint8_t *base, size_t bytes, size_t offset,
                              size_t n) {
  return {sizeof(cugeo_proj_buffer), 0, base, bytes, offset, sizeof(double), n};
}

cugeo_proj_status_buffer scratch_status(uint8_t *base, size_t bytes,
                                     size_t offset, size_t n) {
  return {sizeof(cugeo_proj_status_buffer), 0, base, bytes, offset, 1, n};
}

cugeo_proj_bitmap scratch_bitmap(uint8_t *base, size_t bytes, size_t offset,
                              size_t n) {
  return {sizeof(cugeo_proj_bitmap), 0, base, bytes, offset * 8, n};
}

void initialize_qatar_tmerc(cugeo_proj_cuda_plan *p, uint32_t direction) {
  *p = {};
  p->argument_layout_version = CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION;
  p->method = CUGEO_PROJ_CUDA_UTM;
  p->direction = direction;
  p->variant = CUGEO_PROJ_CUDA_VARIANT_UTM_GENERAL_TMERC;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_SEMI_MAJOR_METRES] = 6378388.0;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FLATTENING] = 1.0 / 297.0;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_SCALE_FACTOR] = 0.99999;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_CENTRAL_MERIDIAN_RADIANS] = 51.2166666666667 * 0.017453292519943295769;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_LATITUDE_ORIGIN_RADIANS] = 24.45 * 0.017453292519943295769;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FALSE_EASTING_METRES] = 200000.0;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FALSE_NORTHING_METRES] = 300000.0;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_X_UNIT_TO_METRE] = 1.0;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_Y_UNIT_TO_METRE] = 1.0;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_LONGITUDE_MIN_DEGREES] = 50.69;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_LONGITUDE_MAX_DEGREES] = 51.68;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_LATITUDE_MIN_DEGREES] = 24.55;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_LATITUDE_MAX_DEGREES] = 26.20;
  if (direction == 1) {
    // This forward Qatar projection is used only as the final stage of the
    // registered inverse frame graph. EPSG:1840's first-order inverse matrix
    // is not an algebraic inverse of its forward matrix: across the exact
    // registered source perimeter the recovered QND95 coordinates are at most
    // 1.513e-9 degree east and 2.505e-9 degree north of the source coordinate.
    // Admit that measured, independently PROJ-confirmed forward-image closure
    // envelope without widening the standalone operation or any other stage.
    p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_LONGITUDE_MAX_DEGREES] = 51.680000002;
    p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_LATITUDE_MAX_DEGREES] = 26.200000003;
  }
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_INVERSE_X_MIN] = 146638.75328730507;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_INVERSE_X_MAX] = 246944.28939662225;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_INVERSE_Y_MIN] = 311076.6402514785;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_INVERSE_Y_MAX] = 493969.6531147308;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_NORMALIZED_MERIDIAN_QUADRANT] = 0.9983072248838709;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_NORMALIZED_ORIGIN_NORTHING] = -0.4241103559034028;
  const double cgb[6] = {0.0033707758815902512, 6.627690920152908e-06,
      1.7871696831232535e-08, 5.4796623996254316e-11,
      1.801702278741215e-13, 6.211790719499761e-16};
  const double cbg[6] = {-0.0033707790724775625, 4.734447728941409e-06,
      -8.299123982275526e-09, 1.5845763361398123e-11,
      -3.169611562697531e-14, 6.553428501458226e-17};
  const double utg[6] = {-0.0008412763388164485, -5.9561935747686124e-08,
      -1.6948457397299184e-10, -2.2017362739572135e-13,
      -3.8689447135421084e-16, -7.435132398192251e-19};
  const double gtu[6] = {0.0008412759910035644, 7.673066923431762e-07,
      1.2129199580323861e-09, 2.4705730411739047e-12,
      5.833718033368124e-15, 1.5294581065473354e-17};
  std::memcpy(p->parameters + CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_GAUSSIAN_TO_GEODETIC_0, cgb, sizeof(cgb));
  std::memcpy(p->parameters + CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_GEODETIC_TO_GAUSSIAN_0, cbg, sizeof(cbg));
  std::memcpy(p->parameters + CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_ELLIPSOIDAL_TO_SPHERICAL_0, utg, sizeof(utg));
  std::memcpy(p->parameters + CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_SPHERICAL_TO_ELLIPSOIDAL_0, gtu, sizeof(gtu));
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_DELTA_LONGITUDE_MIN_DEGREES] = 50.69 - 51.2166666666667;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_DELTA_LONGITUDE_MAX_DEGREES] = 51.68 - 51.2166666666667;
  if (direction == 1)
    p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_DELTA_LONGITUDE_MAX_DEGREES] = 51.680000002 - 51.2166666666667;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_NORMALIZED_EASTING_LIMIT] = 2.623395162778;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_CENTRAL_MERIDIAN_DEGREES] = 51.2166666666667;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_ORIGIN_MERIDIAN] = 0.424829496704021;
}

void initialize_qatar_datum(cugeo_proj_helmert_plan_v1 *p, uint32_t direction) {
  cugeo_proj_helmert_profile_options_v1 o{};
  o.abi_size = sizeof(o);
  o.profile = CUGEO_PROJ_HELMERT_QND95_TO_WGS84_EPSG_1840_V1;
  o.direction = direction;
  o.epoch_mode = CUGEO_PROJ_HELMERT_STATIC_V1;
  cugeo_proj_error ignored{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_helmert_plan_from_profile_v1(&o, p, &ignored);
}

void initialize_utm39(cugeo_proj_cuda_plan *p, uint32_t direction,
                      uint32_t arithmetic_profile) {
  *p = {};
  p->argument_layout_version = CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION;
  p->method = CUGEO_PROJ_CUDA_UTM;
  p->direction = direction;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_UTM_FIXED_ZONE] = 39.0;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_UTM_FIXED_SOUTH] = 0.0;
  p->parameters[CUGEO_PROJ_CUDA_SLOT_UTM_FIXED_ARITHMETIC_PROFILE] = arithmetic_profile;
}

__global__ void frame_height_kernel(cugeo_proj_buffer height,
                                    cugeo_proj_status_buffer status,
                                    cugeo_proj_buffer output,
                                    cugeo_proj_status_buffer causes,
                                    bool has_causes, size_t count) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  const auto *height_pointer = static_cast<const uint8_t *>(height.data) +
                               height.offset_bytes + row * height.stride_bytes;
  const auto *status_pointer = static_cast<const uint8_t *>(status.data) +
                               status.offset_bytes + row * status.stride_bytes;
  auto *output_pointer = static_cast<uint8_t *>(output.data) +
                         output.offset_bytes + row * output.stride_bytes;
  double value = *reinterpret_cast<const double *>(height_pointer);
  if (*status_pointer != CUGEO_PROJ_ROW_OK) value = nan("");
  *reinterpret_cast<double *>(output_pointer) = value;
  if (has_causes)
    static_cast<uint8_t *>(causes.data)[causes.offset_bytes +
                                        row * causes.stride_bytes] =
        cugeo_proj_status_failure(*status_pointer);
}

// The generic UTM inverse accepts coordinates beyond the registered frame
// contract.  Classify the public inverse input before the datum stage so the
// exact forward-image envelope remains the operation's effective domain.
__global__ void frame_inverse_domain_kernel(
    cugeo_proj_buffer x, cugeo_proj_buffer y, cugeo_proj_buffer height,
    cugeo_proj_bitmap input_validity, bool has_input_validity,
    cugeo_proj_buffer guarded_x,
    cugeo_proj_buffer guarded_y, cugeo_proj_status_buffer guard_status,
    size_t count) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  const double x_value = cugeo_proj_load64(x, row);
  const double y_value = cugeo_proj_load64(y, row);
  const double height_value = cugeo_proj_load64(height, row);
  uint8_t status = CUGEO_PROJ_ROW_OK;
  if (has_input_validity && !cugeo_proj_valid_at(&input_validity, row))
    status = CUGEO_PROJ_ROW_NULL_INPUT;
  else if (!isfinite(x_value) || !isfinite(y_value) || !isfinite(height_value))
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  else if (x_value < 468521.62963301654 || x_value > 568795.3077858874 ||
           y_value < 2715194.691324701 || y_value > 2898092.8430499462 ||
           height_value < -200030.71127295776 ||
           height_value > 199973.794545956)
    status = CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
  cugeo_proj_status_at(guard_status, row, status);
  cugeo_proj_store64(guarded_x, row,
                  status == CUGEO_PROJ_ROW_OK ? x_value : nan(""));
  cugeo_proj_store64(guarded_y, row,
                  status == CUGEO_PROJ_ROW_OK ? y_value : nan(""));
}

}  // namespace

extern "C" cugeo_proj_error_code cugeo_proj_frame_plan_create_impl(
    const cugeo_proj_frame_plan_options *options, uint32_t arithmetic_profile,
    cugeo_proj_frame_plan **out,
    cugeo_proj_error *error) {
  if (!error_abi(error)) return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_error(error);
  if (out == nullptr) return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT, "out plan is null");
  *out = nullptr;
  if (options == nullptr || options->abi_size != sizeof(*options) ||
      options->profile != CUGEO_PROJ_FRAME_QATAR_GRID_TO_UTM39N ||
      options->direction > CUGEO_PROJ_HELMERT_INVERSE_V1 ||
      options->dimensions != 3 || options->always_xy != 1 ||
      options->allow_ballpark != 0 || options->allow_network != 0 ||
      options->reserved != 0) {
    return set_error(error, CUGEO_PROJ_UNSUPPORTED,
                     "frame plan requires exact Qatar Grid to UTM39N, dimensions=3, always_xy=1, ballpark=0, network=0");
  }
  auto *plan = new (std::nothrow) cugeo_proj_frame_plan{};
  if (plan == nullptr) return set_error(error, CUGEO_PROJ_INTERNAL_ERROR, "frame plan allocation failed");
  plan->direction = options->direction;
  if (options->direction == CUGEO_PROJ_HELMERT_FORWARD_V1) {
    initialize_qatar_tmerc(&plan->source_inverse, 2);
    initialize_qatar_datum(&plan->datum, CUGEO_PROJ_HELMERT_FORWARD_V1);
    initialize_utm39(&plan->target_forward, 1, arithmetic_profile);
  } else {
    initialize_utm39(&plan->source_inverse, 2, arithmetic_profile);
    initialize_qatar_datum(&plan->datum, CUGEO_PROJ_HELMERT_INVERSE_V1);
    initialize_qatar_tmerc(&plan->target_forward, 1);
  }
  *out = plan;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" void cugeo_proj_frame_plan_release_impl(cugeo_proj_frame_plan *plan) { delete plan; }

extern "C" cugeo_proj_error_code cugeo_proj_frame_plan_explain_impl(
    const cugeo_proj_frame_plan *plan, char *buffer, size_t capacity,
    size_t *required, cugeo_proj_error *error) {
  if (!error_abi(error)) return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_error(error);
  if (plan == nullptr || required == nullptr)
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT, "frame plan or required size is null");
  const char *explain = plan->direction == CUGEO_PROJ_HELMERT_FORWARD_V1
                            ? kExplain
                            : kInverseExplain;
  *required = std::strlen(explain) + 1;
  if (buffer == nullptr && capacity == 0) return CUGEO_PROJ_SUCCESS;
  if (buffer == nullptr || capacity < *required)
    return set_error(error, CUGEO_PROJ_BUFFER_ERROR, "frame explain buffer is too small");
  std::memcpy(buffer, explain, *required);
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_frame_prepare_cuda_impl(
    const cugeo_proj_frame_plan *plan, uintptr_t context,
    cugeo_proj_device_resource *resource, cugeo_proj_frame_prepared **out,
    cugeo_proj_error *error) {
  if (!error_abi(error)) return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_error(error);
  if (plan == nullptr || out == nullptr || context == 0)
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT, "frame plan, context, and out are required");
  *out = nullptr;
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || reinterpret_cast<uintptr_t>(current) != context)
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT, "current context does not match frame context");
  char message[512]{};
  const int admitted =
      cugeo_proj_device_resource_admit(resource, context, message, sizeof(message));
  if (admitted != 0)
    return set_error(error, cugeo_proj_native_error_code(admitted), message);
  cudaFuncAttributes attributes{};
  cudaError_t preload = cudaFuncGetAttributes(&attributes, frame_height_kernel);
  if (preload == cudaSuccess &&
      plan->direction == CUGEO_PROJ_HELMERT_INVERSE_V1) {
    preload =
        cudaFuncGetAttributes(&attributes, frame_inverse_domain_kernel);
  }
  if (preload != cudaSuccess) {
    cugeo_proj_cuda_consume_owned_runtime_error(preload);
    return set_error(error, cugeo_proj_runtime_error_code(preload),
                     cudaGetErrorString(preload));
  }
  int preloaded = cugeo_proj_cuda_preload(&plan->source_inverse, context,
                                          resource, message, sizeof(message));
  if (preloaded == 0)
    preloaded = cugeo_proj_cuda_preload(&plan->target_forward, context,
                                        resource, message, sizeof(message));
  if (preloaded != 0)
    return set_error(error, cugeo_proj_native_error_code(preloaded), message);
  cugeo_proj_error nested{sizeof(cugeo_proj_error), 0, {0}};
  const cugeo_proj_error_code datum_preload =
      cugeo_proj_helmert_preload_v1_impl(&plan->datum, context, &nested);
  if (datum_preload != CUGEO_PROJ_SUCCESS)
    return set_error(error,
                     datum_preload == CUGEO_PROJ_OUT_OF_MEMORY
                         ? CUGEO_PROJ_OUT_OF_MEMORY
                         : CUGEO_PROJ_CUDA_ERROR,
                     nested.message);
  auto *prepared =
      new (std::nothrow) cugeo_proj_frame_prepared{*plan, context, resource};
  if (prepared == nullptr) return set_error(error, CUGEO_PROJ_INTERNAL_ERROR, "frame prepare allocation failed");
  cugeo_proj_device_resource_retain(resource);
  *out = prepared;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" void cugeo_proj_frame_prepared_release_impl(cugeo_proj_frame_prepared *p) {
  if (p == nullptr) return;
  cugeo_proj_device_resource_drop(p->resource);
  delete p;
}

extern "C" cugeo_proj_error_code cugeo_proj_frame_workspace_create_for_count_impl(
    const cugeo_proj_frame_prepared *prepared, size_t maximum_rows,
    cugeo_proj_frame_workspace **out, cugeo_proj_error *error) {
  if (!error_abi(error)) return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_error(error);
  if (prepared == nullptr || out == nullptr)
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT, "frame prepared or out is null");
  *out = nullptr;
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || reinterpret_cast<uintptr_t>(current) != prepared->context)
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT, "current context does not match frame context");
  Scratch layout{};
  if (!scratch_layout(maximum_rows, &layout))
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT, "frame workspace size overflow");
  cugeo_proj_device_resource *resource = prepared->resource;
  char message[512]{};
  int status = cugeo_proj_device_resource_admit(resource, prepared->context,
                                                message, sizeof(message));
  void *scratch = nullptr;
  if (status == 0)
    status = cugeo_proj_device_allocate(resource, layout.bytes, &scratch,
                                        message, sizeof(message));
  if (status == 0 && scratch != nullptr)
    status = cugeo_proj_device_zero(
        resource, static_cast<uint8_t *>(scratch) + layout.validity_a,
        layout.bytes - layout.validity_a, message, sizeof(message));
  if (status != 0) {
    cugeo_proj_device_deallocate(resource, scratch, layout.bytes);
    return set_error(error, cugeo_proj_native_error_code(status), message);
  }
  cudaEvent_t event = nullptr;
  const cudaError_t event_status =
      cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
  if (event_status != cudaSuccess) {
    cugeo_proj_cuda_consume_owned_runtime_error(event_status);
    cugeo_proj_device_deallocate(resource, scratch, layout.bytes);
    return set_error(error, cugeo_proj_runtime_error_code(event_status),
                     "frame event creation failed");
  }
  auto *workspace = new (std::nothrow) cugeo_proj_frame_workspace{
      prepared->context, prepared, resource, scratch, layout.bytes,
      maximum_rows, event, false, false, nullptr};
  if (workspace == nullptr) {
    cudaEventDestroy(event);
    cugeo_proj_device_deallocate(resource, scratch, layout.bytes);
    return set_error(error, CUGEO_PROJ_INTERNAL_ERROR, "frame workspace allocation failed");
  }
  cugeo_proj_device_resource_retain(resource);
  *out = workspace;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_frame_execution_wait_impl(
    cugeo_proj_frame_workspace *w, cugeo_proj_error *error) {
  if (!error_abi(error)) return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_error(error);
  if (w == nullptr) return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT, "frame execution is null");
  if (!w->busy.load())
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "frame execution has been released");
  if (w->captured) {
    const CUresult result = cuStreamSynchronize(reinterpret_cast<CUstream>(w->stream));
    if (result != CUDA_SUCCESS)
      return set_error(error, cugeo_proj_driver_error_code(result),
                       "frame fallback stream synchronization failed");
  } else {
    const cudaError_t result = cudaEventSynchronize(w->event);
    if (result != cudaSuccess) {
      cugeo_proj_cuda_consume_owned_runtime_error(result);
      return set_error(error, cugeo_proj_runtime_error_code(result), cudaGetErrorString(result));
    }
  }
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_frame_execution_query_impl(
    cugeo_proj_frame_workspace *w, int *complete, cugeo_proj_error *error) {
  if (!error_abi(error)) return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_error(error);
  if (w == nullptr || complete == nullptr)
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT, "frame execution or complete is null");
  if (!w->busy.load())
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "frame execution has been released");
  if (w->captured) {
    const CUresult result = cuStreamQuery(reinterpret_cast<CUstream>(w->stream));
    if (result == CUDA_ERROR_NOT_READY) { *complete = 0; return CUGEO_PROJ_SUCCESS; }
    if (result != CUDA_SUCCESS)
      return set_error(error, cugeo_proj_driver_error_code(result),
                       "frame fallback stream query failed");
  } else {
    const cudaError_t result = cudaEventQuery(w->event);
    if (result == cudaErrorNotReady) { *complete = 0; return CUGEO_PROJ_SUCCESS; }
    if (result != cudaSuccess) {
      cugeo_proj_cuda_consume_owned_runtime_error(result);
      return set_error(error, cugeo_proj_runtime_error_code(result), cudaGetErrorString(result));
    }
  }
  *complete = 1; return CUGEO_PROJ_SUCCESS;
}

extern "C" void cugeo_proj_frame_execution_release_impl(
    cugeo_proj_frame_execution *execution) {
  cugeo_proj_cuda_detail::release_execution(
      execution, [](cugeo_proj_frame_execution *value) {
        cugeo_proj_error ignored{sizeof(cugeo_proj_error), 0, {0}};
        return cugeo_proj_frame_execution_wait_impl(value, &ignored);
      });
}

extern "C" void cugeo_proj_frame_workspace_release_impl(cugeo_proj_frame_workspace *w) {
  if (w == nullptr) return;
  cugeo_proj_frame_execution_release_impl(w);
  if (w->busy.load()) return;
  cudaEventDestroy(w->event);
  cugeo_proj_device_deallocate(w->resource, w->scratch, w->scratch_bytes);
  cugeo_proj_device_resource_drop(w->resource);
  delete w;
}

extern "C" cugeo_proj_error_code cugeo_proj_frame_enqueue_3d_impl(
    const cugeo_proj_frame_prepared *prepared, cugeo_proj_frame_workspace *w,
    const cugeo_proj_transform_io_3d *io, uintptr_t stream_value,
    cugeo_proj_frame_execution **execution, cugeo_proj_error *error) {
  if (!error_abi(error)) return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_error(error);
  if (prepared == nullptr || w == nullptr || io == nullptr || execution == nullptr)
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT, "frame enqueue argument is null");
  *execution = nullptr;
  if (w->prepared != prepared || w->context != prepared->context)
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT, "frame workspace belongs to another prepared plan");
  if (io->abi_size != sizeof(*io) || io->reserved != 0)
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT, "invalid three-dimensional IO ABI");
  size_t n = io->x.count;
  if (n > w->maximum_rows || !buffer_ok(io->x, n) || !buffer_ok(io->y, n) ||
      !buffer_ok(io->z, n) || !buffer_ok(io->out_x, n) || !buffer_ok(io->out_y, n) ||
      !buffer_ok(io->out_z, n) || !status_ok(io->status, n) ||
      !bitmap_ok(io->input_validity, n) || !bitmap_ok(io->output_validity, n) ||
      (io->failure_causes != nullptr && !status_ok(*io->failure_causes, n)))
    return set_error(error, CUGEO_PROJ_BUFFER_ERROR, "invalid frame IO count, extent, stride, bitmap, or capacity");
  if (!cugeo_proj_bitmap_words_in_extent(io->output_validity, n))
    return set_error(error, CUGEO_PROJ_BUFFER_ERROR, CUGEO_PROJ_BITMAP_WORDS_MESSAGE);
  if (!overlap_ok(*io, n))
    return set_error(error, CUGEO_PROJ_BUFFER_ERROR,
                     "frame IO overlaps except for exact all-field in-place");
  if (!context_ok(*io, prepared->context, stream_value, n))
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "frame context, stream, or device pointer mismatch");
  if (n != 0 && (n - 1) / 256 + 1 > static_cast<size_t>(INT_MAX))
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "frame row count exceeds CUDA grid coverage");
  const cudaError_t inherited = cugeo_proj_cuda_launch_ready();
  if (inherited != cudaSuccess)
    return set_error(error, CUGEO_PROJ_CUDA_ERROR,
                     "pre-existing CUDA runtime error before frame enqueue");
  bool expected = false;
  if (!w->busy.compare_exchange_strong(expected, true))
    return set_error(error, CUGEO_PROJ_WORKSPACE_BUSY, "frame workspace is busy");
  bool possibly_submitted = false;
  auto fail = [&](cugeo_proj_error_code code, const char *message) {
    if (possibly_submitted) {
      // A later stage or event record can fail after earlier kernels were
      // queued.  Fall back to stream completion and return a cleanup handle;
      // the caller must release it before the workspace can be reused.
      w->captured = true;
      w->stream = reinterpret_cast<cudaStream_t>(stream_value);
      *execution = w;
    } else {
      w->busy.store(false);
    }
    return set_error(error, code, message);
  };
  Scratch layout{};
  if (!scratch_layout(w->maximum_rows, &layout) || layout.bytes != w->scratch_bytes)
    return fail(CUGEO_PROJ_INTERNAL_ERROR, "frame workspace layout mismatch");
  uint8_t *base = static_cast<uint8_t *>(w->scratch);
  auto lon_a = scratch_buffer(base, layout.bytes, layout.lon_a, n);
  auto lat_a = scratch_buffer(base, layout.bytes, layout.lat_a, n);
  auto lon_b = scratch_buffer(base, layout.bytes, layout.lon_b, n);
  auto lat_b = scratch_buffer(base, layout.bytes, layout.lat_b, n);
  auto h_b = scratch_buffer(base, layout.bytes, layout.height_b, n);
  auto status_a = scratch_status(base, layout.bytes, layout.status_a, n);
  auto status_b = scratch_status(base, layout.bytes, layout.status_b, n);
  auto validity_a = scratch_bitmap(base, layout.bytes, layout.validity_a, n);
  auto validity_b = scratch_bitmap(base, layout.bytes, layout.validity_b, n);
  cugeo_proj_buffer first_x = io->x;
  cugeo_proj_buffer first_y = io->y;
  if (n != 0 && prepared->plan.direction == CUGEO_PROJ_HELMERT_INVERSE_V1) {
    // Reserve cleanup ownership before the first possible launch. Even a
    // launch API that reports an error may have queued earlier work.
    possibly_submitted = true;
    constexpr unsigned threads = 256;
    const size_t block_count = (n - 1) / threads + 1;
    const cugeo_proj_bitmap input_validity =
        io->input_validity == nullptr ? cugeo_proj_bitmap{} : *io->input_validity;
    frame_inverse_domain_kernel<<<static_cast<unsigned>(block_count), threads,
                                  0, reinterpret_cast<cudaStream_t>(stream_value)>>>(
        io->x, io->y, io->z, input_validity, io->input_validity != nullptr,
        lon_b, lat_b, status_b, n);
    const cudaError_t launch = cugeo_proj_cuda_launch_result();
    if (launch != cudaSuccess)
      return fail(cugeo_proj_runtime_error_code(launch), cudaGetErrorString(launch));
    first_x = lon_b;
    first_y = lat_b;
  }
  cugeo_proj_transform_io first{sizeof(cugeo_proj_transform_io), 0, first_x, first_y,
      lon_a, lat_a, io->input_validity, &validity_a, status_a, nullptr};
  char message[512]{}; int captured_a = 0;
  // Reserve cleanup ownership before the call: an implementation may enqueue
  // one or more kernels and still report a later launch failure.
  possibly_submitted = n != 0;
  int result = cugeo_proj_cuda_enqueue(&first, &prepared->plan.source_inverse,
      prepared->context, stream_value, nullptr, &captured_a, 1, 0, message, sizeof(message));
  if (result) return fail(cugeo_proj_native_cuda_error_code(result), message);
  if (n != 0 && prepared->plan.direction == CUGEO_PROJ_HELMERT_INVERSE_V1) {
    result = cugeo_proj_cuda_merge_statuses(
        status_b.data + status_b.offset_bytes, status_b.stride_bytes,
        status_a.data + status_a.offset_bytes, status_a.stride_bytes, n,
        prepared->context, stream_value, message, sizeof(message));
    if (result) return fail(cugeo_proj_native_cuda_error_code(result), message);
  }
  cugeo_proj_helmert_io_v1 middle{sizeof(cugeo_proj_helmert_io_v1), 0,
      lon_a, lat_a, io->z, {}, lon_b, lat_b, h_b, {},
      validity_a, validity_b, status_b, 1, 1};
  cugeo_proj_error nested{sizeof(cugeo_proj_error), 0, {0}};
  auto middle_result = cugeo_proj_helmert_enqueue_v1(&prepared->plan.datum, &middle,
      prepared->context, stream_value, &nested);
  if (middle_result != CUGEO_PROJ_SUCCESS) return fail(middle_result, nested.message);
  cugeo_proj_transform_io last{sizeof(cugeo_proj_transform_io), 0, lon_b, lat_b,
      io->out_x, io->out_y, &validity_b, io->output_validity, io->status, nullptr};
  int captured_b = 0;
  result = cugeo_proj_cuda_enqueue(&last, &prepared->plan.target_forward,
      prepared->context, stream_value, nullptr, &captured_b, 1, 0, message, sizeof(message));
  if (result) return fail(cugeo_proj_native_cuda_error_code(result), message);
  if (captured_a != captured_b)
    return fail(CUGEO_PROJ_CUDA_ERROR, "capture state changed during frame enqueue");
  result = cugeo_proj_cuda_merge_statuses(status_b.data + status_b.offset_bytes, 1,
      io->status.data + io->status.offset_bytes, io->status.stride_bytes, n,
      prepared->context, stream_value, message, sizeof(message));
  if (result) return fail(cugeo_proj_native_cuda_error_code(result), message);
  result = cugeo_proj_cuda_merge_statuses(status_a.data + status_a.offset_bytes, 1,
      io->status.data + io->status.offset_bytes, io->status.stride_bytes, n,
      prepared->context, stream_value, message, sizeof(message));
  if (result) return fail(cugeo_proj_native_cuda_error_code(result), message);
  if (n != 0) {
    constexpr unsigned threads = 256;
    const size_t block_count = (n - 1) / threads + 1;
    const cudaError_t inherited_height = cugeo_proj_cuda_launch_ready();
    if (inherited_height != cudaSuccess)
      return fail(CUGEO_PROJ_CUDA_ERROR, cudaGetErrorString(inherited_height));
    frame_height_kernel<<<static_cast<unsigned>(block_count), threads, 0,
                          reinterpret_cast<cudaStream_t>(stream_value)>>>(
        h_b, io->status, io->out_z,
        io->failure_causes == nullptr ? cugeo_proj_status_buffer{}
                                      : *io->failure_causes,
        io->failure_causes != nullptr, n);
    const cudaError_t launch = cugeo_proj_cuda_launch_result();
    if (launch != cudaSuccess)
      return fail(cugeo_proj_runtime_error_code(launch), cudaGetErrorString(launch));
  }
  w->captured = captured_a != 0;
  w->stream = reinterpret_cast<cudaStream_t>(stream_value);
  if (!w->captured) {
    const cudaError_t recorded = cudaEventRecord(w->event, w->stream);
    if (recorded != cudaSuccess) {
      cugeo_proj_cuda_consume_owned_runtime_error(recorded);
      return fail(cugeo_proj_runtime_error_code(recorded),
                  "frame completion event record failed");
    }
  }
  *execution = w;
  return CUGEO_PROJ_SUCCESS;
}

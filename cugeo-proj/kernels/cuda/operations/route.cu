// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Staged execution of resolved routes on internal fp64 structure-of-arrays
// buffers. Each step kernel applies one shared route row function. A route
// with a row choice picks each row's candidate as PROJ's proj_trans does,
// then runs each candidate's steps on its own rows.

#include "cugeo/proj/frame.h"
#include "cugeo/proj/experimental/device/detail/route_row.cuh"
#include "../common/abi_validation.cuh"
#include "../common/launch_safety.cuh"
#include "../common/native_status.cuh"
#include "../common/runtime.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>

extern "C" int cugeo_proj_cuda_enqueue(const cugeo_proj_transform_io *io,
                                     const cugeo_proj_cuda_plan *plan,
                                     uintptr_t expected, uintptr_t stream_value,
                                     void *event, int *captured, int finalize, int derived,
                                     char *message, size_t cap);

namespace {

namespace route = cugeo::proj::experimental::device_v1::detail::route;
using cugeo_proj_abi::pointer_in_context;

constexpr unsigned kThreads = 256;
// PROJ's DEG_TO_RAD.
constexpr double kDegreesToRadians = 0.017453292519943296;

// The candidate of a choice entry or fallback that rows do not run.
constexpr uint32_t kNoCandidate = 0xffffffffu;
constexpr uint32_t kEntryOffshore = 1u << 0;
constexpr uint32_t kEntryUnknownAreaName = 1u << 1;
constexpr uint32_t kEntryPriority = 1u << 2;

// One entry of PROJ's per-point list. Mirrors ChoiceEntryWire in
// src/resolution/device.rs.
struct RouteChoiceEntry {
  double bounds[4];  // min_x, min_y, max_x, max_y in the rows' axis order
  double pseudo_area;
  double accuracy;  // -1 when PROJ reports none
  uint32_t candidate;
  uint32_t flags;
};
static_assert(sizeof(RouteChoiceEntry) == 56, "choice entry layout");
static_assert(offsetof(RouteChoiceEntry, candidate) == 48, "choice entry layout");
static_assert(offsetof(RouteChoiceEntry, flags) == 52, "choice entry layout");

// Mirrors RouteSegmentWire in src/resolution/device.rs.
struct RouteSegment {
  uint32_t first_step;
  uint32_t step_count;
};
static_assert(sizeof(RouteSegment) == 8, "segment layout");
static_assert(offsetof(RouteSegment, step_count) == 4, "segment layout");

// Mirrors CRouteChoice in src/ffi/route.rs. `entries` is device memory and
// `segments` host memory; segment k holds the steps of candidate k.
struct RouteChoiceArgs {
  const RouteChoiceEntry *entries;
  size_t entry_count;
  uint32_t longitude_axis;  // 1 or 2 for that ordinate in degrees, else 0
  uint32_t fallback;
  const RouteSegment *segments;
  size_t segment_count;
};
static_assert(sizeof(RouteChoiceArgs) == 40, "row choice layout");
static_assert(offsetof(RouteChoiceArgs, entry_count) == 8, "row choice layout");
static_assert(offsetof(RouteChoiceArgs, longitude_axis) == 16, "row choice layout");
static_assert(offsetof(RouteChoiceArgs, fallback) == 20, "row choice layout");
static_assert(offsetof(RouteChoiceArgs, segments) == 24, "row choice layout");
static_assert(offsetof(RouteChoiceArgs, segment_count) == 32, "row choice layout");

// Structure-of-arrays rows. `saved` is the one-height stack of push and pop;
// `projection_status` receives the row statuses of a projection step, which
// runs on `px` and `py`. Without a row choice, `px` and `py` are `x` and `y`,
// `choice` is null and `candidate` is -1. With one, a step runs only on rows
// whose `choice` is `candidate`, and `px` and `py` are separate columns, so a
// projection kernel, which writes every row, leaves the rows of other
// candidates intact.
struct RouteScratch {
  double *x;
  double *y;
  double *z;
  double *saved;
  double *px;
  double *py;
  uint8_t *status;
  uint8_t *cause;
  uint8_t *projection_status;
  uint8_t *choice;
  int candidate;
  size_t count;
};

// A two-ordinate route has no z or out_z: rows load a height of 0 and store
// none.
struct RouteIo {
  cugeo_proj_buffer x, y, z, out_x, out_y, out_z;
  cugeo_proj_bitmap input_validity, output_validity;
  cugeo_proj_status_buffer status, causes;
  bool has_z, has_input_validity, has_output_validity, has_causes;
};

__device__ __forceinline__ size_t row_index() {
  return static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ void fail_row(const RouteScratch &s, size_t i,
                                         uint8_t status, uint8_t cause) {
  s.status[i] = status;
  s.cause[i] = cause;
}

// Whether the current step runs on row i.
__device__ __forceinline__ bool active(const RouteScratch &s, size_t i) {
  return s.status[i] == CUGEO_PROJ_ROW_OK &&
         (s.candidate < 0 || s.choice[i] == s.candidate);
}

__global__ void route_load_kernel(RouteIo io, RouteScratch s) {
  const size_t i = row_index();
  if (i >= s.count) return;
  if (!cugeo_proj_valid_at(io.has_input_validity ? &io.input_validity : nullptr,
                        i)) {
    fail_row(s, i, CUGEO_PROJ_ROW_NULL_INPUT, CUGEO_PROJ_ROW_FAILURE_NONE);
    return;
  }
  const double x = cugeo_proj_load64(io.x, i);
  const double y = cugeo_proj_load64(io.y, i);
  const double z = io.has_z ? cugeo_proj_load64(io.z, i) : 0.0;
  if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
    fail_row(s, i, CUGEO_PROJ_ROW_INVALID_INPUT,
             CUGEO_PROJ_ROW_FAILURE_INVALID_INPUT);
    return;
  }
  s.x[i] = x;
  s.y[i] = y;
  s.z[i] = z;
  s.status[i] = CUGEO_PROJ_ROW_OK;
  s.cause[i] = CUGEO_PROJ_ROW_FAILURE_NONE;
}

template <typename Operation>
__device__ __forceinline__ void run_step(
    const cugeo_proj_device_route_step_v1 &step, const RouteScratch &s,
    Operation operate) {
  const size_t i = row_index();
  if (i >= s.count || !active(s, i)) return;
  double x = s.x[i], y = s.y[i], z = s.z[i];
  const uint8_t cause = route::step_row(step, x, y, z, operate);
  if (cause != CUGEO_PROJ_ROW_FAILURE_NONE) {
    fail_row(s, i, route::step_failure_status(cause), cause);
    return;
  }
  s.x[i] = x;
  s.y[i] = y;
  s.z[i] = z;
}

__global__ void route_axis_swap_kernel(cugeo_proj_device_route_step_v1 step,
                                       RouteScratch s) {
  run_step(step, s, [&](bool, double &x, double &y, double &z) {
    return route::axis_swap(step.parameters.axis_swap, x, y, z);
  });
}

__global__ void route_unit_convert_kernel(cugeo_proj_device_route_step_v1 step,
                                          RouteScratch s) {
  run_step(step, s, [&](bool inverse, double &x, double &y, double &z) {
    return route::unit_convert(step.parameters.unit_convert, inverse, x, y, z);
  });
}

__global__ void route_vertical_grid_shift_kernel(
    cugeo_proj_device_route_step_v1 step,
    const cugeo_proj_device_route_grid_v1 *grids, RouteScratch s) {
  run_step(step, s, [&](bool inverse, double &x, double &y, double &z) {
    return route::vertical_grid_shift(step, grids, inverse, x, y, z);
  });
}

__global__ void route_cartesian_kernel(cugeo_proj_device_route_step_v1 step,
                                       RouteScratch s) {
  run_step(step, s, [&](bool inverse, double &x, double &y, double &z) {
    return route::cartesian_step(step.parameters.cartesian, inverse, x, y, z);
  });
}

__global__ void route_helmert_kernel(cugeo_proj_device_route_step_v1 step,
                                     RouteScratch s) {
  run_step(step, s, [&](bool inverse, double &x, double &y, double &z) {
    return route::helmert(step.parameters.helmert, inverse, x, y, z);
  });
}

__global__ void route_region_kernel(cugeo_proj_device_route_step_v1 step,
                                    RouteScratch s) {
  const size_t i = row_index();
  if (i >= s.count || s.status[i] != CUGEO_PROJ_ROW_OK) return;
  const uint8_t cause = route::region(step.parameters.region, s.x[i], s.y[i]);
  if (cause != CUGEO_PROJ_ROW_FAILURE_NONE)
    fail_row(s, i, route::step_failure_status(cause), cause);
}

__global__ void route_push_kernel(RouteScratch s) {
  const size_t i = row_index();
  if (i >= s.count || !active(s, i)) return;
  s.saved[i] = s.z[i];
}

__global__ void route_pop_kernel(RouteScratch s) {
  const size_t i = row_index();
  if (i >= s.count || !active(s, i)) return;
  s.z[i] = s.saved[i];
}

// pj_get_suggested_operation's replacement test on PROJ's own values.
__device__ __forceinline__ bool replaces(const RouteChoiceEntry &alternative,
                                         const RouteChoiceEntry &best) {
  const bool unknown = alternative.flags & kEntryUnknownAreaName;
  const bool best_unknown = best.flags & kEntryUnknownAreaName;
  return (alternative.accuracy >= 0.0 &&
          alternative.accuracy < best.accuracy) ||
         (alternative.accuracy == best.accuracy &&
          alternative.pseudo_area < best.pseudo_area &&
          !(unknown && !best_unknown) && !(best.flags & kEntryPriority));
}

// Whether an entry holds a row: its box holds the row, or for a longitude in
// degrees the row at its normalized longitude.
__device__ __forceinline__ bool holds(const RouteChoiceEntry &entry,
                                      uint32_t longitude_axis, double x,
                                      double y) {
  const double *b = entry.bounds;
  if (b[0] <= x && x <= b[2] && b[1] <= y && y <= b[3]) return true;
  if (longitude_axis == 1 && b[1] <= y && y <= b[3]) {
    const double longitude = route::normalize_longitude(x);
    return b[0] <= longitude && longitude <= b[2];
  }
  if (longitude_axis == 2 && b[0] <= x && x <= b[2]) {
    const double longitude = route::normalize_longitude(y);
    return b[1] <= longitude && longitude <= b[3];
  }
  return false;
}

// PROJ's pick among the entries that hold (x, y), in its list order,
// skipping the entries of the `excluded_count` candidates of `excluded` as
// PROJ's retry skips the operations it tried; null when none holds it.
__device__ const RouteChoiceEntry *best_entry(const RouteChoiceArgs &choice,
                                              double x, double y,
                                              const uint32_t *excluded,
                                              int excluded_count) {
  const RouteChoiceEntry *best = nullptr;
  for (size_t k = 0; k < choice.entry_count; ++k) {
    const RouteChoiceEntry &entry = choice.entries[k];
    if (!holds(entry, choice.longitude_axis, x, y)) continue;
    bool tried = false;
    for (int e = 0; e < excluded_count; ++e)
      tried = tried || entry.candidate == excluded[e];
    if (tried) continue;
    if (best == nullptr ||
        (replaces(entry, *best) && !(entry.flags & kEntryOffshore)))
      best = &entry;
  }
  return best;
}

// PROJ's pick for each row, in its list order; a row that no entry holds
// takes the fallback. A row without a candidate lies outside the region the
// prepared choice supports and fails before any step, an implementation limit.
__global__ void route_choose_kernel(RouteChoiceArgs choice, RouteScratch s) {
  const size_t i = row_index();
  if (i >= s.count || s.status[i] != CUGEO_PROJ_ROW_OK) return;
  const double x = s.x[i], y = s.y[i];
  const RouteChoiceEntry *best = best_entry(choice, x, y, nullptr, 0);
  const uint32_t candidate =
      best == nullptr ? choice.fallback : best->candidate;
  if (candidate >= choice.segment_count) {
    fail_row(s, i, CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
             CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS);
    return;
  }
  s.choice[i] = static_cast<uint8_t>(candidate);
}

// The choice byte of a row that a retry round does not run.
constexpr uint8_t kParked = 0xff;

enum RetryStep { kRetryRun, kRetryLimits, kRetryKeep, kRetryWait };

// Whether a cause is PROJ's own rejection, after which PROJ's retry runs
// other operations.
__device__ __forceinline__ bool rejected_by_proj(uint8_t cause) {
  return cause == CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN ||
         cause == CUGEO_PROJ_ROW_FAILURE_OUTSIDE_GRID ||
         cause == CUGEO_PROJ_ROW_FAILURE_GRID_NODATA;
}

// Attempt `round` of PROJ's retry of a row (x, y) that its first pick
// rejected with PROJ's own check (src/resolution/pick.rs, RowChoice): rounds 1
// and 2 take the pick among the entries of the candidates not yet tried,
// round 3 PROJ's last resort, the fallback. The attempts of earlier rounds
// ran and rejected the row. kRetryRun: run prepared candidate `slot`.
// kRetryLimits: the attempt's candidate is not prepared, or cannot run here
// (`executable` false). kRetryKeep: the rejection stands, because no entry
// holds the row, which therefore ran the last resort that PROJ does not
// retry, or the last resort was tried. kRetryWait: no attempt this round.
// Host execution applies the same rule (RouteExecutor::retried).
__device__ RetryStep retry_step(const RouteChoiceArgs &table, double x,
                                double y, int round, bool executable,
                                uint32_t *slot) {
  uint32_t tried[3];
  int count = 0;
  const RouteChoiceEntry *first = best_entry(table, x, y, nullptr, 0);
  if (first == nullptr) return kRetryKeep;
  if (first->candidate == kNoCandidate) return kRetryLimits;
  tried[count++] = first->candidate;
  for (int attempt = 1; attempt <= 2; ++attempt) {
    const RouteChoiceEntry *next = best_entry(table, x, y, tried, count);
    if (next == nullptr) break;
    if (next->candidate == kNoCandidate) return kRetryLimits;
    if (attempt == round) {
      *slot = next->candidate;
      return executable ? kRetryRun : kRetryLimits;
    }
    tried[count++] = next->candidate;
  }
  if (round < 3) return kRetryWait;
  if (table.fallback == kNoCandidate) return kRetryLimits;
  for (int t = 0; t < count; ++t)
    if (tried[t] == table.fallback) return kRetryKeep;
  *slot = table.fallback;
  return executable ? kRetryRun : kRetryLimits;
}

// One retry round over the rows the first pass rejected with PROJ's own
// check, before the store: each such row either gets its decided cause or,
// with `executable`, is reloaded from the caller's input to run the round's
// candidate (choice `slot`). Other rows keep their outcome; with
// `executable`, every row the round does not run is parked.
__global__ void route_retry_kernel(RouteIo io, RouteChoiceArgs table,
                                   int round, bool executable,
                                   RouteScratch s) {
  const size_t i = row_index();
  if (i >= s.count) return;
  if (executable) s.choice[i] = kParked;
  if (s.status[i] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN ||
      !rejected_by_proj(s.cause[i]))
    return;
  const double x = cugeo_proj_load64(io.x, i);
  const double y = cugeo_proj_load64(io.y, i);
  uint32_t slot = 0;
  switch (retry_step(table, x, y, round, executable, &slot)) {
    case kRetryRun:
      s.x[i] = x;
      s.y[i] = y;
      s.z[i] = io.has_z ? cugeo_proj_load64(io.z, i) : 0.0;
      s.status[i] = CUGEO_PROJ_ROW_OK;
      s.cause[i] = CUGEO_PROJ_ROW_FAILURE_NONE;
      s.choice[i] = static_cast<uint8_t>(slot);
      break;
    case kRetryLimits:
      s.cause[i] = CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS;
      break;
    case kRetryKeep:
    case kRetryWait:
      break;
  }
}

// After a retry round ran its rows: each stays OUT_OF_DOMAIN, keeping the
// round's rejection when PROJ's own check rejected it, else
// OUTSIDE_IMPLEMENTATION_LIMITS, as when the candidate transformed it.
__global__ void route_retry_settle_kernel(RouteScratch s) {
  const size_t i = row_index();
  if (i >= s.count || s.choice[i] == kParked) return;
  if (s.status[i] == CUGEO_PROJ_ROW_OK || !rejected_by_proj(s.cause[i]))
    s.cause[i] = CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS;
  s.status[i] = CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
  s.choice[i] = kParked;
}

// Rows enter a projection kernel as degrees on the geographic side. Other
// rows enter as NaN, so the kernel reads only written values and their result
// is discarded.
__global__ void route_projection_input_kernel(bool forward, RouteScratch s) {
  const size_t i = row_index();
  if (i >= s.count) return;
  if (!active(s, i)) {
    s.px[i] = nan("");
    s.py[i] = nan("");
  } else if (forward) {
    s.px[i] = s.x[i] / kDegreesToRadians;
    s.py[i] = s.y[i] / kDegreesToRadians;
  } else if (s.px != s.x) {
    s.px[i] = s.x[i];
    s.py[i] = s.y[i];
  }
}

// A row the projection kernel rejects fails with the kernel's status. Its
// cause is the operation domain, an implementation limit, or a numerical
// failure.
__global__ void route_projection_output_kernel(bool inverse, RouteScratch s) {
  const size_t i = row_index();
  if (i >= s.count || !active(s, i)) return;
  const uint8_t status = s.projection_status[i];
  if (status == CUGEO_PROJ_ROW_OUT_OF_DOMAIN) {
    fail_row(s, i, CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
             CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN);
  } else if (status == CUGEO_PROJ_ROW_OUTSIDE_LIMITS) {
    fail_row(s, i, CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
             CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS);
  } else if (status != CUGEO_PROJ_ROW_OK) {
    fail_row(s, i, CUGEO_PROJ_ROW_NUMERICAL_FAILURE,
             CUGEO_PROJ_ROW_FAILURE_NUMERICAL);
  } else if (inverse) {
    s.x[i] = __dmul_rn(s.px[i], kDegreesToRadians);
    s.y[i] = __dmul_rn(s.py[i], kDegreesToRadians);
  } else if (s.px != s.x) {
    s.x[i] = s.px[i];
    s.y[i] = s.py[i];
  }
}

__global__ void route_store_kernel(RouteIo io, RouteScratch s) {
  const size_t i = row_index();
  if (i >= s.count) return;
  uint8_t status = s.status[i];
  uint8_t cause = s.cause[i];
  double x = nan(""), y = nan(""), z = nan("");
  if (status == CUGEO_PROJ_ROW_OK) {
    x = s.x[i];
    y = s.y[i];
    z = s.z[i];
    if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
      status = CUGEO_PROJ_ROW_NUMERICAL_FAILURE;
      cause = CUGEO_PROJ_ROW_FAILURE_NUMERICAL;
      x = y = z = nan("");
    }
  }
  cugeo_proj_store64(io.out_x, i, x);
  cugeo_proj_store64(io.out_y, i, y);
  if (io.has_z) cugeo_proj_store64(io.out_z, i, z);
  cugeo_proj_status_at(io.status, i, status);
  if (io.has_causes) cugeo_proj_status_at(io.causes, i, cause);
}

__global__ void route_validity_kernel(RouteIo io, RouteScratch s) {
  const size_t first = io.output_validity.bit_offset / 8;
  const size_t last = (io.output_validity.bit_offset + s.count + 7) / 8;
  const size_t byte = first + row_index();
  if (byte >= last) return;
  uint8_t selected = 0;
  uint8_t values = 0;
#pragma unroll
  for (unsigned bit_in_byte = 0; bit_in_byte < 8; ++bit_in_byte) {
    const size_t bit = byte * 8 + bit_in_byte;
    if (bit < io.output_validity.bit_offset ||
        bit >= io.output_validity.bit_offset + s.count)
      continue;
    const size_t row = bit - io.output_validity.bit_offset;
    const uint8_t mask = static_cast<uint8_t>(1u << bit_in_byte);
    selected |= mask;
    if (s.status[row] != CUGEO_PROJ_ROW_NULL_INPUT) values |= mask;
  }
  cugeo_proj_atomic_bitmap_update(io.output_validity, byte, selected, values);
}

int fail(char *message, size_t capacity, const char *what, int code = 1) {
  if (message != nullptr && capacity != 0)
    std::snprintf(message, capacity, "%s", what);
  return code;
}

int fail_runtime(char *message, size_t capacity, const char *what,
                 cudaError_t error) {
  if (message != nullptr && capacity != 0)
    std::snprintf(message, capacity, "%s: %s", what, cudaGetErrorString(error));
  return cugeo_proj_runtime_failure(error);
}

// An error already in the thread slot belongs to an earlier call, so it never
// classifies this one as exhaustion.
int fail_inherited(char *message, size_t capacity, const char *what,
                   cudaError_t error) {
  fail_runtime(message, capacity, what, error);
  return CUGEO_PROJ_NATIVE_FAILED;
}

unsigned blocks_for(size_t count) {
  return static_cast<unsigned>((count - 1) / kThreads + 1);
}

}  // namespace

extern "C" int cugeo_proj_route_preload(char *message, size_t capacity) {
  const void *kernels[] = {
      reinterpret_cast<const void *>(route_load_kernel),
      reinterpret_cast<const void *>(route_axis_swap_kernel),
      reinterpret_cast<const void *>(route_unit_convert_kernel),
      reinterpret_cast<const void *>(route_vertical_grid_shift_kernel),
      reinterpret_cast<const void *>(route_cartesian_kernel),
      reinterpret_cast<const void *>(route_helmert_kernel),
      reinterpret_cast<const void *>(route_region_kernel),
      reinterpret_cast<const void *>(route_choose_kernel),
      reinterpret_cast<const void *>(route_retry_kernel),
      reinterpret_cast<const void *>(route_retry_settle_kernel),
      reinterpret_cast<const void *>(route_push_kernel),
      reinterpret_cast<const void *>(route_pop_kernel),
      reinterpret_cast<const void *>(route_projection_input_kernel),
      reinterpret_cast<const void *>(route_projection_output_kernel),
      reinterpret_cast<const void *>(route_store_kernel),
      reinterpret_cast<const void *>(route_validity_kernel)};
  for (const void *kernel : kernels) {
    cudaFuncAttributes attributes{};
    const cudaError_t result = cudaFuncGetAttributes(&attributes, kernel);
    if (result != cudaSuccess) {
      cugeo_proj_cuda_consume_owned_runtime_error(result);
      return fail_runtime(message, capacity, "route kernel preload", result);
    }
  }
  return 0;
}

extern "C" int cugeo_proj_route_validate_binding(
    const cugeo_proj_transform_io_3d *io, const cugeo_proj_status_buffer *causes,
    uintptr_t context, uintptr_t stream_value, int *captured, char *message,
    size_t capacity) {
  if (io == nullptr || captured == nullptr)
    return fail(message, capacity, "route IO or capture output is null");
  const CUcontext expected = reinterpret_cast<CUcontext>(context);
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected)
    return fail(message, capacity,
                "current CUDA context does not match the prepared context");
  CUcontext stream_context = nullptr;
  if (cuStreamGetCtx(reinterpret_cast<CUstream>(stream_value),
                     &stream_context) != CUDA_SUCCESS ||
      stream_context != expected)
    return fail(message, capacity,
                "stream belongs to a different CUDA context");
  const cudaError_t inherited = cugeo_proj_cuda_launch_ready();
  if (inherited != cudaSuccess)
    return fail_inherited(message, capacity,
                        "pre-existing CUDA runtime error before route enqueue",
                        inherited);
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  const cudaError_t capture = cudaStreamIsCapturing(
      reinterpret_cast<cudaStream_t>(stream_value), &capture_status);
  if (capture != cudaSuccess) {
    cugeo_proj_cuda_consume_owned_runtime_error(capture);
    return fail_runtime(message, capacity, "cudaStreamIsCapturing", capture);
  }
  *captured = capture_status != cudaStreamCaptureStatusNone;
  const size_t count = io->x.count;
  if (count == 0) return 0;
  if ((count - 1) / kThreads + 1 > static_cast<size_t>(INT_MAX) ||
      (count / 8 + 2) / kThreads + 1 > static_cast<size_t>(INT_MAX))
    return fail(message, capacity, "row count exceeds CUDA grid coverage");
  const void *pointers[] = {
      io->x.data, io->y.data, io->z.data, io->out_x.data, io->out_y.data,
      io->out_z.data, io->status.data,
      io->input_validity == nullptr ? nullptr : io->input_validity->data,
      io->output_validity == nullptr ? nullptr : io->output_validity->data,
      causes == nullptr ? nullptr : causes->data};
  for (const void *pointer : pointers)
    if (!pointer_in_context(pointer, expected))
      return fail(message, capacity,
                  "a route buffer is not device memory of the prepared context");
  return 0;
}

// `has_z` is false for a two-ordinate route, whose io carries no z or out_z.
// `projections` holds the plans that projection steps name by index. Every
// row runs the first `prefix_count` steps. Without a choice, those are all the
// steps; with one, each row then runs the segment of its candidate.
extern "C" int cugeo_proj_route_launch(
    const cugeo_proj_transform_io_3d *io, int has_z,
    const cugeo_proj_status_buffer *causes,
    const cugeo_proj_device_route_step_v1 *steps, size_t step_count,
    size_t prefix_count, const RouteChoiceArgs *choice,
    const RouteChoiceArgs *retry,
    const cugeo_proj_device_route_grid_v1 *grids,
    const cugeo_proj_cuda_plan *projections, size_t projection_count,
    void *scratch, size_t maximum_rows, uintptr_t context,
    uintptr_t stream_value, int *submitted, char *message, size_t capacity) {
  if (io == nullptr || submitted == nullptr ||
      (step_count != 0 && steps == nullptr) ||
      (projection_count != 0 && projections == nullptr) ||
      prefix_count > step_count ||
      (choice != nullptr &&
       ((choice->entry_count != 0 && choice->entries == nullptr) ||
        (choice->segment_count != 0 && choice->segments == nullptr) ||
        choice->segment_count > UINT8_MAX)) ||
      (retry != nullptr && retry->entry_count != 0 &&
       retry->entries == nullptr) ||
      (retry != nullptr && choice != nullptr && retry != choice))
    return fail(message, capacity, "invalid route enqueue arguments");
  if (choice != nullptr)
    for (size_t k = 0; k < choice->segment_count; ++k) {
      const RouteSegment &segment = choice->segments[k];
      if (segment.first_step < prefix_count ||
          segment.first_step > step_count ||
          segment.step_count > step_count - segment.first_step)
        return fail(message, capacity, "invalid route enqueue arguments");
    }
  *submitted = 0;
  const size_t count = io->x.count;
  if (count == 0) return 0;
  if (count > maximum_rows || scratch == nullptr)
    return fail(message, capacity, "route workspace capacity is too small");
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
  uint8_t *base = static_cast<uint8_t *>(scratch);
  const size_t ordinate_bytes = maximum_rows * sizeof(double);
  const size_t ordinates = choice == nullptr ? 4 : 6;
  uint8_t *bytes = base + ordinates * ordinate_bytes;
  RouteScratch s{reinterpret_cast<double *>(base),
                 reinterpret_cast<double *>(base + ordinate_bytes),
                 reinterpret_cast<double *>(base + 2 * ordinate_bytes),
                 reinterpret_cast<double *>(base + 3 * ordinate_bytes),
                 reinterpret_cast<double *>(base),
                 reinterpret_cast<double *>(base + ordinate_bytes),
                 bytes,
                 bytes + maximum_rows,
                 bytes + 2 * maximum_rows,
                 nullptr,
                 -1,
                 count};
  if (choice != nullptr) {
    s.px = reinterpret_cast<double *>(base + 4 * ordinate_bytes);
    s.py = reinterpret_cast<double *>(base + 5 * ordinate_bytes);
    s.choice = bytes + 3 * maximum_rows;
  }
  RouteIo device_io{};
  device_io.has_z = has_z != 0;
  device_io.x = io->x;
  device_io.y = io->y;
  device_io.z = io->z;
  device_io.out_x = io->out_x;
  device_io.out_y = io->out_y;
  device_io.out_z = io->out_z;
  device_io.status = io->status;
  device_io.has_input_validity = io->input_validity != nullptr;
  device_io.has_output_validity = io->output_validity != nullptr;
  device_io.has_causes = causes != nullptr;
  if (io->input_validity != nullptr)
    device_io.input_validity = *io->input_validity;
  if (io->output_validity != nullptr)
    device_io.output_validity = *io->output_validity;
  if (causes != nullptr) device_io.causes = *causes;

  const unsigned blocks = blocks_for(count);
  auto launched = [&](const char *what) {
    const cudaError_t result = cugeo_proj_cuda_launch_result();
    if (result != cudaSuccess) return fail_runtime(message, capacity, what, result);
    return 0;
  };
  // Steps [first, first + n) on the rows of `s.candidate`.
  auto run_steps = [&](size_t first, size_t n) -> int {
    for (size_t k = first; k < first + n; ++k) {
      const cugeo_proj_device_route_step_v1 &step = steps[k];
      const cudaError_t inherited = cugeo_proj_cuda_launch_ready();
      if (inherited != cudaSuccess)
        return fail_inherited(message, capacity,
                            "pre-existing CUDA runtime error before route step",
                            inherited);
      switch (step.kind) {
        case CUGEO_PROJ_DEVICE_ROUTE_AXIS_SWAP_V1:
          route_axis_swap_kernel<<<blocks, kThreads, 0, stream>>>(step, s);
          break;
        case CUGEO_PROJ_DEVICE_ROUTE_UNIT_CONVERT_V1:
          route_unit_convert_kernel<<<blocks, kThreads, 0, stream>>>(step, s);
          break;
        case CUGEO_PROJ_DEVICE_ROUTE_VERTICAL_GRID_SHIFT_V1:
          route_vertical_grid_shift_kernel<<<blocks, kThreads, 0, stream>>>(
              step, grids, s);
          break;
        case CUGEO_PROJ_DEVICE_ROUTE_CARTESIAN_V1:
          route_cartesian_kernel<<<blocks, kThreads, 0, stream>>>(step, s);
          break;
        case CUGEO_PROJ_DEVICE_ROUTE_HELMERT_V1:
          route_helmert_kernel<<<blocks, kThreads, 0, stream>>>(step, s);
          break;
        case CUGEO_PROJ_DEVICE_ROUTE_REGION_V1:
          route_region_kernel<<<blocks, kThreads, 0, stream>>>(step, s);
          break;
        case CUGEO_PROJ_DEVICE_ROUTE_PUSH_V1:
          route_push_kernel<<<blocks, kThreads, 0, stream>>>(s);
          break;
        case CUGEO_PROJ_DEVICE_ROUTE_POP_V1:
          route_pop_kernel<<<blocks, kThreads, 0, stream>>>(s);
          break;
        case CUGEO_PROJ_DEVICE_ROUTE_PROJECTION_V1: {
          const uint32_t plan = step.parameters.projection.plan;
          if (plan >= projection_count)
            return fail(message, capacity, "invalid prepared route projection");
          const bool inverse =
              (step.flags & CUGEO_PROJ_DEVICE_ROUTE_STEP_INVERSE_V1) != 0;
          route_projection_input_kernel<<<blocks, kThreads, 0, stream>>>(
              !inverse, s);
          if (int error = launched("route projection input kernel launch"))
            return error;
          const cugeo_proj_buffer ordinate{sizeof(cugeo_proj_buffer), 0,
                                        nullptr, ordinate_bytes, 0,
                                        sizeof(double), count};
          cugeo_proj_buffer x = ordinate, y = ordinate;
          x.data = s.px;
          y.data = s.py;
          const cugeo_proj_status_buffer status{
              sizeof(cugeo_proj_status_buffer), 0, s.projection_status,
              maximum_rows, 0, 1, count};
          const cugeo_proj_transform_io projection_io{
              sizeof(cugeo_proj_transform_io), 0, x, y, x, y, nullptr, nullptr,
              status};
          int captured = 0;
          if (int error = cugeo_proj_cuda_enqueue(&projection_io,
                                                 &projections[plan], context,
                                                 stream_value, nullptr,
                                                 &captured, 0, 1, message, capacity))
            return error;
          route_projection_output_kernel<<<blocks, kThreads, 0, stream>>>(
              inverse, s);
          break;
        }
        default:
          return fail(message, capacity, "invalid prepared route step");
      }
      if (int error = launched("route step kernel launch")) return error;
    }
    return 0;
  };
  cudaError_t inherited = cugeo_proj_cuda_launch_ready();
  if (inherited != cudaSuccess)
    return fail_inherited(message, capacity,
                        "pre-existing CUDA runtime error before route load",
                        inherited);
  *submitted = 1;
  route_load_kernel<<<blocks, kThreads, 0, stream>>>(device_io, s);
  if (int error = launched("route load kernel launch")) return error;
  if (int error = run_steps(0, prefix_count)) return error;
  if (choice != nullptr) {
    inherited = cugeo_proj_cuda_launch_ready();
    if (inherited != cudaSuccess)
      return fail_inherited(message, capacity,
                          "pre-existing CUDA runtime error before route choice",
                          inherited);
    route_choose_kernel<<<blocks, kThreads, 0, stream>>>(*choice, s);
    if (int error = launched("route choice kernel launch")) return error;
    for (size_t k = 0; k < choice->segment_count; ++k) {
      s.candidate = static_cast<int>(k);
      if (int error = run_steps(choice->segments[k].first_step,
                                choice->segments[k].step_count))
        return error;
    }
    s.candidate = -1;
  }
  // Only a row's cause depends on PROJ's retry, so it runs only when the
  // caller collects causes.
  if (retry != nullptr && causes != nullptr) {
    const bool executable = choice != nullptr;
    for (int round = 1; round <= 3; ++round) {
      inherited = cugeo_proj_cuda_launch_ready();
      if (inherited != cudaSuccess)
        return fail_inherited(message, capacity,
                            "pre-existing CUDA runtime error before route retry",
                            inherited);
      route_retry_kernel<<<blocks, kThreads, 0, stream>>>(device_io, *retry,
                                                          round, executable, s);
      if (int error = launched("route retry kernel launch")) return error;
      if (!executable) continue;
      for (size_t k = 0; k < choice->segment_count; ++k) {
        s.candidate = static_cast<int>(k);
        if (int error = run_steps(choice->segments[k].first_step,
                                  choice->segments[k].step_count))
          return error;
      }
      s.candidate = -1;
      route_retry_settle_kernel<<<blocks, kThreads, 0, stream>>>(s);
      if (int error = launched("route retry settle kernel launch"))
        return error;
    }
  }
  inherited = cugeo_proj_cuda_launch_ready();
  if (inherited != cudaSuccess)
    return fail_inherited(message, capacity,
                        "pre-existing CUDA runtime error before route store",
                        inherited);
  route_store_kernel<<<blocks, kThreads, 0, stream>>>(device_io, s);
  if (int error = launched("route store kernel launch")) return error;
  if (io->output_validity != nullptr) {
    const size_t first = io->output_validity->bit_offset / 8;
    const size_t last = (io->output_validity->bit_offset + count + 7) / 8;
    inherited = cugeo_proj_cuda_launch_ready();
    if (inherited != cudaSuccess)
      return fail_inherited(
          message, capacity,
          "pre-existing CUDA runtime error before route validity", inherited);
    route_validity_kernel<<<blocks_for(last - first), kThreads, 0, stream>>>(
        device_io, s);
    if (int error = launched("route validity kernel launch")) return error;
  }
  return 0;
}

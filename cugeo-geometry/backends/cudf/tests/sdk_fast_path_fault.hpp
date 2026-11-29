// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// SDK failure boundary for live fast-path tests. Unarmed calls run the SDK;
// armed calls return a status without output, or override a real publication.
// An armed OtherGeometry index preparation publishes a real index over a copy
// of the requested regions under another identity. Include in exactly one
// translation unit of each executable.
#pragma once

#include "sdk_decode_cases.hpp"

#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace sdk_fast_path_fault {

enum class Entry { index, selected_index, classify, reduce };

struct Armed;
inline Armed* armed{};
inline void (*observe)(Entry, cugeo_geometry_cuda_status, cugeo_geometry_cuda_point_region_reduction_telemetry const*){};

struct Armed final {
  Entry entry;
  sdk_decode_fault::Fault const& fault;
  bool publish{};
  bool retry_capacity{};
  bool fired{};
  bool consumed{};

  Armed(Entry target, sdk_decode_fault::Fault const& failure,
        bool published = false, bool retry = false)
      : entry(target), fault(failure), publish(published), retry_capacity(retry) {
    if (armed != nullptr) std::abort();
    armed = this;
  }
  Armed(Armed const&) = delete;
  Armed& operator=(Armed const&) = delete;
  ~Armed() { armed = nullptr; }
};

// The next index preparation through `entry` prepares over a copy of the
// requested regions: the same rows and extent (cugeo_geometry_cuda_geometry_gather_device of
// every row) under identity {hi, hi + 1}, so the published index's key version
// is not the requested regions' identity. The copy lives until the injection
// ends.
struct OtherGeometry;
inline OtherGeometry* other_geometry{};

struct OtherGeometry final {
  Entry entry;
  std::uint64_t hi;
  cugeo_geometry_cuda_geometry* copy{};
  bool fired{};

  explicit OtherGeometry(Entry target, std::uint64_t identity = 0x0e7e5)
      : entry(target), hi(identity) {
    if (other_geometry != nullptr) std::abort();
    other_geometry = this;
  }
  OtherGeometry(OtherGeometry const&) = delete;
  OtherGeometry& operator=(OtherGeometry const&) = delete;
  ~OtherGeometry() {
    cugeo_geometry_cuda_geometry_release(copy);
    other_geometry = nullptr;
  }
};

inline void driver(CUresult status) {
  if (status != CUDA_SUCCESS) std::abort();
}

// Every row of `regions` gathered into a new geometry of `context` under
// identity {hi, hi + 1} with the regions' SRID and assurance.
inline cugeo_geometry_cuda_geometry* copy_under_identity(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* regions,
                                           std::uint64_t hi) {
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  CUcontext native{};
  std::int32_t ordinal = -1;
  if (cugeo_geometry_cuda_geometry_get_info(context, regions, &info, &diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS ||
      cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS)
    std::abort();
  std::vector<std::uint64_t> rows(info.rows);
  for (std::uint64_t row = 0; row < info.rows; ++row) rows[row] = row;
  driver(cuCtxPushCurrent(native));
  CUstream producer{};
  driver(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING));
  CUdeviceptr device_rows{};
  auto const bytes = rows.size() * sizeof(std::uint64_t);
  if (bytes != 0) {
    driver(cuMemAlloc(&device_rows, bytes));
    driver(cuMemcpyHtoDAsync(device_rows, rows.data(), bytes, producer));
  }
  auto gather = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
  gather.count = rows.size();
  gather.rows = reinterpret_cast<std::uint64_t const*>(device_rows);
  gather.rows_bytes = bytes;
  gather.identity = info.identity;
  gather.identity.hi = gather.identity.assurance_hi = hi;
  gather.identity.lo = gather.identity.assurance_lo = hi + 1;
  gather.cuda_context = native;
  gather.producer_stream = producer;
  gather.device_ordinal = ordinal;
  cugeo_geometry_cuda_geometry* copy{};
  auto const status = cugeo_geometry_cuda_geometry_gather_device(context, &regions, 1, &gather, &copy,
                                                   nullptr, &diagnostic);
  driver(cuStreamSynchronize(producer));
  if (device_rows != 0) driver(cuMemFree(device_rows));
  driver(cuStreamDestroy(producer));
  CUcontext popped{};
  driver(cuCtxPopCurrent(&popped));
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) std::abort();
  return copy;
}

// The regions the armed preparation through `entry` runs over: a copy under
// another identity once, else `regions`.
inline cugeo_geometry_cuda_geometry* regions_for(Entry entry, cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* regions) {
  auto* injection = other_geometry;
  if (injection == nullptr || injection->entry != entry || injection->fired) return regions;
  injection->fired = true;
  injection->copy = copy_under_identity(context, regions, injection->hi);
  return injection->copy;
}

template <class Handle, class Forward>
cugeo_geometry_cuda_status call(Entry entry, Handle** output, cugeo_geometry_cuda_diagnostic* diagnostic,
                  std::uint64_t rows, Forward&& forward) {
  auto* injection = armed;
  if (injection == nullptr || injection->entry != entry || injection->consumed)
    return forward();
  injection->fired = true;
  injection->consumed = !injection->retry_capacity ||
                        injection->fault.status != CUGEO_GEOMETRY_CUDA_CAPACITY || rows <= 1;
  if (injection->publish) {
    if (forward() != CUGEO_GEOMETRY_CUDA_SUCCESS || *output == nullptr) std::abort();
  } else {
    *output = nullptr;
  }
  diagnostic->status = injection->fault.status;
  std::snprintf(diagnostic->message, sizeof(diagnostic->message), "%s",
                injection->fault.message);
  return injection->fault.status;
}

}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_index_prepare(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry, cugeo_geometry_cuda_group_keys const* keys,
    cugeo_geometry_cuda_index** output, cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
  using Function = decltype(&cugeo_geometry_cuda_index_prepare);
  static auto const forward = cugeo::geometry::cuda::test_support::next_symbol<Function>("cugeo_geometry_cuda_index_prepare");
  auto* const regions = sdk_fast_path_fault::regions_for(sdk_fast_path_fault::Entry::index, context, geometry);
  return sdk_fast_path_fault::call(sdk_fast_path_fault::Entry::index, output, diagnostic, 0,
                                  [&] { return forward(context, regions, keys, output, stats, diagnostic); });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_index_prepare_selected(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry, cugeo_geometry_cuda_result* selection,
    cugeo_geometry_cuda_group_keys const* keys, cugeo_geometry_cuda_index** output,
    cugeo_geometry_cuda_selected_index_telemetry* telemetry, cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
  using Function = decltype(&cugeo_geometry_cuda_index_prepare_selected);
  static auto const forward = cugeo::geometry::cuda::test_support::next_symbol<Function>("cugeo_geometry_cuda_index_prepare_selected");
  auto* const regions =
      sdk_fast_path_fault::regions_for(sdk_fast_path_fault::Entry::selected_index, context, geometry);
  return sdk_fast_path_fault::call(sdk_fast_path_fault::Entry::selected_index, output, diagnostic, 0,
      [&] { return forward(context, regions, selection, keys, output, telemetry, stats, diagnostic); });
}

#define SDK_FAST_PATH_FAULT_ENTRY(NAME, DESCRIPTOR, ENTRY)                                      \
  extern "C" cugeo_geometry_cuda_status NAME(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,                  \
                               cugeo_geometry_cuda_index* index, DESCRIPTOR const* descriptor,              \
                               cugeo_geometry_cuda_result** output,                                         \
                               cugeo_geometry_cuda_point_region_reduction_telemetry* telemetry,              \
                               cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {             \
    using Function = decltype(&NAME);                                                          \
    static auto const forward = cugeo::geometry::cuda::test_support::next_symbol<Function>(#NAME);        \
    auto const status = sdk_fast_path_fault::call(sdk_fast_path_fault::Entry::ENTRY, output, diagnostic, \
        descriptor->spatial.left_count, [&] {                                                  \
          return forward(context, points, index, descriptor, output, telemetry, stats, diagnostic); \
        });                                                                                   \
    if (sdk_fast_path_fault::observe != nullptr)                                               \
      sdk_fast_path_fault::observe(sdk_fast_path_fault::Entry::ENTRY, status, telemetry);       \
    return status;                                                                            \
  }

SDK_FAST_PATH_FAULT_ENTRY(cugeo_geometry_cuda_classify_prepared_point_regions_device,
                         cugeo_geometry_cuda_cuda_point_region_classification_desc, classify)
SDK_FAST_PATH_FAULT_ENTRY(cugeo_geometry_cuda_reduce_prepared_point_regions_device,
                         cugeo_geometry_cuda_cuda_point_region_reduction_desc, reduce)
#undef SDK_FAST_PATH_FAULT_ENTRY

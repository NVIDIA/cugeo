// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Preloaded by the live SQL test. Count SDK reads/waits in extraction and
// inspections of its outputs; exclude unrelated input and join operations.
// One query thread per process.
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"
#include "cugeo_geometry_cuda_test_support/stream_recorder.hpp"
#include <algorithm>
#include <array>
#include <vector>

namespace {
using namespace cugeo::geometry::cuda::test_support;
// Extractions; extraction reads/waits/bytes; inspection reads/waits/bytes;
// extraction count at first inspection.
std::array<uint64_t, 8> counts{};
std::vector<cugeo_geometry_cuda_geometry*> outputs;

template<class Call>
cugeo_geometry_cuda_status observed(size_t first, Call&& call) {
  const auto before = device_to_host_copies();
  const auto waits = blocking_host_waits();
  const auto status = call();
  const auto copies = device_to_host_copies() - before;
  counts[first] += copies.copies;
  counts[first + 1] += blocking_host_waits() - waits;
  counts[first + 2] += copies.bytes;
  return status;
}
}

extern "C" __attribute__((visibility("default")))
void cugeo_geometry_cudf_test_extraction_readbacks(uint64_t* result, bool reset) {
  if (reset) { counts = {}; outputs.clear(); }
  std::copy(counts.begin(), counts.end(), result);
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_collection_extract_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* input,
    const cugeo_geometry_cuda_cuda_geometry_collection_extract_desc* request,
    cugeo_geometry_cuda_geometry** output, cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
  static const auto real = next_symbol<decltype(&cugeo_geometry_cuda_geometry_collection_extract_device)>(
      "cugeo_geometry_cuda_geometry_collection_extract_device");
  ++counts[0];
  const auto status = observed(1, [&] { return real(context, input, request, output, stats, diagnostic); });
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) outputs.push_back(*output);
  return status;
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_get_info(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry, cugeo_geometry_cuda_geometry_info* info,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
  static const auto real = next_symbol<decltype(&cugeo_geometry_cuda_geometry_get_info)>("cugeo_geometry_cuda_geometry_get_info");
  if (std::find(outputs.begin(), outputs.end(), geometry) == outputs.end())
    return real(context, geometry, info, diagnostic);
  if (counts[7] == 0) counts[7] = counts[0];
  return observed(4, [&] { return real(context, geometry, info, diagnostic); });
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "filegdb_spans.hpp"
#include "cuda_failure.hpp"

#include <cuda_runtime.h>
#include <rmm/exec_policy.hpp>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

namespace cugeo::geometry::cudf::detail::filegdb {
namespace {
struct PackSpans {
  ValueSpan const* spans;
  std::uint64_t* offsets;
  std::uint64_t* lengths;
  unsigned* mask;
  __device__ void operator()(std::uint64_t row) const {
    auto value = spans[row];
    offsets[row] = value.offset;
    lengths[row] = value.bytes;
    if (value.valid) atomicOr(mask + row / 32, 1u << (row % 32));
  }
};
}

GeometrySpans geometry_spans(ValueSpan const* spans, std::uint64_t rows,
                             ::cuda::stream_ref stream,
                             rmm::device_async_resource_ref resource) {
  GeometrySpans result{rmm::device_buffer{rows * 8, stream, resource},
                       rmm::device_buffer{rows * 8, stream, resource},
                       rmm::device_buffer{((rows + 31) / 32) * 4, stream, resource}};
  if (!rows) return result;
  require_cuda(cudaMemsetAsync(result.validity.data(), 0, result.validity.size(), stream.get()),
               "FileGDB geometry validity clear");
  auto* offsets = static_cast<std::uint64_t*>(result.offsets.data());
  auto* lengths = static_cast<std::uint64_t*>(result.lengths.data());
  auto* mask = static_cast<unsigned*>(result.validity.data());
  thrust::for_each_n(rmm::exec_policy_nosync(stream, resource),
      thrust::make_counting_iterator(std::uint64_t{}), rows, PackSpans{spans, offsets, lengths, mask});
  require_cuda(cudaGetLastError(), "FileGDB geometry span packing");
  return result;
}
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_join_search.hpp"

#include "cuda_failure.hpp"

#include <cub/device/device_find.cuh>
#include <cub/device/device_for.cuh>
#include <cudf/utilities/bit.hpp>
#include <thrust/iterator/counting_iterator.h>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

cudaStream_t raw(::cuda::stream_ref stream) noexcept { return stream.get(); }

struct CrossPair final {
  std::uint64_t begin;
  std::uint64_t rights;
  std::int32_t* left;
  std::int32_t* right;
  __device__ void operator()(std::int32_t i) const {
    auto const pair = begin + static_cast<std::uint64_t>(i);
    left[i] = static_cast<std::int32_t>(pair / rights);
    right[i] = static_cast<std::int32_t>(pair % rights);
  }
};

// A BOOL8 row IS TRUE. The payload of a NULL row is unspecified and never
// read.
struct IsTrue final {
  std::uint8_t const* values;
  ::cudf::bitmask_type const* valid;
  ::cudf::size_type offset;
  __device__ bool operator()(std::int32_t i) const {
    if (valid != nullptr && !::cudf::bit_is_set(valid, offset + i)) return false;
    return values[i] != 0;
  }
};

IsTrue is_true(::cudf::column_view flags) {
  return IsTrue{flags.data<std::uint8_t>(), flags.nullable() ? flags.null_mask() : nullptr,
                flags.offset()};
}

struct AndInto final {
  std::uint8_t* keep;
  IsTrue holds;
  __device__ void operator()(std::int32_t i) const {
    if (!holds(i)) keep[i] = 0;
  }
};

template <typename Predicate>
void find_first(Predicate predicate, ::cudf::size_type count, std::int32_t* first,
                rmm::device_buffer& scratch, ::cuda::stream_ref stream,
                rmm::device_async_resource_ref mr, char const* what) {
  auto const rows = thrust::make_counting_iterator(std::int32_t{0});
  std::size_t bytes{};
  require_cuda(cub::DeviceFind::FindIf(nullptr, bytes, rows, first, predicate, count, raw(stream)),
               what);
  if (bytes > scratch.size()) scratch = rmm::device_buffer(bytes, stream, mr);
  require_cuda(
      cub::DeviceFind::FindIf(scratch.data(), bytes, rows, first, predicate, count, raw(stream)),
      what);
}

}

void cross_pair_positions(std::uint64_t begin, std::uint64_t rights, ::cudf::size_type count,
                          std::int32_t* left, std::int32_t* right, ::cuda::stream_ref stream) {
  if (count == 0) return;
  require_cuda(cub::DeviceFor::Bulk(count, CrossPair{begin, rights, left, right}, raw(stream)),
               "form spatial join search pairs");
}

void and_into(std::uint8_t* keep, ::cudf::column_view mask, ::cuda::stream_ref stream) {
  if (mask.size() == 0) return;
  require_cuda(cub::DeviceFor::Bulk(mask.size(), AndInto{keep, is_true(mask)}, raw(stream)),
               "fold spatial join search residual");
}

void first_set(::cudf::column_view flags, std::int32_t* first, rmm::device_buffer& scratch,
               ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  find_first(is_true(flags), flags.size(), first, scratch, stream, mr, "find first set row");
}

}

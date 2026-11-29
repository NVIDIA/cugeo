// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudf_compat.hpp"

#include "cuda_exhaustion.hpp"
#include "cuda_failure.hpp"

#include <cudf/null_mask.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/error.hpp>

#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail::cudf_compat {

void initialize_mask_padding(rmm::device_buffer& mask, ::cudf::size_type rows,
                             ::cuda::stream_ref stream) {
  auto const logical_bytes =
      static_cast<std::size_t>(::cudf::num_bitmask_words(rows)) * sizeof(::cudf::bitmask_type);
  if (logical_bytes < mask.size()) {
    require_cuda(cudaMemsetAsync(static_cast<std::uint8_t*>(mask.data()) + logical_bytes, 0,
                                 mask.size() - logical_bytes, stream.get()),
                 "initialize validity mask allocation padding");
  }
}

namespace {

// libcudf sizes and retrieves hash joins with CUB algorithms that take their
// scratch from the stream's memory resource through an execution environment.
// CUB reports a failed scratch allocation there as cudaErrorMemoryAllocation,
// which libcudf throws as ::cudf::cuda_error; a device pool installed as the
// RMM current device resource reports its exhaustion as ::cuda::cuda_error.
// Both are rethrown as rmm::out_of_memory, the exception the spill, retry and
// split paths catch.
template <class Join>
auto allocation_failure_as_out_of_memory(Join&& join) {
  try {
    return join();
  } catch (::cudf::cuda_error const& error) {
    if (!cuda_out_of_memory(error)) throw;
    throw rmm::out_of_memory{error.what()};
  } catch (::cuda::cuda_error const& error) {
    if (!cuda_out_of_memory(error)) throw;
    throw rmm::out_of_memory{error.what()};
  }
}

}

inner_join_count::inner_join_count(::cudf::hash_join const& table, ::cudf::table_view const& probe,
                                   ::cuda::stream_ref stream)
    : table_(table),
      stream_(stream),
      probe_(probe),
      size_(allocation_failure_as_out_of_memory(
          [&] { return table.inner_join_size(probe, stream); })) {}

join_pairs inner_join_count::retrieve(rmm::device_async_resource_ref output) const {
  return allocation_failure_as_out_of_memory(
      [&] { return table_.inner_join(probe_, size_, stream_, output); });
}

join_pairs inner_join(::cudf::table_view const& left, ::cudf::table_view const& right,
                      ::cudf::null_equality nulls, ::cuda::stream_ref stream,
                      rmm::device_async_resource_ref resource) {
  return allocation_failure_as_out_of_memory(
      [&] { return ::cudf::inner_join(left, right, nulls, stream, resource); });
}

distinct_index::distinct_index(::cudf::table_view const& build, ::cuda::stream_ref stream,
                               rmm::device_async_resource_ref resource) {
  join_ = allocation_failure_as_out_of_memory([&] {
    return std::make_unique<::cudf::distinct_hash_join>(build, ::cudf::null_equality::EQUAL, 0.5,
                                                      stream, resource);
  });
}

std::unique_ptr<rmm::device_uvector<::cudf::size_type>> distinct_index::find(
    ::cudf::table_view const& probe, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref output) const {
  return allocation_failure_as_out_of_memory(
      [&] { return join_->left_join(probe, stream, output); });
}

}

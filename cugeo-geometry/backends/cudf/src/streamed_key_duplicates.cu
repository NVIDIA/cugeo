// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "streamed_key_duplicates.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"

#include <cudf/hashing.hpp>
#include <cudf/replace.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/traits.hpp>

#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include <cuda_runtime_api.h>

#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

struct Membership final {
  std::int64_t const* keys{};
  ::cudf::bitmask_type const* mask{};
  ::cudf::size_type offset{};
  std::int64_t const* set{};
  std::size_t set_size{};
  bool null_member{};
  __device__ std::uint8_t operator()(::cudf::size_type row) const
  {
    if (mask != nullptr && !::cudf::bit_is_set(mask, offset + row)) {
      return null_member ? 1 : 0;
    }
    return thrust::binary_search(thrust::seq, set, set + set_size, keys[row])
               ? 1
               : 0;
  }
};

bool is_integer_representation(::cudf::data_type type) noexcept
{
  return ::cudf::is_integral(type) || ::cudf::is_chrono(type) ||
         type.id() == ::cudf::type_id::DECIMAL32 ||
         type.id() == ::cudf::type_id::DECIMAL64;
}

// The same fixed-width payload, mask and offset viewed as another integer
// type of the same width.
::cudf::column_view reinterpret_as(::cudf::column_view const& column,
                                 ::cudf::type_id type)
{
  return {::cudf::data_type{type}, column.size(), column.head(),
          column.null_mask(), column.null_count(), column.offset()};
}

}

void mark_members(::cudf::column_view const& keys,
                  ::cuda::std::span<std::int64_t const> sorted_set,
                  bool null_member, ::cuda::std::span<std::uint8_t> flags,
                  ::cuda::stream_ref stream)
{
  if (keys.type().id() != ::cudf::type_id::INT64 || keys.offset() < 0 ||
      flags.size() != static_cast<std::size_t>(keys.size()) ||
      (!sorted_set.empty() && sorted_set.data() == nullptr)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "streamed key membership");
  }
  if (keys.size() == 0) return;
  thrust::transform(
      thrust::cuda::par_nosync.on(stream.get()),
      thrust::make_counting_iterator(::cudf::size_type{0}),
      thrust::make_counting_iterator(keys.size()), flags.data(),
      Membership{keys.data<std::int64_t>(),
                 keys.nullable() ? keys.null_mask() : nullptr, keys.offset(),
                 sorted_set.data(), sorted_set.size(), null_member});
  require_cuda(cudaGetLastError(), "mark streamed key members");
}

GroupKeyRowIds::GroupKeyRowIds(::cudf::table_view const& keys,
                               ::cuda::stream_ref stream,
                               rmm::device_async_resource_ref resource)
{
  if (keys.num_columns() == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "streamed group key row ids");
  }
  if (keys.num_columns() == 1) {
    auto const& column = keys.column(0);
    auto const type = column.type();
    if (is_integer_representation(type) && ::cudf::size_of(type) == 8) {
      view_ = reinterpret_as(column, ::cudf::type_id::INT64);
      return;
    }
    if (is_integer_representation(type)) {
      // Narrower integers widen through their same-width integer type, so
      // chrono and decimal payloads keep their exact values.
      auto const bits = ::cudf::size_of(type);
      auto const integer =
          bits == 1   ? ::cudf::type_id::INT8
          : bits == 2 ? ::cudf::type_id::INT16
                      : ::cudf::type_id::INT32;
      auto const source = ::cudf::is_integral(type)
                              ? column
                              : reinterpret_as(column, integer);
      owned_ = ::cudf::cast(source, ::cudf::data_type{::cudf::type_id::INT64},
                          stream, resource);
      view_ = owned_->view();
      return;
    }
  }
  // libcudf groups NaN with NaN and -0.0 with +0.0, but its row hash only
  // canonicalizes NaN, so floating keys are normalized first.
  std::vector<std::unique_ptr<::cudf::column>> normalized;
  std::vector<::cudf::column_view> columns;
  for (auto const& column : keys) {
    if (::cudf::is_floating_point(column.type())) {
      normalized.push_back(
          ::cudf::normalize_nans_and_zeros(column, stream, resource));
      columns.push_back(normalized.back()->view());
    } else {
      columns.push_back(column);
    }
  }
  owned_ = ::cudf::hashing::xxhash_64(::cudf::table_view{columns},
                                    ::cudf::DEFAULT_HASH_SEED, stream, resource);
  if (owned_->type().id() != ::cudf::type_id::UINT64 || owned_->nullable()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "streamed group key row hash");
  }
  view_ = reinterpret_as(owned_->view(), ::cudf::type_id::INT64);
  hashed_ = true;
}

}

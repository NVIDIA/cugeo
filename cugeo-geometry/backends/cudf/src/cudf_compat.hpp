// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Resource arguments cover only allocations for which libcudf accepts a resource;
// other temporaries use RMM's current resource. Ordered-search policy vectors
// have static lifetime because asynchronous copies can outlive the call.

#include <cudf/copying.hpp>
#include <cudf/join/distinct_hash_join.hpp>
#include <cudf/join/filtered_join.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/join/mark_join.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#if !defined(CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING)
#error "CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING must be defined by the build"
#endif

namespace cugeo::geometry::cudf::detail::cudf_compat {

// Clear allocation padding beyond the mask's logical words on its producer stream.
void initialize_mask_padding(rmm::device_buffer& mask, ::cudf::size_type rows,
                             ::cuda::stream_ref stream);

[[nodiscard]] inline std::unique_ptr<::cudf::table> gather(
    ::cudf::table_view const& source, ::cudf::column_view const& gather_map,
    ::cudf::out_of_bounds_policy bounds, ::cudf::negative_index_policy negative,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref output,
    rmm::device_async_resource_ref temporary)
{
  return ::cudf::gather(source, gather_map, bounds, negative, stream,
                      ::cudf::memory_resources{output, temporary});
}

[[nodiscard]] inline std::unique_ptr<::cudf::table> apply_retention_mask(
    ::cudf::table_view const& input, ::cudf::column_view const& retention_mask,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref output)
{
  return ::cudf::apply_retention_mask(input, retention_mask, stream, output);
}

[[nodiscard]] inline std::unique_ptr<::cudf::mark_join> make_mark_join(
    ::cudf::table_view const& build, ::cudf::null_equality nulls,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
{
  return std::make_unique<::cudf::mark_join>(build, nulls, ::cudf::join_prefilter::NO,
                                           stream, resource);
}

[[nodiscard]] inline std::unique_ptr<::cudf::filtered_join> make_filtered_join(
    ::cudf::table_view const& build, ::cudf::null_equality nulls,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
{
  return std::make_unique<::cudf::filtered_join>(build, nulls, stream, resource);
}

// Strict multikey sorting requires nonnested keys.
[[nodiscard]] inline std::unique_ptr<::cudf::column> sorted_order(
    ::cudf::table_view const& keys, std::vector<::cudf::order> const& directions,
    std::vector<::cudf::null_order> const& null_precedence,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref output,
    rmm::device_async_resource_ref temporary)
{
#if CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING
  if (keys.num_columns() < 2) {
    return ::cudf::sorted_order(keys, directions, null_precedence, stream, output);
  }
  return ::cudf::sorted_order_with_resources(
      keys, directions, null_precedence, stream,
      ::cudf::memory_resources{output, temporary});
#else
  (void)temporary;
  return ::cudf::sorted_order(keys, directions, null_precedence, stream, output);
#endif
}

namespace search_policy {

// One ascending key's policy vectors: static const, so every value libcudf
// reads from them is the one written here, whenever its stream reads it.
inline std::vector<::cudf::order> const& ascending() {
  static std::vector<::cudf::order> const policy{::cudf::order::ASCENDING};
  return policy;
}

inline std::vector<::cudf::null_order> const& nulls(::cudf::null_order order) {
  static std::vector<::cudf::null_order> const before{::cudf::null_order::BEFORE};
  static std::vector<::cudf::null_order> const after{::cudf::null_order::AFTER};
  return order == ::cudf::null_order::BEFORE ? before : after;
}

}

// ::cudf::lower_bound and ::cudf::upper_bound of each row of `needles` in
// `haystack`, one key column sorted ascending with its nulls placed by
// `nulls`: INT32 positions in [0, haystack rows], from `output`, enqueued on
// `stream`. The order and null-order vectors libcudf receives are static
// const, so they are alive and unchanged whenever libcudf or its stream reads
// them. Throws ::cudf::logic_error unless `haystack` has one column.
[[nodiscard]] inline std::unique_ptr<::cudf::column> ascending_lower_bound(
    ::cudf::table_view const& haystack, ::cudf::table_view const& needles, ::cudf::null_order nulls,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref output)
{
  return ::cudf::lower_bound(haystack, needles, search_policy::ascending(),
                           search_policy::nulls(nulls), stream, output);
}

[[nodiscard]] inline std::unique_ptr<::cudf::column> ascending_upper_bound(
    ::cudf::table_view const& haystack, ::cudf::table_view const& needles, ::cudf::null_order nulls,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref output)
{
  return ::cudf::upper_bound(haystack, needles, search_policy::ascending(),
                           search_policy::nulls(nulls), stream, output);
}

// Pair positions of an inner join: [probe (left) rows, build (right) rows].
using join_pairs = std::pair<std::unique_ptr<rmm::device_uvector<::cudf::size_type>>,
                             std::unique_ptr<rmm::device_uvector<::cudf::size_type>>>;

// The inner-join pairs of `probe` against the build rows of `table`: counted
// on construction, retrieved on request. Every allocation failure on this
// path raises rmm::out_of_memory. `table` and the columns `probe` views
// outlive this object.
class inner_join_count final {
 public:
  // Synchronizes `stream`.
  inner_join_count(::cudf::hash_join const& table, ::cudf::table_view const& probe,
                   ::cuda::stream_ref stream);

  [[nodiscard]] std::size_t size() const noexcept { return size_; }

  // The pairs in unspecified order, as positions in `probe` and in the build
  // table, allocated from `output` on the construction stream.
  [[nodiscard]] join_pairs retrieve(rmm::device_async_resource_ref output) const;

 private:
  ::cudf::hash_join const& table_;
  ::cuda::stream_ref stream_;
  ::cudf::table_view probe_;
  std::size_t size_{};
};

// The pairs of ::cudf::inner_join(left, right, nulls): positions in `left` and
// in `right`, in unspecified order, allocated from `resource`. Every
// allocation failure raises rmm::out_of_memory.
[[nodiscard]] join_pairs inner_join(::cudf::table_view const& left, ::cudf::table_view const& right,
                                    ::cudf::null_equality nulls, ::cuda::stream_ref stream,
                                    rmm::device_async_resource_ref resource);

// A ::cudf::distinct_hash_join over `build`, whose rows must be distinct with
// NULL keys equal (null_equality::EQUAL), for finding each probe row's build
// row; its hash table comes from `resource` and lives as long as this object.
// Every allocation failure raises rmm::out_of_memory. The columns `build`
// views outlive this object.
class distinct_index final {
 public:
  distinct_index(::cudf::table_view const& build, ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref resource);

  // For each row of `probe` (the build's column types), its build row or
  // ::cudf::JoinNoMatch: INT32 from `output`, enqueued on `stream`. Its
  // temporaries come from the RMM current device resource.
  [[nodiscard]] std::unique_ptr<rmm::device_uvector<::cudf::size_type>> find(
      ::cudf::table_view const& probe, ::cuda::stream_ref stream,
      rmm::device_async_resource_ref output) const;

 private:
  std::unique_ptr<::cudf::distinct_hash_join> join_;
};

}

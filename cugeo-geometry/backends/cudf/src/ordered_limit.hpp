// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"

#include <cudf/types.hpp>

#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <span>

namespace cudf {
class column;
class table;
class table_view;
}

namespace cugeo::geometry::cudf::detail {

// Resolved physical TopK request for a canonical Sort followed immediately by
// Limit. Semantic planning owns the ordered field IDs; native recognition must
// resolve each ID to its column ordinal without changing order, direction,
// NULL placement, or limit. The whole values row is gathered, so non-ordering
// output/grouping columns are preserved without assuming a functional
// dependency between them and an ordering key.
struct OrderedLimitKey final {
  std::uint32_t field_id{};
  ::cudf::size_type column_index{};
  ::cudf::order direction{::cudf::order::ASCENDING};
  ::cudf::null_order null_precedence{::cudf::null_order::BEFORE};
};

struct OrderedLimitRequest final {
  ::cudf::table_view const* values{};
  std::span<OrderedLimitKey const> keys{};
  std::uint64_t limit{};
  // Selects the audited multi-column sort entry point whose output and
  // temporary allocations both use the query resource bundle.
  bool require_explicit_resources{};
};

struct OrderedLimitPreflight final {
  ::cudf::size_type input_rows{};
  ::cudf::size_type output_rows{};
  ::cudf::size_type key_count{};
};

[[nodiscard]] OrderedLimitPreflight
preflight_ordered_limit(OrderedLimitRequest const& request);

// Positions (INT32, not nullable) of the first min(input rows, limit) rows of
// the request's values in key order, by a sort of the keys.
[[nodiscard]] std::unique_ptr<::cudf::column>
ordered_limit_rows(OrderedLimitRequest const& request,
                   ::cuda::stream_ref execution_stream,
                   rmm::device_async_resource_ref query_resource);

// Returns an owned, zero-offset libcudf table with min(input rows, limit)
// rows. Ordering always executes, including when the limit does not truncate,
// because no upstream relation order is semantically significant.
[[nodiscard]] std::unique_ptr<::cudf::table>
execute_ordered_limit(OrderedLimitRequest const& request,
                      ::cuda::stream_ref execution_stream,
                      rmm::device_async_resource_ref query_resource);

}

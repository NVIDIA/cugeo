// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ordered_limit.hpp"

#include "cudf_compat.hpp"
#include "validity_aware_views.hpp"

#include <cudf/column/column.hpp>
#include <cudf/copying.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

namespace cugeo::geometry::cudf::detail {

OrderedLimitPreflight preflight_ordered_limit(
    OrderedLimitRequest const& request)
{
  if (request.values == nullptr || request.values->num_columns() == 0 ||
      request.keys.empty() ||
      (request.require_explicit_resources && request.keys.size() < 2)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "ordered limit input or keys");
  }
  if (request.keys.size() >
      static_cast<std::size_t>(std::numeric_limits<::cudf::size_type>::max())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "ordered limit key count");
  }
  for (auto const& key : request.keys) {
    if (key.column_index < 0 ||
        key.column_index >= request.values->num_columns()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "ordered limit key column");
    }
  }
  auto const output_rows = std::min<std::uint64_t>(
      static_cast<std::uint64_t>(request.values->num_rows()), request.limit);
  return {request.values->num_rows(),
          static_cast<::cudf::size_type>(output_rows),
          static_cast<::cudf::size_type>(request.keys.size())};
}

std::unique_ptr<::cudf::column> ordered_limit_rows(
    OrderedLimitRequest const& request, ::cuda::stream_ref execution_stream,
    rmm::device_async_resource_ref query_resource)
{
  auto const checked = preflight_ordered_limit(request);
  std::vector<::cudf::column_view> key_columns;
  std::vector<::cudf::order> directions;
  std::vector<::cudf::null_order> null_precedence;
  key_columns.reserve(request.keys.size());
  directions.reserve(request.keys.size());
  null_precedence.reserve(request.keys.size());
  for (auto const& key : request.keys) {
    key_columns.push_back(
        operation_validity_aware_view(
            request.values->column(key.column_index)));
    directions.push_back(key.direction);
    null_precedence.push_back(key.null_precedence);
  }
  auto const ordering_keys = ::cudf::table_view{key_columns};
#if CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING
  auto order = request.require_explicit_resources
                   ? cudf_compat::sorted_order(
                         ordering_keys, directions, null_precedence,
                         execution_stream, query_resource, query_resource)
                   : ::cudf::sorted_order(ordering_keys, directions,
                                        null_precedence, execution_stream,
                                        query_resource);
#else
  auto order = cudf_compat::sorted_order(ordering_keys, directions, null_precedence,
                                         execution_stream, query_resource, query_resource);
#endif
  if (order == nullptr || order->size() != checked.input_rows ||
      order->nullable()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "ordered limit row order contract");
  }
  if (checked.output_rows == checked.input_rows) return order;
  auto const top_order = ::cudf::slice(
      order->view(), {0, checked.output_rows}, execution_stream);
  if (top_order.size() != 1 || top_order.front().size() != checked.output_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "ordered limit sliced row order contract");
  }
  return std::make_unique<::cudf::column>(top_order.front(), execution_stream,
                                        query_resource);
}

std::unique_ptr<::cudf::table> execute_ordered_limit(
    OrderedLimitRequest const& request, ::cuda::stream_ref execution_stream,
    rmm::device_async_resource_ref query_resource)
{
  auto const rows =
      ordered_limit_rows(request, execution_stream, query_resource);
  std::vector<::cudf::column_view> gathered_columns;
  gathered_columns.reserve(
      static_cast<std::size_t>(request.values->num_columns()));
  for (auto const& column : *request.values) {
    gathered_columns.push_back(operation_validity_aware_view(column));
  }
  auto const gathered_values = ::cudf::table_view{gathered_columns};
  auto output = cudf_compat::gather(
      gathered_values, rows->view(),
      ::cudf::out_of_bounds_policy::DONT_CHECK,
      ::cudf::negative_index_policy::NOT_ALLOWED, execution_stream,
      query_resource, query_resource);
  if (output == nullptr ||
      output->num_columns() != request.values->num_columns() ||
      output->num_rows() != rows->size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "ordered limit result shape");
  }
  return output;
}

}

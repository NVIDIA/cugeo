// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "parquet_decimal.hpp"

#include "api_boundary.hpp"

#include <cudf/types.hpp>

#include <utility>

namespace cugeo::geometry::cudf::detail {

std::unique_ptr<::cudf::column> normalize_parquet_decimal_order_key(
    std::unique_ptr<::cudf::column> column, ParquetDecimal expected) {
  if (!parquet_decimal_rep_fits_int64(expected) || !column ||
      column->type().id() != ::cudf::type_id::DECIMAL64 ||
      column->type().scale() != -expected.scale || column->num_children() != 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                      "Parquet decimal ordering-key normalization contract");
  auto const size = column->size();
  auto const null_count = column->null_count();
  auto contents = column->release();
  if (!contents.data || !contents.null_mask)
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                      "Parquet decimal ordering-key normalization ownership");
  return std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT64}, size,
      std::move(*contents.data), std::move(*contents.null_mask), null_count,
      std::move(contents.children));
}

}

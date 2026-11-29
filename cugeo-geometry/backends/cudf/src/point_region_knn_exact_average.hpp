// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include <cudf/column/column.hpp>

#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail::point_region_knn_average {

class ExactAverageRuns final {
 public:
  // The side buffer lives in `resource` (compaction reallocates it from the
  // scratch resource of the append that triggers it).
  ExactAverageRuns(std::size_t groups, ::cuda::stream_ref stream,
                   rmm::device_async_resource_ref resource);

  // Adds values[i] to group labels[i] (i < rows) and counts[labels[i]] += 1.
  // A label outside [0, groups) sets *status to the invalid-state code and
  // throws CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE.
  void append(std::int32_t const* labels, double const* values,
              std::size_t rows, double* counts, std::uint32_t* status,
              ::cuda::stream_ref stream, rmm::device_async_resource_ref scratch);

  // Drops every value (the counts are the caller's to reset).
  void clear() noexcept { rows_ = compacted_ = 0; }

  // The AVG of every group (FLOAT64, `groups` rows; 0 for a group without
  // values). counts: the per-group value counts append maintained. Throws
  // CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE when a group's exact sum rounds past DBL_MAX.
  [[nodiscard]] std::unique_ptr<::cudf::column> averages(
      double const* counts, ::cuda::stream_ref stream,
      rmm::device_async_resource_ref scratch) const;

 private:
  void reserve(std::size_t rows, ::cuda::stream_ref stream,
               rmm::device_async_resource_ref scratch);

  std::size_t groups_;
  rmm::device_buffer keys_;
  rmm::device_buffer digits_;
  std::size_t rows_{};
  std::size_t compacted_{};
};

// averages[i] = all[selected[i]] for i < count, where `all` is
// ExactAverageRuns::averages. A selected group without values sets *status
// to the missing-value code and leaves its output unchanged; a group outside
// [0, groups) sets the invalid-state code.
void select_exact_averages(double const* all, double const* counts,
                           std::uint64_t groups, std::int32_t const* selected,
                           std::uint64_t count, double* averages,
                           std::uint32_t* status, ::cuda::stream_ref stream);

}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_region_index.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/column/column.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

class IndexedResiduals final {
 public:
  // `residuals`: the join's residual conjuncts; `point_reads_left`: the
  // join's Point operand reads the left input; `left_fields`: the left
  // input's field count.
  IndexedResiduals(StagePlan const& plan, std::vector<std::size_t> const& residuals,
                   bool point_reads_left, std::size_t left_fields);

  // Prepares one run: checks which of the run's residuals, `residuals` in
  // the run's qual order, the index can serve over `point_input` and
  // `regions` (prepared over `region_geometry` of `region_input`). Returns
  // the others in that order, which the caller must still evaluate per pair
  // in this run. `pair_bound` bounds the pairs one classification slice
  // holds.
  [[nodiscard]] std::vector<std::size_t> const& prepare_run(
      Env& env, std::span<std::size_t const> residuals, Frame const& point_input,
      Frame const& region_input,
      GeometryColumn const& region_geometry, RegionIndex const& regions,
      std::uint64_t pair_bound);

  // Keeps the pairs (Point frame positions, region geometry rows; INT32)
  // that every residual served in this run holds for.
  void filter(Env& env, std::unique_ptr<::cudf::column>& points,
              std::unique_ptr<::cudf::column>& regions) const;

  // Some residual was served by the index in this run.
  [[nodiscard]] bool active() const noexcept { return !served_.empty(); }

 private:
  struct Candidate final {
    std::size_t residual{};
    std::size_t point_operand{};
    std::size_t region_operand{};
    bool point_first{};  // SQL operand 0 is the Point
    Call call{};
    std::optional<double> radius;  // DWithin
  };
  struct Served final {
    std::size_t candidate{};  // into candidates_
    // The second Point operand (its geometry) and its geometry identity.
    Column points;
    cugeo_geometry_cuda_geometry_identity identity{};
    // Geometry row of the second Point per Point frame row (INT32); null
    // when no Point is non-NULL and non-EMPTY (the predicate is never TRUE).
    std::unique_ptr<::cudf::column> point_rows;
  };

  std::optional<Served> serve(Env& env, Candidate const& candidate, Frame const& point_input,
                              Frame const& region_input,
                              GeometryColumn const& region_geometry) const;
  // The BOOL8 mask of the pairs `served` holds for.
  std::unique_ptr<::cudf::column> holds(Env& env, Served const& served,
                                      ::cudf::column_view points, ::cudf::column_view regions) const;

  StagePlan const& plan_;
  bool point_reads_left_{};
  std::size_t left_fields_{};
  std::vector<Candidate> candidates_;
  std::vector<std::size_t> evaluated_;
  std::vector<Served> served_;
  RegionIndex const* regions_{};
  std::uint64_t pair_bound_{};
};

}

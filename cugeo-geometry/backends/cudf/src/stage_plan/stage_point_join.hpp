// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "stage_plan/stage_join_source.hpp"
#include "stage_plan/stage_values.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

class PointGridIndex final {
 public:
  PointGridIndex() = default;
  PointGridIndex(PointGridIndex const&) = delete;
  PointGridIndex& operator=(PointGridIndex const&) = delete;
  ~PointGridIndex();

  // Prepares the grid over `frame`'s rows of the Point operand `points`.
  void prepare(Env& env, Frame const& frame, GeometryColumn const& points, double radius);
  [[nodiscard]] bool prepared() const noexcept { return grid_ != nullptr; }
  [[nodiscard]] Frame const* frame() const noexcept { return frame_; }
  // The grid side moves to another frame of the same rows: prepare again.
  void reset() noexcept;

  // The pairs of the grid with the frame rows of `probe` (a frame-order
  // domain): batch.points are probe domain positions, batch.regions grid
  // frame positions. `grid_first` says the grid's operand is SQL operand 0.
  [[nodiscard]] std::unique_ptr<PairSource> source(Env& env, PointDomain const& probe,
                                                   bool grid_first) const;

 private:
  cugeo_geometry_cuda_point_grid* grid_{};
  Frame const* frame_{};
  std::uint64_t offset_{};  // grid domain row of frame position 0
};

}

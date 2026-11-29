// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "stage_plan/stage_join_rows.hpp"
#include "stage_plan/stage_values.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>

namespace cugeo::geometry::cudf::detail::stage {

struct PointDomain final {
  cugeo_geometry_cuda_geometry* geometry{};
  // SDK Point rows [offset, offset + rows).
  std::uint64_t offset{};
  std::uint64_t rows{};
  cugeo_geometry_cuda_geometry_identity identity{};
  // Set when the domain is a fresh geometry gathered from the Point operand.
  CarriedGeometry::Owned compacted;
  // Set when compacted: the frame rows reading each domain Point.
  std::optional<PointGroups> groups;
  [[nodiscard]] std::uint64_t multiplicity() const noexcept {
    return groups.has_value() ? std::max<std::uint64_t>(1, groups->multiplicity) : 1;
  }
};

// How a frame that is not a contiguous run of the Point geometry becomes a
// domain (a contiguous run is its own domain, domain position = frame row).
enum class DomainShape : std::uint8_t {
  // The frame's distinct geometry rows compacted, frame rows grouped per
  // distinct Point.
  kDistinct,
  // As kDistinct, and a contiguous run must also be the whole geometry (the
  // pair cursor in REGION_POINT order).
  kWhole,
  // Every frame row's Point, in frame order, repeats kept: domain position =
  // frame row, so a producer emitting in domain order emits in frame order.
  kFrameOrder,
};

// The domain of `frame` (this run's Point input) over its Point operand
// `points` (`identity` = that geometry's).
[[nodiscard]] PointDomain point_domain(Env& env, Frame const& frame,
                                       GeometryColumn const& points,
                                       cugeo_geometry_cuda_geometry_identity const& identity, DomainShape shape);

// The Point geometry rows `rows` (UINT64) of `points` compacted into a fresh
// geometry: domain position k reads geometry row rows[k].
[[nodiscard]] PointDomain rows_domain(Env& env, GeometryColumn const& points,
                                      cugeo_geometry_cuda_geometry_identity const& identity,
                                      ::cudf::column_view rows);

struct PairRequest final {
  std::uint32_t operation{};  // cugeo-geometry-cuda operation in `order`
  std::uint32_t order{};      // CUGEO_GEOMETRY_CUDA_POINT_REGION or CUGEO_GEOMETRY_CUDA_REGION_POINT
  std::optional<double> radius;
};

class PairSource {
 public:
  PairSource() = default;
  PairSource(PairSource const&) = delete;
  PairSource& operator=(PairSource const&) = delete;
  virtual ~PairSource() = default;
  // The next batch of at most `capacity` pairs (points: domain positions,
  // regions: region geometry rows, both INT32), possibly empty; nullopt once
  // every pair was produced. A capacity failure halves `capacity` (or the
  // classification slice) and retries; each halving counts one capacity
  // retry, and a failure at one is a resource error.
  [[nodiscard]] virtual std::optional<RowPairs> next(Env& env, std::uint64_t& capacity) = 0;
  // The classifier declined and the pair cursor took over; for a
  // region-pair source of RegionPairs::kAllOrDecline, a pair outside the
  // numeric envelope ended it.
  [[nodiscard]] virtual bool declined() const noexcept { return false; }
  // The probe rows the last next() of a first-match region-pair source
  // refused (no match, a pair outside the numeric envelope), each with its
  // refused pair (points: probe rows, regions: resident rows, INT32 source
  // rows), or nullopt when it refused none; taken once.
  [[nodiscard]] virtual std::optional<RowPairs> refused(Env&) { return std::nullopt; }
};

// The SDK pair cursor over domain Points [begin, rows). REGION_POINT needs
// the whole geometry as the domain and begin 0.
[[nodiscard]] std::unique_ptr<PairSource> cursor_source(Env& env, PointDomain const& domain,
                                                        cugeo_geometry_cuda_index* index,
                                                        cugeo_geometry_cuda_index_info const& index_info,
                                                        PairRequest const& request,
                                                        std::uint64_t begin);

// Per-Point classification in POINT_REGION order (`operation`: a topology
// predicate with the Point first). `pair_bound` caps the pairs one slice may
// hold (a larger slice is re-classified in halves).
[[nodiscard]] std::unique_ptr<PairSource> classified_source(RetainedLeases retained, PointDomain const& domain,
                                                            cugeo_geometry_cuda_index* index,
                                                            cugeo_geometry_cuda_index_info const& index_info,
                                                            std::uint32_t operation,
                                                            std::uint64_t pair_bound);

// Calls `consume` with the sorted unique original SQL-left geometry rows
// (UINT64, non-empty) selected by topology EXISTS, unless none is selected.
// The Point domain must span its whole geometry in REGION_POINT order. The
// view borrows the SDK result's device rows: `consume` orders every read of
// it on env.stream and keeps no reference to it, as its lease is released
// (blocking until env.stream drains) when `consume` returns. Returns false
// when the SDK declines the capability or its temporary storage does not
// fit; every other SDK error propagates.
[[nodiscard]] bool existence_rows(
    Env& env, PointDomain const& domain, cugeo_geometry_cuda_index* index,
    cugeo_geometry_cuda_index_info const& index_info, std::uint32_t operation, bool point_left,
    std::function<void(::cudf::column_view)> const& consume);

// A topology predicate `operation` over (region, Point) as the equivalent
// predicate over (Point, region): Contains <-> Within, Covers <-> CoveredBy,
// Intersects unchanged.
[[nodiscard]] std::uint32_t point_first_operation(std::uint32_t operation) noexcept;

}

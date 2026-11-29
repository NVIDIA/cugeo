// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_join.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "cudf_compat.hpp"
#include "point_row_geometry.hpp"
#include "prepared_point_region_count_consumer.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_join_residual.hpp"
#include "stage_plan/stage_join_rows.hpp"
#include "stage_plan/stage_join_search.hpp"
#include "stage_plan/stage_join_source.hpp"
#include "stage_plan/stage_match_state.hpp"
#include "stage_plan/stage_page_end.hpp"
#include "stage_plan/stage_point_join.hpp"
#include "stage_plan/stage_qual_order.hpp"
#include "stage_plan/stage_region_index.hpp"
#include "stage_plan/stage_region_pair_source.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_guarded_eval.hpp"
#include "stage_plan/stage_values_internal.hpp"
#include "status_classes.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/join/join.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reshape.hpp>
#include <cudf/search.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <rmm/device_buffer.hpp>
#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <algorithm>
#include <array>
#include <map>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ColumnPtr = std::shared_ptr<::cudf::column>;

[[noreturn]] void not_executable(std::size_t stage, std::string_view detail,
    cugeo_geometry_cudf_diagnostic_reason reason = CUGEO_GEOMETRY_CUDF_REASON_NONE) {
  std::string message = "stage program not executable at run time: stage ";
  message += std::to_string(stage);
  message += " SPATIAL_JOIN: ";
  message += detail;
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, std::string_view{message}, reason);
}

}

Frame operand_frame(Frame const& input, bool left, std::size_t left_fields) {
  if (left) return input;
  Frame shifted = input;
  shifted.columns.clear();
  shifted.columns.resize(left_fields);
  shifted.columns.insert(shifted.columns.end(), input.columns.begin(), input.columns.end());
  return shifted;
}

Frame pair_frame(Env& env, Frame const& left, Frame const& right, ColumnPtr left_map,
                 ColumnPtr right_map) {
  Frame result;
  result.rows = (left_map != nullptr ? left_map : right_map)->size();
  result.streamed = left.streamed || right.streamed;
  auto gather_ids = [&](Frame const& side, ColumnPtr const& map) {
    std::vector<ColumnPtr> out;
    if (map == nullptr) {
      // A null-extended side (LEFT join, contract §10): its row id and
      // lineage ids are the sentinel UINT64_MAX, which no source row has,
      // so row_ids + lineage stay unique per frame.
      for (std::size_t k = 0; k <= side.lineage.size(); ++k) {
        out.push_back(ColumnPtr(constant_column(::cudf::data_type{::cudf::type_id::UINT64},
                                                std::numeric_limits<std::uint64_t>::max(),
                                                result.rows, env.stream, env.mr)
                                    .release()));
      }
      return out;
    }
    std::vector<::cudf::column_view> views{side.row_ids->view()};
    for (auto const& ids : side.lineage) views.push_back(ids->view());
    auto gathered = cudf_compat::gather(::cudf::table_view{views}, map->view(),
                                        ::cudf::out_of_bounds_policy::DONT_CHECK,
                                        ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                        env.mr, env.mr);
    for (auto& column : gathered->release()) out.push_back(ColumnPtr(column.release()));
    return out;
  };
  auto left_ids = gather_ids(left, left_map);
  auto right_ids = gather_ids(right, right_map);
  result.row_ids = left_ids.front();
  result.lineage.assign(left_ids.begin() + 1, left_ids.end());
  result.lineage.insert(result.lineage.end(), right_ids.begin(), right_ids.end());
  auto const left_lineage = static_cast<std::uint32_t>(left.lineage.size());
  auto columns = [&](Frame const& side, ColumnPtr const& map, std::uint32_t shift) {
    // A lazy column of the side (a chained join's upstream page) composes
    // its map with the page's instead of gathering: one composed map per
    // distinct source map, so a field is still gathered at most once.
    std::map<::cudf::column const*, ColumnPtr> composed;
    for (auto const& column : side.columns) {
      switch (column.kind) {
        case Column::Kind::kDeferred: {
          auto value = column;
          if (column.deferred.presence != nullptr && map != nullptr) {
            auto gathered = cudf_compat::gather(
                ::cudf::table_view{{column.deferred.presence->view()}}, map->view(),
                ::cudf::out_of_bounds_policy::DONT_CHECK,
                ::cudf::negative_index_policy::NOT_ALLOWED, env.stream, env.mr, env.mr);
            value.deferred.presence = ColumnPtr(gathered->release().front().release());
          }
          result.columns.push_back(std::move(value));
          break;
        }
        case Column::Kind::kValue:
          if (column.lazy != nullptr && column.lazy->cache == nullptr) {
            auto& through = composed[column.lazy->map.get()];
            if (through == nullptr) {
              auto gathered = cudf_compat::gather(
                  ::cudf::table_view{{column.lazy->map->view()}}, map->view(),
                  ::cudf::out_of_bounds_policy::DONT_CHECK,
                  ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                  env.mr, env.mr);
              through = ColumnPtr(std::move(gathered->release().front()).release());
            }
            result.columns.push_back(lazy_column(column, through));
            break;
          }
          result.columns.push_back(lazy_column(resolved(env, column), map));
          break;
        case Column::Kind::kScalar:
          result.columns.push_back(column);
          break;
        case Column::Kind::kGeometry: {
          auto value = column;
          if (aligns_through_ids(value.geometry)) value.geometry.lineage += shift;
          result.columns.push_back(std::move(value));
          break;
        }
      }
      if (map != nullptr) gather_column_errors(env, result.columns.back(), map->view());
      if (column.wkb_lineage.has_value()) {
        result.columns.back().wkb_lineage = *column.wkb_lineage + shift;
      }
    }
  };
  columns(left, left_map, 0);
  columns(right, right_map, left_lineage + 1);
  auto inherit = [&](Frame const& side, ColumnPtr const& map) {
    if (map == nullptr || side.row_errors == nullptr) return;
    Column errors;
    errors.errors = side.row_errors;
    errors.error_list = side.row_error_list;
    gather_column_errors(env, errors, map->view());
    add_membership_errors(env, result, errors);
  };
  inherit(left, left_map);
  inherit(right, right_map);
  return result;
}

Frame positional_pair_frame(Env& env, Frame const& left, Frame const& right,
                            ::cudf::size_type begin, ::cudf::size_type end) {
  Frame result;
  result.rows = end - begin;
  result.streamed = left.streamed || right.streamed;
  auto const shift = static_cast<std::uint32_t>(left.lineage.size()) + 1;
  for (auto const* side : {&left, &right}) {
    auto rows = slice_relation(env, *side, begin, end, true);
    if (side == &left) {
      result.row_ids = rows.row_ids;
    } else {
      result.lineage.push_back(rows.row_ids);
    }
    result.lineage.insert(result.lineage.end(), rows.lineage.begin(), rows.lineage.end());
    for (auto& column : rows.columns) {
      if (side == &right) {
        if (column.kind == Column::Kind::kGeometry && aligns_through_ids(column.geometry)) {
          column.geometry.lineage += shift;
        }
        if (column.wkb_lineage.has_value()) column.wkb_lineage = *column.wkb_lineage + shift;
      }
      result.columns.push_back(std::move(column));
    }
    if (rows.row_errors != nullptr) {
      Column errors;
      errors.errors = rows.row_errors;
      errors.error_list = rows.row_error_list;
      add_membership_errors(env, result, errors);
    }
  }
  return result;
}

namespace {

// A join input's columns as SQL NULLs (no rows): a value column becomes
// a NULL scalar of its type, a geometry a NULL constant, so every consumer
// takes its existing NULL / constant path.
Frame null_side(Env& env, Frame const& right) {
  Frame nulls;
  nulls.lineage.resize(right.lineage.size());
  for (auto const& column : right.columns) {
    Column value;
    switch (column.kind) {
      case Column::Kind::kDeferred:
        value = column;
        value.deferred.present = false;
        value.deferred.presence.reset();
        break;
      case Column::Kind::kValue:
      case Column::Kind::kScalar: {
        auto const type = column.kind == Column::Kind::kScalar ? column.scalar->type()
                          : column.lazy != nullptr             ? column.lazy->source.view.type()
                                                               : column.view.type();
        value.kind = Column::Kind::kScalar;
        value.scalar = env.null_scalar(type);
        break;
      }
      case Column::Kind::kGeometry:
        value.kind = Column::Kind::kGeometry;
        value.geometry.kind = column.geometry.kind;
        value.geometry.constant = true;
        value.geometry.null_constant = true;
        break;
    }
    nulls.columns.push_back(std::move(value));
  }
  return nulls;
}

}

struct SpatialJoinState::Impl final {
  struct Preparation final {
    bool decided{};
    bool point_left{};
    bool point_operand_first{};
    bool no_pairs{};
    bool point_point{};
    bool grid_left{};
    PointGridIndex grid;
    bool region_pair{};
    bool index_left{};
    RegionIndex regions;
    // Keyed self-pairs: the one index of both inputs, with the key as its
    // group keys.
    RegionIndex keyed;
    // Successful resident operands are reused while their input frame is unchanged;
    // topology_operand shares their derived rows across consumers by flags.
    struct ResidentOperand final {
      Frame const* input{};
      GeometryColumn value;
    };
    std::optional<ResidentOperand> topology_operands[2];
  };
  std::shared_ptr<Preparation> prepared{std::make_shared<Preparation>()};
  StagePlan const& plan;
  std::size_t stage;
  SpatialJoinRegion const& region;
  Relation const& join;

  mutable std::optional<bool> constant_not_nonempty[2];
  // cugeo-geometry-cuda declined a classification: later runs use the pair cursor.
  bool classify_declined{};
  // Residual conjuncts the prepared region index serves (set by decide()).
  std::optional<IndexedResiduals> indexed;
  // Runs against row-range partitions of one side (run_partition): that
  // side's operand changes from run to run.
  bool partitioned{};
  // LEFT join: the right input's NULL template, and the match state of a
  // resident preserved input across the runs of one pass (pending: a run
  // since the last finish()).
  std::optional<Frame> null_right;
  std::unique_ptr<MatchState> matches;
  bool pending{};
  Impl(StagePlan const& p, std::size_t s, SpatialJoinRegion const& r)
      : plan(p), stage(s), region(r), join(p.relations()[region.join]) {}

  // A row error before publication sends the run through pair evaluation,
  // where every conjunct can absorb it.
  GeometryColumn evaluate_operand(Env& env, std::size_t sql, Frame const& frame) {
    auto value = evaluate(env, region.operands[sql], frame);
    if (value.kind != Column::Kind::kGeometry) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial join operand is not a geometry");
    }
    return std::move(value.geometry);
  }

  // Whether SQL operand `sql` reads the input that moves from run to run.
  bool streams(std::size_t sql, Streamed streamed) const {
    auto const reads_left = region.operand_reads_left[sql];
    return partitioned || (streamed == Streamed::kLeft && reads_left) ||
           (streamed == Streamed::kRight && !reads_left);
  }

  std::array<GeometryColumn, 2> operands(Env& env, Frame const& left, Frame const& right,
                                         Streamed streamed) {
    auto const topology = is_topology_predicate(region.predicate);
    std::array<Frame, 2> frames;
    std::array<GeometryColumn, 2> values;
    for (std::size_t sql = 0; sql < 2; ++sql) {
      auto const reads_left = region.operand_reads_left[sql];
      frames[sql] = operand_frame(reads_left ? left : right, reads_left, region.left_fields);
      auto const* input = region.operand_reads_left[sql] ? &left : &right;
      auto& resident = prepared->topology_operands[sql];
      if (!topology || streamed == Streamed::kNone || streams(sql, streamed)) {
        values[sql] = evaluate_operand(env, sql, frames[sql]);
        continue;
      }
      if (!resident || resident->input != input) {
        resident = Preparation::ResidentOperand{input, evaluate_operand(env, sql, frames[sql])};
      }
      values[sql] = resident->value;
    }
    if (!topology) return values;
    std::array<GeometryColumn, 2> out;
    for (std::size_t sql = 0; sql < 2; ++sql) {
      out[sql] = topology_operand(env, values[sql], frames[sql],
                                  topology_operand_flags(region.predicate),
                                  plan.points_only(region.operands[sql]));
    }
    return out;
  }

  // A Point x Point ST_DWithin join over a region-layout operand whose
  // families are the Point family alone: both operands in the Point layout
  // over their inputs' rows (point_operand_or_decline), so that decide()
  // grids them and a run with no non-EMPTY row checks its non-NULL EMPTY
  // pairs on the grid cursor; else both unchanged, for the strategies that
  // answer them.
  // A partitioned side is never converted: its grid is prepared again for
  // every partition, past the decision.
  void point_layout_operands(Env& env, GeometryColumn& first, GeometryColumn& second,
                             Frame const& left, Frame const& right) const {
    constexpr auto kOthers = ~std::uint32_t{CUGEO_GEOMETRY_CUDF_FAMILY_POINT};
    if (region.predicate != Call::kDWithin || partitioned ||
        (point_geometry(first) && point_geometry(second)) ||
        (first.family_mask & kOthers) != 0 || (second.family_mask & kOthers) != 0) {
      return;
    }
    auto converted_first =
        point_operand_or_decline(env, first, region.operand_reads_left[0] ? left : right);
    if (!converted_first.has_value()) return;
    auto converted_second =
        point_operand_or_decline(env, second, region.operand_reads_left[1] ? left : right);
    if (!converted_second.has_value()) return;
    first = std::move(*converted_first);
    second = std::move(*converted_second);
  }

  bool decide(Env& env, GeometryColumn const& first, GeometryColumn const& second,
              Streamed streamed) {
    if (first.constant || second.constant) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial join constant operand");
    }
    if (region.predicate == Call::kDWithin && point_geometry(first) && point_geometry(second)) {
      // The grid side must be resident: the input that does not move, else
      // the right one.
      prepared->point_point = true;
      prepared->grid_left = streamed == Streamed::kRight;
      prepared->point_left = !prepared->grid_left;
      prepared->point_operand_first = region.operand_reads_left[0] == prepared->point_left;
      prepared->decided = true;
      return true;
    }
    prepared->grid.reset();
    auto const call = region.predicate;
    if (point_geometry(first) && point_region_operand(second)) {
      prepared->point_operand_first = true;
    } else if (point_region_operand(first) && point_geometry(second)) {
      prepared->point_operand_first = false;
    } else if (region_pair_geometry_for(first, call) && region_pair_geometry_for(second, call)) {
      // Two region-layout operands: the input that does not move is
      // resident and indexed, else the right one.
      prepared->region_pair = true;
      prepared->index_left = streamed == Streamed::kRight;
      prepared->decided = true;
      return true;
    } else {
      // An operand holding Points beside other rows: its first other row is
      // the one no Point side admits. The row first: a diagnostic holds 256
      // bytes.
      auto row = non_point_row_note(env, first, "operand 1 ");
      if (row.empty()) row = non_point_row_note(env, second, "operand 2 ");
      not_executable(stage, "the operands must hold only the Point, LineString, Polygon and "
                            "MultiPolygon rows a region index holds" +
                                row + "; observed families " + family_names(first.family_mask) +
                                " and " + family_names(second.family_mask));
    }
    prepared->point_left = region.operand_reads_left[prepared->point_operand_first ? 0 : 1];
    auto const streamed_region = (streamed == Streamed::kLeft && !prepared->point_left) ||
                                 (streamed == Streamed::kRight && prepared->point_left);
    // The observed families contradict the plan's join sides: the caller
    // may replan the join from observed families, resident.
    if (streamed_region && partitioned) {
      not_executable(stage,
                     "a partitioned join side is the region side of a Point x region join, "
                     "not its Point side",
                     CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL);
    }
    if (streamed_region) {
      prepared->decided = false;
      return false;
    }
    if (!region.residuals.empty()) {
      indexed.emplace(plan, region.residuals, prepared->point_left, region.left_fields);
    }
    // No non-NULL, non-EMPTY region row: no pair can satisfy the predicate
    // (a resident region side holds this for every run; a partitioned one
    // only for its current partition).
    if (!partitioned && (prepared->point_operand_first ? second : first).family_mask == 0) prepared->no_pairs = true;
    prepared->decided = true;
    return true;
  }

  // Page bounds in pairs: `page` bounds every emitted page (the budget),
  // `cursor` the pairs one cursor advance may return. They differ only when
  // region rows repeat: a cursor pair expands to up to `multiplicity` page
  // rows, so the cursor asks for page / multiplicity pairs, and an expansion
  // larger than the page (multiplicity above the page) is split (emit).
  struct PageBounds final {
    std::uint64_t page{};
    std::uint64_t cursor{};
  };
  // Bytes one page pair holds (see page_bounds).
  static std::uint64_t per_pair(Frame const& left, Frame const& right) noexcept {
    auto const ids = 2 + left.lineage.size() + right.lineage.size();
    return std::uint64_t{16} + 8 + 8 * ids + 64;
  }

  // Items of `item_bytes` each that fit the bytes of a `page`-pair page.
  static std::uint64_t page_pairs(std::uint64_t page, std::uint64_t item_bytes,
                                  Frame const& left, Frame const& right) noexcept {
    auto const bytes = per_pair(left, right);
    return page > std::numeric_limits<std::uint64_t>::max() / bytes
               ? std::numeric_limits<std::uint64_t>::max() / item_bytes
               : page * bytes / item_bytes;
  }

  static constexpr std::uint64_t kMaximumPage =
      static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());

  // The pairs one page may hold: the configured capacity, else
  // Env::page_bytes at per_pair bytes each plus `advance_pair_bytes`, in
  // [1, INT32_MAX].
  static std::uint64_t page_bound(Env& env, Frame const& left, Frame const& right,
                                  std::uint64_t advance_pair_bytes = 0) {
    std::uint64_t page{};
    if (env.spatial_join_page_capacity != 0) {
      page = env.spatial_join_page_capacity;
    } else {
      // One page of this run is live at a time: the SDK's two UINT64 ids,
      // the two INT32 frame maps, the page's UINT64 row id and lineage
      // columns, and an allowance for what a consumer gathers per pair;
      // beside it, what the advance holds per page pair
      // (`advance_pair_bytes`). The SDK halves a page it cannot allocate, so
      // this sizes pages and never refuses a query.
      page = env.page_bytes() / (per_pair(left, right) + advance_pair_bytes);
    }
    return std::clamp<std::uint64_t>(page, 1, kMaximumPage);
  }

  PageBounds page_bounds(Env& env, Frame const& left, Frame const& right,
                         std::uint64_t points, std::uint64_t regions_count,
                         std::uint64_t point_multiplicity = 1,
                         std::uint64_t advance_pair_bytes = 0) const {
    constexpr auto kMaximum = kMaximumPage;
    auto const bound = points != 0 && regions_count > kMaximum / points
                           ? kMaximum
                           : points * regions_count;
    auto const page = page_bound(env, left, right, advance_pair_bytes);
    auto& smallest = env.spatial_join.min_page_bound;
    smallest = smallest == 0 ? page : std::min(smallest, page);
    auto const multiplicity = prepared->regions.multiplicity();
    auto const repeats = point_multiplicity > kMaximum / multiplicity
                             ? kMaximum
                             : point_multiplicity * multiplicity;
    return {page, std::clamp<std::uint64_t>(std::min(page / repeats, bound), 1, kMaximum)};
  }

  Frame page(Env& env, Frame const& left, Frame const& right, ColumnPtr left_map,
             ColumnPtr right_map) const {
    return pair_frame(env, left, right, std::move(left_map), std::move(right_map));
  }

  // A SEMI / ANTI join emits no pair: its runs only mark the left rows
  // matched, and its output is those (or the other) left rows.
  bool filtering() const noexcept { return region.semi_join || region.anti_join; }

  // A filtering join whose matches only existence decides: no residual, no
  // LIMIT row-error scope, no deferred input errors and operands that are
  // fields or their WKB decodes.
  bool existence_decides(Frame const& left, Frame const& right) const {
    auto const direct_operand = [&](std::size_t expression) {
      auto const& value = plan.expressions()[expression];
      return value.kind == ExprKind::kField ||
             (value.kind == ExprKind::kCall && value.call == Call::kGeomFromWkb &&
              plan.expressions()[plan.arguments()[value.first_argument]].kind == ExprKind::kField);
    };
    return filtering() && join.row_error_limit == kNone && !has_deferred_errors(left) &&
           !has_deferred_errors(right) && region.residuals.empty() &&
           direct_operand(region.operands[0]) && direct_operand(region.operands[1]);
  }

  bool empty_page(Env& env, Frame const& left, Frame const& right,
                  PageSink const& sink) const {
    if (filtering()) return true;
    auto const empty = [&] {
      return ColumnPtr(::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32})
                           .release());
    };
    ++env.spatial_join.pages;
    return sink(page(env, left, right, empty(), empty()));
  }

  // One SQL operand's view of the run's input frame of its side and, per
  // frame row, whether its value is present: non-NULL (EMPTY included), or
  // nonempty when `nonempty` is set. The predicate's value error is raised
  // over non-NULL values, nonempty ones where
  // values_internal::value_error_skips_empty (ST_Covers). BOOL8 flags
  // for a column operand; none for a constant, whose every row is present
  // unless it is a NULL constant, or an EMPTY one under `nonempty`
  // (`none_present`).
  struct Presence final {
    Frame frame;
    Column aligned;
    ColumnPtr keep;
    std::optional<::cudf::column_view> flags;
    bool none_present{};
  };
  Presence presence(Env& env, std::size_t sql, GeometryColumn const& geometry,
                    Frame const& left, Frame const& right, bool nonempty) const {
    Presence out;
    auto const reads_left = region.operand_reads_left[sql];
    out.frame = operand_frame(reads_left ? left : right, reads_left, region.left_fields);
    out.none_present = geometry.null_constant;
    if (geometry.constant) {
      if (nonempty && !out.none_present) {
        auto& read = constant_not_nonempty[sql];
        if (!read) {
          read = geometry_row_state(env, geometry, geometry.constant_row) != CUGEO_GEOMETRY_CUDA_NONEMPTY;
        }
        out.none_present = *read;
      }
      return out;
    }
    out.aligned = values_internal::align_to_relation(
        env, out.frame, geometry,
        nonempty ? values_internal::nonempty_rows(env, geometry)
                 : values_internal::present_rows(env, geometry));
    out.flags = as_column(env, out.aligned, out.frame.rows, out.keep);
    return out;
  }

  // Whether some frame row of SQL operand `sql` holds a non-NULL value
  // (presence); for a column operand the first present row is found on the
  // device and read back in one host read.
  bool any_present(Env& env, std::size_t sql, GeometryColumn const& geometry,
                   Frame const& left, Frame const& right) const {
    auto const operand = presence(env, sql, geometry, left, right, false);
    if (operand.frame.rows == 0 || operand.none_present) return false;
    if (!operand.flags) return true;
    rmm::device_buffer found{sizeof(std::int32_t), env.stream, env.mr};
    rmm::device_buffer scratch;
    first_set(*operand.flags, static_cast<std::int32_t*>(found.data()), scratch, env.stream,
              env.mr);
    ::cudf::size_type at = 0;
    require_cuda(cudaMemcpyAsync(&at, found.data(), sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                 env.stream.get()),
                 "read spatial join operand presence");
    require_cuda(cudaStreamSynchronize(env.stream.get()), "read spatial join operand presence");
    return at < operand.frame.rows;
  }

  // Each SQL operand's first frame row whose value is present (presence),
  // or none when an operand has none. The positions are found on
  // the device and read back in one host read.
  std::optional<std::array<::cudf::size_type, 2>> first_present(
      Env& env, Presence const (&operands)[2]) const {
    std::array<::cudf::size_type, 2> at{};
    bool reduced[2]{};
    rmm::device_buffer found{2 * sizeof(std::int32_t), env.stream, env.mr};
    rmm::device_buffer scratch;
    for (std::size_t sql = 0; sql < 2; ++sql) {
      auto const& operand = operands[sql];
      if (operand.frame.rows == 0 || operand.none_present) return std::nullopt;
      if (!operand.flags) continue;
      reduced[sql] = true;
      first_set(*operand.flags, static_cast<std::int32_t*>(found.data()) + sql, scratch,
                env.stream, env.mr);
    }
    if (reduced[0] || reduced[1]) {
      // Only the reduced slots of `found` are written; the read covers those
      // alone.
      auto const slot = reduced[0] ? std::size_t{0} : std::size_t{1};
      auto const count = reduced[0] && reduced[1] ? std::size_t{2} : std::size_t{1};
      require_cuda(cudaMemcpyAsync(at.data() + slot,
                                   static_cast<std::int32_t const*>(found.data()) + slot,
                                   count * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                   env.stream.get()),
                   "read spatial join operand presence");
      require_cuda(cudaStreamSynchronize(env.stream.get()), "read spatial join operand presence");
      for (std::size_t sql = 0; sql < 2; ++sql) {
        if (reduced[sql] && at[sql] == operands[sql].frame.rows) return std::nullopt;
      }
    }
    return at;
  }

  // The value error the join predicate raises on an evaluated pair of two
  // present operands (presence): for ST_DWithin a radius below zero,
  // checked first, then differing SRIDs when both operand domains have an
  // observed uniform label. Varying domains use generic pair evaluation.
  // A NULL radius or constant operand raises no value error.
  struct ValueError final {
    bool negative{};
    bool mixed{};
    std::int32_t srids[2]{};
    [[nodiscard]] bool raises() const noexcept { return negative || mixed; }
  };
  // Each operand's one label in SQL operand order (geometry_labels), read
  // once per run.
  using OperandLabels = std::array<std::optional<std::int32_t>, 2>;
  OperandLabels operand_labels(Env& env, GeometryColumn const& first, GeometryColumn const& second,
                               Frame const& left, Frame const& right) const {
    auto const labels=geometry_labels(env,region.operand_reads_left[0] ? left : right,first,
                                      region.operand_reads_left[1] ? left : right,second);
    return {labels[0].srid,labels[1].srid};
  }

  ValueError value_error(Env& env, GeometryColumn const& first, GeometryColumn const& second,
                         OperandLabels const& labels) const {
    ValueError error;
    if (region.predicate == Call::kDWithin) {
      auto const radius = values_internal::literal_radius(env, region.radius);
      if (!radius.has_value()) return error;
      error.negative = *radius < 0;
    }
    if (error.negative || first.null_constant || second.null_constant) return error;
    auto const& [a,b]=labels;
    if (a && b) {
      error.srids[0]=*a;error.srids[1]=*b;error.mixed=*a!=*b;
    }
    return error;
  }

  // Diagnostics must use SQL operand order, independent of physical build/probe order.
  [[noreturn]] void raise_value_error(Env& env, ValueError const& error,
                                      GeometryColumn const& first, GeometryColumn const& second,
                                      Frame const (&frames)[2],
                                      std::array<::cudf::size_type, 2> const& at) const {
    if (error.negative) {
      throw StatusError(map_spatial_status(CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS),
                        "Tolerance cannot be less than zero\n");
    }
    std::uint32_t const families[2]{relation_row_family(env, frames[0], first, at[0]),
                                    relation_row_family(env, frames[1], second, at[1])};
    throw mixed_srid_error(spatial_error_name(region.predicate, false), families, error.srids);
  }

  // The cursors' errors for a run that returns an empty page without a
  // cursor: value_error, raised when each side holds a present row
  // (presence; a present constant operand holds one in every run whose side
  // has rows), naming each side's first such row. It reads row states and
  // SRIDs, not a Point-layout conversion, so a declined conversion raises
  // them too.
  void value_errors(Env& env, GeometryColumn const& first, GeometryColumn const& second,
                    OperandLabels const& labels, Frame const& left, Frame const& right) const {
    auto const error = value_error(env, first, second, labels);
    if (!error.raises()) return;
    auto const covers = values_internal::value_error_skips_empty(region.predicate);
    Presence const operands[2]{presence(env, 0, first, left, right, covers),
                               presence(env, 1, second, left, right, covers)};
    if (auto const at = first_present(env, operands)) {
      Frame const frames[2]{operands[0].frame, operands[1].frame};
      raise_value_error(env, error, first, second, frames, *at);
    }
  }

  // One page of search_pairs: its pairs' frame positions (INT32; left,
  // right) and the BOOL8 flags of those the residuals kept; false ends the
  // search.
  using SearchPage =
      std::function<bool(ColumnPtr const& lefts, ColumnPtr const& rights, ::cudf::column_view kept)>;

  // Bounded cross-product pages used to test a constant operand's demand.
  // Residuals participate jointly in error absorption.
  void search_pairs(Env& env, Frame const& left, Frame const& right, SearchPage const& visit) const {
    auto const lefts = static_cast<std::uint64_t>(left.rows);
    auto const rights = static_cast<std::uint64_t>(right.rows);
    if (lefts == 0 || rights == 0) return;
    auto const total = lefts * rights;
    auto step = page_bound(env, left, right);
    if (env.maximum_rows != 0) step = std::min(step, env.maximum_rows);
    step = std::min(step, total);
    auto const positions = [&](::cudf::size_type rows) {
      return ColumnPtr(::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32}, rows,
                                                 ::cudf::mask_state::UNALLOCATED, env.stream,
                                                 env.mr)
                           .release());
    };
    auto const full = static_cast<::cudf::size_type>(step);
    ColumnPtr const full_maps[2]{positions(full), positions(full)};
    rmm::device_buffer keep{static_cast<std::size_t>(step), env.stream, env.mr};
    auto* const kept = static_cast<std::uint8_t*>(keep.data());
    auto const clear = [&](::cudf::size_type rows) {
      require_cuda(cudaMemsetAsync(kept, 1, static_cast<std::size_t>(rows), env.stream.get()),
                   "clear spatial join search mask");
    };
    for (std::uint64_t begin = 0; begin < total; begin += step) {
      auto const count = static_cast<::cudf::size_type>(std::min(step, total - begin));
      ColumnPtr maps[2]{full_maps[0], full_maps[1]};
      if (count != full) maps[0] = positions(count), maps[1] = positions(count);
      cross_pair_positions(begin, rights, count, maps[0]->mutable_view().data<std::int32_t>(),
                           maps[1]->mutable_view().data<std::int32_t>(), env.stream);
      auto frame = page(env, left, right, maps[0], maps[1]);
      auto const kept_rows = [&] {
        return ::cudf::column_view{::cudf::data_type{::cudf::type_id::BOOL8}, frame.rows, kept, nullptr,
                                 0};
      };
      clear(frame.rows);
      if (!region.residuals.empty()) {
        auto const condition = qual_mask(env, region.residuals, frame, region.join);
        ColumnPtr hold;
        and_into(kept, as_column(env, condition, frame.rows, hold), env.stream);
      }
      if (frame.rows == 0) continue;
      if (!visit(maps[0], maps[1], kept_rows())) return;
    }
  }

  // The first pair search_pairs keeps, as frame positions (left, right);
  // none when no pair survives. Its own reads are, per page, one host read
  // of the page's first kept pair, plus a second read on the page whose pair
  // survives.
  std::optional<std::array<::cudf::size_type, 2>> surviving_pair(Env& env, Frame const& left,
                                                               Frame const& right) const {
    std::optional<std::array<::cudf::size_type, 2>> found;
    rmm::device_buffer word{sizeof(std::int32_t), env.stream, env.mr};
    rmm::device_buffer scratch;
    search_pairs(
        env, left, right,
        [&](ColumnPtr const& lefts, ColumnPtr const& rights, ::cudf::column_view kept) {
          auto* const first = static_cast<std::int32_t*>(word.data());
          first_set(kept, first, scratch, env.stream, env.mr);
          std::int32_t survivor{};
          require_cuda(cudaMemcpyAsync(&survivor, first, sizeof(survivor),
                                       cudaMemcpyDeviceToHost, env.stream.get()),
                       "read spatial join search survivor");
          require_cuda(cudaStreamSynchronize(env.stream.get()),
                       "read spatial join search survivor");
          if (survivor == kept.size()) return true;
          std::array<::cudf::size_type, 2> at{};
          ColumnPtr const* maps[2]{&lefts, &rights};
          for (std::size_t side = 0; side < 2; ++side) {
            require_cuda(cudaMemcpyAsync(at.data() + side,
                                         (*maps[side])->view().data<std::int32_t>() + survivor,
                                         sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                         env.stream.get()),
                         "read spatial join search survivor");
          }
          require_cuda(cudaStreamSynchronize(env.stream.get()),
                       "read spatial join search survivor");
          found = at;
          return false;
        });
    return found;
  }

  // A run with a non-NULL constant operand, which no pair strategy
  // evaluates. It holds no pair, after the cursors' checks in their order,
  // where it evaluates no pair with the constant: a NULL radius; the radius
  // and SRID errors (value_errors); an EMPTY constant, decided before any
  // column operand is read, its row state read once per execution
  // (presence); a column operand whose frame rows read no nonempty row;
  // residuals that keep no pair of nonempty rows. Any other run refuses
  // with CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. Each column operand's frame rows end in one
  // first-row reduction and one host read;
  // the residuals are searched through surviving_pair.
  void constant_operand_run(Env& env, GeometryColumn const& first, GeometryColumn const& second,
                            OperandLabels const& labels, Frame const& left,
                            Frame const& right) const {
    if (region.predicate == Call::kDWithin &&
        !values_internal::literal_radius(env, region.radius).has_value()) {
      return;
    }
    value_errors(env, first, second, labels, left, right);
    GeometryColumn const* geometries[2]{&first, &second};
    Frame sides[2]{left, right};
    for (std::size_t sql = 0; sql < 2; ++sql) {
      if (!geometries[sql]->constant) continue;
      auto const operand = presence(env, sql, *geometries[sql], left, right, true);
      if (operand.frame.rows == 0 || operand.none_present) return;
    }
    rmm::device_buffer found{sizeof(std::int32_t), env.stream, env.mr};
    rmm::device_buffer scratch;
    for (std::size_t sql = 0; sql < 2; ++sql) {
      if (geometries[sql]->constant) continue;
      auto const operand = presence(env, sql, *geometries[sql], left, right, true);
      if (operand.frame.rows == 0) return;
      auto* const first_row = static_cast<std::int32_t*>(found.data());
      first_set(*operand.flags, first_row, scratch, env.stream, env.mr);
      std::int32_t at{};
      require_cuda(cudaMemcpyAsync(&at, first_row, sizeof(at), cudaMemcpyDeviceToHost,
                                   env.stream.get()),
                   "read spatial join operand rows");
      require_cuda(cudaStreamSynchronize(env.stream.get()), "read spatial join operand rows");
      if (at == operand.frame.rows) return;
      if (!region.residuals.empty()) {
        auto& side = sides[region.operand_reads_left[sql] ? 0 : 1];
        side = filter_relation(env, side, *operand.flags);
      }
    }
    if (!region.residuals.empty() && !surviving_pair(env, sides[0], sides[1])) return;
    not_executable(stage, "a non-NULL constant geometry operand meets nonempty rows; the join "
                          "evaluates pairs of per-row operands only");
  }

  // Emits known and unresolved pairs in page order. Preserving joins
  // record known matches separately from possible matches.
  bool emit(Env& env, Frame const& left, Frame const& right, ColumnPtr left_map,
            ColumnPtr right_map, std::vector<std::size_t> const& residuals,
            PageSink const& sink, MatchState* matches) const {
    auto const pairs = static_cast<std::uint64_t>(left_map->size());
    ++env.spatial_join.pages;
    env.spatial_join.pairs += pairs;
    env.spatial_join.max_page_pairs = std::max(env.spatial_join.max_page_pairs, pairs);
    if (filtering() && residuals.empty() && right.row_errors == nullptr) {
      matches->mark(left_map->view(), env.stream);
      return true;
    }
    auto frame = page(env, left, right, left_map, right_map);
    if (residuals.empty() && right.row_errors == nullptr) {
      if (matches != nullptr) matches->mark(left_map->view(), env.stream);
    } else {
      Column condition;
      if (residuals.empty()) {
        condition.kind = Column::Kind::kScalar;
        condition.scalar = std::make_shared<::cudf::numeric_scalar<bool>>(true, true, env.stream, env.mr);
      } else {
        condition = defer_column_errors(env, frame,
            [items = residuals, owner = region.join](Env& env, Frame const& rows) { return qual_mask(env, items, rows, owner); });
      }
      frame = demand_pairs(env, std::move(frame), std::move(condition), left, right,
                             left_map, right_map, matches);
    }
    env.spatial_join.residual_pairs += static_cast<std::uint64_t>(frame.rows);
    return filtering() || sink(frame);
  }

  // Emits the pairs at frame positions `left_map` / `right_map` (INT32) as
  // pages of at most `page` pairs: an expansion beyond the page budget (a
  // Point or region repeated more often than the page holds) becomes
  // consecutive pages, otherwise the pairs are one page. False when the sink
  // stopped the run (the caller's source cancels an ACTIVE cursor).
  bool emit_pages(Env& env, Frame const& left, Frame const& right,
                  std::unique_ptr<::cudf::column> left_map, std::unique_ptr<::cudf::column> right_map,
                  std::uint64_t page, std::vector<std::size_t> const& residuals,
                  PageSink const& sink, MatchState* matches) const {
    auto const total = left_map->size();
    auto const step = static_cast<::cudf::size_type>(
        std::min<std::uint64_t>(page, static_cast<std::uint64_t>(total)));
    for (::cudf::size_type begin = 0, end = 0; begin < total; begin = end) {
      end = page_end(begin, step, total);
      ColumnPtr left_at;
      ColumnPtr right_at;
      if (step == total) {
        left_at = ColumnPtr(left_map.release());
        right_at = ColumnPtr(right_map.release());
      } else {
        auto slice = [&](std::unique_ptr<::cudf::column> const& map) {
          return std::make_shared<::cudf::column>(::cudf::slice(map->view(), {begin, end}).front(),
                                                env.stream, env.mr);
        };
        left_at = slice(left_map);
        right_at = slice(right_map);
      }
      if (!emit(env, left, right, left_at, right_at, residuals, sink, matches)) {
        ++env.spatial_join.early_stops;
        return false;
      }
    }
    return true;
  }

  // Runs a spatial accelerator, falling back to bounded pair evaluation
  // for row errors before publication. Other failure classes raise.
  bool pairs(Env& env, Frame const& left, Frame const& right, Streamed streamed,
             PageSink const& sink, MatchState* matches) {
    ++env.spatial_join.runs;
    if (left.rows == 0 || right.rows == 0) return empty_page(env, left, right, sink);
    auto sunk = false;
    PageSink const watched = [&](Frame const& page) {
      sunk = sunk || page.rows != 0;
      return sink(page);
    };
    try {
      auto both = operands(env, left, right, streamed);
      auto& first = both[0];
      auto& second = both[1];
      if (first.null_constant || second.null_constant) return empty_page(env, left, right, sink);
      cugeo_geometry_cuda_geometry_identity const identities[2]{geometry_identity(env, first),
                                                  geometry_identity(env, second)};
      auto const per_value = identities[0].srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ||
                             identities[1].srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
      auto const labels = per_value ? operand_labels(env, first, second, left, right)
                                    : OperandLabels{identities[0].srid, identities[1].srid};
      if (per_value && (!labels[0] || !labels[1] || *labels[0] != *labels[1]))
        return generic_pairs(env,left,right,sink,matches);
      return run_pairs(env, first, second, labels, left, right, streamed, watched, matches);
    } catch (StatusError const& raised) {
      if (sunk || !is_row_error(raised)) throw;
      return generic_pairs(env, left, right, sink, matches);
    }
  }

  bool generic_pairs(Env& env, Frame const& left, Frame const& right,
                       PageSink const& sink, MatchState* matches) const {
    auto const total = static_cast<std::uint64_t>(left.rows) * right.rows;
    auto step = page_bound(env, left, right);
    if (env.maximum_rows != 0) step = std::min(step, env.maximum_rows);
    for (std::uint64_t first = 0; first < total; first += step) {
      auto const count = static_cast<::cudf::size_type>(std::min(step, total - first));
      auto make_map = [&] {
        return std::make_shared<::cudf::column>(::cudf::data_type{::cudf::type_id::INT32}, count,
            rmm::device_buffer{static_cast<std::size_t>(count) * sizeof(std::int32_t), env.stream, env.mr},
            rmm::device_buffer{}, 0);
      };
      auto const lefts = make_map();
      auto const rights = make_map();
      cross_pair_positions(first, static_cast<std::uint64_t>(right.rows), count,
          lefts->mutable_view().head<std::int32_t>(), rights->mutable_view().head<std::int32_t>(),
          env.stream);
      if (!emit(env, left, right, lefts, rights, region.conjuncts, sink, matches)) return false;
    }
    return true;
  }

  // A strategy the join condition admitted at admission (SpatialJoinRegion
  // keyed, point_equality), for a run over two resident inputs of an INNER
  // join; nullopt when the run's facts decline it, and the run takes the
  // default pairs. Each returns the default's pairs (before residuals, the
  // keyed comparison applied by the cursor).
  std::optional<bool> condition_strategy(Env& env, GeometryColumn const& first,
                                         GeometryColumn const& second,
                                         OperandLabels const& labels, Frame const& left,
                                         Frame const& right, Streamed streamed,
                                         PageSink const& sink, MatchState* matches) {
    if (streamed != Streamed::kNone || partitioned || region.preserves_left() ||
        (env.faults != nullptr && env.faults->default_join_strategies)) {
      return std::nullopt;
    }
    auto const strategy = plan.strategy(stage).strategy;
    if (strategy == Strategy::kPointEquality) {
      auto const& first_frame = region.operand_reads_left[0] ? left : right;
      auto const& second_frame = region.operand_reads_left[1] ? left : right;
      auto a = point_geometry(first) ? std::optional{first}
                                     : point_operand_or_decline(env, first, first_frame);
      auto b = point_geometry(second) ? std::optional{second}
                                      : point_operand_or_decline(env, second, second_frame);
      if (a.has_value() && b.has_value()) {
        if (auto done = point_equality_pairs(env, *a, *b, labels, left, right, sink, matches)) {
          return done;
        }
      }
    }
    if (strategy == Strategy::kKeyedSelfPairs && first.kind == CUGEO_GEOMETRY_CUDA_REGION &&
        second.kind == CUGEO_GEOMETRY_CUDA_REGION &&
        region_pair_geometry_for(first, region.predicate) &&
        region_pair_geometry_for(second, region.predicate)) {
      return keyed_pairs(env, first, second, labels, left, right, sink, matches);
    }
    return std::nullopt;
  }

  // Point equality: Points satisfy the predicate exactly where their
  // coordinates are equal (-0 equals +0), and NULL or EMPTY rows never pair.
  // The right input's (x, y) keys are sorted and each left key finds its
  // equal range (equal_points: one host read per run); the pairs, numbered
  // in left order, are emitted in pages of at most the page bound, so one
  // coordinate's matches also span pages. Declines operands of two SRIDs and
  // non-finite coordinates, which the default pairs refuse.
  std::optional<bool> point_equality_pairs(Env& env, GeometryColumn const& first,
                                           GeometryColumn const& second,
                                           OperandLabels const& labels, Frame const& left,
                                           Frame const& right, PageSink const& sink,
                                           MatchState* matches) {
    if (labels[0] != labels[1]) return std::nullopt;
    auto const& left_points = region.operand_reads_left[0] ? first : second;
    auto const& right_points = region.operand_reads_left[0] ? second : first;
    // (x + 0, y + 0, frame position) of each present, nonempty row, or null
    // when a coordinate is not finite.
    auto const coordinates =
        [&](GeometryColumn const& points, Frame const& frame) -> std::unique_ptr<::cudf::table> {
      auto x = point_axis(env, points, frame, true);
      auto y = point_axis(env, points, frame, false);
      if (!normalize_point_keys(x->mutable_view(), y->mutable_view(), env.stream, env.mr)) {
        return nullptr;
      }
      auto const at = row_positions(env, frame.rows);
      return ::cudf::drop_nulls(::cudf::table_view{{x->view(), y->view(), at->view()}}, {0, 1},
                              env.stream, env.mr);
    };
    auto const probe = coordinates(left_points, left);
    if (probe == nullptr) return std::nullopt;
    auto const build = coordinates(right_points, right);
    if (build == nullptr) return std::nullopt;
    ++env.spatial_join.point_equality_runs;
    if (probe->num_rows() == 0 || build->num_rows() == 0) return empty_page(env, left, right, sink);
    auto const page = page_bound(env, left, right);
    auto const equal = equal_points(probe->get_column(0).view(), probe->get_column(1).view(),
                                      build->get_column(0).view(), build->get_column(1).view(),
                                      env.stream, env.mr);
    ++env.spatial_join.point_equality_reads;
    if (equal.total == 0) return empty_page(env, left, right, sink);
    env.spatial_join.index_pairs += static_cast<std::uint64_t>(equal.total);
    auto const positions = [&](::cudf::column_view frame_rows, ::cudf::column_view rows) {
      return std::move(cudf_compat::gather(::cudf::table_view{{frame_rows}}, rows,
                                           ::cudf::out_of_bounds_policy::DONT_CHECK,
                                           ::cudf::negative_index_policy::NOT_ALLOWED,
                                           env.stream, env.mr, env.mr)
                           ->release()
                           .front());
    };
    for (std::int64_t first = 0; first < equal.total;) {
      auto const count = static_cast<::cudf::size_type>(
          std::min<std::int64_t>(static_cast<std::int64_t>(page), equal.total - first));
      auto probe_rows = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32},
                                                    count, ::cudf::mask_state::UNALLOCATED,
                                                    env.stream, env.mr);
      auto build_rows = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32},
                                                    count, ::cudf::mask_state::UNALLOCATED,
                                                    env.stream, env.mr);
      equal_point_pairs(equal, first, probe_rows->mutable_view(), build_rows->mutable_view(),
                        env.stream);
      env.spatial_join.point_equality_max_pairs =
          std::max(env.spatial_join.point_equality_max_pairs, static_cast<std::uint64_t>(count));
      if (!emit_pages(env, left, right, positions(probe->get_column(2).view(), probe_rows->view()),
                      positions(build->get_column(2).view(), build_rows->view()), page,
                      region.residuals, sink, matches)) {
        return false;
      }
      first += count;
    }
    return true;
  }

  // Keyed self-pairs: both inputs are the same rows of one geometry, so one
  // index over the left input, with its key column as the group keys, pairs
  // each unordered pair of rows with distinct keys once, the smaller key
  // first; the pairs take the comparison's orientation, both orders for
  // `<>`. Declines inputs that are not the same rows, a key of another type
  // and rows repeated by a breaker.
  std::optional<bool> keyed_pairs(Env& env, GeometryColumn const& first,
                                  GeometryColumn const& second, OperandLabels const& labels,
                                  Frame const& left, Frame const& right, PageSink const& sink,
                                  MatchState* matches) {
    using Orientation = SpatialJoinRegion::KeyedSelfPairs::Orientation;
    auto const& keyed = *region.keyed;
    auto const& left_geometry = region.operand_reads_left[0] ? first : second;
    auto const& right_geometry = region.operand_reads_left[0] ? second : first;
    if (left_geometry.handle != right_geometry.handle || left_geometry.lineage != 0 ||
        right_geometry.lineage != 0 ||
        left_geometry.base_first_row != right_geometry.base_first_row ||
        !same_rows(env, left, right)) {
      return std::nullopt;
    }
    auto& index = prepared->keyed;
    if (index.prepared() && index.frame() != &left) index.reset();
    if (!index.prepared()) {
      auto const key = evaluate(env, keyed.keys[0], operand_frame(left, true, region.left_fields));
      std::shared_ptr<::cudf::column> keep;
      auto const values = as_column(env, key, left.rows, keep);
      std::unique_ptr<::cudf::column> keys;
      if (values.type().id() == ::cudf::type_id::INT32) {
        // An Int32 key compared by equality binds unwidened; widening is exact.
        keys = ::cudf::cast(values, ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr);
      } else if (values.type().id() == ::cudf::type_id::INT64) {
        keys = std::make_unique<::cudf::column>(values, env.stream, env.mr);
      } else {
        return std::nullopt;
      }
      index.prepare(env, left, left_geometry, "spatial join keyed self-pairs", keys->view());
      if (!index.empty() && !index.reused()) ++env.spatial_join.index_preparations;
    }
    if (index.repeated_rows() != nullptr) {
      index.reset();
      return std::nullopt;
    }
    ++env.spatial_join.keyed_runs;
    if (index.empty()) {
      value_errors(env, first, second, labels, left, right);
      return empty_page(env, left, right, sink);
    }
    double radius = 0.0;
    if (region.predicate == Call::kDWithin) {
      auto const literal = values_internal::literal_radius(env, region.radius);
      if (!literal.has_value()) return empty_page(env, left, right, sink);
      radius = *literal;
    }
    // The cursor pairs (low, high) by key and evaluates `low op high`: the
    // SQL first operand is the low row when it reads the input the
    // comparison puts first, else the converse operation applies.
    auto const first_low = (keyed.orientation == Orientation::kDescending) !=
                           region.operand_reads_left[0];
    auto const operation = spatial_operation(region.predicate);
    auto const unequal = keyed.orientation == Orientation::kUnequal;
    auto const bounds = page_bounds(env, left, right, index.info().rows, index.info().rows, 1);
    auto capacity = unequal ? std::max<std::uint64_t>(1, bounds.cursor / 2) : bounds.cursor;
    if (env.spatial_join.first_page_capacity == 0) {
      env.spatial_join.first_page_capacity = capacity;
    }
    auto const source = region_pair_source(
        env, index.index(), index.info(), index.index(), index.info(),
        first_low || unequal ? operation : point_first_operation(operation), true, radius,
        !first_low && !unequal, RegionPairs::kAll, 0, true);
    bool emitted = false;
    for (;;) {
      auto batch = source->next(env, capacity);
      if (!batch.has_value()) break;
      if (batch->points->size() == 0) continue;
      env.spatial_join.index_pairs += static_cast<std::uint64_t>(batch->points->size());
      auto low = std::move(batch->points);
      auto high = std::move(batch->regions);
      index.to_frame(env, low, high);
      index.to_frame(env, high, low);
      std::unique_ptr<::cudf::column> left_map;
      std::unique_ptr<::cudf::column> right_map;
      if (keyed.orientation == Orientation::kAscending) {
        left_map = std::move(low);
        right_map = std::move(high);
      } else if (keyed.orientation == Orientation::kDescending) {
        left_map = std::move(high);
        right_map = std::move(low);
      } else {
        // Each pair's two orders side by side, so a page holds both and the
        // overlap evaluator measures the pair once (measured_overlaps).
        left_map = ::cudf::interleave_columns(::cudf::table_view{{low->view(), high->view()}},
                                              env.stream, env.mr);
        right_map = ::cudf::interleave_columns(::cudf::table_view{{high->view(), low->view()}},
                                               env.stream, env.mr);
      }
      emitted = true;
      if (!emit_pages(env, left, right, std::move(left_map), std::move(right_map), bounds.page,
                      keyed.residuals, sink, matches)) {
        return false;
      }
    }
    if (!emitted) return empty_page(env, left, right, sink);
    return true;
  }

  // Whether two resident inputs hold the same rows in the same order.
  static bool same_rows(Env& env, Frame const& left, Frame const& right) {
    if (&left == &right) return true;
    if (left.rows != right.rows || !left.lineage.empty() || !right.lineage.empty()) return false;
    if (left.dense_first.has_value() && right.dense_first.has_value()) {
      return *left.dense_first == *right.dense_first;
    }
    if (left.row_ids == nullptr || right.row_ids == nullptr) return false;
    if (left.rows == 0) return true;
    auto const equal = ::cudf::binary_operation(left.row_ids->view(), right.row_ids->view(),
                                              ::cudf::binary_operator::EQUAL,
                                              ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
                                              env.mr);
    auto const all = ::cudf::reduce(equal->view(), *::cudf::make_all_aggregation<::cudf::reduce_aggregation>(),
                                  ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
    auto const& value = static_cast<::cudf::numeric_scalar<bool> const&>(*all);
    return value.is_valid(env.stream) && value.value(env.stream);
  }

  // pairs() past its NULL sides: `first` and `second` are the SQL operands,
  // which a Point x Point ST_DWithin run may convert to the Point layout.
  bool run_pairs(Env& env, GeometryColumn& first, GeometryColumn& second,
                 OperandLabels const& labels, Frame const& left, Frame const& right,
                 Streamed streamed, PageSink const& sink, MatchState* matches) {
    if (first.constant || second.constant) {
      constant_operand_run(env, first, second, labels, left, right);
      return empty_page(env, left, right, sink);
    }
    if (auto done = condition_strategy(env, first, second, labels, left, right, streamed, sink, matches)) {
      return *done;
    }
    if (!prepared->decided) {
      // Without non-EMPTY rows, a decode's default family must not fix the
      // strategy for a later chunk. Point DWithin still needs its cursor's
      // checks on non-NULL EMPTY pairs.
      point_layout_operands(env, first, second, left, right);
      auto const first_present = geometry_any_nonempty(env, first);
      auto const second_present = geometry_any_nonempty(env, second);
      if (!first_present || !second_present) {
        if (region.predicate == Call::kDWithin && point_geometry(first) && point_geometry(second)) {
          // The cursor checks non-NULL EMPTY pairs for radius/SRID errors.
          // Cache the resident grid without deciding the moving side's family.
          auto const left_grid = streamed == Streamed::kRight;
          return point_pairs(env, left, right, first, second, prepared->grid, left_grid,
                             region.operand_reads_left[0] != left_grid, sink, matches);
        }
        if ((!first_present && !streams(0, streamed)) ||
            (!second_present && !streams(1, streamed))) {
          prepared->decided = true;
          prepared->no_pairs = true;
        }
        value_errors(env, first, second, labels, left, right);
        return empty_page(env, left, right, sink);
      }
      if (!decide(env, first, second, streamed))
        return generic_pairs(env, left, right, sink, matches);
      if (partitioned && prepared->region_pair) {
        not_executable(stage, "a partitioned join side is the grid of a Point x Point "
                              "ST_DWithin join or the region side of a Point x region join "
                              "only; observed families " +
                                  family_names(first.family_mask) + " and " +
                                  family_names(second.family_mask),
                       CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL);
      }
      // Admission takes a LEFT, SEMI or ANTI join's partitioned side as the
      // grid of a Point x Point ST_DWithin join only.
      if (partitioned && !prepared->point_point && region.preserves_left()) {
        not_executable(stage, "a partitioned side of a LEFT, SEMI or ANTI join is the grid of "
                              "a Point x Point ST_DWithin join only; observed families " +
                                  family_names(first.family_mask) + " and " +
                                  family_names(second.family_mask),
                       CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL);
      }
    } else if (prepared->region_pair) {
      // A later chunk of a region-pair probe side: still rows a region
      // index holds. A chunk whose relation has no rows pairs nothing,
      // whatever its column holds.
      auto const probe_sql = region.operand_reads_left[0] == prepared->index_left ? 1 : 0;
      auto const& probe = probe_sql == 1 ? second : first;
      if ((region.operand_reads_left[probe_sql] ? left : right).rows == 0) {
        return empty_page(env, left, right, sink);
      }
      if (!region_pair_geometry_for(probe, region.predicate)) {
        not_executable(stage, "the region probe chunk has observed family " +
                                  family_names(probe.family_mask),
                                  CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL);
      }
    } else if (!prepared->no_pairs) {
      // The Point side's later chunks must remain Points; a contradiction
      // permits the caller to replan the join from observed families.
      auto& points_value = prepared->point_operand_first ? first : second;
      if (prepared->point_point && !partitioned && !point_geometry(points_value)) {
        if (auto operand = point_operand_or_decline(env, points_value, prepared->point_left ? left : right)) {
          points_value = std::move(*operand);
        } else if (points_value.kind == CUGEO_GEOMETRY_CUDA_REGION &&
                   (points_value.family_mask & ~std::uint32_t{CUGEO_GEOMETRY_CUDF_FAMILY_POINT}) == 0 &&
                   region_pair_geometry_for(first, region.predicate) &&
                   region_pair_geometry_for(second, region.predicate)) {
          // The conversion declined: this run and every later one take the
          // region-pair strategy the unconverted operands select, the
          // gridded side indexed instead. Earlier runs' pairs stand.
          prepared->point_point = false;
          prepared->grid.reset();
          prepared->region_pair = true;
          prepared->index_left = prepared->grid_left;
        }
      }
      if (!prepared->region_pair && !point_geometry(points_value)) {
        // Only NULL Point rows (a NULL-only chunk under a declared family
        // mask decodes in the region layout): the strict predicate pairs none
        // of them and raises nothing.
        if (!any_present(env, prepared->point_operand_first ? 0 : 1, points_value, left, right)) {
          return empty_page(env, left, right, sink);
        }
        not_executable(stage, "the Point probe chunk has observed family " +
                                  family_names(points_value.family_mask) +
                                  non_point_row_note(env, points_value, ""),
                                  CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL);
      }
    }
    if (prepared->point_point) return point_pairs(env, left, right, first, second, prepared->grid, prepared->grid_left,
                                        prepared->point_operand_first, sink, matches);
    if (prepared->region_pair) return region_pairs(env, left, right, first, second, labels, sink, matches);
    auto const& region_input = prepared->point_left ? right : left;
    auto const& point_input = prepared->point_left ? left : right;
    auto const& regions_value = prepared->point_operand_first ? second : first;
    auto const& points_value = prepared->point_operand_first ? first : second;
    if (!prepared->no_pairs && !prepared->regions.prepared()) {
      prepared->regions.prepare(env, region_input, regions_value, "spatial join");
      if (prepared->regions.empty()) {
        // A partition without region rows: the next one may hold some.
        prepared->no_pairs = !partitioned;
      } else if (!prepared->regions.reused()) {
        ++env.spatial_join.index_preparations;
      }
    }
    if (prepared->regions.prepared() && &region_input != prepared->regions.frame()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial join region frame changed");
    }
    if (prepared->no_pairs || prepared->regions.empty() || points_value.family_mask == 0 || point_input.rows == 0) {
      value_errors(env, first, second, labels, left, right);
      return empty_page(env, left, right, sink);
    }
    std::optional<double> radius;
    if (region.predicate == Call::kDWithin) {
      radius = values_internal::literal_radius(env, region.radius);
      if (!radius.has_value()) {  // NULL radius: DWithin is NULL, no pair
        return empty_page(env, left, right, sink);
      }
    }
    auto const point_region = prepared->point_operand_first;  // SQL operand order
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("inspect spatial join Points");
    auto const status =
        cugeo_geometry_cuda_geometry_get_info(env.spatial, points_value.handle, &info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "inspect spatial join Points");
    }
    // Topology predicates classify each distinct Point once (cugeo-geometry-cuda's
    // per-Point classification, Point first). It performs no CRS check, so
    // it runs only where the Point and region CRS agree; DWithin, a CRS
    // mismatch (the cursor raises it in SQL operand order) and an execution
    // whose classification cugeo-geometry-cuda declined use the pair cursor.
    auto const classify = region.predicate != Call::kDWithin && !classify_declined &&
                          info.identity.srid == prepared->regions.info().region_identity.srid;
    // EXISTS preflights its complete domain. Equal CRS and XY operands make
    // that domain the pair route's.
    // Both traversals normalize every selected Point, including after a hit.
    constexpr auto kExistenceFamilies =
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
    auto const existence = existence_decides(left, right) && region.predicate != Call::kDWithin &&
        info.identity.srid == prepared->regions.info().region_identity.srid &&
        info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY &&
        (regions_value.family_mask & ~std::uint32_t{kExistenceFamilies}) == 0;
    // Region-left EXISTS, like the REGION_POINT cursor, needs all domain
    // Points. Distinct Point compaction is shared with pair execution.
    auto const domain = point_domain(
        env, point_input, points_value, info.identity,
        ((existence && !prepared->point_left) || (!classify && !point_region))
            ? DomainShape::kWhole : DomainShape::kDistinct);
    if (existence) {
      auto region_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
      diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      env.spatial_call("inspect spatial join existence regions");
      auto const inspected = cugeo_geometry_cuda_geometry_get_info(env.spatial, regions_value.handle,
                                                      &region_info, &diagnostic);
      if (inspected != CUGEO_GEOMETRY_CUDA_SUCCESS) {
        throw_spatial_failure(inspected, diagnostic, "inspect spatial join existence regions");
      }
      if (region_info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) {
        auto const consume = [&](::cudf::column_view selected) {
          if (prepared->point_left && !domain.groups.has_value()) {
            auto const positions = offset_ids(selected, domain.offset,
                                               ::cudf::data_type{::cudf::type_id::INT32},
                                               env.stream, env.mr);
            matches->mark(positions->view(), env.stream);
            return;
          }
          std::unique_ptr<::cudf::table> source_rows;
          if (prepared->point_left) {
            source_rows = cudf_compat::gather(
                ::cudf::table_view{{domain.groups->distinct->view()}}, selected,
                ::cudf::out_of_bounds_policy::DONT_CHECK,
                ::cudf::negative_index_policy::NOT_ALLOWED, env.stream, env.mr, env.mr);
            selected = source_rows->view().column(0);
          }
          auto const rows = geometry_rows(env, left, prepared->point_left ? points_value : regions_value);
          auto const ids = ::cudf::cast(rows->view(), ::cudf::data_type{::cudf::type_id::UINT64},
                                       env.stream, env.mr);
          auto const kept = ::cudf::contains(selected, ids->view(), env.stream, env.mr);
          auto const positions = row_positions(env, left.rows);
          auto const marked = cudf_compat::apply_retention_mask(
              ::cudf::table_view{{positions->view()}}, kept->view(), env.stream, env.mr);
          matches->mark(marked->view().column(0), env.stream);
        };
        if (existence_rows(
                env, domain, prepared->regions.index(), prepared->regions.info(),
                prepared->point_operand_first == prepared->point_left
                    ? spatial_operation(region.predicate)
                    : point_first_operation(spatial_operation(region.predicate)),
                prepared->point_left, consume)) {
          return true;
        }
      }
    }
    auto const bounds =
        page_bounds(env, left, right, domain.rows, prepared->regions.info().rows, domain.multiplicity());
    auto capacity = bounds.cursor;
    if (env.spatial_join.first_page_capacity == 0) {
      env.spatial_join.first_page_capacity = capacity;
    }
    auto const operation = spatial_operation(region.predicate);
    constexpr std::uint64_t kClassifiedPairBytes = 8;  // two INT32 rows per pair
    // Residuals over a second Point operand and this join's region geometry
    // are served by the prepared index (filtering the pairs below); the rest
    // are evaluated per pair on each page.
    auto const* residuals = &region.residuals;
    if (indexed.has_value()) {
      residuals = &indexed->prepare_run(env, region.residuals, point_input, region_input,
                                        regions_value, prepared->regions,
                                        page_pairs(bounds.page, kClassifiedPairBytes, left,
                                                   right));
    }
    auto const source =
        classify
            ? classified_source(env.retained_leases, domain, prepared->regions.index(), prepared->regions.info(),
                                point_region ? operation : point_first_operation(operation),
                                page_pairs(bounds.page, kClassifiedPairBytes, left, right))
            : cursor_source(env, domain, prepared->regions.index(), prepared->regions.info(),
                            PairRequest{operation,
                                        point_region ? std::uint32_t{CUGEO_GEOMETRY_CUDA_POINT_REGION}
                                                     : std::uint32_t{CUGEO_GEOMETRY_CUDA_REGION_POINT},
                                        radius},
                            0);
    bool emitted = false;
    for (;;) {
      auto batch = source->next(env, capacity);
      if (source->declined()) classify_declined = true;
      if (!batch.has_value()) break;
      if (batch->points->size() == 0) continue;
      env.spatial_join.index_pairs += static_cast<std::uint64_t>(batch->points->size());
      // Domain Point -> Point frame positions (every frame row reading it).
      std::unique_ptr<::cudf::column> point_map;
      std::unique_ptr<::cudf::column> region_map;
      if (domain.groups.has_value()) {
        if (batch->expanded.has_value()) ++env.spatial_join.counted_expansions;
        auto expanded = expand_groups(*batch, *domain.groups, env.stream, env.mr);
        point_map = std::move(expanded.points);
        region_map = std::move(expanded.regions);
      } else {
        point_map = std::move(batch->points);
        region_map = std::move(batch->regions);
      }
      if (indexed.has_value() && indexed->active()) {
        indexed->filter(env, point_map, region_map);
        if (point_map->size() == 0) continue;
      }
      emitted = true;
      // Region geometry row -> region frame position.
      prepared->regions.to_frame(env, region_map, point_map);
      if (!emit_pages(env, left, right, std::move(prepared->point_left ? point_map : region_map),
                      std::move(prepared->point_left ? region_map : point_map), bounds.page, *residuals,
                      sink, matches)) {
        return false;
      }
    }
    if (!emitted) return empty_page(env, left, right, sink);
    return true;
  }

  // Every pair of one region x region run: the moving (probe) side's rows,
  // indexed for this run, against the resident side's index (prepared on
  // the first run), page by page; false when the sink stopped the run.
  bool region_pairs(Env& env, Frame const& left, Frame const& right,
                    GeometryColumn const& first, GeometryColumn const& second,
                    OperandLabels const& labels, PageSink const& sink, MatchState* matches) {
    auto const& resident_input = prepared->index_left ? left : right;
    auto const& probe_input = prepared->index_left ? right : left;
    auto const resident_first = region.operand_reads_left[0] == prepared->index_left;
    auto const& resident_value = resident_first ? first : second;
    auto const& probe_value = resident_first ? second : first;
    // Covers skips EMPTY before checking labels; CoveredBy checks labels first.
    // Reversing the index operation must preserve the SQL operation's error domain.
    if (resident_first && region.predicate == Call::kCoveredBy)
      value_errors(env, first, second, labels, left, right);
    if (!prepared->no_pairs && !prepared->regions.prepared()) {
      prepared->regions.prepare(env, resident_input, resident_value, "spatial join");
      if (prepared->regions.empty()) {
        prepared->no_pairs = true;
      } else if (!prepared->regions.reused()) {
        ++env.spatial_join.index_preparations;
      }
    }
    if (prepared->regions.prepared() && &resident_input != prepared->regions.frame()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial join region frame changed");
    }
    if (prepared->no_pairs || probe_value.family_mask == 0 || probe_input.rows == 0) {
      value_errors(env, first, second, labels, left, right);
      return empty_page(env, left, right, sink);
    }
    double radius = 0.0;
    if (region.predicate == Call::kDWithin) {
      auto const literal = values_internal::literal_radius(env, region.radius);
      if (!literal.has_value()) {  // NULL radius: DWithin is NULL, no pair
        return empty_page(env, left, right, sink);
      }
      radius = *literal;
    }
    RegionIndex probe;
    probe.prepare(env, probe_input, probe_value, "spatial join probe");
    if (probe.empty()) {
      value_errors(env, first, second, labels, left, right);
      return empty_page(env, left, right, sink);
    }
    if (!probe.reused()) ++env.spatial_join.probe_index_preparations;
    // The cursor evaluates `probe op resident`: a resident first operand
    // takes the converse (Contains <-> Within, Covers <-> CoveredBy), or
    // under ST_DWithin measures in SQL argument order. A SEMI or ANTI join over
    // ST_Intersects that existence decides defers each numeric refusal to its
    // preserved row, where a match of any run absorbs it (refuse_rows), and
    // walks the preserved side's rows to their first match. With the left
    // input indexed (the right one moves) those are every resident left row,
    // walked once per run: only a probe chunk with at least as many rows
    // takes that walk. A smaller one probes the left index as pairs, walking
    // its own rows, and runs again as a first match once a pair leaves the
    // numeric envelope.
    auto const operation = spatial_operation(region.predicate);
    auto const deferred = region.predicate == Call::kIntersects && existence_decides(left, right);
    auto first_match = deferred && (!prepared->index_left ||
                                    probe.info().rows >= prepared->regions.info().rows);
    // An advance's refused pairs, two UINT64 ids each, live beside its page.
    constexpr std::uint64_t kRefusedPairBytes = 2 * sizeof(std::uint64_t);
    auto const bounds = page_bounds(env, left, right, probe.info().rows,
                                    prepared->regions.info().rows, probe.multiplicity(),
                                    deferred ? kRefusedPairBytes : 0);
    auto capacity = bounds.cursor;
    if (env.spatial_join.first_page_capacity == 0) {
      env.spatial_join.first_page_capacity = capacity;
    }
    bool emitted = false;
    for (;; first_match = true) {
      auto const resident_left = first_match && prepared->index_left;
      if (first_match) ++env.spatial_join.region_first_match_runs;
      // One refused pair per page pair, within a quarter of the device memory
      // available now.
      auto const refused_capacity =
          first_match ? std::min(bounds.page,
                                 std::max<std::uint64_t>(
                                     1, env.available_device_bytes() / 4 / kRefusedPairBytes))
                      : 0;
      auto const pairs = first_match ? RegionPairs::kFirstMatch
                         : deferred  ? RegionPairs::kAllOrDecline
                                     : RegionPairs::kAll;
      auto const source =
          resident_left
              ? region_pair_source(env, prepared->regions.index(), prepared->regions.info(),
                                   probe.index(), probe.info(), operation, true, 0.0, false,
                                   pairs, refused_capacity)
              : region_pair_source(env, probe.index(), probe.info(), prepared->regions.index(),
                                   prepared->regions.info(),
                                   resident_first ? point_first_operation(operation) : operation,
                                   true, radius, resident_first, pairs, refused_capacity);
      auto const& preserved = resident_left ? prepared->regions : probe;
      for (;;) {
        auto batch = source->next(env, capacity);
        if (auto refused = source->refused(env)) {
          refuse_rows(env, preserved, std::move(*refused), matches);
        }
        if (!batch.has_value()) break;
        if (batch->points->size() == 0) continue;
        env.spatial_join.index_pairs += static_cast<std::uint64_t>(batch->points->size());
        emitted = true;
        // Geometry rows -> frame positions on both sides.
        auto probe_map = std::move(resident_left ? batch->regions : batch->points);
        auto resident_map = std::move(resident_left ? batch->points : batch->regions);
        probe.to_frame(env, probe_map, resident_map);
        prepared->regions.to_frame(env, resident_map, probe_map);
        if (!emit_pages(env, left, right,
                        std::move(prepared->index_left ? resident_map : probe_map),
                        std::move(prepared->index_left ? probe_map : resident_map), bounds.page,
                        region.residuals, sink, matches)) {
          return false;
        }
      }
      if (!source->declined()) break;
    }
    if (!emitted) return empty_page(env, left, right, sink);
    return true;
  }

  // Records each preserved row of `refused` (geometry rows of `preserved`,
  // refused by one cursor advance: no match, a candidate outside the numeric envelope)
  // as that row's error witness in `matches`: a match in any run absorbs it,
  // and a row still unmatched raises it where its membership is demanded
  // (semi-anti-joins.md). The refused source pairs stay on the device as the
  // witness rows; only a raised error reads and names its pair.
  void refuse_rows(Env& env, RegionIndex const& preserved, RowPairs refused,
                   MatchState* matches) const {
    if (matches == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "refused spatial join rows without match state");
    }
    StatusError const refusal{map_spatial_status(CUGEO_GEOMETRY_CUDA_UNSUPPORTED),
                              "ST_Intersects source pair exceeds the exact region numeric envelope"};
    RowEvaluation const name_pair = [refusal](Env& env, Frame const& pair) -> Column {
      std::int32_t rows[2]{};
      for (std::size_t side = 0; side < 2; ++side) {
        require_cuda(cudaMemcpyAsync(&rows[side], pair.columns[side].view.data<std::int32_t>(),
                                     sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                     env.stream.get()),
                     "read refused spatial join pair");
      }
      require_cuda(cudaStreamSynchronize(env.stream.get()), "read refused spatial join pair");
      throw StatusError(refusal.status(), "ST_Intersects source pair (" + std::to_string(rows[0]) +
                                              ", " + std::to_string(rows[1]) +
                                              ") exceeds the exact region numeric envelope");
    };
    auto const count = refused.points->size();
    auto witness = std::make_shared<Frame>();
    witness->rows = count;
    for (auto* ids : {&refused.points, &refused.regions}) {
      Column column;
      column.owned = std::make_shared<::cudf::column>((*ids)->view(), env.stream, env.mr);
      column.view = column.owned->view();
      witness->columns.push_back(std::move(column));
    }
    // Pair p is row p of the witness, carried along each frame row of its
    // preserved geometry row: name 1 << kRowErrorNameShift | p.
    auto rows = std::move(refused.points);
    auto ordinals = ::cudf::sequence(count, ::cudf::numeric_scalar<std::int32_t>(0, true, env.stream),
                                   env.stream, env.mr);
    preserved.to_frame(env, rows, ordinals);
    Column errors;
    errors.errors = std::shared_ptr<::cudf::column>(::cudf::binary_operation(
        ordinals->view(),
        ::cudf::numeric_scalar<std::int64_t>(std::int64_t{1} << kRowErrorNameShift, true,
                                           env.stream),
        ::cudf::binary_operator::ADD, ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr));
    errors.error_list = std::make_shared<std::vector<RowErrorName>>(
        std::vector<RowErrorName>{RowErrorName{refusal, std::move(witness), name_pair}});
    matches->mark_errored(env, rows->view(), errors);
  }

  // Every pair of one Point x Point DWithin run: the probe side's frame
  // rows against the supplied grid of resident rows, page by page; false
  // when the sink stopped the run.
  bool point_pairs(Env& env, Frame const& left, Frame const& right, GeometryColumn const& first,
                    GeometryColumn const& second, PointGridIndex& index, bool grid_on_left,
                    bool probe_first, PageSink const& sink, MatchState* matches) {
    auto const& grid_input = grid_on_left ? left : right;
    auto const& probe_input = grid_on_left ? right : left;
    auto const& probe_value = probe_first ? first : second;
    auto const& grid_value = probe_first ? second : first;
    auto const radius = values_internal::literal_radius(env, region.radius);
    if (!radius.has_value()) return empty_page(env, left, right, sink);  // NULL radius
    if (!index.prepared()) index.prepare(env, grid_input, grid_value, *radius);
    if (&grid_input != index.frame()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial join grid frame changed");
    }
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("inspect spatial join Points");
    auto const status =
        cugeo_geometry_cuda_geometry_get_info(env.spatial, probe_value.handle, &info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "inspect spatial join Points");
    }
    auto const domain =
        point_domain(env, probe_input, probe_value, info.identity, DomainShape::kFrameOrder);
    auto const bounds = page_bounds(env, left, right, domain.rows,
                                    static_cast<std::uint64_t>(grid_input.rows));
    auto capacity = bounds.cursor;
    if (env.spatial_join.first_page_capacity == 0) {
      env.spatial_join.first_page_capacity = capacity;
    }
    // SQL operand 0 is the grid's when the probe is operand 1.
    auto const source = index.source(env, domain, !probe_first);
    bool emitted = false;
    for (;;) {
      auto batch = source->next(env, capacity);
      if (!batch.has_value()) break;
      if (batch->points->size() == 0) continue;
      env.spatial_join.index_pairs += static_cast<std::uint64_t>(batch->points->size());
      emitted = true;
      auto probe_at = ColumnPtr(batch->points.release());
      auto grid_at = ColumnPtr(batch->regions.release());
      if (!emit(env, left, right, grid_on_left ? grid_at : probe_at, grid_on_left ? probe_at : grid_at,
                region.residuals, sink, matches)) {
        ++env.spatial_join.early_stops;
        return false;
      }
    }
    if (!emitted) return empty_page(env, left, right, sink);
    return true;
  }

  // ---- LEFT join (contract §10) ------------------------------------------

  // The preserved left rows the complete match `state` decides, as pages of
  // at most the page capacity; false when the sink stopped. LEFT: the rows
  // no pair matched, null-extended. SEMI (ANTI): the rows some (no) pair
  // matched, in left order, left fields only, at least one (possibly
  // empty) page.
  bool unmatched(Env& env, Frame const& left, MatchState const& state,
                 PageSink const& sink) const {
    // Witnesses a match absorbed carry no mark into the output pages.
    std::int32_t unresolved{};
    auto const positions = state.possible_rows(region.semi_join, env.stream, env.mr, &unresolved);
    auto pending_left = left;
    if (unresolved != 0) add_membership_errors(env, pending_left, state.unresolved_errors(env));
    auto const total = positions->size();
    env.spatial_join.unmatched_rows += static_cast<std::uint64_t>(total);
    if (filtering()) {
      ++env.spatial_join.pages;
      ++env.spatial_join.unmatched_pages;
      return emit_left_rows(env, pending_left, positions->view(),
                            page_bounds(env, left, left, 1, 1).page, sink);
    }
    auto const step = static_cast<::cudf::size_type>(std::min<std::uint64_t>(
        page_bounds(env, left, *null_right, 1, 1).page, static_cast<std::uint64_t>(total)));
    for (::cudf::size_type begin = 0, end = 0; begin < total; begin = end) {
      end = page_end(begin, step, total);
      auto const map = std::make_shared<::cudf::column>(
          ::cudf::slice(positions->view(), {begin, end}).front(), env.stream, env.mr);
      ++env.spatial_join.pages;
      ++env.spatial_join.unmatched_pages;
      if (!sink(page(env, pending_left, *null_right, map, nullptr))) return false;
    }
    return true;
  }

  void run(Env& env, Frame const& left, Frame const& right, Streamed streamed,
           PageSink const& sink) {
    if (!region.preserves_left()) {
      (void)pairs(env, left, right, streamed, sink, nullptr);
      return;
    }
    if (region.left_join && !null_right.has_value()) null_right = null_side(env, right);
    if (streamed == Streamed::kLeft) {
      // The preserved input moves (a streamed chunk or an upstream page):
      // each of its rows meets every region in this run, so its match state
      // is complete here and its unmatched rows are emitted now.
      MatchState local{left.rows, env.stream, env.mr};
      if (pairs(env, left, right, streamed, sink, &local)) {
        (void)unmatched(env, left, local, sink);
      }
      return;
    }
    // A resident preserved input: its rows meet the moving side over many
    // runs, so the state accumulates until finish() (after the stream, or at
    // the end of the root's pass).
    if (matches == nullptr) {
      matches = std::make_unique<MatchState>(left.rows, env.stream, env.mr);
    } else if (matches->rows() != left.rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "LEFT join preserved frame changed");
    }
    pending = true;
    if (!pairs(env, left, right, streamed, sink, matches.get()) || !filtering()) return;
    // A SEMI / ANTI join's rows wait for finish(); the run's page is empty.
    auto const none = ::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32});
    (void)emit_left_rows(env, left, none->view(), 1, sink);
  }

  void run_partition(Env& env, Frame const& left, Frame const& right, Streamed probe,
                     PageSink const& sink, bool first) {
    partitioned = true;
    if (!region.preserves_left()) {
      (void)pairs(env, left, right, probe, sink, nullptr);
      return;
    }
    if (probe != Streamed::kLeft) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partitioned LEFT join preserved side");
    }
    if (region.left_join && !null_right.has_value()) null_right = null_side(env, right);
    if (first || matches == nullptr || matches->rows() != left.rows) {
      matches = std::make_unique<MatchState>(left.rows, env.stream, env.mr);
    }
    pending = true;
    (void)pairs(env, left, right, probe, sink, matches.get());
  }

  void mark_matched(Env& env, Frame const& left, Frame const& right,
                    ::cudf::column_view positions) {
    if (!region.left_join) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "matched rows of an INNER join");
    }
    if (!null_right.has_value()) null_right = null_side(env, right);
    if (matches == nullptr) {
      matches = std::make_unique<MatchState>(left.rows, env.stream, env.mr);
    } else if (matches->rows() != left.rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "LEFT join preserved frame changed");
    }
    pending = true;
    if (positions.size() != 0) matches->mark(positions, env.stream);
  }

  std::unique_ptr<::cudf::column> take_unmatched(Env& env, Frame const& left) {
    if (!pending) return nullptr;
    pending = false;
    if (matches->rows() != left.rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "LEFT join preserved frame changed");
    }
    auto required = left;
    add_membership_errors(env, required, matches->unresolved_errors(env));
    (void)keep_winners(env, std::move(required), false);
    auto positions = matches->possible_rows(false, env.stream, env.mr);
    env.spatial_join.unmatched_rows += static_cast<std::uint64_t>(positions->size());
    matches->clear(env.stream);
    return positions;
  }

  bool finish(Env& env, Frame const& left, PageSink const& sink) {
    if (!pending) return true;
    pending = false;
    if (matches->rows() != left.rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "LEFT join preserved frame changed");
    }
    auto const done = unmatched(env, left, *matches, sink);
    matches->clear(env.stream);
    return done;
  }
};

SpatialJoinState::SpatialJoinState(StagePlan const& plan, std::size_t stage)
    : impl_(std::make_unique<Impl>(plan, stage, plan.spatial_join(stage))) {}

SpatialJoinState::~SpatialJoinState() = default;

std::unique_ptr<PairJoinState> SpatialJoinState::new_pass() const {
  auto pass = std::make_unique<SpatialJoinState>(impl_->plan, impl_->stage);
  pass->impl_->prepared = impl_->prepared;
  if (impl_->prepared->decided && !impl_->prepared->point_point && !impl_->prepared->region_pair &&
      !impl_->region.residuals.empty()) {
    pass->impl_->indexed.emplace(impl_->plan, impl_->region.residuals,
                                 impl_->prepared->point_left, impl_->region.left_fields);
  }
  return pass;
}

void SpatialJoinState::run(Env& env, Frame const& left, Frame const& right,
                           Streamed streamed, PageSink const& sink) {
  impl_->run(env, left, right, streamed, sink);
}

Frame null_columns(Env& env, Frame const& frame) { return null_side(env, frame); }

Frame null_extended_rows(Env& env, Frame const& left, Frame const& right,
                         ::cudf::column_view positions, bool keep_left) {
  auto const map = std::make_shared<::cudf::column>(positions, env.stream, env.mr);
  return keep_left ? pair_frame(env, left, null_side(env, right), map, nullptr)
                   : pair_frame(env, null_side(env, left), right, nullptr, map);
}

bool emit_left_rows(Env& env, Frame const& left, ::cudf::column_view positions,
                    std::uint64_t page, std::function<bool(Frame const&)> const& sink) {
  auto const total = positions.size();
  if (total == 0) return sink(gather_relation(env, left, positions));
  auto const step = static_cast<::cudf::size_type>(
      std::clamp<std::uint64_t>(page, 1, static_cast<std::uint64_t>(total)));
  for (::cudf::size_type begin = 0, end = 0; begin < total; begin = end) {
    end = page_end(begin, step, total);
    if (!sink(gather_relation(env, left, ::cudf::slice(positions, {begin, end}).front()))) {
      return false;
    }
  }
  return true;
}

bool SpatialJoinState::unmatched_pending() const noexcept { return impl_->pending; }

bool SpatialJoinState::finish(Env& env, Frame const& left, PageSink const& sink) {
  return impl_->finish(env, left, sink);
}

void SpatialJoinState::mark_matched(Env& env, Frame const& left, Frame const& right,
                                    ::cudf::column_view positions) {
  impl_->mark_matched(env, left, right, positions);
}

void SpatialJoinState::run_partition(Env& env, Frame const& left, Frame const& right,
                                     Streamed probe, PageSink const& sink, bool first) {
  impl_->run_partition(env, left, right, probe, sink, first);
}

void SpatialJoinState::release_region() noexcept {
  impl_->prepared->regions.reset();
  impl_->prepared->grid.reset();
  for (auto& resident : impl_->prepared->topology_operands) resident.reset();
}

std::uint64_t SpatialJoinState::spill_matches(Env& env) {
  return impl_->matches == nullptr ? 0 : impl_->matches->spill(env.stream);
}

bool SpatialJoinState::matches_on_device() const noexcept {
  return impl_->matches != nullptr && !impl_->matches->spilled();
}

void SpatialJoinState::restore_matches(Env& env) {
  if (impl_->matches != nullptr) impl_->matches->restore(env.stream, env.mr);
}

std::unique_ptr<::cudf::column> SpatialJoinState::take_unmatched(Env& env, Frame const& left) {
  return impl_->take_unmatched(env, left);
}

}

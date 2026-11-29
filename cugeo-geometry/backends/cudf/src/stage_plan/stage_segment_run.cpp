// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_segment_run.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_fused.hpp"
#include "stage_plan/stage_guarded_eval.hpp"
#include "stage_plan/stage_row_errors.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>

#include <cstddef>
#include <map>
#include <optional>
#include <memory>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ColumnPtr = std::shared_ptr<::cudf::column>;

ColumnPtr gathered(Env& env, ::cudf::column_view values, ::cudf::column_view positions) {
  auto table = cudf_compat::gather(::cudf::table_view{{values}}, positions,
                                   ::cudf::out_of_bounds_policy::DONT_CHECK,
                                   ::cudf::negative_index_policy::NOT_ALLOWED, env.stream, env.mr,
                                   env.mr);
  return ColumnPtr(std::move(table->release().front()).release());
}

ColumnPtr none_kept() {
  return std::make_shared<::cudf::column>(::cudf::data_type{::cudf::type_id::INT32}, 0,
                                        rmm::device_buffer{}, rmm::device_buffer{}, 0);
}

// The lazy gather maps composed with one selection, by source map: columns
// that share a map share its composition. Each entry holds its source, so a
// key's address is not reused while the cache lives.
using ComposedMaps = std::map<::cudf::column const*, std::pair<ColumnPtr, ColumnPtr>>;

ColumnPtr composed(Env& env, ColumnPtr const& map, ColumnPtr const& local, ComposedMaps& maps) {
  auto& entry = maps[map.get()];
  if (entry.second == nullptr) {
    entry = {map, gathered(env, map->view(), local->view())};
    ++env.segment_maps_composed;
  }
  return entry.second;
}

// `column` at `local` (INT32 positions into its frame; null: every row), when
// it is a value or a scalar: a value gathers lazily, a lazy one composing its
// map. Nullopt for any other column.
std::optional<Column> value_at(Env& env, Column const& column, ColumnPtr const& local,
                               ComposedMaps& maps) {
  if (column.kind == Column::Kind::kScalar || local == nullptr || absent_column(column)) {
    return column;
  }
  if (column.kind != Column::Kind::kValue) return std::nullopt;
  return column.lazy != nullptr ? lazy_column(column, composed(env, column.lazy->map, local, maps))
                                : lazy_column(column, local);
}

// `frame` narrowed to its rows at `local`: value columns gather lazily,
// geometry aligns through the gathered row ids, and a published distance
// (Frame::distance) is gathered with the rows. Nullopt for what cannot
// follow a selection this way (positional geometry, a deferred value,
// row-error names or pair lineage).
std::optional<Frame> narrowed(Env& env, Frame const& frame, ColumnPtr const& local,
                              ComposedMaps& maps) {
  if (frame.row_errors != nullptr || !frame.lineage.empty()) {
    return std::nullopt;
  }
  Frame next;
  next.rows = local->size();
  next.streamed = frame.streamed;
  if (frame.distance != nullptr) {
    next.distance = gathered(env, frame.distance->view(), local->view());
    next.distance_source = frame.distance_source;
  }
  auto const ids = frame.row_ids != nullptr
                       ? frame.row_ids
                       : dense_row_ids(env, frame.dense_first.value_or(0), frame.rows);
  next.row_ids = composed(env, ids, local, maps);
  for (auto const& column : frame.columns) {
    if (column.errors != nullptr) return std::nullopt;
    if (column.kind == Column::Kind::kGeometry) {
      if (column.geometry.positional) return std::nullopt;
      next.columns.push_back(column);
      continue;
    }
    auto value = value_at(env, column, local, maps);
    if (!value.has_value()) return std::nullopt;
    next.columns.push_back(std::move(*value));
  }
  return next;
}

}

SegmentRun::SegmentRun(StagePlan const& plan, FusedChain const& chain)
    : plan_(plan), chain_(chain) {}

char const* SegmentRun::declines(Env&, Frame const& frame) const {
  if (has_deferred_errors(frame)) return "deferred row errors";
  if (!frame.lineage.empty()) return "a frame with lineage";
  return nullptr;
}

std::optional<SegmentRun::Rows> SegmentRun::run(Env& env, Frame const& frame) const {
  auto const relation_of = [&](std::size_t position) -> Relation const& {
    return plan_.relations()[plan_.stages()[chain_.stages[position]].first_relation];
  };
  std::size_t last = chain_.stages.size();
  for (std::size_t position = 0; position < chain_.stages.size(); ++position) {
    if (relation_of(position).kind == RelKind::kProject) last = position;
  }
  auto const decided = [&](std::size_t position) {
    auto const owner = plan_.stages()[chain_.stages[position]].first_relation;
    return owner < env.qualifications.size() && env.qualifications[owner].has_value();
  };
  Rows rows;
  rows.frame = frame;
  for (std::size_t position = 0; position < chain_.stages.size(); ++position) {
    auto const& relation = relation_of(position);
    if (relation.kind == RelKind::kProject) {
      if (position == last && chain_.last_input_holds_items) rows.last_input = rows.frame;
      rows.frame = apply_project(env, relation, rows.frame, chain_.demanded[position]);
      continue;
    }
    // The FILTERs from here that select together: this one, which may raise
    // and sees only the rows earlier selections kept, and each following one
    // whose condition cannot raise, evaluated over the same rows. Their
    // conditions are ANDed on the device and select once: one host read.
    std::vector<std::size_t> run{position};
    auto const facts = field_facts(env, rows.frame);
    while (!decided(position) && position + 1 < chain_.stages.size() &&
           relation_of(position + 1).kind == RelKind::kFilter && !decided(position + 1) &&
           !can_raise(plan_, relation_of(position + 1).condition, facts)) {
      run.push_back(++position);
    }
    if (rows.frame.rows == 0) continue;
    std::vector<Column> masks;
    bool none = false;
    for (auto const at : run) {
      auto const owner = plan_.stages()[chain_.stages[at]].first_relation;
      if (owner < env.qualifications.size() && env.qualifications[owner] == false) {
        none = true;
        break;
      }
      auto [value, distance] = filter_condition(env, relation_of(at), rows.frame);
      if (value.errors != nullptr) return std::nullopt;
      if (distance != nullptr && rows.frame.distance == nullptr) {
        rows.frame.distance = std::move(distance);
        rows.frame.distance_source = owner;
      }
      if (value.kind == Column::Kind::kScalar) {
        auto const& truth = static_cast<::cudf::numeric_scalar<bool> const&>(*value.scalar);
        if (truth.is_valid(env.stream) && truth.value(env.stream)) continue;
        none = true;
        break;
      }
      masks.push_back(std::move(value));
    }
    ColumnPtr local;
    if (none) {
      local = none_kept();
    } else if (masks.empty()) {
      continue;
    } else {
      std::vector<ColumnPtr> holds(masks.size());
      auto kept = as_column(env, masks.front(), rows.frame.rows, holds.front());
      ColumnPtr combined;
      for (std::size_t m = 1; m < masks.size(); ++m) {
        combined = ColumnPtr(::cudf::binary_operation(
                                 kept, as_column(env, masks[m], rows.frame.rows, holds[m]),
                                 ::cudf::binary_operator::NULL_LOGICAL_AND,
                                 ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr)
                                 .release());
        kept = combined->view();
      }
      local = ColumnPtr(true_positions(kept, env.stream, env.mr).release());
      ++env.segment_selections;
    }
    ComposedMaps maps;
    auto next = narrowed(env, rows.frame, local, maps);
    if (!next.has_value()) return std::nullopt;
    if (rows.last_input.has_value()) {
      rows.last_input = narrowed(env, *rows.last_input, local, maps);
      if (!rows.last_input.has_value()) return std::nullopt;
    }
    rows.frame = std::move(*next);
    rows.positions = rows.positions != nullptr ? composed(env, rows.positions, local, maps) : local;
  }
  return rows;
}

Frame SegmentRun::top_k(Env& env, Frame const& frame, Rows const& rows,
                        BoundaryOrderedLimitScratch& scratch) const {
  auto const& consumer = plan_.relations()[plan_.stages()[chain_.consumer].first_relation];
  // `local`: the candidates' positions in rows.frame (null: all of its rows).
  ColumnPtr local;
  if (static_cast<std::uint64_t>(rows.frame.rows) > consumer.limit) {
    local = ColumnPtr(top_positions(env, consumer, rows.frame, consumer.limit, scratch).release());
  }
  std::size_t last = chain_.stages.size();
  for (std::size_t position = 0; position < chain_.stages.size(); ++position) {
    auto const at = chain_.stages[position];
    if (plan_.relations()[plan_.stages()[at].first_relation].kind == RelKind::kProject) {
      last = position;
    }
  }
  ComposedMaps maps;
  // The last PROJECT's items the chain evaluated without row errors, at the
  // candidates; the others are evaluated over the candidates' rows alone.
  auto const items = [&](Relation const& relation, Frame const& input) {
    std::vector<bool> evaluate(relation.item_count, true);
    std::vector<Column> reused(relation.item_count);
    for (std::size_t i = 0; i < relation.item_count; ++i) {
      auto const& column = rows.frame.columns[i];
      if (!chain_.demanded[last][i] || column.errors != nullptr) continue;
      auto value = value_at(env, column, local, maps);
      if (!value.has_value()) continue;
      reused[i] = std::move(*value);
      evaluate[i] = false;
    }
    auto candidates = apply_project(env, relation, input, evaluate);
    for (std::size_t i = 0; i < relation.item_count; ++i) {
      if (!evaluate[i]) candidates.columns[i] = std::move(reused[i]);
    }
    return candidates;
  };
  if (last == chain_.stages.size() && local == nullptr) return rows.frame;
  if (rows.last_input.has_value()) {
    auto const& relation =
        plan_.relations()[plan_.stages()[chain_.stages[last]].first_relation];
    auto input = local == nullptr ? rows.last_input : narrowed(env, *rows.last_input, local, maps);
    if (input.has_value()) return items(relation, *input);
  }
  // The candidates passed every FILTER: only the PROJECTs run again, over
  // the candidates' frame rows.
  auto const chosen = rows.positions == nullptr ? local == nullptr
                                                      ? ColumnPtr(row_positions(env, frame.rows))
                                                      : local
                      : local == nullptr ? rows.positions
                                         : composed(env, rows.positions, local, maps);
  auto candidates = gather_relation(env, frame, chosen->view());
  for (std::size_t position = 0; position < chain_.stages.size(); ++position) {
    auto const& relation =
        plan_.relations()[plan_.stages()[chain_.stages[position]].first_relation];
    if (relation.kind != RelKind::kProject) continue;
    ++env.segment_replayed_projects;
    candidates = position == last ? items(relation, candidates)
                                  : apply_project(env, relation, candidates);
  }
  return candidates;
}
}

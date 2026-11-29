// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_runtime_internal.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_guarded_eval.hpp"
#include "stage_plan/stage_fused.hpp"
#include "stage_plan/stage_geometry_output.hpp"
#include "stage_plan/stage_numeric_keys.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_strategy.hpp"
#include "streaming_ordered_limit.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table_view.hpp>

#include <algorithm>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

using namespace runtime_internal;

namespace {

::cudf::null_order comparator_nulls(SortKey const& key) noexcept {
  // libcudf's null_order is comparator precedence (DESC reverses it with the
  // values); SQL's NULLS FIRST/LAST is the final position.
  return (!key.nulls_first) == key.descending ? ::cudf::null_order::BEFORE
                                              : ::cudf::null_order::AFTER;
}

// The relation's keys of `input`, then the frame's row id ascending. Row ids
// are unique within a frame, so the order is total. It is deterministic only
// where the row ids are: rows descending from a Read carry their source row
// id (stable across runs and chunkings), but the rows an AGGREGATE mints
// carry their group's position in libcudf's hash groupby output, which is
// unspecified. Ties between groups with equal sort keys therefore resolve in
// an unspecified order (as SQL permits); a test must not depend on it.
OrderKeyColumns total_order_keys(Env& env, Relation const& relation, Frame const& input) {
  (void)keep_winners(env, input, false);
  ++env.row_sorts;
  OrderKeyColumns columns;
  append_order_keys(env, env.plan.sort_keys().subspan(relation.first_item, relation.item_count),
                    input, columns);
  columns.keys.push_back(input.row_ids->view());
  columns.orders.push_back(::cudf::order::ASCENDING);
  columns.nulls.push_back(::cudf::null_order::AFTER);
  // PAIRS: row_ids + lineage identify a row (a total order over pairs).
  for (auto const& ids : input.lineage) {
    columns.keys.push_back(ids->view());
    columns.orders.push_back(::cudf::order::ASCENDING);
    columns.nulls.push_back(::cudf::null_order::AFTER);
  }
  return columns;
}

std::unique_ptr<::cudf::column> ordering(Env& env, Relation const& relation,
                                       Frame const& input) {
  auto const columns = total_order_keys(env, relation, input);
  return cudf_compat::sorted_order(::cudf::table_view{columns.keys}, columns.orders,
                                   columns.nulls, env.stream, env.mr, env.mr);
}

}

void append_order_keys(Env& env, std::span<SortKey const> sort_keys, Frame const& input,
                       OrderKeyColumns& out) {
  auto& keep = out.keep;
  auto& keys = out.keys;
  auto& orders = out.orders;
  auto& nulls = out.nulls;
  for (auto const& key : sort_keys) {
    auto const value = evaluate(env, key.expression, input);
    ColumnPtr hold;
    ::cudf::column_view view;
    if (value.kind == Column::Kind::kGeometry) {
      // Encoded byte order must match geometry btree ordering.
      hold = ColumnPtr(geometry_order_keys(env, input, value.geometry, env.mr).release());
      view = hold->view();
    } else {
      view = as_column(env, value, input.rows, hold);
    }
    if (hold) keep.push_back(hold);
    auto const logical = env.plan.expressions()[key.expression].type.logical;
    if (logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
      keep.push_back(ColumnPtr(float64_keys(env, view).release()));
      view = keep.back()->view();
    } else if (logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
      // The printed (rounded) value, not the text: two or three key columns
      // that order as one (see stage_numeric_keys.hpp).
      auto parts = numeric_order_keys(view, env.stream, env.mr);
      for (std::size_t part = 0; part + 1 < parts.size(); ++part) {
        keep.push_back(ColumnPtr(parts[part].release()));
        keys.push_back(keep.back()->view());
        orders.push_back(key.descending ? ::cudf::order::DESCENDING : ::cudf::order::ASCENDING);
        nulls.push_back(comparator_nulls(key));
      }
      keep.push_back(ColumnPtr(parts.back().release()));
      view = keep.back()->view();
    }
    // TEXT orders by its UTF-8 bytes (libcudf string order), which is
    // PostgreSQL's C collation.
    keys.push_back(view);
    orders.push_back(key.descending ? ::cudf::order::DESCENDING : ::cudf::order::ASCENDING);
    nulls.push_back(comparator_nulls(key));
  }
}

namespace runtime_internal {

// The first `rows` rows of `input`, in order.
Frame prefix(Env& env, Frame const& input, ::cudf::size_type rows) {
  if (rows == input.rows) return input;
  auto const map = row_positions(env, rows);
  auto result = gather_relation(env, input, map->view());
  if (input.dense_first.has_value()) result.dense_first = input.dense_first;
  return result;
}

}

// The first min(limit, rows) rows of `input` in the relation's order.
Frame ordered(Env& env, Relation const& relation, Frame const& input,
              std::uint64_t limit) {
  auto const order = ordering(env, relation, input);
  auto const rows = static_cast<::cudf::size_type>(
      std::min<std::uint64_t>(limit, static_cast<std::uint64_t>(input.rows)));
  auto const head = ::cudf::slice(order->view(), {0, rows}).front();
  return gather_relation(env, input, head);
}

std::unique_ptr<::cudf::column> top_positions(Env& env, Relation const& relation,
                                              Frame const& input, std::uint64_t limit,
                                              BoundaryOrderedLimitScratch& scratch) {
  auto const columns = total_order_keys(env, relation, input);
  std::vector<OrderedLimitKey> keys;
  for (std::size_t i = 0; i < columns.keys.size(); ++i) {
    keys.push_back({0, static_cast<::cudf::size_type>(i), columns.orders[i], columns.nulls[i]});
  }
  return select_ordered_limit(::cudf::table_view{columns.keys}, keys, limit, scratch, env.stream,
                              env.mr, env.top_k);
}

Frame top_rows(Env& env, Relation const& relation, Frame const& input, std::uint64_t limit,
               BoundaryOrderedLimitScratch& scratch) {
  if (static_cast<std::uint64_t>(input.rows) <= limit) return input;
  return gather_relation(env, input, top_positions(env, relation, input, limit, scratch)->view());
}

Frame ordered_top_rows(Env& env, Relation const& relation, Frame const& input,
                       std::uint64_t limit, BoundaryOrderedLimitScratch& scratch) {
  auto const columns = total_order_keys(env, relation, input);
  std::vector<OrderedLimitKey> keys;
  for (std::size_t i = 0; i < columns.keys.size(); ++i) {
    keys.push_back({0, static_cast<::cudf::size_type>(i), columns.orders[i], columns.nulls[i]});
  }
  auto const rows = order_ordered_limit(::cudf::table_view{columns.keys}, keys, limit, scratch,
                                        env.stream, env.mr, env.top_k);
  return gather_relation(env, input, rows->view());
}

bool same_geometry(GeometryColumn const& a, GeometryColumn const& b) noexcept {
  if (a.unavailable || b.unavailable) return a.unavailable && b.unavailable;
  if (a.null_constant || b.null_constant) return a.null_constant && b.null_constant;
  return a.handle == b.handle && a.constant == b.constant &&
         a.base_first_row == b.base_first_row && a.rows == b.rows &&
         a.lineage == b.lineage &&
         (!a.constant || a.constant_row == b.constant_row);
}

// `parts` in order (each owned or resident), copied once. A geometry column
// that is the same borrowed geometry (aligned through row ids) in every part
// is kept; otherwise its parts are merged into one carried geometry
// (merge_geometry), or it stays unavailable when no part has it.
::cudf::size_type frame_row_bound() noexcept {
  auto const* hooks = stage_runtime_test_hooks();
  return hooks != nullptr && hooks->frame_row_bound != 0
             ? hooks->frame_row_bound
             : std::numeric_limits<::cudf::size_type>::max();
}

namespace {

// Parts without rows concatenate to the first part, but for its geometry
// columns: the parts' carried geometries of one lineage merge into one of no
// row, which keeps the present rows of every part's source, as a resident
// read of the same rows keeps them (a zero-row result's GeoArrow type).
Frame without_rows(Env& env, std::vector<Frame> const& parts) {
  auto result = parts.front();
  for (std::size_t i = 0; i < result.columns.size(); ++i) {
    std::vector<GeometryPart> geometries;
    for (auto const& part : parts) {
      auto const& column = part.columns[i];
      if (column.kind == Column::Kind::kGeometry && column.geometry.carried != nullptr &&
          column.geometry.carried->geometry != nullptr && !column.geometry.constant &&
          !column.geometry.unavailable && column.geometry.rejected == nullptr) {
        geometries.push_back({&part, &column.geometry});
      }
    }
    if (geometries.size() < 2) continue;
    auto const lineage = geometries.front().geometry->lineage;
    if (std::any_of(geometries.begin(), geometries.end(),
                    [&](GeometryPart const& part) { return part.geometry->lineage != lineage; })) {
      continue;
    }
    auto merged = geometries.front().frame->columns[i];
    merged.geometry = merge_geometry(env, geometries);
    result.columns[i] = std::move(merged);
  }
  return result;
}

}

Frame concatenate(Env& env, std::vector<Frame> const& parts, cugeo_geometry_cudf_status too_many_rows) {
  if (parts.empty()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage frame concatenation parts");
  }
  if (parts.size() == 1) return parts.front();
  auto const& head = parts.front();
  Frame result;
  for (auto const& part : parts) {
    if (part.columns.size() != head.columns.size() ||
        part.lineage.size() != head.lineage.size()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage frame concatenation arity");
    }
    if (part.rows > frame_row_bound() - result.rows) {
      throw StatusError(too_many_rows, "stage frame concatenation rows");
    }
    result.rows += part.rows;
  }
  if (result.rows == 0) return without_rows(env, parts);
  for (std::size_t i = 0; i < head.columns.size(); ++i) {
    auto const latent = std::find_if(parts.begin(), parts.end(), [&](Frame const& part) {
      return part.rows != 0 && part.columns[i].kind == Column::Kind::kDeferred;
    });
    if (latent != parts.end()) {
      auto column = latent->columns[i];
      auto const& provider = column.deferred;
      std::vector<ColumnPtr> holds;
      std::vector<::cudf::table_view> presence;
      bool compact = provider.presence == nullptr;
      for (auto const& part : parts) {
        if (part.rows == 0) continue;
        auto const& value = part.columns[i];
        if (value.kind != Column::Kind::kDeferred || value.deferred.stage != provider.stage ||
            value.deferred.ordinal != provider.ordinal) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "concatenated scalar provider identity");
        }
        auto const& deferred = value.deferred;
        compact = compact && deferred.presence == nullptr && deferred.present == provider.present;
        if (deferred.presence != nullptr) {
          presence.push_back(::cudf::table_view{{deferred.presence->view()}});
        } else {
          holds.emplace_back(constant_column(::cudf::data_type{::cudf::type_id::BOOL8},
                                             deferred.present, part.rows, env.stream, env.mr));
          presence.push_back(::cudf::table_view{{holds.back()->view()}});
        }
      }
      if (!compact) {
        auto combined = ::cudf::concatenate(presence, env.stream, env.mr);
        column.deferred.presence = std::move(combined->release().front());
      }
      result.columns.push_back(std::move(column));
      continue;
    }
    auto const geometry = std::any_of(parts.begin(), parts.end(), [&](Frame const& part) {
      return part.columns[i].kind == Column::Kind::kGeometry;
    });
    if (geometry) {
      // Only parts with rows align anything (an empty part's geometry may
      // be a NULL constant).
      std::vector<Frame const*> present;
      for (auto const& part : parts) {
        if (part.rows != 0) present.push_back(&part);
      }
      if (present.empty()) present.push_back(&head);
      auto const& lead = present.front()->columns[i];
      auto const same = std::all_of(present.begin(), present.end(), [&](Frame const* other) {
        return other->columns[i].kind == lead.kind &&
               same_geometry(lead.geometry, other->columns[i].geometry);
      });
      if (same) {
        std::vector<GeometryColumn const*> columns;
        for (auto const* other : present) columns.push_back(&other->columns[i].geometry);
        result.columns.push_back(lead);
        auto& merged = result.columns.back().geometry;
        merged.rejected = merged_rejections(columns);
        // A broadcast constant's rejection aligns through its lineage slot,
        // which same_geometry does not compare between NULL constants.
        GeometryColumn const* aligned = nullptr;
        for (auto const* column : columns) {
          if (column->rejected == nullptr) continue;
          if (aligned != nullptr && column->lineage != aligned->lineage) {
            throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                              "stage program not executable at run time: a geometry column's "
                              "rows differ in lineage across the chunks a breaker merges");
          }
          aligned = column;
        }
        if (aligned != nullptr) merged.lineage = aligned->lineage;
        continue;
      }
      // A LEFT join's null-extended pages hold its right geometry as a NULL
      // constant. Merged with pages where that geometry is unavailable (a
      // dead column), the column stays unavailable: any later use fails
      // closed exactly as it would without the NULL rows.
      auto const null_extended = [&](Frame const* other) {
        auto const& column = other->columns[i];
        return column.kind == Column::Kind::kGeometry && column.geometry.null_constant;
      };
      auto const available = std::find_if(present.begin(), present.end(), [&](Frame const* other) {
        auto const& column = other->columns[i];
        return !null_extended(other) &&
               !(column.kind == Column::Kind::kGeometry && column.geometry.unavailable);
      });
      if (available == present.end()) {
        auto const unavailable = std::find_if_not(present.begin(), present.end(), null_extended);
        result.columns.push_back((*unavailable)->columns[i]);
        continue;
      }
      // Otherwise the breaker keeps one carried geometry holding every
      // part's rows (NULL rows for null-extended pages).
      std::vector<GeometryPart> geometries;
      for (auto const* other : present) {
        if (other->columns[i].kind != Column::Kind::kGeometry) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage frame concatenation geometry");
        }
        geometries.push_back({other, &other->columns[i].geometry});
      }
      Column merged = (*available)->columns[i];
      merged.geometry = merge_geometry(env, geometries);
      result.columns.push_back(std::move(merged));
      continue;
    }
    std::vector<ColumnPtr> holds(parts.size());
    std::vector<::cudf::column_view> views;
    views.reserve(parts.size());
    for (std::size_t p = 0; p < parts.size(); ++p) {
      views.push_back(as_column(env, parts[p].columns[i], parts[p].rows, holds[p]));
    }
    Column merged;
    merged.kind = Column::Kind::kValue;
    merged.wkb_declared_family_mask = parts.front().columns[i].wkb_declared_family_mask;
    merged.wkb_lineage = parts.front().columns[i].wkb_lineage;
    merged.wkb_source_row = parts.front().columns[i].wkb_source_row;
    merged.owned = ColumnPtr(::cudf::concatenate(views, env.stream, env.mr).release());
    merged.view = merged.owned->view();
    result.columns.push_back(std::move(merged));
  }
  std::vector<::cudf::column_view> ids;
  ids.reserve(parts.size());
  for (auto const& part : parts) ids.push_back(part.row_ids->view());
  result.row_ids = ColumnPtr(::cudf::concatenate(ids, env.stream, env.mr).release());
  // Parts with rows whose dense row ids continue one another stay dense.
  std::optional<std::uint64_t> next;
  bool dense = head.lineage.empty();
  for (auto const& part : parts) {
    if (!dense || part.rows == 0) continue;
    dense = part.dense_first.has_value() && (!next.has_value() || *next == *part.dense_first);
    if (!dense) break;
    if (!result.dense_first.has_value()) result.dense_first = part.dense_first;
    next = *part.dense_first + static_cast<std::uint64_t>(part.rows);
  }
  if (!dense) result.dense_first.reset();
  for (std::size_t k = 0; k < head.lineage.size(); ++k) {
    ids.clear();
    for (auto const& part : parts) ids.push_back(part.lineage[k]->view());
    result.lineage.push_back(ColumnPtr(::cudf::concatenate(ids, env.stream, env.mr).release()));
  }
  // KNN pair distances survive when every part with rows carries those of
  // one join (a zero-row part, e.g. LIMIT 0's empty relation, adds none).
  std::vector<::cudf::column_view> distances;
  auto distance_source = kNone;
  for (auto const& part : parts) {
    if (part.rows == 0) continue;
    if (part.distance == nullptr ||
        (distance_source != kNone && part.distance_source != distance_source)) {
      distances.clear();
      distance_source = kNone;
      break;
    }
    distance_source = part.distance_source;
    distances.push_back(part.distance->view());
  }
  if (!distances.empty()) {
    result.distance = ColumnPtr(::cudf::concatenate(distances, env.stream, env.mr).release());
    result.distance_source = distance_source;
  }
  concatenate_row_errors(env, parts, result);
  concatenate_column_errors(env, parts, result);
  return result;
}

FilterCondition filter_condition(Env& env, Relation const& filter, Frame const& input) {
  auto const owner = static_cast<std::size_t>(&filter - env.plan.relations().data());
  auto const condition = filter.condition;
  // POINT_METRIC_SCAN: the ST_DWithin conjunct's scan over the input's rows
  // publishes their distances. A row kept with a pending membership error
  // need not have passed the conjunct, so such a frame publishes none.
  auto const publishes = filter.distance_conjunct != kNone && input.distance == nullptr &&
                         env.plan.strategy(filter.stage).strategy == Strategy::kPointMetricScan;
  struct Capture final {
    Env& env;
    Env::DistanceCapture outer;
    ~Capture() { env.distance_capture = std::move(outer); }
  } capture{env, std::exchange(env.distance_capture, {})};
  if (publishes) {
    env.distance_capture.conjunct = filter.distance_conjunct;
    env.distance_capture.rows = input.rows;
  }
  FilterCondition result;
  result.value = defer_column_errors(env, input, [condition, owner](Env& env, Frame const& rows) {
    return qual_mask(env, condition, rows, owner);
  });
  auto const& captured = env.distance_capture;
  if (publishes && captured.distance != nullptr && !captured.withdrawn &&
      result.value.errors == nullptr) {
    result.distance = captured.distance;
    ++env.point_metric.published;
  }
  return result;
}

Frame apply_filter(Env& env, Relation const& filter, Frame const& input) {
  if (input.rows == 0) return input;
  auto const owner = static_cast<std::size_t>(&filter - env.plan.relations().data());
  if (owner < env.qualifications.size() && env.qualifications[owner] == false)
    return empty_relation(env, owner);
  auto condition = filter_condition(env, filter, input);
  if (condition.distance == nullptr) return filter_with_errors(env, input, std::move(condition.value));
  auto carrying = input;
  carrying.distance = std::move(condition.distance);
  carrying.distance_source = owner;
  return filter_with_errors(env, carrying, std::move(condition.value));
}

Frame apply_project(Env& env, Relation const& project, Frame const& input) {
  return apply_project(env, project, input, std::vector<bool>(project.item_count, true));
}

Frame apply_project(Env& env, Relation const& project, Frame const& input,
                    std::vector<bool> const& demanded) {
  Frame result;
  result.rows = input.rows;
  result.row_ids = input.row_ids;
  result.lineage = input.lineage;
  result.dense_first = input.dense_first;
  result.streamed = input.streamed;
  result.distance = input.distance;
  result.distance_source = input.distance_source;
  result.row_errors = input.row_errors;
  result.row_error_list = input.row_error_list;
  PointPairMetricShare share{
      &input, std::vector<std::optional<Column>>(env.plan.point_pair_metrics())};
  struct Scope final {
    Env& env;
    PointPairMetricShare* enclosing;
    ~Scope() { env.point_pair_metric_share = enclosing; }
  } const scope{env, std::exchange(env.point_pair_metric_share, &share)};
  for (std::size_t i = 0; i < project.item_count; ++i) {
    result.columns.push_back(demanded[i] ? project_item(env, project, i, input) : Column{});
  }
  keep_positional(result);
  return result;
}

Column project_item(Env& env, Relation const& project, std::size_t i, Frame const& input) {
  auto const relation = static_cast<std::size_t>(&project - env.plan.relations().data());
  auto const item = env.plan.items()[project.first_item + i];
  auto const& value = env.plan.expressions()[item];
  // Forwarding preserves latent scalar demand and unavailable dead geometry.
  if (value.kind == ExprKind::kField &&
      (input.columns.at(value.field_ordinal).kind == Column::Kind::kDeferred ||
       !env.plan.field_live(relation, i))) {
    return input.columns.at(value.field_ordinal);
  }
  if (value.kind == ExprKind::kField) return project_value(env, item, input);
  return defer_column_errors(
      env, input, [item](Env& env, Frame const& rows) { return evaluate(env, item, rows); });
}

}

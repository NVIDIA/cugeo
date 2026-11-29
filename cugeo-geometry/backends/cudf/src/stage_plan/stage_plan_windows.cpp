// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_plan_builder.hpp"

#include <limits>
#include <optional>
#include <set>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

// A value LAG, LEAD, FIRST_VALUE and LAST_VALUE return as it is.
bool carried_value(ValueType const& type) noexcept {
  switch (type.logical) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN:
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC:
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE:
      return true;
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
      return decimal_supported(type);
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      return time_unit_supported(type);
    default:
      return false;
  }
}

bool narrow_decimal(ValueType const& type) noexcept {
  return type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && decimal_supported(type) && type.precision <= 18;
}

bool wide_decimal(ValueType const& type) noexcept {
  return type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && decimal_supported(type) && type.precision > 18;
}

std::optional<WindowKind> window_kind(std::uint64_t code) noexcept {
  switch (code) {
    case CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER: return WindowKind::kRowNumber;
    case CUGEO_GEOMETRY_CUDF_WINDOW_RANK: return WindowKind::kRank;
    case CUGEO_GEOMETRY_CUDF_WINDOW_DENSE_RANK: return WindowKind::kDenseRank;
    case CUGEO_GEOMETRY_CUDF_WINDOW_PERCENT_RANK: return WindowKind::kPercentRank;
    case CUGEO_GEOMETRY_CUDF_WINDOW_CUME_DIST: return WindowKind::kCumeDist;
    case CUGEO_GEOMETRY_CUDF_WINDOW_NTILE: return WindowKind::kNtile;
    case CUGEO_GEOMETRY_CUDF_WINDOW_LAG: return WindowKind::kLag;
    case CUGEO_GEOMETRY_CUDF_WINDOW_LEAD: return WindowKind::kLead;
    case CUGEO_GEOMETRY_CUDF_WINDOW_FIRST_VALUE: return WindowKind::kFirstValue;
    case CUGEO_GEOMETRY_CUDF_WINDOW_LAST_VALUE: return WindowKind::kLastValue;
    case CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS: return WindowKind::kCountRows;
    case CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_VALID: return WindowKind::kCountValid;
    case CUGEO_GEOMETRY_CUDF_WINDOW_SUM: return WindowKind::kSum;
    case CUGEO_GEOMETRY_CUDF_WINDOW_AVERAGE: return WindowKind::kAverage;
    case CUGEO_GEOMETRY_CUDF_WINDOW_MIN: return WindowKind::kMin;
    case CUGEO_GEOMETRY_CUDF_WINDOW_MAX: return WindowKind::kMax;
    default: return std::nullopt;
  }
}

std::optional<FrameUnit> frame_unit(std::uint64_t code) noexcept {
  switch (code) {
    case CUGEO_GEOMETRY_CUDF_FRAME_ROWS: return FrameUnit::kRows;
    case CUGEO_GEOMETRY_CUDF_FRAME_RANGE: return FrameUnit::kRange;
    case CUGEO_GEOMETRY_CUDF_FRAME_GROUPS: return FrameUnit::kGroups;
    default: return std::nullopt;
  }
}

std::optional<RangeOffset> range_offset(std::uint64_t code) noexcept {
  switch (code) {
    case 0: return RangeOffset::kNone;
    case CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTEGER: return RangeOffset::kInteger;
    case CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_NUMERIC: return RangeOffset::kNumeric;
    case CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_FLOAT64: return RangeOffset::kFloat64;
    case CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL: return RangeOffset::kInterval;
    default: return std::nullopt;
  }
}

// A bound and its offset: the argument word, a NUMERIC offset's text and
// an INTERVAL offset's months and days.
std::optional<FrameBound> frame_bound(std::uint64_t code, std::uint64_t offset, RangeOffset range,
                                      cugeo_geometry_cudf_bytes text) noexcept {
  FrameBound bound;
  switch (code) {
    case CUGEO_GEOMETRY_CUDF_FRAME_UNBOUNDED_PRECEDING: bound.kind = FrameBoundKind::kUnboundedPreceding; break;
    case CUGEO_GEOMETRY_CUDF_FRAME_PRECEDING: bound.kind = FrameBoundKind::kPreceding; break;
    case CUGEO_GEOMETRY_CUDF_FRAME_CURRENT_ROW: bound.kind = FrameBoundKind::kCurrentRow; break;
    case CUGEO_GEOMETRY_CUDF_FRAME_FOLLOWING: bound.kind = FrameBoundKind::kFollowing; break;
    case CUGEO_GEOMETRY_CUDF_FRAME_UNBOUNDED_FOLLOWING: bound.kind = FrameBoundKind::kUnboundedFollowing; break;
    default: return std::nullopt;
  }
  if (bound.kind != FrameBoundKind::kPreceding && bound.kind != FrameBoundKind::kFollowing) {
    return bound;
  }
  bound.offset = offset;
  if (range == RangeOffset::kNumeric) {
    auto const numeric = numeric_offset(text);
    if (!numeric.has_value()) return std::nullopt;
    bound.numeric = *numeric;
  } else if (range == RangeOffset::kInterval) {
    auto const interval = interval_offset(text);
    if (!interval.has_value()) return std::nullopt;
    bound.interval = *interval;
  }
  return bound;
}

// Whether a RANGE offset of type `range` applies to an ordering key of
// `key`'s type (PostgreSQL's in_range support). A NUMERIC key (per-row
// display scale) has no implementation.
bool range_key(RangeOffset range, ValueType const& key) noexcept {
  switch (range) {
    case RangeOffset::kInteger:
      return key.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 || key.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64;
    case RangeOffset::kNumeric: return key.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && decimal_supported(key);
    case RangeOffset::kFloat64: return key.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    case RangeOffset::kInterval:
      return key.logical == CUGEO_GEOMETRY_CUDF_TYPE_DATE ||
             ((key.logical == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP || key.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION) &&
              time_unit_supported(key));
    case RangeOffset::kNone: return false;
  }
  return false;
}

// The executable table: the argument types `arguments` and result `r` of
// `kind` (SUM/AVG over a Duration have no implementation).
bool executable(WindowKind kind, std::vector<ValueType> const& arguments, ValueType const& r) {
  auto const value = [&] { return arguments.size() == 1 && r.nullable; };
  auto const* a = arguments.empty() ? nullptr : &arguments.front();
  switch (kind) {
    case WindowKind::kRowNumber:
    case WindowKind::kRank:
    case WindowKind::kDenseRank:
    case WindowKind::kCountRows:
      return arguments.empty() && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && !r.nullable;
    case WindowKind::kPercentRank:
    case WindowKind::kCumeDist:
      return arguments.empty() && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && !r.nullable;
    case WindowKind::kNtile:
      return arguments.size() == 1 && a->logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
             r.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 && r.nullable;
    case WindowKind::kLag:
    case WindowKind::kLead: {
      if (arguments.empty() || arguments.size() > 2 || !r.nullable || !carried_value(r)) {
        return false;
      }
      for (auto const& argument : arguments) {
        if (!argument.same_value(r)) return false;
      }
      return true;
    }
    case WindowKind::kFirstValue:
    case WindowKind::kLastValue:
      return value() && carried_value(*a) && a->same_value(r);
    case WindowKind::kCountValid:
      return arguments.size() == 1 && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && !r.nullable;
    case WindowKind::kSum:
      return value() &&
             ((a->logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64) ||
              (a->logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
               r.precision == 38 && r.scale == 0) ||
              (narrow_decimal(*a) && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && r.precision == 38 &&
               r.scale == a->scale) ||
              (wide_decimal(*a) && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) ||
              (a->logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) ||
              (a->logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64));
    case WindowKind::kAverage:
      return value() &&
             (((a->logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 || a->logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 ||
                narrow_decimal(*a) || wide_decimal(*a) || a->logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) &&
               r.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) ||
              (a->logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64));
    case WindowKind::kMin:
    case WindowKind::kMax:
      return value() && a->same_value(r) && carried_value(*a);
  }
  return false;
}

}

std::vector<std::size_t> StagePlan::window_reads(Relation const& relation) const {
  std::vector<std::size_t> reads;
  if (relation.kind != RelKind::kWindow) return reads;
  for (std::size_t k = 0; k < relation.item_count; ++k) {
    reads.push_back(items_[relation.first_item + k]);
  }
  for (std::size_t k = 0; k < relation.sort_count; ++k) {
    reads.push_back(sort_keys_[relation.first_sort + k].expression);
  }
  for (std::size_t w = 0; w < relation.window_count; ++w) {
    for (auto const argument : windows_[relation.first_window + w].arguments) {
      if (argument != kNone) reads.push_back(argument);
    }
  }
  return reads;
}

void StagePlanBuilder::window_expressions(std::size_t index) {
  auto& relation = p_.relations_[index];
  auto const& operation = d_.operations[relation.op_index];
  auto const stage = relation.stage;
  auto const refs = references(relation.op_index);
  auto const partition = static_cast<std::size_t>(operation.input1);
  auto const order = static_cast<std::size_t>(operation.input2);
  if (partition > refs.size() || order > refs.size() - partition) {
    fail(stage, relation.op_index, "window key arity");
  }
  auto key = [&](std::size_t i) {
    if (refs[i].kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE) {
      fail(stage, relation.op_index, "window key reference");
    }
    auto const expression = this->expression(refs[i].id, relation.input, stage, 0);
    // A NUMERIC key orders (and partitions) equal values at any display
    // scale together, as the SORT and AGGREGATE stages do; a GEOMETRY key
    // orders (ORDER BY only) as SORT does.
    auto const& type = p_.expressions_[expression].type;
    if (i < partition ? !sort_orderable(type) : !ordering_key(type)) {
      fail(stage, relation.op_index, "window key type");
    }
    return expression;
  };
  relation.first_item = p_.items_.size();
  relation.item_count = partition;
  for (std::size_t i = 0; i < partition; ++i) {
    if (refs[i].auxiliary != 0) fail(stage, relation.op_index, "window partition key");
    p_.items_.push_back(key(i));
  }
  relation.first_sort = p_.sort_keys_.size();
  relation.sort_count = order;
  std::set<std::uint64_t> ordered;
  for (std::size_t i = partition; i < partition + order; ++i) {
    auto const direction = refs[i].auxiliary >> 32u;
    auto const nulls = refs[i].auxiliary & 0xffffffffu;
    if ((direction != CUGEO_GEOMETRY_CUDF_SORT_ASCENDING && direction != CUGEO_GEOMETRY_CUDF_SORT_DESCENDING) ||
        (nulls != CUGEO_GEOMETRY_CUDF_NULLS_FIRST && nulls != CUGEO_GEOMETRY_CUDF_NULLS_LAST) ||
        !ordered.insert(refs[i].id).second) {
      fail(stage, relation.op_index, "window ordering key");
    }
    p_.sort_keys_.push_back(
        {key(i), direction == CUGEO_GEOMETRY_CUDF_SORT_DESCENDING, nulls == CUGEO_GEOMETRY_CUDF_NULLS_FIRST});
  }
  auto const records_tail = tail(relation.op_index);
  auto const fields = p_.fields_of(index);
  auto const carried = p_.relations_[relation.input].field_count;
  relation.first_window = p_.windows_.size();
  std::size_t cursor = partition + order;
  for (std::size_t w = 0; cursor < refs.size(); ++w) {
    auto const& function = refs[cursor++];
    auto const argument_count = static_cast<std::size_t>(function.auxiliary >> 32u);
    if (function.kind != CUGEO_GEOMETRY_CUDF_REF_WINDOW || w >= records_tail.size() ||
        carried + w >= fields.size() || fields[carried + w].id != function.id ||
        argument_count > 2 || argument_count > refs.size() - cursor) {
      fail(stage, relation.op_index, "window function reference");
    }
    auto const& record = records_tail[w];
    auto const kind = window_kind(static_cast<std::uint32_t>(function.auxiliary));
    auto const unit = frame_unit(record.arguments[1] & 0xffffffffu);
    auto const range = range_offset(record.arguments[1] >> 32u);
    auto const start =
        frame_bound(record.arguments[2], record.arguments[3],
                    range.value_or(RangeOffset::kNone), record.text0);
    auto const end = frame_bound(record.arguments[4], record.arguments[5],
                                 range.value_or(RangeOffset::kNone), record.text1);
    if (!kind.has_value() || record.kind != CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION ||
        record.tag != static_cast<std::uint32_t>(function.auxiliary) ||
        record.arguments[0] != w || record.arguments[7] != argument_count ||
        !start.has_value() || !end.has_value() || !unit.has_value() || !range.has_value()) {
      fail(stage, relation.op_index, "window function record");
    }
    WindowSpec spec;
    spec.kind = *kind;
    spec.unit = *unit;
    spec.range = *range;
    spec.start = *start;
    spec.end = *end;
    spec.offset = record.arguments[6];
    spec.result = fields[carried + w].type;
    std::vector<ValueType> types;
    for (std::size_t a = 0; a < argument_count; ++a, ++cursor) {
      if (refs[cursor].kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE || refs[cursor].auxiliary != 0) {
        fail(stage, relation.op_index, "window argument reference");
      }
      spec.arguments[a] = expression(refs[cursor].id, relation.input, stage, 0);
      types.push_back(p_.expressions_[spec.arguments[a]].type);
      if (p_.unclosed_rings(spec.arguments[a])) {
        p_.fields_[relation.first_field + carried + w].unclosed_rings = true;
      }
    }
    // A frame never starts after it ends. GROUPS without ORDER BY is
    // invalid SQL; a RANGE offset needs exactly one ordering key, and its
    // type is the one that key's in_range takes.
    auto const rank = [](FrameBound const& bound) { return static_cast<int>(bound.kind); };
    auto const moves = [](FrameBound const& bound) {
      return bound.kind == FrameBoundKind::kPreceding || bound.kind == FrameBoundKind::kFollowing;
    };
    auto const offsets = moves(spec.start) || moves(spec.end);
    auto const counts = spec.unit != FrameUnit::kRange;
    auto const max = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (rank(spec.start) > rank(spec.end) ||
        spec.start.kind == FrameBoundKind::kUnboundedFollowing ||
        spec.end.kind == FrameBoundKind::kUnboundedPreceding ||
        (spec.unit == FrameUnit::kGroups && relation.sort_count == 0) ||
        (spec.range != RangeOffset::kNone) != (!counts && offsets) ||
        (!counts && offsets && relation.sort_count != 1) ||
        // ROWS/GROUPS offsets are SQL bigints.
        (counts && (spec.start.offset > max || spec.end.offset > max)) || spec.offset > max) {
      fail(stage, relation.op_index, "window frame");
    }
    if (spec.range != RangeOffset::kNone &&
        !range_key(spec.range, p_.expressions_[p_.sort_keys_[relation.first_sort].expression].type)) {
      fail(stage, relation.op_index,
           "window RANGE offset: the ordering key type has no stage implementation for it");
    }
    if (!executable(spec.kind, types, spec.result)) {
      fail(stage, relation.op_index,
           "window function argument/result types have no stage implementation");
    }
    p_.windows_.push_back(spec);
  }
  relation.window_count = p_.windows_.size() - relation.first_window;
  if (relation.window_count == 0 || carried + relation.window_count != fields.size() ||
      relation.window_count != records_tail.size()) {
    fail(stage, relation.op_index, "window function arity");
  }
}

}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the point-pair metric calls each Project shares
// (Expr::point_pair_metric) and the keyed self-pairs fact of a SPATIAL_JOIN
// (the strict integer key comparison between two copies of one key column,
// and the one-relation proof). It does not own the per-call type checks
// (stage_plan_expressions.cpp) or execution (stage_values.cpp,
// stage_point_pair_metric.cpp, stage_join.cpp).

#include "stage_plan/stage_plan_builder.hpp"

namespace cugeo::geometry::cudf::detail::stage {
namespace {

// A geometry operand: a FIELD, or geom_from_wkb over a FIELD.
struct GeometryField final {
  std::size_t relation{kNone};
  std::size_t ordinal{kNone};
  bool decoded{};
  bool operator==(GeometryField const&) const = default;
};

std::optional<GeometryField> geometry_field(StagePlan const& plan, std::size_t expression) {
  auto const* operand = &plan.expressions()[expression];
  auto const decoded = operand->kind == ExprKind::kCall && operand->call == Call::kGeomFromWkb;
  if (decoded) operand = &plan.expressions()[plan.call_arguments(*operand)[0]];
  if (operand->kind != ExprKind::kField) return std::nullopt;
  if (decoded) {
    auto const& field = plan.scope_fields_of(operand->relation)[operand->field_ordinal];
    if (field.origin_read == kNone || !plan.read_field_decoded(field.origin_read, field.origin_ordinal)) return std::nullopt;
  }
  return GeometryField{operand->relation, operand->field_ordinal, decoded};
}

// An integer key value: an Int64 FIELD, to_int64 over an Int32 FIELD, or an
// Int32 FIELD (Int32 equality binds unwidened; the stage widens it exactly).
std::optional<GeometryField> key_field(StagePlan const& plan, std::size_t expression) {
  auto const* operand = &plan.expressions()[expression];
  if (operand->constant) return std::nullopt;
  if (operand->type.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32) {
    if (operand->kind != ExprKind::kField) return std::nullopt;
    return GeometryField{operand->relation, operand->field_ordinal, true};
  }
  if (operand->type.logical != CUGEO_GEOMETRY_CUDF_TYPE_INT64) return std::nullopt;
  auto const widened = operand->kind == ExprKind::kCall && operand->call == Call::kToInt64;
  if (widened) operand = &plan.expressions()[plan.call_arguments(*operand)[0]];
  if (operand->kind != ExprKind::kField) return std::nullopt;
  return GeometryField{operand->relation, operand->field_ordinal, widened};
}

bool same_bytes(cugeo_geometry_cudf_bytes const& a, cugeo_geometry_cudf_bytes const& b) noexcept {
  return a.size == b.size && (a.size == 0 || std::memcmp(a.data, b.data, a.size) == 0);
}

// Whether expressions `a` and `b` yield equal values on every row of their
// evaluation relation: the same field; the same literal value (validity,
// bits and text, geometry literals by their WKT); or the same call and
// overload, decode policy and bindings over arguments that are pairwise
// equal. A parameter equals only itself.
bool same_value(StagePlan const& plan, std::size_t a, std::size_t b) {
  if (a == b) return true;
  auto const& x = plan.expressions()[a];
  auto const& y = plan.expressions()[b];
  if (x.kind != y.kind || !(x.type == y.type) || x.relation != y.relation ||
      x.constant != y.constant || x.knn_join != y.knn_join ||
      x.wkb_explicit_srid != y.wkb_explicit_srid || x.wkb_srid != y.wkb_srid ||
      x.wkb_keeps_axes != y.wkb_keeps_axes || x.wkb_preserve_axes != y.wkb_preserve_axes ||
      x.wkb_names_m != y.wkb_names_m ||
      x.wkb_every_family_consumer != y.wkb_every_family_consumer) {
    return false;
  }
  auto const& xo = plan.operation(x.op_index);
  auto const& yo = plan.operation(y.op_index);
  switch (x.kind) {
    case ExprKind::kField: return x.field_ordinal == y.field_ordinal;
    case ExprKind::kLiteral:
      return xo.value_valid == yo.value_valid && xo.value_bits == yo.value_bits &&
             same_bytes(xo.semantic_name, yo.semantic_name) &&
             same_bytes(xo.semantic_detail, yo.semantic_detail);
    case ExprKind::kParameter: return false;
    case ExprKind::kCall: {
      if (x.call != y.call || !same_bytes(xo.semantic_name, yo.semantic_name) ||
          !same_bytes(xo.semantic_detail, yo.semantic_detail)) {
        return false;
      }
      auto const xs = plan.call_arguments(x);
      auto const ys = plan.call_arguments(y);
      if (xs.size() != ys.size()) return false;
      for (std::size_t i = 0; i < xs.size(); ++i) {
        if (!same_value(plan, xs[i], ys[i])) return false;
      }
      return true;
    }
  }
  return false;
}

}

void StagePlanBuilder::share_point_pair_metrics() {
  auto same_operand = [&](std::size_t a, std::size_t b) { return same_value(p_, a, b); };
  struct Metric final {
    bool length{};
    std::size_t operands[2]{};
    std::size_t slot{};
  };
  std::vector<bool> seen(p_.expressions_.size(), false);
  for (auto const& project : p_.relations_) {
    if (project.kind != RelKind::kProject) continue;
    std::vector<Metric> metrics;
    // Item order then depth first: slots are numbered in that order.
    std::vector<std::size_t> pending;
    for (auto i = project.item_count; i-- > 0;) pending.push_back(p_.items_[project.first_item + i]);
    while (!pending.empty()) {
      auto const index = pending.back();
      pending.pop_back();
      if (seen[index]) continue;
      seen[index] = true;
      auto& value = p_.expressions_[index];
      if (value.kind != ExprKind::kCall) continue;
      auto const arguments = p_.call_arguments(value);
      for (auto i = arguments.size(); i-- > 0;) pending.push_back(arguments[i]);
      std::size_t operands[2]{};
      auto const length_of_line = value.call == Call::kLength &&
                                  p_.expressions_[arguments[0]].kind == ExprKind::kCall &&
                                  p_.expressions_[arguments[0]].call == Call::kMakeLine;
      if (length_of_line) {
        auto const line = p_.call_arguments(p_.expressions_[arguments[0]]);
        operands[0] = line[0];
        operands[1] = line[1];
      } else if (value.call == Call::kDistance && value.knn_join == kNone &&
                 arguments.size() == 2 &&
                 p_.expressions_[arguments[0]].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                 !p_.expressions_[arguments[0]].constant &&
                 !p_.expressions_[arguments[1]].constant) {
        operands[0] = arguments[0];
        operands[1] = arguments[1];
      } else {
        continue;
      }
      auto const length = value.call == Call::kLength;
      auto const equal = std::find_if(metrics.begin(), metrics.end(), [&](Metric const& m) {
        return m.length == length && same_operand(m.operands[0], operands[0]) &&
               same_operand(m.operands[1], operands[1]);
      });
      if (equal == metrics.end()) {
        metrics.push_back({length, {operands[0], operands[1]}, p_.point_pair_metrics_});
        value.point_pair_metric = p_.point_pair_metrics_++;
      } else {
        value.point_pair_metric = equal->slot;
      }
    }
  }
}

void StagePlanBuilder::keyed_self_pairs(SpatialJoinRegion& region) const {
  using Orientation = SpatialJoinRegion::KeyedSelfPairs::Orientation;
  auto decline = [&](std::string_view reason) { region.keyed_decline = reason; };
  if (region.preserves_left()) return decline("not an INNER join");
  if (region.predicate == Call::kDWithin &&
      p_.expressions_[region.radius].kind != ExprKind::kLiteral) {
    return decline("the ST_DWithin radius is not a literal");
  }
  auto const& join = p_.relations_[region.join];
  // The input an expression reads: 1 = left, 2 = right, 0 = none or both.
  auto const reads = [&](std::size_t expression) {
    bool left = false;
    bool right = false;
    for (auto const ordinal : field_leaves(p_, expression)) {
      (ordinal < region.left_fields ? left : right) = true;
    }
    return left == right ? 0 : (left ? 1 : 2);
  };
  // Where join field `join_ordinal` comes from: its input, through
  // pass-through Projects (for geometry, an item may also decode a FIELD: a
  // CTE's ST_GeomFromWKB column), and how often it was converted on the way.
  struct Root final {
    std::size_t relation{};
    std::size_t ordinal{};
    std::size_t converted{};
  };
  auto const root = [&](std::size_t join_ordinal, bool geometry,
                        std::size_t converted) -> std::optional<Root> {
    auto const left = join_ordinal < region.left_fields;
    Root at{left ? join.input : join.right,
            left ? join_ordinal : join_ordinal - region.left_fields, converted};
    for (;;) {
      auto const& value = p_.relations_[at.relation];
      if (value.kind != RelKind::kProject) return at;
      if (at.ordinal >= value.item_count) return std::nullopt;
      auto const item = p_.items_[value.first_item + at.ordinal];
      if (p_.expressions_[item].kind == ExprKind::kField) {
        at = {p_.expressions_[item].relation, p_.expressions_[item].field_ordinal, at.converted};
        continue;
      }
      auto const decoded = geometry ? geometry_field(p_, item) : std::nullopt;
      if (!decoded.has_value() || !decoded->decoded) return std::nullopt;
      at = {decoded->relation, decoded->ordinal, at.converted + 1};
    }
  };
  // Both values are one source column, converted as many times: one column
  // of one relation, or one source column of one program input read twice.
  auto const same_column = [&](std::size_t left_expression, std::size_t right_expression,
                               bool geometry) {
    auto const a = geometry ? geometry_field(p_, left_expression) : key_field(p_, left_expression);
    auto const b =
        geometry ? geometry_field(p_, right_expression) : key_field(p_, right_expression);
    if (!a.has_value() || !b.has_value()) return false;
    auto const x = root(a->ordinal, geometry, a->decoded ? 1 : 0);
    auto const y = root(b->ordinal, geometry, b->decoded ? 1 : 0);
    if (!x.has_value() || !y.has_value() || x->converted != y->converted) return false;
    if (x->relation == y->relation) return x->ordinal == y->ordinal;
    return same_source_field(x->relation, x->ordinal, y->relation, y->ordinal);
  };
  auto const left_operand = region.operand_reads_left[0] ? 0 : 1;
  if (!same_column(region.operands[left_operand], region.operands[1 - left_operand], true)) {
    return decline("the predicate's operands are not one geometry column of both inputs");
  }
  auto const symmetric = region.predicate == Call::kIntersects || region.predicate == Call::kTouches;
  for (auto const conjunct : region.residuals) {
    auto const& value = p_.expressions_[conjunct];
    if (value.kind != ExprKind::kCall) continue;
    // x < y, or NOT (x = y), between integer keys of the two inputs.
    std::optional<std::pair<std::size_t, std::size_t>> compared;
    auto orientation = Orientation::kUnequal;
    if (value.call == Call::kLessThan) {
      auto const arguments = p_.call_arguments(value);
      compared.emplace(arguments[0], arguments[1]);
      orientation = Orientation::kAscending;
    } else if (value.call == Call::kNot && symmetric) {
      auto const& inner = p_.expressions_[p_.call_arguments(value)[0]];
      if (inner.kind == ExprKind::kCall && inner.call == Call::kEqual) {
        auto const arguments = p_.call_arguments(inner);
        compared.emplace(arguments[0], arguments[1]);
      }
    }
    if (!compared.has_value()) continue;
    auto const first = reads(compared->first);
    auto const second = reads(compared->second);
    if (first == 0 || second == 0 || first == second ||
        !same_column(first == 1 ? compared->first : compared->second,
                     first == 1 ? compared->second : compared->first, false)) {
      continue;
    }
    SpatialJoinRegion::KeyedSelfPairs keyed;
    keyed.keys[0] = first == 1 ? compared->first : compared->second;
    keyed.keys[1] = first == 1 ? compared->second : compared->first;
    keyed.orientation = orientation == Orientation::kAscending && first != 1
                            ? Orientation::kDescending
                            : orientation;
    for (auto const residual : region.residuals) {
      if (residual != conjunct) keyed.residuals.push_back(residual);
    }
    region.keyed = std::move(keyed);
    region.keyed_decline.clear();
    return;
  }
  decline(symmetric ? "no strict <, > or <> comparison of one integer key column of both inputs"
                    : "no strict < or > comparison of one integer key column of both inputs");
}

}

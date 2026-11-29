// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host side of stage_qual_order.hpp.

#include "stage_plan/stage_qual_order.hpp"

#include "stage_plan/stage_call_contracts.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

void and_chain(StagePlan const& plan, std::size_t expression, std::vector<std::size_t>& out) {
  auto const& value = plan.expressions()[expression];
  if (value.kind == ExprKind::kCall && value.call == Call::kAnd) {
    for (auto const argument : plan.call_arguments(value)) and_chain(plan, argument, out);
    return;
  }
  out.push_back(expression);
}

namespace {

// The field whose geometry rows `expression` evaluates to: the field itself,
// or the field a geom_from_wkb decodes (one without an explicit SRID when
// `label`, since an explicit SRID relabels the rows).
std::optional<std::size_t> decoded_field(StagePlan const& plan, std::size_t expression,
                                         bool label) {
  auto const* value = &plan.expressions()[expression];
  if (value->kind == ExprKind::kCall && value->call == Call::kGeomFromWkb &&
      !(label && value->wkb_explicit_srid)) {
    auto const arguments = plan.call_arguments(*value);
    if (arguments.size() != 1) return std::nullopt;
    value = &plan.expressions()[arguments[0]];
  }
  if (value->kind != ExprKind::kField) return std::nullopt;
  return value->field_ordinal;
}

std::optional<std::int32_t> observed_label(StagePlan const& plan, std::size_t expression,
                                          FieldFacts facts) {
  auto const field = decoded_field(plan, expression, true);
  return field.has_value() ? facts.srid(*field) : std::nullopt;
}

// The SRID label both geometry operands of `value` are statically known to
// share, if any.
std::optional<std::int32_t> same_known_geometry_label(StagePlan const& plan, Expr const& value,
                                                      FieldFacts facts) {
  auto const& operation = plan.operation(value.op_index);
  auto const arguments = plan.call_arguments(value);
  std::optional<std::int32_t> labels[2];
  for (std::size_t i = operation.semantic_offset;
       i < operation.semantic_offset + operation.semantic_count; ++i) {
    auto const& record = plan.descriptor().semantics[i];
    if (record.kind != CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT || record.arguments[0] > 1 ||
        record.arguments[1] != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY || record.geometry_family_mask == 0) continue;
    auto const operand = record.arguments[0];
    if ((record.geometry_flags & 2) == 0) {
      labels[operand] = record.geometry_srid;
    } else if (operand < arguments.size()) {
      labels[operand] = observed_label(plan, arguments[operand], facts);
    }
  }
  if (!labels[0].has_value() || labels[0] != labels[1]) return std::nullopt;
  return labels[0];
}

// Whether both geometry operands of `value` hold only Point, NULL or EMPTY
// rows: each declared Point-only, or the decode of a field whose observed
// families are Point alone. An unknown family is not Point-only.
bool point_operands(StagePlan const& plan, Expr const& value, FieldFacts facts) {
  auto const only_points = [](std::uint32_t families) {
    return families != 0 && (families & ~std::uint32_t{CUGEO_GEOMETRY_CUDF_FAMILY_POINT}) == 0;
  };
  auto const& operation = plan.operation(value.op_index);
  auto const arguments = plan.call_arguments(value);
  bool points[2]{};
  for (std::size_t i = operation.semantic_offset;
       i < operation.semantic_offset + operation.semantic_count; ++i) {
    auto const& record = plan.descriptor().semantics[i];
    if (record.kind != CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT || record.arguments[0] > 1 ||
        record.arguments[1] != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) continue;
    points[record.arguments[0]] = only_points(record.geometry_family_mask);
  }
  for (std::size_t operand = 0; operand < 2; ++operand) {
    if (points[operand] || operand >= arguments.size()) continue;
    auto const field = decoded_field(plan, arguments[operand], false);
    points[operand] = field.has_value() && only_points(facts.families(*field));
  }
  return points[0] && points[1];
}

// Whether a geometry operand of `value` may hold an unclosed ring
// (StagePlan::unclosed_rings), which fails ST_Distance's and ST_DWithin's
// ring membership with CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED.
bool unclosed_operand(StagePlan const& plan, Expr const& value) {
  auto const arguments = plan.call_arguments(value);
  return std::any_of(arguments.begin(), arguments.end(),
                     [&](std::size_t argument) { return plan.unclosed_rings(argument); });
}

// Whether `expression` reads a field holding GeometryCollection rows.
bool reads_collections(StagePlan const& plan, std::size_t expression, FieldFacts facts) {
  std::vector<std::size_t> pending{expression};
  while (!pending.empty()) {
    auto const& next = plan.expressions()[pending.back()];
    pending.pop_back();
    if (next.kind == ExprKind::kField && facts.collections(next.field_ordinal)) return true;
    if (next.kind != ExprKind::kCall) continue;
    for (auto const argument : plan.call_arguments(next)) pending.push_back(argument);
  }
  return false;
}

// Whether the call `value` raises a data error on a row it evaluates, as its
// contract declares (stage_call_contracts.hpp) for its operand types, labels,
// literal radius and the `facts` of the relation it is evaluated over.
bool raises(StagePlan const& plan, Expr const& value, FieldFacts facts) {
  auto const arguments = plan.call_arguments(value);
  if ((value.call == Call::kDistance || value.call == Call::kDWithin) &&
      plan.expressions()[arguments[0]].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) return true;
  auto const operand_is = [&](auto&& predicate) {
    return std::any_of(arguments.begin(), arguments.end(), [&](std::size_t argument) {
      return predicate(plan.expressions()[argument].type);
    });
  };
  auto const millisecond = [](ValueType const& type) {
    return (type.logical == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP || type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION) &&
           type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
  };
  switch (call_contract(value.call).row_errors) {
    case RowErrors::kNever:
      return false;
    case RowErrors::kSpatialLabels:
      return !same_known_geometry_label(plan, value, facts) || unclosed_operand(plan, value);
    case RowErrors::kSphereLabels: {
      auto const label = same_known_geometry_label(plan, value, facts);
      return !label || unclosed_operand(plan, value) || !point_operands(plan, value, facts) ||
             (arguments.size() == 2 && *label != 4326 && *label != 0);
    }
    case RowErrors::kSpatialLabelsAndRadius: {
      if (arguments.size() != 3) return true;
      auto const& radius = plan.expressions()[arguments[2]];
      if (radius.kind != ExprKind::kLiteral || radius.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64)
        return true;
      auto const& literal = plan.operation(radius.op_index);
      if (literal.value_valid == 0) return false;
      return !same_known_geometry_label(plan, value, facts) || unclosed_operand(plan, value) ||
             std::bit_cast<double>(literal.value_bits) < 0.0;
    }
    case RowErrors::kAlways:
    case RowErrors::kRefusesRow:
      return true;
    case RowErrors::kNumericOperand:
      return operand_is([](ValueType const& type) { return type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC; });
    case RowErrors::kMillisecondOperand:
      return operand_is(millisecond);
    case RowErrors::kWkbOperand:
      return std::any_of(arguments.begin(), arguments.end(), [&](std::size_t argument) {
        auto const& operand = plan.expressions()[argument];
        return operand.kind == ExprKind::kCall && operand.call == Call::kGeomFromWkb;
      });
    case RowErrors::kRejectedOperand: {
      if (std::any_of(arguments.begin(), arguments.end(), [&](std::size_t argument) {
            auto const& operand = plan.expressions()[argument];
            return operand.kind == ExprKind::kField && facts.rejected(operand.field_ordinal);
          })) {
        return true;
      }
      auto const& operand = plan.expressions()[arguments[0]];
      if (operand.kind != ExprKind::kField) return true;
      auto const& field = plan.scope_fields_of(operand.relation)[operand.field_ordinal];
      return field.origin_read == kNone ||
             !plan.read_field_decoded(field.origin_read, field.origin_ordinal);
    }
    case RowErrors::kCollectionOperand:
      return std::any_of(arguments.begin(), arguments.end(), [&](std::size_t argument) {
        return reads_collections(plan, argument, facts);
      });
  }
  return true;
}

}

bool call_raises(StagePlan const& plan, std::size_t expression, FieldFacts facts) {
  auto const& value = plan.expressions()[expression];
  return value.kind == ExprKind::kCall && raises(plan, value, facts);
}

bool can_raise(StagePlan const& plan, std::size_t expression, FieldFacts facts) {
  std::vector<std::size_t> pending{expression};
  while (!pending.empty()) {
    auto const& next = plan.expressions()[pending.back()];
    pending.pop_back();
    if (next.kind == ExprKind::kField &&
        (facts.rejected(next.field_ordinal) ||
         plan.scalar_provider(next.relation, next.field_ordinal).stage != kNone)) {
      return true;
    }
    if (next.kind != ExprKind::kCall) continue;
    if (raises(plan, next, facts)) return true;
    for (auto const argument : plan.call_arguments(next)) pending.push_back(argument);
  }
  return false;
}

}

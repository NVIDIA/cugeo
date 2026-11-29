// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_region_shape.hpp"

#include "api_boundary.hpp"
#include "geometry_literal_contract.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

std::vector<std::size_t> field_leaves(StagePlan const& plan, std::size_t expression, bool* parameter) {
  if (parameter != nullptr) *parameter = false;
  std::vector<std::size_t> leaves;
  std::vector<std::size_t> pending{expression};
  while (!pending.empty()) {
    auto const& value = plan.expressions()[pending.back()];
    pending.pop_back();
    if (value.kind == ExprKind::kField) {
      leaves.push_back(value.field_ordinal);
    } else if (value.kind == ExprKind::kParameter) {
      if (parameter != nullptr) *parameter = true;
    } else if (value.kind == ExprKind::kCall) {
      for (auto const argument : plan.call_arguments(value)) pending.push_back(argument);
    }
  }
  return leaves;
}

std::uint32_t declared_families(StagePlan const& plan, std::size_t expression) {
  auto const& value = plan.expressions()[expression];
  if (value.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) return 0;
  auto const& operation = plan.descriptor().operations[value.op_index];
  auto const* records = plan.descriptor().semantics + operation.semantic_offset;
  auto const inputs = records[0].arguments[7] >> 32u;
  return records[1 + inputs].geometry_family_mask;
}

bool over_pairs(StagePlan const& plan, std::size_t relation) {
  for (auto r = relation; r != kNone;) {
    auto const& value = plan.relations()[r];
    switch (value.kind) {
      case RelKind::kFilter:
      case RelKind::kProject:
      case RelKind::kSort:
      case RelKind::kTopK:
      case RelKind::kLimit:
      case RelKind::kWindow:
        r = value.input;
        break;
      case RelKind::kJoin:
        if (!value.semi_join && !value.anti_join && !value.right_constant) return true;
        r = value.input;
        break;
      default:
        return false;
    }
  }
  return false;
}

void region_not_executable(StagePlan const& plan, std::size_t stage, std::size_t op,
                           std::string_view reason) {
  std::string message = "stage program not executable";
  if (stage != kNone && stage < plan.stages().size()) {
    message += ": stage " + std::to_string(stage) + " " +
               implementation_name(plan.stages()[stage].implementation);
  }
  if (op != kNone) message += " op " + std::to_string(op);
  message += ": ";
  message += reason;
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, std::string_view{message});
}

SpatialJoinRegion spatial_join_shape(StagePlan const& plan, std::size_t stage,
                                     std::size_t join_relation) {
  SpatialJoinRegion region;
  region.join = join_relation;
  auto const& join = plan.relations()[join_relation];
  region.left_fields = plan.relations()[join.input].field_count;
  region.left_join = join.left_join;
  region.semi_join = join.semi_join;
  region.anti_join = join.anti_join;
  // The input an operand reads: 1 = left, 2 = right, 0 = none or both.
  auto const reads = [&](std::size_t operand) {
    bool reads_left = false;
    bool reads_right = false;
    for (auto const ordinal : field_leaves(plan, operand)) {
      (ordinal < region.left_fields ? reads_left : reads_right) = true;
    }
    return reads_left == reads_right ? 0 : (reads_left ? 1 : 2);
  };
  std::vector<std::size_t> conjuncts;
  std::vector<std::size_t> pending{join.condition};
  while (!pending.empty()) {
    auto const index = pending.back();
    pending.pop_back();
    auto const& value = plan.expressions()[index];
    if (value.kind == ExprKind::kCall && value.call == Call::kAnd) {
      auto const arguments = plan.call_arguments(value);
      for (auto it = arguments.rbegin(); it != arguments.rend(); ++it) pending.push_back(*it);
      continue;
    }
    conjuncts.push_back(index);
  }
  auto driver = conjuncts.size();
  for (std::size_t c = 0; c < conjuncts.size() && driver == conjuncts.size(); ++c) {
    auto const& value = plan.expressions()[conjuncts[c]];
    if (value.kind != ExprKind::kCall || !is_spatial_predicate(value.call)) continue;
    auto const operands = plan.call_arguments(value);
    if (value.call == Call::kDWithin &&
        plan.expressions()[operands[2]].kind != ExprKind::kLiteral) continue;
    auto const first = reads(operands[0]);
    auto const second = reads(operands[1]);
    if (plan.expressions()[operands[0]].constant || plan.expressions()[operands[1]].constant ||
        first == 0 || second == 0 || first == second) {
      continue;
    }
    driver = c;
    region.predicate = value.call;
    region.operands[0] = operands[0];
    region.operands[1] = operands[1];
    region.operand_reads_left[0] = first == 1;
    region.operand_reads_left[1] = second == 1;
    if (value.call == Call::kDWithin) region.radius = operands[2];
  }
  if (driver == conjuncts.size()) {
    region_not_executable(plan, stage, plan.expressions()[join.condition].op_index,
                          "SPATIAL_JOIN: the condition needs a Point/region spatial predicate "
                          "whose per-row operands read one join input each");
  }
  region.predicate_conjunct = conjuncts[driver];
  for (auto const conjunct : conjuncts) {
    if (conjunct != region.predicate_conjunct) region.residuals.push_back(conjunct);
  }
  region.conjuncts = std::move(conjuncts);
  return region;
}

std::optional<EqualityKey> equality_key(ValueType const& a, ValueType const& b) {
  using Form = EqualityKey::Form;
  auto const exact = [](ValueType const& type) {
    return type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL || type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC;
  };
  if (exact(a) && exact(b)) {
    if (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC || b.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
      return EqualityKey{Form::kExactNumeric, 0};
    }
    // As comparison(): Decimals whose common scale could carry a
    // coefficient past 38 digits compare (and so hash) as exact numerics.
    auto const scale = std::max(a.scale, b.scale);
    if (a.precision - a.scale + scale > 38 || b.precision - b.scale + scale > 38) {
      return EqualityKey{Form::kExactNumeric, 0};
    }
    if (a.scale == b.scale && (a.precision <= 18) == (b.precision <= 18)) {
      return EqualityKey{Form::kDirect, 0};
    }
    return EqualityKey{Form::kDecimal, scale};
  }
  if (a.logical != b.logical) return std::nullopt;
  switch (a.logical) {
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64:
      return EqualityKey{Form::kFloat64, 0};
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      return EqualityKey{a.unit == b.unit ? Form::kDirect : Form::kMillisSplit, 0};
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN:
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE:
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
      if (!a.same_value(b)) return std::nullopt;
      return EqualityKey{Form::kDirect, 0};
    default:
      return std::nullopt;
  }
}

EquiJoinRegion equi_join_shape(StagePlan const& plan,
                               std::size_t join_relation) {
  EquiJoinRegion region;
  region.join = join_relation;
  auto const& join = plan.relations()[join_relation];
  region.left_fields = plan.relations()[join.input].field_count;
  region.left_join = join.left_join;
  region.semi_join = join.semi_join;
  region.anti_join = join.anti_join;
  // The input a key operand reads: 1 = left, 2 = right, 0 = none or both.
  auto const reads = [&](std::size_t operand) {
    bool reads_left = false;
    bool reads_right = false;
    for (auto const ordinal : field_leaves(plan, operand)) {
      (ordinal < region.left_fields ? reads_left : reads_right) = true;
    }
    return reads_left == reads_right ? 0 : (reads_left ? 1 : 2);
  };
  std::vector<std::size_t> pending{join.condition};
  while (!pending.empty()) {
    auto const index = pending.back();
    pending.pop_back();
    auto const& value = plan.expressions()[index];
    if (value.kind == ExprKind::kCall && value.call == Call::kAnd) {
      auto const arguments = plan.call_arguments(value);
      for (auto it = arguments.rbegin(); it != arguments.rend(); ++it) pending.push_back(*it);
      continue;
    }
    if (value.kind == ExprKind::kCall &&
        (value.call == Call::kEqual || value.call == Call::kNotDistinct)) {
      auto const operands = plan.call_arguments(value);
      auto const& a = plan.expressions()[operands[0]];
      auto const& b = plan.expressions()[operands[1]];
      auto const first = reads(operands[0]);
      auto const second = reads(operands[1]);
      auto const key = equality_key(a.type, b.type);
      // Each operand reads one input (a row-invariant field is still a
      // per-row key value), as the Rust selection's equi key_pair.
      if (first != 0 && second != 0 && first != second && key.has_value()) {
        region.left_keys.push_back(first == 1 ? operands[0] : operands[1]);
        region.right_keys.push_back(first == 1 ? operands[1] : operands[0]);
        region.null_safe.push_back(value.call == Call::kNotDistinct);
        region.key_forms.push_back(*key);
        continue;
      }
    }
    // TRUE is the identity of AND: a CROSS JOIN's whole condition, or a
    // written TRUE conjunct, is no residual (as the Rust selection's
    // equi_status).
    if (!plan.true_literal(index)) region.residuals.push_back(index);
  }
  return region;
}

}

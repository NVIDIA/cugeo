// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns expression building for stage programs: occurrence resolution, the
// recursive expression builder, per-call type checks and the per-relation
// expression pass (conditions, projections, keys and aggregates). It does
// not own relation creation (stage_plan_relations.cpp) or the relation,
// output-kind and region checks (stage_plan_regions.cpp).

#include "stage_plan/stage_plan_builder.hpp"

#include "exact_arithmetic_contract.hpp"
#include "geometry_literal_contract.hpp"

#include <algorithm>
#include <bit>

namespace cugeo::geometry::cudf::detail::stage {

std::size_t StagePlanBuilder::expression(std::uint64_t occurrence,
                                         std::size_t relation,
                                         std::size_t stage, std::size_t depth) {
  auto found = occurrence_producer_.find(occurrence);
  if (found == occurrence_producer_.end()) {
    fail(stage, kNone, "occurrence has no producer");
  }
  if (depth == 0) {
    // A root: the evaluator walks its expanded tree once per frame.
    expanded_total_ = std::min(expanded_total_ + expanded_[found->second],
                               kMaxExpandedExpressionNodes + 1);
    if (expanded_total_ > kMaxExpandedExpressionNodes) {
      fail(stage, found->second,
           "expanded expression trees are larger than " +
               std::to_string(kMaxExpandedExpressionNodes) + " nodes in total");
    }
  }
  return build_expression(found->second, relation, stage, depth);
}

std::size_t StagePlanBuilder::build_expression(std::size_t op,
                                               std::size_t relation,
                                               std::size_t stage,
                                               std::size_t depth) {
  auto const& operation = d_.operations[op];
  // check_expression_graph() proved the graph acyclic and bounded the
  // nesting, so this recursion is bounded by kMaxExpressionDepth.
  if (depth > kMaxExpressionDepth) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage expression depth");
  }
  // Preflight fixes parameter values for the execution, independent of row domains.
  if (operation.stage_id != stage &&
      !(operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_PARAMETER && operation.stage_id < stage)) {
    fail(stage, op, "an expression must live in its consumer's stage");
  }
  // A LEFT join's ON types its right fields pre-extension (on_left_join_),
  // so a build inside the ON is memoized apart from one over the join's
  // output (~relation never collides with a relation index).
  auto const memo = relation == on_left_join_ ? ~relation : relation;
  if (auto existing = expression_of_op_.find(op);
      existing != expression_of_op_.end()) {
    for (auto const& [built_over, index] : existing->second) {
      if (built_over == memo) return index;
    }
    for (auto const& [built_over, index] : existing->second) {
      if (!p_.expressions_[index].constant &&
          p_.expressions_[index].kind != ExprKind::kParameter) {
        fail(stage, op,
             built_over == ~memo ? "a LEFT join's ON expression is shared outside the ON"
                                 : "a row expression is shared across relations");
      }
    }
  }
  visited_[op] = true;
  Expr value;
  value.op_index = op;
  value.occurrence = operation.subject_id;
  value.relation = relation;
  auto const [inputs, outputs] = value_counts(op);
  if (outputs != 1) fail(stage, op, "expression output arity");
  switch (operation.operation_kind) {
    case CUGEO_GEOMETRY_CUDF_OP_FIELD: {
      value.kind = ExprKind::kField;
      if (operation.input0 > std::numeric_limits<std::uint32_t>::max() ||
          inputs != 1) {
        fail(stage, op, "field reference");
      }
      auto const fields = p_.scope_fields_of(relation);
      std::size_t ordinal = kNone;
      for (std::size_t i = 0; i < fields.size(); ++i) {
        if (fields[i].id == operation.input0) {
          ordinal = i;
          break;
        }
      }
      if (ordinal == kNone) {
        fail(stage, op, "field id is not in its evaluation relation");
      }
      auto const& field = fields[ordinal];
      auto type = field.type;
      auto constant = field.constant;
      if (relation == on_left_join_) {
        // Inside a LEFT join's ON condition a right field is a pair value,
        // not null-extended: the right input's own type, and its constness
        // over the pairs.
        auto const& join = p_.relations_[relation];
        auto const left_count = p_.relations_[join.input].field_count;
        if (ordinal >= left_count) {
          type = p_.fields_of(join.right)[ordinal - left_count].type;
          constant = left_join_pair_constant_.at(relation).at(ordinal - left_count);
        }
      }
      if (!(input_type(op, 0) == type) || !(output_type(op, 0) == type)) {
        fail(stage, op, "field value contract");
      }
      value.field_ordinal = ordinal;
      value.type = type;
      value.constant = constant;
      break;
    }
    case CUGEO_GEOMETRY_CUDF_OP_PARAMETER: {
      value.kind = ExprKind::kParameter;
      value.type = operation_type(operation);
      if (inputs != 0 || !(output_type(op, 0) == value.type) ||
          value.type.logical < CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ||
          value.type.logical > CUGEO_GEOMETRY_CUDF_TYPE_TEXT) {
        fail(stage, op, "parameter value contract");
      }
      break;
    }
    case CUGEO_GEOMETRY_CUDF_OP_LITERAL: {
      value.kind = ExprKind::kLiteral;
      value.type = operation_type(operation);
      value.constant = true;
      if (!(output_type(op, 0) == value.type)) {
        fail(stage, op, "literal value contract");
      }
      switch (value.type.logical) {
        case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN:
        case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
        case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
        case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64:
        case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
        case CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY:
        case CUGEO_GEOMETRY_CUDF_TYPE_DATE:
          break;
        case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
          if (!decimal_supported(value.type)) fail(stage, op, "decimal literal type");
          break;
        case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
        case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
          if (!time_unit_supported(value.type)) fail(stage, op, "literal time unit");
          break;
        case CUGEO_GEOMETRY_CUDF_TYPE_BINARY:
        case CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY:
          if (operation.value_valid != 0) fail(stage, op, "a Binary literal is only NULL");
          break;
        default:
          fail(stage, op, "literal type");
      }
      break;
    }
    case CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL: {
      value.kind = ExprKind::kCall;
      value.type = operation_type(operation);
      auto const call = call_of(operation.semantic_name);
      if (!call.has_value()) fail(stage, op, "call has no stage implementation");
      value.call = *call;
      auto const refs = references(op);
      if (refs.size() != operation.input0 || inputs != refs.size()) {
        fail(stage, op, "call arity");
      }
      std::vector<std::size_t> arguments;
      bool constant = true;
      for (std::size_t i = 0; i < refs.size(); ++i) {
        if (refs[i].kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE || refs[i].auxiliary != 0) {
          fail(stage, op, "call operand reference");
        }
        auto const argument = expression(refs[i].id, relation, stage, depth + 1);
        auto const& argument_value = p_.expressions_[argument];
        if (!(argument_value.type == input_type(op, i))) {
          fail(stage, op, "call operand value contract");
        }
        constant = constant && argument_value.constant;
        arguments.push_back(argument);
      }
      value.first_argument = p_.arguments_.size();
      value.argument_count = arguments.size();
      p_.arguments_.insert(p_.arguments_.end(), arguments.begin(), arguments.end());
      value.constant = constant;
      check_call(value, stage);
      break;
    }
    default:
      fail(stage, op, "not an expression operation");
  }
  auto const index = p_.expressions_.size();
  auto& builds = expression_of_op_[op];
  if (!builds.empty() && !value.constant && value.kind != ExprKind::kParameter) {
    fail(stage, op, "a row expression is shared across relations");
  }
  p_.expressions_.push_back(value);
  builds.emplace_back(memo, index);
  return index;
}

bool StagePlanBuilder::point_operand(std::size_t expression) const {
  auto const& value = p_.expressions_[expression];
  return value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
}

void StagePlanBuilder::check_call(Expr& value, std::size_t stage) {
  auto const op = value.op_index;
  auto const& operation = d_.operations[op];
  auto const arguments = p_.call_arguments(value);
  auto type = [&](std::size_t i) -> ValueType const& {
    return p_.expressions_[arguments[i]].type;
  };
  auto require = [&](bool condition, std::string_view reason) {
    if (!condition) fail(stage, op, reason);
  };
  // A spatial predicate takes one per-row and one constant operand, or two
  // per-row operands (evaluated pair by pair over the frame's rows: a
  // SPATIAL_JOIN condition or residual, or a FILTER/PROJECT over PAIRS).
  // ST_Distance takes one constant, or two per-row operands: the pairs of a
  // KNN_JOIN of those operands carry the distance (Expr::knn_join), and any
  // other frame measures the pair (point_pair_distance).
  auto one_constant_geometry = [&](std::size_t first, std::size_t second) {
    auto const& left = p_.expressions_[arguments[first]];
    auto const& right = p_.expressions_[arguments[second]];
    require(left.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                right.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
            "spatial operands must be geometries");
    if (!left.constant && !right.constant) {
      if (value.call != Call::kDistance) return;
      // KNN binding keeps precedence.
      return;
    }
    require(left.constant != right.constant,
            "a spatial call needs one per-row and one constant operand");
  };
  switch (value.call) {
    case Call::kAnd:
    case Call::kOr:
      require(arguments.size() == 2 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
                  type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
              "boolean connective types");
      break;
    case Call::kNot:
      require(arguments.size() == 1 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
              "NOT types");
      break;
    case Call::kIsNull:
      require(arguments.size() == 1 && value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
                  !value.type.nullable &&
                  (orderable(type(0)) || type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC ||
                   type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY ||
                   type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_BINARY),
              "IS NULL operand type");
      break;
    case Call::kEqual:
    case Call::kNotDistinct:
    case Call::kLessThan:
    case Call::kLessEqual:
    case Call::kInList: {
      auto const family = comparison_family(operation.semantic_detail);
      require(family.has_value(), "comparison overload");
      require(value.call == Call::kInList ? arguments.size() >= 2
                                          : arguments.size() == 2,
              "comparison arity");
      require(value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, "comparison result");
      require(value.call != Call::kNotDistinct || !value.type.nullable,
              "IS NOT DISTINCT FROM is never NULL");
      auto const ordered = value.call == Call::kLessThan ||
                           value.call == Call::kLessEqual;
      require(!ordered || (*family != CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
                           *family != CUGEO_GEOMETRY_CUDF_TYPE_TEXT),
              "no Boolean or text ordering in this profile");
      for (std::size_t i = 0; i < arguments.size(); ++i) {
        auto const& t = type(i);
        require(t.logical == *family || (*family == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC &&
                                         t.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL),
                "comparison operand family");
        if (t.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) {
          require(decimal_supported(t), "decimal operand");
        }
        if (t.logical == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP || t.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION) {
          require(time_unit_supported(t), "time unit");
        }
      }
      break;
    }
    case Call::kDateTrunc: {
      require(arguments.size() == 2, "date_trunc arity");
      auto const& unit = p_.expressions_[arguments[0]];
      auto const& timestamp = p_.expressions_[arguments[1]];
      require(unit.kind == ExprKind::kLiteral, "date_trunc unit literal");
      require(time_unit_supported(timestamp.type) &&
                  timestamp.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
              "date_trunc timestamp");
      auto const admitted = admit_date_trunc_operation(
          operation, d_.operations[unit.op_index],
          d_.operations[timestamp.op_index], references(op), records(op));
      require(admitted.ok(), "date_trunc(unit, timestamp) contract");
      break;
    }
    case Call::kSubtractTimestamp:
      require(arguments.size() == 2 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP &&
                  type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP &&
                  time_unit_supported(type(0)) && time_unit_supported(type(1)) &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION &&
                  value.type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
              "timestamp subtraction types");
      break;
    case Call::kToTimestamp:
      require(arguments.size() == 1 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_DATE &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP &&
                  value.type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND &&
                  value.type.nullable == type(0).nullable,
              "to_timestamp types");
      break;
    case Call::kAddDays:
    case Call::kSubtractDays:
      require(arguments.size() == 2 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_DATE &&
                  type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DATE &&
                  value.type.nullable == (type(0).nullable || type(1).nullable),
              "date +/- integer types");
      break;
    case Call::kSubtractDate:
      require(arguments.size() == 2 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_DATE &&
                  type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_DATE &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
                  value.type.nullable == (type(0).nullable || type(1).nullable),
              "date - date types");
      break;
    case Call::kToInt64:
      require(arguments.size() == 1 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64,
              "to_int64 types");
      break;
    case Call::kToFloat64:
      require(arguments.size() == 1 &&
                  (type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ||
                   type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 ||
                   type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 ||
                   type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC ||
                   type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
              "to_float64 types");
      break;
    case Call::kGeomFromWkb: {
      require((arguments.size() == 1 || arguments.size() == 2) && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_BINARY &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.nullable == type(0).nullable &&
                  p_.expressions_[arguments[0]].kind == ExprKind::kField,
              "geom_from_wkb must decode a Binary field");
      auto const all = records(op);
      if (arguments.size() == 2) {
        auto const& label = p_.expressions_[arguments[1]];
        auto const& literal = d_.operations[label.op_index];
        require(label.kind == ExprKind::kLiteral && type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
                    !type(1).nullable && literal.value_valid == 1 &&
                    bytes_equal(operation.semantic_detail, "binary_wkb_srid_literal"),
                "geom_from_wkb literal int4 SRID");
        value.wkb_explicit_srid = true;
        value.wkb_srid = canonical_postgis_srid(std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(literal.value_bits)));
      } else {
        require(bytes_equal(operation.semantic_detail, "binary_wkb"), "geom_from_wkb unary overload");
      }
      require(all.size() == arguments.size() + 2 && all[1].arguments[3] == CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA &&
                  all[1].arguments[4] == CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL &&
                  all.back().arguments[3] == CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA &&
                  all.back().arguments[4] == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR &&
                  all.back().geometry_srid == value.wkb_srid,
              "geom_from_wkb decode contract");
      break;
    }
    case Call::kIsEmpty:
      require(arguments.size() == 1 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
                  value.type.nullable == type(0).nullable &&
                  bytes_equal(operation.semantic_detail, "geometry"),
              "ST_IsEmpty types");
      break;
    case Call::kX:
    case Call::kY:
      require(arguments.size() == 1 && point_operand(arguments[0]) &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
              "ST_X/ST_Y operand");
      break;
    case Call::kDistance:
      require((arguments.size() == 2 || arguments.size() == 3) && value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && value.type.nullable,
              "ST_Distance types");
      if (type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) {
        require(type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY &&
                    (arguments.size() == 2 || type(2).logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN), "geography Distance operands");
      } else {
        require(arguments.size() == 2, "geometry Distance arity");
        one_constant_geometry(0, 1);
      }
      break;
    case Call::kDistanceSphere: {
      // Each operand per-row or constant (point_pair_sphere_distance).
      auto const radius = arguments.size() == 3;
      require((arguments.size() == 2 || radius) && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  (!radius || type(2).logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
                  bytes_equal(operation.semantic_detail,
                              radius ? "geometry_geometry_radius" : "geometry_geometry"),
              "ST_DistanceSphere types");
      break;
    }
    case Call::kIntersects:
    case Call::kContains:
    case Call::kWithin:
    case Call::kCovers:
    case Call::kCoveredBy:
    case Call::kTouches:
    case Call::kEquals:
      require(arguments.size() == 2 && value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
              "spatial predicate types");
      one_constant_geometry(0, 1);
      break;
    case Call::kConvexHull:
    case Call::kArea:
      require(arguments.size() == 1 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.logical == (value.call == Call::kArea ? CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                                                                   : CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY),
              value.call == Call::kArea ? "ST_Area types" : "ST_ConvexHull types");
      if (value.call == Call::kConvexHull) check_function_call(value, stage);
      break;
    case Call::kCentroid:
    case Call::kMakePoint:
    case Call::kMakeEnvelope:
    case Call::kBoundary:
    case Call::kEnvelope:
    case Call::kBuffer:
    case Call::kUnaryUnion:
    case Call::kCollectionExtract:
    case Call::kTransform:
    case Call::kSetSrid:
    case Call::kToGeography:
    case Call::kNPoints:
    case Call::kSrid:
    case Call::kAsBinary:
    case Call::kAsEwkb:
    case Call::kGeometryType:
    case Call::kStGeometryType:
    case Call::kAsText:
    case Call::kAsEwkt:
    case Call::kXMin:
    case Call::kYMin:
    case Call::kXMax:
    case Call::kYMax:
    case Call::kExtract:
    case Call::kDatePart:
    case Call::kMakeValid:
      check_function_call(value, stage);
      break;
    case Call::kFloor:
    case Call::kCheckedDivide:
      check_arithmetic(value, stage);
      break;
    case Call::kMakeLine:
      require(arguments.size() == 2 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  bytes_equal(operation.semantic_detail, "point_point"),
              "ST_MakeLine types");
      break;
    case Call::kLength:
    case Call::kPerimeter:
      require(arguments.size() == 1 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
                  value.type.nullable == type(0).nullable &&
                  bytes_equal(operation.semantic_detail, "geometry"),
              "geometry length measure types");
      break;
    case Call::kIntersection:
    case Call::kDifference:
    case Call::kUnion:
    case Call::kSymDifference:
      require(arguments.size() == 2 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.nullable == (type(0).nullable || type(1).nullable) &&
                  bytes_equal(operation.semantic_detail, "geometry_geometry"),
              "geometry overlay types");
      break;
    case Call::kAdd:
    case Call::kSubtract:
    case Call::kDivide:
      // A Float64 divisor not proven nonzero: division raises 22012.
      if (bytes_equal(operation.semantic_detail, "float64_checked")) {
        value.call = Call::kCheckedDivide;
        check_arithmetic(value, stage);
        break;
      }
      if (!exact_overload_detail(text(operation.semantic_detail))) {
        check_arithmetic(value, stage);
        break;
      }
      // An exact overload is exact arithmetic, not a Float64 program node.
      value.call = value.call == Call::kAdd        ? Call::kExactAdd
                   : value.call == Call::kSubtract ? Call::kExactSubtract
                                                   : Call::kExactDivide;
      [[fallthrough]];
    case Call::kExactAdd:
    case Call::kExactSubtract:
    case Call::kExactDivide:
    case Call::kMultiply:
      if (value.call == Call::kMultiply && bytes_equal(operation.semantic_detail, "float64")) {
        check_arithmetic(value, stage);
        break;
      }
      [[fallthrough]];
    case Call::kModulo: {
      auto const exact = [&](ValueType const& t) {
        return ExactType{t.logical, t.precision, t.scale};
      };
      auto const op = exact_op(text(operation.semantic_name));
      require(arguments.size() == 2 && op.has_value(), "exact arithmetic arity");
      auto const overload = exact_overload(*op, exact(type(0)), exact(type(1)));
      auto const result = exact(value.type);
      require(overload.has_value() &&
                  overload->detail == text(operation.semantic_detail) &&
                  (overload->result.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL
                       ? overload->result == result
                       : overload->result.logical == result.logical),
              "exact arithmetic types");
      break;
    }
    case Call::kToDecimal: {
      auto const decimal =
          arguments.size() == 1 ? exact_integer_decimal(type(0).logical) : std::nullopt;
      require(decimal.has_value() &&
                  *decimal == ExactType{value.type.logical, value.type.precision,
                                        value.type.scale},
              "to_decimal types");
      break;
    }
    case Call::kToText:
      require(arguments.size() == 1 &&
                  (type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ||
                   type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64) &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT &&
                  value.type.nullable == type(0).nullable,
              "to_text types");
      break;
    case Call::kTextConcat:
    case Call::kReplace: {
      std::size_t const count = value.call == Call::kReplace ? 3 : 2;
      auto nullable = false;
      auto texts = arguments.size() == count;
      for (std::size_t i = 0; texts && i < count; ++i) {
        texts = type(i).logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
        nullable = nullable || type(i).nullable;
      }
      require(texts && value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && value.type.nullable == nullable,
              "text function types");
      break;
    }
    case Call::kToNumeric:
      require(arguments.size() == 1 &&
                  (type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ||
                   type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 ||
                   type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC,
              "to_numeric types");
      break;
    case Call::kCaseWhen:
      if (bytes_equal(d_.operations[value.op_index].semantic_detail, "searched_value")) {
        // Both arms and the result share one value type (scale, unit).
        require(arguments.size() == 3 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
                    value.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
                    (orderable(value.type) || value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) &&
                    type(1).same_value(value.type) && type(2).same_value(value.type) &&
                    value.type.nullable == (type(1).nullable || type(2).nullable),
                "searched CASE types");
        break;
      }
      if (bytes_equal(d_.operations[value.op_index].semantic_detail, "searched_geometry")) {
        // Guarded evaluation selects each row's geometry from the arm its
        // condition demands (stage_guarded_eval.hpp).
        require(arguments.size() == 3 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
                    value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                    type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                    type(2).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                    value.type.nullable == (type(1).nullable || type(2).nullable),
                "searched geometry CASE types");
        break;
      }
      check_arithmetic(value, stage);
      break;
    case Call::kNullIf:
      check_arithmetic(value, stage);
      break;
    case Call::kCoalesce: {
      // Every operand and the result share one value type (scale, unit; any
      // geometry type for a geometry COALESCE); NULL only where every operand
      // is.
      auto const detail = d_.operations[value.op_index].semantic_detail;
      auto const geometry = bytes_equal(detail, "coalesce_geometry");
      auto const family =
          geometry ? value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
          : bytes_equal(detail, "coalesce_float64")
              ? value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
              : bytes_equal(detail, "coalesce_value") &&
                    value.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
                    (orderable(value.type) || value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC);
      auto operands = arguments.size() >= 2;
      auto all_nullable = true;
      for (std::size_t i = 0; i < arguments.size(); ++i) {
        operands = operands && (geometry ? type(i).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                                         : type(i).same_value(value.type));
        all_nullable = all_nullable && type(i).nullable;
      }
      require(family && operands && value.type.nullable == all_nullable, "COALESCE types");
      break;
    }
    case Call::kGreatest:
    case Call::kLeast: {
      // Every operand has the result's value type (scale, unit); NULL only
      // where every operand is.
      auto const every = [&](auto predicate) {
        return std::all_of(arguments.begin(), arguments.end(),
                           [&](auto i) { return predicate(p_.expressions_[i].type); });
      };
      require(arguments.size() >= 2 && value.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
                  value.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_TEXT &&
                  (orderable(value.type) || value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) &&
                  every([&](ValueType const& t) { return t.same_value(value.type); }) &&
                  value.type.nullable == every([](ValueType const& t) { return t.nullable; }),
              "GREATEST/LEAST types");
      break;
    }
    case Call::kDWithin: {
      require((arguments.size() == 3 || arguments.size() == 4) && value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
                  type(2).logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
              "ST_DWithin types");
      if (type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) {
        require(type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY &&
                    (arguments.size() == 3 || type(3).logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN),
                "geography DWithin operands");
        break;
      }
      require(arguments.size() == 3, "geometry DWithin arity");
      one_constant_geometry(0, 1);
      break;
    }
  }
}

bool StagePlanBuilder::float64_literal(std::size_t expression, bool zero) const {
  auto const& value = p_.expressions_[expression];
  if (value.kind != ExprKind::kLiteral || value.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
    return false;
  }
  auto const& op = d_.operations[value.op_index];
  return op.value_valid != 0 && (std::bit_cast<double>(op.value_bits) == 0.0) == zero;
}

void StagePlanBuilder::check_arithmetic(Expr const& value, std::size_t stage) {
  auto const op = value.op_index;
  auto const detail = d_.operations[op].semantic_detail;
  auto const arguments = p_.call_arguments(value);
  auto float64 = [&](std::size_t i) {
    return p_.expressions_[arguments[i]].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
  };
  auto overload = [&](bool condition) {
    if (!condition) fail(stage, op, "arithmetic overload");
  };
  overload(value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64);
  switch (value.call) {
    case Call::kAdd:
    case Call::kSubtract:
    case Call::kMultiply:
      overload(bytes_equal(detail, "float64") && arguments.size() == 2 && float64(0) &&
               float64(1));
      break;
    case Call::kDivide: {
      overload((bytes_equal(detail, "float64_nonzero_literal") ||
                bytes_equal(detail, "float64_nullif_zero")) &&
               arguments.size() == 2 && float64(0) && float64(1));
      // The divisor is re-proved from its structure, never from the detail:
      // division by zero must be unreachable (there is no 22012 path).
      auto const& divisor = p_.expressions_[arguments[1]];
      auto const guarded = divisor.kind == ExprKind::kCall &&
                           divisor.call == Call::kNullIf &&
                           divisor.argument_count == 2 &&
                           float64_literal(p_.call_arguments(divisor)[1], true);
      if (!guarded && !float64_literal(arguments[1], false)) {
        fail(stage, op, "division needs a nonzero literal or NULLIF(v, 0) divisor");
      }
      break;
    }
    case Call::kCheckedDivide:
      overload(bytes_equal(detail, "float64_checked") && arguments.size() == 2 && float64(0) &&
               float64(1));
      break;
    case Call::kFloor:
      overload(bytes_equal(detail, "float64") && arguments.size() == 1 && float64(0));
      break;
    case Call::kNullIf:
      overload(bytes_equal(detail, "float64_equality") && arguments.size() == 2 &&
               float64(0) && float64(1));
      break;
    case Call::kCaseWhen:
      overload((bytes_equal(detail, "searched_float64") ||
                bytes_equal(detail, "searched_float64_guarded_nonnull")) &&
               arguments.size() == 3 &&
               p_.expressions_[arguments[0]].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
               float64(1) && float64(2));
      break;
    default:
      fail(stage, op, "arithmetic overload");
  }
}

void StagePlanBuilder::relation_expressions(std::size_t index) {
  auto& relation = p_.relations_[index];
  auto const& operation = d_.operations[relation.op_index];
  auto const stage = relation.stage;
  auto const refs = references(relation.op_index);
  auto occurrence_refs = [&](std::size_t first, std::size_t count,
                             bool keys) -> std::vector<std::size_t> {
    std::vector<std::size_t> result;
    for (std::size_t i = first; i < first + count; ++i) {
      if (i >= refs.size() || refs[i].kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE ||
          (!keys && refs[i].auxiliary != 0)) {
        fail(stage, relation.op_index, "relation expression references");
      }
      result.push_back(expression(refs[i].id, relation.input, stage, 0));
    }
    return result;
  };
  switch (relation.kind) {
    case RelKind::kUnit:
    case RelKind::kRead:
    case RelKind::kLimit:
    case RelKind::kScalarize:
    case RelKind::kResult:
      if (!refs.empty()) fail(stage, relation.op_index, "unexpected references");
      break;
    case RelKind::kFilter: {
      if (!refs.empty()) fail(stage, relation.op_index, "unexpected references");
      relation.condition = expression(operation.input1, relation.input, stage, 0);
      if (p_.expressions_[relation.condition].type.logical != CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) {
        fail(stage, relation.op_index, "filter condition is not Boolean");
      }
      break;
    }
    case RelKind::kJoin: {
      if (knn_join(relation)) {
        // The query and target operands, over the join relation, kept as
        // the relation's two items (KnnJoinRegion).
        if (refs.size() != 2) fail(stage, relation.op_index, "KNN_JOIN operands");
        std::vector<std::size_t> operands;
        for (auto const& ref : refs) {
          if (ref.kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE || ref.auxiliary != 0) {
            fail(stage, relation.op_index, "KNN_JOIN operand references");
          }
          operands.push_back(expression(ref.id, index, stage, 0));
        }
        relation.first_item = p_.items_.size();
        relation.item_count = operands.size();
        p_.items_.insert(p_.items_.end(), operands.begin(), operands.end());
        break;
      }
      if (!refs.empty()) fail(stage, relation.op_index, "unexpected references");
      if (relation.left_join) on_left_join_ = index;
      relation.condition = expression(operation.input2, index, stage, 0);
      on_left_join_ = kNone;
      auto const& condition = p_.expressions_[relation.condition];
      if (pair_join(relation)) {
        // The exact shape is the SpatialJoinRegion's (check_regions).
        if (condition.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) {
          fail(stage, relation.op_index, "join condition is not Boolean");
        }
        break;
      }
      if (!p_.true_literal(relation.condition)) {
        fail(stage, relation.op_index, "a constant join's condition is TRUE");
      }
      break;
    }
    case RelKind::kProject: {
      if (operation.input1 != refs.size() ||
          refs.size() != relation.field_count) {
        fail(stage, relation.op_index, "projection arity");
      }
      auto const exprs = occurrence_refs(0, refs.size(), names_outputs(index));
      relation.first_item = p_.items_.size();
      relation.item_count = exprs.size();
      p_.items_.insert(p_.items_.end(), exprs.begin(), exprs.end());
      auto const fields = p_.fields_of(index);
      for (std::size_t i = 0; i < exprs.size(); ++i) {
        auto const& item = p_.expressions_[exprs[i]];
        auto const& type = item.type;
        if (!type.same_value(fields[i].type) ||
            (type.nullable && !fields[i].type.nullable)) {
          fail(stage, relation.op_index, "projection output type");
        }
        auto& output = p_.fields_[relation.first_field + i];
        output.constant = output.constant || item.constant;
        output.unclosed_rings = p_.unclosed_rings(exprs[i]);
        output.points_only = p_.points_only(exprs[i]);
        if (item.kind == ExprKind::kField) {
          auto const& source = p_.fields_of(item.relation)[item.field_ordinal];
          output.origin_read = source.origin_read;
          output.origin_ordinal = source.origin_ordinal;
        }
      }
      break;
    }
    case RelKind::kWindow:
      window_expressions(index);
      break;
    case RelKind::kSort:
    case RelKind::kTopK: {
      if (operation.input1 != refs.size() || refs.empty()) {
        fail(stage, relation.op_index, "ordering key arity");
      }
      if (relation.kind == RelKind::kSort && operation.input2 != 0) {
        fail(stage, relation.op_index, "sort parameters");
      }
      auto const exprs = occurrence_refs(0, refs.size(), true);
      relation.first_item = p_.sort_keys_.size();
      relation.item_count = exprs.size();
      for (std::size_t i = 0; i < exprs.size(); ++i) {
        auto const direction = refs[i].auxiliary >> 32u;
        auto const nulls = refs[i].auxiliary & 0xffffffffu;
        if ((direction != CUGEO_GEOMETRY_CUDF_SORT_ASCENDING &&
             direction != CUGEO_GEOMETRY_CUDF_SORT_DESCENDING) ||
            (nulls != CUGEO_GEOMETRY_CUDF_NULLS_FIRST && nulls != CUGEO_GEOMETRY_CUDF_NULLS_LAST) ||
            !ordering_key(p_.expressions_[exprs[i]].type)) {
          fail(stage, relation.op_index, "ordering key");
        }
        p_.sort_keys_.push_back({exprs[i], direction == CUGEO_GEOMETRY_CUDF_SORT_DESCENDING,
                                 nulls == CUGEO_GEOMETRY_CUDF_NULLS_FIRST});
      }
      break;
    }
    case RelKind::kAggregate: {
      auto const key_count = static_cast<std::size_t>(operation.input1);
      auto const aggregate_count = static_cast<std::size_t>(operation.input2);
      auto const fields = p_.fields_of(index);
      // Keys alone group as DISTINCT does; a keyless Aggregate needs an aggregate.
      if (key_count + aggregate_count != fields.size() || fields.empty()) {
        fail(stage, relation.op_index, "aggregate arity");
      }
      // A stage-internal Aggregate's key references carry the key output
      // field ids in their auxiliary (relation_fields).
      auto const keys = occurrence_refs(0, key_count, names_outputs(index));
      relation.first_item = p_.items_.size();
      relation.item_count = keys.size();
      p_.items_.insert(p_.items_.end(), keys.begin(), keys.end());
      for (std::size_t i = 0; i < keys.size(); ++i) {
        auto const& type = p_.expressions_[keys[i]].type;
        // A NUMERIC key groups equal values at any display scale together.
        if (!type.same_value(fields[i].type) || !sort_orderable(type) ||
            (type.nullable && !fields[i].type.nullable)) {
          fail(stage, relation.op_index, "grouping key type");
        }
        p_.fields_[relation.first_field + i].unclosed_rings = p_.unclosed_rings(keys[i]);
        p_.fields_[relation.first_field + i].points_only = p_.points_only(keys[i]);
      }
      auto const aggregate_records = tail(relation.op_index);
      if (aggregate_records.size() != aggregate_count) {
        fail(stage, relation.op_index, "aggregate records");
      }
      relation.first_aggregate = p_.aggregates_.size();
      relation.aggregate_count = aggregate_count;
      std::size_t cursor = key_count;
      for (std::size_t i = 0; i < aggregate_count; ++i) {
        if (cursor >= refs.size() || refs[cursor].kind != CUGEO_GEOMETRY_CUDF_REF_AGGREGATE) {
          fail(stage, relation.op_index, "aggregate reference");
        }
        auto const kind_code = refs[cursor].auxiliary;
        ++cursor;
        auto const& record = aggregate_records[i];
        auto const& output = fields[key_count + i];
        AggregateSpec spec;
        spec.result = output.type;
        bool has_argument = true;
        if (kind_code == CUGEO_GEOMETRY_CUDF_COUNT_ROWS && record.kind == CUGEO_GEOMETRY_CUDF_RECORD_COUNT) {
          spec.kind = AggregateKind::kCountRows;
          has_argument = false;
        } else if (kind_code == CUGEO_GEOMETRY_CUDF_COUNT_VALID &&
                   record.kind == CUGEO_GEOMETRY_CUDF_RECORD_COUNT) {
          spec.kind = AggregateKind::kCountValid;
        } else if (kind_code == CUGEO_GEOMETRY_CUDF_AGGREGATE_AVERAGE &&
                   record.kind == CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE) {
          spec.kind = AggregateKind::kAverage;
          spec.ordered = record.arguments[3] == CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8;
          // ORDERED folds rows in input order, so the input must have one.
          if (spec.ordered && !defined_input_order(relation.input)) {
            fail(stage, relation.op_index,
                 "ordered Float8 AVG needs a defined input order: a Read's rows or the "
                 "pairs of a fixed-k KNN_JOIN whose inputs have one, through Filters, Projects, "
                 "SORT, TOP_K, LIMIT and a CONSTANT_JOIN's row side");
          }
        } else if (record.kind == CUGEO_GEOMETRY_CUDF_RECORD_AGGREGATE_VALUE &&
                   kind_code == record.tag &&
                   (kind_code == CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM ||
                    kind_code == CUGEO_GEOMETRY_CUDF_AGGREGATE_MIN ||
                    kind_code == CUGEO_GEOMETRY_CUDF_AGGREGATE_MAX)) {
          spec.kind = kind_code == CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM   ? AggregateKind::kSum
                      : kind_code == CUGEO_GEOMETRY_CUDF_AGGREGATE_MIN ? AggregateKind::kMin
                                                         : AggregateKind::kMax;
        } else if (kind_code == CUGEO_GEOMETRY_CUDF_AGGREGATE_COLLECT_GEOMETRY &&
                   record.kind == CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY) {
          spec.kind = AggregateKind::kCollect;
        } else if (kind_code == CUGEO_GEOMETRY_CUDF_AGGREGATE_UNION_GEOMETRY &&
                   record.kind == CUGEO_GEOMETRY_CUDF_RECORD_UNION_GEOMETRY) {
          spec.kind = AggregateKind::kUnion;
        } else {
          fail(stage, relation.op_index, "aggregate kind has no stage implementation");
        }
        if (has_argument) {
          auto const argument = occurrence_refs(cursor, 1, false);
          ++cursor;
          spec.expression = argument.front();
          spec.argument = p_.expressions_[spec.expression].type;
          p_.fields_[relation.first_field + key_count + i].unclosed_rings =
              p_.unclosed_rings(spec.expression);
        }
        auto const& a = spec.argument;
        auto const& r = spec.result;
        bool admitted = false;
        switch (spec.kind) {
          case AggregateKind::kCountRows:
          case AggregateKind::kCountValid:
            // COUNT(x) reads only x's validity, so any argument type counts:
            // Binary as stored, a geometry by its SQL NULL rows
            // (count_argument).
            admitted = r.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && !r.nullable;
            break;
          case AggregateKind::kSum:
            admitted =
                r.nullable &&
                ((a.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64) ||
                 (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
                  r.precision == 38 && r.scale == 0) ||
                 // Decimal(p <= 18) -> Decimal(38,s); a wider Decimal's sum
                 // may pass 38 digits, so it is NUMERIC (stage_exact_sums).
                 (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && decimal_supported(a) &&
                  a.precision <= 18 && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
                  r.precision == 38 && r.scale == a.scale) ||
                 (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && decimal_supported(a) &&
                  a.precision > 18 && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) ||
                 (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) ||
                 (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) ||
                 // Duration(unit) -> Duration(unit), exact in that unit (L2
                 // catalog); the sum must stay inside the PostgreSQL
                 // microsecond interval range (stage_aggregate.cpp).
                 (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION && time_unit_supported(a) &&
                  r.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION && r.unit == a.unit));
            break;
          case AggregateKind::kAverage:
            admitted =
                r.nullable &&
                (!spec.ordered || a.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) &&
                (((a.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 || a.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 ||
                   (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && decimal_supported(a)) ||
                   a.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) &&
                  r.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) ||
                 (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) ||
                 (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION &&
                  a.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND &&
                  r.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION &&
                  r.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND));
            break;
          case AggregateKind::kCollect:
          case AggregateKind::kUnion:
            admitted = a.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && r.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                       r.nullable;
            break;
          case AggregateKind::kMin:
          case AggregateKind::kMax:
            // Boolean orders FALSE before TRUE: MIN is bool_and, MAX bool_or.
            admitted = r.nullable && a.same_value(r) &&
                       (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN || a.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ||
                        a.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 ||
                        a.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 ||
                        (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && decimal_supported(a)) ||
                        a.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC ||
                        (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP && time_unit_supported(a)) ||
                        (a.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION && time_unit_supported(a)) ||
                        a.logical == CUGEO_GEOMETRY_CUDF_TYPE_DATE || a.logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT ||
                        a.logical == CUGEO_GEOMETRY_CUDF_TYPE_BINARY);
            break;
        }
        if (!admitted) {
          fail(stage, relation.op_index, "aggregate argument/result types");
        }
        p_.aggregates_.push_back(spec);
      }
      if (cursor != refs.size()) {
        fail(stage, relation.op_index, "aggregate reference coverage");
      }
      break;
    }
  }
}

}

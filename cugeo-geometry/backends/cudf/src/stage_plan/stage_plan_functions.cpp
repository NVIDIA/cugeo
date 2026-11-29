// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_extract_field.hpp"
#include "stage_plan/stage_plan_builder.hpp"

namespace cugeo::geometry::cudf::detail::stage {

void StagePlanBuilder::check_function_call(Expr& value, std::size_t stage) {
  auto const op = value.op_index;
  auto const& operation = d_.operations[op];
  auto const arguments = p_.call_arguments(value);
  auto type = [&](std::size_t i) -> ValueType const& {
    return p_.expressions_[arguments[i]].type;
  };
  auto require = [&](bool condition, std::string_view reason) {
    if (!condition) fail(stage, op, reason);
  };
  auto const detail = operation.semantic_detail;
  auto const unary_geometry = arguments.size() == 1 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
  switch (value.call) {
    case Call::kToGeography:
      require(unary_geometry && value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY && value.type.nullable == type(0).nullable && bytes_equal(detail, "geometry"), "geography construction types");
      break;
    case Call::kMakePoint:
    case Call::kMakeEnvelope: {
      auto const point = value.call == Call::kMakePoint;
      auto ordinates = arguments.size() == (point ? 2u : 4u);
      auto nullable = false;
      for (std::size_t i = 0; ordinates && i < arguments.size(); ++i) {
        ordinates = type(i).logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
        nullable = nullable || type(i).nullable;
      }
      require(ordinates && value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.nullable == nullable &&
                  bytes_equal(detail, point ? "float64_float64"
                                            : "float64_float64_float64_float64"),
              point ? "ST_MakePoint types" : "ST_MakeEnvelope types");
      break;
    }
    case Call::kCollectionExtract: {
      require(arguments.size() == 2 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.nullable == (type(0).nullable || type(1).nullable) &&
                  bytes_equal(detail, "geometry_polygon_literal"), "ST_CollectionExtract types");
      auto const& selector = p_.expressions_[arguments[1]];
      auto const& literal = d_.operations[selector.op_index];
      require(selector.kind == ExprKind::kLiteral &&
                  (literal.value_valid == 0 || literal.value_bits == 3), "ST_CollectionExtract requires literal 3");
      break;
    }
    case Call::kTransform:
      require(arguments.size() == 2 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.nullable == (type(0).nullable || type(1).nullable) &&
                  bytes_equal(detail, "geometry_target_literal"),
              "ST_Transform types");
      require(p_.expressions_[arguments[1]].kind == ExprKind::kLiteral,
              "ST_Transform target must be an Int32 literal or NULL");
      break;
    case Call::kSetSrid:
      require(arguments.size() == 2 && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.nullable == (type(0).nullable || type(1).nullable) &&
                  bytes_equal(detail, "geometry_srid_literal"),
              "ST_SetSRID types");
      require(p_.expressions_[arguments[1]].kind == ExprKind::kLiteral,
              "ST_SetSRID label must be an Int32 literal or NULL");
      break;
    case Call::kUnaryUnion:
    case Call::kCentroid:
    case Call::kBoundary:
    case Call::kEnvelope:
    case Call::kConvexHull:
      require(unary_geometry && value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.nullable == type(0).nullable &&
                  bytes_equal(detail, "planar_geometry"),
              value.call == Call::kCentroid     ? "ST_Centroid types"
              : value.call == Call::kConvexHull ? "ST_ConvexHull types"
                                                : "geometry derivation types");
      break;
    case Call::kBuffer: {
      auto const default_call = arguments.size() == 2 && bytes_equal(detail, "geometry_float64");
      auto const option_call = arguments.size() == 3 &&
          (bytes_equal(detail, "geometry_float64_text") ||
           bytes_equal(detail, "geometry_float64_int32"));
      require((default_call || option_call) && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.nullable == (type(0).nullable || type(1).nullable),
              "ST_Buffer types");
      // One distance for every row: the circle is built once per geometry
      // row, before the rows are aligned with the relation. A relation of at
      // most one row has one distance whatever it reads.
      require(p_.expressions_[arguments[1]].constant || p_.relations_[value.relation].zero_or_one,
              "ST_Buffer distance must be constant over the rows");
      if (option_call) {
        auto const& option = p_.expressions_[arguments[2]];
        auto const& literal = d_.operations[option.op_index];
        auto const q = bytes_equal(detail, "geometry_float64_int32");
        require(option.kind == ExprKind::kLiteral &&
                    literal.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL &&
                    literal.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL &&
                    !type(2).nullable && literal.value_valid == 1 &&
                    literal.semantic_detail.size == 0 &&
                    (q ? type(2).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 && literal.value_bits >= 1 &&
                             literal.value_bits <= 65536 && literal.semantic_name.size == 0
                       : type(2).logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && literal.value_bits == 0 &&
                             bytes_equal(literal.semantic_name, "invalid")),
                "ST_Buffer option must be a closed non-null literal");
      }
      break;
    }
    case Call::kMakeValid: {
      // The recorded reference exception-to-NULL case requires nullable output.
      // An unsupported SDK repair returns CUGEO_GEOMETRY_CUDA_UNSUPPORTED instead. See
      // cugeo-geometry/backends/cuda/contracts/makevalid.md.
      auto const text = arguments.size() == 2 && bytes_equal(detail, "geometry_text");
      require((text || (unary_geometry && bytes_equal(detail, "geometry"))) &&
                  type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                  value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && value.type.nullable,
              "ST_MakeValid types");
      if (text) {
        auto const& parameters = p_.expressions_[arguments[1]];
        auto const& literal = d_.operations[parameters.op_index];
        require(parameters.kind == ExprKind::kLiteral &&
                    literal.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL &&
                    literal.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL &&
                    type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && !type(1).nullable &&
                    literal.value_valid == 1 && literal.semantic_detail.size == 0 &&
                    literal.value_bits == 0 && bytes_equal(literal.semantic_name, "invalid"),
                "ST_MakeValid parameters must be the closed invalid literal");
      }
      break;
    }
    case Call::kNPoints:
      require(unary_geometry && value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
                  value.type.nullable == type(0).nullable && bytes_equal(detail, "geometry"),
              "ST_NPoints types");
      break;
    case Call::kSrid:
      require(unary_geometry && value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
                  value.type.nullable == type(0).nullable && bytes_equal(detail, "geometry"),
              "ST_SRID types");
      break;
    case Call::kAsBinary:
    case Call::kAsEwkb: {
      auto const ordered = arguments.size() == 2 && bytes_equal(detail, "geometry_text");
      require((unary_geometry && bytes_equal(detail, "geometry")) ||
                  (ordered && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY),
              "ST_AsBinary / ST_AsEWKB types");
      require(value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BINARY && value.type.nullable == type(0).nullable,
              "ST_AsBinary / ST_AsEWKB types");
      if (ordered) {
        auto const& order = p_.expressions_[arguments[1]];
        auto const& literal = d_.operations[order.op_index];
        require(order.kind == ExprKind::kLiteral && literal.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL &&
                    type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && !type(1).nullable &&
                    literal.value_valid == 1,
                "ST_AsBinary / ST_AsEWKB byte order must be a non-null Text literal");
      }
      break;
    }
    case Call::kGeometryType:
    case Call::kStGeometryType:
      require(unary_geometry && value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT &&
                  value.type.nullable == type(0).nullable && bytes_equal(detail, "geometry"),
              "GeometryType types");
      break;
    case Call::kAsText:
    case Call::kAsEwkt: {
      auto const digits = arguments.size() == 2 && bytes_equal(detail, "geometry_int32") &&
          type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      require((unary_geometry && bytes_equal(detail, "geometry")) ||
                  (digits && type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY),
              "ST_AsText / ST_AsEWKT types");
      require(value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT &&
                  value.type.nullable == (type(0).nullable || (digits && type(1).nullable)),
              "ST_AsText / ST_AsEWKT types");
      // The SDK writes a column's text at one maxdecimaldigits.
      require(!digits || p_.expressions_[arguments[1]].constant,
              "ST_AsText / ST_AsEWKT maxdecimaldigits must be constant over the rows");
      break;
    }
    case Call::kXMin:
    case Call::kYMin:
    case Call::kXMax:
    case Call::kYMax:
      // NULL for an EMPTY operand, so always nullable.
      require(unary_geometry && value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
                  value.type.nullable && bytes_equal(detail, "geometry"),
              "ST_XMin/ST_YMin/ST_XMax/ST_YMax types");
      break;
    case Call::kExtract:
    case Call::kDatePart: {
      require(arguments.size() == 2 && bytes_equal(detail, "text_timestamp") &&
                  type(0).logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT &&
                  type(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP && time_unit_supported(type(1)) &&
                  value.type.logical == (value.call == Call::kExtract ? CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC
                                                                      : CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) &&
                  value.type.nullable == type(1).nullable,
              "extract / date_part types");
      auto const& field = p_.expressions_[arguments[0]];
      require(field.kind == ExprKind::kLiteral && !field.type.nullable &&
                  extract_field(d_.operations[field.op_index].semantic_name).has_value(),
              "extract / date_part field must be a supported literal field name");
      break;
    }
    default:
      fail(stage, op, "not a function call");
  }
}

}

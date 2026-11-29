// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The contract of each stage call, declared once: the plan operation name it
// is bound from, and whether evaluating it can raise a data error on a row. Every Call has an entry (call_contract's
// switch has no default, so a new enumerator without one fails to compile
// under -Wswitch -Werror).

#include "stage_plan/stage_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace cugeo::geometry::cudf::detail::stage {

// When a call raises a data error on a row it evaluates.
enum class RowErrors : std::uint8_t {
  kNever,
  // On any present row its operands can reach.
  kAlways,
  // Only a demanded row can refuse the query.
  kRefusesRow,
  // Evaluated geometry labels can differ unless both are statically known
  // equal, or an operand may hold an unclosed ring (StagePlan::unclosed_rings),
  // which fails with CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED.
  kSpatialLabels,
  // kSpatialLabels' errors or a negative DWithin radius; a NULL radius
  // returns NULL before evaluating either geometry operand.
  kSpatialLabelsAndRadius,
  // kSpatialLabels' errors, and a refusal of a row that is not a Point unless
  // both operands are known Point-only; a two-operand call's geography cast
  // also refuses a row of an SRID other than 4326 or 0.
  kSphereLabels,
  // Only over a NUMERIC operand (a magnitude outside binary64).
  kNumericOperand,
  // Only over a millisecond Timestamp or Duration operand, which the call
  // widens to microseconds (extract, stage_extract.cu): a value past
  // +/-292,000 years exceeds them.
  kMillisecondOperand,
  // Only over a geom_from_wkb operand: ST_IsEmpty reads the record headers
  // of a field bound to its WKB (StagePlan::read_field_emptiness), where a
  // malformed record raises (stage_wkb_emptiness.cpp). Where the adapter
  // decodes the field instead, its malformed records raise at the Read or,
  // kept under a LIMIT, at the field's read (evaluate). It is classified
  // from the expression alone, since the join regions order their conjuncts
  // before the decode proofs.
  kWkbOperand,
  // Only over an operand whose rows a decode rejects: a field whose rows
  // its Read's decode rejected, kept under a LIMIT that decides its row
  // errors (GeometryColumn::rejected), read from the relation at run time
  // (FieldFacts), never at plan time; or a first operand the call decodes
  // itself, any but a field its Read decodes, which raises on a malformed
  // row.
  kRejectedOperand,
  // Only over an operand reading a field whose column holds
  // GeometryCollection rows, which the call refuses as a missing capability
  // (stage_geometry_functions.cpp): read from the relation at run time
  // (FieldFacts), never at plan time.
  kCollectionOperand,
};

struct CallContract final {
  // The plan operation name; empty for a call the builder retags from
  // another's name (an exact core:add, core:subtract or core:divide, or a
  // checked Float64 core:divide).
  std::string_view name;
  RowErrors row_errors{RowErrors::kNever};
  bool listed{};
};

constexpr CallContract call_contract(Call call) noexcept {
  using enum RowErrors;
  switch (call) {
    case Call::kAnd: return {"core:and", kNever, true};
    case Call::kOr: return {"core:or", kNever, true};
    case Call::kNot: return {"core:not", kNever, true};
    case Call::kIsNull: return {"core:is_null", kNever, true};
    case Call::kIsEmpty: return {"spatial:is_empty", kWkbOperand, true};
    case Call::kEqual: return {"core:equal", kNever, true};
    case Call::kNotDistinct: return {"core:not_distinct", kNever, true};
    case Call::kLessThan: return {"core:less_than", kNever, true};
    case Call::kLessEqual: return {"core:less_equal", kNever, true};
    case Call::kInList: return {"core:in_list", kNever, true};
    // timestamp out of range: a truncated instant outside PostgreSQL's range;
    // or a millisecond instant past 64-bit Unix microseconds.
    case Call::kDateTrunc: return {"core:date_trunc", kAlways, true};
    // interval out of range.
    case Call::kSubtractTimestamp: return {"core:subtract_timestamp", kAlways, true};
    // date out of range for timestamp / date out of range / integer out of
    // range, or a date past 64-bit Unix microseconds (stage_calendar.cu).
    case Call::kToTimestamp: return {"core:to_timestamp", kAlways, true};
    case Call::kAddDays: return {"core:add_days", kAlways, true};
    case Call::kSubtractDays: return {"core:subtract_days", kAlways, true};
    case Call::kSubtractDate: return {"core:subtract_date", kAlways, true};
    // Int32 widened to Int64.
    case Call::kToInt64: return {"core:to_int64", kNever, true};
    case Call::kToFloat64: return {"core:to_float64", kNumericOperand, true};
    // The source adapter decodes WKB a Read decodes before evaluation; the
    // call selects the value, and its operand's read raises the decode's
    // error on a row it rejected (stage_row_errors.hpp,
    // consume_rejected_rows). A field its Read does not decode is decoded by
    // the call (stage_wkb_decode.cpp).
    case Call::kGeomFromWkb: return {"spatial:geom_from_wkb", kRejectedOperand, true};
    // Ordinate extraction uses the input's column family contract.
    case Call::kX: return {"spatial:x", kNever, true};
    case Call::kY: return {"spatial:y", kNever, true};
    // Distance calls can raise on the evaluated operands' SRIDs and on an
    // unclosed ring; DWithin also checks its radius. The evaluator owns NULL/EMPTY precedence.
    case Call::kDistance: return {"spatial:distance", kSpatialLabels, true};
    case Call::kDistanceSphere: return {"spatial:distance_sphere", kSphereLabels, true};
    case Call::kDWithin: return {"spatial:dwithin", kSpatialLabelsAndRadius, true};
    case Call::kIntersects: return {"spatial:intersects", kRefusesRow, true};
    case Call::kContains: return {"spatial:contains", kRefusesRow, true};
    case Call::kWithin: return {"spatial:within", kRefusesRow, true};
    case Call::kCovers: return {"spatial:covers", kRefusesRow, true};
    case Call::kCoveredBy: return {"spatial:covered_by", kRefusesRow, true};
    case Call::kTouches: return {"spatial:touches", kRefusesRow, true};
    case Call::kEquals: return {"spatial:equals", kRefusesRow, true};
    case Call::kConvexHull: return {"spatial:convex_hull", kNever, true};
    case Call::kArea: return {"spatial:area", kCollectionOperand, true};
    // Float64 arithmetic: value out of range (overflow / underflow), division by zero.
    // Multiplication shares kMultiply with exact arithmetic below.
    case Call::kAdd: return {"core:add", kAlways, true};
    case Call::kSubtract: return {"core:subtract", kAlways, true};
    case Call::kDivide: return {"core:divide", kAlways, true};
    case Call::kNullIf: return {"core:null_if", kNever, true};
    // Its own arms are evaluated only over the rows that select them.
    case Call::kCaseWhen: return {"core:case_when", kNever, true};
    // An operand that can raise is evaluated only over the rows every earlier
    // one leaves NULL.
    case Call::kCoalesce: return {"core:coalesce", kNever, true};
    case Call::kMakePoint: return {"spatial:make_point", kNever, true};
    case Call::kMakeEnvelope: return {"spatial:make_envelope", kNever, true};
    // Operands of two SRIDs, EMPTY ones included.
    case Call::kMakeLine: return {"spatial:make_line", kAlways, true};
    case Call::kLength: return {"spatial:length", kCollectionOperand, true};
    case Call::kPerimeter: return {"spatial:perimeter", kCollectionOperand, true};
    // Invalid overlay operands or ordinates no grid holds refuse the query.
    // Rows the floating noder cannot node are retried with snap-rounding.
    case Call::kIntersection: return {"spatial:intersection", kRefusesRow, true};
    case Call::kDifference: return {"spatial:difference", kRefusesRow, true};
    case Call::kUnion: return {"spatial:union", kRefusesRow, true};
    case Call::kSymDifference: return {"spatial:sym_difference", kRefusesRow, true};
    // Exact arithmetic: division by zero, integer / bigint out of range, or
    // a numeric value past 154 digits (stage_exact_arithmetic.hpp).
    case Call::kModulo: return {"core:modulo", kAlways, true};
    case Call::kExactDivide: return {{}, kAlways, true};
    case Call::kExactAdd: return {{}, kAlways, true};
    case Call::kExactSubtract: return {{}, kAlways, true};
    // Exact or Float64 multiplication: integer / bigint out of range, a numeric
    // value past 154 digits, or Float64 overflow / underflow.
    case Call::kMultiply: return {"core:multiply", kAlways, true};
    // An integer or Decimal as NUMERIC text; an integer as a Decimal wide
    // enough for every value of its type.
    case Call::kToNumeric: return {"core:to_numeric", kNever, true};
    case Call::kToDecimal: return {"core:to_decimal", kNever, true};
    // Geometry measures and derived geometries (stage_geometry_functions.cpp).
    case Call::kCentroid: return {"spatial:centroid", kCollectionOperand, true};
    case Call::kEnvelope: return {"spatial:envelope", kCollectionOperand, true};
    case Call::kBoundary: return {"spatial:boundary", kRefusesRow, true};
    case Call::kUnaryUnion: return {"spatial:unary_union", kAlways, true};
    // A non-finite buffer distance raises SQLSTATE XX000 only for non-NULL, non-EMPTY
    // rows; unrepresentable offset curves refuse after snap-rounding retry.
    case Call::kBuffer: return {"spatial:buffer", kAlways, true};
    case Call::kCollectionExtract: return {"spatial:collection_extract", kNever, true};
    case Call::kSetSrid: return {"spatial:set_srid", kNever, true};
    case Call::kTransform: return {"spatial:transform", kAlways, true};
    case Call::kToGeography: return {"spatial:to_geography", kAlways, true};
    // An invalid parameter string raises SQLSTATE XX000 on a present row; a
    // present row the repair cannot read (not an XY Polygon or MultiPolygon)
    // refuses the query.
    case Call::kMakeValid: return {"spatial:make_valid", kAlways, true};
    case Call::kNPoints: return {"spatial:npoints", kCollectionOperand, true};
    case Call::kSrid: return {"spatial:srid", kNever, true};
    case Call::kAsBinary: return {"spatial:as_binary", kNever, true};
    case Call::kAsEwkb: return {"spatial:as_ewkb", kNever, true};
    case Call::kGeometryType: return {"spatial:geometry_type", kNever, true};
    case Call::kStGeometryType: return {"spatial:st_geometry_type", kNever, true};
    case Call::kAsText: return {"spatial:as_text", kNever, true};
    case Call::kAsEwkt: return {"spatial:as_ewkt", kNever, true};
    case Call::kXMin: return {"spatial:xmin", kCollectionOperand, true};
    case Call::kYMin: return {"spatial:ymin", kCollectionOperand, true};
    case Call::kXMax: return {"spatial:xmax", kCollectionOperand, true};
    case Call::kYMax: return {"spatial:ymax", kCollectionOperand, true};
    // dfloor never raises.
    case Call::kFloor: return {"core:floor", kNever, true};
    // A Float64 core:divide whose divisor is not proven nonzero, retagged by
    // the builder: division by zero, value out of range (float8div).
    case Call::kCheckedDivide: return {{}, kAlways, true};
    // timestamp out of range: a millisecond tick beyond the microsecond range
    // (stage_extract.cu); a microsecond Timestamp or a Date never raises.
    case Call::kExtract: return {"core:extract", kMillisecondOperand, true};
    case Call::kDatePart: return {"core:date_part", kMillisecondOperand, true};
    case Call::kGreatest: return {"core:greatest", kNever, true};
    case Call::kLeast: return {"core:least", kNever, true};
    // int4out / int8out never raise.
    case Call::kToText: return {"core:to_text", kNever, true};
    // textcat and replace_text never raise.
    case Call::kTextConcat: return {"core:text_concat", kNever, true};
    case Call::kReplace: return {"core:replace", kNever, true};
  }
  return {};
}

// The number of Call enumerators (they run from 0 without gaps).
inline constexpr std::size_t kCallCount = static_cast<std::size_t>(Call::kReplace) + 1;
static_assert(!call_contract(static_cast<Call>(kCallCount)).listed,
              "kCallCount must count from the last Call enumerator");
static_assert(
    [] {
      for (std::size_t i = 0; i < kCallCount; ++i) {
        if (!call_contract(static_cast<Call>(i)).listed) return false;
      }
      return true;
    }(),
    "every Call has a contract");

}

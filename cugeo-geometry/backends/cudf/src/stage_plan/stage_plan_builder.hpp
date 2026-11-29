// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns the StagePlanBuilder class shared by the stage_plan*.cpp translation
// units, plus the descriptor-decoding helpers they use: record and field
// value types, orderability, relation kinds and the scalar-call name table.
// It does not own the public StagePlan view (stage_plan.hpp) or any
// validation logic, which lives in stage_plan.cpp (build order and decode
// proofs), stage_plan_relations.cpp (operation indexing, relation graph,
// parameters and fields), stage_plan_expressions.cpp (expression building
// and per-relation expression checks) and stage_plan_regions.cpp (relation,
// requirement, output-kind and fused-region checks).

#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_call_contracts.hpp"

#include "api_boundary.hpp"
#include "stage_plan/stage_region_shape.hpp"
#include "date_trunc.hpp"
#include "geometry_literal_contract.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {

namespace {

inline bool bytes_equal(cugeo_geometry_cudf_bytes value, std::string_view expected) noexcept {
  return value.size == expected.size() &&
         (expected.empty() ||
          std::memcmp(value.data, expected.data(), expected.size()) == 0);
}

inline std::string_view text(cugeo_geometry_cudf_bytes value) noexcept {
  return value.size == 0
             ? std::string_view{}
             : std::string_view{reinterpret_cast<char const*>(value.data),
                                static_cast<std::size_t>(value.size)};
}

inline ValueType record_type(cugeo_geometry_cudf_semantic_record const& record) noexcept {
  return {static_cast<std::uint32_t>(record.arguments[1]),
          static_cast<std::int32_t>(static_cast<std::uint32_t>(record.arguments[5])),
          static_cast<std::int32_t>(static_cast<std::uint32_t>(record.arguments[6])),
          static_cast<std::uint32_t>(record.arguments[7]),
          static_cast<std::uint32_t>(record.arguments[7] >> 32u),
          record.arguments[2] != 0};
}

inline ValueType field_type(cugeo_geometry_cudf_program_field const& field) noexcept {
  return {field.logical_type, field.decimal_precision, field.decimal_scale,
          field.time_unit, field.timestamp_adjusted_to_utc, field.nullable != 0};
}

inline ValueType operation_type(cugeo_geometry_cudf_program_operation const& operation) noexcept {
  return {operation.logical_type, operation.decimal_precision,
          operation.decimal_scale, operation.time_unit,
          operation.timestamp_adjusted_to_utc, operation.nullable != 0};
}

inline bool orderable(ValueType const& type) noexcept {
  switch (type.logical) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN:
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE:
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
      return true;
    default:
      return false;
  }
}

// SORT/TOP_K keys additionally admit NUMERIC (AVG, numeric division), ordered
// by its printed value (stage_numeric_keys.hpp). Grouping keys and MIN/MAX
// arguments do not.
inline bool sort_orderable(ValueType const& type) noexcept {
  return orderable(type) || type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC;
}

inline bool ordering_key(ValueType const& type) noexcept {
  return sort_orderable(type) || type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
}

inline bool time_unit_supported(ValueType const& type) noexcept {
  return type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND ||
         type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
}

inline bool decimal_supported(ValueType const& type) noexcept {
  return type.precision >= 1 && type.precision <= 38 && type.scale >= 0 &&
         type.scale <= type.precision;
}

inline bool is_row_preserving(RelKind kind) noexcept {
  return kind == RelKind::kFilter || kind == RelKind::kSort ||
         kind == RelKind::kTopK || kind == RelKind::kLimit;
}

inline bool mints_fields(RelKind kind) noexcept {
  return kind == RelKind::kRead || kind == RelKind::kProject ||
         kind == RelKind::kAggregate || kind == RelKind::kScalarize;
}

inline std::optional<RelKind> relation_kind(std::uint32_t operation_kind) noexcept {
  switch (operation_kind) {
    case CUGEO_GEOMETRY_CUDF_OP_UNIT: return RelKind::kUnit;
    case CUGEO_GEOMETRY_CUDF_OP_READ: return RelKind::kRead;
    case CUGEO_GEOMETRY_CUDF_OP_FILTER: return RelKind::kFilter;
    case CUGEO_GEOMETRY_CUDF_OP_PROJECT: return RelKind::kProject;
    case CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN: return RelKind::kJoin;
    case CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN: return RelKind::kJoin;
    case CUGEO_GEOMETRY_CUDF_OP_AGGREGATE: return RelKind::kAggregate;
    case CUGEO_GEOMETRY_CUDF_OP_SORT: return RelKind::kSort;
    case CUGEO_GEOMETRY_CUDF_OP_TOP_K: return RelKind::kTopK;
    case CUGEO_GEOMETRY_CUDF_OP_LIMIT: return RelKind::kLimit;
    case CUGEO_GEOMETRY_CUDF_OP_SCALARIZE: return RelKind::kScalarize;
    case CUGEO_GEOMETRY_CUDF_OP_WINDOW: return RelKind::kWindow;
    case CUGEO_GEOMETRY_CUDF_OP_RESULT: return RelKind::kResult;
    default: return std::nullopt;
  }
}

inline bool is_expression_operation(std::uint32_t kind) noexcept {
  return kind == CUGEO_GEOMETRY_CUDF_OP_FIELD || kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL ||
         kind == CUGEO_GEOMETRY_CUDF_OP_PARAMETER || kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
}

inline std::optional<Call> call_of(cugeo_geometry_cudf_bytes name) noexcept {
  for (std::size_t index = 0; index < kCallCount; ++index) {
    auto const call = static_cast<Call>(index);
    auto const contract = call_contract(call);
    if (!contract.name.empty() && bytes_equal(name, contract.name)) return call;
  }
  return std::nullopt;
}

// The comparison family a detail string names.
inline std::optional<std::uint32_t> comparison_family(cugeo_geometry_cudf_bytes detail) noexcept {
  if (bytes_equal(detail, "boolean")) return CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
  if (bytes_equal(detail, "int32")) return CUGEO_GEOMETRY_CUDF_TYPE_INT32;
  if (bytes_equal(detail, "int64")) return CUGEO_GEOMETRY_CUDF_TYPE_INT64;
  if (bytes_equal(detail, "float64")) return CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
  if (bytes_equal(detail, "text_binary")) return CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
  if (bytes_equal(detail, "decimal")) return CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
  // Exact numeric: each operand is a Decimal or a NUMERIC (AVG) value.
  if (bytes_equal(detail, "numeric")) return CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC;
  if (bytes_equal(detail, "date")) return CUGEO_GEOMETRY_CUDF_TYPE_DATE;
  if (bytes_equal(detail, "timestamp")) return CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP;
  if (bytes_equal(detail, "duration")) return CUGEO_GEOMETRY_CUDF_TYPE_DURATION;
  return std::nullopt;
}

// The deepest expression nesting (longest call chain, leaves included) a
// stage program may carry. The builder and the evaluator recurse once per
// level, on the caller's thread (a Rust thread's stack may be 2 MiB); the SQL
// frontend's own limits (256 operators, nesting 64) stay far below it.
inline constexpr std::size_t kMaxExpressionDepth = 512;

// The most expression nodes, counted with multiplicity (a shared occurrence
// once per use), that the evaluator may visit for one stage program. Within
// a relation an occurrence may be shared, so an expression is a DAG, but the
// evaluator walks it as a tree: AND(e, e) nested k deep visits 2^k nodes.
// The bound is on the sum of the expanded trees of every root expression (a
// projection item, a condition, a key or an aggregate argument), each root
// evaluated once per frame; SQL's 256-operator limit stays far below it.
inline constexpr std::uint64_t kMaxExpandedExpressionNodes = std::uint64_t{1} << 16;

}

class StagePlanBuilder final {
 public:
  StagePlanBuilder(cugeo_geometry_cudf_program_desc const& descriptor, StagePlan& plan)
      : d_(descriptor), p_(plan) {}

  void build();

 private:
  [[noreturn]] void fail(std::size_t stage, std::size_t op,
                         std::string_view reason) const;
  [[noreturn]] void fail(std::string_view reason) const {
    fail(kNone, kNone, reason);
  }
  std::span<cugeo_geometry_cudf_semantic_record const> records(std::size_t op) const;
  std::span<cugeo_geometry_cudf_program_reference const> references(std::size_t op) const;
  std::pair<std::size_t, std::size_t> value_counts(std::size_t op) const;
  ValueType input_type(std::size_t op, std::size_t ordinal) const;
  ValueType output_type(std::size_t op, std::size_t ordinal) const;
  std::span<cugeo_geometry_cudf_semantic_record const> tail(std::size_t op) const;

  void index_operations();
  void check_expression_graph();
  void create_relations();
  void wire_relation(std::size_t relation);
  void check_stage_inputs(Stage const& stage);
  void relation_parameters(std::size_t relation);
  // Each relation's row_error_limit (contracts/limit.md): from each LIMIT
  // with a count above 0 whose input is not in a Sort's or TopK's key
  // order, down through the relations whose every row reaches only that
  // LIMIT and whose rows a dropped input row can only remove.
  void row_error_scopes();
  void relation_fields(std::size_t relation);
  void relation_expressions(std::size_t relation);
  // A Window's keys and functions (stage_plan_windows.cpp).
  void window_expressions(std::size_t relation);
  void check_relation(std::size_t relation);
  std::size_t expression(std::uint64_t occurrence, std::size_t relation,
                         std::size_t stage, std::size_t depth);
  std::size_t build_expression(std::size_t op, std::size_t relation,
                               std::size_t stage, std::size_t depth);
  void check_call(Expr& expression, std::size_t stage);
  // Float64 + - * / NULLIF CASE: the overload and the divisor structure.
  void check_arithmetic(Expr const& expression, std::size_t stage);
  // A valid Float64 literal whose value is (or is not) zero.
  [[nodiscard]] bool float64_literal(std::size_t expression, bool zero) const;
  void check_requirements(std::size_t stage);
  void check_output_kind(Stage const& stage);
  void check_regions(Stage const& stage);
  void spatial_join_region(Stage const& stage);
  void knn_join_region(Stage const& stage);
  // The KnnJoinRegion of the KNN join relation `join`.
  KnnJoinRegion knn_join_shape(Stage const& stage, std::size_t join) const;
  // Refuses (CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT) a VALUE demand term whose consumer
  // call neither re-reads its producer's operands (in order, or exchanged
  // for a call with symmetric geometry operands) nor reads its output.
  void check_value_terms() const;
  // Every expression built for operation `op`: (evaluation relation, index).
  std::span<std::pair<std::size_t, std::size_t> const> builds_of(std::size_t op) const;
  // Whether expression `a` computes the value `b` does: a field followed
  // back through row-preserving relations, joins, PROJECT items and
  // AGGREGATE keys to `b`, or to `b`'s field; equal calls of such operands;
  // equal literals.
  bool reads_value(std::size_t a, std::size_t b) const;
  // Steps field `ordinal` of `relation` to the input field it passes on
  // unchanged: through a row-preserving relation, a WINDOW's input fields,
  // or a join to its left or right input. False for any other relation.
  bool field_input(std::size_t& relation, std::size_t& ordinal) const;
  // Sets Expr::knn_join of each ST_Distance that reads a KNN join's pair
  // distance.
  void bind_knn_distances();
  // Sets Relation::distance_conjunct of each FILTER and Expr::dwithin_filter
  // of each later ST_Distance a VALUE term binds to one of its top-level
  // ST_DWithin conjuncts.
  void bind_dwithin_distances();
  // Whether expressions `a` and `b` compute the same value over the same
  // relation: equal fields, or equal calls of equal operands.
  bool same_operand(std::size_t a, std::size_t b) const;
  bool point_operand(std::size_t expression) const;
  // Point-pair metric sharing and the keyed self-pairs fact of a
  // SPATIAL_JOIN (stage_plan_pairs.cpp). Expr::point_pair_metric of every
  // Project's Length(MakeLine) and per-row Distance calls; reads
  // Expr::knn_join.
  void share_point_pair_metrics();
  void keyed_self_pairs(SpatialJoinRegion& region) const;
  // Per-row geometry functions, floor, extract and date_part
  // (stage_plan_functions.cpp).
  void check_function_call(Expr& value, std::size_t stage);
  // Classifies each ST_Collect's bounds, hull and planar demands through
  // forwarding relations and expression consumers.
  void classify_collected_reads();
  // A join producing PAIRS.
  bool pair_join(Relation const& relation) const {
    auto const implementation = p_.stages_[relation.stage].implementation;
    return implementation == CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN || implementation == CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN ||
           implementation == CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN;
  }
  // The KNN join of a KNN_JOIN stage.
  bool knn_join(Relation const& relation) const {
    return relation.kind == RelKind::kJoin &&
           p_.stages_[relation.stage].implementation == CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN;
  }
  // A Project or Aggregate that a later non-row-preserving relation of its
  // stage consumes, or an Aggregate that is not its stage's last relation:
  // no stage boundary lists its outputs, so its references name them (an
  // Aggregate's key reference k's auxiliary and each aggregate reference id,
  // a Project's item reference i's auxiliary).
  bool names_outputs(std::size_t index) const {
    auto const& relation = p_.relations_[index];
    auto const& stage = p_.stages_[relation.stage];
    if (relation.kind == RelKind::kAggregate) return index != stage.output();
    if (relation.kind != RelKind::kProject) return false;
    for (auto r = index + 1; r <= stage.output(); ++r) {
      if (!is_row_preserving(p_.relations_[r].kind)) return true;
    }
    return false;
  }
  // Whether `relation`'s rows arrive in an order fixed by the plan and the
  // data alone (never by scheduling, chunking or paging):
  // - a Read's rows (source order; streamed chunks in stream order);
  // - a Filter's or Project's input order (row-local);
  // - a generic SORT's or TOP_K's rows (sorted by their keys, ties by input
  //   row identity) and a LIMIT's prefix, when their input has one;
  // - a CONSTANT_JOIN's row-side order (the other side has at most one row);
  // - a fixed-k KNN_JOIN's pairs (query frame row, then distance, then target
  //   geometry row) when both of its inputs have one.
  // EQUI_JOIN and SPATIAL_JOIN pairs, a fused region's output, aggregates,
  // and every other producer have none.
  bool defined_input_order(std::size_t relation) const {
    while (relation != kNone) {
      auto const& value = p_.relations_[relation];
      auto const implementation = p_.stages_[value.stage].implementation;
      switch (value.kind) {
        case RelKind::kFilter:
        case RelKind::kProject:
          relation = value.input;
          continue;
        case RelKind::kSort:
        case RelKind::kTopK:
        case RelKind::kLimit:
          if (implementation != CUGEO_GEOMETRY_CUDF_IMPL_SORT && implementation != CUGEO_GEOMETRY_CUDF_IMPL_TOP_K &&
              implementation != CUGEO_GEOMETRY_CUDF_IMPL_LIMIT) {
            return false;
          }
          relation = value.input;
          continue;
        case RelKind::kUnit:
        case RelKind::kRead:
          return true;
        case RelKind::kJoin:
          if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN) {
            relation = value.right_constant ? value.input : value.right;
            continue;
          }
          return knn_join(value) && !value.all_minimum && defined_input_order(value.right) &&
                 defined_input_order(value.input);
        default:
          return false;
      }
    }
    return false;
  }
  void decode_proofs();
  void null_tested_decodes();
  // Each Read's row_error_winners (contracts/limit.md): a Read whose
  // decoded fields only one PROJECT's deferred items decode, once the
  // decode proofs are known.
  void deferred_rejections();
  void field_liveness();
  // Whether two Read fields map one source field of one program input.
  [[nodiscard]] bool same_source_field(std::size_t read_x, std::size_t ordinal_x,
                                       std::size_t read_y, std::size_t ordinal_y) const;

  cugeo_geometry_cudf_program_desc const& d_;
  StagePlan& p_;
  std::unordered_map<std::uint64_t, std::size_t> occurrence_producer_;
  std::unordered_map<std::uint64_t, std::size_t> relation_producer_;
  std::vector<std::size_t> relation_of_op_;
  // op index -> (evaluation relation, or ~relation inside a LEFT join's ON;
  // expression index) of every build. A constant expression consumed over
  // several relations (a constant join's broadcast field in a fused region)
  // is built once per relation, so every FIELD resolves its ordinal by id in
  // the relation it is evaluated over.
  std::unordered_map<std::size_t, std::vector<std::pair<std::size_t, std::size_t>>>
      expression_of_op_;
  std::vector<bool> visited_;
  // The LEFT join relation whose ON condition is being resolved: its right
  // field references carry the input (pre-extension) types (binder).
  std::size_t on_left_join_{kNone};
  // LEFT pair join relation -> whether each right field is row-invariant
  // over the join's pairs, before null extension: the constness its ON
  // condition reads.
  std::unordered_map<std::size_t, std::vector<bool>> left_join_pair_constant_;
  // op index -> expanded tree size of its expression, saturated at
  // kMaxExpandedExpressionNodes + 1 (check_expression_graph()), and the
  // running sum over every root build.
  std::vector<std::uint64_t> expanded_;
  std::uint64_t expanded_total_{0};
  std::size_t current_stage_{kNone};
};

}

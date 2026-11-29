// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Test-only builder for stage programs.
//
// The descriptors it lays out satisfy, by construction:
//   - native PV (validate_program_records): the stage partition rule (each
//     stage owns a contiguous nonempty op run; a stage's semantic records are
//     its boundary's records then each owned op's records in run order;
//     stage_id == output_boundary_id == index; the RESULT stage is last and owns exactly the
//     single Result op) plus every per-op record shape;
//   - the stage validator (stage::StagePlan): each stage boundary is the
//     output list of the stage's last relational op, stage inputs are exactly
//     the stages whose outputs the stage's relational ops consume, and every
//     occurrence's value records echo its producer's output value contract;
//   - ProgramExecutionSchema and ProgramBindingSchema.
//
// The builder does not second-guess the caller: it emits what is asked, so
// negative tests can build programs a validator must reject. Expressions are
// appended to the CURRENT stage (contract §1: an expression lives in its
// consumer's stage), so open the consumer's stage before building its
// expressions. read() and result() open their own READ / RESULT stage.
//
// Adjustments to the requested API (documented here, not hidden):
//   - Type carries canonical planar XY family, emptiness and CRS facts for
//     its exact type digest and semantic value records. Source sidecars may
//     be empty; nonempty literals set may_be_empty = false.
//   - FieldSpec has an optional `source_id` (0 = same as `id`) so a Read can
//     rename a source column (P9).
//   - field_in(relation, id) looks the type up in a relation's output list.
//   - No dedicated NULL geometry literal helper: literal(geometry(mask, true),
//     false, 0) emits one (PV's structural checks and StagePlan admit it; the
//     routed-only validate_geometry_scalar_inputs would reject it as a spatial
//     operand, and it is untested here).

#include "geometry_literal_contract.hpp"
#include "logical_type_contract.hpp"
#include "program_fixtures.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::test::stage_builder {


struct Type {
  std::uint32_t logical{};
  std::int32_t precision{};
  std::int32_t scale{};
  std::uint32_t unit{CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE};
  std::uint32_t adjusted{CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE};
  bool nullable{};
  // GEOMETRY only: CUGEO_GEOMETRY_CUDF_FAMILY_* mask and the may-be-empty flag.
  std::uint32_t families{};
  bool may_be_empty{true};
  std::int32_t srid{};
  bool unknown_crs{};
};

inline Type boolean(bool nullable) { return {CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, 0, 0, 0, 0, nullable}; }
inline Type int32(bool nullable) { return {CUGEO_GEOMETRY_CUDF_TYPE_INT32, 0, 0, 0, 0, nullable}; }
inline Type int64(bool nullable) { return {CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, 0, 0, 0, nullable}; }
inline Type float64(bool nullable) { return {CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, 0, 0, 0, 0, nullable}; }
inline Type text(bool nullable) { return {CUGEO_GEOMETRY_CUDF_TYPE_TEXT, 0, 0, 0, 0, nullable}; }
inline Type numeric(bool nullable) { return {CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC, 0, 0, 0, 0, nullable}; }
inline Type binary(bool nullable) { return {CUGEO_GEOMETRY_CUDF_TYPE_BINARY, 0, 0, 0, 0, nullable}; }
inline Type decimal(std::int32_t precision, std::int32_t scale, bool nullable) {
  return {CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, precision, scale, 0, 0, nullable};
}
inline Type timestamp_ms(bool nullable) {
  return {CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND,
          CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE, nullable};
}
inline Type timestamp_us(bool nullable) {
  return {CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
          CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE, nullable};
}
inline Type duration_us(bool nullable) {
  return {CUGEO_GEOMETRY_CUDF_TYPE_DURATION, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
          CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE, nullable};
}
inline Type duration_ms(bool nullable) {
  return {CUGEO_GEOMETRY_CUDF_TYPE_DURATION, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND,
          CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE, nullable};
}
// Planar XY geometry of the given CUGEO_GEOMETRY_CUDF_FAMILY_* mask and uniform SRID.
inline Type geometry(std::uint32_t family_mask, bool nullable, bool may_be_empty = true,
                     std::int32_t srid = 0) {
  Type type{CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, 0, 0, 0, 0, nullable};
  type.families = family_mask;
  type.may_be_empty = may_be_empty;
  type.srid = srid;
  return type;
}

inline constexpr std::uint32_t kPointFamily = CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
inline constexpr std::uint32_t kRegionFamilies =
    CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;

inline bool same_value(Type const& a, Type const& b) noexcept {
  return a.logical == b.logical && a.precision == b.precision && a.scale == b.scale &&
         a.unit == b.unit && a.adjusted == b.adjusted && a.nullable == b.nullable &&
         (a.logical != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY ||
          (a.families == b.families && a.may_be_empty == b.may_be_empty &&
           a.srid == b.srid && a.unknown_crs == b.unknown_crs));
}

// Exact canonical type digest (throws std::logic_error for an unsupported type).
inline cugeo_geometry_cudf_digest256 type_digest(Type const& type) {
  std::optional<cugeo_geometry_cudf_digest256> digest;
  if (type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) {
    digest = cugeo::geometry::cudf::detail::canonical_geometry_type_digest(
        type.families, 1u, type.may_be_empty, type.nullable, type.srid, type.unknown_crs);
  } else {
    digest = cugeo::geometry::cudf::detail::canonical_value_type_digest(
        type.logical, type.precision, type.scale, type.unit, type.adjusted,
        type.nullable ? 1u : 0u);
  }
  if (!digest.has_value()) throw std::logic_error("stage_builder: no canonical type digest");
  return *digest;
}

// The default physical contract target's columnar layout for a value type.
inline std::uint32_t layout_of(Type const& type) noexcept {
  switch (type.logical) {
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
    case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC: return CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
    case CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY:
    case CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY: return CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
    case CUGEO_GEOMETRY_CUDF_TYPE_BINARY:
    case CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE: return CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL;
    default: return CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
  }
}

inline std::uint64_t float_bits(double value) noexcept {
  return std::bit_cast<std::uint64_t>(value);
}
inline std::uint64_t signed_bits(std::int64_t value) noexcept {
  return static_cast<std::uint64_t>(value);
}


struct FieldSpec {
  std::uint32_t id{};
  std::string name;
  Type type{};
  // Read only: the source column id (0 = same as `id`).
  std::uint32_t source_id{};
  std::uint32_t layout{};
  std::uint32_t geometry_type{};
  std::int32_t srid{};
  cugeo_geometry_cudf_srid_source srid_source{CUGEO_GEOMETRY_CUDF_SRID_DECLARED};
  // Read only: the planned decode (READ_FIELD geometry_family_mask).
  std::uint32_t decode_family{};
};

struct KeySpec {
  std::uint64_t occurrence{};
  bool descending{};
  bool nulls_first{};
};

// AVG_ORDERED: AVG(Float64) under the ORDERED Float8 contract. COLLECT:
// ST_Collect of a geometry.
enum class AggKind : std::uint8_t { COUNT_ROWS, COUNT_VALID, SUM, AVG, MIN, MAX, AVG_ORDERED,
                                    COLLECT, UNION };

struct AggSpec {
  AggKind kind{};
  std::uint64_t argument_occurrence{};  // unused for COUNT_ROWS
  Type result{};
};

// One WINDOW function: CUGEO_GEOMETRY_CUDF_WINDOW_* `kind` over its arguments (their
// occurrences over the window's input), the field it adds, its frame
// (default: RANGE UNBOUNDED PRECEDING .. CURRENT ROW, PostgreSQL's) and the
// LAG/LEAD offset. A RANGE frame with offsets sets `range` to its
// CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_* type; a NUMERIC offset is "<coefficient>e<exponent>"
// text (the word offset unused) and an INTERVAL offset "<months> <days>"
// text beside its microseconds word.
struct WindowFrameSpec {
  std::uint32_t unit{CUGEO_GEOMETRY_CUDF_FRAME_RANGE};
  std::uint32_t start{CUGEO_GEOMETRY_CUDF_FRAME_UNBOUNDED_PRECEDING};
  std::uint64_t start_offset{};
  std::uint32_t end{CUGEO_GEOMETRY_CUDF_FRAME_CURRENT_ROW};
  std::uint64_t end_offset{};
  std::uint32_t range{};
  std::string start_text;
  std::string end_text;
};

struct WindowFnSpec {
  std::uint32_t kind{};
  std::vector<std::uint64_t> arguments;
  FieldSpec output;
  WindowFrameSpec frame{};
  std::uint64_t offset{};
};


class StageProgramBuilder {
 public:
  StageProgramBuilder() = default;
  StageProgramBuilder(StageProgramBuilder const&) = delete;
  StageProgramBuilder& operator=(StageProgramBuilder const&) = delete;
  StageProgramBuilder(StageProgramBuilder&&) = delete;
  StageProgramBuilder& operator=(StageProgramBuilder&&) = delete;

  void set_backend_digest(cugeo_geometry_cudf_digest256 digest) noexcept { backend_ = digest; }
  // RESULT contract texts (multiplicity, ordering); any nonempty text.
  void set_result_texts(std::string multiplicity, std::string ordering) {
    result_multiplicity_ = std::move(multiplicity);
    result_ordering_ = std::move(ordering);
  }

  // Opens a new stage. Returns its index.
  std::size_t begin_stage(std::uint64_t implementation, std::uint64_t output_kind) {
    require_open();
    stages_.push_back({implementation, output_kind, {}, 0});
    return stages_.size() - 1;
  }
  // Marks the open stage CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED: its consumers read its
  // whole output, collected first when it would page or stream.
  void materialize() {
    require_open();
    if (stages_.empty()) throw std::logic_error("stage_builder: no open stage");
    stages_.back().flags |= CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED;
  }
  [[nodiscard]] std::size_t current_stage() const {
    if (stages_.empty()) throw std::logic_error("stage_builder: no open stage");
    return stages_.size() - 1;
  }
  [[nodiscard]] std::size_t stage_count() const noexcept { return stages_.size(); }
  // The CUGEO_GEOMETRY_CUDF_IMPL_* of each stage, in order.
  [[nodiscard]] std::vector<std::uint64_t> stage_implementations() const {
    std::vector<std::uint64_t> implementations;
    for (auto const& stage : stages_) implementations.push_back(stage.implementation);
    return implementations;
  }
  // A consumer demand term on the stage owning operation `producer`, naming
  // operation `consumer`; each is a relation id or an occurrence id. finish()
  // records each stage's terms in declaration order.
  void demand(cugeo_geometry_cudf_demand_kind kind, std::uint64_t producer, std::uint64_t consumer) {
    require_open();
    demands_.push_back({kind, producer, consumer});
  }
  // The CUGEO_GEOMETRY_CUDF_OP_* of the operation producing relation `id`, and its first
  // input relation.
  [[nodiscard]] std::uint32_t relation_kind(std::uint64_t id) const {
    return producer_of(id).op.operation_kind;
  }
  [[nodiscard]] std::uint64_t relation_input(std::uint64_t id) const {
    return producer_of(id).op.input0;
  }
  // The input ids the program's Reads name.
  [[nodiscard]] std::set<std::string> const& read_inputs() const noexcept {
    return read_inputs_;
  }

  std::uint64_t unit() {
    begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_UNIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const id = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_UNIT, true);
    op.op.subject_id = id;
    op.records.push_back(capability(CUGEO_GEOMETRY_CUDF_OP_UNIT, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
                                    CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_UNIT,
                                    CUGEO_GEOMETRY_CUDF_NULL_NOT_APPLICABLE, 0, 0));
    return add_relation(std::move(op), id, {}, {record(CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY, CUGEO_GEOMETRY_CUDF_ROW_UNIT)},
                        CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED);
  }

  // Opens its own READ stage (contract §6: one Read per READ stage).
  std::uint64_t read(std::string input_id, std::string row_domain,
                     std::vector<FieldSpec> fields) {
    begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_READ, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    read_inputs_.insert(input_id);
    auto const id = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_READ, true);
    op.op.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
    op.op.semantic_name = intern(input_id);
    op.op.subject_id = id;
    auto const input = intern(input_id);
    auto const domain = intern(row_domain);
    op.records.push_back(capability(CUGEO_GEOMETRY_CUDF_OP_READ, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
                                    CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE,
                                    CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 0, fields.size()));
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, i, fields[i].type));
    }
    auto header = record(CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING, 1);
    header.arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    header.arguments[1] = fields.size();
    store_digest_words(header.arguments + 2,
                       read_source_contract_digest(CUGEO_GEOMETRY_CUDF_SHAPE_RELATION, input, domain));
    header.text0 = input;
    header.text1 = domain;
    op.records.push_back(header);
    for (std::size_t i = 0; i < fields.size(); ++i) {
      auto mapping = record(CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD, 1);
      mapping.arguments[0] = i;
      mapping.arguments[1] = fields[i].source_id != 0 ? fields[i].source_id : fields[i].id;
      mapping.arguments[2] = fields[i].id;
      store_digest_words(mapping.arguments + 3, type_digest(fields[i].type));
      mapping.geometry_family_mask = fields[i].decode_family;
      op.records.push_back(mapping);
    }
    auto row = record(CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY, CUGEO_GEOMETRY_CUDF_ROW_SOURCE);
    row.arguments[0] = id;
    row.text0 = input;
    row.text1 = domain;
    return add_relation(std::move(op), id, std::move(fields), {row},
                        CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED);
  }

  std::uint64_t filter(std::uint64_t input, std::uint64_t condition_occurrence) {
    auto const& source = relation(input);
    auto fields = source.fields;
    auto const id = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_FILTER, true);
    op.op.subject_id = id;
    op.op.input0 = input;
    op.op.input1 = condition_occurrence;
    op.records.push_back(capability(CUGEO_GEOMETRY_CUDF_OP_FILTER, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
                                    CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
                                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
                                    CUGEO_GEOMETRY_CUDF_NULL_FILTER_KEEPS_TRUE, fields.size() + 1,
                                    fields.size()));
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, i, fields[i].type));
    }
    op.records.push_back(
        value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, fields.size(), occurrence_type(condition_occurrence)));
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, i, fields[i].type));
    }
    return add_relation(std::move(op), id, std::move(fields), {preserve(input)},
                        CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT);
  }

  // `named_outputs`: item reference i carries output i's field id in its
  // auxiliary, as a Project that a later non-row-preserving operation of its
  // stage consumes needs.
  std::uint64_t project(std::uint64_t input, std::vector<std::uint64_t> items,
                        std::vector<FieldSpec> outputs, bool named_outputs = false) {
    (void)relation(input);
    auto const id = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_PROJECT, true);
    op.op.subject_id = id;
    op.op.input0 = input;
    op.op.input1 = items.size();
    op.records.push_back(capability(CUGEO_GEOMETRY_CUDF_OP_PROJECT, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
                                    CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
                                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
                                    CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, items.size(),
                                    outputs.size()));
    for (std::size_t i = 0; i < items.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, i, occurrence_type(items[i])));
      op.refs.push_back(
          reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, items[i], named_outputs ? outputs.at(i).id : 0));
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, i, outputs[i].type));
    }
    return add_relation(std::move(op), id, std::move(outputs), {preserve(input)},
                        CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT);
  }

  // INNER join with condition TRUE; the builder emits the TRUE literal itself
  // (in the join's stage). Output list: left ++ right.
  std::uint64_t constant_join(std::uint64_t left, std::uint64_t right) {
    auto fields = relation(left).fields;
    auto const& right_fields = relation(right).fields;
    fields.insert(fields.end(), right_fields.begin(), right_fields.end());
    auto const condition = literal(boolean(false), true, 1);
    auto const id = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN, true);
    op.op.subject_id = id;
    op.op.input0 = left;
    op.op.input1 = right;
    op.op.input2 = condition;
    auto cap = capability(CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN, CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS,
                          CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_JOIN,
                          CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED, fields.size() + 1, fields.size());
    cap.arguments[3] = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE;
    op.records.push_back(cap);
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, i, fields[i].type));
    }
    op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, fields.size(), boolean(false)));
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, i, fields[i].type));
    }
    auto join = record(CUGEO_GEOMETRY_CUDF_RECORD_RELATIONAL_JOIN, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    join.arguments[0] = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE;
    op.records.push_back(join);
    auto row = record(CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY, CUGEO_GEOMETRY_CUDF_ROW_JOIN);
    row.arguments[0] = left;
    row.arguments[1] = right;
    return add_relation(std::move(op), id, std::move(fields), {row},
                        CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED);
  }

  // A RelationalJoin over `condition` (an occurrence built in the join's
  // stage, e.g. a SPATIAL_JOIN predicate) of kind `join_kind` (CUGEO_GEOMETRY_CUDF_JOIN_*).
  // Output list: left ++ right; a LEFT join's right fields are nullable
  // (null-extended); a SEMI or ANTI join outputs the left fields only (the
  // condition still reads both sides).
  std::uint64_t join(std::uint64_t left, std::uint64_t right, std::uint64_t condition,
                     std::uint64_t join_kind = CUGEO_GEOMETRY_CUDF_JOIN_INNER) {
    auto inputs = relation(left).fields;
    auto const& right_fields = relation(right).fields;
    inputs.insert(inputs.end(), right_fields.begin(), right_fields.end());
    auto fields = join_kind == CUGEO_GEOMETRY_CUDF_JOIN_SEMI || join_kind == CUGEO_GEOMETRY_CUDF_JOIN_ANTI
                      ? relation(left).fields
                      : inputs;
    std::uint64_t extension = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE;
    if (join_kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT) {
      extension = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_RIGHT;
      for (auto i = relation(left).fields.size(); i < fields.size(); ++i) {
        fields[i].type.nullable = true;
      }
    }
    auto const id = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN, true);
    op.op.subject_id = id;
    op.op.input0 = left;
    op.op.input1 = right;
    op.op.input2 = condition;
    auto cap = capability(CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN, CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS,
                          CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_JOIN,
                          CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED, inputs.size() + 1, fields.size());
    cap.arguments[3] = extension;
    op.records.push_back(cap);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, i, inputs[i].type));
    }
    op.records.push_back(
        value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, inputs.size(), occurrence_type(condition)));
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, i, fields[i].type));
    }
    auto join_record = record(CUGEO_GEOMETRY_CUDF_RECORD_RELATIONAL_JOIN, join_kind);
    join_record.arguments[0] = extension;
    op.records.push_back(join_record);
    auto row = record(CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY, CUGEO_GEOMETRY_CUDF_ROW_JOIN);
    row.arguments[0] = left;
    row.arguments[1] = right;
    return add_relation(std::move(op), id, std::move(fields), {row},
                        CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED);
  }

  // Planar KnnJoin pairs each left query with right targets. Fixed-k selects
  // the k nearest targets. All-minimum requires k=0 and selects every
  // target tied at the minimum distance. The null contract is `nulls`
  // (CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY or CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST).
  // Output columns are the left columns followed by the right columns.
  std::uint64_t knn_join(std::uint64_t left, std::uint64_t right, std::uint64_t query,
                         std::uint64_t target, std::uint64_t k,
                         std::uint32_t nulls = CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY,
                         cugeo_geometry_cudf_knn_selection selection = CUGEO_GEOMETRY_CUDF_KNN_FIXED_K,
                         std::optional<double> cutoff = std::nullopt) {
    auto fields = relation(left).fields;
    auto const& right_fields = relation(right).fields;
    fields.insert(fields.end(), right_fields.begin(), right_fields.end());
    auto const id = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN, true);
    op.op.subject_id = id;
    op.op.input0 = left;
    op.op.input1 = right;
    auto cap = capability(CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN, CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS,
                          CUGEO_GEOMETRY_CUDF_ORDER_CANONICAL_PAIRS, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_JOIN,
                          nulls, fields.size() + 2, fields.size());
    cap.arguments[3] = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE;
    op.records.push_back(cap);
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, i, fields[i].type));
    }
    op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, fields.size(), occurrence_type(query)));
    op.records.push_back(
        value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, fields.size() + 1, occurrence_type(target)));
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, i, fields[i].type));
    }
    auto knn = record(CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN, CUGEO_GEOMETRY_CUDF_KNN_DISTANCE_PLANAR);
    knn.arguments[0] = k;
    knn.arguments[1] = CUGEO_GEOMETRY_CUDF_JOIN_INNER;
    knn.arguments[2] = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE;
    knn.arguments[3] = 1;
    knn.arguments[4] = 1;
    knn.arguments[5] = selection;
    knn.arguments[6] = cutoff.has_value();
    if (cutoff) knn.arguments[7] = std::bit_cast<std::uint64_t>(*cutoff);
    op.records.push_back(knn);
    op.refs.push_back(reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, query, 0));
    op.refs.push_back(reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, target, 0));
    auto row = record(CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY, CUGEO_GEOMETRY_CUDF_ROW_JOIN);
    row.arguments[0] = left;
    row.arguments[1] = right;
    return add_relation(std::move(op), id, std::move(fields), {row},
                        CUGEO_GEOMETRY_CUDF_ORDER_CANONICAL_PAIRS);
  }

  std::uint64_t scalarize(std::uint64_t input, FieldSpec output) {
    auto const input_fields = relation(input).fields;
    auto const id = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_SCALARIZE, true);
    op.op.subject_id = id;
    op.op.input0 = input;
    op.records.push_back(capability(CUGEO_GEOMETRY_CUDF_OP_SCALARIZE, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
                                    CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SCALARIZE,
                                    CUGEO_GEOMETRY_CUDF_NULL_SCALARIZE_EMPTY_TO_NULL,
                                    input_fields.size(), 1));
    for (std::size_t i = 0; i < input_fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, i, input_fields[i].type));
    }
    op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, output.type));
    auto row = record(CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY, CUGEO_GEOMETRY_CUDF_ROW_SCALARIZE);
    row.arguments[0] = input;
    return add_relation(std::move(op), id, {std::move(output)}, {row},
                        CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED);
  }

  // `outputs` lists the key fields then one field per aggregate.
  // `named_outputs`: the references carry the output field ids (key k's in
  // its reference's auxiliary, each aggregate's as its reference id), as an
  // Aggregate that is not its stage's last relational op needs.
  std::uint64_t aggregate(std::uint64_t input, std::vector<std::uint64_t> keys,
                          std::vector<AggSpec> aggregates,
                          std::vector<FieldSpec> outputs, bool named_outputs = false) {
    (void)relation(input);
    auto const id = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_AGGREGATE, true);
    op.op.subject_id = id;
    op.op.input0 = input;
    op.op.input1 = keys.size();
    op.op.input2 = aggregates.size();
    std::vector<Type> inputs;
    for (std::size_t k = 0; k < keys.size(); ++k) {
      op.refs.push_back(
          reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, keys[k], named_outputs ? outputs.at(k).id : 0));
      inputs.push_back(occurrence_type(keys[k]));
    }
    std::vector<cugeo_geometry_cudf_semantic_record> tail;
    for (std::size_t i = 0; i < aggregates.size(); ++i) {
      auto const& aggregate = aggregates[i];
      std::uint64_t auxiliary{};
      switch (aggregate.kind) {
        case AggKind::COUNT_ROWS: auxiliary = CUGEO_GEOMETRY_CUDF_COUNT_ROWS; break;
        case AggKind::COUNT_VALID: auxiliary = CUGEO_GEOMETRY_CUDF_COUNT_VALID; break;
        case AggKind::SUM: auxiliary = CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM; break;
        case AggKind::AVG:
        case AggKind::AVG_ORDERED: auxiliary = CUGEO_GEOMETRY_CUDF_AGGREGATE_AVERAGE; break;
        case AggKind::MIN: auxiliary = CUGEO_GEOMETRY_CUDF_AGGREGATE_MIN; break;
        case AggKind::MAX: auxiliary = CUGEO_GEOMETRY_CUDF_AGGREGATE_MAX; break;
        case AggKind::COLLECT: auxiliary = CUGEO_GEOMETRY_CUDF_AGGREGATE_COLLECT_GEOMETRY; break;
        case AggKind::UNION: auxiliary = CUGEO_GEOMETRY_CUDF_AGGREGATE_UNION_GEOMETRY; break;
      }
      op.refs.push_back(reference(CUGEO_GEOMETRY_CUDF_REF_AGGREGATE,
                                  named_outputs ? outputs.at(keys.size() + i).id : next_id(),
                                  auxiliary));
      Type argument{};
      if (aggregate.kind != AggKind::COUNT_ROWS) {
        op.refs.push_back(reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, aggregate.argument_occurrence, 0));
        argument = occurrence_type(aggregate.argument_occurrence);
        inputs.push_back(argument);
      }
      tail.push_back(aggregate_record(i, aggregate, argument));
    }
    op.records.push_back(capability(CUGEO_GEOMETRY_CUDF_OP_AGGREGATE, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
                                    CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_GROUP,
                                    CUGEO_GEOMETRY_CUDF_NULL_GROUPS_TOGETHER, inputs.size(),
                                    outputs.size()));
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, i, inputs[i]));
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, i, outputs[i].type));
    }
    op.records.insert(op.records.end(), tail.begin(), tail.end());
    std::vector<cugeo_geometry_cudf_semantic_record> row_records;
    auto row = record(CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY, CUGEO_GEOMETRY_CUDF_ROW_GROUP);
    row.arguments[0] = input;
    row.arguments[1] = keys.size();
    row_records.push_back(row);
    for (std::size_t k = 0; k < keys.size(); ++k) {
      auto key = record(CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY_KEY, 1);
      key.arguments[0] = k;
      key.arguments[1] = keys[k];
      row_records.push_back(key);
    }
    return add_relation(std::move(op), id, std::move(outputs), std::move(row_records),
                        CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED);
  }

  // WINDOW over `input`: its fields, then one field per function.
  std::uint64_t window(std::uint64_t input, std::vector<std::uint64_t> partition,
                       std::vector<KeySpec> order, std::vector<WindowFnSpec> functions) {
    auto fields = relation(input).fields;
    auto const id = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_WINDOW, true);
    op.op.subject_id = id;
    op.op.input0 = input;
    op.op.input1 = partition.size();
    op.op.input2 = order.size();
    std::vector<Type> inputs;
    for (auto const& field : fields) inputs.push_back(field.type);
    for (auto const key : partition) {
      op.refs.push_back(reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, key, 0));
      inputs.push_back(occurrence_type(key));
    }
    for (auto const& key : order) {
      auto const direction = key.descending ? CUGEO_GEOMETRY_CUDF_SORT_DESCENDING : CUGEO_GEOMETRY_CUDF_SORT_ASCENDING;
      auto const nulls = key.nulls_first ? CUGEO_GEOMETRY_CUDF_NULLS_FIRST : CUGEO_GEOMETRY_CUDF_NULLS_LAST;
      op.refs.push_back(reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, key.occurrence,
                                  (std::uint64_t{static_cast<std::uint32_t>(direction)} << 32u) |
                                      static_cast<std::uint32_t>(nulls)));
      inputs.push_back(occurrence_type(key.occurrence));
    }
    std::vector<cugeo_geometry_cudf_semantic_record> tail;
    for (std::size_t i = 0; i < functions.size(); ++i) {
      auto const& function = functions[i];
      op.refs.push_back(reference(CUGEO_GEOMETRY_CUDF_REF_WINDOW, function.output.id,
                                  (std::uint64_t{function.arguments.size()} << 32u) |
                                      function.kind));
      for (auto const argument : function.arguments) {
        op.refs.push_back(reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, argument, 0));
        inputs.push_back(occurrence_type(argument));
      }
      auto window_record = record(CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION, function.kind);
      window_record.arguments[0] = i;
      window_record.arguments[1] =
          (std::uint64_t{function.frame.range} << 32u) | function.frame.unit;
      window_record.text0 = intern(function.frame.start_text);
      window_record.text1 = intern(function.frame.end_text);
      window_record.arguments[2] = function.frame.start;
      window_record.arguments[3] = function.frame.start_offset;
      window_record.arguments[4] = function.frame.end;
      window_record.arguments[5] = function.frame.end_offset;
      window_record.arguments[6] = function.offset;
      window_record.arguments[7] = function.arguments.size();
      tail.push_back(window_record);
      fields.push_back(function.output);
    }
    op.records.push_back(capability(CUGEO_GEOMETRY_CUDF_OP_WINDOW, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
                                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
                                    CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, inputs.size(), fields.size()));
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, i, inputs[i]));
    }
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, i, fields[i].type));
    }
    op.records.insert(op.records.end(), tail.begin(), tail.end());
    return add_relation(std::move(op), id, std::move(fields), {preserve(input)},
                        CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED);
  }

  std::uint64_t sort(std::uint64_t input, std::vector<KeySpec> keys) {
    return ordered(CUGEO_GEOMETRY_CUDF_OP_SORT, input, keys, 0);
  }
  std::uint64_t top_k(std::uint64_t input, std::vector<KeySpec> keys, std::uint64_t limit) {
    return ordered(CUGEO_GEOMETRY_CUDF_OP_TOP_K, input, keys, limit);
  }

  std::uint64_t limit(std::uint64_t input, std::uint64_t count) {
    auto fields = relation(input).fields;
    auto const id = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_LIMIT, true);
    op.op.subject_id = id;
    op.op.input0 = input;
    op.op.input1 = count;
    op.records.push_back(capability(CUGEO_GEOMETRY_CUDF_OP_LIMIT, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
                                    CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
                                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
                                    CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, fields.size(),
                                    fields.size()));
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, i, fields[i].type));
    }
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, i, fields[i].type));
    }
    return add_relation(std::move(op), id, std::move(fields), {preserve(input)},
                        CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT);
  }

  // Opens the RESULT stage and emits the relation Result over `input`. The
  // boundary lists `input`'s fields unless `result_fields` overrides them
  // (same count; e.g. a Geometry field's published layout).
  void result(std::uint64_t input,
              std::optional<std::vector<FieldSpec>> result_fields = std::nullopt) {
    auto const& source = relation(input);
    auto const input_fields = source.fields;
    auto fields = result_fields.has_value() ? std::move(*result_fields) : input_fields;
    auto row_records = source.row_records;
    begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_RESULT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT);
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_RESULT, true);
    op.op.subject_id = input;
    op.op.input0 = CUGEO_GEOMETRY_CUDF_REF_RELATION;
    op.records.push_back(capability(CUGEO_GEOMETRY_CUDF_OP_RESULT, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
                                    CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
                                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
                                    CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, input_fields.size(),
                                    fields.size(), true));
    for (std::size_t i = 0; i < input_fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, i, input_fields[i].type));
    }
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, i, fields[i].type));
    }
    auto contract = record(CUGEO_GEOMETRY_CUDF_RECORD_RESULT, CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT);
    contract.arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    contract.text0 = intern(result_multiplicity_);
    contract.text1 = intern(result_ordering_);
    op.records.push_back(contract);
    // The Result's boundary publishes the input relation (domain0 = input).
    add_relation(std::move(op), input, std::move(fields), std::move(row_records),
                 CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT, /*result=*/true);
  }

  std::uint64_t field(std::uint32_t id, Type type) {
    auto const occurrence = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_FIELD, false);
    op.op.subject_id = occurrence;
    op.op.input0 = id;
    op.records.push_back(expression_capability(CUGEO_GEOMETRY_CUDF_OP_FIELD, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY,
                                               1));
    op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, type));
    op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, type));
    return add_occurrence(std::move(op), occurrence, type);
  }
  // FIELD `id` typed from `relation`'s output list (throws if absent).
  std::uint64_t field_in(std::uint64_t relation_id, std::uint32_t id) {
    return field(id, field_type(relation_id, id));
  }

  // Boolean/Int32/Int64/Float64 (float_bits)/Decimal (signed coefficient)/
  // Timestamp/Duration (signed count of the unit). valid == false emits a
  // typed NULL (the type is made nullable).
  std::uint64_t literal(Type type, bool valid, std::uint64_t value_bits) {
    if (!valid) {
      type.nullable = true;
      value_bits = 0;
    }
    auto const occurrence = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_LITERAL, false);
    op.op.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
    set_operation_type(op.op, type);
    op.op.value_valid = valid ? 1 : 0;
    op.op.value_bits = value_bits;
    op.op.subject_id = occurrence;
    op.records.push_back(
        expression_capability(CUGEO_GEOMETRY_CUDF_OP_LITERAL, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 0));
    op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, type));
    return add_occurrence(std::move(op), occurrence, type);
  }

  std::uint64_t parameter(std::string name, Type type) {
    auto const occurrence = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_PARAMETER, false);
    op.op.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER;
    set_operation_type(op.op, type);
    op.op.subject_id = occurrence;
    op.op.semantic_name = intern(name);
    op.records.push_back(
        expression_capability(CUGEO_GEOMETRY_CUDF_OP_PARAMETER, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 0));
    op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, type));
    return add_occurrence(std::move(op), occurrence, type);
  }

  std::uint64_t literal_text(std::string text_value, bool valid = true) {
    auto type = text(!valid);
    auto const occurrence = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_LITERAL, false);
    op.op.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
    set_operation_type(op.op, type);
    op.op.value_valid = valid ? 1 : 0;
    if (valid) op.op.semantic_name = intern(text_value);
    op.op.subject_id = occurrence;
    op.records.push_back(
        expression_capability(CUGEO_GEOMETRY_CUDF_OP_LITERAL, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 0));
    op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, type));
    return add_occurrence(std::move(op), occurrence, type);
  }

  // Non-null GeometryWkt literal: a finite nonempty XY POINT or POLYGON.
  std::uint64_t literal_geometry(std::string wkt) {
    auto const wkt_bytes = intern(wkt);
    auto const parsed = cugeo::geometry::cudf::detail::parse_geometry_wkt_literal(wkt_bytes);
    if (!parsed.has_value()) throw std::logic_error("stage_builder: unsupported WKT literal");
    auto const type = geometry(parsed->family_mask, false, false);
    auto const occurrence = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_LITERAL, false);
    op.op.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
    set_operation_type(op.op, type);
    op.op.value_valid = 1;
    op.op.semantic_name = wkt_bytes;
    op.op.semantic_detail =
        intern(parsed->family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT
                   ? std::string{cugeo::geometry::cudf::detail::kPointWktLiteralDetail}
                   : std::string{cugeo::geometry::cudf::detail::kPolygonWktLiteralDetail});
    op.op.subject_id = occurrence;
    op.records.push_back(
        expression_capability(CUGEO_GEOMETRY_CUDF_OP_LITERAL, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 0));
    op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, type));
    return add_occurrence(std::move(op), occurrence, type);
  }

  // A scalar call; `result` is the exact output value type (the caller owns
  // PV's result nullability rules; see the free helpers below).
  std::uint64_t call(std::string name, std::string detail,
                     std::vector<std::uint64_t> arguments, Type result) {
    auto const occurrence = next_id();
    auto op = new_op(CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL, false);
    op.op.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL;
    set_operation_type(op.op, result);
    op.op.semantic_name = intern(name);
    op.op.semantic_detail = intern(detail);
    op.op.subject_id = occurrence;
    op.op.input0 = arguments.size();
    auto const three_valued = name == "core:and" || name == "core:or" ||
                              name == "core:not" || name == "core:is_null" ||
                              name == "core:null_if" || name == "core:case_when" ||
                              name == "core:in_list" || name == "core:not_distinct" ||
                              name == "core:coalesce";
    op.records.push_back(expression_capability(
        CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL,
        three_valued ? CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED : CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT,
        arguments.size()));
    for (std::size_t i = 0; i < arguments.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, i, occurrence_type(arguments[i])));
      op.refs.push_back(reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, arguments[i], 0));
    }
    op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, result));
    return add_occurrence(std::move(op), occurrence, result);
  }

  [[nodiscard]] Type occurrence_type(std::uint64_t occurrence) const {
    auto found = occurrences_.find(occurrence);
    if (found == occurrences_.end()) throw std::logic_error("stage_builder: unknown occurrence");
    return found->second;
  }
  [[nodiscard]] std::vector<FieldSpec> const& fields_of(std::uint64_t relation_id) const {
    return relation(relation_id).fields;
  }
  [[nodiscard]] Type field_type(std::uint64_t relation_id, std::uint32_t id) const {
    for (auto const& field : relation(relation_id).fields) {
      if (field.id == id) return field.type;
    }
    throw std::logic_error("stage_builder: field id not in relation");
  }
  // Stage index that produces `relation_id` (its output boundary).
  [[nodiscard]] std::size_t stage_of(std::uint64_t relation_id) const {
    return relation(relation_id).stage;
  }

  // Lays out all arrays. Idempotent; the builder is frozen afterwards and owns
  // every byte the descriptor points at (stable until the builder dies).
  cugeo_geometry_cudf_program_desc const& finish() {
    if (finished_) return descriptor_;
    finished_ = true;
    for (std::size_t s = 0; s < stages_.size(); ++s) {
      auto const& stage = stages_[s];
      if (stage.ops.empty()) throw std::logic_error("stage_builder: empty stage");
      std::size_t boundary_relation = relations_.size();
      std::vector<std::uint32_t> inputs;
      for (auto const index : stage.ops) {
        auto const& op = ops_[index];
        if (!op.relational) continue;
        boundary_relation = op.relation;
        for (auto const consumed : consumed_relations(op.op)) {
          auto const producer = relation(consumed).stage;
          if (producer != s &&
              std::find(inputs.begin(), inputs.end(), producer) == inputs.end()) {
            inputs.push_back(static_cast<std::uint32_t>(producer));
          }
        }
      }
      if (boundary_relation == relations_.size()) {
        throw std::logic_error("stage_builder: stage without relational op");
      }
      std::sort(inputs.begin(), inputs.end());
      auto const& out = relations_[boundary_relation];

      auto stage_record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stage_record.stage_id = static_cast<std::uint32_t>(s);
      stage_record.output_boundary_id = static_cast<std::uint32_t>(s);
      stage_record.input_offset = stage_inputs_.size();
      stage_record.input_count = inputs.size();
      stage_record.operation_offset = operations_.size();
      stage_record.operation_count = stage.ops.size();
      stage_record.implementation = stage.implementation;
      stage_record.output_kind = stage.output_kind;
      stage_record.flags = stage.flags;
      stage_records_.push_back(stage_record);
      stage_inputs_.insert(stage_inputs_.end(), inputs.begin(), inputs.end());

      auto boundary = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundary.boundary_id = static_cast<std::uint32_t>(s);
      boundary.domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
      boundary.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      boundary.ordering = out.ordering;
      boundary.domain0 = out.id;
      boundary.field_offset = fields_.size();
      boundary.field_count = out.fields.size();
      boundary.semantic_offset = semantics_.size();
      boundary.domain_digest = numbered_digest(0x30, s);
      auto domain = record(CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS);
      domain.arguments[0] = out.id;
      semantics_.push_back(domain);
      semantics_.insert(semantics_.end(), out.row_records.begin(), out.row_records.end());
      boundary.semantic_count = semantics_.size() - boundary.semantic_offset;
      boundaries_.push_back(boundary);
      for (auto const& spec : out.fields) {
        auto field = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
        field.field_id = spec.id;
        field.logical_type = spec.type.logical;
        field.decimal_precision = spec.type.precision;
        field.decimal_scale = spec.type.scale;
        field.time_unit = spec.type.unit;
        field.timestamp_adjusted_to_utc = spec.type.adjusted;
        field.nullable = spec.type.nullable ? 1 : 0;
        field.layout = spec.layout != 0 ? spec.layout : layout_of(spec.type);
        field.geometry_type = spec.geometry_type;
        field.srid = spec.srid;
        field.srid_source = spec.srid_source;
        field.name = intern(spec.name);
        field.type_digest = type_digest(spec.type);
        fields_.push_back(field);
      }

      for (std::size_t position = 0; position < stage.ops.size(); ++position) {
        auto const& source = ops_[stage.ops[position]];
        auto op = source.op;
        op.stage_id = static_cast<std::uint32_t>(s);
        op.operation_index = static_cast<std::uint32_t>(position);
        op.reference_offset = references_.size();
        op.reference_count = source.refs.size();
        op.semantic_offset = semantics_.size();
        op.semantic_count = source.records.size();
        op.semantic_digest = numbered_digest(0x50, operations_.size());
        references_.insert(references_.end(), source.refs.begin(), source.refs.end());
        semantics_.insert(semantics_.end(), source.records.begin(), source.records.end());
        operations_.push_back(op);
      }
    }

    // An id names the operation that produces it: RESULT repeats its input's
    // relation id as its subject.
    std::map<std::uint64_t, std::size_t> operation_of;
    for (std::size_t i = 0; i < operations_.size(); ++i) {
      operation_of.try_emplace(operations_[i].subject_id, i);
    }
    for (std::size_t s = 0; s < stage_records_.size(); ++s) {
      stage_records_[s].demand_offset = demand_records_.size();
      for (auto const& pending : demands_) {
        auto const producer = operation_of.at(pending.producer);
        if (operations_[producer].stage_id != s) continue;
        auto term = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_stage_demand);
        term.kind = pending.kind;
        term.producer = producer;
        term.consumer = operation_of.at(pending.consumer);
        demand_records_.push_back(term);
      }
      stage_records_[s].demand_count = demand_records_.size() - stage_records_[s].demand_offset;
    }

    descriptor_ = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_desc);
    memcpy(descriptor_.contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64);

    descriptor_.stage_count = stage_records_.size();
    descriptor_.stages = stage_records_.empty() ? nullptr : stage_records_.data();
    descriptor_.stage_input_count = stage_inputs_.size();
    descriptor_.stage_inputs = stage_inputs_.empty() ? nullptr : stage_inputs_.data();
    descriptor_.boundary_count = boundaries_.size();
    descriptor_.boundaries = boundaries_.empty() ? nullptr : boundaries_.data();
    descriptor_.field_count = fields_.size();
    descriptor_.fields = fields_.empty() ? nullptr : fields_.data();
    descriptor_.operation_count = operations_.size();
    descriptor_.operations = operations_.empty() ? nullptr : operations_.data();
    descriptor_.reference_count = references_.size();
    descriptor_.references = references_.empty() ? nullptr : references_.data();
    descriptor_.semantic_count = semantics_.size();
    descriptor_.semantics = semantics_.empty() ? nullptr : semantics_.data();
    descriptor_.demand_count = demand_records_.size();
    descriptor_.demands = demand_records_.empty() ? nullptr : demand_records_.data();
    descriptor_.canonical_plan_digest = numbered_digest(0x61, 0);
    descriptor_.declaration_digest = numbered_digest(0x62, 0);
    descriptor_.physical_program_seal = numbered_digest(0x64, 0);
    descriptor_.result_contract_digest = numbered_digest(0x65, 0);
    descriptor_.required_backend_digest = backend_;
    return descriptor_;
  }

  // Mutable views after finish(), for tests that corrupt one record.
  [[nodiscard]] cugeo_geometry_cudf_program_desc& mutable_descriptor() {
    finish();
    return descriptor_;
  }
  [[nodiscard]] std::span<cugeo_geometry_cudf_program_operation> operations() {
    finish();
    return operations_;
  }
  [[nodiscard]] std::span<cugeo_geometry_cudf_semantic_record> semantics() {
    finish();
    return semantics_;
  }
  [[nodiscard]] std::span<cugeo_geometry_cudf_program_stage> stages() {
    finish();
    return stage_records_;
  }

 private:
  struct PendingOp {
    cugeo_geometry_cudf_program_operation op{};
    std::vector<cugeo_geometry_cudf_semantic_record> records;
    std::vector<cugeo_geometry_cudf_program_reference> refs;
    bool relational{};
    std::size_t relation{};  // relations_ index when relational
  };
  struct Relation {
    std::uint64_t id{};
    std::size_t stage{};
    std::vector<FieldSpec> fields;
    std::vector<cugeo_geometry_cudf_semantic_record> row_records;
    std::uint32_t ordering{};
    bool result{};
  };
  struct PendingStage {
    std::uint64_t implementation{};
    std::uint64_t output_kind{};
    std::vector<std::size_t> ops;
    std::uint64_t flags{};
  };

  void require_open() const {
    if (finished_) throw std::logic_error("stage_builder: builder already finished");
  }

  std::uint64_t next_id() noexcept { return next_id_++; }

  cugeo_geometry_cudf_bytes intern(std::string_view value) {
    if (value.empty()) return {nullptr, 0};
    texts_.emplace_back(value);
    auto const& stored = texts_.back();
    return {reinterpret_cast<std::uint8_t const*>(stored.data()), stored.size()};
  }

  cugeo_geometry_cudf_bytes digest_text(cugeo_geometry_cudf_digest256 const& digest) {
    std::string hex(64, '0');
    constexpr char digits[] = "0123456789abcdef";
    for (std::size_t i = 0; i < 32; ++i) {
      hex[i * 2] = digits[digest.bytes[i] >> 4u];
      hex[i * 2 + 1] = digits[digest.bytes[i] & 0x0fu];
    }
    auto found = digest_texts_.find(hex);
    if (found != digest_texts_.end()) return found->second;
    auto const bytes = intern(hex);
    digest_texts_.emplace(hex, bytes);
    return bytes;
  }

  static cugeo_geometry_cudf_digest256 numbered_digest(std::uint8_t tag, std::size_t index) noexcept {
    cugeo_geometry_cudf_digest256 value{};
    value.bytes[0] = tag;
    for (unsigned byte = 0; byte < 8; ++byte) {
      value.bytes[1 + byte] = static_cast<std::uint8_t>(index >> (byte * 8u));
    }
    value.bytes[31] = 0x5a;
    return value;
  }

  static cugeo_geometry_cudf_semantic_record record(std::uint32_t kind, std::uint32_t tag) {
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    value.kind = kind;
    value.tag = tag;
    return value;
  }

  static cugeo_geometry_cudf_program_reference reference(std::uint32_t kind, std::uint64_t id,
                                           std::uint64_t auxiliary) {
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_reference);
    value.kind = kind;
    value.id = id;
    value.auxiliary = auxiliary;
    return value;
  }

  static cugeo_geometry_cudf_semantic_record capability(std::uint32_t operation, std::uint64_t domain,
                                          std::uint64_t ordering, std::uint64_t row,
                                          std::uint64_t nulls, std::size_t inputs,
                                          std::size_t outputs, bool caller = false) {
    auto value = record(CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY, operation);
    value.arguments[0] = domain;
    value.arguments[1] = ordering;
    value.arguments[2] = row;
    value.arguments[4] = nulls;
    value.arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
    value.arguments[6] =
        CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_EXPLICIT_QUERY |
        (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_PROCESS_ENVELOPE} << 8u) |
        (std::uint64_t{caller ? CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM
                              : CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM}
         << 16u);
    value.arguments[7] = (std::uint64_t{inputs} << 32u) | std::uint64_t{outputs};
    return value;
  }

  static cugeo_geometry_cudf_semantic_record expression_capability(std::uint32_t operation,
                                                     std::uint64_t nulls,
                                                     std::size_t inputs) {
    return capability(operation, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
                      CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN, nulls, inputs, 1);
  }

  cugeo_geometry_cudf_semantic_record value(std::uint32_t kind, std::uint64_t ordinal, Type const& type) {
    auto value_record = record(kind, 2);
    value_record.arguments[0] = ordinal;
    value_record.arguments[1] = type.logical;
    value_record.arguments[2] = type.nullable ? 1 : 0;
    value_record.arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    value_record.arguments[4] = layout_of(type);
    value_record.arguments[5] = static_cast<std::uint32_t>(type.precision);
    value_record.arguments[6] = static_cast<std::uint32_t>(type.scale);
    value_record.arguments[7] = (std::uint64_t{type.adjusted} << 32u) | type.unit;
    value_record.text0 = digest_text(type_digest(type));
    if (type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) {
      value_record.geometry_family_mask = type.families;
      value_record.geometry_srid = type.srid;
      value_record.geometry_flags = (type.may_be_empty ? 1u : 0u) | (type.unknown_crs ? 2u : 0u)
          | (std::uint64_t{1} << CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT);
    }
    return value_record;
  }

  void set_operation_type(cugeo_geometry_cudf_program_operation& op, Type const& type) {
    op.logical_type = type.logical;
    op.decimal_precision = type.precision;
    op.decimal_scale = type.scale;
    op.time_unit = type.unit;
    op.timestamp_adjusted_to_utc = type.adjusted;
    op.nullable = type.nullable ? 1 : 0;
    op.type_digest = type_digest(type);
  }

  cugeo_geometry_cudf_semantic_record aggregate_record(std::size_t ordinal, AggSpec const& aggregate,
                                         Type const& argument) {
    if (aggregate.kind == AggKind::COUNT_ROWS || aggregate.kind == AggKind::COUNT_VALID) {
      auto count = record(CUGEO_GEOMETRY_CUDF_RECORD_COUNT, 1);
      count.arguments[0] = ordinal;
      count.arguments[1] =
          aggregate.kind == AggKind::COUNT_ROWS ? CUGEO_GEOMETRY_CUDF_COUNT_ROWS : CUGEO_GEOMETRY_CUDF_COUNT_VALID;
      count.arguments[2] = CUGEO_GEOMETRY_CUDF_COUNT_DIRECT;
      count.arguments[4] = CUGEO_GEOMETRY_CUDF_OVERFLOW_ERROR_BEFORE_I64_WRAP;
      return count;
    }
    if (aggregate.kind == AggKind::COLLECT || aggregate.kind == AggKind::UNION) {
      auto const collect = aggregate.kind == AggKind::COLLECT;
      auto geometry =
          record(collect ? CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY : CUGEO_GEOMETRY_CUDF_RECORD_UNION_GEOMETRY, 1);
      geometry.arguments[0] = ordinal;
      geometry.arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
      geometry.arguments[2] = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
      for (int i = 3; i <= (collect ? 6 : 4); ++i) geometry.arguments[i] = 1;
      geometry.text0 = digest_text(type_digest(argument));
      geometry.text1 = digest_text(type_digest(aggregate.result));
      return geometry;
    }
    auto const is_average = aggregate.kind == AggKind::AVG || aggregate.kind == AggKind::AVG_ORDERED;
    auto value_record = record(is_average ? CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE : CUGEO_GEOMETRY_CUDF_RECORD_AGGREGATE_VALUE,
                               1);
    value_record.arguments[0] = ordinal;
    value_record.arguments[1] = argument.logical;
    value_record.arguments[2] = aggregate.result.logical;
    if (is_average) {
      if (argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
        value_record.arguments[3] = aggregate.kind == AggKind::AVG_ORDERED
                                        ? CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8
                                        : CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8;
        value_record.arguments[4] = CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_FLOAT8_FINITE_OVERFLOW;
      } else if (argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION) {
        value_record.arguments[3] = CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_INTERVAL_MICROSECOND_DIVISION;
        value_record.arguments[4] = CUGEO_GEOMETRY_CUDF_AVERAGE_ERROR_BEFORE_MICROSECOND_WRAP;
      } else {
        value_record.arguments[3] = CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_NUMERIC_DIVISION;
        value_record.arguments[4] = CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_ARBITRARY_PRECISION;
      }
      value_record.arguments[5] = 1;
      value_record.arguments[6] = 1;
    } else {
      value_record.tag = aggregate.kind == AggKind::SUM   ? CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM
                         : aggregate.kind == AggKind::MIN ? CUGEO_GEOMETRY_CUDF_AGGREGATE_MIN
                                                          : CUGEO_GEOMETRY_CUDF_AGGREGATE_MAX;
      value_record.arguments[3] =
          aggregate.kind == AggKind::SUM ? CUGEO_GEOMETRY_CUDF_OVERFLOW_ERROR_BEFORE_I64_WRAP : 0;
      value_record.arguments[4] = 1;  // ignores NULL
      value_record.arguments[5] = 1;  // result nullable
    }
    value_record.text0 = digest_text(type_digest(argument));
    value_record.text1 = digest_text(type_digest(aggregate.result));
    return value_record;
  }

  cugeo_geometry_cudf_semantic_record preserve(std::uint64_t input) {
    auto row = record(CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY, CUGEO_GEOMETRY_CUDF_ROW_PRESERVE);
    row.arguments[0] = input;
    return row;
  }

  std::uint64_t ordered(std::uint32_t kind, std::uint64_t input,
                        std::vector<KeySpec> const& keys, std::uint64_t limit) {
    auto fields = relation(input).fields;
    auto const id = next_id();
    auto op = new_op(kind, true);
    op.op.subject_id = id;
    op.op.input0 = input;
    op.op.input1 = keys.size();
    op.op.input2 = limit;
    op.records.push_back(capability(kind, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS, CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS,
                                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
                                    CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY,
                                    fields.size() + keys.size(), fields.size()));
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, i, fields[i].type));
    }
    for (std::size_t k = 0; k < keys.size(); ++k) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, fields.size() + k,
                                 occurrence_type(keys[k].occurrence)));
      auto const direction = keys[k].descending ? CUGEO_GEOMETRY_CUDF_SORT_DESCENDING : CUGEO_GEOMETRY_CUDF_SORT_ASCENDING;
      auto const nulls = keys[k].nulls_first ? CUGEO_GEOMETRY_CUDF_NULLS_FIRST : CUGEO_GEOMETRY_CUDF_NULLS_LAST;
      op.refs.push_back(reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, keys[k].occurrence,
                                  (std::uint64_t{static_cast<std::uint32_t>(direction)} << 32u) |
                                      static_cast<std::uint32_t>(nulls)));
    }
    for (std::size_t i = 0; i < fields.size(); ++i) {
      op.records.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, i, fields[i].type));
    }
    return add_relation(std::move(op), id, std::move(fields), {preserve(input)},
                        CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS);
  }

  PendingOp new_op(std::uint32_t kind, bool relational) {
    require_open();
    (void)current_stage();
    PendingOp op;
    op.op = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
    op.op.operation_kind = kind;
    op.relational = relational;
    return op;
  }

  std::uint64_t add_relation(PendingOp op, std::uint64_t id, std::vector<FieldSpec> fields,
                             std::vector<cugeo_geometry_cudf_semantic_record> row_records,
                             std::uint32_t ordering, bool result = false) {
    auto const stage = current_stage();
    Relation value{id, stage, std::move(fields), std::move(row_records), ordering, result};
    op.relation = relations_.size();
    relations_.push_back(std::move(value));
    if (!result) relation_index_.emplace(id, relations_.size() - 1);
    stages_[stage].ops.push_back(ops_.size());
    ops_.push_back(std::move(op));
    return id;
  }

  std::uint64_t add_occurrence(PendingOp op, std::uint64_t occurrence, Type const& type) {
    occurrences_.emplace(occurrence, type);
    stages_[current_stage()].ops.push_back(ops_.size());
    ops_.push_back(std::move(op));
    return occurrence;
  }

  PendingOp const& producer_of(std::uint64_t id) const {
    auto const index = relation_index_.find(id);
    if (index == relation_index_.end()) throw std::logic_error("stage_builder: unknown relation");
    for (auto const& op : ops_) {
      if (op.relational && op.relation == index->second) return op;
    }
    throw std::logic_error("stage_builder: relation without an operation");
  }

  Relation const& relation(std::uint64_t id) const {
    auto found = relation_index_.find(id);
    if (found == relation_index_.end()) throw std::logic_error("stage_builder: unknown relation");
    return relations_[found->second];
  }

  static std::vector<std::uint64_t> consumed_relations(cugeo_geometry_cudf_program_operation const& op) {
    switch (op.operation_kind) {
      case CUGEO_GEOMETRY_CUDF_OP_UNIT:
      case CUGEO_GEOMETRY_CUDF_OP_READ: return {};
      case CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN:
      case CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN: return {op.input0, op.input1};
      case CUGEO_GEOMETRY_CUDF_OP_RESULT: return {op.subject_id};
      default: return {op.input0};
    }
  }

  std::uint64_t next_id_{1000};
  bool finished_{};
  std::string result_multiplicity_{"stage program rows"};
  std::string result_ordering_{"stage program order"};
  cugeo_geometry_cudf_digest256 backend_{numbered_digest(0x22, 0)};
  std::deque<std::string> texts_;
  std::map<std::string, cugeo_geometry_cudf_bytes> digest_texts_;
  std::set<std::string> read_inputs_;
  struct PendingDemand {
    cugeo_geometry_cudf_demand_kind kind{};
    std::uint64_t producer{};
    std::uint64_t consumer{};
  };
  std::vector<PendingOp> ops_;
  std::vector<PendingDemand> demands_;
  std::vector<cugeo_geometry_cudf_stage_demand> demand_records_;
  std::vector<Relation> relations_;
  std::map<std::uint64_t, std::size_t> relation_index_;
  std::map<std::uint64_t, Type> occurrences_;
  std::vector<PendingStage> stages_;

  std::vector<cugeo_geometry_cudf_program_stage> stage_records_;
  std::vector<std::uint32_t> stage_inputs_;
  std::vector<cugeo_geometry_cudf_program_boundary> boundaries_;
  std::vector<cugeo_geometry_cudf_program_field> fields_;
  std::vector<cugeo_geometry_cudf_program_operation> operations_;
  std::vector<cugeo_geometry_cudf_program_reference> references_;
  std::vector<cugeo_geometry_cudf_semantic_record> semantics_;
  cugeo_geometry_cudf_program_desc descriptor_{};
};


inline bool any_nullable(StageProgramBuilder& b, std::initializer_list<std::uint64_t> args) {
  return std::any_of(args.begin(), args.end(),
                     [&](auto occurrence) { return b.occurrence_type(occurrence).nullable; });
}

// spatial:geom_from_wkb(binary_wkb) over a Binary FIELD; result nullability
// follows the input (PV) and the family mask declares the decoded type.
inline std::uint64_t geom_from_wkb(StageProgramBuilder& b, std::uint64_t binary_field,
                                   std::uint32_t families) {
  return b.call("spatial:geom_from_wkb", "binary_wkb", {binary_field},
                geometry(families, b.occurrence_type(binary_field).nullable));
}
inline std::uint64_t spatial_predicate(StageProgramBuilder& b, std::string name,
                                       std::uint64_t left, std::uint64_t right) {
  return b.call(std::move(name), "geometry_geometry", {left, right},
                boolean(any_nullable(b, {left, right})));
}
inline std::uint64_t dwithin(StageProgramBuilder& b, std::uint64_t left, std::uint64_t right,
                             std::uint64_t radius) {
  return b.call("spatial:dwithin", "geometry_geometry_float64", {left, right, radius},
                boolean(any_nullable(b, {left, right, radius})));
}
inline std::uint64_t distance(StageProgramBuilder& b, std::uint64_t left, std::uint64_t right) {
  return b.call("spatial:distance", "geometry_geometry", {left, right}, float64(true));
}
inline std::uint64_t st_x(StageProgramBuilder& b, std::uint64_t point) {
  return b.call("spatial:x", "point_geometry", {point}, float64(true));
}
inline std::uint64_t st_y(StageProgramBuilder& b, std::uint64_t point) {
  return b.call("spatial:y", "point_geometry", {point}, float64(true));
}
// core:equal / less_than / less_equal / in_list; detail is the family token
// (boolean, int32, int64, float64, text_binary, decimal, timestamp, duration).
inline std::uint64_t compare(StageProgramBuilder& b, std::string name, std::string detail,
                             std::vector<std::uint64_t> args) {
  bool nullable = false;
  for (auto const arg : args) nullable = nullable || b.occurrence_type(arg).nullable;
  return b.call(std::move(name), std::move(detail), std::move(args), boolean(nullable));
}
inline std::uint64_t and_(StageProgramBuilder& b, std::uint64_t left, std::uint64_t right) {
  return b.call("core:and", "boolean", {left, right}, boolean(any_nullable(b, {left, right})));
}
inline std::uint64_t or_(StageProgramBuilder& b, std::uint64_t left, std::uint64_t right) {
  return b.call("core:or", "boolean", {left, right}, boolean(any_nullable(b, {left, right})));
}
inline std::uint64_t not_(StageProgramBuilder& b, std::uint64_t value) {
  return b.call("core:not", "boolean", {value}, boolean(any_nullable(b, {value})));
}
// spatial:is_empty(geometry): nullability follows the operand.
inline std::uint64_t is_empty(StageProgramBuilder& b, std::uint64_t geometry_value) {
  return b.call("spatial:is_empty", "geometry", {geometry_value},
                boolean(b.occurrence_type(geometry_value).nullable));
}
inline std::uint64_t is_null(StageProgramBuilder& b, std::uint64_t value) {
  return b.call("core:is_null", "typed_value", {value}, boolean(false));
}
// ST_ConvexHull(g) of a collected geometry `g`.
inline std::uint64_t convex_hull(StageProgramBuilder& b, std::uint64_t collected) {
  return b.call("spatial:convex_hull", "planar_geometry", {collected},
                geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
                         b.occurrence_type(collected).nullable));
}
// ST_Area(ST_ConvexHull(g)) of a collected geometry `g`; `hull`, when given,
// receives the ST_ConvexHull occurrence (a VALUE demand term's consumer).
inline std::uint64_t hull_area(StageProgramBuilder& b, std::uint64_t collected,
                               std::uint64_t* hull = nullptr) {
  auto const convex = convex_hull(b, collected);
  if (hull != nullptr) *hull = convex;
  return b.call("spatial:area", "geometry", {convex}, float64(b.occurrence_type(collected).nullable));
}
// core:date_trunc(unit, ts): emits the canonical unit literal ('month',
// 'year', ...); result is a microsecond timestamp with the input's nullability.
inline std::uint64_t date_trunc(StageProgramBuilder& b, char const* unit_name,
                                std::uint64_t timestamp_field) {
  auto const unit = b.literal_text(unit_name);
  return b.call("core:date_trunc", "text_timestamp", {unit, timestamp_field},
                timestamp_us(b.occurrence_type(timestamp_field).nullable));
}
// core:subtract_timestamp(a, b): both operands of one unit; Duration(us).
inline std::uint64_t subtract_timestamp(StageProgramBuilder& b, std::uint64_t left,
                                        std::uint64_t right) {
  return b.call("core:subtract_timestamp", "timestamp_timestamp", {left, right},
                duration_us(any_nullable(b, {left, right})));
}
inline std::uint64_t to_int64(StageProgramBuilder& b, std::uint64_t value) {
  return b.call("core:to_int64", "integer_to_int64", {value},
                int64(b.occurrence_type(value).nullable));
}
inline std::uint64_t to_float64(StageProgramBuilder& b, std::uint64_t value) {
  return b.call("core:to_float64", "numeric_to_float64", {value},
                float64(b.occurrence_type(value).nullable));
}


inline constexpr char const* kTrip = "trip";
inline constexpr char const* kTripRows = "trip_rows";
inline constexpr char const* kZone = "zone";
inline constexpr char const* kZoneRows = "zone_rows";

namespace trip {
inline constexpr std::uint32_t kId = 1;           // int64 not null
inline constexpr std::uint32_t kPickupWkb = 2;    // binary nullable (Point WKB)
inline constexpr std::uint32_t kDropoffWkb = 3;   // binary nullable (Point WKB)
inline constexpr std::uint32_t kFare = 4;         // decimal(15,2) nullable
inline constexpr std::uint32_t kTip = 5;          // float64 nullable
inline constexpr std::uint32_t kPickupTs = 6;     // timestamp(ms) nullable
inline constexpr std::uint32_t kDropoffTs = 7;    // timestamp(us) nullable
inline constexpr std::uint32_t kVendor = 8;       // text nullable
inline constexpr std::uint32_t kPassengers = 9;   // int32 nullable
inline constexpr std::uint32_t kPickupTsUs = 10;  // timestamp(us) nullable
inline constexpr std::uint32_t kRideMs = 11;      // duration(ms) nullable
inline constexpr std::uint32_t kFarTsUs = 12;     // timestamp(us) nullable (one far row)
inline constexpr std::uint32_t kBig = 13;         // int64 nullable (~1e18; NUMERIC AVG keys)
inline constexpr std::uint32_t kRkey = 14;        // int64 nullable (keys shared across chunks)
}

namespace zone {
inline constexpr std::uint32_t kZoneId = 20;       // int64 not null
inline constexpr std::uint32_t kName = 21;         // text not null
inline constexpr std::uint32_t kBoundaryWkb = 22;  // binary not null (Polygon/MultiPolygon WKB)
}

inline FieldSpec trip_field(std::uint32_t id) {
  switch (id) {
    case trip::kId: return {id, "id", int64(false)};
    case trip::kPickupWkb: return {id, "pickup_wkb", binary(true), 0, 0, 0, 0, CUGEO_GEOMETRY_CUDF_SRID_DECLARED, CUGEO_GEOMETRY_CUDF_FAMILY_POINT};
    case trip::kDropoffWkb: return {id, "dropoff_wkb", binary(true), 0, 0, 0, 0, CUGEO_GEOMETRY_CUDF_SRID_DECLARED, CUGEO_GEOMETRY_CUDF_FAMILY_POINT};
    case trip::kFare: return {id, "fare", decimal(15, 2, true)};
    case trip::kTip: return {id, "tip", float64(true)};
    case trip::kPickupTs: return {id, "pickup_ts", timestamp_ms(true)};
    case trip::kDropoffTs: return {id, "dropoff_ts", timestamp_us(true)};
    case trip::kVendor: return {id, "vendor", text(true)};
    case trip::kPassengers: return {id, "passengers", int32(true)};
    case trip::kPickupTsUs: return {id, "pickup_ts_us", timestamp_us(true)};
    case trip::kRideMs: return {id, "ride_ms", duration_ms(true)};
    case trip::kFarTsUs: return {id, "far_ts", timestamp_us(true)};
    case trip::kBig: return {id, "big", int64(true)};
    case trip::kRkey: return {id, "rkey", int64(true)};
    default: throw std::logic_error("stage_builder: unknown trip field");
  }
}
inline FieldSpec zone_field(std::uint32_t id) {
  switch (id) {
    case zone::kZoneId: return {id, "zone_id", int64(false)};
    case zone::kName: return {id, "name", text(false)};
    case zone::kBoundaryWkb:
      return {id, "boundary_wkb", binary(false), 0, 0, 0, 0, CUGEO_GEOMETRY_CUDF_SRID_DECLARED,
              CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION};
    default: throw std::logic_error("stage_builder: unknown zone field");
  }
}
inline std::vector<FieldSpec> trip_fields(std::initializer_list<std::uint32_t> ids) {
  std::vector<FieldSpec> fields;
  for (auto const id : ids) fields.push_back(trip_field(id));
  return fields;
}
inline std::vector<FieldSpec> zone_fields(std::initializer_list<std::uint32_t> ids) {
  std::vector<FieldSpec> fields;
  for (auto const id : ids) fields.push_back(zone_field(id));
  return fields;
}

}

#include "stage_program_queries.hpp"

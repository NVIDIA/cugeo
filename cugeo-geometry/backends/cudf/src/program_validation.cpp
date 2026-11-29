// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "program_records.hpp"
#include "program_validation_support.hpp"

#include "api_boundary.hpp"
#include "checked.hpp"
#include "date_trunc.hpp"
#include "geometry_literal_contract.hpp"
#include "logical_type_contract.hpp"
#include "read_binding_validation.hpp"
#include "cugeo_geometry_cudf_enumerations.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <compare>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory_resource>
#include <optional>
#include <set>
#include <span>
#include <tuple>
#include <vector>

namespace cugeo::geometry::cudf::detail {

using namespace program_validation;

namespace {

void validate_operation_fixed(cugeo_geometry_cudf_program_operation const& op) {
  bool valid = true;
  switch (op.operation_kind) {
    case CUGEO_GEOMETRY_CUDF_OP_UNIT: case CUGEO_GEOMETRY_CUDF_OP_READ: case CUGEO_GEOMETRY_CUDF_OP_LITERAL:
    case CUGEO_GEOMETRY_CUDF_OP_PARAMETER:
      valid = op.input0 == 0 && op.input1 == 0 && op.input2 == 0; break;
    case CUGEO_GEOMETRY_CUDF_OP_PROJECT:
      valid = op.input1 == op.reference_count && op.input2 == 0; break;
    case CUGEO_GEOMETRY_CUDF_OP_FIELD: valid = op.input1 == 0 && op.input2 == 0; break;
    case CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL:
      valid = op.input0 == op.reference_count && op.input1 == 0 && op.input2 == 0; break;
    case CUGEO_GEOMETRY_CUDF_OP_FILTER: valid = op.input2 == 0; break;
    case CUGEO_GEOMETRY_CUDF_OP_LIMIT:
      // PostgreSQL LIMIT is any nonnegative bigint; execution clamps it to
      // the rows actually present.
      valid = op.input0 != op.subject_id && op.input2 == 0;
      break;
    case CUGEO_GEOMETRY_CUDF_OP_SCALARIZE:
      valid = op.input0 != op.subject_id && op.input1 == 0 && op.input2 == 0;
      break;
    case CUGEO_GEOMETRY_CUDF_OP_SORT:
      valid = op.input0 != op.subject_id && op.input1 == op.reference_count &&
              op.input1 > 0 && op.input2 == 0;
      break;
    case CUGEO_GEOMETRY_CUDF_OP_TOP_K:
      valid = op.input1 == op.reference_count && op.input1 > 0;
      break;
    case CUGEO_GEOMETRY_CUDF_OP_WINDOW:
      valid = op.input0 != op.subject_id;
      break;
    case CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN:
      valid = op.subject_id != op.input0 && op.subject_id != op.input1 &&
              op.input0 != op.input1 && op.input2 == 0 && op.reference_count == 2;
      break;
    case CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION:
      valid = op.subject_id == 0 && op.input0 == op.reference_count &&
              op.input1 == 0 && op.input2 == 0; break;
    case CUGEO_GEOMETRY_CUDF_OP_RESULT:
      valid = (op.input0 == CUGEO_GEOMETRY_CUDF_REF_RELATION || op.input0 == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE) &&
              op.input1 == 0 && op.input2 == 0; break;
    default: break;
  }
  if (!valid) throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "operation fixed fields");
}

// An Aggregate key reference or a Project item reference may carry its
// output field id in the auxiliary (a stage-internal Aggregate or Project has
// no boundary listing its outputs; the stage validator decides where it is
// required and where it must be zero).
void validate_operation_refs(cugeo_geometry_cudf_program_operation const& op,
                             std::span<cugeo_geometry_cudf_program_reference const> refs) {
  bool valid = false;
  if (op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_PROJECT) {
    valid = std::all_of(refs.begin(), refs.end(), [&](auto const& ref) {
      return ref.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE &&
             ref.auxiliary <= UINT32_MAX;
    });
  } else if (op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL) {
    valid = std::all_of(refs.begin(), refs.end(), [](auto const& ref) {
      return ref.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE && ref.auxiliary == 0;
    });
  } else if (op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SORT ||
             op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_TOP_K) {
    std::pmr::set<std::uint64_t> ids;
    valid = refs.size() == op.input1 && !refs.empty();
    for (auto const& ref : refs) {
      auto const direction = static_cast<std::uint32_t>(ref.auxiliary >> 32);
      auto const nulls = static_cast<std::uint32_t>(ref.auxiliary);
      valid = valid && ref.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE &&
              (direction == CUGEO_GEOMETRY_CUDF_SORT_ASCENDING ||
               direction == CUGEO_GEOMETRY_CUDF_SORT_DESCENDING) &&
              (nulls == CUGEO_GEOMETRY_CUDF_NULLS_FIRST || nulls == CUGEO_GEOMETRY_CUDF_NULLS_LAST) &&
              ids.insert(ref.id).second;
    }
  } else if (op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_WINDOW) {
    valid = window_functions(op, refs);
  } else if (op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN) {
    valid = refs.size() == 2 && std::all_of(refs.begin(), refs.end(), [](auto const& ref) {
      return ref.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE && ref.auxiliary == 0;
    });
  } else if (op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION) {
    valid = !refs.empty() && std::all_of(refs.begin(), refs.end(), [](auto const& ref) {
      return ref.kind == CUGEO_GEOMETRY_CUDF_REF_REQUIREMENT && ref.auxiliary == 0;
    });
  } else if (op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_AGGREGATE) {
    std::size_t cursor = 0;
    valid = op.input1 <= refs.size();
    while (valid && cursor < op.input1) {
      valid = refs[cursor].kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE &&
              refs[cursor].auxiliary <= UINT32_MAX;
      ++cursor;
    }
    for (std::uint64_t i = 0; valid && i < op.input2; ++i) {
      valid = cursor < refs.size() && refs[cursor].kind == CUGEO_GEOMETRY_CUDF_REF_AGGREGATE &&
              (refs[cursor].auxiliary == CUGEO_GEOMETRY_CUDF_COUNT_ROWS ||
               refs[cursor].auxiliary == CUGEO_GEOMETRY_CUDF_COUNT_VALID ||
               refs[cursor].auxiliary == CUGEO_GEOMETRY_CUDF_AGGREGATE_AVERAGE ||
               refs[cursor].auxiliary == CUGEO_GEOMETRY_CUDF_AGGREGATE_COLLECT_GEOMETRY ||
               refs[cursor].auxiliary == CUGEO_GEOMETRY_CUDF_AGGREGATE_UNION_GEOMETRY ||
               refs[cursor].auxiliary == CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM ||
               refs[cursor].auxiliary == CUGEO_GEOMETRY_CUDF_AGGREGATE_MIN ||
               refs[cursor].auxiliary == CUGEO_GEOMETRY_CUDF_AGGREGATE_MAX);
      bool has_value = valid && refs[cursor].auxiliary != CUGEO_GEOMETRY_CUDF_COUNT_ROWS;
      if (valid) ++cursor;
      if (has_value) valid = cursor < refs.size() && refs[cursor].kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE &&
                             refs[cursor++].auxiliary == 0;
    }
    valid = valid && cursor == refs.size();
  } else {
    valid = refs.empty();
  }
  if (!valid) throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "operation references");
}

struct Subject {
  std::uint32_t kind{};
  std::uint64_t id{};
  auto operator<=>(Subject const&) const = default;
};

constexpr std::uint32_t kSubjectRelation = 1;
constexpr std::uint32_t kSubjectOccurrence = 2;
constexpr std::uint32_t kSubjectRequirement = 3;
constexpr std::uint32_t kSubjectResult = 4;

// Stage-local ABI facts for a stage-implemented stage. What each
// implementation owns is checked by the stage executor's closed switch.
void validate_stage_implementation(cugeo_geometry_cudf_program_stage const& stage, bool last) {
  if (std::ranges::find(abi::cugeo_geometry_cudf_stage_implementation_values, stage.implementation) ==
      abi::cugeo_geometry_cudf_stage_implementation_values.end()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "stage implementation");
  }
  if (std::ranges::find(abi::cugeo_geometry_cudf_stage_output_kind_values, stage.output_kind) ==
      abi::cugeo_geometry_cudf_stage_output_kind_values.end()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "stage output kind");
  }
  auto const result_implementation = stage.implementation == CUGEO_GEOMETRY_CUDF_IMPL_RESULT;
  if (result_implementation != (stage.output_kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT) ||
      result_implementation != last) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "terminal result stage");
  }
  if ((stage.flags & ~std::uint64_t{CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED}) != 0 ||
      (result_implementation && stage.flags != 0)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "stage flags");
  }
}

cugeo_geometry_cudf_program_operation const* literal_operand(std::span<cugeo_geometry_cudf_program_operation const> operations,
                                               std::span<cugeo_geometry_cudf_program_reference const> refs,
                                               std::size_t index) {
  if (index >= refs.size() || refs[index].kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE) return nullptr;
  auto const producer = std::find_if(operations.begin(), operations.end(), [&](auto const& literal) {
    return literal.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL && literal.subject_id == refs[index].id;
  });
  if (producer == operations.end() || producer->semantic_kind != CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL ||
      producer->nullable != 0 || producer->value_valid != 1 || producer->semantic_detail.size != 0) {
    return nullptr;
  }
  return &*producer;
}

}

bool program_call_value_types_valid(cugeo_geometry_cudf_program_operation const& operation,
                                    std::span<cugeo_geometry_cudf_semantic_record const> inputs) noexcept {
  return call_value_types_valid(operation, inputs);
}

ProgramPreflight validate_program_records(cugeo_geometry_cudf_program_desc const& descriptor,
                                          std::pmr::memory_resource* resource) {
  require_header(descriptor, "program descriptor ABI");
  require_reserved(descriptor.reserved, 4, "program descriptor reserved fields");
  if (std::memcmp(descriptor.contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "program contract digest");
  }
  if (descriptor.stage_count == 0 || descriptor.stage_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS ||
      descriptor.boundary_count != descriptor.stage_count || descriptor.operation_count == 0 ||
      descriptor.operation_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS || descriptor.semantic_count == 0 ||
      descriptor.stage_input_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS ||
      descriptor.field_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS ||
      descriptor.reference_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS ||
      descriptor.semantic_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS ||
      descriptor.demand_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "program record counts");
  }
  auto stages = records(descriptor.stages, descriptor.stage_count, "program stages");
  auto stage_inputs = records(descriptor.stage_inputs, descriptor.stage_input_count,
                              "program stage inputs");
  auto boundaries = records(descriptor.boundaries, descriptor.boundary_count,
                            "program boundaries");
  auto fields = records(descriptor.fields, descriptor.field_count, "program fields");
  auto operations = records(descriptor.operations, descriptor.operation_count,
                            "program operations");
  auto references = records(descriptor.references, descriptor.reference_count,
                            "program references");
  auto semantics = records(descriptor.semantics, descriptor.semantic_count,
                           "program semantics");
  auto demands = records(descriptor.demands, descriptor.demand_count, "program demands");
  for (auto const& pair : std::array<std::pair<cugeo_geometry_cudf_digest256 const*, char const*>, 5>{{
           {&descriptor.canonical_plan_digest, "canonical plan digest"},
           {&descriptor.declaration_digest, "declaration digest"},
           {&descriptor.physical_program_seal, "program seal"},
           {&descriptor.result_contract_digest, "result contract digest"},
           {&descriptor.required_backend_digest, "required backend digest"}}}) {
    require_digest(*pair.first, pair.second);
  }
  std::size_t text_total = 0;
  for (auto const& semantic : semantics) validate_semantic(semantic, text_total);
  // Field metadata is independent of stage cross-contracts.  Validate it
  // before boundary/value mapping so its own ABI and nullability statuses are
  // stable and match the canonical validator ordering.
  for (auto const& field : fields) {
    require_header(field, "program field ABI");
    require_reserved(field.reserved, 3, "program field reserved fields");
    if (field.reserved0 != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "program field reserved fields");
    }
    if (field.nullable > 1) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH, "program field nullability");
    }
    validate_logical_type_metadata(
        field.logical_type, field.decimal_precision, field.decimal_scale,
        field.time_unit, field.timestamp_adjusted_to_utc, field.type_digest,
        field.nullable, false, "program field type");
    if (!logical_type_layout_valid(field.logical_type, field.layout) ||
        (field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW
             ? field.geometry_type != 0 && !geoarrow_type_valid(field.geometry_type)
         : field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB
             ? !geoarrow_or_wkb_type_valid(field.geometry_type)
             : field.geometry_type != 0) ||
        !layout_srid_valid(field.layout, field.srid, field.srid_source)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "program field type");
    }
    add_text(text_total, field.name, CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES, "program field name");
  }
  std::uint64_t input_cursor = 0, operation_cursor = 0, semantic_cursor = 0, field_cursor = 0,
                reference_cursor = 0, demand_cursor = 0;
  unsigned result_count = 0;
  ReadBindingValidator read_bindings(resource);
  for (std::size_t index = 0; index < stages.size(); ++index) {
    auto const& stage = stages[index];
    auto const& boundary = boundaries[index];
    require_header(stage, "program stage ABI");
    validate_stage_implementation(stage, index + 1 == stages.size());
    if (stage.stage_id != index || stage.output_boundary_id != index ||
        stage.input_offset != input_cursor || stage.operation_offset != operation_cursor ||
        stage.operation_count == 0 ||
        stage.operation_count > descriptor.operation_count - operation_cursor) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "stage canonical partition");
    }
    // The RESULT stage owns exactly the program's Result operation.
    auto const result_stage = stage.implementation == CUGEO_GEOMETRY_CUDF_IMPL_RESULT;
    if (result_stage && stage.operation_count != 1) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "result stage operation count");
    }
    std::size_t input_begin{}, input_end{};
    if (!checked_range(stage.input_offset, stage.input_count, descriptor.stage_input_count,
                       input_begin, input_end)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "stage input range");
    }
    std::pmr::set<std::uint32_t> unique_inputs(resource);
    for (auto id : stage_inputs.subspan(input_begin, input_end - input_begin)) {
      if (id >= index || !unique_inputs.insert(id).second) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "stage dependency topology");
      }
    }
    input_cursor += stage.input_count;
    if (stage.demand_offset != demand_cursor) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "stage demand partition");
    }
    if (stage.demand_count > descriptor.demand_count - demand_cursor) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "stage demand range");
    }
    demand_cursor += stage.demand_count;

    require_header(boundary, "program boundary ABI");
    require_reserved(boundary.reserved, 4, "program boundary reserved fields");
    require_digest(boundary.domain_digest, "boundary domain digest");
    if (boundary.boundary_id != index || boundary.field_offset != field_cursor ||
        boundary.semantic_offset != semantic_cursor ||
        !enum_between(boundary.domain_kind, CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR, CUGEO_GEOMETRY_CUDF_BOUNDARY_JOIN_PAIRS) ||
        !enum_between(boundary.residency, CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST, CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA) ||
        !enum_between(boundary.ordering, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED, CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "boundary canonical partition");
    }
    std::size_t boundary_sem_begin{}, boundary_sem_end{}, field_begin{}, field_end{};
    if (!checked_range(boundary.semantic_offset, boundary.semantic_count,
                       descriptor.semantic_count, boundary_sem_begin, boundary_sem_end) ||
        boundary.semantic_count == 0 ||
        !checked_range(boundary.field_offset, boundary.field_count, descriptor.field_count,
                       field_begin, field_end)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "boundary record range");
    }
    auto const& domain = semantics[boundary_sem_begin];
    if (domain.kind != CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "boundary domain record");
    }
    if ((boundary.domain_kind == CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR && boundary.field_count != 0) ||
        (boundary.domain_kind == CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS &&
         (domain.tag != CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS || domain.arguments[0] != boundary.domain0)) ||
        (boundary.domain_kind == CUGEO_GEOMETRY_CUDF_BOUNDARY_JOIN_PAIRS &&
         (domain.tag != CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS || boundary.field_count != 0))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "boundary domain contract");
    }
    auto boundary_records = semantics.subspan(boundary_sem_begin,
                                              boundary_sem_end - boundary_sem_begin);
    std::pmr::set<std::uint32_t> boundary_field_ids(resource);
    for (auto const& field : fields.subspan(field_begin, field_end - field_begin)) {
      if (!boundary_field_ids.insert(field.field_id).second) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "duplicate boundary field id");
      }
    }
    if (boundary.domain_kind == CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR) {
      std::size_t expected = domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR ? 2 : 1;
      if (boundary.domain0 != 0 || boundary.domain1 != 0 || boundary.domain2 != 0 ||
          boundary_records.size() != expected ||
          (domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR &&
           (boundary_records[1].kind != CUGEO_GEOMETRY_CUDF_RECORD_PAIR_POLICY ||
            !pair_policy_valid(domain, boundary_records[1])))) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "scalar boundary semantics");
      }
    } else if (boundary.domain_kind == CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS) {
      if (boundary.domain1 != 0 || boundary.domain2 != 0 || boundary_records.size() < 2 ||
          boundary_records[1].kind != CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "relation row identity");
      }
      auto const& row = boundary_records[1];
      std::size_t key_count = row.tag == CUGEO_GEOMETRY_CUDF_ROW_GROUP
                                  ? static_cast<std::size_t>(row.arguments[1]) : 0;
      if (boundary_records.size() != 2 + key_count) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "row identity keys");
      }
      for (std::size_t key = 0; key < key_count; ++key) {
        if (boundary_records[2 + key].kind != CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY_KEY ||
            boundary_records[2 + key].arguments[0] != key) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "row identity key order");
        }
      }
    } else if (boundary_records.size() != 3 ||
               domain.arguments[0] != boundary.domain0 ||
               domain.arguments[1] != boundary.domain1 ||
               domain.arguments[2] != boundary.domain2 ||
               boundary_records[1].kind != CUGEO_GEOMETRY_CUDF_RECORD_ROW_INDEX ||
               boundary_records[1].tag != CUGEO_GEOMETRY_CUDF_INDEX_ROLE_LEFT ||
               boundary_records[2].kind != CUGEO_GEOMETRY_CUDF_RECORD_ROW_INDEX ||
               boundary_records[2].tag != CUGEO_GEOMETRY_CUDF_INDEX_ROLE_RIGHT) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "join-pair boundary semantics");
    }
    semantic_cursor += boundary.semantic_count;
    field_cursor += boundary.field_count;

    for (std::uint64_t position = 0; position < stage.operation_count;
         ++position, ++operation_cursor) {
      auto const& operation = operations[static_cast<std::size_t>(operation_cursor)];
      require_header(operation, "program operation ABI");
      require_reserved(operation.reserved, 4, "program operation reserved fields");
      if (operation.flags != 0) throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "operation flags");
      if (!enum_between(operation.operation_kind, CUGEO_GEOMETRY_CUDF_OP_UNIT, CUGEO_GEOMETRY_CUDF_OP_WINDOW)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "operation kind");
      }
      if (operation.stage_id != index || operation.operation_index != position ||
          operation.semantic_offset != semantic_cursor || operation.semantic_count == 0) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "operation canonical partition");
      }
      if (result_stage && operation.operation_kind != CUGEO_GEOMETRY_CUDF_OP_RESULT) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "result stage operation kind");
      }
      if (operation.reference_offset != reference_cursor) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "operation reference partition");
      }
      require_digest(operation.semantic_digest, "operation semantic digest");
      if ((operation.logical_type != 0 && operation.nullable > 1) ||
          operation.value_valid > 1) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH, "operation Boolean field");
      }
      auto name_limit = operation.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_READ ||
                                operation.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER ||
                                operation.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL
                            ? CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES
                            : CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES;
      auto detail_limit = operation.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL
                              ? CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES
                              : CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES;
      add_text(text_total, operation.semantic_name, name_limit,
               "operation semantic name");
      add_text(text_total, operation.semantic_detail, detail_limit,
               "operation semantic detail");
      validate_operation_semantic(operation);
      std::size_t reference_begin{}, reference_end{}, operation_sem_begin{}, operation_sem_end{};
      if (!checked_range(operation.reference_offset, operation.reference_count,
                         descriptor.reference_count, reference_begin, reference_end) ||
          !checked_range(operation.semantic_offset, operation.semantic_count,
                         descriptor.semantic_count, operation_sem_begin, operation_sem_end)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "operation record range");
      }
      if (semantics[operation_sem_begin].kind != CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY ||
          semantics[operation_sem_begin].tag != operation.operation_kind) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "operation capability record");
      }
      validate_operation_fixed(operation);
      auto operation_references =
          references.subspan(reference_begin, reference_end - reference_begin);
      validate_operation_refs(operation, operation_references);
      auto const operation_records =
          semantics.subspan(operation_sem_begin, operation_sem_end - operation_sem_begin);
      validate_operation_records(operation, operation_records, operation_references);
      if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL &&
          (bytes_equal(operation.semantic_name, "spatial:x") ||
           bytes_equal(operation.semantic_name, "spatial:y")) &&
          !ordinate_argument_is_planar_point(operation_records)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "spatial ordinate argument profile");
      }
      if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL &&
          bytes_equal(operation.semantic_name, "spatial:buffer") && operation.input0 == 3) {
        auto const* const producer = literal_operand(operations, operation_references, 2);
        auto const q = bytes_equal(operation.semantic_detail, "geometry_float64_int32");
        if (producer == nullptr ||
            !(q ? producer->logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32 && producer->value_bits >= 1 &&
                      producer->value_bits <= 65536 && producer->semantic_name.size == 0
                : bytes_equal(operation.semantic_detail, "geometry_float64_text") &&
                      producer->logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && producer->value_bits == 0 &&
                      bytes_equal(producer->semantic_name, "invalid"))) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "Buffer option literal");
        }
      }
      if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL &&
          (bytes_equal(operation.semantic_name, "spatial:as_binary") ||
           bytes_equal(operation.semantic_name, "spatial:as_ewkb")) &&
          operation.input0 == 2) {
        auto const* const producer = literal_operand(operations, operation_references, 1);
        if (producer == nullptr || producer->logical_type != CUGEO_GEOMETRY_CUDF_TYPE_TEXT ||
            producer->value_bits != 0) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "WKB byte order literal");
        }
      }
      if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ) {
        read_bindings.validate(operation, operation_records,
                               stage.implementation == CUGEO_GEOMETRY_CUDF_IMPL_READ, boundary_records,
                               fields.subspan(field_begin, field_end - field_begin));
      }
      if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_RESULT) {
        ++result_count;
        if (operation_cursor + 1 != operations.size()) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "terminal result operation");
        }
      }
      reference_cursor += operation.reference_count;
      semantic_cursor += operation.semantic_count;
    }
  }
  if (input_cursor != descriptor.stage_input_count || demand_cursor != descriptor.demand_count ||
      operation_cursor != descriptor.operation_count ||
      semantic_cursor != descriptor.semantic_count || field_cursor != descriptor.field_count ||
      reference_cursor != descriptor.reference_count || result_count != 1) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "program canonical coverage");
  }
  for (auto const& reference : references) {
    require_header(reference, "program reference ABI");
    require_reserved(reference.reserved, 2, "program reference reserved fields");
    if (reference.flags != 0) throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "reference flags");
    if (!enum_between(reference.kind, CUGEO_GEOMETRY_CUDF_REF_RELATION, CUGEO_GEOMETRY_CUDF_REF_WINDOW)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "reference kind");
    }
  }
  for (auto const& term : demands) {
    require_header(term, "program demand ABI");
    require_reserved(term.reserved, 2, "program demand reserved fields");
    if (!enum_between(term.kind, CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, CUGEO_GEOMETRY_CUDF_DEMAND_VALUE) ||
        term.producer >= descriptor.operation_count || term.consumer >= descriptor.operation_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "program demand term");
    }
  }
  bind_demands(descriptor, resource);
  return {text_total, true};
}

ProgramPreflight validate_program(cugeo_geometry_cudf_context const& context,
                                  cugeo_geometry_cudf_program_desc const& descriptor,
                                  std::pmr::memory_resource* resource) {
  auto result = validate_program_records(descriptor, resource);
  if (!digest_equal(descriptor.required_backend_digest, context.backend_digest())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, "required backend digest");
  }
  return result;
}

}

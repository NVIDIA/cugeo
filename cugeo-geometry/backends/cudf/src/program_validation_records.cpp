// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "program_records.hpp"
#include "program_validation_support.hpp"
#include "semantic_identities.hpp"

#include "api_boundary.hpp"
#include "checked.hpp"
#include "date_trunc.hpp"
#include "geometry_literal_contract.hpp"
#include "logical_type_contract.hpp"
#include "read_binding_validation.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <compare>
#include <bit>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory_resource>
#include <optional>
#include <set>
#include <span>
#include <tuple>
#include <vector>

namespace cugeo::geometry::cudf::detail::program_validation {

namespace {
bool knn_selection_valid(cugeo_geometry_cudf_semantic_record const& record) {
  auto const& a = record.arguments;
  if (a[5] == CUGEO_GEOMETRY_CUDF_KNN_FIXED_K) {
    return a[0] > 0 && a[0] <= static_cast<std::uint64_t>(INT32_MAX) &&
           a[6] == 0 && a[7] == 0;
  }
  if (a[5] != CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM || a[0] != 0 || a[6] > 1) return false;
  auto const cutoff = std::bit_cast<double>(a[7]);
  return a[6] == 0 ? a[7] == 0 : std::isfinite(cutoff) && cutoff > 0;
}
}

void validate_operation_records(cugeo_geometry_cudf_program_operation const& operation,
                                std::span<cugeo_geometry_cudf_semantic_record const> records,
                                std::span<cugeo_geometry_cudf_program_reference const> references) {
  auto const& capability = records.front();
  if (capability.kind != CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY || capability.tag != operation.operation_kind ||
      !capability_cross_valid(operation, capability) ||
      ((capability.arguments[6] >> 16u) & 0xffu) !=
          (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_RESULT ? 1u : 2u)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "capability cross contract");
  }
  std::size_t inputs = static_cast<std::size_t>(capability.arguments[7] >> 32u);
  std::size_t outputs = static_cast<std::uint32_t>(capability.arguments[7]);
  if (inputs > records.size() - 1 || outputs > records.size() - 1 - inputs) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "capability value records");
  }
  for (std::size_t i = 0; i < inputs; ++i) {
    if (records[1 + i].kind != CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT || records[1 + i].arguments[0] != i)
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "capability input order");
  }
  for (std::size_t i = 0; i < outputs; ++i) {
    if (records[1 + inputs + i].kind != CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT ||
        records[1 + inputs + i].arguments[0] != i)
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "capability output order");
  }
  bool shape = false;
  switch (operation.operation_kind) {
    case CUGEO_GEOMETRY_CUDF_OP_UNIT: shape = inputs == 0 && outputs == 0; break;
    case CUGEO_GEOMETRY_CUDF_OP_READ: shape = inputs == 0; break;
    case CUGEO_GEOMETRY_CUDF_OP_PROJECT: shape = inputs == operation.input1; break;
    case CUGEO_GEOMETRY_CUDF_OP_FIELD: shape = inputs == 1 && outputs == 1; break;
    case CUGEO_GEOMETRY_CUDF_OP_LITERAL: case CUGEO_GEOMETRY_CUDF_OP_PARAMETER: shape = inputs == 0 && outputs == 1; break;
    case CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL: shape = inputs == operation.input0 && outputs == 1; break;
    case CUGEO_GEOMETRY_CUDF_OP_FILTER:
      shape = inputs >= 1 && records[inputs].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN; break;
    case CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN:
      shape = inputs >= 1 && records[inputs].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN; break;
    case CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN:
      shape = inputs == outputs + 2 && references.size() == 2 &&
              records[1 + outputs].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
              records[2 + outputs].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
      break;
    case CUGEO_GEOMETRY_CUDF_OP_AGGREGATE: {
      auto occurrence_count = std::count_if(references.begin(), references.end(), [](auto const& ref) {
        return ref.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE;
      });
      shape = inputs == static_cast<std::size_t>(occurrence_count) &&
              outputs == operation.input1 + operation.input2;
      break;
    }
    case CUGEO_GEOMETRY_CUDF_OP_SORT: case CUGEO_GEOMETRY_CUDF_OP_TOP_K:
      shape = references.size() == operation.input1 &&
              inputs == outputs + references.size() && outputs > 0;
      break;
    case CUGEO_GEOMETRY_CUDF_OP_LIMIT: shape = inputs == outputs; break;
    // The exact shape is checked with the record tail (validate_window_records).
    case CUGEO_GEOMETRY_CUDF_OP_WINDOW: shape = outputs > 0; break;
    case CUGEO_GEOMETRY_CUDF_OP_SCALARIZE: shape = inputs == 1 && outputs == 1; break;
    case CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION: shape = inputs == 0 && outputs == 0; break;
    case CUGEO_GEOMETRY_CUDF_OP_RESULT:
      shape = operation.input0 == CUGEO_GEOMETRY_CUDF_REF_RELATION ? inputs == outputs : inputs == 1 && outputs == 1;
      break;
    default: break;
  }
  if (!shape) throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "capability value shape");
  if ((operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL ||
       operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_PARAMETER ||
       operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL) &&
      !operation_value_contract_equal(operation, records[1 + inputs])) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "expression output value contract");
  }
  auto tail = records.subspan(1 + inputs + outputs);
  if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL) {
    // in_list is SQL three-valued: a NULL list item makes a miss NULL, a
    // match TRUE (src/stage_plan/stage_values.cpp folds the equalities with
    // NULL_LOGICAL_OR).
    bool expected_three_valued = bytes_equal(operation.semantic_name, "core:and") ||
                                 bytes_equal(operation.semantic_name, "core:or") ||
                                 bytes_equal(operation.semantic_name, "core:not") ||
                                 bytes_equal(operation.semantic_name, "core:is_null") ||
                                 bytes_equal(operation.semantic_name, "core:in_list") ||
                                 bytes_equal(operation.semantic_name, "core:not_distinct") ||
                                 bytes_equal(operation.semantic_name, "core:null_if") ||
                                 bytes_equal(operation.semantic_name, "core:case_when") ||
                                 bytes_equal(operation.semantic_name, "core:coalesce") ||
                                 bytes_equal(operation.semantic_name, "core:greatest") ||
                                 bytes_equal(operation.semantic_name, "core:least");
    if (!tail.empty())
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "scalar call tail contract");
    if (!call_value_types_valid(operation, records.subspan(1, inputs)))
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "scalar call type contract");
    if (bytes_equal(operation.semantic_name, "spatial:to_geography")) {
      auto const& source = records[1];
      auto const& result = records[1 + inputs];
      auto const srid = (source.geometry_flags & 2) != 0 ? 0
                          : source.geometry_srid == 0 ? 4326 : source.geometry_srid;
      if (source.geometry_family_mask != result.geometry_family_mask ||
          source.geometry_flags != result.geometry_flags || result.geometry_srid != srid)
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "geography construction facts");
    }
    if (capability.arguments[4] !=
        (expected_three_valued ? CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED
                              : CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT))
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "scalar call null contract");
  } else if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ) {
    if (tail.empty() || tail[0].kind != CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING ||
        tail[0].tag != 1 || tail[0].arguments[1] + 1 != tail.size()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "Read binding records");
    }
    for (std::size_t ordinal = 0; ordinal + 1 < tail.size(); ++ordinal) {
      auto const& field = tail[ordinal + 1];
      if (field.kind != CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD || field.tag != 1 ||
          field.arguments[0] != ordinal) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "Read field record order");
      }
    }
  } else if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN) {
    if (tail.size() != 1 || tail[0].kind != CUGEO_GEOMETRY_CUDF_RECORD_RELATIONAL_JOIN) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "join semantic record");
    }
    std::uint64_t extension = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE;
    if (tail[0].tag == CUGEO_GEOMETRY_CUDF_JOIN_LEFT) extension = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_RIGHT;
    if (tail[0].tag == CUGEO_GEOMETRY_CUDF_JOIN_RIGHT) extension = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_LEFT;
    if (tail[0].tag == CUGEO_GEOMETRY_CUDF_JOIN_FULL) extension = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_BOTH;
    if (tail[0].arguments[0] != extension || capability.arguments[3] != extension) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "join null extension");
    }
  } else if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_WINDOW) {
    validate_window_records(operation, records.subspan(1, inputs),
                            records.subspan(1 + inputs, outputs), tail, references);
  } else if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN) {
    if (tail.size() != 1 || tail[0].kind != CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN ||
        tail[0].tag != CUGEO_GEOMETRY_CUDF_KNN_DISTANCE_PLANAR || !knn_selection_valid(tail[0]) ||
        (tail[0].arguments[5] == CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM &&
         capability.arguments[4] != CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY) ||
        tail[0].arguments[1] != CUGEO_GEOMETRY_CUDF_JOIN_INNER ||
        tail[0].arguments[2] != CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE ||
        tail[0].arguments[3] != 1 || tail[0].arguments[4] != 1 ||
        capability.arguments[3] != CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "KNN semantic record");
    }
  } else if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_AGGREGATE) {
    std::size_t key_count = static_cast<std::size_t>(operation.input1);
    std::size_t aggregate_count = static_cast<std::size_t>(operation.input2);
    if (key_count > inputs || key_count > outputs || key_count > references.size() ||
        tail.size() != aggregate_count || (tail.empty() && key_count == 0)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "aggregate semantic records");
    }
    std::size_t ref_cursor = key_count;
    std::size_t input_cursor = key_count;
    for (std::size_t i = 0; i < tail.size(); ++i) {
      if (ref_cursor >= references.size() ||
          references[ref_cursor].kind != CUGEO_GEOMETRY_CUDF_REF_AGGREGATE) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "aggregate reference pairing");
      }
      auto const& aggregate_ref = references[ref_cursor++];
      auto const& aggregate = tail[i];
      auto const& output = records[1 + inputs + key_count + i];
      if (aggregate.arguments[0] != i) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "aggregate semantic order");
      }
      if (aggregate.kind == CUGEO_GEOMETRY_CUDF_RECORD_COUNT) {
        if (aggregate.arguments[1] != aggregate_ref.auxiliary ||
            (aggregate.arguments[1] != CUGEO_GEOMETRY_CUDF_COUNT_ROWS &&
             aggregate.arguments[2] != CUGEO_GEOMETRY_CUDF_COUNT_DIRECT) ||
            aggregate.arguments[3] != 0 || aggregate.arguments[4] != 1 ||
            output.arguments[1] != CUGEO_GEOMETRY_CUDF_TYPE_INT64 || output.arguments[2] != 0) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "aggregate count semantics");
        }
        if (aggregate.arguments[1] == CUGEO_GEOMETRY_CUDF_COUNT_VALID) {
          if (input_cursor >= inputs || ref_cursor >= references.size() ||
              references[ref_cursor].kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE) {
            throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "aggregate count value pairing");
          }
          ++input_cursor;
          ++ref_cursor;
        }
      } else if (aggregate.kind == CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE) {
        if (aggregate_ref.auxiliary != CUGEO_GEOMETRY_CUDF_AGGREGATE_AVERAGE || input_cursor >= inputs ||
            ref_cursor >= references.size() ||
            references[ref_cursor].kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE ||
            records[1 + input_cursor].arguments[1] != aggregate.arguments[1] ||
            output.arguments[1] != aggregate.arguments[2] || output.arguments[2] != 1 ||
            !bytes_equal(aggregate.text0, records[1 + input_cursor].text0) ||
            !bytes_equal(aggregate.text1, output.text0)) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "aggregate average value contract");
        }
        ++input_cursor;
        ++ref_cursor;
      } else if (aggregate.kind == CUGEO_GEOMETRY_CUDF_RECORD_AGGREGATE_VALUE) {
        if (aggregate_ref.auxiliary != aggregate.tag || input_cursor >= inputs ||
            ref_cursor >= references.size() ||
            references[ref_cursor].kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE ||
            records[1 + input_cursor].arguments[1] != aggregate.arguments[1] ||
            output.arguments[1] != aggregate.arguments[2] || output.arguments[2] != 1 ||
            !bytes_equal(aggregate.text0, records[1 + input_cursor].text0) ||
            !bytes_equal(aggregate.text1, output.text0)) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
                            "aggregate SUM/MIN/MAX value contract");
        }
        ++input_cursor;
        ++ref_cursor;
      } else if (aggregate.kind == CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY) {
        if (aggregate_ref.auxiliary != CUGEO_GEOMETRY_CUDF_AGGREGATE_COLLECT_GEOMETRY ||
            input_cursor >= inputs || ref_cursor >= references.size() ||
            references[ref_cursor].kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE ||
            records[1 + input_cursor].arguments[1] != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY ||
            output.arguments[1] != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY || output.arguments[2] != 1 ||
            !bytes_equal(aggregate.text0, records[1 + input_cursor].text0) ||
            !bytes_equal(aggregate.text1, output.text0)) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
                            "aggregate CollectGeometry value contract");
        }
        ++input_cursor;
        ++ref_cursor;
      } else if (aggregate.kind == CUGEO_GEOMETRY_CUDF_RECORD_UNION_GEOMETRY) {
        if (aggregate_ref.auxiliary != CUGEO_GEOMETRY_CUDF_AGGREGATE_UNION_GEOMETRY ||
            input_cursor >= inputs || ref_cursor >= references.size() ||
            references[ref_cursor].kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE ||
            records[1 + input_cursor].arguments[1] != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY ||
            output.arguments[1] != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY || output.arguments[2] != 1 ||
            !bytes_equal(aggregate.text0, records[1 + input_cursor].text0) ||
            !bytes_equal(aggregate.text1, output.text0)) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
                            "aggregate UnionGeometry value contract");
        }
        ++input_cursor;
        ++ref_cursor;
      } else {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "aggregate semantic kind");
      }
    }
    for (std::size_t i = 0; i < key_count; ++i) {
      if (!value_equal(records[1 + i], records[1 + inputs + i]))
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "aggregate key value contract");
    }
    if (input_cursor != inputs || ref_cursor != references.size()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "aggregate value consumption");
    }
  } else if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION) {
    std::size_t cursor = 0;
    for (auto const& ref : references) {
      if (cursor + 3 > tail.size() || tail[cursor].kind != CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT ||
          tail[cursor].arguments[0] != ref.id ||
          tail[cursor + 1].kind != CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND ||
          tail[cursor + 1].tag != CUGEO_GEOMETRY_CUDF_REQUIREMENT_SUBJECT ||
          tail[cursor + 2].kind != CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "requirement semantic sequence");
      }
      auto const& requirement = tail[cursor];
      auto const& subject = tail[cursor + 1];
      auto const& domain = tail[cursor + 2];
      bool canonical = requirement.arguments[6] == 1
                           ? subject.arguments[0] == 2 &&
                                 subject.arguments[1] == requirement.arguments[7]
                           : (domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS ||
                              (domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR && domain.arguments[2] == 1)) &&
                                 subject.arguments[0] == 3 &&
                                 subject.arguments[1] == domain.arguments[0];
      if (!canonical) throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "requirement subject");
      cursor += 3;
      if (domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR) {
        if (cursor >= tail.size() || tail[cursor].kind != CUGEO_GEOMETRY_CUDF_RECORD_PAIR_POLICY ||
            !pair_policy_valid(domain, tail[cursor])) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "requirement pair policy");
        }
        ++cursor;
      }
      std::size_t operands = 0;
      while (cursor < tail.size() && tail[cursor].kind == CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND &&
             tail[cursor].tag == CUGEO_GEOMETRY_CUDF_REQUIREMENT_GUARD_OPERAND) {
        if (tail[cursor].arguments[0] != operands++)
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "requirement operands");
        ++cursor;
      }
      if ((requirement.arguments[3] == CUGEO_GEOMETRY_CUDF_GUARD_ALWAYS && operands != 0) ||
          (requirement.arguments[3] == CUGEO_GEOMETRY_CUDF_GUARD_OPERANDS_NON_NULL && operands == 0)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "requirement guard operands");
      }
      for (std::uint64_t ordinal = 0; ordinal < requirement.arguments[5]; ++ordinal) {
        if (cursor >= tail.size() || tail[cursor].kind != CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND ||
            tail[cursor].tag < CUGEO_GEOMETRY_CUDF_DEPENDENCY_INPUT ||
            tail[cursor].tag > CUGEO_GEOMETRY_CUDF_DEPENDENCY_HOST || tail[cursor].arguments[0] != ordinal) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "requirement dependencies");
        }
        ++cursor;
      }
    }
    if (cursor != tail.size()) throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "requirement coverage");
  } else if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_RESULT) {
    if (tail.empty() || tail[0].kind != CUGEO_GEOMETRY_CUDF_RECORD_RESULT ||
        tail[0].tag != CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT || bytes_empty(tail[0].text0) ||
        bytes_empty(tail[0].text1)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "result contract record");
    }
    std::size_t cursor = 1;
    if (tail[0].arguments[1] == 1) {
      if (cursor >= tail.size() || tail[cursor].kind != CUGEO_GEOMETRY_CUDF_RECORD_RESULT ||
          tail[cursor].tag != CUGEO_GEOMETRY_CUDF_RESULT_RESTORATION)
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "result restoration");
      ++cursor;
    }
    if (operation.input0 == CUGEO_GEOMETRY_CUDF_REF_RELATION) {
      if (tail[0].arguments[0] != CUGEO_GEOMETRY_CUDF_SHAPE_RELATION || cursor != tail.size())
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "relation result contract");
    } else {
      if (cursor >= tail.size() || tail[cursor].kind != CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "expression result domain");
      }
      auto const& domain = tail[cursor++];
      if (domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR) {
        if (cursor >= tail.size() || tail[cursor].kind != CUGEO_GEOMETRY_CUDF_RECORD_PAIR_POLICY ||
            !pair_policy_valid(domain, tail[cursor]))
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "result pair policy");
        ++cursor;
      }
      bool shape_domain_valid =
          (tail[0].arguments[0] == CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR && domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR) ||
          (tail[0].arguments[0] == CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR && domain.tag != CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR);
      if (!shape_domain_valid ||
          cursor >= tail.size() || tail[cursor].kind != CUGEO_GEOMETRY_CUDF_RECORD_NULL_CONVERSION ||
          inputs != 1 || outputs != 1)
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "result null conversion");
      auto const& conversion = tail[cursor++];
      auto const& input = records[1];
      auto const& output = records[1 + inputs];
      bool conversion_valid = conversion.tag == CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_PRESERVE
                                  ? capability.arguments[4] == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY &&
                                        value_equal(input, output)
                                  : conversion.tag == CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_FALSE &&
                                        capability.arguments[4] == CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED &&
                                        input.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
                                        output.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
                                        output.arguments[2] == 0 &&
                                        input.arguments[3] == output.arguments[3] &&
                                        input.arguments[4] == output.arguments[4];
      if (!conversion_valid || cursor != tail.size())
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "result null conversion contract");
    }
  } else if (!tail.empty()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "unexpected operation semantic tail");
  }
}

void validate_semantic(cugeo_geometry_cudf_semantic_record const& record, std::size_t& text_total) {
  require_header(record, "semantic record ABI");
  if (record.flags != 0 || record.reserved0 != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "semantic record flags");
  }
  require_reserved(record.reserved, 2, "semantic record reserved fields");
  bool const value_record = record.kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT || record.kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT;
  bool const read_field = record.kind == CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD;
  if ((!value_record && !read_field && record.geometry_family_mask != 0) ||
      (record.geometry_family_mask == 0 && (record.geometry_srid != 0 || record.geometry_flags != 0)))
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "semantic geometry facts");
  add_text(text_total, record.text0, CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES, "semantic text0");
  add_text(text_total, record.text1, CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES, "semantic text1");
  if (!enum_between(record.kind, CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN,
                    CUGEO_GEOMETRY_CUDF_RECORD_UNION_GEOMETRY) ||
      record.tag == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "semantic record kind/tag");
  }
  bool valid = false;
  switch (record.kind) {
    case CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN:
      valid = enum_between(record.tag, CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR, CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR) &&
              bytes_empty(record.text0) && bytes_empty(record.text1);
      if (valid && record.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR) valid = args_zero(record);
      if (valid && record.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS) valid = args_zero(record, 1);
      if (valid && record.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS) valid = args_zero(record, 3);
      if (valid && record.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR) {
        valid = record.arguments[2] <= 1 && record.arguments[3] <= 1 &&
                (record.arguments[2] != 0 || record.arguments[0] == 0) &&
                (record.arguments[3] != 0 || record.arguments[1] == 0) && args_zero(record, 4);
      }
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_PAIR_POLICY:
      valid = enum_between(record.tag, CUGEO_GEOMETRY_CUDF_PAIR_SCALAR_SCALAR, CUGEO_GEOMETRY_CUDF_PAIR_DECLARATIVE) &&
              args_zero(record, 2) && bytes_empty(record.text1);
      if (valid && (record.tag == CUGEO_GEOMETRY_CUDF_PAIR_SCALAR_BROADCAST ||
                    record.tag == CUGEO_GEOMETRY_CUDF_PAIR_SINGLETON_BROADCAST)) {
        valid = (record.arguments[0] == CUGEO_GEOMETRY_CUDF_SIDE_LEFT ||
                 record.arguments[0] == CUGEO_GEOMETRY_CUDF_SIDE_RIGHT) &&
                record.arguments[1] == 0 && bytes_empty(record.text0);
      } else if (valid && record.tag == CUGEO_GEOMETRY_CUDF_PAIR_EXTERNAL) {
        valid = record.arguments[0] == 0 && record.arguments[1] == 0 &&
                !bytes_empty(record.text0);
      } else if (valid && record.tag == CUGEO_GEOMETRY_CUDF_PAIR_DECLARATIVE) {
        valid = record.arguments[0] == 0 && record.arguments[1] > 0 &&
                !bytes_empty(record.text0);
      } else if (valid) {
        valid = record.arguments[0] == 0 && record.arguments[1] == 0 &&
                bytes_empty(record.text0);
      }
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY:
      valid = enum_between(record.tag, CUGEO_GEOMETRY_CUDF_ROW_UNIT, CUGEO_GEOMETRY_CUDF_ROW_SCALARIZE);
      if (valid && (record.tag == CUGEO_GEOMETRY_CUDF_ROW_UNIT || record.tag == CUGEO_GEOMETRY_CUDF_ROW_PRESERVE ||
                    record.tag == CUGEO_GEOMETRY_CUDF_ROW_SCALARIZE))
        valid = args_zero(record, 1) && bytes_empty(record.text0) && bytes_empty(record.text1);
      else if (valid && record.tag == CUGEO_GEOMETRY_CUDF_ROW_SOURCE)
        valid = args_zero(record, 1) && !bytes_empty(record.text0) && !bytes_empty(record.text1);
      else if (valid && record.tag == CUGEO_GEOMETRY_CUDF_ROW_JOIN)
        valid = record.arguments[2] <= 1 && args_zero(record, 3) &&
                bytes_empty(record.text0) && bytes_empty(record.text1);
      else if (valid)
        valid = args_zero(record, 2) && bytes_empty(record.text0) && bytes_empty(record.text1);
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY_KEY:
      valid = record.tag == 1 && args_zero(record, 2) && bytes_empty(record.text0) &&
              bytes_empty(record.text1);
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_ROW_INDEX: {
      std::uint64_t representable = 0;
      if (record.arguments[0] == CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED32) representable = UINT32_MAX;
      if (record.arguments[0] == CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED64) representable = UINT64_MAX;
      if (record.arguments[0] == CUGEO_GEOMETRY_CUDF_INDEX_SIGNED32) representable = INT32_MAX;
      if (record.arguments[0] == CUGEO_GEOMETRY_CUDF_INDEX_SIGNED64) representable = INT64_MAX;
      valid = enum_between(record.tag, CUGEO_GEOMETRY_CUDF_INDEX_ROLE_LEFT, CUGEO_GEOMETRY_CUDF_INDEX_ROLE_RIGHT) &&
              record.arguments[0] >= CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED32 &&
              record.arguments[0] <= CUGEO_GEOMETRY_CUDF_INDEX_SIGNED64 && record.arguments[3] <= 1 &&
              record.arguments[4] <= 1 && args_zero(record, 5) &&
              bytes_empty(record.text0) && bytes_empty(record.text1) &&
              record.arguments[1] <= representable &&
              (record.arguments[3] == 1 || record.arguments[2] == 0) &&
              (record.arguments[3] == 0 || record.arguments[2] <= representable) &&
              ((record.arguments[3] == 1) ==
               (record.arguments[2] > record.arguments[1]));
      break;
    }
    case CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY: {
      auto device = record.arguments[6] & 0xffu;
      auto pinned = (record.arguments[6] >> 8u) & 0xffu;
      auto output = (record.arguments[6] >> 16u) & 0xffu;
      valid = enum_between(record.tag, CUGEO_GEOMETRY_CUDF_OP_UNIT, CUGEO_GEOMETRY_CUDF_OP_WINDOW) &&
              record.arguments[0] >= 1 && record.arguments[0] <= 4 &&
              record.arguments[1] >= CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED &&
              record.arguments[1] <= CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS &&
              record.arguments[2] >= 1 && record.arguments[2] <= CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SCALARIZE &&
              record.arguments[4] >= 1 && record.arguments[4] <= CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST &&
              record.arguments[5] >= 1 && record.arguments[5] <= 2 &&
              device >= 1 && device <= 3 && pinned >= 1 && pinned <= 2 &&
              output >= 1 && output <= 2 && (record.arguments[6] >> 24u) == 0 &&
              ((record.arguments[2] == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_JOIN &&
                record.arguments[3] >= CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE &&
                record.arguments[3] <= CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_BOTH) ||
               (record.arguments[2] != CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_JOIN && record.arguments[3] == 0)) &&
              bytes_empty(record.text0) && bytes_empty(record.text1);
      break;
    }
    case CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT:
    case CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT: {
      auto const packed_time = record.arguments[7];
      valid = record.tag == 2 && record.arguments[1] >= CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
              record.arguments[1] <= CUGEO_GEOMETRY_CUDF_TYPE_DATE && record.arguments[2] <= 1 &&
              (record.arguments[3] == CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST ||
               record.arguments[3] == CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA) &&
              logical_type_layout_valid(static_cast<std::uint32_t>(record.arguments[1]),
                                        static_cast<std::uint32_t>(record.arguments[4])) &&
              record.arguments[5] <= UINT32_MAX && record.arguments[6] <= UINT32_MAX &&
              lower_hex_digest(record.text0) && bytes_empty(record.text1) &&
              canonical_geometry_record_valid(record, digest_from_lower_hex(record.text0));
      if (valid) {
        validate_logical_type_metadata(
            static_cast<std::uint32_t>(record.arguments[1]),
            static_cast<std::int32_t>(
                static_cast<std::uint32_t>(record.arguments[5])),
            static_cast<std::int32_t>(
                static_cast<std::uint32_t>(record.arguments[6])),
            static_cast<std::uint32_t>(packed_time),
            static_cast<std::uint32_t>(packed_time >> 32u),
            digest_from_lower_hex(record.text0),
            static_cast<std::uint32_t>(record.arguments[2]), false,
            "semantic value logical type metadata");
      }
      break;
    }
    case CUGEO_GEOMETRY_CUDF_RECORD_RELATIONAL_JOIN:
      valid = enum_between(record.tag, CUGEO_GEOMETRY_CUDF_JOIN_INNER, CUGEO_GEOMETRY_CUDF_JOIN_ANTI) &&
              record.arguments[0] >= CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE &&
              record.arguments[0] <= CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_BOTH && args_zero(record, 1) &&
              bytes_empty(record.text0) && bytes_empty(record.text1);
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_COUNT:
      valid = record.tag == 1 && record.arguments[1] >= CUGEO_GEOMETRY_CUDF_COUNT_ROWS &&
              record.arguments[1] <= CUGEO_GEOMETRY_CUDF_COUNT_VALID &&
              record.arguments[2] >= CUGEO_GEOMETRY_CUDF_COUNT_DIRECT &&
              record.arguments[2] <= CUGEO_GEOMETRY_CUDF_COUNT_SIGNED_I64_ONES &&
              record.arguments[3] <= 1 &&
              record.arguments[4] == CUGEO_GEOMETRY_CUDF_OVERFLOW_ERROR_BEFORE_I64_WRAP && args_zero(record, 5) &&
              bytes_empty(record.text0) && bytes_empty(record.text1);
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE: {
      bool const decimal = (record.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL ||
                            record.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) &&
                           record.arguments[2] == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC &&
                           record.arguments[3] == CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_NUMERIC_DIVISION &&
                           record.arguments[4] == CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_ARBITRARY_PRECISION;
      bool const duration = record.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_DURATION &&
                            record.arguments[2] == CUGEO_GEOMETRY_CUDF_TYPE_DURATION &&
                            record.arguments[3] ==
                                CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_INTERVAL_MICROSECOND_DIVISION &&
                            record.arguments[4] ==
                                CUGEO_GEOMETRY_CUDF_AVERAGE_ERROR_BEFORE_MICROSECOND_WRAP;
      bool const float8 = record.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
                          record.arguments[2] == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
                          (record.arguments[3] == CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8 ||
                           record.arguments[3] == CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8) &&
                          record.arguments[4] == CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_FLOAT8_FINITE_OVERFLOW;
      // PostgreSQL avg(int4/int8) is numeric division, like avg(numeric).
      bool const integer = (record.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ||
                            record.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_INT64) &&
                           record.arguments[2] == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC &&
                           record.arguments[3] == CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_NUMERIC_DIVISION &&
                           record.arguments[4] == CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_ARBITRARY_PRECISION;
      valid = record.tag == 1 && (decimal || duration || float8 || integer) &&
              record.arguments[5] == 1 &&
              record.arguments[6] == 1 && record.arguments[7] == 0 &&
              lower_hex_digest(record.text0) && lower_hex_digest(record.text1);
      break;
    }
    case CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY:
      valid = record.tag == 1 && record.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
              record.arguments[2] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
              record.arguments[3] == 1 && record.arguments[4] == 1 &&
              record.arguments[5] == 1 && record.arguments[6] == 1 &&
              record.arguments[7] == 0 && lower_hex_digest(record.text0) &&
              lower_hex_digest(record.text1);
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_UNION_GEOMETRY:
      valid = record.tag == 1 && record.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
              record.arguments[2] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
              record.arguments[3] == 1 && record.arguments[4] == 1 &&
              record.arguments[5] == 0 && record.arguments[6] == 0 &&
              record.arguments[7] == 0 && lower_hex_digest(record.text0) &&
              lower_hex_digest(record.text1);
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_AGGREGATE_VALUE: {
      // SUM (exact, overflow error) and MIN/MAX (result type = input type).
      auto const argument = record.arguments[1];
      auto const result = record.arguments[2];
      bool types = false;
      if (record.tag == CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM) {
        types = ((argument == CUGEO_GEOMETRY_CUDF_TYPE_INT32 && result == CUGEO_GEOMETRY_CUDF_TYPE_INT64) ||
                 (argument == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && result == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) ||
                 (argument == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && result == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) ||
                 (argument == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && result == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) ||
                 (argument == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC && result == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) ||
                 (argument == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && result == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) ||
                 (argument == CUGEO_GEOMETRY_CUDF_TYPE_DURATION && result == CUGEO_GEOMETRY_CUDF_TYPE_DURATION)) &&
                record.arguments[3] == CUGEO_GEOMETRY_CUDF_OVERFLOW_ERROR_BEFORE_I64_WRAP;
      } else if (record.tag == CUGEO_GEOMETRY_CUDF_AGGREGATE_MIN ||
                 record.tag == CUGEO_GEOMETRY_CUDF_AGGREGATE_MAX) {
        types = argument == result && record.arguments[3] == 0 &&
                (argument == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN || argument == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ||
                 argument == CUGEO_GEOMETRY_CUDF_TYPE_INT64 ||
                 argument == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 || argument == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL ||
                 argument == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC || argument == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP ||
                 argument == CUGEO_GEOMETRY_CUDF_TYPE_DURATION || argument == CUGEO_GEOMETRY_CUDF_TYPE_DATE ||
                 argument == CUGEO_GEOMETRY_CUDF_TYPE_TEXT || argument == CUGEO_GEOMETRY_CUDF_TYPE_BINARY);
      }
      valid = types && record.arguments[4] == 1 && record.arguments[5] == 1 &&
              record.arguments[6] == 0 && record.arguments[7] == 0 &&
              lower_hex_digest(record.text0) && lower_hex_digest(record.text1);
      break;
    }
    case CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION:
      valid = window_record_valid(record);
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN:
      valid = record.tag == CUGEO_GEOMETRY_CUDF_KNN_DISTANCE_PLANAR && knn_selection_valid(record) &&
              record.arguments[1] == CUGEO_GEOMETRY_CUDF_JOIN_INNER &&
              record.arguments[2] == CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE &&
              record.arguments[3] == 1 && record.arguments[4] == 1 &&
              bytes_empty(record.text0) && bytes_empty(record.text1);
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT:
      valid = record.tag >= CUGEO_GEOMETRY_CUDF_REQUIREMENT_COMPATIBLE_CRS &&
              record.tag <= CUGEO_GEOMETRY_CUDF_REQUIREMENT_LENGTH_ONE && record.arguments[2] == 0 &&
              ((record.tag == CUGEO_GEOMETRY_CUDF_REQUIREMENT_LENGTH_ONE &&
                (record.arguments[1] == CUGEO_GEOMETRY_CUDF_SIDE_LEFT || record.arguments[1] == CUGEO_GEOMETRY_CUDF_SIDE_RIGHT)) ||
               (record.tag != CUGEO_GEOMETRY_CUDF_REQUIREMENT_LENGTH_ONE && record.arguments[1] == 0)) &&
              (record.arguments[3] == CUGEO_GEOMETRY_CUDF_GUARD_ALWAYS ||
               record.arguments[3] == CUGEO_GEOMETRY_CUDF_GUARD_OPERANDS_NON_NULL) &&
              (record.arguments[4] == CUGEO_GEOMETRY_CUDF_ERROR_DESCRIPTOR_BINDING ||
               record.arguments[4] == CUGEO_GEOMETRY_CUDF_ERROR_OPERATION_BODY) &&
              record.arguments[6] <= 1 &&
              (record.arguments[6] == 1 || record.arguments[7] == 0) &&
              ((record.tag == CUGEO_GEOMETRY_CUDF_REQUIREMENT_INTERPRETATION && !bytes_empty(record.text0)) ||
               (record.tag != CUGEO_GEOMETRY_CUDF_REQUIREMENT_INTERPRETATION && bytes_empty(record.text0))) &&
              bytes_equal(record.text1, kSemanticProfileDigest.data());
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND:
      if (record.tag == CUGEO_GEOMETRY_CUDF_REQUIREMENT_GUARD_OPERAND)
        valid = args_zero(record, 2) && bytes_empty(record.text0) && bytes_empty(record.text1);
      else if (record.tag == CUGEO_GEOMETRY_CUDF_REQUIREMENT_SUBJECT)
        valid = record.arguments[0] >= 1 && record.arguments[0] <= 4 && args_zero(record, 2) &&
                (record.arguments[0] != 4 || record.arguments[1] == 0) &&
                ((record.arguments[0] == 4 && !bytes_empty(record.text0)) ||
                 (record.arguments[0] != 4 && bytes_empty(record.text0))) &&
                bytes_empty(record.text1);
      else if (record.tag == CUGEO_GEOMETRY_CUDF_DEPENDENCY_INPUT || record.tag == CUGEO_GEOMETRY_CUDF_DEPENDENCY_PAIRING ||
               record.tag == CUGEO_GEOMETRY_CUDF_DEPENDENCY_PARAMETER || record.tag == CUGEO_GEOMETRY_CUDF_DEPENDENCY_HOST)
        valid = args_zero(record, 1) && !bytes_empty(record.text0) && bytes_empty(record.text1);
      else if (record.tag == CUGEO_GEOMETRY_CUDF_DEPENDENCY_FIELD)
        valid = args_zero(record, 2) && bytes_empty(record.text0) && bytes_empty(record.text1);
      else if (record.tag == CUGEO_GEOMETRY_CUDF_DEPENDENCY_INTERPRETATION)
        valid = args_zero(record, 2) && !bytes_empty(record.text0) && bytes_empty(record.text1);
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_RESULT:
      valid = (record.tag == CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT && record.arguments[0] >= CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR &&
               record.arguments[0] <= CUGEO_GEOMETRY_CUDF_SHAPE_RELATION && record.arguments[1] <= 1 &&
               args_zero(record, 2) && !bytes_empty(record.text0) && !bytes_empty(record.text1)) ||
              (record.tag == CUGEO_GEOMETRY_CUDF_RESULT_RESTORATION && args_zero(record) &&
               !bytes_empty(record.text0) && bytes_empty(record.text1));
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_NULL_CONVERSION:
      valid = enum_between(record.tag, CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_PRESERVE,
                           CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_FALSE) && args_zero(record) &&
              bytes_empty(record.text0) && bytes_empty(record.text1);
      break;
    case CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING: {
      auto expected = read_source_contract_digest(record.arguments[0], record.text0,
                                                  record.text1);
      valid = record.tag == 1 &&
              record.arguments[0] >= CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR &&
              record.arguments[0] <= CUGEO_GEOMETRY_CUDF_SHAPE_RELATION &&
              record.arguments[1] <= CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS &&
              args_zero(record, 6) && !bytes_empty(record.text0) &&
              !bytes_empty(record.text1) &&
              digest_equal(digest_from_words_le(record.arguments + 2), expected);
      break;
    }
    case CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD:
      valid = record.tag == 1 && record.arguments[1] <= UINT32_MAX &&
              record.arguments[2] <= UINT32_MAX && record.arguments[7] <= CUGEO_GEOMETRY_CUDF_READ_DECODE_POINT_XY &&
              (record.geometry_family_mask == 0 || record.geometry_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT ||
               record.geometry_family_mask == CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION) &&
              record.geometry_srid == 0 && record.geometry_flags == 0 &&
              digest_nonzero(digest_from_words_le(record.arguments + 3)) &&
              bytes_empty(record.text0) && bytes_empty(record.text1);
      break;
    default: break;
  }
  if (!valid) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "semantic record payload");
}

}

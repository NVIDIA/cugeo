// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "logical_type_contract.hpp"
#include "program_execution_schema.hpp"

#include "api_boundary.hpp"
#include "geometry_literal_contract.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <utility>

namespace cugeo::geometry::cudf::detail {
namespace {

struct RangeLess final {
  std::pmr::vector<std::uint8_t> const* text{};

  bool operator()(ProgramExecutionTextRange left,
                  ProgramExecutionTextRange right) const noexcept {
    auto const common = std::min(left.size, right.size);
    for (std::size_t index = 0; index < common; ++index) {
      auto const a = (*text)[left.offset + index];
      auto const b = (*text)[right.offset + index];
      if (a != b) return a < b;
    }
    return left.size < right.size;
  }
};

std::uint8_t lower_hex_nibble(std::uint8_t value) {
  if (value >= '0' && value <= '9') return value - '0';
  if (value >= 'a' && value <= 'f') return value - 'a' + 10;
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                    "validated execution value type digest");
}

cugeo_geometry_cudf_digest256 value_type_digest(cugeo_geometry_cudf_bytes value) {
  if (value.data == nullptr || value.size != 64) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "validated execution value type digest");
  }
  cugeo_geometry_cudf_digest256 result{};
  for (std::size_t index = 0; index < sizeof(result.bytes); ++index) {
    result.bytes[index] = static_cast<std::uint8_t>(
        (lower_hex_nibble(value.data[index * 2]) << 4u) |
        lower_hex_nibble(value.data[index * 2 + 1]));
  }
  return result;
}

bool produces_occurrence(std::uint32_t operation_kind) noexcept {
  return operation_kind == CUGEO_GEOMETRY_CUDF_OP_FIELD ||
         operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL ||
         operation_kind == CUGEO_GEOMETRY_CUDF_OP_PARAMETER ||
         operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
}

}

ProgramExecutionSchema::ProgramExecutionSchema(
    std::pmr::memory_resource* resource, cugeo_geometry_cudf_program_desc const& descriptor)
    : parameters_(resource), result_fields_(resource), operations_(resource),
      geometry_literals_(resource), date_trunc_calls_(resource), text_(resource),
      result_contract_digest_(descriptor.result_contract_digest),
      physical_program_seal_(descriptor.physical_program_seal) {
  if (resource == nullptr || descriptor.operation_count == 0 ||
      descriptor.operations == nullptr || descriptor.stages == nullptr ||
      descriptor.boundaries == nullptr || descriptor.semantics == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "validated execution schema inputs");
  }

  parameters_.reserve(static_cast<std::size_t>(descriptor.operation_count));
  operations_.reserve(static_cast<std::size_t>(descriptor.operation_count));
  geometry_literals_.reserve(static_cast<std::size_t>(descriptor.operation_count));
  date_trunc_calls_.reserve(static_cast<std::size_t>(descriptor.operation_count));
  std::pmr::map<ProgramExecutionTextRange, std::size_t, RangeLess> parameter_names(
      RangeLess{&text_}, resource);
  std::size_t result_count{};

  for (std::size_t index = 0;
       index < static_cast<std::size_t>(descriptor.operation_count); ++index) {
    auto const& operation = descriptor.operations[index];
    if (operation.stage_id >= descriptor.stage_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "execution operation stage");
    }
    auto const& stage = descriptor.stages[operation.stage_id];
    if (stage.output_boundary_id >= descriptor.boundary_count ||
        operation.semantic_offset >= descriptor.semantic_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "execution operation records");
    }
    auto const& capability = descriptor.semantics[operation.semantic_offset];
    auto const semantic_name = append(operation.semantic_name);
    auto const semantic_detail = append(operation.semantic_detail);
    operations_.push_back(
        {operation.stage_id, operation.operation_index, operation.operation_kind,
         operation.semantic_kind, operation.logical_type, operation.nullable,
         operation.value_valid, operation.value_bits,
         operation.decimal_precision, operation.decimal_scale,
         operation.time_unit, operation.timestamp_adjusted_to_utc,
         operation.type_digest, semantic_name, semantic_detail,
         stage.output_boundary_id,
         operation.subject_id, operation.input0,
         operation.input1, operation.input2,
         static_cast<std::uint32_t>(capability.arguments[0]),
         static_cast<std::uint32_t>(capability.arguments[1]),
         static_cast<std::uint32_t>(capability.arguments[2]),
         operation.semantic_digest});

    if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL &&
        operation.semantic_name.size == sizeof("core:date_trunc") - 1 &&
        std::memcmp(operation.semantic_name.data, "core:date_trunc",
                    sizeof("core:date_trunc") - 1) == 0) {
      auto const reference_begin =
          static_cast<std::size_t>(operation.reference_offset);
      auto const reference_count =
          static_cast<std::size_t>(operation.reference_count);
      auto const semantic_begin =
          static_cast<std::size_t>(operation.semantic_offset);
      auto const semantic_count =
          static_cast<std::size_t>(operation.semantic_count);
      if (reference_count != 2 ||
          reference_begin + reference_count > descriptor.reference_count ||
          semantic_begin + semantic_count > descriptor.semantic_count) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "validated DateTrunc descriptor extents");
      }
      auto const references = std::span{descriptor.references + reference_begin,
                                        reference_count};
      std::array<std::size_t, 2> producers{descriptor.operation_count,
                                           descriptor.operation_count};
      for (std::size_t producer_index = 0;
           producer_index < static_cast<std::size_t>(descriptor.operation_count);
           ++producer_index) {
        if (!produces_occurrence(
                descriptor.operations[producer_index].operation_kind)) {
          continue;
        }
        for (std::size_t operand = 0; operand < references.size(); ++operand) {
          if (descriptor.operations[producer_index].subject_id ==
              references[operand].id) {
            if (producers[operand] != descriptor.operation_count) {
              throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                                "validated DateTrunc producer uniqueness");
            }
            producers[operand] = producer_index;
          }
        }
      }
      if (producers[0] == descriptor.operation_count ||
          producers[1] == descriptor.operation_count) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "validated DateTrunc producers");
      }
      auto const records = std::span{descriptor.semantics + semantic_begin,
                                     semantic_count};
      auto const admitted = admit_date_trunc_operation(
          operation, descriptor.operations[producers[0]],
          descriptor.operations[producers[1]], references, records);
      // Record validation is shape-only; the unit vocabulary and the
      // timestamp contract are first checked here.
      if (!admitted.ok()) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "DateTrunc unit or timestamp contract");
      }
      date_trunc_calls_.push_back(
          {index, producers[0], producers[1], admitted.operation});
    }

    // A NULL Geometry literal carries no WKT and no geometry contract.
    if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL &&
        operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && operation.value_valid != 0) {
      auto const contract = parse_geometry_wkt_literal(operation.semantic_name);
      if (!contract.has_value()) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "validated GeometryWkt execution schema");
      }
      geometry_literals_.push_back(
          {index, operation.subject_id, contract->family_mask, contract->axes,
           contract->srid, operation.type_digest, semantic_name});
    }

    if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_PARAMETER) {
      auto const [found, inserted] =
          parameter_names.emplace(semantic_name, parameters_.size());
      operations_.back().parameter_index = found->second;
      if (!inserted) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
                          "duplicate program parameter name");
      }
      parameters_.push_back({index, operation.subject_id, operation.logical_type,
                             operation.nullable, semantic_name});
      continue;
    }
    if (operation.operation_kind != CUGEO_GEOMETRY_CUDF_OP_RESULT) continue;
    if (++result_count != 1 || index + 1 != descriptor.operation_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "terminal execution result");
    }

    auto const& boundary = descriptor.boundaries[stage.output_boundary_id];
    auto const input_values = static_cast<std::size_t>(capability.arguments[7] >> 32u);
    auto const output_values = static_cast<std::size_t>(
        static_cast<std::uint32_t>(capability.arguments[7]));
    auto const tail_index = static_cast<std::size_t>(operation.semantic_offset) + 1 +
                            input_values + output_values;
    if (tail_index >= descriptor.semantic_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "execution result tail");
    }
    auto const& contract = descriptor.semantics[tail_index];
    if (contract.kind != CUGEO_GEOMETRY_CUDF_RECORD_RESULT ||
        contract.tag != CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "execution result contract");
    }

    result_.operation_index = index;
    result_.shape = static_cast<std::uint32_t>(contract.arguments[0]);
    result_.boundary_kind = boundary.domain_kind;
    result_.boundary_ordering = boundary.ordering;
    if (boundary.semantic_offset >= descriptor.semantic_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "execution result domain");
    }
    auto const& boundary_domain =
        descriptor.semantics[boundary.semantic_offset];
    result_.domain_kind = boundary_domain.tag;
    result_.domain0 = boundary.domain0;
    result_.domain1 = boundary.domain1;
    result_.domain2 = boundary.domain2;
    result_.source_subject_id = operation.subject_id;
    result_.source_kind = static_cast<std::uint32_t>(operation.input0);
    result_.row_behavior = static_cast<std::uint32_t>(capability.arguments[2]);
    if (boundary.domain_kind == CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS) {
      if (boundary.semantic_count < 2 ||
          boundary.semantic_offset + 1 >= descriptor.semantic_count) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "execution result row identity");
      }
      auto const& row = descriptor.semantics[boundary.semantic_offset + 1];
      result_.row_identity_kind = row.tag;
      result_.row_identity0 = row.arguments[0];
      result_.row_identity1 = row.arguments[1];
      result_.row_identity2 = row.arguments[2];
    }
    result_.multiplicity = append(contract.text0);
    result_.ordering = append(contract.text1);

    std::size_t cursor = tail_index + 1;
    if (contract.arguments[1] == 1) {
      if (cursor >= descriptor.semantic_count) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "execution result restoration");
      }
      result_.restoration = append(descriptor.semantics[cursor++].text0);
    }
    if (operation.input0 != CUGEO_GEOMETRY_CUDF_REF_RELATION) {
      if (cursor >= descriptor.semantic_count || output_values != 1) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "execution scalar result records");
      }
      auto const& output = descriptor.semantics[
          static_cast<std::size_t>(operation.semantic_offset) + 1 + input_values];
      result_.scalar_value = {
          static_cast<std::uint32_t>(output.arguments[1]),
          static_cast<std::uint32_t>(output.arguments[2]),
          static_cast<std::uint32_t>(output.arguments[4]),
          static_cast<std::int32_t>(static_cast<std::uint32_t>(output.arguments[5])),
          static_cast<std::int32_t>(static_cast<std::uint32_t>(output.arguments[6])),
          static_cast<std::uint32_t>(output.arguments[7]),
          static_cast<std::uint32_t>(output.arguments[7] >> 32u),
          value_type_digest(output.text0)};
      auto const& domain = descriptor.semantics[cursor++];
      if (domain.kind != CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "execution scalar result domain");
      }
      if (domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR) {
        if (cursor >= descriptor.semantic_count ||
            descriptor.semantics[cursor].kind != CUGEO_GEOMETRY_CUDF_RECORD_PAIR_POLICY) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                            "execution scalar result pair policy");
        }
        ++cursor;
      }
      if (cursor >= descriptor.semantic_count) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "execution scalar result null conversion");
      }
      auto const& conversion = descriptor.semantics[cursor++];
      if (conversion.kind != CUGEO_GEOMETRY_CUDF_RECORD_NULL_CONVERSION) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "execution scalar result semantics");
      }
      result_.domain0 = domain.arguments[0];
      result_.domain1 = domain.arguments[1];
      result_.domain2 = domain.arguments[2];
      result_.domain_kind = domain.tag;
      result_.null_conversion = conversion.tag;
    }

    if (boundary.field_offset > descriptor.field_count ||
        boundary.field_count > descriptor.field_count - boundary.field_offset) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "execution result fields");
    }
    result_fields_.reserve(static_cast<std::size_t>(boundary.field_count));
    for (std::size_t ordinal = 0;
         ordinal < static_cast<std::size_t>(boundary.field_count); ++ordinal) {
      auto const& field = descriptor.fields[boundary.field_offset + ordinal];
      auto crs_state = std::uint32_t{CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE};
      if (spatial_logical_type(field.logical_type)) {
        crs_state = field.srid == 0 ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL : CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER;
        for (std::uint64_t i = 0; i < descriptor.semantic_count; ++i) {
          auto const& value = descriptor.semantics[i];
          if ((value.kind != CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT && value.kind != CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT) ||
              value.geometry_family_mask == 0) continue;
          auto const digest = value_type_digest(value.text0);
          if (std::memcmp(digest.bytes, field.type_digest.bytes, sizeof(digest.bytes)) != 0) continue;
          crs_state = (value.geometry_flags & 2) != 0 ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL
              : field.srid == 0 ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE : CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER;
          break;
        }
      }
      result_fields_.push_back({field.field_id, field.logical_type, field.nullable,
                                field.layout, append(field.name),
                                field.type_digest, field.decimal_precision,
                                field.decimal_scale, field.time_unit,
                                field.timestamp_adjusted_to_utc, field.geometry_type,
                                field.srid, field.srid_source, crs_state});
    }
  }

  if (result_count != 1) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "missing execution result");
  }
}

ProgramExecutionTextRange ProgramExecutionSchema::append(cugeo_geometry_cudf_bytes value) {
  ProgramExecutionTextRange result{text_.size(),
                                   static_cast<std::size_t>(value.size)};
  if (value.size != 0) {
    text_.insert(text_.end(), value.data,
                 value.data + static_cast<std::size_t>(value.size));
  }
  return result;
}

std::span<std::uint8_t const> ProgramExecutionSchema::text(
    ProgramExecutionTextRange range) const noexcept {
  if (range.offset > text_.size() || range.size > text_.size() - range.offset ||
      range.size == 0) {
    return {};
  }
  return {text_.data() + range.offset, range.size};
}

}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <string.h>
#pragma once

#include "logical_type_contract.hpp"
#include "sha256.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <array>
#include <algorithm>
#include <cstdint>
#include <span>
#include <string_view>

namespace cugeo::geometry::cudf::test {

inline cugeo_geometry_cudf_digest256 digest(std::uint8_t byte) {
  cugeo_geometry_cudf_digest256 value{};
  value.bytes[0] = byte;
  return value;
}

inline cugeo_geometry_cudf_digest256 const& fixture_type_digest(std::uint32_t logical_type,
                                                  std::uint32_t nullable) {
  static auto const digests = [] {
    std::array<cugeo_geometry_cudf_digest256, (CUGEO_GEOMETRY_CUDF_TYPE_DURATION + 1) * 2> values{};
    for (std::size_t index = 0; index < values.size(); ++index) {
      values[index].bytes[0] = static_cast<std::uint8_t>(0x40 + index);
      values[index].bytes[1] = static_cast<std::uint8_t>(index);
      auto const logical_type = static_cast<std::uint32_t>(index / 2);
      auto const nullable = static_cast<std::uint32_t>(index % 2);
      std::int32_t precision{};
      std::int32_t scale{};
      std::uint32_t time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE;
      std::uint32_t adjusted = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
      if (logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) {
        precision = 15;
        scale = 5;
      } else if (logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP) {
        time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
        adjusted = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
      } else if (logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DURATION) {
        time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
      }
      if (auto const canonical =
              cugeo::geometry::cudf::detail::canonical_value_type_digest(
                  logical_type, precision, scale, time_unit, adjusted,
                  nullable)) {
        values[index] = *canonical;
      }
    }
    return values;
  }();
  return digests[logical_type * 2 + nullable];
}

inline cugeo_geometry_cudf_bytes fixture_type_digest_text(std::uint32_t logical_type,
                                            std::uint32_t nullable) {
  static auto const encoded = [] {
    std::array<std::array<std::uint8_t, 64>, (CUGEO_GEOMETRY_CUDF_TYPE_DURATION + 1) * 2> values{};
    constexpr char digits[] = "0123456789abcdef";
    for (std::size_t index = 0; index < values.size(); ++index) {
      auto const& digest = fixture_type_digest(static_cast<std::uint32_t>(index / 2),
                                               static_cast<std::uint32_t>(index % 2));
      for (std::size_t byte = 0; byte < 32; ++byte) {
        values[index][byte * 2] = digits[digest.bytes[byte] >> 4u];
        values[index][byte * 2 + 1] = digits[digest.bytes[byte] & 0x0fu];
      }
    }
    return values;
  }();
  auto const& value = encoded[logical_type * 2 + nullable];
  return {value.data(), value.size()};
}

inline void set_value_contract(cugeo_geometry_cudf_semantic_record& record,
                               std::array<std::uint8_t, 64>& encoded_digest,
                               std::uint32_t kind, std::uint32_t ordinal,
                               std::uint32_t logical_type, std::uint32_t nullable,
                               std::uint32_t layout,
                               cugeo_geometry_cudf_digest256 const& type_digest,
                               std::int32_t decimal_precision = 0,
                               std::int32_t decimal_scale = 0,
                               std::uint32_t time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
                               std::uint32_t timestamp_adjusted_to_utc =
                                 CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE) {
  constexpr char digits[] = "0123456789abcdef";
  for (std::size_t index = 0; index < 32; ++index) {
    encoded_digest[index * 2] = digits[type_digest.bytes[index] >> 4u];
    encoded_digest[index * 2 + 1] = digits[type_digest.bytes[index] & 0x0fu];
  }
  record.kind = kind;
  record.tag = 2;
  record.arguments[0] = ordinal;
  record.arguments[1] = logical_type;
  record.arguments[2] = nullable;
  record.arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
  record.arguments[4] = layout;
  record.arguments[5] = static_cast<std::uint32_t>(decimal_precision);
  record.arguments[6] = static_cast<std::uint32_t>(decimal_scale);
  record.arguments[7] =
    (static_cast<std::uint64_t>(timestamp_adjusted_to_utc) << 32u) | time_unit;
  record.text0 = {encoded_digest.data(), encoded_digest.size()};
}

inline cugeo_geometry_cudf_bytes bytes(char const* data, std::size_t size) {
  return {reinterpret_cast<std::uint8_t const*>(data), size};
}

inline void hash_u64_le(cugeo::geometry::cudf::detail::Sha256& hash, std::uint64_t value) {
  std::array<std::uint8_t, 8> encoded{};
  for (unsigned byte = 0; byte < encoded.size(); ++byte) {
    encoded[byte] = static_cast<std::uint8_t>(value >> (byte * 8u));
  }
  hash.update(encoded.data(), encoded.size());
}

inline cugeo_geometry_cudf_digest256 read_source_contract_digest(std::uint64_t shape,
                                                   cugeo_geometry_cudf_bytes input,
                                                   cugeo_geometry_cudf_bytes row_domain) {
  cugeo::geometry::cudf::detail::Sha256 hash;
  constexpr char domain[] = "spatial-execution/read-source-contract";
  hash.update(domain, sizeof(domain));
  hash_u64_le(hash, shape);
  hash_u64_le(hash, input.size);
  if (input.size != 0) hash.update(input.data, static_cast<std::size_t>(input.size));
  hash_u64_le(hash, row_domain.size);
  if (row_domain.size != 0) {
    hash.update(row_domain.data, static_cast<std::size_t>(row_domain.size));
  }
  return hash.finish();
}

inline void store_digest_words(std::uint64_t* destination,
                               cugeo_geometry_cudf_digest256 const& value) {
  for (std::size_t word = 0; word < 4; ++word) {
    std::uint64_t encoded{};
    for (unsigned byte = 0; byte < 8; ++byte) {
      encoded |= std::uint64_t{value.bytes[word * 8 + byte]} << (byte * 8u);
    }
    destination[word] = encoded;
  }
}

inline void set_read_binding(cugeo_geometry_cudf_semantic_record* records, std::uint64_t shape,
                             cugeo_geometry_cudf_bytes input, cugeo_geometry_cudf_bytes row_domain,
                             std::span<cugeo_geometry_cudf_program_field const> fields) {
  records[0].kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING;
  records[0].tag = 1;
  records[0].arguments[0] = shape;
  records[0].arguments[1] = fields.size();
  auto contract = read_source_contract_digest(shape, input, row_domain);
  store_digest_words(records[0].arguments + 2, contract);
  records[0].text0 = input;
  records[0].text1 = row_domain;
  for (std::size_t ordinal = 0; ordinal < fields.size(); ++ordinal) {
    auto& record = records[1 + ordinal];
    record.kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD;
    record.tag = 1;
    record.arguments[0] = ordinal;
    record.arguments[1] = fields[ordinal].field_id;
    record.arguments[2] = fields[ordinal].field_id;
    store_digest_words(record.arguments + 3, fields[ordinal].type_digest);
  }
}

// One operation per stage: Read stages READ, the terminal Result stage RESULT,
// every other stage PROJECT. Record validation does not pair implementations
// with operation kinds; the stage executor does.
inline void assign_single_operation_stages(
    std::span<cugeo_geometry_cudf_program_stage> stages,
    std::span<cugeo_geometry_cudf_program_operation const> operations) {
  for (std::size_t index = 0; index < stages.size(); ++index) {
    auto const kind = operations[index].operation_kind;
    stages[index].implementation = kind == CUGEO_GEOMETRY_CUDF_OP_READ     ? CUGEO_GEOMETRY_CUDF_IMPL_READ
                                   : kind == CUGEO_GEOMETRY_CUDF_OP_RESULT ? CUGEO_GEOMETRY_CUDF_IMPL_RESULT
                                                             : CUGEO_GEOMETRY_CUDF_IMPL_PROJECT;
    stages[index].output_kind =
        kind == CUGEO_GEOMETRY_CUDF_OP_RESULT ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT : CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS;
  }
}

struct UnitProgramFixture {
  std::array<char, 79> contract{};
  std::array<char, 11> seal{};
  std::array<cugeo_geometry_cudf_program_stage, 2> stages{};
  std::array<std::uint32_t, 1> stage_inputs{{0}};
  std::array<cugeo_geometry_cudf_program_boundary, 2> boundaries{};
  std::array<cugeo_geometry_cudf_program_operation, 2> operations{};
  std::array<cugeo_geometry_cudf_semantic_record, 7> semantics{};
  cugeo_geometry_cudf_program_desc descriptor{};
  cugeo_geometry_cudf_digest256 backend{digest(0x22)};

  UnitProgramFixture() {
    static constexpr std::string_view contract_text =
        "original row occurrences; grouping and NULL extension follow relation contracts";
    static constexpr std::string_view order_text = "unspecified";
    std::copy(contract_text.begin(), contract_text.end(), contract.begin());
    std::copy(order_text.begin(), order_text.end(), seal.begin());
    stages[0] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
    stages[0].stage_id = 0;
    stages[0].output_boundary_id = 0;
    stages[0].operation_count = 1;
    stages[1] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
    stages[1].stage_id = 1;
    stages[1].output_boundary_id = 1;
    stages[1].input_count = 1;
    stages[1].operation_offset = 1;
    stages[1].operation_count = 1;

    boundaries[0] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
    boundaries[0].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[0].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    boundaries[0].ordering = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    boundaries[0].semantic_count = 2;
    boundaries[0].domain_digest = digest(0x31);
    boundaries[1] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
    boundaries[1].boundary_id = 1;
    boundaries[1].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[1].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    boundaries[1].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[1].semantic_offset = 3;
    boundaries[1].semantic_count = 2;
    boundaries[1].domain_digest = digest(0x32);

    operations[0] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
    operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_UNIT;
    operations[0].semantic_digest = digest(0x41);
    operations[0].semantic_offset = 2;
    operations[0].semantic_count = 1;
    operations[1] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
    operations[1].stage_id = 1;
    operations[1].operation_kind = CUGEO_GEOMETRY_CUDF_OP_RESULT;
    operations[1].input0 = CUGEO_GEOMETRY_CUDF_REF_RELATION;
    operations[1].semantic_digest = digest(0x42);
    operations[1].semantic_offset = 5;
    operations[1].semantic_count = 2;

    for (auto& record : semantics) record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    semantics[0].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
    semantics[0].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
    semantics[1].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
    semantics[1].tag = CUGEO_GEOMETRY_CUDF_ROW_UNIT;
    semantics[2].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
    semantics[2].tag = CUGEO_GEOMETRY_CUDF_OP_UNIT;
    semantics[2].arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
    semantics[2].arguments[1] = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    semantics[2].arguments[2] = CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_UNIT;
    semantics[2].arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_NOT_APPLICABLE;
    semantics[2].arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
    semantics[2].arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_EXPLICIT_QUERY |
                                (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_PROCESS_ENVELOPE} << 8) |
                                (std::uint64_t{CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM} << 16);
    semantics[3].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
    semantics[3].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
    semantics[4].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
    semantics[4].tag = CUGEO_GEOMETRY_CUDF_ROW_UNIT;
    semantics[5].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
    semantics[5].tag = CUGEO_GEOMETRY_CUDF_OP_RESULT;
    semantics[5].arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
    semantics[5].arguments[1] = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    semantics[5].arguments[2] = CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT;
    semantics[5].arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY;
    semantics[5].arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
    semantics[5].arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_EXPLICIT_QUERY |
                                (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_PROCESS_ENVELOPE} << 8) |
                                (std::uint64_t{CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM} << 16);
    semantics[6].kind = CUGEO_GEOMETRY_CUDF_RECORD_RESULT;
    semantics[6].tag = CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT;
    semantics[6].arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    semantics[6].text0 = bytes(contract.data(), contract.size());
    semantics[6].text1 = bytes(seal.data(), seal.size());

    descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_desc);
    memcpy(descriptor.contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64);

    descriptor.stage_count = stages.size();
    descriptor.stages = stages.data();
    descriptor.stage_input_count = stage_inputs.size();
    descriptor.stage_inputs = stage_inputs.data();
    descriptor.boundary_count = boundaries.size();
    descriptor.boundaries = boundaries.data();
    descriptor.operation_count = operations.size();
    descriptor.operations = operations.data();
    descriptor.semantic_count = semantics.size();
    descriptor.semantics = semantics.data();
    descriptor.canonical_plan_digest = digest(0x61);
    descriptor.declaration_digest = digest(0x62);
    descriptor.physical_program_seal = digest(0x64);
    descriptor.result_contract_digest = digest(0x65);
    descriptor.required_backend_digest = backend;
    assign_single_operation_stages(stages, operations);
  }
};

// A fully valid expression program with one relation field, two occurrence
// inputs, references, and every owned text location exercised by program copy.
struct ExpressionProgramFixture {
  std::array<char, 5> source{{'i','n','p','u','t'}};
  std::array<char, 4> row_domain{{'r','o','w','s'}};
  std::array<char, 5> field_name{{'v','a','l','u','e'}};
  std::array<char, 5> parameter_name{{'l','i','m','i','t'}};
  std::array<char, 10> call_name{{'c','o','r','e',':','e','q','u','a','l'}};
  std::array<char, 5> call_detail{{'i','n','t','3','2'}};
  std::array<char, 8> contract{{'c','o','n','t','r','a','c','t'}};
  std::array<char, 4> seal{{'s','e','a','l'}};
  std::array<cugeo_geometry_cudf_program_stage, 5> stages{};
  std::array<std::uint32_t, 6> stage_inputs{{0, 0, 0, 1, 2, 3}};
  std::array<cugeo_geometry_cudf_program_boundary, 5> boundaries{};
  std::array<cugeo_geometry_cudf_program_field, 1> fields{};
  std::array<cugeo_geometry_cudf_program_operation, 5> operations{};
  std::array<cugeo_geometry_cudf_program_reference, 2> references{};
  std::array<cugeo_geometry_cudf_semantic_record, 25> semantics{};
  cugeo_geometry_cudf_program_desc descriptor{};
  cugeo_geometry_cudf_digest256 backend{digest(0x22)};

  ExpressionProgramFixture() {
    for (std::size_t i = 0; i < stages.size(); ++i) {
      stages[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stages[i].stage_id = static_cast<std::uint32_t>(i);
      stages[i].output_boundary_id = static_cast<std::uint32_t>(i);
      stages[i].operation_offset = i;
      stages[i].operation_count = 1;
    }
    stages[1].input_count = 1;
    stages[2].input_offset = 1; stages[2].input_count = 1;
    stages[3].input_offset = 2; stages[3].input_count = 3;
    stages[4].input_offset = 5; stages[4].input_count = 1;

    for (std::size_t i = 0; i < boundaries.size(); ++i) {
      boundaries[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundaries[i].boundary_id = static_cast<std::uint32_t>(i);
      boundaries[i].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      boundaries[i].domain_digest = digest(static_cast<std::uint8_t>(0x30 + i));
    }
    boundaries[0].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[0].ordering = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    boundaries[0].domain0 = 10;
    boundaries[0].field_count = 1;
    boundaries[0].semantic_count = 2;
    boundaries[1].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR;
    boundaries[1].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[1].field_offset = 1;
    boundaries[1].semantic_offset = 6;
    boundaries[1].semantic_count = 1;
    boundaries[2] = boundaries[1];
    boundaries[2].boundary_id = 2;
    boundaries[2].semantic_offset = 10;
    boundaries[2].domain_digest = digest(0x32);
    boundaries[3] = boundaries[1];
    boundaries[3].boundary_id = 3;
    boundaries[3].semantic_offset = 13;
    boundaries[3].domain_digest = digest(0x33);
    boundaries[4] = boundaries[1];
    boundaries[4].boundary_id = 4;
    boundaries[4].semantic_offset = 18;
    boundaries[4].domain_digest = digest(0x34);

    fields[0] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
    fields[0].field_id = 100;
    fields[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
    fields[0].nullable = 1;
    fields[0].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
    fields[0].name = bytes(field_name.data(), field_name.size());
    fields[0].type_digest = fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);

    for (std::size_t i = 0; i < operations.size(); ++i) {
      operations[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
      operations[i].stage_id = static_cast<std::uint32_t>(i);
      operations[i].semantic_digest = digest(static_cast<std::uint8_t>(0x50 + i));
    }
    operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
    operations[0].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
    operations[0].semantic_name = bytes(source.data(), source.size());
    operations[0].subject_id = 10;
    operations[0].semantic_offset = 2;
    operations[0].semantic_count = 4;
    operations[1].operation_kind = CUGEO_GEOMETRY_CUDF_OP_FIELD;
    operations[1].subject_id = 20;
    operations[1].input0 = 100;
    operations[1].semantic_offset = 7;
    operations[1].semantic_count = 3;
    operations[2].operation_kind = CUGEO_GEOMETRY_CUDF_OP_PARAMETER;
    operations[2].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER;
    operations[2].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
    operations[2].semantic_name = bytes(parameter_name.data(), parameter_name.size());
    operations[2].subject_id = 21;
    operations[2].semantic_offset = 11;
    operations[2].semantic_count = 2;
    operations[3].operation_kind = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
    operations[3].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL;
    operations[3].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    operations[3].nullable = 1;
    operations[3].semantic_name = bytes(call_name.data(), call_name.size());
    operations[3].semantic_detail = bytes(call_detail.data(), call_detail.size());
    operations[3].subject_id = 22;
    operations[3].input0 = 2;
    operations[3].reference_count = 2;
    operations[3].semantic_offset = 14;
    operations[3].semantic_count = 4;
    operations[4].operation_kind = CUGEO_GEOMETRY_CUDF_OP_RESULT;
    operations[4].input0 = CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE;
    operations[4].subject_id = 22;
    operations[4].reference_offset = 2;
    operations[4].semantic_offset = 19;
    operations[4].semantic_count = 6;
    for (auto& operation : operations) {
      if (operation.logical_type != 0) {
        operation.type_digest = fixture_type_digest(operation.logical_type,
                                                    operation.nullable);
      }
    }

    references[0] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_reference);
    references[0].kind = CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE; references[0].id = 20;
    references[1] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_reference);
    references[1].kind = CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE; references[1].id = 21;

    for (auto& record : semantics) record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    auto domain_rows = [&](std::size_t i) {
      semantics[i].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
      semantics[i].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      semantics[i].arguments[0] = 10;
    };
    auto capability = [&](std::size_t i, std::uint32_t operation, std::uint64_t domain,
                          std::uint64_t ordering, std::uint64_t row, std::uint64_t nulls,
                          std::uint32_t inputs, std::uint32_t outputs, bool caller = false) {
      semantics[i].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
      semantics[i].tag = operation;
      semantics[i].arguments[0] = domain;
      semantics[i].arguments[1] = ordering;
      semantics[i].arguments[2] = row;
      semantics[i].arguments[4] = nulls;
      semantics[i].arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
      semantics[i].arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE |
          (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE} << 8) |
          (std::uint64_t{caller ? CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM
                                : CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM} << 16);
      semantics[i].arguments[7] = (std::uint64_t{inputs} << 32) | outputs;
    };
    auto value = [&](std::size_t i, std::uint32_t kind, std::uint64_t ordinal,
                     std::uint32_t type, std::uint32_t nullable) {
      semantics[i].kind = kind; semantics[i].tag = 2;
      semantics[i].arguments[0] = ordinal;
      semantics[i].arguments[1] = type;
      semantics[i].arguments[2] = nullable;
      semantics[i].arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      semantics[i].arguments[4] = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      semantics[i].text0 = fixture_type_digest_text(type, nullable);
    };

    domain_rows(0);
    semantics[1].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
    semantics[1].tag = CUGEO_GEOMETRY_CUDF_ROW_SOURCE;
    semantics[1].arguments[0] = 10;
    semantics[1].text0 = bytes(source.data(), source.size());
    semantics[1].text1 = bytes(row_domain.data(), row_domain.size());
    capability(2, CUGEO_GEOMETRY_CUDF_OP_READ, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 0, 1);
    value(3, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    set_read_binding(semantics.data() + 4, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
                     bytes(source.data(), source.size()),
                     bytes(row_domain.data(), row_domain.size()), fields);
    domain_rows(6);
    capability(7, CUGEO_GEOMETRY_CUDF_OP_FIELD, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 1, 1);
    value(8, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    value(9, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    domain_rows(10);
    capability(11, CUGEO_GEOMETRY_CUDF_OP_PARAMETER, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 0, 1);
    value(12, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 0);
    domain_rows(13);
    capability(14, CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN, CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT, 2, 1);
    value(15, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    value(16, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 1, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 0);
    value(17, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, 1);
    domain_rows(18);
    capability(19, CUGEO_GEOMETRY_CUDF_OP_RESULT, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 1, 1, true);
    value(20, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, 1);
    value(21, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, 1);
    semantics[22].kind = CUGEO_GEOMETRY_CUDF_RECORD_RESULT;
    semantics[22].tag = CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT;
    semantics[22].arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR;
    semantics[22].text0 = bytes(contract.data(), contract.size());
    semantics[22].text1 = bytes(seal.data(), seal.size());
    domain_rows(23);
    semantics[24].kind = CUGEO_GEOMETRY_CUDF_RECORD_NULL_CONVERSION;
    semantics[24].tag = CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_PRESERVE;

    descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_desc);
    memcpy(descriptor.contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64);

    descriptor.stage_count = stages.size(); descriptor.stages = stages.data();
    descriptor.stage_input_count = stage_inputs.size(); descriptor.stage_inputs = stage_inputs.data();
    descriptor.boundary_count = boundaries.size(); descriptor.boundaries = boundaries.data();
    descriptor.field_count = fields.size(); descriptor.fields = fields.data();
    descriptor.operation_count = operations.size(); descriptor.operations = operations.data();
    descriptor.reference_count = references.size(); descriptor.references = references.data();
    descriptor.semantic_count = semantics.size(); descriptor.semantics = semantics.data();
    descriptor.canonical_plan_digest = digest(0x71);
    descriptor.declaration_digest = digest(0x72);
    descriptor.physical_program_seal = digest(0x74);
    descriptor.result_contract_digest = digest(0x75);
    descriptor.required_backend_digest = backend;
    assign_single_operation_stages(stages, operations);
  }
};

struct AggregateProgramFixture {
  std::array<char, 5> source{{'i','n','p','u','t'}};
  std::array<char, 4> row_domain{{'r','o','w','s'}};
  std::array<char, 5> input_name{{'v','a','l','u','e'}};
  std::array<char, 4> rows_name{{'r','o','w','s'}};
  std::array<char, 5> valid_name{{'v','a','l','i','d'}};
  std::array<char, 8> contract{{'c','o','n','t','r','a','c','t'}};
  std::array<char, 4> seal{{'s','e','a','l'}};
  std::array<cugeo_geometry_cudf_program_stage, 4> stages{};
  std::array<std::uint32_t, 4> stage_inputs{{0, 0, 1, 2}};
  std::array<cugeo_geometry_cudf_program_boundary, 4> boundaries{};
  std::array<cugeo_geometry_cudf_program_field, 5> fields{};
  std::array<cugeo_geometry_cudf_program_operation, 4> operations{};
  std::array<cugeo_geometry_cudf_program_reference, 3> references{};
  std::array<cugeo_geometry_cudf_semantic_record, 26> semantics{};
  cugeo_geometry_cudf_program_desc descriptor{};
  cugeo_geometry_cudf_digest256 backend{digest(0x22)};

  AggregateProgramFixture() {
    for (std::size_t i = 0; i < stages.size(); ++i) {
      stages[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stages[i].stage_id = static_cast<std::uint32_t>(i);
      stages[i].output_boundary_id = static_cast<std::uint32_t>(i);
      stages[i].operation_offset = i;
      stages[i].operation_count = 1;
    }
    stages[1].input_count = 1;
    stages[2].input_offset = 1; stages[2].input_count = 2;
    stages[3].input_offset = 3; stages[3].input_count = 1;

    for (std::size_t i = 0; i < boundaries.size(); ++i) {
      boundaries[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundaries[i].boundary_id = static_cast<std::uint32_t>(i);
      boundaries[i].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      boundaries[i].domain_digest = digest(static_cast<std::uint8_t>(0x30 + i));
    }
    boundaries[0].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[0].ordering = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    boundaries[0].domain0 = 10; boundaries[0].field_count = 1;
    boundaries[0].semantic_count = 2;
    boundaries[1].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR;
    boundaries[1].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[1].field_offset = 1;
    boundaries[1].semantic_offset = 6; boundaries[1].semantic_count = 1;
    boundaries[2].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[2].ordering = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    boundaries[2].domain0 = 11; boundaries[2].field_offset = 1; boundaries[2].field_count = 2;
    boundaries[2].semantic_offset = 10; boundaries[2].semantic_count = 2;
    boundaries[3].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[3].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[3].domain0 = 11; boundaries[3].field_offset = 3; boundaries[3].field_count = 2;
    boundaries[3].semantic_offset = 18; boundaries[3].semantic_count = 2;

    auto set_field = [&](std::size_t index, std::uint32_t id, std::uint32_t type,
                         std::uint32_t nullable, cugeo_geometry_cudf_bytes name) {
      fields[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
      fields[index].field_id = id; fields[index].logical_type = type;
      fields[index].nullable = nullable; fields[index].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      fields[index].name = name;
      fields[index].type_digest = fixture_type_digest(type, nullable);
    };
    set_field(0, 100, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1, bytes(input_name.data(), input_name.size()));
    set_field(1, 200, CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, bytes(rows_name.data(), rows_name.size()));
    set_field(2, 201, CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, bytes(valid_name.data(), valid_name.size()));
    set_field(3, 200, CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, bytes(rows_name.data(), rows_name.size()));
    set_field(4, 201, CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, bytes(valid_name.data(), valid_name.size()));

    for (std::size_t i = 0; i < operations.size(); ++i) {
      operations[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
      operations[i].stage_id = static_cast<std::uint32_t>(i);
      operations[i].semantic_digest = digest(static_cast<std::uint8_t>(0x50 + i));
    }
    operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
    operations[0].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
    operations[0].semantic_name = bytes(source.data(), source.size());
    operations[0].subject_id = 10; operations[0].semantic_offset = 2; operations[0].semantic_count = 4;
    operations[1].operation_kind = CUGEO_GEOMETRY_CUDF_OP_FIELD;
    operations[1].subject_id = 20; operations[1].input0 = 100;
    operations[1].semantic_offset = 7; operations[1].semantic_count = 3;
    operations[2].operation_kind = CUGEO_GEOMETRY_CUDF_OP_AGGREGATE;
    operations[2].subject_id = 11; operations[2].input0 = 10;
    operations[2].input2 = 2; operations[2].reference_count = 3;
    operations[2].semantic_offset = 12; operations[2].semantic_count = 6;
    operations[3].operation_kind = CUGEO_GEOMETRY_CUDF_OP_RESULT;
    operations[3].input0 = CUGEO_GEOMETRY_CUDF_REF_RELATION; operations[3].subject_id = 11;
    operations[3].reference_offset = 3;
    operations[3].semantic_offset = 20; operations[3].semantic_count = 6;

    for (auto& reference : references) reference = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_reference);
    references[0].kind = CUGEO_GEOMETRY_CUDF_REF_AGGREGATE; references[0].id = 30; references[0].auxiliary = CUGEO_GEOMETRY_CUDF_COUNT_ROWS;
    references[1].kind = CUGEO_GEOMETRY_CUDF_REF_AGGREGATE; references[1].id = 31; references[1].auxiliary = CUGEO_GEOMETRY_CUDF_COUNT_VALID;
    references[2].kind = CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE; references[2].id = 20;

    for (auto& record : semantics) record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    auto domain = [&](std::size_t i, std::uint64_t relation) {
      semantics[i].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN; semantics[i].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      semantics[i].arguments[0] = relation;
    };
    auto capability = [&](std::size_t i, std::uint32_t op, std::uint64_t ordering,
                          std::uint64_t row, std::uint64_t nulls,
                          std::uint32_t inputs, std::uint32_t outputs, bool caller = false) {
      semantics[i].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY; semantics[i].tag = op;
      semantics[i].arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      semantics[i].arguments[1] = ordering; semantics[i].arguments[2] = row;
      semantics[i].arguments[4] = nulls; semantics[i].arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
      semantics[i].arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE |
          (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE} << 8) |
          (std::uint64_t{caller ? CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM : CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM} << 16);
      semantics[i].arguments[7] = (std::uint64_t{inputs} << 32) | outputs;
    };
    auto value = [&](std::size_t i, std::uint32_t kind, std::uint64_t ordinal,
                     std::uint32_t type, std::uint32_t nullable) {
      semantics[i].kind = kind; semantics[i].tag = 2; semantics[i].arguments[0] = ordinal;
      semantics[i].arguments[1] = type; semantics[i].arguments[2] = nullable;
      semantics[i].arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      semantics[i].arguments[4] = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      semantics[i].text0 = fixture_type_digest_text(type, nullable);
    };
    domain(0, 10);
    semantics[1].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY; semantics[1].tag = CUGEO_GEOMETRY_CUDF_ROW_SOURCE;
    semantics[1].arguments[0] = 10; semantics[1].text0 = bytes(source.data(), source.size());
    semantics[1].text1 = bytes(row_domain.data(), row_domain.size());
    capability(2, CUGEO_GEOMETRY_CUDF_OP_READ, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE,
               CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 0, 1);
    value(3, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    set_read_binding(semantics.data() + 4, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
                     bytes(source.data(), source.size()),
                     bytes(row_domain.data(), row_domain.size()),
                     std::span<cugeo_geometry_cudf_program_field const>{fields.data(), 1});
    domain(6, 10);
    capability(7, CUGEO_GEOMETRY_CUDF_OP_FIELD, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN,
               CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 1, 1);
    value(8, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    value(9, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    domain(10, 11);
    semantics[11].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY; semantics[11].tag = CUGEO_GEOMETRY_CUDF_ROW_GROUP;
    semantics[11].arguments[0] = 10;
    capability(12, CUGEO_GEOMETRY_CUDF_OP_AGGREGATE, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_GROUP,
               CUGEO_GEOMETRY_CUDF_NULL_GROUPS_TOGETHER, 1, 2);
    value(13, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    value(14, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0);
    value(15, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 1, CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0);
    semantics[16].kind = CUGEO_GEOMETRY_CUDF_RECORD_COUNT; semantics[16].tag = 1;
    semantics[16].arguments[1] = CUGEO_GEOMETRY_CUDF_COUNT_ROWS; semantics[16].arguments[2] = CUGEO_GEOMETRY_CUDF_COUNT_SIGNED_I64_ONES;
    semantics[16].arguments[4] = CUGEO_GEOMETRY_CUDF_OVERFLOW_ERROR_BEFORE_I64_WRAP;
    semantics[17].kind = CUGEO_GEOMETRY_CUDF_RECORD_COUNT; semantics[17].tag = 1;
    semantics[17].arguments[0] = 1; semantics[17].arguments[1] = CUGEO_GEOMETRY_CUDF_COUNT_VALID;
    semantics[17].arguments[2] = CUGEO_GEOMETRY_CUDF_COUNT_DIRECT;
    semantics[17].arguments[4] = CUGEO_GEOMETRY_CUDF_OVERFLOW_ERROR_BEFORE_I64_WRAP;
    domain(18, 11); semantics[19] = semantics[11];
    capability(20, CUGEO_GEOMETRY_CUDF_OP_RESULT, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 2, 2, true);
    value(21, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0);
    value(22, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 1, CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0);
    value(23, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0);
    value(24, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 1, CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0);
    semantics[25].kind = CUGEO_GEOMETRY_CUDF_RECORD_RESULT; semantics[25].tag = CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT;
    semantics[25].arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    semantics[25].text0 = bytes(contract.data(), contract.size()); semantics[25].text1 = bytes(seal.data(), seal.size());

    descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_desc);
    memcpy(descriptor.contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64);

    descriptor.stage_count = stages.size(); descriptor.stages = stages.data();
    descriptor.stage_input_count = stage_inputs.size(); descriptor.stage_inputs = stage_inputs.data();
    descriptor.boundary_count = boundaries.size(); descriptor.boundaries = boundaries.data();
    descriptor.field_count = fields.size(); descriptor.fields = fields.data();
    descriptor.operation_count = operations.size(); descriptor.operations = operations.data();
    descriptor.reference_count = references.size(); descriptor.references = references.data();
    descriptor.semantic_count = semantics.size(); descriptor.semantics = semantics.data();
    descriptor.canonical_plan_digest = digest(0x71); descriptor.declaration_digest = digest(0x72);
    descriptor.physical_program_seal = digest(0x74);
    descriptor.result_contract_digest = digest(0x75); descriptor.required_backend_digest = backend;
    assign_single_operation_stages(stages, operations);
  }
};

// ExpressionProgramFixture's Read, Field, Parameter, ScalarCall -> Result as a
// v7 stage program with a multi-operation stage: stage 0 (FILTER, ROWS) owns
// the first four operations under the Read boundary; stage 1 (RESULT) owns
// only the Result operation under the Result boundary and reads stage 0. Each
// stage's semantic records are its boundary's, then each owned operation's in
// run order.
struct StageMergedProgramFixture {
  ExpressionProgramFixture base;
  std::array<cugeo_geometry_cudf_program_stage, 2> stages{};
  std::array<std::uint32_t, 1> stage_inputs{{0}};
  std::array<cugeo_geometry_cudf_program_boundary, 2> boundaries{};
  std::array<cugeo_geometry_cudf_program_operation, 5> operations{};
  std::array<cugeo_geometry_cudf_semantic_record, 22> semantics{};
  cugeo_geometry_cudf_program_desc descriptor{};

  StageMergedProgramFixture() {
    // Base records: boundary 0 [0, 2), Read [2, 6), Field [7, 10),
    // Parameter [11, 13), ScalarCall [14, 18), boundary 4 [18], Result [19, 25).
    static constexpr std::array<std::size_t, 22> order{
        0, 1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 14, 15, 16, 17, 18,
        19, 20, 21, 22, 23, 24};
    for (std::size_t index = 0; index < order.size(); ++index) {
      semantics[index] = base.semantics[order[index]];
    }
    stages[0] = base.stages[0];
    stages[0].operation_count = 4;
    stages[0].implementation = CUGEO_GEOMETRY_CUDF_IMPL_FILTER;
    stages[0].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS;
    stages[1] = base.stages[1];
    stages[1].operation_offset = 4;
    stages[1].implementation = CUGEO_GEOMETRY_CUDF_IMPL_RESULT;
    stages[1].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT;
    boundaries[0] = base.boundaries[0];
    boundaries[1] = base.boundaries[4];
    boundaries[1].boundary_id = 1;
    boundaries[1].semantic_offset = 15;
    operations = base.operations;
    std::array<std::uint64_t, 5> const semantic_offsets{2, 6, 9, 11, 16};
    for (std::size_t index = 0; index < operations.size(); ++index) {
      auto& operation = operations[index];
      operation.stage_id = index < 4 ? 0 : 1;
      operation.operation_index = index < 4 ? static_cast<std::uint32_t>(index) : 0;
      operation.semantic_offset = semantic_offsets[index];
    }
    descriptor = base.descriptor;
    descriptor.stage_count = stages.size();
    descriptor.stages = stages.data();
    descriptor.stage_input_count = stage_inputs.size();
    descriptor.stage_inputs = stage_inputs.data();
    descriptor.boundary_count = boundaries.size();
    descriptor.boundaries = boundaries.data();
    descriptor.operations = operations.data();
    descriptor.semantic_count = semantics.size();
    descriptor.semantics = semantics.data();
  }
  StageMergedProgramFixture(StageMergedProgramFixture const&) = delete;
  StageMergedProgramFixture& operator=(StageMergedProgramFixture const&) = delete;
};

}

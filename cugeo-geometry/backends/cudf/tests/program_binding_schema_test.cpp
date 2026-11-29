// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "context_core.hpp"
#include "program_fixtures.hpp"
#include "program_records.hpp"
#include "sha256.hpp"
#include "support/failing_resource.hpp"

#include <array>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory_resource>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using cugeo::geometry::cudf::test::bytes;
using cugeo::geometry::cudf::test::digest;

struct TwoReadProgramFixture {
  std::array<char, 4> left_id{{'l', 'e', 'f', 't'}};
  std::array<char, 5> right_id{{'r', 'i', 'g', 'h', 't'}};
  std::array<char, 9> left_domain{{'l', 'e', 'f', 't', '-', 'r', 'o', 'w', 's'}};
  std::array<char, 10> right_domain{{'r', 'i', 'g', 'h', 't', '-', 'r', 'o', 'w', 's'}};
  std::array<char, 5> shape{{'s', 'h', 'a', 'p', 'e'}};
  std::array<char, 5> value{{'v', 'a', 'l', 'u', 'e'}};
  std::array<char, 4> flag{{'f', 'l', 'a', 'g'}};
  std::array<char, 8> contract{{'c', 'o', 'n', 't', 'r', 'a', 'c', 't'}};
  std::array<char, 5> order{{'o', 'r', 'd', 'e', 'r'}};
  std::array<cugeo_geometry_cudf_program_stage, 3> stages{};
  std::array<std::uint32_t, 1> stage_inputs{{0}};
  std::array<cugeo_geometry_cudf_program_boundary, 3> boundaries{};
  std::array<cugeo_geometry_cudf_program_field, 5> fields{};
  std::array<cugeo_geometry_cudf_program_operation, 3> operations{};
  std::array<cugeo_geometry_cudf_semantic_record, 22> semantics{};
  cugeo_geometry_cudf_program_desc descriptor{};
  cugeo_geometry_cudf_digest256 backend{digest(0x22)};

  TwoReadProgramFixture() {
    for (std::size_t index = 0; index < stages.size(); ++index) {
      stages[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stages[index].stage_id = static_cast<std::uint32_t>(index);
      stages[index].output_boundary_id = static_cast<std::uint32_t>(index);
      stages[index].operation_offset = index;
      stages[index].operation_count = 1;
    }
    stages[2].input_count = 1;

    for (std::size_t index = 0; index < boundaries.size(); ++index) {
      boundaries[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundaries[index].boundary_id = static_cast<std::uint32_t>(index);
      boundaries[index].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
      boundaries[index].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      boundaries[index].domain_digest = digest(static_cast<std::uint8_t>(0x30 + index));
    }
    boundaries[0].ordering = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    boundaries[0].domain0 = 10;
    boundaries[0].field_count = 2;
    boundaries[0].semantic_count = 2;
    boundaries[1].ordering = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    boundaries[1].domain0 = 11;
    boundaries[1].field_offset = 2;
    boundaries[1].field_count = 1;
    boundaries[1].semantic_offset = 8;
    boundaries[1].semantic_count = 2;
    boundaries[2].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[2].domain0 = 10;
    boundaries[2].field_offset = 3;
    boundaries[2].field_count = 2;
    boundaries[2].semantic_offset = 14;
    boundaries[2].semantic_count = 2;

    set_field(fields[0], 102, CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, 1,
              CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR, bytes(shape.data(), shape.size()), 0x41);
    set_field(fields[1], 101, CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
              bytes(value.data(), value.size()), 0x42);
    set_field(fields[2], 201, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, 1, CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
              bytes(flag.data(), flag.size()), 0x43);
    fields[3] = fields[0];
    fields[4] = fields[1];

    for (std::size_t index = 0; index < operations.size(); ++index) {
      operations[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
      operations[index].stage_id = static_cast<std::uint32_t>(index);
      operations[index].semantic_digest = digest(static_cast<std::uint8_t>(0x50 + index));
    }
    set_read(operations[0], 10, bytes(left_id.data(), left_id.size()), 2, 6);
    set_read(operations[1], 11, bytes(right_id.data(), right_id.size()), 10, 4);
    operations[2].operation_kind = CUGEO_GEOMETRY_CUDF_OP_RESULT;
    operations[2].input0 = CUGEO_GEOMETRY_CUDF_REF_RELATION;
    operations[2].subject_id = 10;
    operations[2].semantic_offset = 16;
    operations[2].semantic_count = 6;

    for (auto& semantic : semantics) semantic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    set_source_boundary(0, 10, bytes(left_id.data(), left_id.size()),
                        bytes(left_domain.data(), left_domain.size()));
    set_capability(2, CUGEO_GEOMETRY_CUDF_OP_READ, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
                   CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE, 0, 2, false);
    set_value(3, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, fields[0]);
    set_value(4, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 1, fields[1]);
    set_read_binding(5, bytes(left_id.data(), left_id.size()),
                     bytes(left_domain.data(), left_domain.size()),
                     std::span<cugeo_geometry_cudf_program_field const>{fields.data(), 2});
    set_source_boundary(8, 11, bytes(right_id.data(), right_id.size()),
                        bytes(right_domain.data(), right_domain.size()));
    set_capability(10, CUGEO_GEOMETRY_CUDF_OP_READ, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
                   CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE, 0, 1, false);
    set_value(11, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, fields[2]);
    set_read_binding(12, bytes(right_id.data(), right_id.size()),
                     bytes(right_domain.data(), right_domain.size()),
                     std::span<cugeo_geometry_cudf_program_field const>{fields.data() + 2, 1});
    set_source_boundary(14, 10, bytes(left_id.data(), left_id.size()),
                        bytes(left_domain.data(), left_domain.size()));
    set_capability(16, CUGEO_GEOMETRY_CUDF_OP_RESULT, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
                   CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT, 2, 2, true);
    set_value(17, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, fields[0]);
    set_value(18, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 1, fields[1]);
    set_value(19, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, fields[0]);
    set_value(20, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 1, fields[1]);
    semantics[21].kind = CUGEO_GEOMETRY_CUDF_RECORD_RESULT;
    semantics[21].tag = CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT;
    semantics[21].arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    semantics[21].text0 = bytes(contract.data(), contract.size());
    semantics[21].text1 = bytes(order.data(), order.size());

    descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_desc);
    memcpy(descriptor.contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64);

    descriptor.stage_count = stages.size(); descriptor.stages = stages.data();
    descriptor.stage_input_count = stage_inputs.size(); descriptor.stage_inputs = stage_inputs.data();
    descriptor.boundary_count = boundaries.size(); descriptor.boundaries = boundaries.data();
    descriptor.field_count = fields.size(); descriptor.fields = fields.data();
    descriptor.operation_count = operations.size(); descriptor.operations = operations.data();
    descriptor.semantic_count = semantics.size(); descriptor.semantics = semantics.data();
    descriptor.canonical_plan_digest = digest(0x71);
    descriptor.declaration_digest = digest(0x72);
    descriptor.physical_program_seal = digest(0x74);
    descriptor.result_contract_digest = digest(0x75);
    descriptor.required_backend_digest = backend;
    cugeo::geometry::cudf::test::assign_single_operation_stages(stages, operations);
  }

 private:
  static void set_field(cugeo_geometry_cudf_program_field& field, std::uint32_t id,
                        std::uint32_t type, std::uint32_t nullable,
                        std::uint32_t layout, cugeo_geometry_cudf_bytes name,
                        std::uint8_t digest_byte) {
    field = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
    field.field_id = id; field.logical_type = type; field.nullable = nullable;
    field.layout = layout; field.name = name;
    field.type_digest = cugeo::geometry::cudf::test::fixture_type_digest(type, nullable);
    (void)digest_byte;
  }

  static void set_read(cugeo_geometry_cudf_program_operation& operation, std::uint64_t relation,
                       cugeo_geometry_cudf_bytes input_id, std::uint64_t semantic_offset,
                       std::uint64_t semantic_count) {
    operation.operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
    operation.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
    operation.semantic_name = input_id;
    operation.subject_id = relation;
    operation.semantic_offset = semantic_offset;
    operation.semantic_count = semantic_count;
  }

  void set_source_boundary(std::size_t offset, std::uint64_t relation,
                           cugeo_geometry_cudf_bytes input_id, cugeo_geometry_cudf_bytes domain_name) {
    semantics[offset].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
    semantics[offset].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
    semantics[offset].arguments[0] = relation;
    semantics[offset + 1].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
    semantics[offset + 1].tag = CUGEO_GEOMETRY_CUDF_ROW_SOURCE;
    semantics[offset + 1].arguments[0] = relation;
    semantics[offset + 1].text0 = input_id;
    semantics[offset + 1].text1 = domain_name;
  }

  void set_capability(std::size_t offset, std::uint32_t operation,
                      std::uint32_t ordering, std::uint32_t row_behavior,
                      std::uint32_t inputs, std::uint32_t outputs, bool caller) {
    auto& record = semantics[offset];
    record.kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY; record.tag = operation;
    record.arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS; record.arguments[1] = ordering;
    record.arguments[2] = row_behavior; record.arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY;
    record.arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
    record.arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE |
        (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE} << 8) |
        (std::uint64_t{caller ? CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM
                              : CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM} << 16);
    record.arguments[7] = (std::uint64_t{inputs} << 32) | outputs;
  }

  void set_value(std::size_t offset, std::uint32_t kind, std::uint64_t ordinal,
                 cugeo_geometry_cudf_program_field const& field) {
    auto& record = semantics[offset];
    record.kind = kind; record.tag = 2; record.arguments[0] = ordinal;
    record.arguments[1] = field.logical_type; record.arguments[2] = field.nullable;
    record.arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA; record.arguments[4] = field.layout;
    record.arguments[5] = static_cast<std::uint32_t>(field.decimal_precision);
    record.arguments[6] = static_cast<std::uint32_t>(field.decimal_scale);
    record.arguments[7] =
        (std::uint64_t{field.timestamp_adjusted_to_utc} << 32u) | field.time_unit;
    record.text0 =
        cugeo::geometry::cudf::test::fixture_type_digest_text(field.logical_type, field.nullable);
  }

  static void hash_u64_le(cugeo::geometry::cudf::detail::Sha256& hash, std::uint64_t value) {
    std::array<std::uint8_t, 8> encoded{};
    for (unsigned byte = 0; byte < encoded.size(); ++byte) {
      encoded[byte] = static_cast<std::uint8_t>(value >> (byte * 8u));
    }
    hash.update(encoded.data(), encoded.size());
  }

  static cugeo_geometry_cudf_digest256 source_contract_digest(cugeo_geometry_cudf_bytes input,
                                                 cugeo_geometry_cudf_bytes row_domain) {
    cugeo::geometry::cudf::detail::Sha256 hash;
    constexpr char domain[] = "spatial-execution/read-source-contract";
    hash.update(domain, sizeof(domain));
    hash_u64_le(hash, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION);
    hash_u64_le(hash, input.size);
    hash.update(input.data, static_cast<std::size_t>(input.size));
    hash_u64_le(hash, row_domain.size);
    hash.update(row_domain.data, static_cast<std::size_t>(row_domain.size));
    return hash.finish();
  }

  static void store_digest_words(std::uint64_t* destination,
                                 cugeo_geometry_cudf_digest256 const& value) {
    for (std::size_t word = 0; word < 4; ++word) {
      std::uint64_t encoded{};
      for (unsigned byte = 0; byte < 8; ++byte) {
        encoded |= std::uint64_t{value.bytes[word * 8 + byte]} << (byte * 8u);
      }
      destination[word] = encoded;
    }
  }

  void set_read_binding(std::size_t offset, cugeo_geometry_cudf_bytes input,
                        cugeo_geometry_cudf_bytes row_domain,
                        std::span<cugeo_geometry_cudf_program_field const> source_fields) {
    auto& header = semantics[offset];
    header.kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING;
    header.tag = 1;
    header.arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    header.arguments[1] = source_fields.size();
    auto contract_digest = source_contract_digest(input, row_domain);
    store_digest_words(header.arguments + 2, contract_digest);
    header.text0 = input;
    header.text1 = row_domain;
    for (std::size_t ordinal = 0; ordinal < source_fields.size(); ++ordinal) {
      auto& field = semantics[offset + 1 + ordinal];
      field.kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD;
      field.tag = 1;
      field.arguments[0] = ordinal;
      field.arguments[1] = source_fields[ordinal].field_id;
      field.arguments[2] = source_fields[ordinal].field_id;
      store_digest_words(field.arguments + 3, source_fields[ordinal].type_digest);
    }
  }
};

struct RepeatedReadProgramFixture {
  static constexpr char input_id[] = "shared-input";
  static constexpr char row_domain[] = "shared-rows";
  static constexpr char field_name[] = "value";
  static constexpr char result_contract[] = "contract";
  static constexpr char result_order[] = "preserve";

  std::size_t read_count{};
  std::size_t width{};
  std::vector<cugeo_geometry_cudf_program_stage> stages;
  std::array<std::uint32_t, 1> stage_inputs{};
  std::vector<cugeo_geometry_cudf_program_boundary> boundaries;
  std::vector<cugeo_geometry_cudf_program_field> fields;
  std::vector<cugeo_geometry_cudf_program_operation> operations;
  std::vector<cugeo_geometry_cudf_semantic_record> semantics;
  cugeo_geometry_cudf_program_desc descriptor{};
  cugeo_geometry_cudf_digest256 backend{digest(0x22)};

  RepeatedReadProgramFixture(std::size_t reads, std::size_t field_width)
      : read_count(reads), width(field_width), stages(reads + 1),
        boundaries(reads + 1), fields((reads + 1) * field_width),
        operations(reads + 1), semantics((reads + 1) * (4 + 2 * field_width)) {
    assert(reads > 1 && field_width > 1);
    auto const block = 4 + 2 * width;
    auto input = bytes(input_id, sizeof(input_id) - 1);
    auto domain_name = bytes(row_domain, sizeof(row_domain) - 1);
    for (auto& record : semantics) record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);

    auto capability = [&](std::size_t index, std::uint32_t operation,
                          std::uint32_t ordering, std::uint32_t row_behavior,
                          std::uint32_t inputs, std::uint32_t outputs, bool caller) {
      auto& record = semantics[index];
      record.kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
      record.tag = operation;
      record.arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      record.arguments[1] = ordering;
      record.arguments[2] = row_behavior;
      record.arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY;
      record.arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
      record.arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE |
          (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE} << 8) |
          (std::uint64_t{caller ? CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM
                                : CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM} << 16);
      record.arguments[7] = (std::uint64_t{inputs} << 32) | outputs;
    };
    auto value = [&](std::size_t index, std::uint32_t kind, std::size_t ordinal) {
      auto& record = semantics[index];
      record.kind = kind;
      record.tag = 2;
      record.arguments[0] = ordinal;
      record.arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      record.arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      record.arguments[4] = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      record.text0 =
          cugeo::geometry::cudf::test::fixture_type_digest_text(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 0);
    };

    for (std::size_t read = 0; read < read_count; ++read) {
      auto const relation = std::uint64_t{1000} + read;
      auto const base = read * block;
      stages[read] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stages[read].stage_id = read;
      stages[read].output_boundary_id = read;
      stages[read].operation_offset = read;
      stages[read].operation_count = 1;
      boundaries[read] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundaries[read].boundary_id = read;
      boundaries[read].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
      boundaries[read].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      boundaries[read].ordering = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
      boundaries[read].domain0 = relation;
      boundaries[read].field_offset = read * width;
      boundaries[read].field_count = width;
      boundaries[read].semantic_offset = base;
      boundaries[read].semantic_count = 2;
      boundaries[read].domain_digest = digest(static_cast<std::uint8_t>(0x30 + read % 127));
      semantics[base].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
      semantics[base].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      semantics[base].arguments[0] = relation;
      semantics[base + 1].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
      semantics[base + 1].tag = CUGEO_GEOMETRY_CUDF_ROW_SOURCE;
      semantics[base + 1].arguments[0] = relation;
      semantics[base + 1].text0 = input;
      semantics[base + 1].text1 = domain_name;

      operations[read] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
      operations[read].stage_id = read;
      operations[read].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
      operations[read].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
      operations[read].semantic_name = input;
      operations[read].subject_id = relation;
      operations[read].semantic_offset = base + 2;
      operations[read].semantic_count = 2 + 2 * width;
      operations[read].semantic_digest = digest(0x51);
      capability(base + 2, CUGEO_GEOMETRY_CUDF_OP_READ, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
                 CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE, 0, width, false);
      for (std::size_t ordinal = 0; ordinal < width; ++ordinal) {
        auto const field_index = read * width + ordinal;
        auto& field = fields[field_index];
        field = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
        field.field_id = static_cast<std::uint32_t>(field_index + 1);
        field.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
        field.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
        field.name = bytes(field_name, sizeof(field_name) - 1);
        field.type_digest =
            cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 0);
        value(base + 3 + ordinal, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, ordinal);
      }
      auto read_fields = std::span<cugeo_geometry_cudf_program_field const>{
          fields.data() + read * width, width};
      cugeo::geometry::cudf::test::set_read_binding(
          semantics.data() + base + 3 + width, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
          input, domain_name, read_fields);
      for (std::size_t ordinal = 0; ordinal < width; ++ordinal) {
        semantics[base + 4 + width + ordinal].arguments[1] = ordinal + 1;
      }
    }

    auto const result = read_count;
    auto const base = result * block;
    auto const relation = std::uint64_t{1000} + read_count - 1;
    stages[result] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
    stages[result].stage_id = result;
    stages[result].output_boundary_id = result;
    stages[result].input_count = 1;
    stages[result].operation_offset = result;
    stages[result].operation_count = 1;
    stage_inputs[0] = static_cast<std::uint32_t>(read_count - 1);
    boundaries[result] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
    boundaries[result].boundary_id = result;
    boundaries[result].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[result].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    boundaries[result].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[result].domain0 = relation;
    boundaries[result].field_offset = read_count * width;
    boundaries[result].field_count = width;
    boundaries[result].semantic_offset = base;
    boundaries[result].semantic_count = 2;
    boundaries[result].domain_digest = digest(0x44);
    semantics[base].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
    semantics[base].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
    semantics[base].arguments[0] = relation;
    semantics[base + 1].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
    semantics[base + 1].tag = CUGEO_GEOMETRY_CUDF_ROW_SOURCE;
    semantics[base + 1].arguments[0] = relation;
    semantics[base + 1].text0 = input;
    semantics[base + 1].text1 = domain_name;
    operations[result] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
    operations[result].stage_id = result;
    operations[result].operation_kind = CUGEO_GEOMETRY_CUDF_OP_RESULT;
    operations[result].input0 = CUGEO_GEOMETRY_CUDF_REF_RELATION;
    operations[result].subject_id = relation;
    operations[result].semantic_offset = base + 2;
    operations[result].semantic_count = 2 + 2 * width;
    operations[result].semantic_digest = digest(0x52);
    capability(base + 2, CUGEO_GEOMETRY_CUDF_OP_RESULT, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT, width, width, true);
    for (std::size_t ordinal = 0; ordinal < width; ++ordinal) {
      fields[read_count * width + ordinal] =
          fields[(read_count - 1) * width + ordinal];
      value(base + 3 + ordinal, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, ordinal);
      value(base + 3 + width + ordinal, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, ordinal);
    }
    semantics[base + 3 + 2 * width].kind = CUGEO_GEOMETRY_CUDF_RECORD_RESULT;
    semantics[base + 3 + 2 * width].tag = CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT;
    semantics[base + 3 + 2 * width].arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    semantics[base + 3 + 2 * width].text0 =
        bytes(result_contract, sizeof(result_contract) - 1);
    semantics[base + 3 + 2 * width].text1 =
        bytes(result_order, sizeof(result_order) - 1);

    descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_desc);
    memcpy(descriptor.contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64);

    descriptor.stage_count = stages.size(); descriptor.stages = stages.data();
    descriptor.stage_input_count = stage_inputs.size(); descriptor.stage_inputs = stage_inputs.data();
    descriptor.boundary_count = boundaries.size(); descriptor.boundaries = boundaries.data();
    descriptor.field_count = fields.size(); descriptor.fields = fields.data();
    descriptor.operation_count = operations.size(); descriptor.operations = operations.data();
    descriptor.semantic_count = semantics.size(); descriptor.semantics = semantics.data();
    descriptor.canonical_plan_digest = digest(0x71);
    descriptor.declaration_digest = digest(0x72);
    descriptor.physical_program_seal = digest(0x74);
    descriptor.result_contract_digest = digest(0x75);
    descriptor.required_backend_digest = backend;
    cugeo::geometry::cudf::test::assign_single_operation_stages(stages, operations);
  }
};

using cugeo::geometry::cudf::test::FailingResource;

std::string_view text(cugeo::geometry::cudf::detail::ProgramBindingSchema const& schema,
                      cugeo::geometry::cudf::detail::ProgramBindingTextRange range) {
  auto value = schema.text(range);
  return {reinterpret_cast<char const*>(value.data()), value.size()};
}

bool equal(cugeo_geometry_cudf_digest256 const& left, cugeo_geometry_cudf_digest256 const& right) {
  return std::memcmp(left.bytes, right.bytes, sizeof(left.bytes)) == 0;
}

cugeo_geometry_cudf_status record_status(TwoReadProgramFixture& fixture) {
  cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  return cugeo::geometry::cudf::detail::boundary(&diagnostic, [&] {
    (void)cugeo::geometry::cudf::detail::validate_program_records(
        fixture.descriptor, std::pmr::get_default_resource());
  });
}

void schema_is_ordered_owned_and_complete() {
  using namespace cugeo::geometry::cudf::detail;
  TwoReadProgramFixture fixture;
  auto* context = create_test_context(fixture.backend, std::pmr::get_default_resource());
  auto preflight = validate_program(*context, fixture.descriptor,
                                    std::pmr::get_default_resource());
  auto* program = copy_program(context, fixture.descriptor, preflight,
                               std::pmr::get_default_resource());
  ProgramBindingSchema const schema(std::pmr::get_default_resource(), program->descriptor());
  auto left_fields = schema.fields_for_input(0);
  auto right_fields = schema.fields_for_input(1);
  assert(schema.inputs().size() == 2);
  assert(left_fields.size() == 2 && right_fields.size() == 1);
  assert(schema.reads().size() == 2);
  assert(schema.reads()[0].relation_id == 10 && schema.reads()[1].relation_id == 11);
  assert(schema.reads()[0].input_index == 0 && schema.reads()[1].input_index == 1);
  assert(schema.inputs()[0].read_id == 10 && schema.inputs()[1].read_id == 11);
  assert(schema.find_read_input(10) == 0 && schema.find_read_input(11) == 1);
  assert(!schema.find_read_input(12).has_value());
  assert(text(schema, schema.inputs()[0].input_id) == "left");
  assert(text(schema, schema.inputs()[1].input_id) == "right");
  assert(text(schema, schema.inputs()[0].row_domain_name) == "left-rows");
  assert(text(schema, schema.inputs()[1].row_domain_name) == "right-rows");
  assert(!equal(schema.inputs()[0].source_contract_digest,
                fixture.boundaries[0].domain_digest));
  assert(schema.inputs()[0].field_offset == 0 && schema.inputs()[0].field_count == 2);
  assert(schema.inputs()[1].field_offset == 2 && schema.inputs()[1].field_count == 1);
  assert(left_fields[0].field_id == 102 && left_fields[1].field_id == 101);
  assert(right_fields[0].field_id == 201);
  auto left_mapping = schema.fields_for_read(0);
  auto right_mapping = schema.fields_for_read(1);
  assert(left_mapping.size() == 2 && right_mapping.size() == 1);
  assert(left_mapping[0].source_field_offset == 0 && left_mapping[0].output_field_id == 102);
  assert(left_mapping[1].source_field_offset == 1 && left_mapping[1].output_field_id == 101);
  assert(right_mapping[0].source_field_offset == 0 && right_mapping[0].output_field_id == 201);
  assert(schema.source_field_for_read(0, 0) == &left_fields[0]);
  assert(schema.source_field_for_read(1, 0) == &right_fields[0]);
  assert(schema.source_field_for_read(1, 0)->field_id == 201);
  assert(schema.source_field_for_read(2, 0) == nullptr);
  assert(schema.source_field_for_read(1, 1) == nullptr);
  std::array<std::uint8_t, 4> left_key{{'l', 'e', 'f', 't'}};
  assert(schema.find_input(left_key) == 0);
  assert(schema.find_source_field(0, 102) == &left_fields[0]);
  assert(schema.find_source_field(0, 101) == &left_fields[1]);
  assert(schema.find_source_field(1, 201) == &right_fields[0]);
  assert(schema.find_source_field(1, 101) == nullptr);
  assert(schema.find_source_field(2, 101) == nullptr);
  assert(text(schema, left_fields[0].name) == "shape");
  assert(left_fields[0].logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY);
  assert(left_fields[0].nullable == 1);
  assert(left_fields[0].layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR);
  assert(equal(left_fields[0].type_digest, fixture.fields[0].type_digest));

  fixture.left_id.fill('x'); fixture.right_domain.fill('x'); fixture.shape.fill('x');
  fixture.fields.fill({}); fixture.boundaries.fill({}); fixture.operations.fill({});
  fixture.semantics.fill({});
  assert(text(schema, schema.inputs()[0].input_id) == "left");
  assert(text(schema, schema.inputs()[1].row_domain_name) == "right-rows");
  assert(text(schema, left_fields[0].name) == "shape");
  assert(left_fields[0].field_id == 102);
  context->release();
  program->release();
}

void every_copy_allocation_rolls_back() {
  using namespace cugeo::geometry::cudf::detail;
  TwoReadProgramFixture fixture;
  auto* context = create_test_context(fixture.backend, std::pmr::get_default_resource());
  auto preflight = validate_program(*context, fixture.descriptor,
                                    std::pmr::get_default_resource());
  bool succeeded = false;
  std::size_t successful_requests{};
  std::size_t refused_runs = 0;
  for (std::size_t fail_at = 0; fail_at < 128 && !succeeded; ++fail_at) {
    FailingResource resource(fail_at);
    cugeo_geometry_cudf_program* program{};
    cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto status = boundary(&diagnostic, [&] {
      program = copy_program(context, fixture.descriptor, preflight, &resource);
    });
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      succeeded = true; successful_requests = resource.requests(); program->release();
      assert(resource.refusals() == 0);
    } else {
      assert(status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED && program == nullptr && resource.refusals() != 0);
      ++refused_runs;
    }
    assert(context->reference_count_for_test() == 1);
    assert(resource.outstanding() == 0);
  }
  assert(succeeded && successful_requests > 10 && refused_runs != 0);
  context->release();
}

void repeated_reads_bind_one_input_each_and_conflicts_fail() {
  using namespace cugeo::geometry::cudf::detail;
  {
    TwoReadProgramFixture later_field;
    later_field.operations[1].semantic_name =
        bytes(later_field.left_id.data(), later_field.left_id.size());
    later_field.semantics[9].text0 = later_field.operations[1].semantic_name;
    later_field.semantics[9].text1 =
        bytes(later_field.left_domain.data(), later_field.left_domain.size());
    cugeo::geometry::cudf::test::set_read_binding(
        later_field.semantics.data() + 12, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
        later_field.operations[1].semantic_name, later_field.semantics[9].text1,
        std::span<cugeo_geometry_cudf_program_field const>{later_field.fields.data() + 2, 1});
    assert(record_status(later_field) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    ProgramBindingSchema schema(std::pmr::get_default_resource(),
                                later_field.descriptor);
    // Each Read of the one source has its own input and its own fields.
    assert(schema.inputs().size() == 2 && schema.reads().size() == 2);
    assert(text(schema, schema.inputs()[0].input_id) == "left");
    assert(text(schema, schema.inputs()[1].input_id) == "left");
    assert(schema.inputs()[0].read_id == 10 && schema.inputs()[1].read_id == 11);
    assert(schema.reads()[0].input_index == 0 && schema.reads()[1].input_index == 1);
    auto first = schema.fields_for_input(0);
    auto second = schema.fields_for_input(1);
    assert(first.size() == 2 && first[0].field_id == 102 && first[1].field_id == 101);
    assert(second.size() == 1 && second[0].field_id == 201);
    assert(schema.fields_for_read(1)[0].source_field_offset == 0);
    assert(schema.source_field_for_read(1, 0) == &second[0]);
    assert(schema.find_read_input(11) == 1);
    std::array<std::uint8_t, 4> left_key{{'l', 'e', 'f', 't'}};
    assert(!schema.find_input(left_key).has_value());
  }

  TwoReadProgramFixture fixture;
  fixture.operations[1].semantic_name = bytes(fixture.left_id.data(), fixture.left_id.size());
  fixture.semantics[9].text0 = fixture.operations[1].semantic_name;
  fixture.semantics[9].text1 = bytes(fixture.left_domain.data(), fixture.left_domain.size());
  fixture.fields[2] = fixture.fields[0];
  fixture.fields[2].field_id = 201;
  fixture.semantics[11].arguments[1] = fixture.fields[2].logical_type;
  fixture.semantics[11].arguments[2] = fixture.fields[2].nullable;
  fixture.semantics[11].arguments[4] = fixture.fields[2].layout;
  fixture.semantics[11].arguments[5] =
      static_cast<std::uint32_t>(fixture.fields[2].decimal_precision);
  fixture.semantics[11].arguments[6] =
      static_cast<std::uint32_t>(fixture.fields[2].decimal_scale);
  fixture.semantics[11].arguments[7] =
      (std::uint64_t{fixture.fields[2].timestamp_adjusted_to_utc} << 32u) |
      fixture.fields[2].time_unit;
  fixture.semantics[11].text0 = cugeo::geometry::cudf::test::fixture_type_digest_text(
      fixture.fields[2].logical_type, fixture.fields[2].nullable);
  cugeo::geometry::cudf::test::set_read_binding(
      fixture.semantics.data() + 12, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
      fixture.operations[1].semantic_name,
      bytes(fixture.left_domain.data(), fixture.left_domain.size()),
      std::span<cugeo_geometry_cudf_program_field const>{fixture.fields.data() + 2, 1});
  fixture.semantics[13].arguments[1] = 102;
  assert(record_status(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);

  auto* context = create_test_context(
      fixture.backend, std::pmr::get_default_resource());
  auto preflight = validate_program(*context, fixture.descriptor,
                                    std::pmr::get_default_resource());
  auto* program = copy_program(context, fixture.descriptor, preflight,
                               std::pmr::get_default_resource());
  ProgramBindingSchema const schema(std::pmr::get_default_resource(), program->descriptor());
  // Both Reads read source field 102; each binds it in its own input.
  assert(schema.inputs().size() == 2 && schema.reads().size() == 2);
  assert(schema.reads()[0].relation_id != schema.reads()[1].relation_id);
  assert(schema.reads()[0].input_index == 0 && schema.reads()[1].input_index == 1);
  assert(schema.fields_for_input(0).size() == 2);
  assert(schema.fields_for_input(1).size() == 1);
  assert(schema.fields_for_input(1)[0].field_id == 102);
  assert(schema.fields_for_read(1)[0].source_field_offset == 0);
  assert(schema.source_field_for_read(1, 0) == &schema.fields_for_input(1)[0]);
  assert(schema.fields_for_read(1)[0].output_field_id == 201);
  program->release();
  context->release();

  // The records admit a Read whose output nullability differs from another
  // Read's output of the same source column; the execute-time Read schema
  // refuses the disagreement.
  fixture.fields[2].nullable = 0;
  fixture.semantics[11].arguments[2] = 0;
  assert(record_status(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(cugeo::geometry::cudf::detail::boundary(&diagnostic, [&] {
           ProgramBindingSchema(std::pmr::get_default_resource(), fixture.descriptor);
         }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);

  TwoReadProgramFixture domain_conflict;
  domain_conflict.operations[1].semantic_name =
      bytes(domain_conflict.left_id.data(), domain_conflict.left_id.size());
  domain_conflict.semantics[9].text0 = domain_conflict.operations[1].semantic_name;
  cugeo::geometry::cudf::test::set_read_binding(
      domain_conflict.semantics.data() + 12, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
      domain_conflict.operations[1].semantic_name,
      bytes(domain_conflict.right_domain.data(), domain_conflict.right_domain.size()),
      std::span<cugeo_geometry_cudf_program_field const>{domain_conflict.fields.data() + 2, 1});
  assert(record_status(domain_conflict) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);

  TwoReadProgramFixture shape_conflict;
  shape_conflict.operations[1].semantic_name =
      bytes(shape_conflict.left_id.data(), shape_conflict.left_id.size());
  shape_conflict.semantics[9].text0 = shape_conflict.operations[1].semantic_name;
  shape_conflict.semantics[9].text1 =
      bytes(shape_conflict.left_domain.data(), shape_conflict.left_domain.size());
  cugeo::geometry::cudf::test::set_read_binding(
      shape_conflict.semantics.data() + 12, CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR,
      shape_conflict.operations[1].semantic_name,
      shape_conflict.semantics[9].text1,
      std::span<cugeo_geometry_cudf_program_field const>{shape_conflict.fields.data() + 2, 1});
  assert(record_status(shape_conflict) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
}

void hostile_read_mapping_mutations_are_rejected() {
  {
    TwoReadProgramFixture fixture;
    fixture.semantics[6].arguments[1] = fixture.semantics[7].arguments[1];
    assert(record_status(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    TwoReadProgramFixture fixture;
    fixture.semantics[6].arguments[2] = fixture.semantics[7].arguments[2];
    assert(record_status(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    TwoReadProgramFixture fixture;
    fixture.semantics[7].arguments[0] = 0;
    assert(record_status(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    TwoReadProgramFixture fixture;
    fixture.semantics[5].arguments[1] = 1;
    assert(record_status(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    TwoReadProgramFixture fixture;
    fixture.semantics[6].arguments[3] = 0;
    assert(record_status(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
}

void many_repeated_reads_bind_one_input_each_and_stay_bounded() {
  using namespace cugeo::geometry::cudf::detail;
  constexpr std::size_t read_count = 128;
  constexpr std::size_t width = 128;
  RepeatedReadProgramFixture fixture(read_count, width);
  auto const start = std::chrono::steady_clock::now();
  (void)validate_program_records(fixture.descriptor,
                                 std::pmr::get_default_resource());
  ProgramBindingSchema schema(std::pmr::get_default_resource(), fixture.descriptor);
  auto const elapsed = std::chrono::steady_clock::now() - start;
  assert(schema.inputs().size() == read_count);
  assert(schema.reads().size() == read_count);
  std::size_t mapping_count{};
  for (std::size_t read = 0; read < schema.reads().size(); ++read) {
    assert(schema.reads()[read].input_index == read);
    assert(schema.fields_for_input(read).size() == width);
    mapping_count += schema.fields_for_read(read).size();
  }
  assert(mapping_count == read_count * width);
  assert(schema.find_source_field(0, 1)->field_id == 1);
  assert(schema.find_source_field(read_count - 1, width)->field_id == width);
  assert(elapsed < std::chrono::seconds(10));
}

}

int main() {
  schema_is_ordered_owned_and_complete();
  every_copy_allocation_rolls_back();
  repeated_reads_bind_one_input_each_and_conflicts_fail();
  hostile_read_mapping_mutations_are_rejected();
  many_repeated_reads_bind_one_input_each_and_stay_bounded();
}

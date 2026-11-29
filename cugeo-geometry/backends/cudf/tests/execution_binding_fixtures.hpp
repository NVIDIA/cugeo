// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Fixtures of the execution binding tests: descriptor programs (ordinary,
// wide and WKB-sidecar Reads), fake native table state and binding ops,
// and live context/program/table handles built from them.

#include "api_boundary.hpp"
#include "execution_binding.hpp"
#include "logical_type_contract.hpp"
#include "program_fixtures.hpp"
#include "program_records.hpp"
#include "sha256.hpp"
#include "geometry_literal_contract.hpp"
#include "support/failing_resource.hpp"
#include "table_records.hpp"
#include "test_table_binding.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <memory_resource>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace cugeo::geometry::cudf::test::execution_binding {

using cugeo::geometry::cudf::detail::BindingNativeOps;
using cugeo::geometry::cudf::detail::BoundFieldKind;
using cugeo::geometry::cudf::detail::ColumnPreflight;
using cugeo::geometry::cudf::detail::ProgramPreflight;
using cugeo::geometry::cudf::detail::StatusError;
using cugeo::geometry::cudf::detail::TablePreflight;
using cugeo::geometry::cudf::detail::VerifiedGeometryFacts;

inline cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

inline void store_digest(std::uint64_t* words, cugeo_geometry_cudf_digest256 const& digest) {
  for (std::size_t word = 0; word < 4; ++word) {
    for (unsigned byte = 0; byte < 8; ++byte) {
      words[word] |= std::uint64_t{digest.bytes[word * 8 + byte]} << (byte * 8u);
    }
  }
}

inline cugeo_geometry_cudf_digest256 source_contract(std::uint32_t shape, std::string_view input,
                                       std::string_view domain) {
  cugeo::geometry::cudf::detail::Sha256 hash;
  constexpr char tag[] = "spatial-execution/read-source-contract";
  hash.update(tag, sizeof(tag));
  auto add_u64 = [&](std::uint64_t value) {
    std::array<std::uint8_t, 8> encoded{};
    for (unsigned byte = 0; byte < 8; ++byte) {
      encoded[byte] = static_cast<std::uint8_t>(value >> (8u * byte));
    }
    hash.update(encoded.data(), encoded.size());
  };
  add_u64(shape);
  add_u64(input.size());
  hash.update(input.data(), input.size());
  add_u64(domain.size());
  hash.update(domain.data(), domain.size());
  return hash.finish();
}

// Canonical input value types (formerly rows of the generated input-type
// table): primitives use Decimal(15,5) and Timestamp(ms); geometry is a
// planar XY sidecar with an absent CRS.
struct TypeEntry final {
  std::uint32_t logical_type{};
  std::uint32_t nullable{};
  std::uint32_t layout{};
  std::uint32_t family_mask{};
  std::uint32_t axes{};
  std::int32_t srid{};
  std::array<std::uint8_t, 32> type_digest{};
};

inline TypeEntry primitive_type(std::uint32_t logical, bool nullable) {
  auto const& digest = cugeo::geometry::cudf::test::fixture_type_digest(logical, nullable);
  TypeEntry entry{logical, nullable ? 1u : 0u,
                  logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT
                      ? static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT)
                      : static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH),
                  0, 0, 0, {}};
  std::memcpy(entry.type_digest.data(), digest.bytes, 32);
  return entry;
}

struct ProgramFixture {
  static constexpr std::string_view kInputA = "a";
  static constexpr std::string_view kInputB = "b";
  static constexpr std::string_view kDomain = "rows";
  static constexpr std::string_view kName = "value";

  std::array<cugeo_geometry_cudf_program_stage, 2> stages{};
  std::array<cugeo_geometry_cudf_program_boundary, 2> boundaries{};
  std::array<cugeo_geometry_cudf_program_field, 3> fields{};
  std::array<cugeo_geometry_cudf_program_operation, 2> operations{};
  std::array<cugeo_geometry_cudf_semantic_record, 10> semantics{};
  cugeo_geometry_cudf_program_desc descriptor{};

  explicit ProgramFixture(bool repeated = false, bool empty_fields = false,
                          std::uint32_t shape = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION) {
    auto const& authority = primitive_type(CUGEO_GEOMETRY_CUDF_TYPE_INT32, false);
    for (std::size_t index = 0; index < 2; ++index) {
      stages[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stages[index].stage_id = index;
      stages[index].output_boundary_id = index;
      stages[index].operation_offset = index;
      stages[index].operation_count = 1;

      boundaries[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundaries[index].boundary_id = index;
      boundaries[index].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
      boundaries[index].field_offset = empty_fields ? 0 : index;
      boundaries[index].field_count = empty_fields ? 0 : 1;

      fields[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
      fields[index].field_id = static_cast<std::uint32_t>(10 + index);
      fields[index].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      fields[index].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      fields[index].name = bytes(kName);
      std::memcpy(fields[index].type_digest.bytes, authority.type_digest.data(), 32);

      operations[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
      operations[index].stage_id = index;
      operations[index].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
      operations[index].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
      auto const input = repeated ? kInputA : (index == 0 ? kInputA : kInputB);
      operations[index].semantic_name = bytes(input);
      operations[index].subject_id = 100 + index;
      operations[index].semantic_offset = index * 4;
      operations[index].semantic_count = empty_fields ? 2 : 4;

      for (std::size_t record = 0; record < 4; ++record) {
        semantics[index * 4 + record] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
      }
      auto& capability = semantics[index * 4];
      capability.kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
      capability.arguments[7] = empty_fields ? 0 : 1;
      auto& value = semantics[index * 4 + 1];
      value.kind = CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT;
      auto& header = semantics[index * 4 + (empty_fields ? 1 : 2)];
      header.kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING;
      header.arguments[0] = shape;
      header.arguments[1] = empty_fields ? 0 : 1;
      auto digest = source_contract(shape, input, kDomain);
      store_digest(header.arguments + 2, digest);
      header.text0 = bytes(input);
      header.text1 = bytes(kDomain);
      if (!empty_fields) {
        auto& mapping = semantics[index * 4 + 3];
        mapping.kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD;
        mapping.arguments[0] = 0;
        mapping.arguments[1] = fields[index].field_id;
        mapping.arguments[2] = static_cast<std::uint32_t>(20 + index);
        store_digest(mapping.arguments + 3, fields[index].type_digest);
      }
    }
    descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_desc);
    descriptor.stage_count = stages.size();
    descriptor.stages = stages.data();
    descriptor.boundary_count = boundaries.size();
    descriptor.boundaries = boundaries.data();
    descriptor.field_count = empty_fields ? 0 : 2;
    descriptor.fields = empty_fields ? nullptr : fields.data();
    descriptor.operation_count = operations.size();
    descriptor.operations = operations.data();
    descriptor.semantic_count = semantics.size();
    descriptor.semantics = semantics.data();
  }

  std::size_t text_bytes() const {
    std::size_t result{};
    for (std::size_t index = 0; index < descriptor.field_count; ++index) {
      result += fields[index].name.size;
    }
    for (auto const& operation : operations) result += operation.semantic_name.size;
    for (auto const& semantic : semantics) {
      result += semantic.text0.size + semantic.text1.size;
    }
    return result;
  }

  void use_authority(TypeEntry const& authority) {
    for (std::size_t index = 0;
         index < static_cast<std::size_t>(descriptor.field_count); ++index) {
      fields[index].logical_type = authority.logical_type;
      fields[index].decimal_precision = 0;
      fields[index].decimal_scale = 0;
      fields[index].time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE;
      fields[index].timestamp_adjusted_to_utc =
          CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
      if (authority.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) {
        fields[index].decimal_precision = 15;
        fields[index].decimal_scale = 5;
      } else if (authority.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP) {
        fields[index].time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
        fields[index].timestamp_adjusted_to_utc =
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
      } else if (authority.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DURATION) {
        fields[index].time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
      }
      fields[index].nullable = authority.nullable;
      fields[index].layout = authority.layout;
      std::memcpy(fields[index].type_digest.bytes, authority.type_digest.data(), 32);
      auto& value = semantics[index * 4 + 1];
      value.geometry_family_mask = authority.family_mask;
      value.geometry_srid = authority.srid;
      value.geometry_flags =
          cugeo::geometry::cudf::detail::spatial_logical_type(authority.logical_type)
              ? (1u | (1u << CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT))
              : 0u;
      auto& mapping = semantics[index * 4 + 3];
      std::fill(mapping.arguments + 3, mapping.arguments + 7, 0);
      store_digest(mapping.arguments + 3, fields[index].type_digest);
    }
  }

  void make_multifield_subset() {
    auto const& authority = primitive_type(CUGEO_GEOMETRY_CUDF_TYPE_INT32, false);
    for (std::size_t index = 0; index < fields.size(); ++index) {
      fields[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
      fields[index].field_id = static_cast<std::uint32_t>(10 + index);
      fields[index].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      fields[index].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      fields[index].name = bytes(kName);
      std::memcpy(fields[index].type_digest.bytes, authority.type_digest.data(), 32);
    }
    fields[2].field_id = 30;
    boundaries[0].field_offset = 0;
    boundaries[0].field_count = 2;
    boundaries[1].field_offset = 2;
    boundaries[1].field_count = 1;
    operations[0].semantic_name = bytes(kInputA);
    operations[0].semantic_offset = 0;
    operations[0].semantic_count = 6;
    operations[1].semantic_name = bytes(kInputA);
    operations[1].semantic_offset = 6;
    operations[1].semantic_count = 4;
    for (auto& record : semantics) {
      record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    }
    auto fill_read = [&](std::size_t offset, std::size_t field_count) {
      semantics[offset].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
      semantics[offset].arguments[7] = field_count;
      for (std::size_t ordinal = 0; ordinal < field_count; ++ordinal) {
        semantics[offset + 1 + ordinal].kind = CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT;
      }
      auto& header = semantics[offset + 1 + field_count];
      header.kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING;
      header.arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
      header.arguments[1] = field_count;
      auto contract = source_contract(CUGEO_GEOMETRY_CUDF_SHAPE_RELATION, kInputA, kDomain);
      store_digest(header.arguments + 2, contract);
      header.text0 = bytes(kInputA);
      header.text1 = bytes(kDomain);
      return offset + 2 + field_count;
    };
    auto first_mapping = fill_read(0, 2);
    for (std::size_t ordinal = 0; ordinal < 2; ++ordinal) {
      auto& mapping = semantics[first_mapping + ordinal];
      mapping.kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD;
      mapping.arguments[0] = ordinal;
      mapping.arguments[1] = fields[ordinal].field_id;
      mapping.arguments[2] = static_cast<std::uint32_t>(20 + ordinal);
      store_digest(mapping.arguments + 3, fields[ordinal].type_digest);
    }
    auto second_mapping = fill_read(6, 1);
    semantics[second_mapping].kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD;
    semantics[second_mapping].arguments[1] = fields[0].field_id;
    semantics[second_mapping].arguments[2] = fields[2].field_id;
    store_digest(semantics[second_mapping].arguments + 3,
                 fields[0].type_digest);
    descriptor.field_count = fields.size();
    descriptor.semantic_count = semantics.size();
  }
};

struct WideProgramFixture {
  std::vector<std::string> input_names;
  std::vector<cugeo_geometry_cudf_program_stage> stages;
  std::vector<cugeo_geometry_cudf_program_boundary> boundaries;
  std::vector<cugeo_geometry_cudf_program_field> fields;
  std::vector<cugeo_geometry_cudf_program_operation> operations;
  std::vector<cugeo_geometry_cudf_semantic_record> semantics;
  cugeo_geometry_cudf_program_desc descriptor{};

  explicit WideProgramFixture(std::size_t count)
      : input_names(count), stages(count), boundaries(count), fields(count),
        operations(count), semantics(count * 4) {
    auto const& authority = primitive_type(CUGEO_GEOMETRY_CUDF_TYPE_INT32, false);
    for (std::size_t index = 0; index < count; ++index) {
      input_names[index] = "input-" + std::to_string(index);
      stages[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stages[index].stage_id = index;
      stages[index].output_boundary_id = index;
      stages[index].operation_offset = index;
      stages[index].operation_count = 1;
      boundaries[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundaries[index].boundary_id = index;
      boundaries[index].field_offset = index;
      boundaries[index].field_count = 1;
      fields[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
      fields[index].field_id = static_cast<std::uint32_t>(1000 + index);
      fields[index].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      fields[index].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      fields[index].name = bytes(ProgramFixture::kName);
      std::memcpy(fields[index].type_digest.bytes, authority.type_digest.data(), 32);
      operations[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
      operations[index].stage_id = index;
      operations[index].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
      operations[index].semantic_name = bytes(input_names[index]);
      operations[index].subject_id = 10000 + index;
      operations[index].semantic_offset = index * 4;
      operations[index].semantic_count = 4;
      for (std::size_t record = 0; record < 4; ++record) {
        semantics[index * 4 + record] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
      }
      semantics[index * 4].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
      semantics[index * 4].arguments[7] = 1;
      semantics[index * 4 + 1].kind = CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT;
      auto& header = semantics[index * 4 + 2];
      header.kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING;
      header.arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
      header.arguments[1] = 1;
      auto contract = source_contract(CUGEO_GEOMETRY_CUDF_SHAPE_RELATION, input_names[index],
                                      ProgramFixture::kDomain);
      store_digest(header.arguments + 2, contract);
      header.text0 = bytes(input_names[index]);
      header.text1 = bytes(ProgramFixture::kDomain);
      auto& mapping = semantics[index * 4 + 3];
      mapping.kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD;
      mapping.arguments[1] = fields[index].field_id;
      mapping.arguments[2] = fields[index].field_id + 2000;
      store_digest(mapping.arguments + 3, fields[index].type_digest);
    }
    descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_desc);
    descriptor.stage_count = stages.size(); descriptor.stages = stages.data();
    descriptor.boundary_count = boundaries.size(); descriptor.boundaries = boundaries.data();
    descriptor.field_count = fields.size(); descriptor.fields = fields.data();
    descriptor.operation_count = operations.size(); descriptor.operations = operations.data();
    descriptor.semantic_count = semantics.size(); descriptor.semantics = semantics.data();
  }

  std::size_t text_bytes() const {
    std::size_t result{};
    for (auto const& field : fields) result += field.name.size;
    for (auto const& operation : operations) result += operation.semantic_name.size;
    for (auto const& semantic : semantics) result += semantic.text0.size + semantic.text1.size;
    return result;
  }
};

struct WkbBindingFixture {
  std::array<cugeo_geometry_cudf_program_stage, 5> stages{};
  std::array<std::uint32_t, 6> stage_inputs{};
  std::array<cugeo_geometry_cudf_program_boundary, 5> boundaries{};
  std::array<cugeo_geometry_cudf_program_field, 2> fields{};
  std::array<cugeo_geometry_cudf_program_operation, 5> operations{};
  std::array<cugeo_geometry_cudf_program_reference, 2> references{};
  std::array<cugeo_geometry_cudf_semantic_record, 13> semantics{};
  cugeo_geometry_cudf_program_desc descriptor{};

  WkbBindingFixture() {
    for (std::size_t index = 0; index < stages.size(); ++index) {
      stages[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stages[index].stage_id = index;
      stages[index].output_boundary_id = index;
      stages[index].operation_offset = index;
      stages[index].operation_count = 1;
      boundaries[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundaries[index].boundary_id = index;
      operations[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
      operations[index].stage_id = index;
    }
    stage_inputs = {0, 1, 0};
    stages[1].input_count = 1;
    stages[2].input_offset = 1;
    stages[2].input_count = 1;
    fields[0] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
    fields[0].field_id = 20;
    fields[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
    fields[0].nullable = 1;
    fields[0].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL;
    fields[0].name = bytes(ProgramFixture::kName);
    fields[0].type_digest.bytes[0] = 1;
    boundaries[0].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[0].field_offset = 0;
    boundaries[0].field_count = 1;

    operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
    operations[0].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
    operations[0].semantic_name = bytes(ProgramFixture::kInputA);
    operations[0].subject_id = 100;
    boundaries[0].domain0 = operations[0].subject_id;
    operations[0].semantic_count = 4;
    operations[1].operation_kind = CUGEO_GEOMETRY_CUDF_OP_FIELD;
    operations[1].subject_id = 41;
    operations[1].input0 = fields[0].field_id;
    operations[2].operation_kind = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
    operations[2].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL;
    operations[2].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
    operations[2].nullable = 1;
    operations[2].semantic_name = bytes("spatial:geom_from_wkb");
    operations[2].semantic_detail = bytes("binary_wkb");
    operations[2].subject_id = 42;
    operations[2].input0 = 1;
    operations[2].reference_count = 1;
    operations[2].semantic_offset = 4;
    operations[2].semantic_count = 3;

    for (auto& record : semantics) {
      record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    }
    semantics[0].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
    semantics[0].arguments[7] = 1;
    semantics[1].kind = CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT;
    auto& header = semantics[2];
    header.kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING;
    header.arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    header.arguments[1] = 1;
    auto contract = source_contract(CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
                                    ProgramFixture::kInputA,
                                    ProgramFixture::kDomain);
    store_digest(header.arguments + 2, contract);
    header.text0 = bytes(ProgramFixture::kInputA);
    header.text1 = bytes(ProgramFixture::kDomain);
    semantics[3].kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD;
    semantics[3].arguments[1] = 10;
    semantics[3].arguments[2] = fields[0].field_id;
    store_digest(semantics[3].arguments + 3, fields[0].type_digest);
    semantics[4].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
    semantics[4].tag = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
    semantics[4].arguments[7] = (std::uint64_t{1} << 32u) | 1u;
    semantics[5].kind = CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT;
    semantics[5].tag = 1;
    semantics[5].arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
    semantics[5].arguments[2] = 1;
    semantics[5].arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    semantics[5].arguments[4] = CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL;
    semantics[6].kind = CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT;
    semantics[6].tag = 1;
    semantics[6].arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
    semantics[6].arguments[2] = 1;
    semantics[6].arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    semantics[6].arguments[4] = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
    references[0] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_reference);
    references[0].kind = CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE;
    references[0].id = operations[1].subject_id;

    descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_desc);
    descriptor.stage_count = 3;
    descriptor.stages = stages.data();
    descriptor.stage_input_count = 2;
    descriptor.stage_inputs = stage_inputs.data();
    descriptor.boundary_count = 3;
    descriptor.boundaries = boundaries.data();
    descriptor.field_count = 1;
    descriptor.fields = fields.data();
    descriptor.operation_count = 3;
    descriptor.operations = operations.data();
    descriptor.reference_count = 1;
    descriptor.references = references.data();
    descriptor.semantic_count = 7;
    descriptor.semantics = semantics.data();
  }

  std::size_t text_bytes() const {
    std::size_t result{};
    for (std::size_t index = 0; index < descriptor.field_count; ++index) {
      result += fields[index].name.size;
    }
    for (std::size_t index = 0; index < descriptor.operation_count; ++index) {
      auto const& operation = operations[index];
      result += operation.semantic_name.size + operation.semantic_detail.size;
    }
    for (std::size_t index = 0; index < descriptor.semantic_count; ++index) {
      auto const& semantic = semantics[index];
      result += semantic.text0.size + semantic.text1.size;
    }
    return result;
  }
};

struct FakeNativeState {
  int magic{42};
  std::vector<VerifiedGeometryFacts> geometries;
};

inline void destroy_dummy(void* value) noexcept {
  delete static_cast<FakeNativeState*>(value);
}

inline TablePreflight table_metadata(std::pmr::memory_resource* resource,
                                     std::string_view input, std::uint32_t field_id,
                                     std::uint64_t rows = 7,
                                     std::string_view domain = ProgramFixture::kDomain) {
  TablePreflight table(resource);
  auto append = [&](std::string_view text) {
    cugeo::geometry::cudf::detail::TableTextIndex result{table.text.size(), text.size()};
    table.text.insert(table.text.end(), text.begin(), text.end());
    return result;
  };
  table.input_id = append(input);
  table.row_domain_name = append(domain);
  table.row_count = rows;
  table.table_version = {1, field_id};
  table.table_owner = {2, field_id};
  ColumnPreflight column{};
  column.field_id = field_id;
  column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
  column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
  auto const& authority = primitive_type(CUGEO_GEOMETRY_CUDF_TYPE_INT32, false);
  std::memcpy(column.type_digest.bytes, authority.type_digest.data(), 32);
  column.field_name = append(ProgramFixture::kName);
  column.row_count = rows;
  table.columns.push_back(column);
  table.field_index.emplace(field_id,
                            cugeo::geometry::cudf::detail::TableFieldIndexEntry{false, 0});
  return table;
}

inline bool ordinary_ok(void const* state, std::size_t ordinal,
                        ColumnPreflight const& column) noexcept {
  return state != nullptr && static_cast<FakeNativeState const*>(state)->magic == 42 &&
         ordinal < 1000000 && column.field_id != 0;
}

inline bool geometry_ok(void const* state, std::size_t ordinal,
                        VerifiedGeometryFacts* output) noexcept {
  if (state == nullptr || output == nullptr) return false;
  auto const& geometries = static_cast<FakeNativeState const*>(state)->geometries;
  if (ordinal >= geometries.size()) return false;
  *output = geometries[ordinal];
  return true;
}

inline constexpr BindingNativeOps kOps{ordinary_ok, geometry_ok};

using cugeo::geometry::cudf::test::FailingResource;

inline cugeo_geometry_cudf_status status(auto&& call) {
  try {
    call();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  } catch (std::bad_alloc const&) {
    return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  }
}

struct FixtureHandles {
  cugeo_geometry_cudf_context* context{};
  cugeo_geometry_cudf_program* program{};
  // One table per Read, in schema input order, and the Read each binds.
  std::vector<cugeo_geometry_cudf_table*> tables;
  std::vector<std::uint64_t> read_ids;

  FixtureHandles() = default;
  FixtureHandles(FixtureHandles const&) = delete;
  FixtureHandles& operator=(FixtureHandles const&) = delete;
  FixtureHandles(FixtureHandles&& other) noexcept
      : context(std::exchange(other.context, nullptr)),
        program(std::exchange(other.program, nullptr)),
        tables(std::move(other.tables)),
        read_ids(std::move(other.read_ids)) {
    other.tables.clear();
  }

  ~FixtureHandles() {
    for (auto* table : tables) cugeo::geometry::cudf::detail::release_table(table);
    if (program != nullptr) program->release();
    if (context != nullptr) context->release();
  }
};

inline FixtureHandles handles(auto& fixture, bool empty_tables = false,
                              std::uint64_t rows = 7,
                              TypeEntry const* spatial = nullptr,
                              char const* spatial_input_id = nullptr) {
  FixtureHandles result;
  cugeo_geometry_cudf_digest256 backend{};
  backend.bytes[0] = 1;
  result.context = cugeo::geometry::cudf::detail::create_test_context(
      backend, std::pmr::get_default_resource());
  result.program = cugeo::geometry::cudf::detail::copy_program(
      result.context, fixture.descriptor, ProgramPreflight{fixture.text_bytes()},
      std::pmr::get_default_resource());
  result.program->set_identity({9, 9});
  cugeo::geometry::cudf::detail::ProgramBindingSchema const schema(
      std::pmr::get_default_resource(), result.program->descriptor());
  auto inputs = schema.inputs();
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    auto input = schema.text(inputs[index].input_id);
    std::string_view id(reinterpret_cast<char const*>(input.data()), input.size());
    auto domain_bytes = schema.text(
        inputs[index].row_domain_name);
    std::string_view domain(reinterpret_cast<char const*>(domain_bytes.data()),
                            domain_bytes.size());
    auto source_fields = schema.fields_for_input(index);
    auto first_field = source_fields.empty() ? 1u : source_fields.front().field_id;
    auto metadata = table_metadata(std::pmr::get_default_resource(), id,
                                   first_field, rows, domain);
    auto field_name = [&](std::size_t field) {
      auto name = schema.text(source_fields[field].name);
      cugeo::geometry::cudf::detail::TableTextIndex range{metadata.text.size(),
                                                 name.size()};
      metadata.text.insert(metadata.text.end(), name.begin(), name.end());
      return range;
    };
    auto* native = new FakeNativeState;
    if (empty_tables) {
      metadata.columns.clear();
      metadata.field_index.clear();
    } else if (spatial != nullptr &&
               (spatial_input_id == nullptr || id == spatial_input_id)) {
      auto const column_template = metadata.columns.front();
      metadata.columns.clear();
      metadata.field_index.clear();
      for (std::size_t field = 0; field < source_fields.size(); ++field) {
        if (spatial_input_id != nullptr &&
            source_fields[field].logical_type != CUGEO_GEOMETRY_CUDF_TYPE_BINARY &&
            source_fields[field].logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            source_fields[field].logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) {
          auto column = column_template;
          column.field_id = source_fields[field].field_id;
          column.logical_type = source_fields[field].logical_type;
          column.decimal_precision = source_fields[field].decimal_precision;
          column.decimal_scale = source_fields[field].decimal_scale;
          column.time_unit = source_fields[field].time_unit;
          column.timestamp_adjusted_to_utc =
              source_fields[field].timestamp_adjusted_to_utc;
          column.type_digest = source_fields[field].type_digest;
          column.nullable = source_fields[field].nullable != 0;
          column.layout = source_fields[field].layout;
          column.field_name = field_name(field);
          auto const ordinal = metadata.columns.size();
          metadata.columns.push_back(column);
          metadata.field_index.emplace(
              column.field_id,
              cugeo::geometry::cudf::detail::TableFieldIndexEntry{false, ordinal});
          continue;
        }
        cugeo::geometry::cudf::detail::GeometryPreflight geometry{};
        geometry.field_id = source_fields[field].field_id;
        geometry.logical_type = spatial->logical_type;
        geometry.nullable = spatial->nullable != 0;
        geometry.layout = spatial->layout;
        geometry.field_name = field_name(field);
        std::memcpy(geometry.type_digest.bytes, spatial->type_digest.data(), 32);
        geometry.family_mask = spatial->family_mask;
        geometry.axes = spatial->axes;
        geometry.srid = spatial->srid;
        geometry.row_count = rows;
        geometry.provider_object_kind = 1;
        geometry.provider_object_version = 1;
        geometry.geometry_version = {3, geometry.field_id};
        geometry.geometry_owner = {4, geometry.field_id};
        geometry.row_domain_version = {5, 1};
        geometry.row_domain_owner = {6, 1};
        auto const ordinal = metadata.geometries.size();
        metadata.geometries.push_back(geometry);
        metadata.field_index.emplace(
            geometry.field_id,
            cugeo::geometry::cudf::detail::TableFieldIndexEntry{true, ordinal});
        VerifiedGeometryFacts facts{};
        facts.geometry_ordinal = ordinal;
        facts.field_id = geometry.field_id;
        facts.logical_type = geometry.logical_type;
        facts.nullable = geometry.nullable;
        facts.layout = geometry.layout;
        facts.type_digest = geometry.type_digest;
        facts.observed_family_mask = spatial->family_mask;
        facts.normalized_family_mask = spatial->family_mask;
        facts.observed_axes = spatial->axes;
        facts.normalized_axes = spatial->axes;
        facts.srid = spatial->srid;
        facts.rows = rows;
        facts.provider_object_kind = geometry.provider_object_kind;
        facts.provider_object_version = geometry.provider_object_version;
        facts.geometry_version = geometry.geometry_version;
        facts.geometry_owner = geometry.geometry_owner;
        facts.row_domain_version = geometry.row_domain_version;
        facts.row_domain_owner = geometry.row_domain_owner;
        native->geometries.push_back(facts);
      }
    } else {
      auto const column_template = metadata.columns.front();
      metadata.columns.clear();
      metadata.field_index.clear();
      for (std::size_t field = 0; field < source_fields.size(); ++field) {
        auto column = column_template;
        column.field_id = source_fields[field].field_id;
        column.logical_type = source_fields[field].logical_type;
        column.decimal_precision = source_fields[field].decimal_precision;
        column.decimal_scale = source_fields[field].decimal_scale;
        column.time_unit = source_fields[field].time_unit;
        column.timestamp_adjusted_to_utc =
            source_fields[field].timestamp_adjusted_to_utc;
        column.type_digest = source_fields[field].type_digest;
        column.nullable = source_fields[field].nullable != 0;
        column.layout = source_fields[field].layout;
        column.field_name = field_name(field);
        auto const ordinal = metadata.columns.size();
        metadata.columns.push_back(column);
        metadata.field_index.emplace(
            column.field_id,
            cugeo::geometry::cudf::detail::TableFieldIndexEntry{false, ordinal});
      }
    }
    result.tables.push_back(cugeo::geometry::cudf::detail::copy_table(
        result.context, metadata, std::pmr::get_default_resource(), native,
        destroy_dummy));
    result.read_ids.push_back(inputs[index].read_id);
  }
  return result;
}

inline std::vector<cugeo_geometry_cudf_execution_input> execution_inputs(FixtureHandles const& handles) {
  std::vector<cugeo_geometry_cudf_execution_input> result;
  for (std::size_t index = 0; index < handles.tables.size(); ++index) {
    auto* table = handles.tables[index];
    auto const& metadata = table->metadata();
    auto input = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
    auto text = std::span(metadata.text.data() + metadata.input_id.offset,
                          metadata.input_id.size);
    input.input_id = {text.data(), text.size()};
    input.read_id = handles.read_ids[index];
    input.table = table;
    input.table_owner = metadata.table_owner;
    input.table_version = metadata.table_version;
    result.push_back(input);
  }
  return result;
}

inline cugeo_geometry_cudf_execute_desc execute_desc(cugeo_geometry_cudf_program const& program,
                                       std::span<cugeo_geometry_cudf_execution_input const> inputs) {
  auto result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execute_desc);
  result.input_count = inputs.size();
  result.inputs = inputs.empty() ? nullptr : inputs.data();
  result.expected_program_identity = program.info().program_identity;
  return result;
}

// Cases in execution_binding_geometry_test.cpp.
void geometry_binding();
void wkb_sidecar_binding();
void wkb_forms_binding();
void narrowed_geometry_binding();
void zero_row_geometry_evidence();

}

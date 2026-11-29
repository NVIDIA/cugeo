// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "read_binding_validation.hpp"

#include "api_boundary.hpp"
#include "program_validation_support.hpp"

#include <algorithm>
#include <set>

namespace cugeo::geometry::cudf::detail {
namespace {

std::pmr::string text(cugeo_geometry_cudf_bytes bytes, std::pmr::memory_resource* resource) {
  return bytes.size == 0
             ? std::pmr::string(resource)
             : std::pmr::string(reinterpret_cast<char const*>(bytes.data),
                                static_cast<std::size_t>(bytes.size), resource);
}

bool same(cugeo_geometry_cudf_bytes left, cugeo_geometry_cudf_bytes right) noexcept {
  return left.size == right.size &&
         (left.size == 0 ||
          std::equal(left.data, left.data + static_cast<std::size_t>(left.size), right.data));
}

}

void ReadBindingValidator::validate(
    cugeo_geometry_cudf_program_operation const& read, std::span<cugeo_geometry_cudf_semantic_record const> records,
    bool read_stage, std::span<cugeo_geometry_cudf_semantic_record const> boundary_records,
    std::span<cugeo_geometry_cudf_program_field const> boundary_fields) {
  auto const& capability = records.front();
  auto const values = static_cast<std::size_t>(capability.arguments[7] >> 32u) +
                      static_cast<std::uint32_t>(capability.arguments[7]);
  auto const tail = records.subspan(1 + values);
  auto const& header = tail.front();
  auto const mappings = tail.subspan(1);
  auto const outputs = static_cast<std::uint32_t>(capability.arguments[7]);
  auto const inputs = static_cast<std::size_t>(capability.arguments[7] >> 32u);
  if (mappings.size() != outputs)
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "Read output arity");
  if (!same(header.text0, read.semantic_name)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "Read binding header echoes");
  }
  if (read_stage) {
    if (boundary_records.size() < 2 || mappings.size() != boundary_fields.size() ||
        boundary_records[1].tag != CUGEO_GEOMETRY_CUDF_ROW_SOURCE ||
        !same(header.text0, boundary_records[1].text0) ||
        !same(header.text1, boundary_records[1].text1)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "Read binding header echoes");
    }
  }

  auto input_id = text(header.text0, resource_);
  Input declared{header.arguments[0], text(header.text1, resource_),
                 {header.arguments[2], header.arguments[3], header.arguments[4],
                  header.arguments[5]}};
  auto [input, inserted] = inputs_.try_emplace(input_id, declared);
  if (!inserted && (input->second.shape != declared.shape ||
                    input->second.domain != declared.domain ||
                    input->second.contract != declared.contract)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "repeated Read source declaration");
  }

  std::pmr::set<std::uint64_t> source_ids(resource_);
  std::pmr::set<std::uint64_t> output_ids(resource_);
  for (std::size_t ordinal = 0; ordinal < mappings.size(); ++ordinal) {
    auto const& mapping = mappings[ordinal];
    if (!source_ids.insert(mapping.arguments[1]).second ||
        !output_ids.insert(mapping.arguments[2]).second ||
        (read_stage && mapping.arguments[2] != boundary_fields[ordinal].field_id)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "Read field mapping");
    }
    Words const contract{mapping.arguments[3], mapping.arguments[4], mapping.arguments[5],
                         mapping.arguments[6]};
    auto const& value = records[1 + inputs + ordinal];
    if (mapping.arguments[7] != CUGEO_GEOMETRY_CUDF_READ_DECODE_NONE && value.arguments[1] != CUGEO_GEOMETRY_CUDF_TYPE_BINARY)
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "checked decode requires a Binary Read field");
    if (spatial_logical_type(value.arguments[1]) && value.geometry_family_mask != 0) {
      auto const digest = program_validation::digest_from_words_le(mapping.arguments + 3);
      if (!program_validation::bytes_equal(value.text0, digest) ||
          (read_stage && (!program_validation::bytes_equal(value.text0,
                              boundary_fields[ordinal].type_digest) ||
                          boundary_fields[ordinal].logical_type != value.arguments[1] ||
                          boundary_fields[ordinal].nullable != value.arguments[2] ||
                          boundary_fields[ordinal].layout != value.arguments[4])))
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "Read geometry source/output facts");
    }
    auto [source, fresh] = sources_.try_emplace(
        {input_id, static_cast<std::uint32_t>(mapping.arguments[1])}, contract);
    if (!fresh && source->second != contract) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "overlapping Read source field contract");
    }
  }
}

}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "program_records.hpp"

#include "api_boundary.hpp"
#include "logical_type_contract.hpp"
#include "identity.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <numeric>

namespace {

struct ByteVectorLess {
  bool operator()(std::pmr::vector<std::uint8_t> const& left,
                  std::pmr::vector<std::uint8_t> const& right) const noexcept {
    return std::lexicographical_compare(left.begin(), left.end(), right.begin(),
                                        right.end());
  }
};

void copy_span(cugeo_geometry_cudf_bytes& destination, cugeo_geometry_cudf_bytes source,
               std::pmr::vector<std::uint8_t>& arena, std::size_t& cursor) {
  if (source.size == 0) {
    destination = {};
    return;
  }
  std::memcpy(arena.data() + cursor, source.data, static_cast<std::size_t>(source.size));
  destination.data = arena.data() + cursor;
  destination.size = source.size;
  cursor += static_cast<std::size_t>(source.size);
}

}

namespace cugeo::geometry::cudf::detail {

ProgramBindingSchema::ProgramBindingSchema(std::pmr::memory_resource* resource,
                                           cugeo_geometry_cudf_program_desc const& descriptor)
    : inputs_(resource), fields_(resource), reads_(resource),
      read_fields_(resource), input_lookup_(resource), source_lookup_(resource),
      text_(resource) {
  // Reads of one source agree on its declaration and on each source field
  // they share; the first Read of each source is its reference.
  using SourceKey = std::pmr::vector<std::uint8_t>;
  std::pmr::map<SourceKey, std::size_t, ByteVectorLess> source_reads(resource);
  std::pmr::map<std::pair<std::size_t, std::uint32_t>, std::size_t> source_fields(resource);
  auto digest_from_words = [](std::uint64_t const* words) {
    cugeo_geometry_cudf_digest256 result{};
    for (std::size_t word = 0; word < 4; ++word) {
      for (unsigned byte = 0; byte < 8; ++byte) {
        result.bytes[word * 8 + byte] =
            static_cast<std::uint8_t>(words[word] >> (byte * 8u));
      }
    }
    return result;
  };

  auto read_count = static_cast<std::size_t>(std::count_if(
      descriptor.operations, descriptor.operations + descriptor.operation_count,
      [](auto const& operation) { return operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ; }));
  reads_.reserve(read_count);
  inputs_.reserve(read_count);
  fields_.reserve(static_cast<std::size_t>(descriptor.field_count));
  read_fields_.reserve(static_cast<std::size_t>(descriptor.field_count));

  // One input per Read, binding that Read's own fields.
  for (std::size_t operation_index = 0;
       operation_index < static_cast<std::size_t>(descriptor.operation_count);
       ++operation_index) {
    auto const& operation = descriptor.operations[operation_index];
    if (operation.operation_kind != CUGEO_GEOMETRY_CUDF_OP_READ) continue;
    auto const& boundary = descriptor.boundaries[operation.stage_id];
    auto const& capability = descriptor.semantics[operation.semantic_offset];
    auto const input_values = static_cast<std::size_t>(capability.arguments[7] >> 32u);
    auto const output_values = static_cast<std::size_t>(
        static_cast<std::uint32_t>(capability.arguments[7]));
    auto const tail_offset = static_cast<std::size_t>(operation.semantic_offset) + 1 +
                             input_values + output_values;
    auto const& header = descriptor.semantics[tail_offset];

    auto const input_index = inputs_.size();
    ProgramBindingInput input{};
    input.read_id = operation.subject_id;
    input.shape = static_cast<std::uint32_t>(header.arguments[0]);
    input.input_id = append(header.text0);
    input.row_domain_name = append(header.text1);
    input.source_contract_digest = digest_from_words(header.arguments + 2);
    input.field_offset = fields_.size();
    input.field_count = static_cast<std::size_t>(header.arguments[1]);
    SourceKey source(header.text0.data, header.text0.data + header.text0.size, resource);
    auto const [reference, first_read] =
        source_reads.try_emplace(std::move(source), input_index);
    if (!first_read) {
      auto const& declared = inputs_[reference->second];
      auto const equal_text = [&](ProgramBindingTextRange range, cugeo_geometry_cudf_bytes value) {
        auto const stored = text(range);
        return std::equal(stored.begin(), stored.end(), value.data,
                          value.data + value.size);
      };
      if (declared.shape != input.shape || !equal_text(declared.row_domain_name, header.text1) ||
          !std::equal(std::begin(declared.source_contract_digest.bytes),
                      std::end(declared.source_contract_digest.bytes),
                      std::begin(input.source_contract_digest.bytes))) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "repeated Read source declaration");
      }
    }

    ProgramBindingRead read{};
    read.relation_id = operation.subject_id;
    read.input_index = input_index;
    read.field_offset = read_fields_.size();
    read.field_count = input.field_count;
    for (std::size_t ordinal = 0; ordinal < read.field_count; ++ordinal) {
      auto const& mapping = descriptor.semantics[tail_offset + 1 + ordinal];
      auto const& output = descriptor.fields[
          static_cast<std::size_t>(boundary.field_offset) + ordinal];
      auto const source_id = static_cast<std::uint32_t>(mapping.arguments[1]);
      ProgramBindingField field{source_id,
                                output.logical_type,
                                output.decimal_precision,
                                output.decimal_scale,
                                output.time_unit,
                                output.timestamp_adjusted_to_utc,
                                output.nullable,
                                output.layout,
                                append(output.name),
                                digest_from_words(mapping.arguments + 3)};
      auto const& value = descriptor.semantics[
          static_cast<std::size_t>(operation.semantic_offset) + 1 + input_values + ordinal];
      if (spatial_logical_type(field.logical_type)) {
        field.geometry_family_mask = value.geometry_family_mask;
        field.geometry_srid = value.geometry_srid;
        field.geometry_flags = value.geometry_flags;
      }
      auto const [shared, first_field] = source_fields.try_emplace(
          std::pair{reference->second, source_id}, fields_.size());
      if (!first_field) {
        auto const& existing = fields_[shared->second];
        auto const existing_name = text(existing.name);
        auto const name = text(field.name);
        if (existing.logical_type != field.logical_type ||
            existing.decimal_precision != field.decimal_precision ||
            existing.decimal_scale != field.decimal_scale ||
            existing.time_unit != field.time_unit ||
            existing.timestamp_adjusted_to_utc != field.timestamp_adjusted_to_utc ||
            existing.nullable != field.nullable || existing.layout != field.layout ||
            existing.geometry_family_mask != field.geometry_family_mask ||
            existing.geometry_srid != field.geometry_srid ||
            existing.geometry_flags != field.geometry_flags ||
            !std::equal(existing_name.begin(), existing_name.end(), name.begin(),
                        name.end()) ||
            !std::equal(std::begin(existing.type_digest.bytes),
                        std::end(existing.type_digest.bytes),
                        std::begin(field.type_digest.bytes))) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "overlapping Read source field contract");
        }
      }
      fields_.push_back(field);
      read_fields_.push_back({ordinal, static_cast<std::uint32_t>(mapping.arguments[2])});
    }
    inputs_.push_back(input);
    reads_.push_back(read);
  }

  input_lookup_.resize(inputs_.size());
  std::iota(input_lookup_.begin(), input_lookup_.end(), std::size_t{0});
  std::sort(input_lookup_.begin(), input_lookup_.end(), [&](auto left, auto right) {
    return inputs_[left].read_id < inputs_[right].read_id;
  });
  for (std::size_t index = 1; index < input_lookup_.size(); ++index) {
    if (inputs_[input_lookup_[index - 1]].read_id == inputs_[input_lookup_[index]].read_id) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "two Reads share one relation");
    }
  }
  source_lookup_.reserve(fields_.size());
  for (std::size_t input_index = 0; input_index < inputs_.size(); ++input_index) {
    auto const& input = inputs_[input_index];
    for (std::size_t offset = 0; offset < input.field_count; ++offset) {
      auto const field_index = input.field_offset + offset;
      source_lookup_.push_back({input_index, fields_[field_index].field_id, field_index});
    }
  }
  std::sort(source_lookup_.begin(), source_lookup_.end(), [](auto const& left,
                                                              auto const& right) {
    return std::pair{left.input_index, left.field_id} <
           std::pair{right.input_index, right.field_id};
  });
  for (std::size_t index = 1; index < source_lookup_.size(); ++index) {
    auto const& previous = source_lookup_[index - 1];
    auto const& current = source_lookup_[index];
    if (previous.input_index == current.input_index && previous.field_id == current.field_id) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "Read maps one source field twice");
    }
  }
}

ProgramBindingTextRange ProgramBindingSchema::append(cugeo_geometry_cudf_bytes value) {
  ProgramBindingTextRange result{text_.size(), static_cast<std::size_t>(value.size)};
  if (value.size != 0) {
    text_.insert(text_.end(), value.data,
                 value.data + static_cast<std::size_t>(value.size));
  }
  return result;
}

std::span<ProgramBindingField const> ProgramBindingSchema::fields_for_input(
    std::size_t index) const noexcept {
  if (index >= inputs_.size()) return {};
  auto const& input = inputs_[index];
  if (input.field_offset > fields_.size() ||
      input.field_count > fields_.size() - input.field_offset) {
    return {};
  }
  if (input.field_count == 0) return {};
  return {fields_.data() + input.field_offset, input.field_count};
}

std::span<ProgramBindingReadField const> ProgramBindingSchema::fields_for_read(
    std::size_t index) const noexcept {
  if (index >= reads_.size()) return {};
  auto const& read = reads_[index];
  if (read.field_offset > read_fields_.size() ||
      read.field_count > read_fields_.size() - read.field_offset) {
    return {};
  }
  if (read.field_count == 0) return {};
  return {read_fields_.data() + read.field_offset, read.field_count};
}

ProgramBindingField const* ProgramBindingSchema::source_field_for_read(
    std::size_t read_index, std::size_t mapping_index) const noexcept {
  if (read_index >= reads_.size()) return nullptr;
  auto const& read = reads_[read_index];
  auto mappings = fields_for_read(read_index);
  auto source_fields = fields_for_input(read.input_index);
  if (mapping_index >= mappings.size()) return nullptr;
  auto const source_offset = mappings[mapping_index].source_field_offset;
  if (source_offset >= source_fields.size()) return nullptr;
  return source_fields.data() + source_offset;
}

std::span<std::uint8_t const> ProgramBindingSchema::text(
    ProgramBindingTextRange range) const noexcept {
  if (range.offset > text_.size() || range.size > text_.size() - range.offset) return {};
  if (range.size == 0) return {};
  return {text_.data() + range.offset, range.size};
}

std::optional<std::size_t> ProgramBindingSchema::find_read_input(
    std::uint64_t read_id) const noexcept {
  auto found = std::lower_bound(
      input_lookup_.begin(), input_lookup_.end(), read_id,
      [&](std::size_t index, std::uint64_t sought) { return inputs_[index].read_id < sought; });
  if (found == input_lookup_.end() || inputs_[*found].read_id != read_id) return std::nullopt;
  return *found;
}

std::optional<std::size_t> ProgramBindingSchema::find_input(
    std::span<std::uint8_t const> input_id) const noexcept {
  std::optional<std::size_t> found;
  for (std::size_t index = 0; index < inputs_.size(); ++index) {
    auto const candidate = text(inputs_[index].input_id);
    if (!std::equal(candidate.begin(), candidate.end(), input_id.begin(), input_id.end())) {
      continue;
    }
    if (found.has_value()) return std::nullopt;
    found = index;
  }
  return found;
}

ProgramBindingField const* ProgramBindingSchema::find_source_field(
    std::size_t input_index, std::uint32_t field_id) const noexcept {
  if (input_index >= inputs_.size()) return nullptr;
  auto const key = std::pair{input_index, field_id};
  auto found = std::lower_bound(
      source_lookup_.begin(), source_lookup_.end(), key,
      [](ProgramBindingSourceLookup const& candidate, auto const& sought) {
        return std::pair{candidate.input_index, candidate.field_id} < sought;
      });
  if (found == source_lookup_.end() || found->input_index != input_index ||
      found->field_id != field_id) {
    return nullptr;
  }
  if (found->field_index >= fields_.size()) return nullptr;
  return fields_.data() + found->field_index;
}

}

cugeo_geometry_cudf_program::cugeo_geometry_cudf_program(std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* context,
                             cugeo_geometry_cudf_program_desc const& source, std::size_t text_bytes,
                             bool build_execution_schema)
    : RefCounted(resource),
      context_(context),
      descriptor_(source),
      stages_(resource),
      stage_inputs_(resource),
      boundaries_(resource),
      fields_(resource),
      operations_(resource),
      references_(resource),
      semantics_(resource),
      demands_(resource),
      text_(resource) {
  if (build_execution_schema) {
    execution_schema_.emplace(resource, source);
  }
  stages_.assign(source.stages, source.stages + source.stage_count);
  if (source.stage_input_count != 0) {
    stage_inputs_.assign(source.stage_inputs, source.stage_inputs + source.stage_input_count);
  }
  boundaries_.assign(source.boundaries, source.boundaries + source.boundary_count);
  if (source.field_count != 0) fields_.assign(source.fields, source.fields + source.field_count);
  operations_.assign(source.operations, source.operations + source.operation_count);
  if (source.reference_count != 0) {
    references_.assign(source.references, source.references + source.reference_count);
  }
  semantics_.assign(source.semantics, source.semantics + source.semantic_count);
  if (source.demand_count != 0) {
    demands_.assign(source.demands, source.demands + source.demand_count);
  }
  text_.resize(text_bytes);
  std::size_t cursor = 0;
  for (std::size_t i = 0; i < fields_.size(); ++i) {
    copy_span(fields_[i].name, source.fields[i].name, text_, cursor);
  }
  for (std::size_t i = 0; i < operations_.size(); ++i) {
    copy_span(operations_[i].semantic_name, source.operations[i].semantic_name, text_, cursor);
    copy_span(operations_[i].semantic_detail, source.operations[i].semantic_detail, text_, cursor);
  }
  for (std::size_t i = 0; i < semantics_.size(); ++i) {
    copy_span(semantics_[i].text0, source.semantics[i].text0, text_, cursor);
    copy_span(semantics_[i].text1, source.semantics[i].text1, text_, cursor);
  }
  descriptor_.stages = stages_.data();
  descriptor_.stage_inputs = stage_inputs_.empty() ? nullptr : stage_inputs_.data();
  descriptor_.boundaries = boundaries_.data();
  descriptor_.fields = fields_.empty() ? nullptr : fields_.data();
  descriptor_.operations = operations_.data();
  descriptor_.references = references_.empty() ? nullptr : references_.data();
  descriptor_.semantics = semantics_.data();
  descriptor_.demands = demands_.empty() ? nullptr : demands_.data();

  info_ = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_info);
  std::copy_n(source.contract_digest, 64, info_.contract_digest);
  info_.operation_count = source.operation_count;
  info_.reference_count = source.reference_count;
  info_.physical_program_seal = source.physical_program_seal;
  info_.result_contract_digest = source.result_contract_digest;
  info_.bound_backend_digest = source.required_backend_digest;
  context_->retain();
}

void cugeo_geometry_cudf_program::destroy() noexcept {
  auto* context = context_;
  cugeo::geometry::cudf::detail::destroy_object(this);
  context->release();
}

namespace cugeo::geometry::cudf::detail {

cugeo_geometry_cudf_program* copy_program(cugeo_geometry_cudf_context* context,
                            cugeo_geometry_cudf_program_desc const& descriptor,
                            ProgramPreflight preflight,
                            std::pmr::memory_resource* resource) {
  auto* program = allocate_object<cugeo_geometry_cudf_program>(
      resource, context, descriptor, preflight.text_bytes,
      preflight.build_execution_schema);
  program->set_digest(normalized_program_digest(program->descriptor()));
  program->set_identity(next_identity());
  return program;
}

}

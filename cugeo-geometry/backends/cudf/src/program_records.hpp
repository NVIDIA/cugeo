// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "context_core.hpp"
#include "program_execution_schema.hpp"
#include "ref_counted.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <memory_resource>
#include <optional>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail {

struct ProgramBindingTextRange {
  std::size_t offset{};
  std::size_t size{};
};

struct ProgramBindingField {
  std::uint32_t field_id{};
  std::uint32_t logical_type{};
  std::int32_t decimal_precision{};
  std::int32_t decimal_scale{};
  std::uint32_t time_unit{};
  std::uint32_t timestamp_adjusted_to_utc{};
  std::uint32_t nullable{};
  std::uint32_t layout{};
  ProgramBindingTextRange name{};
  cugeo_geometry_cudf_digest256 type_digest{};
  std::uint32_t geometry_family_mask{};
  std::int32_t geometry_srid{};
  std::uint64_t geometry_flags{};
};

// The source one Read binds: each Read has its own input, so two Reads of one
// source have two inputs with one input_id.
struct ProgramBindingInput {
  std::uint64_t read_id{};
  std::uint32_t shape{};
  ProgramBindingTextRange input_id{};
  ProgramBindingTextRange row_domain_name{};
  cugeo_geometry_cudf_digest256 source_contract_digest{};
  std::size_t field_offset{};
  std::size_t field_count{};
};

struct ProgramBindingReadField {
  // Offset within fields_for_input(read.input_index), never a global index.
  std::size_t source_field_offset{};
  std::uint32_t output_field_id{};
};

struct ProgramBindingRead {
  std::uint64_t relation_id{};
  std::size_t input_index{};
  std::size_t field_offset{};
  std::size_t field_count{};
};

struct ProgramBindingSourceLookup {
  std::size_t input_index{};
  std::uint32_t field_id{};
  std::size_t field_index{};
};

class ProgramBindingSchema {
 public:
  // The Read schema of a validated descriptor, in descriptor Read order.
  ProgramBindingSchema(std::pmr::memory_resource* resource,
                       cugeo_geometry_cudf_program_desc const& descriptor);

  std::span<ProgramBindingInput const> inputs() const noexcept { return inputs_; }
  std::span<ProgramBindingField const> fields_for_input(std::size_t index) const noexcept;
  std::span<ProgramBindingRead const> reads() const noexcept { return reads_; }
  std::span<ProgramBindingReadField const> fields_for_read(std::size_t index) const noexcept;
  ProgramBindingField const* source_field_for_read(
      std::size_t read_index, std::size_t mapping_index) const noexcept;
  std::span<std::uint8_t const> text(ProgramBindingTextRange range) const noexcept;
  // The input of the Read whose relation ID is `read_id`.
  std::optional<std::size_t> find_read_input(std::uint64_t read_id) const noexcept;
  // The input of the one Read of source `input_id`; none when no Read or
  // several Reads name it.
  std::optional<std::size_t> find_input(std::span<std::uint8_t const> input_id) const noexcept;
  ProgramBindingField const* find_source_field(std::size_t input_index,
                                                std::uint32_t field_id) const noexcept;

 private:
  ProgramBindingTextRange append(cugeo_geometry_cudf_bytes value);

  std::pmr::vector<ProgramBindingInput> inputs_;
  std::pmr::vector<ProgramBindingField> fields_;
  std::pmr::vector<ProgramBindingRead> reads_;
  std::pmr::vector<ProgramBindingReadField> read_fields_;
  std::pmr::vector<std::size_t> input_lookup_;
  std::pmr::vector<ProgramBindingSourceLookup> source_lookup_;
  std::pmr::vector<std::uint8_t> text_;
};

}

struct cugeo_geometry_cudf_program final : cugeo::geometry::cudf::detail::RefCounted {
  cugeo_geometry_cudf_program(std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* context,
                cugeo_geometry_cudf_program_desc const& descriptor, std::size_t text_bytes,
                bool build_execution_schema);

  cugeo_geometry_cudf_program_desc const& descriptor() const noexcept { return descriptor_; }
  cugeo_geometry_cudf_program_info const& info() const noexcept { return info_; }
  cugeo_geometry_cudf_context* context() const noexcept { return context_; }
  cugeo::geometry::cudf::detail::ProgramExecutionSchema const* execution_schema() const noexcept {
    return execution_schema_ ? &*execution_schema_ : nullptr;
  }
  std::uint64_t creator_pid() const noexcept { return context_->creator_pid(); }
  void set_digest(cugeo_geometry_cudf_digest256 value) noexcept { info_.normalized_record_digest = value; }
  void set_identity(cugeo_geometry_cudf_identity value) noexcept { info_.program_identity = value; }
  std::pmr::memory_resource* resource_for_destroy() const noexcept { return resource(); }

 private:
  void destroy() noexcept override;
  cugeo_geometry_cudf_context* context_{};
  cugeo_geometry_cudf_program_desc descriptor_{};
  cugeo_geometry_cudf_program_info info_{};
  std::pmr::vector<cugeo_geometry_cudf_program_stage> stages_;
  std::pmr::vector<std::uint32_t> stage_inputs_;
  std::pmr::vector<cugeo_geometry_cudf_program_boundary> boundaries_;
  std::pmr::vector<cugeo_geometry_cudf_program_field> fields_;
  std::pmr::vector<cugeo_geometry_cudf_program_operation> operations_;
  std::pmr::vector<cugeo_geometry_cudf_program_reference> references_;
  std::pmr::vector<cugeo_geometry_cudf_semantic_record> semantics_;
  std::pmr::vector<cugeo_geometry_cudf_stage_demand> demands_;
  std::pmr::vector<std::uint8_t> text_;
  std::optional<cugeo::geometry::cudf::detail::ProgramExecutionSchema> execution_schema_;
};

namespace cugeo::geometry::cudf::detail {

struct ProgramPreflight {
  std::size_t text_bytes{};
  bool build_execution_schema{};
};

// The ScalarCall value-type rule (overload detail x operand/result types), the
// native mirror of Rust's validate_call_value_types; exposed for parity tests.
bool program_call_value_types_valid(cugeo_geometry_cudf_program_operation const& operation,
                                    std::span<cugeo_geometry_cudf_semantic_record const> inputs) noexcept;

ProgramPreflight validate_program_records(cugeo_geometry_cudf_program_desc const& descriptor,
                                          std::pmr::memory_resource* resource);
ProgramPreflight validate_program(cugeo_geometry_cudf_context const& context,
                                  cugeo_geometry_cudf_program_desc const& descriptor,
                                  std::pmr::memory_resource* resource);
cugeo_geometry_cudf_program* copy_program(cugeo_geometry_cudf_context* context,
                            cugeo_geometry_cudf_program_desc const& descriptor,
                            ProgramPreflight preflight,
                            std::pmr::memory_resource* resource);
cugeo_geometry_cudf_digest256 normalized_program_digest(cugeo_geometry_cudf_program_desc const& descriptor) noexcept;

}

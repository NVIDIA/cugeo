// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns the result plan: the mapping from a program's Result fields to the
// columns its execution publishes. Does not own the columns, their
// publication records (result_records.hpp) or execution.

#include "program_execution_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail {

struct ResultOutputMapping final {
  std::size_t result_field_ordinal{};
  std::size_t read_index{};
  std::size_t input_index{};
  std::size_t source_field_offset{};
  std::size_t table_field_ordinal{};
  std::uint32_t source_field_id{};
  std::uint32_t result_field_id{};
  std::uint32_t logical_type{};
  std::uint32_t nullable{};
  std::uint32_t layout{};
};

class ResultPlan final {
 public:
  ResultPlan(ResultPlan const&) = delete;
  ResultPlan& operator=(ResultPlan const&) = delete;
  ResultPlan(ResultPlan&&) = delete;
  ResultPlan& operator=(ResultPlan&&) = delete;

  [[nodiscard]] std::uint32_t shape() const noexcept { return shape_; }
  [[nodiscard]] std::uint64_t row_count() const noexcept { return row_count_; }
  [[nodiscard]] cugeo_geometry_cudf_identity row_domain_version() const noexcept {
    return row_domain_version_;
  }
  [[nodiscard]] cugeo_geometry_cudf_identity row_domain_owner() const noexcept {
    return row_domain_owner_;
  }
  [[nodiscard]] cugeo_geometry_cudf_digest256 const& result_contract_digest() const noexcept {
    return result_contract_digest_;
  }
  [[nodiscard]] cugeo_geometry_cudf_digest256 const& physical_program_seal() const noexcept {
    return physical_program_seal_;
  }
  [[nodiscard]] std::span<ResultOutputMapping const> outputs() const noexcept {
    return outputs_;
  }

 private:
  friend std::unique_ptr<ResultPlan> build_transformed_result_plan(
      ProgramExecutionSchema const&, std::uint64_t, cugeo_geometry_cudf_identity,
      cugeo_geometry_cudf_identity, std::pmr::memory_resource*);

  explicit ResultPlan(std::pmr::memory_resource* resource) : outputs_(resource) {}

  std::uint32_t shape_{};
  std::uint64_t row_count_{};
  cugeo_geometry_cudf_identity row_domain_version_{};
  cugeo_geometry_cudf_identity row_domain_owner_{};
  cugeo_geometry_cudf_digest256 result_contract_digest_{};
  cugeo_geometry_cudf_digest256 physical_program_seal_{};
  std::pmr::vector<ResultOutputMapping> outputs_;
};

// The plan of a result whose columns are a transformed table, one column per
// Result field in order, with no source column carried through.
[[nodiscard]] std::unique_ptr<ResultPlan> build_transformed_result_plan(
    ProgramExecutionSchema const&, std::uint64_t row_count,
    cugeo_geometry_cudf_identity row_domain_version, cugeo_geometry_cudf_identity row_domain_owner,
    std::pmr::memory_resource*);

}

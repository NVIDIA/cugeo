// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "execution_binding.hpp"
#include "program_execution_schema.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <span>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {

struct ExecuteParameter final {
  std::uint32_t logical_type{};
  bool valid{};
  std::uint64_t value_bits{};
  ProgramExecutionTextRange name{};
  ProgramExecutionTextRange text{};
};

// How a stage program's tables bind (the stage executor owns its Read schema
// and READ-stage decode proof).
struct StageProgramBinder final {
  void const* state{};
  std::unique_ptr<ProgramTableBinding> (*bind)(
      void const* state, cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
      cugeo_geometry_cudf_execute_desc const& descriptor, std::pmr::memory_resource* resource,
      BindingNativeOps const& native_ops){};
};

class ExecutePreflight final {
 public:
  ExecutePreflight(ExecutePreflight const&) = delete;
  ExecutePreflight& operator=(ExecutePreflight const&) = delete;
  ExecutePreflight(ExecutePreflight&&) = delete;
  ExecutePreflight& operator=(ExecutePreflight&&) = delete;
  ~ExecutePreflight() = default;

  [[nodiscard]] ProgramTableBinding const& binding() const noexcept {
    return *binding_;
  }
  [[nodiscard]] std::unique_ptr<ProgramTableBinding> take_binding() noexcept {
    return std::move(binding_);
  }
  [[nodiscard]] std::span<ExecuteParameter const> parameters() const noexcept {
    return parameters_;
  }
  [[nodiscard]] std::span<std::uint8_t const> text(
      ProgramExecutionTextRange range) const noexcept;
  [[nodiscard]] std::array<std::uint64_t, 4> const& envelopes() const noexcept {
    return envelopes_;
  }
  [[nodiscard]] cugeo_geometry_cudf_identity result_version() const noexcept {
    return result_version_;
  }
  [[nodiscard]] cugeo_geometry_cudf_identity result_owner() const noexcept {
    return result_owner_;
  }
  [[nodiscard]] cugeo_geometry_cudf_identity row_domain_version() const noexcept {
    return row_domain_version_;
  }
  [[nodiscard]] cugeo_geometry_cudf_identity row_domain_owner() const noexcept {
    return row_domain_owner_;
  }
  [[nodiscard]] cugeo_geometry_cudf_result_contract_identity const& contract() const noexcept {
    return contract_;
  }
  [[nodiscard]] bool result_rows_known() const noexcept { return rows_known_; }
  [[nodiscard]] std::uint64_t result_rows() const noexcept { return result_rows_; }

 private:
  friend std::unique_ptr<ExecutePreflight> validate_execute(
      cugeo_geometry_cudf_context*, cugeo_geometry_cudf_program*, cugeo_geometry_cudf_execute_desc const*,
      std::pmr::memory_resource*, BindingNativeOps const&,
      StageProgramBinder const*);

  explicit ExecutePreflight(std::pmr::memory_resource* resource)
      : parameters_(resource), text_(resource) {}
  ProgramExecutionTextRange append(cugeo_geometry_cudf_bytes value);

  std::unique_ptr<ProgramTableBinding> binding_;
  std::pmr::vector<ExecuteParameter> parameters_;
  std::pmr::vector<std::uint8_t> text_;
  std::array<std::uint64_t, 4> envelopes_{};
  cugeo_geometry_cudf_identity result_version_{};
  cugeo_geometry_cudf_identity result_owner_{};
  cugeo_geometry_cudf_identity row_domain_version_{};
  cugeo_geometry_cudf_identity row_domain_owner_{};
  cugeo_geometry_cudf_result_contract_identity contract_{};
  bool rows_known_{};
  std::uint64_t result_rows_{};
};

// The request checks every execute route shares: non-null handles, one
// process and context, the descriptor header, identities, the result
// contract shape, the expected program identity and the input elements.
void validate_execute_request(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
                              cugeo_geometry_cudf_execute_desc const* descriptor);

// Pure CPU admission. It copies all execution metadata, retains the immutable
// program/table binding, and performs no CUDA query, allocation, wait, or enqueue.
// `stage_binder` binds the program's tables.
[[nodiscard]] std::unique_ptr<ExecutePreflight> validate_execute(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
    cugeo_geometry_cudf_execute_desc const* descriptor, std::pmr::memory_resource* resource,
    BindingNativeOps const& native_ops, StageProgramBinder const* stage_binder);

}

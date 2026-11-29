// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Stage-program execution binding. The executor derives the Read schema from
// the validated descriptor (each Read sits alone in its READ stage, so its
// stage boundary is its output) and proves adapter-decoded WKB through the
// StagePlan's value lineage.

#include "execute_preflight.hpp"
#include "execution_binding.hpp"
#include "program_records.hpp"
#include "stage_plan/stage_plan.hpp"

#include <memory>
#include <memory_resource>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

class StageBinder final {
 public:
  // `plan` must have been built from `program->descriptor()`; both must
  // outlive the binder.
  StageBinder(cugeo_geometry_cudf_program const& program, StagePlan const& plan,
              std::pmr::memory_resource* resource);
  StageBinder(StageBinder const&) = delete;
  StageBinder& operator=(StageBinder const&) = delete;

  [[nodiscard]] ProgramBindingSchema const& schema() const noexcept {
    return schema_;
  }
  // The validate_execute / StreamedInputFeed hook.
  [[nodiscard]] StageProgramBinder const& hook() const noexcept { return hook_; }

  [[nodiscard]] std::unique_ptr<ProgramTableBinding> bind(
      cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
      cugeo_geometry_cudf_execute_desc const& descriptor, std::pmr::memory_resource* resource,
      BindingNativeOps const& native_ops) const;

  // Plan Read relation of binding Read `read_index`.
  [[nodiscard]] std::size_t read_relation(std::size_t read_index) const {
    return plan_.reads()[read_index];
  }

  // The proof, exposed for hostile CPU tests: how binding Read `read_index`
  // uses its Binary field `mapping_index` (StagePlan decode proof and field
  // liveness).
  [[nodiscard]] WkbFieldDemand read_mapping_demand(std::size_t read_index,
                                                   std::size_t mapping_index) const;

 private:
  StagePlan const& plan_;
  ProgramBindingSchema schema_;
  StageProgramBinder hook_{};
};

}

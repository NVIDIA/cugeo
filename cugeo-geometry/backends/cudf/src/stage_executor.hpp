// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

namespace cugeo::geometry::cudf::detail {
struct NativeResultOps;
class NativePrimaryContextScope;
}

#include "execute_preflight.hpp"
#include "partitioned_input.hpp"
#include "stage_plan/stage_binding.hpp"
#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_roles.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail {

// A program admitted for execution on the CPU (admit_stage_program): its
// StagePlan, Read binder, execute preflight (which retains the program and
// the input tables) and input choice.
struct AdmittedStageProgram final {
  explicit AdmittedStageProgram(std::pmr::memory_resource* resource) noexcept
      : resource(resource), streamed(resource), partitioned(resource) {}
  AdmittedStageProgram(AdmittedStageProgram const&) = delete;
  AdmittedStageProgram& operator=(AdmittedStageProgram const&) = delete;
  ~AdmittedStageProgram();

  cugeo_geometry_cudf_context* context{};
  cugeo_geometry_cudf_program* program{};
  // The caller's descriptor and chunk stream, read while a streamed input
  // runs; null for a result stream, whose run reads neither.
  cugeo_geometry_cudf_execute_desc const* descriptor{};
  cugeo_geometry_cudf_table_chunk_stream const* chunk_stream{};
  std::pmr::memory_resource* resource{};
  ProgramExecutionSchema const* schema{};
  std::unique_ptr<stage::StagePlan const> plan;
  std::unique_ptr<stage::StageBinder const> binder;
  std::unique_ptr<ExecutePreflight> preflight;
  std::pmr::vector<std::size_t> streamed;
  std::pmr::vector<std::unique_ptr<PartitionedInput>> partitioned;
  std::chrono::steady_clock::time_point started;
  // A result stream's shape (admitted with `stream_result`).
  stage::ResultStreamShape stream_shape{};
  // The run's context scope while run_stage_program runs, on its thread.
  NativePrimaryContextScope* scope{};
};

// The CPU admission of execute_stage_program, before any device work. With
// `stream_result`, the program must also stream its result
// (stage::result_stream_shape) over complete inputs.
[[nodiscard]] std::unique_ptr<AdmittedStageProgram> admit_stage_program(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program, cugeo_geometry_cudf_execute_desc const* descriptor,
    cugeo_geometry_cudf_table_chunk_stream const* chunk_stream,
    std::span<cugeo_geometry_cudf_table_partition_stream const> partitions, bool stream_result);

// Runs an admitted program once. Without a sink it publishes the RESULT
// stage's table; with one, RESULT's rows go to `sink` and it returns null
// once they all did. A throw leaves the context usable (or quarantined when
// its work cannot be retired) and frees the execution's state.
[[nodiscard]] cugeo_geometry_cudf_result* run_stage_program(AdmittedStageProgram& admitted,
                                              NativeResultOps const& result_ops,
                                              stage::ResultSink* sink);

// Executes a program; every stage names an implementation.
//
// It validates the program against the stage contract (StagePlan; anything
// outside it is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE before device work), binds its tables
// through the READ-stage decode proof, runs the generic implementations
// resident or streamed (stage_plan/stage_runtime.hpp), and publishes the
// RESULT stage's table. The fused implementations are not executable yet.
[[nodiscard]] cugeo_geometry_cudf_result* execute_stage_program(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
    cugeo_geometry_cudf_execute_desc const* descriptor,
    cugeo_geometry_cudf_table_chunk_stream const* chunk_stream,
    std::span<cugeo_geometry_cudf_table_partition_stream const> partitions,
    NativeResultOps const& result_ops);

}

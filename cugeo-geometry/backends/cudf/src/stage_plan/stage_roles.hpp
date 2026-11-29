// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Must compile without CUDA: descriptor-only validation and the Rust admission oracle use it.

#include "program_records.hpp"
#include "stage_plan/stage_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// How a stage runs in one execution (stage_runtime.hpp's file comment).
enum class StageRole : std::uint8_t { kResident, kStreamed, kBreaker, kPaged, kPartitioned };

// The stage of relation `relation`.
[[nodiscard]] std::size_t stage_of(StagePlan const& plan, std::size_t relation);
// Row side and constant side stages of a constant join.
[[nodiscard]] std::pair<std::size_t, std::size_t> join_sides(StagePlan const& plan,
                                                             Relation const& join);
[[nodiscard]] std::optional<std::pair<std::size_t, std::size_t>> scalar_attachment(
    StagePlan const& plan, std::size_t stage);
// Row guard and body of a scalar attachment or SEMI/ANTI join. An empty
// guard demands no body; exactly-one relations demand it unconditionally.
// Other consumers retain their own demand.
[[nodiscard]] std::optional<std::pair<std::size_t, std::size_t>> guarded_input(
    StagePlan const& plan, std::size_t stage);

namespace runtime_internal {
Relation const& stage_relation(StagePlan const& plan, std::size_t stage);
bool never_pulls(StagePlan const& plan, std::size_t stage);
// Union of root demand, excluding static LIMIT0 inputs and the conditional
// body of attachments for which `blocked` returns true. Reuses `pulled`.
void pulled_stages(StagePlan const& plan, std::vector<bool>& pulled,
                   std::function<bool(std::size_t)> const& blocked = {},
                   std::size_t root = kNone,
                   std::function<bool(std::size_t)> const& qualified = {});
}

struct StageClassification final {
  std::vector<StageRole> roles;
  std::vector<std::size_t> drivers;
  std::vector<bool> stream_driven;
  std::vector<std::size_t> parents;
  std::vector<std::size_t> roots;
  std::vector<std::uint32_t> passes;
  std::vector<std::uint32_t> last_pass;
  // Per stage: the partitioned input slot a partitioned stage reads, or
  // that a join's partitioned side reads (kNone otherwise).
  std::vector<std::size_t> partition_slots;
  // A moving materialized stage, including forward-only conditional history:
  // a breaker collecting its own output.
  std::vector<bool> collected;
  // Depends on a streamed breaker output, available after its required passes.
  std::vector<bool> after_stream;
};

// Classifies every stage of `plan` (built from the descriptor `schema` was
// derived from) when the caller streams the table binding input slots
// `streamed_slots` hold (empty: none; a Read of each slot reads the stream)
// can rewind that input when `rewindable`, and supplies `partitioned_slots`
// in partitions. `owners` names the
// partitioned input of each partitioned slot (the slots of the Reads that
// bind one partitioned table share one owner; empty: each slot its own), and
// a partitioned Read's partition slot is its owner's first slot. Throws
// CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE naming the stage when that choice is outside the
// stream contract.
[[nodiscard]] StageClassification classify_stages(
    StagePlan const& plan, ProgramBindingSchema const& schema,
    std::span<std::size_t const> streamed_slots, bool rewindable,
    std::span<std::size_t const> partitioned_slots,
    std::span<std::size_t const> owners = {});

// How a program's result streams in batches (cugeo_geometry_cudf_execute_result_stream).
enum class ResultStreamShape : std::uint8_t {
  // RESULT folds the pages of a pair join, through row-local stages: each
  // page is published as it is emitted.
  kPaged,
  // RESULT reads, through resident PROJECTs and FILTERs, a SORT that folds
  // the pages of a pair join: the sorted rows are published in order once
  // the sort completes.
  kSorted,
};

// The shape in which `plan`'s result streams over complete inputs (no
// streamed or partitioned input); throws CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE naming the
// RESULT stage when it streams in neither. Pure CPU, like
// check_stage_executable.
[[nodiscard]] ResultStreamShape result_stream_shape(StagePlan const& plan,
                                                    ProgramBindingSchema const& schema);

// Pure CPU admission of the stream contract and implementation coverage;
// throws CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE before any device work.
void check_stage_executable(StagePlan const& plan, ProgramBindingSchema const& schema,
                            std::span<std::size_t const> streamed_slots, bool rewindable,
                            std::span<std::size_t const> partitioned_slots = {},
                            std::span<std::size_t const> owners = {});

}

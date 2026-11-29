// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the binding of consumer demand terms (cugeo_geometry_cudf_stage_demand) to the stage
// graph: each term's producer belongs to its stage, and its consumer, of the
// kind the term names, belongs to a later stage reached along single-reader,
// non-materialized stage edges through the propagation table's pass-through
// stages (docs/implementation/consumer-demand-adr.md, "Propagation").
// Binding checks the claim Select made and never derives a term. Pure CPU.

#include "program_validation_support.hpp"

#include "api_boundary.hpp"

#include <cstdint>
#include <memory_resource>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail::program_validation {
namespace {

bool relational(std::uint32_t kind) noexcept {
  switch (kind) {
    case CUGEO_GEOMETRY_CUDF_OP_FIELD:
    case CUGEO_GEOMETRY_CUDF_OP_LITERAL:
    case CUGEO_GEOMETRY_CUDF_OP_PARAMETER:
    case CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL:
    case CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION:
      return false;
    default:
      return true;
  }
}

std::uint32_t consumer_kind(cugeo_geometry_cudf_demand_kind kind) noexcept {
  switch (kind) {
    case CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE: return CUGEO_GEOMETRY_CUDF_OP_AGGREGATE;
    case CUGEO_GEOMETRY_CUDF_DEMAND_BOUND: return CUGEO_GEOMETRY_CUDF_OP_TOP_K;
    default: return CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
  }
}

}

void bind_demands(cugeo_geometry_cudf_program_desc const& descriptor, std::pmr::memory_resource* resource) {
  std::span<cugeo_geometry_cudf_program_stage const> const stages{descriptor.stages,
                                                     static_cast<std::size_t>(descriptor.stage_count)};
  std::span<cugeo_geometry_cudf_program_operation const> const operations{
      descriptor.operations, static_cast<std::size_t>(descriptor.operation_count)};
  // The stages reading each stage's output: its one reader, kNoReader, or
  // kShared for more than one.
  constexpr std::size_t kNoReader = SIZE_MAX, kShared = SIZE_MAX - 1;
  std::pmr::vector<std::size_t> reader(stages.size(), kNoReader, resource);
  for (std::size_t index = 0; index < stages.size(); ++index) {
    auto const& stage = stages[index];
    for (std::uint64_t i = 0; i < stage.input_count; ++i) {
      auto& slot = reader[descriptor.stage_inputs[stage.input_offset + i]];
      slot = slot == kNoReader ? index : kShared;
    }
  }
  auto const stage_of = [&](std::uint64_t operation) {
    return static_cast<std::size_t>(operations[static_cast<std::size_t>(operation)].stage_id);
  };
  auto const refuse = [](char const* reason) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, reason);
  };
  for (std::size_t index = 0; index < stages.size(); ++index) {
    auto const& stage = stages[index];
    std::span<cugeo_geometry_cudf_stage_demand const> const terms{
        descriptor.demands + stage.demand_offset, static_cast<std::size_t>(stage.demand_count)};
    for (auto const& term : terms) {
      if (stage_of(term.producer) != index) refuse("demand producer outside its stage");
      if (term.kind != CUGEO_GEOMETRY_CUDF_DEMAND_VALUE &&
          !relational(operations[static_cast<std::size_t>(term.producer)].operation_kind)) {
        refuse("REDUCE or BOUND producer is not the stage's relational operation");
      }
      auto const target = stage_of(term.consumer);
      if (target <= index) refuse("demand consumer is not in a later stage");
      if (operations[static_cast<std::size_t>(term.consumer)].operation_kind !=
          consumer_kind(term.kind)) {
        refuse("demand consumer kind");
      }
      auto current = index;
      for (;;) {
        if (stages[current].flags & CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED) refuse("demand over a materialized relation");
        auto const next = reader[current];
        if (next == kShared) refuse("demand over a relation with more than one consumer");
        if (next == kNoReader || next > target) refuse("demand consumer is not on the consumer chain");
        if (next == target) break;
        auto const implementation = stages[next].implementation;
        auto passes = implementation == CUGEO_GEOMETRY_CUDF_IMPL_PROJECT ||
                      (term.kind == CUGEO_GEOMETRY_CUDF_DEMAND_VALUE && implementation == CUGEO_GEOMETRY_CUDF_IMPL_FILTER);
        if (term.kind == CUGEO_GEOMETRY_CUDF_DEMAND_BOUND && implementation == CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE) {
          for (auto const& reduce : terms) {
            passes = passes || (reduce.kind == CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE && stage_of(reduce.consumer) == next);
          }
        }
        if (!passes) refuse("demand propagates through a stopping operator");
        current = next;
      }
    }
  }
}

}

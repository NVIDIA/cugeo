// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: explicit frontend bindings and typed source evidence for plan insertion.
// Does not own: canonical semantics, file inspection or physical execution.
#pragma once
#include <cugeo/geometry/fragment.h>
#include <velox/core/PlanNode.h>
#include <map>
namespace cugeo::geometry::velox {
// Frontend evidence that every child is evaluated over all incoming rows.
// NULL siblings do not narrow that domain. This is an embedding/evaluator
// contract, not a name heuristic; lazy/error-catching forms cannot claim it.
enum class OrdinaryDemand : uint32_t { AllInputRows=1 };
struct SpatialBindings {
  // The frontend supplies function identity, not SQL spelling heuristics.
  // Scalar operation numbers follow function.h; join predicates map to
  // CUGEO_GEOMETRY_PREDICATE_* codes, and the fragment compiler decides which run.
  std::map<std::string,uint32_t> scalar;
  std::map<std::string,uint32_t> predicates;
  std::map<std::string,OrdinaryDemand> ordinary{};
};
using SourceDeclarations=std::map<facebook::velox::core::PlanNodeId,std::vector<CuGeoGeometryFragmentField>>;
facebook::velox::core::PlanNodePtr insertSpatialFragments(
    facebook::velox::core::PlanNodePtr,const SourceDeclarations&,const SpatialBindings&);
} // namespace cugeo::geometry::velox

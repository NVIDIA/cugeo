// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Must compile without CUDA: descriptor-only validation and the Rust admission oracle use it.

#include "stage_plan/stage_plan.hpp"

#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// Every FIELD leaf (field ordinal) of `expression` (the graph is acyclic and
// bounded: check_expression_graph ran before any stage was built). When supplied,
// `parameter` reports whether any leaf is a Parameter, independently of fields.
[[nodiscard]] std::vector<std::size_t> field_leaves(StagePlan const& plan,
                                                    std::size_t expression, bool* parameter = nullptr);

// The expression's validated canonical planar family facts
// (CUGEO_GEOMETRY_CUDF_FAMILY_* bits), or 0 when its geometry interpretation is not
// represented by those facts (nothing declared).
[[nodiscard]] std::uint32_t declared_families(StagePlan const& plan, std::size_t expression);

// Whether relation `relation`'s rows are another join's PAIRS: it reads a
// pair join through row-preserving relations (a SEMI or ANTI join's rows,
// and a constant join's, whose right side is at most one row, are its left
// input's).
[[nodiscard]] bool over_pairs(StagePlan const& plan, std::size_t relation);

// Throws CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE: "stage program not executable: stage S IMPL
// op O: reason" (op omitted when kNone), the StagePlanBuilder format.
[[noreturn]] void region_not_executable(StagePlan const& plan, std::size_t stage,
                                        std::size_t op, std::string_view reason);

// The SPATIAL_JOIN condition of join relation `join` (stage `stage`): an AND
// tree flattened in written order; the DRIVING conjunct is the first spatial
// predicate (topology, or DWithin with its FLOAT64 literal radius) whose two
// per-row operands read one join input each; every other conjunct is a
// residual. No driving conjunct is 25.
[[nodiscard]] SpatialJoinRegion spatial_join_shape(StagePlan const& plan, std::size_t stage,
                                                   std::size_t join);

// The hash representation of an equality between values of types `a` and
// `b` (the core:equal overloads: one family, Decimal and NUMERIC mixed,
// timestamp or duration units mixed), or nullopt when the types have none.
// The form is decided by the declared types alone, so every batch of either
// operand hashes alike: a Decimal pair whose common scale could carry a
// coefficient past 38 digits, or any NUMERIC operand, takes the exact
// numeric form, as the comparison does.
[[nodiscard]] std::optional<EqualityKey> equality_key(ValueType const& a, ValueType const& b);

// EQUI_JOIN: the condition split into key pairs and residuals (EquiJoinRegion).
[[nodiscard]] EquiJoinRegion equi_join_shape(StagePlan const& plan,
                                             std::size_t join);

}

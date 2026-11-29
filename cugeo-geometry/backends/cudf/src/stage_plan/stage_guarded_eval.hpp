// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Selective CASE, COALESCE and result-dependent Boolean evaluation. Either operand
// can absorb the other's row error (FALSE for AND, TRUE for OR). Filtering
// NULL can reject AND; Boolean-value NULL remains three-valued. Operation
// error classification and retained error names have separate shared owners.

#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_qual_order.hpp"
#include "stage_plan/stage_values.hpp"

#include <cstddef>
#include <functional>
#include <span>

namespace cugeo::geometry::cudf::detail::stage {

// Evaluates selected relation rows and spreads their values and row errors
// back to the original row domain; unselected rows are NULL.
[[nodiscard]] Column evaluate_selected_rows(Env&,Frame const&,::cudf::column_view selected,
    std::function<Column(Frame const&)> const&);

// Whether an AND / OR needs error-aware evaluation of either operand.
[[nodiscard]] bool guarded_connective(StagePlan const& plan, std::size_t expression,
                                      FieldFacts facts);

// Whether `expression` is a searched CASE whose THEN or ELSE arm can raise
// (over a relation whose fields that carry rejected rows or hold
// GeometryCollection rows can_raise reads), or one
// selecting values a Float64 program does not hold (neither Float64 nor
// Boolean: integers, exact numerics, text, timestamps, durations, geometry).
// PostgreSQL evaluates only the arm a row selects, so
// `CASE WHEN d <> 0 THEN CAST(c / d AS float8) ELSE 0 END` raises nothing.
[[nodiscard]] bool guarded_case(StagePlan const& plan, std::size_t expression,
                                FieldFacts facts);

// Whether `expression` is a COALESCE. PostgreSQL evaluates an operand only on
// the rows every earlier operand leaves NULL, so `COALESCE(a, 1 / b)` raises
// nothing where `a` is present; a Float64 program never holds one.
[[nodiscard]] bool guarded_coalesce(StagePlan const& plan, std::size_t expression);

// Whether `expression` is a guarded_connective, a guarded_case or a
// guarded_coalesce.
[[nodiscard]] bool guarded(StagePlan const& plan, std::size_t expression,
                           FieldFacts facts);

// Evaluates a guarded() expression over `relation`: a connective's remaining
// operand only over the rows the first evaluated operand leaves undecided
// (AND: TRUE or NULL; OR: FALSE or NULL), a CASE's THEN arm only over the rows
// whose condition is TRUE and its ELSE arm only over the others. A geometry CASE is positional
// geometry (GeometryColumn::positional: row i is relation row i) owning a copy
// of each row's selected geometry row, of the region layout when its arms mix
// the Point and region layouts; a CASE with no selected source row is a NULL
// constant carrying fresh ids, so a Project keeps either as one lineage slot.
// A COALESCE evaluates an operand that can raise (stage_qual_order.hpp) only
// over the rows every earlier one leaves NULL, and no operand once no row is
// NULL; a geometry COALESCE is positional geometry as a geometry CASE is.
[[nodiscard]] Column evaluate_guarded(Env& env, std::size_t expression, Frame const& relation);

// Strict modes and radii constrain which rows demand geometry operands.
[[nodiscard]] Column geography_metric(Env& env, std::size_t expression, Frame const& relation);

// TRUE keeps a row; FALSE or NULL rejects it. Every conjunct participates
// in error absorption, independently of its written order.
[[nodiscard]] Column qual_mask(Env& env, std::size_t condition, Frame const& relation,
                                std::size_t owner = kNone);
[[nodiscard]] Column qual_mask(Env& env, std::span<std::size_t const> conjuncts,
                               Frame const& relation, std::size_t owner = kNone);

// Whether a cached successful qualification of `owner` already evaluated
// `expression`. False for missing, undecided or rejected qualifications.
[[nodiscard]] bool evaluated_qualification(Env const& env, std::size_t owner,
                                           std::size_t expression);

}

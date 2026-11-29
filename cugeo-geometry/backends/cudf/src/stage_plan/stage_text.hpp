// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Text functions of the stage evaluator: PostgreSQL's `text || text`
// (textcat) and replace(text, text, text) (replace_text) over UTF-8 STRING
// columns and scalars.
//
// Owns: their values and NULL behavior. Both are strict (NULL when any
// operand is NULL) and never raise. textcat appends the right operand's bytes
// to the left's. replace_text replaces every non-overlapping occurrence of
// the search string, found left to right, with the replacement; an empty
// search string returns the input. Matching bytes equals matching characters
// because every operand is valid UTF-8.
// Does not own: overload admission (StagePlanBuilder::check_call) or the
// evaluate() dispatch.

#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_values.hpp"

namespace cugeo::geometry::cudf::detail::stage {

// kTextConcat over `relation`. A chain of nested kTextConcat calls is
// concatenated in one pass over its leaf operands.
[[nodiscard]] Column text_concat(Env& env, Expr const& expression, Frame const& relation);

// kReplace over `relation`.
[[nodiscard]] Column replace_text(Env& env, Expr const& expression, Frame const& relation);

}  // namespace cugeo::geometry::cudf::detail::stage

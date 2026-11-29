// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// CPU-only expression row-error classification from operation declarations,
// types and runtime field facts. Evaluation and absorption belong to
// stage_guarded_eval.hpp; retained errors belong to stage_row_errors.hpp.

#include "stage_plan/stage_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace cugeo::geometry::cudf::detail::stage {

// Which fields of the relation an expression is evaluated over carry rows a
// decode rejected (RowErrors::kRejectedOperand), the families their geometry
// rows may hold (CUGEO_GEOMETRY_CUDF_FAMILY_* bits; 0 when not known), and their decoded
// geometry labels, bound by stage_row_errors.hpp's field_facts. The default
// has no observed facts, as no relation does at plan time.
struct FieldFacts final {
  void const* relation{};
  bool (*carries_rejected)(void const* relation, std::size_t field){};
  std::uint32_t (*geometry_families)(void const* relation, std::size_t field){};
  void* context{};
  std::optional<std::int32_t> (*geometry_label)(void const* relation, std::size_t field,
                                               void* context){};

  [[nodiscard]] bool rejected(std::size_t field) const {
    return carries_rejected != nullptr && carries_rejected(relation, field);
  }
  [[nodiscard]] std::uint32_t families(std::size_t field) const {
    return geometry_families == nullptr ? 0 : geometry_families(relation, field);
  }
  [[nodiscard]] bool collections(std::size_t field) const {
    return (families(field) & CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION) != 0;
  }
  [[nodiscard]] std::optional<std::int32_t> srid(std::size_t field) const {
    return geometry_label == nullptr ? std::nullopt : geometry_label(relation, field, context);
  }
};

// Whether `expression` holds a call that can raise a data error (or refuse)
// on a row, as its contract declares (stage_call_contracts.hpp) for its
// operand types, known geometry labels, literal radius and the `facts` of
// the relation it is evaluated over, or reads a field carrying rejected
// rows, whose read raises (evaluate), or a field a scalar provider supplies.
// Raising descendants remain observable even when this call's own checks
// cannot fail.
[[nodiscard]] bool can_raise(StagePlan const& plan, std::size_t expression,
                             FieldFacts facts);

// Whether call `expression` itself, not an operand, can raise a data error
// (or refuse) on a row, as its contract declares for its operand types and
// the `facts`. False for any other expression.
[[nodiscard]] bool call_raises(StagePlan const& plan, std::size_t expression,
                               FieldFacts facts);

// Append the leaves of nested AND calls in expression order; append any
// other expression once.
void and_chain(StagePlan const& plan, std::size_t expression, std::vector<std::size_t>& out);

}

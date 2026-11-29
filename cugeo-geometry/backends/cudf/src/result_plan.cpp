// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "result_plan.hpp"

#include "api_boundary.hpp"

#include <limits>

namespace cugeo::geometry::cudf::detail {

std::unique_ptr<ResultPlan> build_transformed_result_plan(
    ProgramExecutionSchema const& schema, std::uint64_t row_count,
    cugeo_geometry_cudf_identity row_domain_version, cugeo_geometry_cudf_identity row_domain_owner,
    std::pmr::memory_resource* resource)
{
  if (resource == nullptr || !identity_nonzero(row_domain_version) ||
      !identity_nonzero(row_domain_owner)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "transformed result planning input");
  }
  constexpr auto kNoSource = std::numeric_limits<std::size_t>::max();
  auto plan = std::unique_ptr<ResultPlan>(new ResultPlan(resource));
  plan->shape_ = schema.result().shape;
  plan->row_count_ = row_count;
  plan->row_domain_version_ = row_domain_version;
  plan->row_domain_owner_ = row_domain_owner;
  plan->result_contract_digest_ = schema.result_contract_digest();
  plan->physical_program_seal_ = schema.physical_program_seal();
  plan->outputs_.reserve(schema.result_fields().size());
  for (std::size_t ordinal = 0; ordinal < schema.result_fields().size(); ++ordinal) {
    auto const& field = schema.result_fields()[ordinal];
    ResultOutputMapping mapping{};
    mapping.result_field_ordinal = ordinal;
    mapping.read_index = kNoSource;
    mapping.input_index = kNoSource;
    mapping.source_field_offset = kNoSource;
    mapping.table_field_ordinal = ordinal;
    mapping.result_field_id = field.field_id;
    mapping.logical_type = field.logical_type;
    mapping.nullable = field.nullable;
    mapping.layout = field.layout;
    plan->outputs_.push_back(mapping);
  }
  return plan;
}

}

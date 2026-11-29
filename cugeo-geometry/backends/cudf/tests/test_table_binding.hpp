// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"
#include "execution_binding.hpp"
#include "program_records.hpp"

#include <cstdint>
#include <memory>
#include <memory_resource>
#include <optional>

namespace cugeo::geometry::cudf::test {

// `decodes` answers every Read mapping of a Binary source field: decoded
// through those occurrences, or read raw when nullopt.
inline std::unique_ptr<detail::ProgramTableBinding> bind_test_tables(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
    cugeo_geometry_cudf_execute_desc const& descriptor, std::pmr::memory_resource* resource,
    detail::BindingNativeOps const& native_ops,
    std::optional<detail::ExactWkbDecodeOccurrences> decodes = std::nullopt) {
  if (program == nullptr || resource == nullptr) {
    throw detail::StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null program binding input");
  }
  detail::ProgramBindingSchema const schema(resource, program->descriptor());
  auto const claim = [](void const* state, std::size_t, std::size_t) {
    auto const& decodes =
        *static_cast<std::optional<detail::ExactWkbDecodeOccurrences> const*>(state);
    return decodes.has_value()
               ? detail::WkbFieldDemand{detail::WkbFieldUse::decoded, *decodes}
               : detail::WkbFieldDemand{detail::WkbFieldUse::raw, {}};
  };
  return detail::bind_program_tables(context, program, descriptor, resource, native_ops,
                                     schema, detail::WkbDecodeProof{&decodes, claim});
}

inline detail::ExactWkbDecodeOccurrences decode_claim(
    std::initializer_list<std::uint64_t> occurrence_ids) {
  detail::ExactWkbDecodeOccurrences result;
  for (auto const id : occurrence_ids) result.ids[result.count++] = id;
  return result;
}

}

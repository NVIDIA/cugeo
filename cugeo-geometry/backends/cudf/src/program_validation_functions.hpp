// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "program_records.hpp"

#include <cstdint>
#include <optional>
#include <span>

namespace cugeo::geometry::cudf::detail::program_validation {

// Each returns nullopt for a call name this file does not own.
std::optional<bool> function_overload_valid(cugeo_geometry_cudf_bytes name, cugeo_geometry_cudf_bytes detail) noexcept;
std::optional<bool> function_arity_valid(cugeo_geometry_cudf_bytes name, std::uint64_t arity) noexcept;
std::optional<bool> function_value_types_valid(
    cugeo_geometry_cudf_program_operation const& operation,
    std::span<cugeo_geometry_cudf_semantic_record const> inputs) noexcept;

}

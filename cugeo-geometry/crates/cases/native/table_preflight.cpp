// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the C entry of the tier-0 table preflight oracle
// (crates/cases/src/lib.rs, tests/cases/table_preflight_parity.rs).
// Does not own: the preflight (backends/cudf/src/table_validation.cpp).

#include "api_boundary.hpp"
#include "table_validation.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <exception>
#include <memory_resource>
#include <string_view>

namespace {

using cugeo::geometry::cudf::detail::StatusError;

void copy_message(std::string_view text, char* message, std::size_t capacity) {
  if (message == nullptr || capacity == 0) return;
  auto const size = std::min(text.size(), capacity - 1);
  std::memcpy(message, text.data(), size);
  message[size] = '\0';
}

template <class Preflight>
int run(Preflight&& preflight, char* message, std::size_t capacity) noexcept {
  try {
    (void)preflight(std::pmr::get_default_resource());
    copy_message("", message, capacity);
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    copy_message(error.what(), message, capacity);
    return error.status();
  } catch (std::exception const& error) {
    copy_message(error.what(), message, capacity);
    return -1;
  }
}

}  // namespace

// Runs the preflight cugeo_geometry_cudf_table_import runs on `descriptor`. Returns
// CUGEO_GEOMETRY_CUDF_SUCCESS, or the refusal's status with its message in `message`; -1
// for any other exception.
extern "C" int spatial_cases_table_preflight(cugeo_geometry_cudf_table_desc const* descriptor, char* message,
                                             std::size_t capacity) noexcept {
  return run(
      [descriptor](std::pmr::memory_resource* resource) {
        return cugeo::geometry::cudf::detail::validate_table_preflight(*descriptor, resource);
      },
      message, capacity);
}

// As spatial_cases_table_preflight, for cugeo_geometry_cudf_table_import_provider_spatial.
extern "C" int spatial_cases_provider_spatial_table_preflight(
    cugeo_geometry_cudf_provider_spatial_table_desc const* descriptor, char* message,
    std::size_t capacity) noexcept {
  return run(
      [descriptor](std::pmr::memory_resource* resource) {
        return cugeo::geometry::cudf::detail::validate_provider_spatial_table_preflight(*descriptor,
                                                                               resource);
      },
      message, capacity);
}

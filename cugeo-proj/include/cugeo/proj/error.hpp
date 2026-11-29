// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/proj.h>

#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cugeo::proj {

enum class error_code : std::uint32_t {
  success = CUGEO_PROJ_SUCCESS,
  invalid_argument = CUGEO_PROJ_INVALID_ARGUMENT,
  unsupported = CUGEO_PROJ_UNSUPPORTED,
  proj_error = CUGEO_PROJ_PROJ_ERROR,
  buffer_error = CUGEO_PROJ_BUFFER_ERROR,
  workspace_busy = CUGEO_PROJ_WORKSPACE_BUSY,
  cuda_unavailable = CUGEO_PROJ_CUDA_UNAVAILABLE,
  cuda_error = CUGEO_PROJ_CUDA_ERROR,
  capture_error = CUGEO_PROJ_CAPTURE_ERROR,
  invalid_crs = CUGEO_PROJ_INVALID_CRS,
  missing_resource = CUGEO_PROJ_MISSING_RESOURCE,
  proj_version_required = CUGEO_PROJ_PROJ_VERSION_REQUIRED,
  out_of_memory = CUGEO_PROJ_OUT_OF_MEMORY,
  resource_limit = CUGEO_PROJ_RESOURCE_LIMIT,
  internal_error = CUGEO_PROJ_INTERNAL_ERROR,
};

enum class row_status : std::uint8_t {
  ok = CUGEO_PROJ_ROW_OK,
  null_input = CUGEO_PROJ_ROW_NULL_INPUT,
  invalid_input = CUGEO_PROJ_ROW_INVALID_INPUT,
  out_of_domain = CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
  numerical_failure = CUGEO_PROJ_ROW_NUMERICAL_FAILURE,
};

static_assert(static_cast<std::uint32_t>(error_code::success) == CUGEO_PROJ_SUCCESS);
static_assert(static_cast<std::uint32_t>(error_code::invalid_argument) ==
              CUGEO_PROJ_INVALID_ARGUMENT);
static_assert(static_cast<std::uint32_t>(error_code::unsupported) ==
              CUGEO_PROJ_UNSUPPORTED);
static_assert(static_cast<std::uint32_t>(error_code::proj_error) ==
              CUGEO_PROJ_PROJ_ERROR);
static_assert(static_cast<std::uint32_t>(error_code::buffer_error) ==
              CUGEO_PROJ_BUFFER_ERROR);
static_assert(static_cast<std::uint32_t>(error_code::workspace_busy) ==
              CUGEO_PROJ_WORKSPACE_BUSY);
static_assert(static_cast<std::uint32_t>(error_code::cuda_unavailable) ==
              CUGEO_PROJ_CUDA_UNAVAILABLE);
static_assert(static_cast<std::uint32_t>(error_code::cuda_error) ==
              CUGEO_PROJ_CUDA_ERROR);
static_assert(static_cast<std::uint32_t>(error_code::capture_error) ==
              CUGEO_PROJ_CAPTURE_ERROR);
static_assert(static_cast<std::uint32_t>(error_code::invalid_crs) == CUGEO_PROJ_INVALID_CRS);
static_assert(static_cast<std::uint32_t>(error_code::missing_resource) ==
              CUGEO_PROJ_MISSING_RESOURCE);
static_assert(static_cast<std::uint32_t>(error_code::proj_version_required) ==
              CUGEO_PROJ_PROJ_VERSION_REQUIRED);
static_assert(static_cast<std::uint32_t>(error_code::out_of_memory) ==
              CUGEO_PROJ_OUT_OF_MEMORY);
static_assert(static_cast<std::uint32_t>(error_code::resource_limit) ==
              CUGEO_PROJ_RESOURCE_LIMIT);
static_assert(static_cast<std::uint32_t>(error_code::internal_error) == CUGEO_PROJ_INTERNAL_ERROR);
static_assert(static_cast<std::uint8_t>(row_status::ok) == CUGEO_PROJ_ROW_OK);
static_assert(static_cast<std::uint8_t>(row_status::null_input) ==
              CUGEO_PROJ_ROW_NULL_INPUT);
static_assert(static_cast<std::uint8_t>(row_status::invalid_input) ==
              CUGEO_PROJ_ROW_INVALID_INPUT);
static_assert(static_cast<std::uint8_t>(row_status::out_of_domain) ==
              CUGEO_PROJ_ROW_OUT_OF_DOMAIN);
static_assert(static_cast<std::uint8_t>(row_status::numerical_failure) ==
              CUGEO_PROJ_ROW_NUMERICAL_FAILURE);
static_assert(sizeof(row_status) == sizeof(std::uint8_t));

enum class row_failure : std::uint8_t {
  none = CUGEO_PROJ_ROW_FAILURE_NONE,
  invalid_input = CUGEO_PROJ_ROW_FAILURE_INVALID_INPUT,
  outside_operation_domain = CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN,
  outside_grid = CUGEO_PROJ_ROW_FAILURE_OUTSIDE_GRID,
  grid_nodata = CUGEO_PROJ_ROW_FAILURE_GRID_NODATA,
  numerical = CUGEO_PROJ_ROW_FAILURE_NUMERICAL,
  outside_implementation_limits = CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS,
};

static_assert(static_cast<std::uint8_t>(row_failure::none) == CUGEO_PROJ_ROW_FAILURE_NONE);
static_assert(static_cast<std::uint8_t>(row_failure::invalid_input) ==
              CUGEO_PROJ_ROW_FAILURE_INVALID_INPUT);
static_assert(static_cast<std::uint8_t>(row_failure::outside_operation_domain) ==
              CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN);
static_assert(static_cast<std::uint8_t>(row_failure::outside_grid) ==
              CUGEO_PROJ_ROW_FAILURE_OUTSIDE_GRID);
static_assert(static_cast<std::uint8_t>(row_failure::grid_nodata) ==
              CUGEO_PROJ_ROW_FAILURE_GRID_NODATA);
static_assert(static_cast<std::uint8_t>(row_failure::numerical) ==
              CUGEO_PROJ_ROW_FAILURE_NUMERICAL);
static_assert(static_cast<std::uint8_t>(row_failure::outside_implementation_limits) ==
              CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS);
static_assert(sizeof(row_failure) == sizeof(std::uint8_t));

class error final : public std::runtime_error {
 public:
  error(error_code code, std::string message)
      : std::runtime_error(std::move(message)), code_(code) {}

  [[nodiscard]] error_code code() const noexcept { return code_; }

 private:
  error_code code_;
};

namespace detail {

[[nodiscard]] inline cugeo_proj_error native_error() {
  if (cugeo_proj_abi_version() != CUGEO_PROJ_ABI_VERSION) {
    throw error(error_code::unsupported, "incompatible cugeo-proj native ABI");
  }
  cugeo_proj_error value{};
  value.abi_size = sizeof(value);
  return value;
}

[[nodiscard]] inline std::string native_message(const cugeo_proj_error& value) {
  const auto end = std::find(std::begin(value.message), std::end(value.message), '\0');
  const auto length = static_cast<std::size_t>(end - std::begin(value.message));
  return std::string(value.message, length);
}

inline void throw_error(cugeo_proj_error_code result, const cugeo_proj_error& value) {
  if (result == CUGEO_PROJ_SUCCESS) {
    return;
  }
  auto message = native_message(value);
  if (message.empty()) {
    message = "cugeo-proj call failed";
  }
  throw error(static_cast<error_code>(result), std::move(message));
}

[[noreturn]] inline void throw_invalid(std::string_view message) {
  throw error(error_code::invalid_argument, std::string(message));
}

}  // namespace detail
}  // namespace cugeo::proj

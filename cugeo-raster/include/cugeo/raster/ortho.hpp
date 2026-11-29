// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/raster/detail/core.hpp>

namespace cugeo::raster {

namespace ortho {

class file_execution_error : public error {
 public:
  file_execution_error(error_code code, std::string message,
                       std::string receipt)
      : error(code, std::move(message)), receipt_(std::move(receipt)) {}

  const std::string &receipt() const noexcept { return receipt_; }

 private:
  std::string receipt_;
};

class file_execution final
    : public detail::infallible_owner<
          cugeo_raster_orthorect_file_execution,
          cugeo_raster_orthorect_file_execution_release> {
 public:
  using owner = detail::infallible_owner<
      cugeo_raster_orthorect_file_execution,
      cugeo_raster_orthorect_file_execution_release>;
  file_execution() noexcept = default;
  file_execution(file_execution &&) noexcept = default;
  file_execution &operator=(file_execution &&) noexcept = default;

  static file_execution execute(
      const cugeo_raster_orthorect_file_plan *plan,
      const cugeo_raster_orthorect_file_output_v1 &output,
      const cugeo_raster_orthorect_cancellation *cancellation = nullptr,
      cugeo_raster_orthorect_host_buffers *buffers = nullptr) {
    if (plan == nullptr) {
      detail::raise(error_code::invalid_argument,
                    "orthorectification file plan handle is null");
    }
    cugeo_raster_orthorect_file_execution *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    const cugeo_raster_error_code code = cugeo_raster_orthorect_file_execute_host(
        plan, &output, cancellation, buffers, &raw, &native_error);
    file_execution owned(raw);
    if (code != CUGEO_RASTER_SUCCESS) {
      std::string partial_receipt;
      if (owned.is_open()) {
        try {
          partial_receipt = owned.receipt();
        } catch (...) {
          /* Preserve the execution failure if its optional diagnostic receipt
           * cannot itself be copied. The owner still closes during unwind. */
        }
      }
      throw file_execution_error(
          static_cast<error_code>(static_cast<std::uint32_t>(code)),
          detail::error_message(native_error,
                                "executing host orthorectification failed"),
          std::move(partial_receipt));
    }
    if (!owned.is_open()) {
      detail::raise(error_code::internal_error,
                    "cugeo-raster returned a null orthorect file execution");
    }
    return owned;
  }

  std::string receipt() const {
    const cugeo_raster_orthorect_file_execution *handle =
        require_open("orthorect file execution is closed");
    return detail::copy_native_string(
        [handle](char *buffer, std::size_t capacity, std::size_t *required,
                 cugeo_raster_error *native_error) {
          return cugeo_raster_orthorect_file_execution_receipt(
              handle, buffer, capacity, required, native_error);
        },
        "querying orthorect file receipt failed");
  }

 private:
  explicit file_execution(cugeo_raster_orthorect_file_execution *handle) noexcept
      : owner(handle) {}
};

}  // namespace ortho

}  // namespace cugeo::raster

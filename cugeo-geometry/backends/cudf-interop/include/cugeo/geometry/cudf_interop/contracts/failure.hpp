// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the exception that carries a classified SDK failure.
// Does not own: the failure class of each SDK status (status_classes.hpp,
// generated from backends/cuda/contracts/status-classes.toml); an
// engine's error types, error codes or retry policy.
#pragma once
#include <cugeo/geometry/cudf_interop/contracts/status_classes.hpp>
#include <cugeo/geometry/cuda/api.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cugeo::geometry::cudf_interop {
// A classified SDK failure. kind() is classify(sdk_status()); what() names the
// subject and the SDK's diagnostic message.
class error : public std::runtime_error {
 public:
  error(cugeo_geometry_cuda_status sdk_status, const std::string& message)
      : std::runtime_error(message), sdk_status_(sdk_status) {}
  [[nodiscard]] failure kind() const noexcept { return classify(sdk_status_); }
  [[nodiscard]] cugeo_geometry_cuda_status sdk_status() const noexcept { return sdk_status_; }
 private:
  cugeo_geometry_cuda_status sdk_status_;
};

// Throws error for status with the message "<subject>: <diagnostic message>",
// or whichever of the two is not empty. CUGEO_GEOMETRY_CUDA_SUCCESS is accepted and raised
// as failure::internal: the caller reports a broken provider contract, such as
// a success without its output.
[[noreturn]] inline void throw_sdk(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic,
                                   std::string_view subject) {
  const std::string_view detail{diagnostic.message, strnlen(diagnostic.message, sizeof(diagnostic.message))};
  std::string message{subject};
  if (!message.empty() && !detail.empty()) message += ": ";
  message += detail;
  throw error(status, message);
}

// Returns on CUGEO_GEOMETRY_CUDA_SUCCESS; otherwise throw_sdk(status, diagnostic, subject).
inline void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic, std::string_view subject) {
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_sdk(status, diagnostic, subject);
}
} // namespace cugeo::geometry::cudf_interop

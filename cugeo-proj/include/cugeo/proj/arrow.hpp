// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/transform.hpp>
#include <cugeo/proj/arrow.h>

#include <memory>
#include <utility>

namespace cugeo::proj {
namespace detail {

struct arrow_binding_state final {
  explicit arrow_binding_state(cugeo_proj_arrow_binding* value) noexcept
      : handle(value) {}
  ~arrow_binding_state() { cugeo_proj_arrow_binding_release(handle); }
  arrow_binding_state(const arrow_binding_state&) = delete;
  arrow_binding_state& operator=(const arrow_binding_state&) = delete;
  cugeo_proj_arrow_binding* handle;
};

}  // namespace detail

class arrow_binding final {
 public:
  [[nodiscard]] static arrow_binding consume(
      ArrowSchema* input_schema, ArrowDeviceArray* input,
      ArrowSchema* output_schema, ArrowDeviceArray* output,
      ArrowSchema* status_schema, ArrowDeviceArray* status) {
    cugeo_proj_arrow_binding* handle = nullptr;
    auto native_error = detail::native_error();
    detail::throw_error(cugeo_proj_arrow_binding_create(
                            input_schema, input, output_schema, output,
                            status_schema, status, &handle, &native_error),
                        native_error);
    try {
      return arrow_binding(
          std::make_shared<detail::arrow_binding_state>(handle));
    } catch (...) {
      cugeo_proj_arrow_binding_release(handle);
      throw;
    }
  }

  arrow_binding(arrow_binding&&) noexcept = default;
  arrow_binding& operator=(arrow_binding&&) noexcept = default;
  arrow_binding(const arrow_binding&) = delete;
  arrow_binding& operator=(const arrow_binding&) = delete;

  [[nodiscard]] borrowed_execution enqueue(
      prepared_transform_ref prepared, workspace_ref workspace,
      cuda_stream_ref stream, resource_lease lease = {}) const {
    lease.retain(state_);
    cugeo_proj_execution* execution = nullptr;
    auto native_error = detail::native_error();
    detail::throw_error(cugeo_proj_arrow_enqueue(
                            state_->handle, prepared.native_handle(),
                            workspace.native_handle(), stream.native_handle(),
                            &execution, &native_error),
                        native_error);
    return borrowed_execution::adopt(execution, std::move(lease));
  }

  [[nodiscard]] cugeo_proj_arrow_binding* native_handle() const noexcept {
    return state_->handle;
  }

 private:
  explicit arrow_binding(
      std::shared_ptr<detail::arrow_binding_state> state) noexcept
      : state_(std::move(state)) {}
  std::shared_ptr<detail::arrow_binding_state> state_;
};

}  // namespace cugeo::proj

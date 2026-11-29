// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/buffers.hpp>
#include <cugeo/proj/cuda.hpp>
#include <cugeo/proj/detail/handles.hpp>
#include <cugeo/proj/detail/strings.hpp>
#include <cugeo/proj/geocentric.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace cugeo::proj {

enum class geocentric_profile : std::uint32_t {
  wgs84 = CUGEO_PROJ_GEOCENTRIC_WGS84_EPSG_9602_V1,
  wgs84_height_zero = CUGEO_PROJ_GEOCENTRIC_WGS84_HEIGHT_ZERO_EPSG_9602_V1,
  web_mercator_height_zero =
      CUGEO_PROJ_GEOCENTRIC_WEB_MERCATOR_HEIGHT_ZERO_EPSG_9602_V1,
  utm31n_height_zero =
      CUGEO_PROJ_GEOCENTRIC_UTM31N_HEIGHT_ZERO_EPSG_9602_V1,
};

enum class geocentric_direction : std::uint32_t {
  forward = CUGEO_PROJ_GEOCENTRIC_FORWARD_V1,
  inverse = CUGEO_PROJ_GEOCENTRIC_INVERSE_V1,
};

struct host_geocentric_io final {
  host_input_buffer x;
  host_input_buffer y;
  host_input_buffer z;
  host_output_buffer out_x;
  host_output_buffer out_y;
  host_output_buffer out_z;
  input_validity input;
  output_validity output;
  status_buffer status;
};

struct device_geocentric_io final {
  device_input_buffer x;
  device_input_buffer y;
  device_input_buffer z;
  device_output_buffer out_x;
  device_output_buffer out_y;
  device_output_buffer out_z;
  input_validity input;
  output_validity output;
  status_buffer status;
};

namespace detail {

using geocentric_prepared_handle = unique_native_handle<
    cugeo_proj_geocentric_prepared_v1, cugeo_proj_geocentric_prepared_release_v1>;
using geocentric_workspace_handle = unique_native_handle<
    cugeo_proj_geocentric_workspace_v1, cugeo_proj_geocentric_workspace_release_v1>;

template <typename Io>
class native_geocentric_io final {
 public:
  explicit native_geocentric_io(const Io& io)
      : input_(io.input.native()), output_(io.output.native()) {
    value_ = {sizeof(cugeo_proj_geocentric_io_v1),
              0,
              io.x.native(),
              io.y.native(),
              io.z.native(),
              io.out_x.native(),
              io.out_y.native(),
              io.out_z.native(),
              io.input.present() ? &input_ : nullptr,
              io.output.present() ? &output_ : nullptr,
              io.status.native()};
  }
  [[nodiscard]] const cugeo_proj_geocentric_io_v1* get() const noexcept {
    return &value_;
  }

 private:
  cugeo_proj_bitmap input_{};
  cugeo_proj_bitmap output_{};
  cugeo_proj_geocentric_io_v1 value_{};
};

struct geocentric_plan_state final {
  explicit geocentric_plan_state(cugeo_proj_geocentric_plan_v1 value) noexcept
      : plan(value) {}
  cugeo_proj_geocentric_plan_v1 plan;
};

struct geocentric_prepared_state final {
  geocentric_prepared_state(cugeo_proj_geocentric_prepared_v1* value,
                            std::shared_ptr<geocentric_plan_state> owner) noexcept
      : handle(value), plan_owner(std::move(owner)) {}
  ~geocentric_prepared_state() {
    cugeo_proj_geocentric_prepared_release_v1(handle);
  }
  geocentric_prepared_state(const geocentric_prepared_state&) = delete;
  geocentric_prepared_state& operator=(const geocentric_prepared_state&) = delete;

  cugeo_proj_geocentric_prepared_v1* handle;
  std::shared_ptr<geocentric_plan_state> plan_owner;
};

struct geocentric_workspace_state final {
  geocentric_workspace_state(
      cugeo_proj_geocentric_workspace_v1* value,
      std::shared_ptr<geocentric_prepared_state> owner) noexcept
      : handle(value), prepared_owner(std::move(owner)) {}
  ~geocentric_workspace_state() {
    cugeo_proj_geocentric_workspace_release_v1(handle);
  }
  geocentric_workspace_state(const geocentric_workspace_state&) = delete;
  geocentric_workspace_state& operator=(const geocentric_workspace_state&) = delete;

  cugeo_proj_geocentric_workspace_v1* handle;
  std::shared_ptr<geocentric_prepared_state> prepared_owner;
};

}  // namespace detail

class geocentric_prepared_transform;
class geocentric_workspace;
class geocentric_execution;
class borrowed_geocentric_execution;

class geocentric_plan_ref final {
 public:
  explicit geocentric_plan_ref(const cugeo_proj_geocentric_plan_v1* plan) : plan_(plan) {
    if (plan == nullptr) {
      detail::throw_invalid("geocentric plan is null");
    }
  }
  [[nodiscard]] const cugeo_proj_geocentric_plan_v1* native_handle() const noexcept {
    return plan_;
  }
  [[nodiscard]] std::string explain() const {
    return detail::query_string(cugeo_proj_geocentric_plan_explain_v1, plan_);
  }
  void transform(const host_geocentric_io& io) const {
    detail::native_geocentric_io native(io);
    auto native_error = detail::native_error();
    detail::throw_error(
        cugeo_proj_geocentric_transform_host_v1(plan_, native.get(), &native_error),
        native_error);
  }

 private:
  const cugeo_proj_geocentric_plan_v1* plan_;
};

class geocentric_plan final {
 public:
  [[nodiscard]] static geocentric_plan create(
      geocentric_profile profile,
      geocentric_direction direction = geocentric_direction::forward) {
    cugeo_proj_geocentric_plan_options_v1 options{};
    options.abi_size = sizeof(options);
    options.profile = static_cast<std::uint32_t>(profile);
    options.direction = static_cast<std::uint32_t>(direction);
    options.dimensions = profile == geocentric_profile::wgs84 ? 3 : 2;
    options.always_xy = 1;
    cugeo_proj_geocentric_plan_v1 native{};
    auto native_error = detail::native_error();
    detail::throw_error(
        cugeo_proj_geocentric_plan_create_v1(&options, &native, &native_error),
        native_error);
    return geocentric_plan(
        std::make_shared<detail::geocentric_plan_state>(native));
  }

  [[nodiscard]] const cugeo_proj_geocentric_plan_v1* native_handle() const noexcept {
    return &state_->plan;
  }
  [[nodiscard]] geocentric_plan_ref ref() const {
    return geocentric_plan_ref(native_handle());
  }
  [[nodiscard]] std::string explain() const { return ref().explain(); }
  void transform(const host_geocentric_io& io) const { ref().transform(io); }
  // See cugeo_proj_geocentric_prepare_cuda.
  [[nodiscard]] geocentric_prepared_transform prepare(
      cuda_context_ref context, const device_resource& resource = {}) const;

 private:
  explicit geocentric_plan(
      std::shared_ptr<detail::geocentric_plan_state> state) noexcept
      : state_(std::move(state)) {}
  std::shared_ptr<detail::geocentric_plan_state> state_;
};

class geocentric_workspace_ref final {
 public:
  explicit geocentric_workspace_ref(cugeo_proj_geocentric_workspace_v1* handle)
      : handle_(handle) {
    if (handle == nullptr) {
      detail::throw_invalid("geocentric workspace is null");
    }
  }
  [[nodiscard]] cugeo_proj_geocentric_workspace_v1* native_handle() const noexcept {
    return handle_;
  }

 private:
  cugeo_proj_geocentric_workspace_v1* handle_;
};

class geocentric_prepared_transform_ref final {
 public:
  explicit geocentric_prepared_transform_ref(
      const cugeo_proj_geocentric_prepared_v1* handle)
      : handle_(handle) {
    if (handle == nullptr) {
      detail::throw_invalid("geocentric prepared transform is null");
    }
  }
  [[nodiscard]] const cugeo_proj_geocentric_prepared_v1* native_handle() const noexcept {
    return handle_;
  }
  [[nodiscard]] std::string explain() const {
    return detail::query_string(cugeo_proj_geocentric_prepared_explain_v1, handle_);
  }
  [[nodiscard]] borrowed_geocentric_execution enqueue(
      geocentric_workspace_ref workspace, const device_geocentric_io& io,
      cuda_stream_ref stream, resource_lease lease = {}) const;

 private:
  const cugeo_proj_geocentric_prepared_v1* handle_;
};

class geocentric_workspace final {
 public:
  geocentric_workspace(geocentric_workspace&&) noexcept = default;
  geocentric_workspace& operator=(geocentric_workspace&&) noexcept = default;
  geocentric_workspace(const geocentric_workspace&) = delete;
  geocentric_workspace& operator=(const geocentric_workspace&) = delete;

  [[nodiscard]] cugeo_proj_geocentric_workspace_v1* native_handle() const noexcept {
    return state_ ? state_->handle : nullptr;
  }
  [[nodiscard]] geocentric_workspace_ref ref() const {
    return geocentric_workspace_ref(native_handle());
  }

 private:
  friend class geocentric_prepared_transform;
  explicit geocentric_workspace(
      std::shared_ptr<detail::geocentric_workspace_state> state) noexcept
      : state_(std::move(state)) {}
  std::shared_ptr<detail::geocentric_workspace_state> state_;
};

class geocentric_execution final {
 public:
  geocentric_execution(geocentric_execution&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)),
        workspace_(std::move(other.workspace_)),
        lease_(std::move(other.lease_)) {}
  geocentric_execution& operator=(geocentric_execution&& other) noexcept {
    if (this != &other) {
      release();
      handle_ = std::exchange(other.handle_, nullptr);
      workspace_ = std::move(other.workspace_);
      lease_ = std::move(other.lease_);
    }
    return *this;
  }
  geocentric_execution(const geocentric_execution&) = delete;
  geocentric_execution& operator=(const geocentric_execution&) = delete;
  ~geocentric_execution() { release(); }

  [[nodiscard]] bool query() const {
    require_active();
    int complete = 0;
    auto native_error = detail::native_error();
    detail::throw_error(
        cugeo_proj_geocentric_execution_query_v1(handle_, &complete, &native_error),
        native_error);
    return complete != 0;
  }
  void wait() {
    require_active();
    auto native_error = detail::native_error();
    const auto result =
        cugeo_proj_geocentric_execution_wait_v1(handle_, &native_error);
    cugeo_proj_geocentric_execution_release_v1(handle_);
    handle_ = nullptr;
    workspace_.reset();
    lease_ = {};
    detail::throw_error(result, native_error);
  }

 private:
  friend class geocentric_prepared_transform;
  geocentric_execution(
      cugeo_proj_geocentric_execution_v1* handle,
      std::shared_ptr<detail::geocentric_workspace_state> workspace,
      resource_lease lease) noexcept
      : handle_(handle), workspace_(std::move(workspace)), lease_(std::move(lease)) {}
  void require_active() const {
    if (handle_ == nullptr) {
      detail::throw_invalid("geocentric execution is no longer active");
    }
  }
  void release() noexcept {
    cugeo_proj_geocentric_execution_release_v1(handle_);
    handle_ = nullptr;
    workspace_.reset();
    lease_ = {};
  }

  cugeo_proj_geocentric_execution_v1* handle_ = nullptr;
  std::shared_ptr<detail::geocentric_workspace_state> workspace_;
  resource_lease lease_;
};

class borrowed_geocentric_execution final {
 public:
  borrowed_geocentric_execution(borrowed_geocentric_execution&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)), lease_(std::move(other.lease_)) {}
  borrowed_geocentric_execution& operator=(borrowed_geocentric_execution&& other) noexcept {
    if (this != &other) {
      release();
      handle_ = std::exchange(other.handle_, nullptr);
      lease_ = std::move(other.lease_);
    }
    return *this;
  }
  borrowed_geocentric_execution(const borrowed_geocentric_execution&) = delete;
  borrowed_geocentric_execution& operator=(const borrowed_geocentric_execution&) = delete;
  ~borrowed_geocentric_execution() { release(); }

  [[nodiscard]] bool query() const {
    require_active();
    int complete = 0;
    auto native_error = detail::native_error();
    detail::throw_error(
        cugeo_proj_geocentric_execution_query_v1(handle_, &complete, &native_error),
        native_error);
    return complete != 0;
  }
  void wait() {
    require_active();
    auto native_error = detail::native_error();
    const auto result =
        cugeo_proj_geocentric_execution_wait_v1(handle_, &native_error);
    cugeo_proj_geocentric_execution_release_v1(handle_);
    handle_ = nullptr;
    lease_ = {};
    detail::throw_error(result, native_error);
  }

 private:
  friend class geocentric_prepared_transform_ref;
  borrowed_geocentric_execution(cugeo_proj_geocentric_execution_v1* handle,
                                 resource_lease lease) noexcept
      : handle_(handle), lease_(std::move(lease)) {}
  void require_active() const {
    if (handle_ == nullptr) {
      detail::throw_invalid("geocentric execution is no longer active");
    }
  }
  void release() noexcept {
    cugeo_proj_geocentric_execution_release_v1(handle_);
    handle_ = nullptr;
    lease_ = {};
  }

  cugeo_proj_geocentric_execution_v1* handle_ = nullptr;
  resource_lease lease_;
};

class geocentric_prepared_transform final {
 public:
  [[nodiscard]] cugeo_proj_geocentric_prepared_v1* native_handle() const noexcept {
    return state_->handle;
  }
  [[nodiscard]] geocentric_prepared_transform_ref ref() const {
    return geocentric_prepared_transform_ref(native_handle());
  }
  [[nodiscard]] std::string explain() const { return ref().explain(); }
  [[nodiscard]] geocentric_workspace make_workspace(
      std::size_t maximum_rows) const {
    cugeo_proj_geocentric_workspace_v1* handle = nullptr;
    auto native_error = detail::native_error();
    detail::throw_error(cugeo_proj_geocentric_workspace_create_for_count_v1(
                            state_->handle, maximum_rows, &handle, &native_error),
                        native_error);
    try {
      return geocentric_workspace(
          std::make_shared<detail::geocentric_workspace_state>(handle, state_));
    } catch (...) {
      cugeo_proj_geocentric_workspace_release_v1(handle);
      throw;
    }
  }
  [[nodiscard]] geocentric_execution enqueue(
      geocentric_workspace& workspace, const device_geocentric_io& io,
      cuda_stream_ref stream, resource_lease lease = {}) const {
    if (!workspace.state_) {
      detail::throw_invalid("geocentric workspace was moved from");
    }
    detail::native_geocentric_io native(io);
    cugeo_proj_geocentric_execution_v1* handle = nullptr;
    auto native_error = detail::native_error();
    const auto result = cugeo_proj_geocentric_enqueue_v1(
        state_->handle, workspace.state_->handle, native.get(),
        stream.native_handle(), &handle, &native_error);
    if (result != CUGEO_PROJ_SUCCESS && handle != nullptr) {
      // A later launch or completion operation can fail after earlier work was
      // submitted. Keep the workspace and caller lease alive while cleanup
      // establishes stream completion.
      cugeo_proj_geocentric_execution_release_v1(handle);
      handle = nullptr;
    }
    detail::throw_error(result, native_error);
    return geocentric_execution(handle, workspace.state_, std::move(lease));
  }

 private:
  friend class geocentric_plan;
  explicit geocentric_prepared_transform(
      std::shared_ptr<detail::geocentric_prepared_state> state) noexcept
      : state_(std::move(state)) {}
  std::shared_ptr<detail::geocentric_prepared_state> state_;
};

inline geocentric_prepared_transform geocentric_plan::prepare(
    cuda_context_ref context, const device_resource& resource) const {
  cugeo_proj_geocentric_prepared_v1* handle = nullptr;
  auto native_error = detail::native_error();
  detail::throw_error(cugeo_proj_geocentric_prepare_cuda(
                          &state_->plan, context.native_handle(), resource.native_handle(), &handle,
                          &native_error),
                      native_error);
  try {
    return geocentric_prepared_transform(
        std::make_shared<detail::geocentric_prepared_state>(handle, state_));
  } catch (...) {
    cugeo_proj_geocentric_prepared_release_v1(handle);
    throw;
  }
}

inline borrowed_geocentric_execution geocentric_prepared_transform_ref::enqueue(
    geocentric_workspace_ref workspace, const device_geocentric_io& io,
    cuda_stream_ref stream, resource_lease lease) const {
  detail::native_geocentric_io native(io);
  cugeo_proj_geocentric_execution_v1* handle = nullptr;
  auto native_error = detail::native_error();
  const auto result = cugeo_proj_geocentric_enqueue_v1(
      handle_, workspace.native_handle(), native.get(), stream.native_handle(),
      &handle, &native_error);
  if (result != CUGEO_PROJ_SUCCESS && handle != nullptr) {
    cugeo_proj_geocentric_execution_release_v1(handle);
    handle = nullptr;
  }
  detail::throw_error(result, native_error);
  return borrowed_geocentric_execution(handle, std::move(lease));
}

}  // namespace cugeo::proj

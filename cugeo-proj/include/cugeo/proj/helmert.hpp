// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/buffers.hpp>
#include <cugeo/proj/cuda.hpp>
#include <cugeo/proj/detail/strings.hpp>
#include <cugeo/proj/helmert.h>

#include <cstdint>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <utility>

namespace cugeo::proj {

enum class helmert_profile : std::uint32_t {
  qnd95_to_wgs84 = CUGEO_PROJ_HELMERT_QND95_TO_WGS84_EPSG_1840_V1,
  gda94_to_gda2020 = CUGEO_PROJ_HELMERT_GDA94_TO_GDA2020_EPSG_8048_V1,
  itrf2008_to_itrf2014 = CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1,
  itrf2014_to_nad83_2011 = CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1,
};

enum class helmert_direction : std::uint32_t {
  forward = CUGEO_PROJ_HELMERT_FORWARD_V1,
  inverse = CUGEO_PROJ_HELMERT_INVERSE_V1,
};

enum class helmert_epoch_mode : std::uint32_t {
  static_transform = CUGEO_PROJ_HELMERT_STATIC_V1,
  plan_epoch = CUGEO_PROJ_HELMERT_PLAN_EPOCH_V1,
  per_row_epoch = CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1,
};

struct device_helmert_io final {
  device_input_buffer longitude;
  device_input_buffer latitude;
  device_input_buffer height;
  device_input_buffer epoch;
  device_output_buffer out_longitude;
  device_output_buffer out_latitude;
  device_output_buffer out_height;
  device_output_buffer out_epoch;
  input_validity input;
  output_validity output;
  status_buffer status;
};

class cuda_event_ref final {
 public:
  explicit cuda_event_ref(std::uintptr_t value) : value_(value) {
    if (value == 0) {
      detail::throw_invalid("an explicit CUDA event is required");
    }
  }
  [[nodiscard]] std::uintptr_t native_handle() const noexcept { return value_; }

 private:
  std::uintptr_t value_;
};

namespace detail {

class native_helmert_io final {
 public:
  explicit native_helmert_io(const device_helmert_io& io)
      : input_(io.input.native()), output_(io.output.native()) {
    value_ = {sizeof(cugeo_proj_helmert_io_v1),
              0,
              io.longitude.native(),
              io.latitude.native(),
              io.height.native(),
              io.epoch.native(),
              io.out_longitude.native(),
              io.out_latitude.native(),
              io.out_height.native(),
              io.out_epoch.native(),
              input_,
              output_,
              io.status.native(),
              io.input.present() ? 1u : 0u,
              io.output.present() ? 1u : 0u};
  }
  [[nodiscard]] const cugeo_proj_helmert_io_v1* get() const noexcept {
    return &value_;
  }

 private:
  cugeo_proj_bitmap input_{};
  cugeo_proj_bitmap output_{};
  cugeo_proj_helmert_io_v1 value_{};
};

struct helmert_prepared_state final {
  explicit helmert_prepared_state(cugeo_proj_helmert_prepared_v1* value) noexcept
      : handle(value) {}
  ~helmert_prepared_state() { cugeo_proj_helmert_prepared_release_v1(handle); }
  cugeo_proj_helmert_prepared_v1* handle;
};

struct helmert_workspace_state final {
  helmert_workspace_state(
      cugeo_proj_helmert_workspace_v1* value,
      std::shared_ptr<helmert_prepared_state> owner) noexcept
      : handle(value), prepared_owner(std::move(owner)) {}
  ~helmert_workspace_state() {
    auto error = detail::native_error();
    if (cugeo_proj_helmert_workspace_release_v1(handle, &error) !=
        CUGEO_PROJ_SUCCESS) {
      auto* retained = new (std::nothrow)
          std::shared_ptr<helmert_prepared_state>(std::move(prepared_owner));
      if (retained == nullptr) std::terminate();
    }
  }
  cugeo_proj_helmert_workspace_v1* handle;
  std::shared_ptr<helmert_prepared_state> prepared_owner;
};

}  // namespace detail

class prepared_helmert_transform;
class helmert_workspace;
class managed_helmert_execution;

class helmert_execution final {
 public:
  helmert_execution(helmert_execution&& other) noexcept
      : event_(std::exchange(other.event_, 0)), lease_(std::move(other.lease_)) {}
  helmert_execution& operator=(helmert_execution&& other) noexcept {
    if (this != &other) {
      release();
      event_ = std::exchange(other.event_, 0);
      lease_ = std::move(other.lease_);
    }
    return *this;
  }
  helmert_execution(const helmert_execution&) = delete;
  helmert_execution& operator=(const helmert_execution&) = delete;
  ~helmert_execution() { release(); }

  [[nodiscard]] bool query() const {
    require_active();
    int complete = 0;
    auto native_error = detail::native_error();
    detail::throw_error(
        cugeo_proj_helmert_completion_query_v1(event_, &complete, &native_error),
        native_error);
    return complete != 0;
  }
  void wait() {
    require_active();
    auto native_error = detail::native_error();
    const auto result = cugeo_proj_helmert_completion_wait_v1(event_, &native_error);
    event_ = 0;
    lease_ = {};
    detail::throw_error(result, native_error);
  }

 private:
  friend class helmert_plan;
  helmert_execution(std::uintptr_t event, resource_lease lease) noexcept
      : event_(event), lease_(std::move(lease)) {}
  void require_active() const {
    if (event_ == 0) {
      detail::throw_invalid("Helmert execution is no longer active");
    }
  }
  void release() noexcept {
    if (event_ != 0) {
      cugeo_proj_error ignored{sizeof(ignored), 0, {}};
      static_cast<void>(cugeo_proj_helmert_completion_wait_v1(event_, &ignored));
      event_ = 0;
      lease_ = {};
    }
  }

  std::uintptr_t event_ = 0;
  resource_lease lease_;
};

class helmert_plan final {
 public:
  [[nodiscard]] static helmert_plan from_profile(
      helmert_profile profile,
      helmert_direction direction = helmert_direction::forward,
      helmert_epoch_mode epoch_mode = helmert_epoch_mode::static_transform,
      double coordinate_epoch_year = 0.0) {
    cugeo_proj_helmert_profile_options_v1 options{};
    options.abi_size = sizeof(options);
    options.profile = static_cast<std::uint32_t>(profile);
    options.direction = static_cast<std::uint32_t>(direction);
    options.epoch_mode = static_cast<std::uint32_t>(epoch_mode);
    options.coordinate_epoch_year = coordinate_epoch_year;
    cugeo_proj_helmert_plan_v1 plan{};
    auto native_error = detail::native_error();
    detail::throw_error(
        cugeo_proj_helmert_plan_from_profile_v1(&options, &plan, &native_error),
        native_error);
    return helmert_plan(plan);
  }

  [[nodiscard]] static helmert_plan from_crs(
      std::uint32_t source_epsg, std::uint32_t target_epsg,
      helmert_direction direction = helmert_direction::forward,
      helmert_epoch_mode epoch_mode = helmert_epoch_mode::static_transform,
      double coordinate_epoch_year = 0.0) {
    cugeo_proj_helmert_crs_options_v1 options{};
    options.abi_size = sizeof(options);
    options.source_epsg = source_epsg;
    options.target_epsg = target_epsg;
    options.direction = static_cast<std::uint32_t>(direction);
    options.epoch_mode = static_cast<std::uint32_t>(epoch_mode);
    options.coordinate_epoch_year = coordinate_epoch_year;
    options.always_xy = 1;
    cugeo_proj_helmert_plan_v1 plan{};
    auto native_error = detail::native_error();
    detail::throw_error(
        cugeo_proj_helmert_plan_from_crs_v1(&options, &plan, &native_error),
        native_error);
    return helmert_plan(plan);
  }

  [[nodiscard]] const cugeo_proj_helmert_plan_v1* native_handle() const noexcept {
    return &plan_;
  }

  [[nodiscard]] prepared_helmert_transform prepare(
      cuda_context_ref context) const;

  [[nodiscard]] helmert_execution enqueue(
      const device_helmert_io& io, cuda_context_ref context,
      cuda_stream_ref stream, cuda_event_ref completion,
      resource_lease lease = {}, bool fixed_q62 = false) const {
    detail::native_helmert_io native(io);
    auto native_error = detail::native_error();
    detail::throw_error(cugeo_proj_helmert_enqueue_with_event_v1(
                            &plan_, native.get(), context.native_handle(),
                            stream.native_handle(), completion.native_handle(),
                            fixed_q62 ? 1u : 0u, &native_error),
                        native_error);
    return helmert_execution(completion.native_handle(), std::move(lease));
  }

 private:
  explicit helmert_plan(cugeo_proj_helmert_plan_v1 plan) noexcept : plan_(plan) {}
  cugeo_proj_helmert_plan_v1 plan_{};
};

class helmert_workspace final {
 public:
  helmert_workspace(helmert_workspace&&) noexcept = default;
  helmert_workspace& operator=(helmert_workspace&&) noexcept = default;
  helmert_workspace(const helmert_workspace&) = delete;
  helmert_workspace& operator=(const helmert_workspace&) = delete;
  [[nodiscard]] cugeo_proj_helmert_workspace_v1* native_handle() const noexcept {
    return state_ ? state_->handle : nullptr;
  }

 private:
  friend class prepared_helmert_transform;
  explicit helmert_workspace(
      std::shared_ptr<detail::helmert_workspace_state> state) noexcept
      : state_(std::move(state)) {}
  std::shared_ptr<detail::helmert_workspace_state> state_;
};

class managed_helmert_execution final {
 public:
  managed_helmert_execution(managed_helmert_execution&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)),
        workspace_(std::move(other.workspace_)),
        lease_(std::move(other.lease_)) {}
  managed_helmert_execution& operator=(managed_helmert_execution&& other) noexcept {
    if (this != &other) {
      release();
      handle_ = std::exchange(other.handle_, nullptr);
      workspace_ = std::move(other.workspace_);
      lease_ = std::move(other.lease_);
    }
    return *this;
  }
  managed_helmert_execution(const managed_helmert_execution&) = delete;
  managed_helmert_execution& operator=(const managed_helmert_execution&) = delete;
  ~managed_helmert_execution() { release(); }

  [[nodiscard]] bool query() const {
    require_active();
    int complete = 0;
    auto native_error = detail::native_error();
    detail::throw_error(cugeo_proj_helmert_execution_query_v1(
                            handle_, &complete, &native_error),
                        native_error);
    return complete != 0;
  }
  void wait() {
    require_active();
    auto native_error = detail::native_error();
    const auto result =
        cugeo_proj_helmert_execution_wait_v1(handle_, &native_error);
    detail::throw_error(result, native_error);
    close();
  }
  void close() {
    require_active();
    auto native_error = detail::native_error();
    const auto result =
        cugeo_proj_helmert_execution_release_v1(handle_, &native_error);
    detail::throw_error(result, native_error);
    clear();
  }

 private:
  friend class prepared_helmert_transform;
  managed_helmert_execution(
      cugeo_proj_helmert_execution_v1* handle,
      std::shared_ptr<detail::helmert_workspace_state> workspace,
      resource_lease lease) noexcept
      : handle_(handle),
        workspace_(std::move(workspace)),
        lease_(std::move(lease)) {}
  void require_active() const {
    if (handle_ == nullptr)
      detail::throw_invalid("Helmert execution is no longer active");
  }
  void release() noexcept {
    if (handle_ == nullptr) return;
    auto native_error = detail::native_error();
    if (cugeo_proj_helmert_execution_release_v1(handle_, &native_error) !=
        CUGEO_PROJ_SUCCESS) {
      struct retained_execution final {
        cugeo_proj_helmert_execution_v1* handle;
        std::shared_ptr<detail::helmert_workspace_state> workspace;
        resource_lease lease;
      };
      auto* retained = new (std::nothrow) retained_execution{
          handle_, std::move(workspace_), std::move(lease_)};
      if (retained == nullptr) std::terminate();
    }
    clear();
  }
  void clear() noexcept {
    handle_ = nullptr;
    workspace_.reset();
    lease_ = {};
  }
  cugeo_proj_helmert_execution_v1* handle_ = nullptr;
  std::shared_ptr<detail::helmert_workspace_state> workspace_;
  resource_lease lease_;
};

class prepared_helmert_transform final {
 public:
  [[nodiscard]] cugeo_proj_helmert_prepared_v1* native_handle() const noexcept {
    return state_->handle;
  }
  [[nodiscard]] helmert_workspace make_workspace() const {
    cugeo_proj_helmert_workspace_v1* handle = nullptr;
    auto native_error = detail::native_error();
    detail::throw_error(cugeo_proj_helmert_workspace_create_v1(
                            state_->handle, &handle, &native_error),
                        native_error);
    try {
      return helmert_workspace(
          std::make_shared<detail::helmert_workspace_state>(handle, state_));
    } catch (...) {
      auto ignored = detail::native_error();
      static_cast<void>(
          cugeo_proj_helmert_workspace_release_v1(handle, &ignored));
      throw;
    }
  }
  [[nodiscard]] managed_helmert_execution enqueue(
      helmert_workspace& workspace, const device_helmert_io& io,
      cuda_stream_ref stream, resource_lease lease = {},
      bool fixed_q62 = false) const {
    if (!workspace.state_)
      detail::throw_invalid("Helmert workspace was moved from");
    detail::native_helmert_io native(io);
    cugeo_proj_helmert_execution_v1* handle = nullptr;
    auto native_error = detail::native_error();
    const auto result = cugeo_proj_helmert_enqueue_prepared_v1(
        state_->handle, workspace.state_->handle, native.get(),
        stream.native_handle(), fixed_q62 ? 1u : 0u, &handle, &native_error);
    if (result != CUGEO_PROJ_SUCCESS) {
      auto ignored = detail::native_error();
      static_cast<void>(
          cugeo_proj_helmert_execution_release_v1(handle, &ignored));
      detail::throw_error(result, native_error);
    }
    return managed_helmert_execution(handle, workspace.state_,
                                     std::move(lease));
  }

 private:
  friend class helmert_plan;
  explicit prepared_helmert_transform(
      std::shared_ptr<detail::helmert_prepared_state> state) noexcept
      : state_(std::move(state)) {}
  std::shared_ptr<detail::helmert_prepared_state> state_;
};

inline prepared_helmert_transform helmert_plan::prepare(
    cuda_context_ref context) const {
  cugeo_proj_helmert_prepared_v1* handle = nullptr;
  auto native_error = detail::native_error();
  detail::throw_error(cugeo_proj_helmert_prepare_cuda_v1(
                          &plan_, context.native_handle(), &handle,
                          &native_error),
                      native_error);
  try {
    return prepared_helmert_transform(
        std::make_shared<detail::helmert_prepared_state>(handle));
  } catch (...) {
    cugeo_proj_helmert_prepared_release_v1(handle);
    throw;
  }
}

}  // namespace cugeo::proj

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/buffers.hpp>
#include <cugeo/proj/cuda.hpp>
#include <cugeo/proj/detail/strings.hpp>
#include <cugeo/proj/frame.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace cugeo::proj {

enum class frame_profile : std::uint32_t {
  qatar_grid_to_utm39n = CUGEO_PROJ_FRAME_QATAR_GRID_TO_UTM39N,
};

enum class frame_direction : std::uint32_t { forward = 0, inverse = 1 };

namespace detail {

struct frame_plan_state final {
  explicit frame_plan_state(cugeo_proj_frame_plan* value) noexcept : handle(value) {}
  ~frame_plan_state() { cugeo_proj_frame_plan_release(handle); }
  frame_plan_state(const frame_plan_state&) = delete;
  frame_plan_state& operator=(const frame_plan_state&) = delete;
  cugeo_proj_frame_plan* handle;
};

struct frame_prepared_state final {
  frame_prepared_state(cugeo_proj_frame_prepared* value,
                       std::shared_ptr<frame_plan_state> owner) noexcept
      : handle(value), plan_owner(std::move(owner)) {}
  ~frame_prepared_state() { cugeo_proj_frame_prepared_release(handle); }
  frame_prepared_state(const frame_prepared_state&) = delete;
  frame_prepared_state& operator=(const frame_prepared_state&) = delete;
  cugeo_proj_frame_prepared* handle;
  std::shared_ptr<frame_plan_state> plan_owner;
};

struct frame_workspace_state final {
  frame_workspace_state(cugeo_proj_frame_workspace* value,
                        std::shared_ptr<frame_prepared_state> owner) noexcept
      : handle(value), prepared_owner(std::move(owner)) {}
  ~frame_workspace_state() { cugeo_proj_frame_workspace_release(handle); }
  frame_workspace_state(const frame_workspace_state&) = delete;
  frame_workspace_state& operator=(const frame_workspace_state&) = delete;
  cugeo_proj_frame_workspace* handle;
  std::shared_ptr<frame_prepared_state> prepared_owner;
};

}  // namespace detail

class frame_prepared_transform;
class frame_workspace;
class frame_execution;

class frame_plan final {
 public:
  [[nodiscard]] static frame_plan create(
      frame_profile profile,
      frame_direction direction = frame_direction::forward) {
    cugeo_proj_frame_plan_options options{};
    options.abi_size = sizeof(options);
    options.profile = static_cast<std::uint32_t>(profile);
    options.direction = static_cast<std::uint32_t>(direction);
    options.dimensions = 3;
    options.always_xy = 1;
    cugeo_proj_frame_plan* handle = nullptr;
    auto native_error = detail::native_error();
    detail::throw_error(cugeo_proj_frame_plan_create(&options, &handle, &native_error),
                        native_error);
    try {
      return frame_plan(std::make_shared<detail::frame_plan_state>(handle));
    } catch (...) {
      cugeo_proj_frame_plan_release(handle);
      throw;
    }
  }

  [[nodiscard]] cugeo_proj_frame_plan* native_handle() const noexcept {
    return state_->handle;
  }
  [[nodiscard]] std::string explain() const {
    return detail::query_string(cugeo_proj_frame_plan_explain, state_->handle);
  }
  // See cugeo_proj_frame_prepare_cuda.
  [[nodiscard]] frame_prepared_transform prepare(
      cuda_context_ref context, const device_resource& resource = {}) const;

 private:
  explicit frame_plan(std::shared_ptr<detail::frame_plan_state> state) noexcept
      : state_(std::move(state)) {}
  std::shared_ptr<detail::frame_plan_state> state_;
};

class frame_workspace final {
 public:
  frame_workspace(frame_workspace&&) noexcept = default;
  frame_workspace& operator=(frame_workspace&&) noexcept = default;
  frame_workspace(const frame_workspace&) = delete;
  frame_workspace& operator=(const frame_workspace&) = delete;
  [[nodiscard]] cugeo_proj_frame_workspace* native_handle() const noexcept {
    return state_ ? state_->handle : nullptr;
  }

 private:
  friend class frame_prepared_transform;
  explicit frame_workspace(
      std::shared_ptr<detail::frame_workspace_state> state) noexcept
      : state_(std::move(state)) {}
  std::shared_ptr<detail::frame_workspace_state> state_;
};

class frame_execution final {
 public:
  frame_execution(frame_execution&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)),
        workspace_(std::move(other.workspace_)),
        lease_(std::move(other.lease_)) {}
  frame_execution& operator=(frame_execution&& other) noexcept {
    if (this != &other) {
      release();
      handle_ = std::exchange(other.handle_, nullptr);
      workspace_ = std::move(other.workspace_);
      lease_ = std::move(other.lease_);
    }
    return *this;
  }
  frame_execution(const frame_execution&) = delete;
  frame_execution& operator=(const frame_execution&) = delete;
  ~frame_execution() { release(); }

  [[nodiscard]] bool query() const {
    require_active();
    int complete = 0;
    auto native_error = detail::native_error();
    detail::throw_error(
        cugeo_proj_frame_execution_query(handle_, &complete, &native_error),
        native_error);
    return complete != 0;
  }
  void wait() {
    require_active();
    auto native_error = detail::native_error();
    const auto result = cugeo_proj_frame_execution_wait(handle_, &native_error);
    cugeo_proj_frame_execution_release(handle_);
    handle_ = nullptr;
    workspace_.reset();
    lease_ = {};
    detail::throw_error(result, native_error);
  }

 private:
  friend class frame_prepared_transform;
  frame_execution(cugeo_proj_frame_execution* handle,
                  std::shared_ptr<detail::frame_workspace_state> workspace,
                  resource_lease lease) noexcept
      : handle_(handle), workspace_(std::move(workspace)), lease_(std::move(lease)) {}
  void require_active() const {
    if (handle_ == nullptr) {
      detail::throw_invalid("frame execution is no longer active");
    }
  }
  void release() noexcept {
    cugeo_proj_frame_execution_release(handle_);
    handle_ = nullptr;
    workspace_.reset();
    lease_ = {};
  }
  cugeo_proj_frame_execution* handle_ = nullptr;
  std::shared_ptr<detail::frame_workspace_state> workspace_;
  resource_lease lease_;
};

class frame_prepared_transform final {
 public:
  [[nodiscard]] cugeo_proj_frame_prepared* native_handle() const noexcept {
    return state_->handle;
  }
  [[nodiscard]] frame_workspace make_workspace(std::size_t maximum_rows) const {
    cugeo_proj_frame_workspace* handle = nullptr;
    auto native_error = detail::native_error();
    detail::throw_error(cugeo_proj_frame_workspace_create_for_count(
                            state_->handle, maximum_rows, &handle, &native_error),
                        native_error);
    try {
      return frame_workspace(
          std::make_shared<detail::frame_workspace_state>(handle, state_));
    } catch (...) {
      cugeo_proj_frame_workspace_release(handle);
      throw;
    }
  }
  [[nodiscard]] frame_execution enqueue(
      frame_workspace& workspace, const device_transform_io_3d& io,
      cuda_stream_ref stream, resource_lease lease = {}) const {
    if (!workspace.state_) {
      detail::throw_invalid("frame workspace was moved from");
    }
    detail::native_transform_io_3d<device_transform_io_3d> native(io);
    cugeo_proj_frame_execution* handle = nullptr;
    auto native_error = detail::native_error();
    const auto result = cugeo_proj_frame_enqueue_3d(
        state_->handle, workspace.state_->handle, native.get(),
        stream.native_handle(), &handle, &native_error);
    if (result != CUGEO_PROJ_SUCCESS) {
      cugeo_proj_frame_execution_release(handle);
      detail::throw_error(result, native_error);
    }
    return frame_execution(handle, workspace.state_, std::move(lease));
  }

 private:
  friend class frame_plan;
  explicit frame_prepared_transform(
      std::shared_ptr<detail::frame_prepared_state> state) noexcept
      : state_(std::move(state)) {}
  std::shared_ptr<detail::frame_prepared_state> state_;
};

inline frame_prepared_transform frame_plan::prepare(
    cuda_context_ref context, const device_resource& resource) const {
  cugeo_proj_frame_prepared* handle = nullptr;
  auto native_error = detail::native_error();
  detail::throw_error(cugeo_proj_frame_prepare_cuda(
                          state_->handle, context.native_handle(), resource.native_handle(), &handle,
                          &native_error),
                      native_error);
  try {
    return frame_prepared_transform(
        std::make_shared<detail::frame_prepared_state>(handle, state_));
  } catch (...) {
    cugeo_proj_frame_prepared_release(handle);
    throw;
  }
}

}  // namespace cugeo::proj

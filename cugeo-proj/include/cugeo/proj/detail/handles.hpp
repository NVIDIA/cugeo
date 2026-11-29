// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/proj.h>
#include <cugeo/proj/resolution.h>

#include <cstdint>
#include <memory>
#include <utility>

namespace cugeo::proj::detail {

template <typename Handle, auto Release>
class unique_native_handle final {
 public:
  unique_native_handle() noexcept = default;
  explicit unique_native_handle(Handle* value) noexcept : handle_(value) {}
  ~unique_native_handle() { Release(handle_); }

  unique_native_handle(unique_native_handle&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}
  unique_native_handle& operator=(unique_native_handle&& other) noexcept {
    if (this != &other) {
      reset();
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }
  unique_native_handle(const unique_native_handle&) = delete;
  unique_native_handle& operator=(const unique_native_handle&) = delete;

  [[nodiscard]] Handle* get() const noexcept { return handle_; }
  [[nodiscard]] Handle** output() noexcept {
    reset();
    return &handle_;
  }
  void reset(Handle* value = nullptr) noexcept {
    Release(handle_);
    handle_ = value;
  }
  [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }
  operator Handle*() const noexcept { return handle_; }

 private:
  Handle* handle_ = nullptr;
};

using plan_handle = unique_native_handle<cugeo_proj_plan, cugeo_proj_plan_release>;
using host_transform_handle =
    unique_native_handle<cugeo_proj_host_transform, cugeo_proj_host_transform_release>;
using prepared_handle =
    unique_native_handle<cugeo_proj_prepared, cugeo_proj_prepared_release>;
using workspace_handle =
    unique_native_handle<cugeo_proj_workspace, cugeo_proj_workspace_release>;

struct resolution_state final {
  explicit resolution_state(cugeo_proj_resolution* value) noexcept : handle(value) {}
  ~resolution_state() { cugeo_proj_resolution_release(handle); }

  resolution_state(const resolution_state&) = delete;
  resolution_state& operator=(const resolution_state&) = delete;

  cugeo_proj_resolution* handle;
};

// A plan owns either a projection plan or a host route transform; a route
// retains its resolution for device preparation.
struct plan_state final {
  explicit plan_state(cugeo_proj_plan* value) noexcept : handle(value) {}
  plan_state(cugeo_proj_host_transform* value, std::uint32_t axis,
             std::uint32_t ordinates, std::shared_ptr<resolution_state> owner) noexcept
      : host(value), axis_order(axis), dimensions(ordinates),
        resolution(std::move(owner)) {}
  ~plan_state() {
    cugeo_proj_plan_release(handle);
    cugeo_proj_host_transform_release(host);
  }

  plan_state(const plan_state&) = delete;
  plan_state& operator=(const plan_state&) = delete;

  cugeo_proj_plan* handle = nullptr;
  cugeo_proj_host_transform* host = nullptr;
  std::uint32_t axis_order = 0;
  /// 3 when rows carry z, otherwise 2.
  std::uint32_t dimensions = 2;
  std::shared_ptr<resolution_state> resolution;
};

struct prepared_state final {
  prepared_state(cugeo_proj_prepared* value, std::shared_ptr<plan_state> owner) noexcept
      : handle(value), plan_owner(std::move(owner)) {}
  prepared_state(cugeo_proj_route_prepared* value,
                 std::shared_ptr<plan_state> owner) noexcept
      : route(value), plan_owner(std::move(owner)) {}
  ~prepared_state() {
    cugeo_proj_prepared_release(handle);
    cugeo_proj_route_prepared_release(route);
  }

  prepared_state(const prepared_state&) = delete;
  prepared_state& operator=(const prepared_state&) = delete;

  cugeo_proj_prepared* handle = nullptr;
  cugeo_proj_route_prepared* route = nullptr;
  std::shared_ptr<plan_state> plan_owner;
};

struct workspace_state final {
  workspace_state(cugeo_proj_workspace* value,
                  std::shared_ptr<prepared_state> owner) noexcept
      : handle(value), prepared_owner(std::move(owner)) {}
  workspace_state(cugeo_proj_route_workspace* value,
                  std::shared_ptr<prepared_state> owner) noexcept
      : route(value), prepared_owner(std::move(owner)) {}
  ~workspace_state() {
    cugeo_proj_workspace_release(handle);
    cugeo_proj_route_workspace_release(route);
  }

  workspace_state(const workspace_state&) = delete;
  workspace_state& operator=(const workspace_state&) = delete;

  cugeo_proj_workspace* handle = nullptr;
  cugeo_proj_route_workspace* route = nullptr;
  std::shared_ptr<prepared_state> prepared_owner;
};

}  // namespace cugeo::proj::detail

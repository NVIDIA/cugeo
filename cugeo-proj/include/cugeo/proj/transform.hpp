// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/buffers.hpp>
#include <cugeo/proj/cuda.hpp>
#include <cugeo/proj/detail/handles.hpp>
#include <cugeo/proj/detail/strings.hpp>

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace cugeo::proj {

class prepared_transform;
class workspace;
class execution;
class borrowed_execution;

/// Own the inverse of the borrowed selected host. The result outlives its
/// source and resolution; native restrictions and typed refusals are retained.
[[nodiscard]] inline detail::host_transform_handle prepare_inverse(
    const cugeo_proj_host_transform* source) {
  detail::host_transform_handle result;
  auto native_error = detail::native_error();
  detail::throw_error(cugeo_proj_host_transform_create_inverse(
                          source, 0, 0, nullptr,  result.output(), &native_error), native_error);
  return result;
}

/// Synchronous mathematical chart proof in the borrowed host executor's axes and
/// units. The executor must outlive the call. Throws the native typed error
/// for malformed or unproved domains; returns no coordinates or envelope.
inline void certify_rectangle(const cugeo_proj_host_transform* transform,
                              const std::array<double, 4>& bounds) {
  auto native_error = detail::native_error();
  detail::throw_error(cugeo_proj_host_transform_certify_rectangle(
                          transform, bounds[0], bounds[1], bounds[2], bounds[3],
                          &native_error),
                      native_error);
}

class plan_ref final {
 public:
  explicit plan_ref(const cugeo_proj_plan* handle) : handle_(handle) {
    if (handle == nullptr) {
      detail::throw_invalid("plan handle is null");
    }
  }

  [[nodiscard]] const cugeo_proj_plan* native_handle() const noexcept { return handle_; }
  [[nodiscard]] std::string explain() const {
    return detail::query_string(cugeo_proj_plan_explain, handle_);
  }
  void transform(const host_transform_io& io) const {
    detail::native_transform_io native(io);
    auto native_error = detail::native_error();
    detail::throw_error(cugeo_proj_transform_host(handle_, native.get(), 0, 0, nullptr,  &native_error),
                        native_error);
  }

 private:
  const cugeo_proj_plan* handle_;
};

enum class axis_order : std::uint32_t {
  always_xy = CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY,
  native = CUGEO_PROJ_AXIS_ORDER_NATIVE,
};

/// Options that guide which operation PROJ selects for a CRS pair.
struct resolve_options final {
  /// West, south, east, and north in degrees.
  std::optional<std::array<double, 4>> area_of_interest;
  /// The only directory searched for grids. Empty searches none.
  std::string resource_directory;
  /// An operation authority code such as "EPSG:1173". Empty pins none.
  std::string operation;
  /// The decimal year of every row for a time-dependent operation.
  std::optional<double> epoch;
  /// Use the reference epoch of the frame instead of `epoch`.
  bool reference_epoch = false;
};

namespace detail {

inline void append_json_string(std::string& out, std::string_view value) {
  out.push_back('"');
  for (const char character : value) {
    const auto code = static_cast<unsigned char>(character);
    if (character == '"' || character == '\\') {
      out.push_back('\\');
      out.push_back(character);
    } else if (code < 0x20) {
      char escaped[7];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", code);
      out.append(escaped);
    } else {
      out.push_back(character);
    }
  }
  out.push_back('"');
}

inline void append_json_number(std::string& out, double value) {
  char digits[32];
  const auto result = std::to_chars(digits, digits + sizeof(digits), value);
  if (result.ec != std::errc{}) {
    throw_invalid("a number cannot be written to the resolution request");
  }
  out.append(digits, result.ptr);
}

[[nodiscard]] inline std::string resolution_request(std::string_view source,
                                                    std::string_view target,
                                                    const resolve_options& options) {
  if (options.epoch && options.reference_epoch) {
    throw_invalid("supply either epoch or reference_epoch, not both");
  }
  std::string request = "{\"source\":";
  append_json_string(request, source);
  request += ",\"target\":";
  append_json_string(request, target);
  if (options.area_of_interest) {
    request += ",\"area_of_interest\":[";
    for (std::size_t index = 0; index < 4; ++index) {
      if (index != 0) request.push_back(',');
      append_json_number(request, (*options.area_of_interest)[index]);
    }
    request.push_back(']');
  }
  if (!options.resource_directory.empty()) {
    request += ",\"resource_directory\":";
    append_json_string(request, options.resource_directory);
  }
  if (!options.operation.empty()) {
    request += ",\"pin\":{\"pin\":\"authority\",\"code\":";
    append_json_string(request, options.operation);
    request.push_back('}');
  }
  if (options.reference_epoch) {
    request += ",\"epoch\":{\"choice\":\"reference_epoch\"}";
  } else if (options.epoch) {
    request += ",\"epoch\":{\"choice\":\"supplied\",\"decimal_year\":\"";
    append_json_number(request, *options.epoch);
    request += "\"}";
  }
  request.push_back('}');
  return request;
}

}  // namespace detail

/// One PROJ operation selected for a CRS pair. `plan::from_crs` resolves its
/// pair internally; use this class to inspect or record the selection first.
class resolution final {
 public:
  [[nodiscard]] static resolution resolve(std::string_view source,
                                          std::string_view target,
                                          const resolve_options& options = {}) {
    const std::string request = detail::resolution_request(source, target, options);
    cugeo_proj_resolution* handle = nullptr;
    auto native_error = detail::native_error();
    detail::throw_error(
        cugeo_proj_resolution_create(request.c_str(), 0, 0, nullptr,  &handle, &native_error),
        native_error);
    return adopt(handle);
  }

  /// Load and verify a record from `record()`.
  [[nodiscard]] static resolution from_record(std::string_view record,
                                              std::string_view resource_directory = {}) {
    const std::string text(record);
    const std::string directory(resource_directory);
    cugeo_proj_resolution* handle = nullptr;
    auto native_error = detail::native_error();
    detail::throw_error(
        cugeo_proj_resolution_load_record(
            text.c_str(), directory.empty() ? nullptr : directory.c_str(), &handle,
            &native_error),
        native_error);
    return adopt(handle);
  }

  [[nodiscard]] std::string explain() const {
    return detail::query_string(cugeo_proj_resolution_explain, native_handle());
  }
  [[nodiscard]] std::string record() const {
    return detail::query_string(cugeo_proj_resolution_record, native_handle());
  }
  /// 3 for a pair of three-dimensional CRSs, otherwise 2.
  [[nodiscard]] std::uint32_t dimensions() const {
    std::uint32_t value = 0;
    auto native_error = detail::native_error();
    detail::throw_error(
        cugeo_proj_resolution_dimensions(native_handle(), &value, &native_error),
        native_error);
    return value;
  }
  [[nodiscard]] cugeo_proj_resolution* native_handle() const noexcept {
    return state_->handle;
  }

 private:
  friend class plan;
  explicit resolution(std::shared_ptr<detail::resolution_state> state) noexcept
      : state_(std::move(state)) {}

  [[nodiscard]] static resolution adopt(cugeo_proj_resolution* handle) {
    try {
      return resolution(std::make_shared<detail::resolution_state>(handle));
    } catch (...) {
      cugeo_proj_resolution_release(handle);
      throw;
    }
  }

  std::shared_ptr<detail::resolution_state> state_;
};

/// Executes the operation PROJ selects for an admitted CRS pair, as a projection
/// plan or typed route. Execution requires equal source and target ordinate counts,
/// two or three. Three-dimensional pairs use `_3d` IO types; two-dimensional
/// pairs use two-dimensional IO types.
class plan final {
 public:
  [[nodiscard]] static plan from_epsg(std::uint32_t source_epsg,
                                      std::uint32_t target_epsg) {
    return from_crs("EPSG:" + std::to_string(source_epsg),
                    "EPSG:" + std::to_string(target_epsg));
  }

  [[nodiscard]] static plan from_crs(std::string_view source_crs,
                                     std::string_view target_crs,
                                     const resolve_options& options = {},
                                     axis_order order = axis_order::always_xy) {
    return from_resolution(resolution::resolve(source_crs, target_crs, options),
                           order);
  }

  /// Load, verify, and execute a record from `record()`.
  [[nodiscard]] static plan from_record(std::string_view record,
                                        std::string_view resource_directory = {},
                                        axis_order order = axis_order::always_xy) {
    return from_resolution(resolution::from_record(record, resource_directory), order);
  }

  /// Execute `selected` with the executor that cugeo_proj_resolution_executor
  /// chooses. The plan shares ownership of the resolution.
  [[nodiscard]] static plan from_resolution(const resolution& selected,
                                            axis_order order = axis_order::always_xy) {
    auto native_error = detail::native_error();
    const auto native_order = static_cast<std::uint32_t>(order);
    std::uint32_t executor = 0;
    detail::throw_error(cugeo_proj_resolution_executor(selected.native_handle(),
                                                       native_order, 0, 0, nullptr,  &executor,
                                                       &native_error),
                        native_error);
    if (executor == CUGEO_PROJ_EXECUTOR_ROUTE) {
      const std::uint32_t dimensions = selected.dimensions();
      cugeo_proj_host_transform* host = nullptr;
      detail::throw_error(
          cugeo_proj_host_transform_create(selected.native_handle(), native_order, 0, 0, nullptr,  &host,
                                        &native_error),
          native_error);
      try {
        return plan(std::make_shared<detail::plan_state>(host, native_order, dimensions,
                                                         selected.state_));
      } catch (...) {
        cugeo_proj_host_transform_release(host);
        throw;
      }
    }
    cugeo_proj_plan* handle = nullptr;
    detail::throw_error(
        cugeo_proj_plan_create_resolution(selected.native_handle(), 0, 0, nullptr,  &handle, &native_error),
        native_error);
    try {
      auto state = std::make_shared<detail::plan_state>(handle);
      state->resolution = selected.state_;
      return plan(std::move(state));
    } catch (...) {
      cugeo_proj_plan_release(handle);
      throw;
    }
  }

  /// 3 for a pair of three-dimensional CRSs, otherwise 2.
  [[nodiscard]] std::uint32_t dimensions() const noexcept { return state_->dimensions; }
  /// The projection plan, or null when the pair executes as a route.
  [[nodiscard]] cugeo_proj_plan* native_handle() const noexcept { return state_->handle; }
  [[nodiscard]] plan_ref ref() const { return plan_ref(native_handle()); }
  [[nodiscard]] std::string explain() const {
    if (state_->handle != nullptr) return ref().explain();
    return detail::query_string(cugeo_proj_resolution_explain,
                                state_->resolution->handle);
  }
  /// A record that `from_record` verifies and executes.
  [[nodiscard]] std::string record() const {
    return detail::query_string(cugeo_proj_resolution_record,
                                state_->resolution->handle);
  }
  void transform(const host_transform_io& io) const {
    if (state_->dimensions == 3) {
      detail::throw_invalid("this CRS pair is three-dimensional; use host_transform_io_3d");
    }
    if (state_->handle != nullptr) {
      ref().transform(io);
      return;
    }
    detail::native_route_io_2d<host_transform_io> native(io);
    auto native_error = detail::native_error();
    detail::throw_error(
        cugeo_proj_host_transform_3d(state_->host, native.get(), 0, 0, nullptr,  &native_error),
        native_error);
  }
  void transform(const host_transform_io_3d& io) const {
    if (state_->dimensions != 3) {
      detail::throw_invalid("this CRS pair is two-dimensional; use host_transform_io");
    }
    detail::native_transform_io_3d<host_transform_io_3d> native(io);
    auto native_error = detail::native_error();
    detail::throw_error(
        cugeo_proj_host_transform_3d(state_->host, native.get(), 0, 0, nullptr,  &native_error),
        native_error);
  }
  // Prepare for `context`, taking device memory from `resource`; see
  // cugeo_proj_prepare_cuda.
  [[nodiscard]] prepared_transform prepare(cuda_context_ref context,
                                           const device_resource& resource = {}) const;

 private:
  explicit plan(std::shared_ptr<detail::plan_state> state) noexcept
      : state_(std::move(state)) {}

  std::shared_ptr<detail::plan_state> state_;
};

[[nodiscard]] inline std::string capabilities() {
  return detail::query_string(cugeo_proj_capabilities);
}

[[nodiscard]] inline std::string version() { return cugeo_proj_version(); }

/// True when the library was compiled with the CUDA backend; false for a
/// host-only build, whose CUDA entry points fail with cuda_unavailable.
/// Reads no device, driver or context state.
[[nodiscard]] inline bool built_with_cuda() noexcept {
  return cugeo_proj_built_with_cuda() != 0;
}

class workspace_ref final {
 public:
  explicit workspace_ref(cugeo_proj_workspace* handle) : handle_(handle) {
    if (handle == nullptr) {
      detail::throw_invalid("workspace handle is null");
    }
  }
  [[nodiscard]] cugeo_proj_workspace* native_handle() const noexcept { return handle_; }

 private:
  cugeo_proj_workspace* handle_;
};

class prepared_transform_ref final {
 public:
  explicit prepared_transform_ref(const cugeo_proj_prepared* handle) : handle_(handle) {
    if (handle == nullptr) {
      detail::throw_invalid("prepared transform handle is null");
    }
  }

  [[nodiscard]] const cugeo_proj_prepared* native_handle() const noexcept { return handle_; }
  [[nodiscard]] std::string explain() const {
    return detail::query_string(cugeo_proj_prepared_explain, handle_);
  }
  [[nodiscard]] borrowed_execution enqueue(workspace_ref workspace,
                                           const device_transform_io& io,
                                           cuda_stream_ref stream,
                                           resource_lease lease = {}) const;

 private:
  const cugeo_proj_prepared* handle_;
};

class workspace final {
 public:
  workspace(workspace&&) noexcept = default;
  workspace& operator=(workspace&&) noexcept = default;
  workspace(const workspace&) = delete;
  workspace& operator=(const workspace&) = delete;

  [[nodiscard]] cugeo_proj_workspace* native_handle() const noexcept {
    return state_ ? state_->handle : nullptr;
  }
  [[nodiscard]] workspace_ref ref() const { return workspace_ref(native_handle()); }

 private:
  friend class prepared_transform;
  explicit workspace(std::shared_ptr<detail::workspace_state> state) noexcept
      : state_(std::move(state)) {}

  std::shared_ptr<detail::workspace_state> state_;
};

class execution final {
 public:
  execution(execution&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)),
        route_(std::exchange(other.route_, nullptr)),
        workspace_(std::move(other.workspace_)),
        lease_(std::move(other.lease_)) {}
  execution& operator=(execution&& other) noexcept {
    if (this != &other) {
      release();
      handle_ = std::exchange(other.handle_, nullptr);
      route_ = std::exchange(other.route_, nullptr);
      workspace_ = std::move(other.workspace_);
      lease_ = std::move(other.lease_);
    }
    return *this;
  }
  execution(const execution&) = delete;
  execution& operator=(const execution&) = delete;
  ~execution() { release(); }

  [[nodiscard]] bool query() const {
    require_active();
    int complete = 0;
    auto native_error = detail::native_error();
    detail::throw_error(
        route_ != nullptr
            ? cugeo_proj_route_execution_query(route_, &complete, &native_error)
            : cugeo_proj_execution_query(handle_, &complete, &native_error),
        native_error);
    return complete != 0;
  }

  void wait() {
    require_active();
    auto native_error = detail::native_error();
    const auto result = route_ != nullptr
                            ? cugeo_proj_route_execution_wait(route_, &native_error)
                            : cugeo_proj_execution_wait(handle_, &native_error);
    release();
    detail::throw_error(result, native_error);
  }

  /// The projection execution of a two-dimensional pair, or null.
  [[nodiscard]] cugeo_proj_execution* native_handle() const noexcept { return handle_; }
  /// The route execution of a three-dimensional pair, or null.
  [[nodiscard]] cugeo_proj_route_execution* native_route_handle() const noexcept {
    return route_;
  }

 private:
  friend class prepared_transform;
  execution(cugeo_proj_execution* handle,
            std::shared_ptr<detail::workspace_state> workspace,
            resource_lease lease) noexcept
      : handle_(handle), workspace_(std::move(workspace)), lease_(std::move(lease)) {}
  execution(cugeo_proj_route_execution* route,
            std::shared_ptr<detail::workspace_state> workspace,
            resource_lease lease) noexcept
      : route_(route), workspace_(std::move(workspace)), lease_(std::move(lease)) {}

  void require_active() const {
    if (handle_ == nullptr && route_ == nullptr) {
      detail::throw_invalid("execution is no longer active");
    }
  }
  void release() noexcept {
    cugeo_proj_execution_release(handle_);
    cugeo_proj_route_execution_release(route_);
    handle_ = nullptr;
    route_ = nullptr;
    workspace_.reset();
    lease_ = {};
  }

  cugeo_proj_execution* handle_ = nullptr;
  cugeo_proj_route_execution* route_ = nullptr;
  std::shared_ptr<detail::workspace_state> workspace_;
  resource_lease lease_;
};

class borrowed_execution final {
 public:
  [[nodiscard]] static borrowed_execution adopt(cugeo_proj_execution* handle,
                                                resource_lease lease = {}) {
    if (handle == nullptr) {
      detail::throw_invalid("execution handle is null");
    }
    return borrowed_execution(handle, std::move(lease));
  }

  borrowed_execution(borrowed_execution&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)), lease_(std::move(other.lease_)) {}
  borrowed_execution& operator=(borrowed_execution&& other) noexcept {
    if (this != &other) {
      release();
      handle_ = std::exchange(other.handle_, nullptr);
      lease_ = std::move(other.lease_);
    }
    return *this;
  }
  borrowed_execution(const borrowed_execution&) = delete;
  borrowed_execution& operator=(const borrowed_execution&) = delete;
  ~borrowed_execution() { release(); }

  [[nodiscard]] bool query() const {
    require_active();
    int complete = 0;
    auto native_error = detail::native_error();
    detail::throw_error(cugeo_proj_execution_query(handle_, &complete, &native_error),
                        native_error);
    return complete != 0;
  }
  void wait() {
    require_active();
    auto native_error = detail::native_error();
    const auto result = cugeo_proj_execution_wait(handle_, &native_error);
    cugeo_proj_execution_release(handle_);
    handle_ = nullptr;
    lease_ = {};
    detail::throw_error(result, native_error);
  }
  [[nodiscard]] cugeo_proj_execution* native_handle() const noexcept { return handle_; }

 private:
  friend class prepared_transform_ref;
  borrowed_execution(cugeo_proj_execution* handle, resource_lease lease) noexcept
      : handle_(handle), lease_(std::move(lease)) {}

  void require_active() const {
    if (handle_ == nullptr) {
      detail::throw_invalid("execution is no longer active");
    }
  }
  void release() noexcept {
    cugeo_proj_execution_release(handle_);
    handle_ = nullptr;
    lease_ = {};
  }

  cugeo_proj_execution* handle_ = nullptr;
  resource_lease lease_;
};

class prepared_transform final {
 public:
  prepared_transform() = delete;

  /// The prepared projection plan, or null.
  [[nodiscard]] cugeo_proj_prepared* native_handle() const noexcept { return state_->handle; }
  /// The prepared route, or null.
  [[nodiscard]] cugeo_proj_route_prepared* native_route_handle() const noexcept {
    return state_->route;
  }
  [[nodiscard]] prepared_transform_ref ref() const {
    return prepared_transform_ref(native_handle());
  }
  [[nodiscard]] std::string explain() const {
    if (state_->route != nullptr) {
      return detail::query_string(cugeo_proj_route_explain, state_->route);
    }
    return ref().explain();
  }

  [[nodiscard]] workspace make_workspace(std::size_t maximum_rows = 0) const {
    auto native_error = detail::native_error();
    if (state_->route != nullptr) {
      cugeo_proj_route_workspace* route = nullptr;
      detail::throw_error(cugeo_proj_route_workspace_create(state_->route, maximum_rows, 0, 0, nullptr,
                                                         &route, &native_error),
                          native_error);
      try {
        return workspace(std::make_shared<detail::workspace_state>(route, state_));
      } catch (...) {
        cugeo_proj_route_workspace_release(route);
        throw;
      }
    }
    cugeo_proj_workspace* handle = nullptr;
    detail::throw_error(cugeo_proj_workspace_create_for_count(
                            state_->handle, maximum_rows, 0, 0, nullptr,  &handle, &native_error),
                        native_error);
    try {
      return workspace(std::make_shared<detail::workspace_state>(handle, state_));
    } catch (...) {
      cugeo_proj_workspace_release(handle);
      throw;
    }
  }

  [[nodiscard]] execution enqueue(workspace& workspace_value,
                                  const device_transform_io& io,
                                  cuda_stream_ref stream,
                                  resource_lease lease = {}) const {
    if (!workspace_value.state_) {
      detail::throw_invalid("workspace was moved from");
    }
    if (state_->plan_owner->dimensions == 3) {
      detail::throw_invalid(
          "this CRS pair is three-dimensional; use device_transform_io_3d");
    }
    if (state_->route != nullptr) {
      detail::native_route_io_2d<device_transform_io> native(io);
      return enqueue_route(workspace_value, native.get(), stream, std::move(lease));
    }
    detail::native_transform_io native(io);
    cugeo_proj_execution* handle = nullptr;
    auto native_error = detail::native_error();
    const auto result = cugeo_proj_enqueue(
        state_->handle, workspace_value.state_->handle, native.get(),
        stream.native_handle(), &handle, &native_error);
    if (result != CUGEO_PROJ_SUCCESS && handle != nullptr) {
      cugeo_proj_execution_release(handle);
      handle = nullptr;
    }
    detail::throw_error(result, native_error);
    return execution(handle, workspace_value.state_, std::move(lease));
  }

  [[nodiscard]] execution enqueue(workspace& workspace_value,
                                  const device_transform_io_3d& io,
                                  cuda_stream_ref stream,
                                  resource_lease lease = {}) const {
    if (!workspace_value.state_) {
      detail::throw_invalid("workspace was moved from");
    }
    if (state_->plan_owner->dimensions != 3) {
      detail::throw_invalid(
          "this CRS pair is two-dimensional; use device_transform_io");
    }
    detail::native_transform_io_3d<device_transform_io_3d> native(io);
    return enqueue_route(workspace_value, native.get(), stream, std::move(lease));
  }

 private:
  [[nodiscard]] execution enqueue_route(workspace& workspace_value,
                                        const cugeo_proj_transform_io_3d* io,
                                        cuda_stream_ref stream,
                                        resource_lease lease) const {
    cugeo_proj_route_execution* route = nullptr;
    auto native_error = detail::native_error();
    const auto result =
        cugeo_proj_route_enqueue(state_->route, workspace_value.state_->route, io,
                                 stream.native_handle(), &route, &native_error);
    if (result != CUGEO_PROJ_SUCCESS && route != nullptr) {
      cugeo_proj_route_execution_release(route);
      route = nullptr;
    }
    detail::throw_error(result, native_error);
    return execution(route, workspace_value.state_, std::move(lease));
  }

  friend class plan;
  explicit prepared_transform(std::shared_ptr<detail::prepared_state> state) noexcept
      : state_(std::move(state)) {}

  std::shared_ptr<detail::prepared_state> state_;
};

inline prepared_transform plan::prepare(cuda_context_ref context,
                                        const device_resource& resource) const {
  auto native_error = detail::native_error();
  if (state_->host != nullptr) {
    cugeo_proj_route_prepared* route = nullptr;
    detail::throw_error(
        cugeo_proj_route_prepare_cuda(state_->resolution->handle, state_->axis_order,
                                   context.native_handle(), resource.native_handle(), 0, 0, nullptr,  &route,
                                   &native_error),
        native_error);
    try {
      return prepared_transform(std::make_shared<detail::prepared_state>(route, state_));
    } catch (...) {
      cugeo_proj_route_prepared_release(route);
      throw;
    }
  }
  cugeo_proj_prepared* handle = nullptr;
  detail::throw_error(cugeo_proj_prepare_cuda(state_->handle, context.native_handle(),
                                           resource.native_handle(), 0, 0, nullptr,  &handle, &native_error),
                      native_error);
  try {
    return prepared_transform(
        std::make_shared<detail::prepared_state>(handle, state_));
  } catch (...) {
    cugeo_proj_prepared_release(handle);
    throw;
  }
}

inline borrowed_execution prepared_transform_ref::enqueue(
    workspace_ref workspace, const device_transform_io& io,
    cuda_stream_ref stream, resource_lease lease) const {
  detail::native_transform_io native(io);
  cugeo_proj_execution* handle = nullptr;
  auto native_error = detail::native_error();
  const auto result = cugeo_proj_enqueue(
      handle_, workspace.native_handle(), native.get(), stream.native_handle(),
      &handle, &native_error);
  if (result != CUGEO_PROJ_SUCCESS && handle != nullptr) {
    cugeo_proj_execution_release(handle);
    handle = nullptr;
  }
  detail::throw_error(result, native_error);
  return borrowed_execution(handle, std::move(lease));
}

}  // namespace cugeo::proj

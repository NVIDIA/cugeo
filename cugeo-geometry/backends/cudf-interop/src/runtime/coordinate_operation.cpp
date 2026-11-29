// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/geometry/cudf_interop/runtime/coordinate_operation.hpp>

#include <cugeo/proj/proj.h>
#include <cugeo/proj/resolution.h>

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <cstring>
#include <memory>
#include <string>
#include <utility>

namespace cugeo::geometry::cudf_interop {
namespace {

cugeo_proj_error proj_error() {
  cugeo_proj_error error{};
  error.abi_size = sizeof(error);
  return error;
}

[[noreturn]] void raise(cugeo_proj_error_code code, const cugeo_proj_error& error,
                        std::string_view call) {
  std::string message{call};
  const std::string_view detail{error.message, strnlen(error.message, sizeof(error.message))};
  if (!detail.empty()) {
    message += ": ";
    message += detail;
  }
  throw coordinate_operation_error(static_cast<std::uint32_t>(code), message);
}

void check(cugeo_proj_error_code code, const cugeo_proj_error& error, std::string_view call) {
  if (code != CUGEO_PROJ_SUCCESS) raise(code, error, call);
}

std::string json_string(std::string_view text) {
  std::string quoted{"\""};
  for (const char c : text) {
    const auto byte = static_cast<unsigned char>(c);
    if (c == '"' || c == '\\') {
      quoted += '\\';
      quoted += c;
    } else if (byte < 0x20) {
      static constexpr char kHex[] = "0123456789abcdef";
      quoted += "\\u00";
      quoted += kHex[byte >> 4];
      quoted += kHex[byte & 15];
    } else {
      quoted += c;
    }
  }
  return quoted + '"';
}

// cugeo-proj's device allocations from the caller's resource. Only
// rmm::out_of_memory is exhaustion; any other failure is not.
struct resource_owner {
  rmm::device_async_resource_ref resource;
};

cugeo_proj_error_code allocate(void* owner, std::size_t bytes, std::size_t alignment,
                               std::uintptr_t stream, void** out) {
  try {
    *out = static_cast<resource_owner*>(owner)->resource.allocate(
        ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream)}, bytes, alignment);
    return CUGEO_PROJ_SUCCESS;
  } catch (const rmm::out_of_memory&) {
    return CUGEO_PROJ_OUT_OF_MEMORY;
  } catch (...) {
    return CUGEO_PROJ_CUDA_ERROR;
  }
}

void deallocate(void* owner, void* pointer, std::size_t bytes, std::size_t alignment,
                std::uintptr_t stream) {
  static_cast<resource_owner*>(owner)->resource.deallocate(
      ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream)}, pointer, bytes, alignment);
}

void release(void* owner) { delete static_cast<resource_owner*>(owner); }

using device_resource_owner =
    std::unique_ptr<cugeo_proj_device_resource, decltype(&cugeo_proj_device_resource_release)>;

// A cugeo-proj device resource over memory; the caller holds one reference.
device_resource_owner device_resource(const coordinate_operation_memory& memory) {
  auto owner = std::make_unique<resource_owner>(resource_owner{memory.resource});
  cugeo_proj_device_resource_options options{};
  options.abi_size = sizeof(options);
  options.owner = owner.get();
  options.allocate = allocate;
  options.deallocate = deallocate;
  options.release = release;
  options.cuda_context = reinterpret_cast<std::uintptr_t>(memory.context);
  options.stream = reinterpret_cast<std::uintptr_t>(memory.stream.get());
  auto error = proj_error();
  cugeo_proj_device_resource* created = nullptr;
  check(cugeo_proj_device_resource_create(&options, 0, 0, nullptr, &created, &error), error,
        "cugeo_proj_device_resource_create");
  static_cast<void>(owner.release());
  return {created, &cugeo_proj_device_resource_release};
}

struct resolution_owner {
  cugeo_proj_resolution* handle = nullptr;
  ~resolution_owner() { cugeo_proj_resolution_release(handle); }
};

struct plan_owner {
  cugeo_proj_plan* handle = nullptr;
  ~plan_owner() { cugeo_proj_plan_release(handle); }
};

}  // namespace

struct coordinate_operation::handles {
  cugeo_proj_prepared* plan = nullptr;
  cugeo_proj_route_prepared* route = nullptr;
  ~handles() {
    cugeo_proj_prepared_release(plan);
    cugeo_proj_route_prepared_release(route);
  }
};

coordinate_operation::coordinate_operation(std::unique_ptr<handles> prepared,
                                           ::cuda::stream_ref stream) noexcept
    : handles_(std::move(prepared)), stream_(stream) {}

coordinate_operation::~coordinate_operation() = default;

void coordinate_operation::transform(const device_xy_rows& input, double* output,
                                     std::uint8_t* status, std::uint8_t* cause,
                                     const std::uint8_t* validity,
                                     ::cuda::stream_ref stream) const {
  if (stream != stream_) {
    throw coordinate_operation_error(
        CUGEO_PROJ_INVALID_ARGUMENT,
        "coordinate operation: transform on a stream other than the operation's memory stream");
  }
  const auto rows = input.rows;
  if (rows == 0) return;
  auto buffer = [](const void* base, std::size_t extent, std::size_t offset,
                   std::size_t stride, std::size_t count) {
    cugeo_proj_buffer view{};
    view.abi_size = sizeof(view);
    view.data = const_cast<void*>(base);
    view.extent_bytes = extent;
    view.offset_bytes = offset;
    view.stride_bytes = stride;
    view.count = count;
    return view;
  };
  const auto x = buffer(input.base, input.extent_bytes, input.x_offset_bytes, input.stride_bytes,
                        rows);
  const auto y = buffer(input.base, input.extent_bytes, input.y_offset_bytes, input.stride_bytes,
                        rows);
  const auto out_x = buffer(output, rows * 16, 0, 16, rows);
  const auto out_y = buffer(output, rows * 16, 8, 16, rows);
  auto bytes = [rows](std::uint8_t* data) {
    cugeo_proj_status_buffer view{};
    view.abi_size = sizeof(view);
    view.data = data;
    view.extent_bytes = rows;
    view.stride_bytes = 1;
    view.count = rows;
    return view;
  };
  auto statuses = bytes(status);
  auto causes = bytes(cause);
  cugeo_proj_bitmap valid{};
  valid.abi_size = sizeof(valid);
  valid.data = const_cast<std::uint8_t*>(validity);
  valid.extent_bytes = (rows + 7) / 8;
  valid.count = rows;
  const auto* input_validity = validity == nullptr ? nullptr : &valid;
  const auto handle = reinterpret_cast<std::uintptr_t>(stream.get());
  auto error = proj_error();
  if (handles_->plan != nullptr) {
    cugeo_proj_workspace* workspace = nullptr;
    check(cugeo_proj_workspace_create_for_count(handles_->plan, rows, 0, 0, nullptr,
                                               &workspace, &error), error,
          "cugeo_proj_workspace_create_for_count");
    struct workspace_owner {
      cugeo_proj_workspace* handle;
      ~workspace_owner() { cugeo_proj_workspace_release(handle); }
    } const owned_workspace{workspace};
    cugeo_proj_transform_io io{};
    io.abi_size = sizeof(io);
    io.x = x;
    io.y = y;
    io.out_x = out_x;
    io.out_y = out_y;
    io.input_validity = input_validity;
    io.status = statuses;
    io.failure_causes = &causes;
    cugeo_proj_execution* execution = nullptr;
    const auto enqueued = cugeo_proj_enqueue(handles_->plan, workspace, &io, handle, &execution,
                                             &error);
    struct execution_owner {
      cugeo_proj_execution* handle;
      ~execution_owner() { cugeo_proj_execution_release(handle); }
    } const owned_execution{execution};
    check(enqueued, error, "cugeo_proj_enqueue");
    check(cugeo_proj_execution_wait(execution, &error), error, "cugeo_proj_execution_wait");
    return;
  }
  cugeo_proj_route_workspace* workspace = nullptr;
  check(cugeo_proj_route_workspace_create(handles_->route, rows, 0, 0, nullptr,
                                          &workspace, &error), error,
        "cugeo_proj_route_workspace_create");
  struct workspace_owner {
    cugeo_proj_route_workspace* handle;
    ~workspace_owner() { cugeo_proj_route_workspace_release(handle); }
  } const owned_workspace{workspace};
  cugeo_proj_transform_io_3d io{};
  io.abi_size = sizeof(io);
  io.x = x;
  io.y = y;
  io.out_x = out_x;
  io.out_y = out_y;
  io.input_validity = input_validity;
  io.status = statuses;
  io.failure_causes = &causes;
  cugeo_proj_route_execution* execution = nullptr;
  const auto enqueued = cugeo_proj_route_enqueue(handles_->route, workspace, &io, handle,
                                                 &execution, &error);
  struct execution_owner {
    cugeo_proj_route_execution* handle;
    ~execution_owner() { cugeo_proj_route_execution_release(handle); }
  } const owned_execution{execution};
  check(enqueued, error, "cugeo_proj_route_enqueue");
  check(cugeo_proj_route_execution_wait(execution, &error), error,
        "cugeo_proj_route_execution_wait");
}

coordinate_operation_abi_error::coordinate_operation_abi_error(std::uint32_t loaded,
                                                               std::uint32_t built)
    : coordinate_operation_error(CUGEO_PROJ_UNSUPPORTED,
                                 "coordinate operation: loaded cugeo-proj ABI " +
                                     std::to_string(loaded) + " is not the built ABI " +
                                     std::to_string(built)),
      loaded_(loaded),
      built_(built) {}

std::shared_ptr<const coordinate_operation> coordinate_operation_cache::get(
    std::string_view source, std::string_view target, const coordinate_operation_memory& memory) {
  if (const auto loaded = cugeo_proj_abi_version(); loaded != CUGEO_PROJ_ABI_VERSION) {
    throw coordinate_operation_abi_error(loaded, CUGEO_PROJ_ABI_VERSION);
  }
  key wanted{std::string{source}, std::string{target}, memory.context};
  std::shared_ptr<std::mutex> gate;
  {
    const std::lock_guard lock{mutex_};
    if (const auto found = operations_.find(wanted); found != operations_.end()) {
      return found->second;
    }
    auto& slot = preparing_[wanted];
    if (!slot) slot = std::make_shared<std::mutex>();
    gate = slot;
  }
  const std::lock_guard preparation{*gate};
  {
    const std::lock_guard lock{mutex_};
    if (const auto found = operations_.find(wanted); found != operations_.end()) {
      return found->second;
    }
  }
  auto operation = prepare(source, target, memory);
  const std::lock_guard lock{mutex_};
  preparing_.erase(wanted);
  return operations_.try_emplace(std::move(wanted), std::move(operation)).first->second;
}

std::shared_ptr<const coordinate_operation> coordinate_operation_cache::prepare(
    std::string_view source, std::string_view target, const coordinate_operation_memory& memory) {
  const auto request =
      "{\"source\":" + json_string(source) + ",\"target\":" + json_string(target) + "}";
  auto error = proj_error();
  resolution_owner resolution;
  check(cugeo_proj_resolution_create(request.c_str(), 0, 0, nullptr,
                                     &resolution.handle, &error), error,
        "cugeo_proj_resolution_create");
  std::uint32_t dimensions = 0;
  check(cugeo_proj_resolution_dimensions(resolution.handle, &dimensions, &error), error,
        "cugeo_proj_resolution_dimensions");
  if (dimensions != 2) {
    throw coordinate_operation_error(
        CUGEO_PROJ_UNSUPPORTED,
        "coordinate operation: CRS pair with three ordinates for two-dimensional rows");
  }
  std::uint32_t executor = 0;
  check(cugeo_proj_resolution_executor(resolution.handle, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY,
                                       0, 0, nullptr, &executor, &error),
        error, "cugeo_proj_resolution_executor");
  const auto handle = reinterpret_cast<std::uintptr_t>(memory.context);
  const auto resource = device_resource(memory);
  auto prepared = std::make_unique<coordinate_operation::handles>();
  if (executor == CUGEO_PROJ_EXECUTOR_PROJECTION_PLAN) {
    plan_owner plan;
    check(cugeo_proj_plan_create_resolution(resolution.handle, 0, 0, nullptr,
                                            &plan.handle, &error), error,
          "cugeo_proj_plan_create_resolution");
    check(cugeo_proj_prepare_cuda(plan.handle, handle, resource.get(), 0, 0, nullptr,
                                  &prepared->plan, &error),
          error, "cugeo_proj_prepare_cuda");
  } else if (executor == CUGEO_PROJ_EXECUTOR_ROUTE) {
    check(cugeo_proj_route_prepare_cuda(resolution.handle, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY,
                                        handle, resource.get(), 0, 0, nullptr,
                                        &prepared->route, &error),
          error, "cugeo_proj_route_prepare_cuda");
  } else {
    throw coordinate_operation_error(CUGEO_PROJ_INTERNAL_ERROR,
                                     "cugeo_proj_resolution_executor: unknown executor");
  }
  return std::shared_ptr<const coordinate_operation>{
      new coordinate_operation(std::move(prepared), memory.stream)};
}

std::size_t coordinate_operation_cache::size() const {
  const std::lock_guard lock{mutex_};
  return operations_.size();
}

void coordinate_operation_cache::clear() noexcept {
  std::map<key, std::shared_ptr<const coordinate_operation>> released;
  {
    const std::lock_guard lock{mutex_};
    released.swap(operations_);
    preparing_.clear();
  }
}

}  // namespace cugeo::geometry::cudf_interop

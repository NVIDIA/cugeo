// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/raster/detail/core.hpp>

namespace cugeo::raster {

enum class residency : std::uint32_t {
  unknown = CUGEO_RASTER_RESIDENCY_UNKNOWN,
  host = CUGEO_RASTER_RESIDENCY_HOST,
  pinned_host = CUGEO_RASTER_RESIDENCY_PINNED_HOST,
  cuda_device = CUGEO_RASTER_RESIDENCY_CUDA_DEVICE,
};

enum class layout : std::uint32_t {
  unknown = CUGEO_RASTER_LAYOUT_UNKNOWN,
  bip = CUGEO_RASTER_LAYOUT_BIP,
  bil = CUGEO_RASTER_LAYOUT_BIL,
  bsq = CUGEO_RASTER_LAYOUT_BSQ,
  strided = CUGEO_RASTER_LAYOUT_STRIDED,
};

enum class memory_resource_kind : std::uint32_t {
  preallocated = CUGEO_RASTER_MEMORY_RESOURCE_PREALLOCATED,
  cuda_async_pool = CUGEO_RASTER_MEMORY_RESOURCE_CUDA_ASYNC_POOL,
  callback = CUGEO_RASTER_MEMORY_RESOURCE_CALLBACK,
};

using memory_resource_info = cugeo_raster_memory_resource_info_v1;
using rmm_resource_info = cugeo_raster_rmm_resource_info_v1;
using memory_admission_info = cugeo_raster_memory_admission_info_v1;
using memory_lease_info = cugeo_raster_memory_lease_info_v1;

struct memory_resource_options {
  /* The declared context/device must remain live through every resource user.
   * Allocation/free use each consumer's operation stream. */
  residency memory_residency = residency::cuda_device;
  std::uintptr_t cuda_context = 0;
  std::int32_t device_ordinal = -1;
  std::size_t guaranteed_alignment_bytes = 256;
  std::size_t hard_capacity_bytes = 0;
  std::size_t record_capacity = 0;

  cugeo_raster_memory_resource_options_v1 native(
      memory_resource_kind kind) const noexcept {
    cugeo_raster_memory_resource_options_v1 result{};
    result.abi_size = sizeof(result);
    result.kind = static_cast<std::uint32_t>(kind);
    result.residency = static_cast<std::uint32_t>(memory_residency);
    result.cuda_context = cuda_context;
    result.device_ordinal = device_ordinal;
    result.guaranteed_alignment_bytes = guaranteed_alignment_bytes;
    result.hard_capacity_bytes = hard_capacity_bytes;
    result.record_capacity = record_capacity;
    return result;
  }
};

class memory_lease {
 public:
  memory_lease(const memory_lease &) = delete;
  memory_lease &operator=(const memory_lease &) = delete;
  memory_lease(memory_lease &&other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}
  memory_lease &operator=(memory_lease &&other) noexcept {
    if (this != &other) {
      reset();
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }
  ~memory_lease() noexcept { reset(); }

  memory_lease_info info() const {
    memory_lease_info result{};
    result.abi_size = sizeof(result);
    auto native_error = detail::error_record();
    detail::check(cugeo_raster_memory_lease_get_info_v1(handle_, &result,
                                                    &native_error),
                  native_error, "query memory lease");
    return result;
  }

  void close() {
    auto native_error = detail::error_record();
    detail::check(cugeo_raster_memory_lease_close_v1(&handle_, &native_error),
                  native_error, "close memory lease");
  }

  cugeo_raster_memory_lease *native_handle() const noexcept { return handle_; }

 private:
  friend class memory_resource;
  friend class memory_admission;
  explicit memory_lease(cugeo_raster_memory_lease *handle) noexcept
      : handle_(handle) {}
  void reset() noexcept {
    if (handle_ != nullptr) {
      cugeo_raster_memory_lease_release(handle_);
      handle_ = nullptr;
    }
  }
  cugeo_raster_memory_lease *handle_ = nullptr;
};

class memory_admission {
 public:
  /// Takes ownership of one independently owned C admission handle.
  explicit memory_admission(cugeo_raster_memory_admission *handle)
      : handle_(detail::require_created(handle, "null memory admission")) {}
  memory_admission(std::size_t capacity_bytes, std::size_t record_capacity) {
    cugeo_raster_memory_admission_options_v1 options{};
    options.abi_size = sizeof(options);
    options.capacity_bytes = detail::to_u64(capacity_bytes);
    options.record_capacity = detail::to_u64(record_capacity);
    auto native_error = detail::error_record();
    detail::check(
        cugeo_raster_memory_admission_create_v1(&options, &handle_, &native_error),
        native_error, "create memory admission");
  }
  memory_admission(const memory_admission &) = delete;
  memory_admission &operator=(const memory_admission &) = delete;
  memory_admission(memory_admission &&other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}
  memory_admission &operator=(memory_admission &&other) noexcept {
    if (this != &other) {
      reset();
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }
  ~memory_admission() noexcept { reset(); }

  std::optional<memory_lease> try_admit(std::size_t bytes,
                                        std::size_t alignment_bytes) const {
    std::uint32_t status = 0;
    cugeo_raster_memory_lease *lease = nullptr;
    auto native_error = detail::error_record();
    detail::check(cugeo_raster_memory_admission_try_v1(
                      handle_, bytes, alignment_bytes, &status, &lease,
                      &native_error),
                  native_error, "try memory admission");
    if (status == CUGEO_RASTER_MEMORY_ADMISSION_WOULD_BLOCK) return std::nullopt;
    if (status != CUGEO_RASTER_MEMORY_ADMISSION_ACQUIRED || lease == nullptr) {
      detail::raise(error_code::internal_error,
                    "memory admission returned an invalid result");
    }
    return memory_lease(lease);
  }

  memory_admission_info info() const {
    memory_admission_info result{};
    result.abi_size = sizeof(result);
    auto native_error = detail::error_record();
    detail::check(cugeo_raster_memory_admission_get_info_v1(handle_, &result,
                                                        &native_error),
                  native_error, "query memory admission");
    return result;
  }

  void close() {
    auto native_error = detail::error_record();
    detail::check(cugeo_raster_memory_admission_close_v1(&handle_, &native_error),
                  native_error, "close memory admission");
  }

  cugeo_raster_memory_admission *native_handle() const noexcept { return handle_; }

 private:
  void reset() noexcept {
    if (handle_ != nullptr) {
      try {
        close();
      } catch (...) {
        std::terminate();
      }
    }
  }
  cugeo_raster_memory_admission *handle_ = nullptr;
};

class memory_resource {
 public:
  static memory_resource cuda_async_pool(
      const memory_resource_options &options) {
    auto native_options =
        options.native(memory_resource_kind::cuda_async_pool);
    cugeo_raster_memory_resource *handle = nullptr;
    auto native_error = detail::error_record();
    detail::check(cugeo_raster_memory_resource_create_cuda_async_pool_v1(
                      &native_options, &handle, &native_error),
                  native_error, "create CUDA async-pool memory resource");
    return memory_resource(handle);
  }

  static memory_resource preallocated(
      const memory_resource_options &options,
      const cugeo_raster_preallocated_memory_v1 &memory) {
    auto native_options = options.native(memory_resource_kind::preallocated);
    cugeo_raster_memory_resource *handle = nullptr;
    auto native_error = detail::error_record();
    detail::check(cugeo_raster_memory_resource_create_preallocated_v1(
                      &native_options, &memory, &handle, &native_error),
                  native_error, "create preallocated memory resource");
    return memory_resource(handle);
  }

  static memory_resource callbacks(
      const memory_resource_options &options,
      const cugeo_raster_memory_callbacks_v1 &callbacks) {
    auto native_options = options.native(memory_resource_kind::callback);
    cugeo_raster_memory_resource *handle = nullptr;
    auto native_error = detail::error_record();
    detail::check(cugeo_raster_memory_resource_create_callbacks_v1(
                      &native_options, &callbacks, &handle, &native_error),
                  native_error, "create callback memory resource");
    return memory_resource(handle);
  }

  static memory_resource rmm(const memory_resource_options &options,
                             std::size_t initial_pool_size_bytes) {
    auto native_options = options.native(memory_resource_kind::callback);
    cugeo_raster_rmm_resource_options_v1 rmm_options{};
    rmm_options.abi_size = sizeof(rmm_options);
    rmm_options.initial_pool_size_bytes =
        detail::to_u64(initial_pool_size_bytes);
    cugeo_raster_memory_resource *handle = nullptr;
    auto native_error = detail::error_record();
    detail::check(cugeo_raster_memory_resource_create_rmm_v1(
                      &native_options, &rmm_options, &handle, &native_error),
                  native_error, "create RMM memory resource");
    return memory_resource(handle);
  }

  memory_resource(const memory_resource &) = delete;
  memory_resource &operator=(const memory_resource &) = delete;
  memory_resource(memory_resource &&other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}
  memory_resource &operator=(memory_resource &&other) noexcept {
    if (this != &other) {
      reset();
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }
  ~memory_resource() noexcept { reset(); }

  memory_resource_info info() const {
    memory_resource_info result{};
    result.abi_size = sizeof(result);
    auto native_error = detail::error_record();
    detail::check(cugeo_raster_memory_resource_get_info_v1(handle_, &result,
                                                       &native_error),
                  native_error, "query memory resource");
    return result;
  }

  rmm_resource_info rmm_info() const {
    rmm_resource_info result{};
    result.abi_size = sizeof(result);
    auto native_error = detail::error_record();
    detail::check(cugeo_raster_memory_resource_get_rmm_info_v1(
                      handle_, &result, &native_error),
                  native_error, "query RMM memory resource");
    return result;
  }

  void close() {
    auto native_error = detail::error_record();
    detail::check(cugeo_raster_memory_resource_close_v1(&handle_, &native_error),
                  native_error, "close memory resource");
  }

  cugeo_raster_memory_resource *native_handle() const noexcept { return handle_; }

 private:
  explicit memory_resource(cugeo_raster_memory_resource *handle) noexcept
      : handle_(handle) {}
  void reset() noexcept {
    if (handle_ != nullptr) {
      cugeo_raster_memory_resource_release(handle_);
      handle_ = nullptr;
    }
  }
  cugeo_raster_memory_resource *handle_ = nullptr;
};

namespace memory {

class prepared_layout_copy final
    : public detail::infallible_owner<cugeo_raster_prepared_layout_copy_host,
                                      cugeo_raster_prepared_layout_copy_host_release_v1> {
 public:
  using owner = detail::infallible_owner<
      cugeo_raster_prepared_layout_copy_host,
      cugeo_raster_prepared_layout_copy_host_release_v1>;

  prepared_layout_copy() noexcept = default;
  prepared_layout_copy(prepared_layout_copy &&) noexcept = default;
  prepared_layout_copy &operator=(prepared_layout_copy &&) noexcept = default;

  static prepared_layout_copy create(
      const cugeo_raster_layout_copy_io_v1 &io,
      const cugeo_raster_prepared_layout_copy_options_v1 &options,
      cugeo_raster_prepared_layout_copy_memory_v1 *memory = nullptr) {
    cugeo_raster_prepared_layout_copy_memory_v1 local_memory{};
    if (memory == nullptr) {
      local_memory.abi_size = sizeof(local_memory);
      memory = &local_memory;
    }
    cugeo_raster_prepared_layout_copy_host *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_prepared_layout_copy_host_create_v1(
                      &io, &options, &raw, memory, &native_error),
                  native_error, "creating prepared host layout copy failed");
    return prepared_layout_copy(detail::require_created(
        raw, "cugeo-raster returned a null prepared host layout copy"));
  }

  cugeo_raster_prepared_layout_copy_receipt_v1 execute(
      const cugeo_raster_layout_copy_io_v1 &io) const {
    cugeo_raster_prepared_layout_copy_receipt_v1 receipt{};
    receipt.abi_size = sizeof(receipt);
    receipt.copy.abi_size = sizeof(receipt.copy);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_prepared_layout_copy_host_execute_v1(
                      require_open("prepared host layout copy is closed"), &io,
                      &receipt, &native_error),
                  native_error, "executing prepared host layout copy failed");
    return receipt;
  }

 private:
  explicit prepared_layout_copy(cugeo_raster_prepared_layout_copy_host *handle)
      noexcept
      : owner(handle) {}
};

}  // namespace memory

}  // namespace cugeo::raster

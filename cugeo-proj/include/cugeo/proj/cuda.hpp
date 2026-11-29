// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/error.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <utility>

namespace cugeo::proj {

class cuda_context_ref final {
 public:
  explicit cuda_context_ref(std::uintptr_t value) : value_(value) {
    if (value == 0) {
      detail::throw_invalid("an explicit CUDA context is required");
    }
  }
  [[nodiscard]] std::uintptr_t native_handle() const noexcept { return value_; }

 private:
  std::uintptr_t value_;
};

class cuda_stream_ref final {
 public:
  explicit cuda_stream_ref(std::uintptr_t value) noexcept : value_(value) {}
  [[nodiscard]] std::uintptr_t native_handle() const noexcept { return value_; }

 private:
  std::uintptr_t value_;
};

namespace detail {

template <typename Allocator>
struct device_resource_callbacks {
  static cugeo_proj_error_code allocate(void* owner, std::size_t bytes,
                                        std::size_t alignment, std::uintptr_t stream,
                                        void** out) noexcept {
    try {
      *out = (*static_cast<std::shared_ptr<Allocator>*>(owner))
                 ->allocate(bytes, alignment, stream);
      return CUGEO_PROJ_SUCCESS;
    } catch (const std::bad_alloc&) {
      return CUGEO_PROJ_OUT_OF_MEMORY;
    } catch (...) {
      return CUGEO_PROJ_CUDA_ERROR;
    }
  }
  static void deallocate(void* owner, void* pointer, std::size_t bytes,
                         std::size_t alignment, std::uintptr_t stream) noexcept {
    (*static_cast<std::shared_ptr<Allocator>*>(owner))
        ->deallocate(pointer, bytes, alignment, stream);
  }
  static void release(void* owner) noexcept {
    delete static_cast<std::shared_ptr<Allocator>*>(owner);
  }
};

}  // namespace detail

// Device memory that CUDA preparation and workspaces allocate from; see
// cugeo_proj_device_resource_options for the callback contract. A
// default-constructed resource is the built-in cudaMalloc allocator. Copies
// share one reference; prepared objects retain the native resource, so it may
// be destroyed before them.
class device_resource final {
 public:
  device_resource() noexcept = default;

  // Validate and copy `options`. When native creation fails, throws
  // cugeo::proj::error (invalid_argument for a malformed record); no callback
  // runs and the caller still owns options.owner. When the wrapper cannot
  // allocate its shared state after creation, throws std::bad_alloc after
  // dropping the native resource, which already owns the release obligation:
  // options.release, when set, runs once with options.owner.
  explicit device_resource(const cugeo_proj_device_resource_options& options) {
    cugeo_proj_device_resource* handle = nullptr;
    auto native_error = detail::native_error();
    detail::throw_error(cugeo_proj_device_resource_create(&options, 0, 0, nullptr,  &handle, &native_error),
                        native_error);
    adopt(handle);
  }

  // Allocate from `allocator`, which provides
  //   void* allocate(std::size_t bytes, std::size_t alignment, std::uintptr_t stream)
  // throwing std::bad_alloc on exhaustion (out_of_memory; any other exception
  // is cuda_error), and
  //   void deallocate(void*, std::size_t bytes, std::size_t alignment,
  //                   std::uintptr_t stream) noexcept.
  // The resource keeps `allocator` alive until its last user is released. A
  // constructor that throws keeps no reference to `allocator`.
  template <typename Allocator>
  device_resource(std::shared_ptr<Allocator> allocator, cuda_context_ref context,
                  cuda_stream_ref stream) {
    static_assert(noexcept(std::declval<Allocator&>().deallocate(
                      std::declval<void*>(), std::size_t{}, std::size_t{},
                      std::uintptr_t{})),
                  "a device resource deallocate must be noexcept");
    if (!allocator) {
      detail::throw_invalid("a device resource requires an allocator");
    }
    using callbacks = detail::device_resource_callbacks<Allocator>;
    auto owner = std::make_unique<std::shared_ptr<Allocator>>(std::move(allocator));
    cugeo_proj_device_resource_options options{};
    options.abi_size = sizeof(options);
    options.owner = owner.get();
    options.allocate = &callbacks::allocate;
    options.deallocate = &callbacks::deallocate;
    options.release = &callbacks::release;
    options.cuda_context = context.native_handle();
    options.stream = stream.native_handle();
    cugeo_proj_device_resource* handle = nullptr;
    auto native_error = detail::native_error();
    const auto result = cugeo_proj_device_resource_create(&options, 0, 0, nullptr,  &handle, &native_error);
    if (result == CUGEO_PROJ_SUCCESS) {
      owner.release();
    }
    detail::throw_error(result, native_error);
    adopt(handle);
  }

  // NULL for the built-in allocator.
  [[nodiscard]] cugeo_proj_device_resource* native_handle() const noexcept {
    return handle_.get();
  }

 private:
  // shared_ptr::reset releases the handle itself when it throws.
  void adopt(cugeo_proj_device_resource* handle) {
    handle_.reset(handle, cugeo_proj_device_resource_release);
  }

  std::shared_ptr<cugeo_proj_device_resource> handle_;
};

class resource_lease final {
 public:
  resource_lease() noexcept = default;

  template <typename T>
  resource_lease& retain(std::shared_ptr<T> owner) {
    if (!owner) {
      detail::throw_invalid("a resource lease cannot retain a null owner");
    }
    if (size_ == owners_.size()) {
      detail::throw_invalid("a resource lease supports at most four owners");
    }
    owners_[size_++] = std::move(owner);
    return *this;
  }

  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  std::array<std::shared_ptr<const void>, 4> owners_{};
  std::size_t size_ = 0;
};

}  // namespace cugeo::proj

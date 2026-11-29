// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/raster/raster.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace cugeo::raster {

static_assert(CUGEO_RASTER_ABI_VERSION == 8u,
              "the cugeo-raster C++20 facade requires cugeo-raster ABI 8");

enum class error_code : std::uint32_t {
  success = CUGEO_RASTER_SUCCESS,
  invalid_argument = CUGEO_RASTER_INVALID_ARGUMENT,
  unsupported = CUGEO_RASTER_UNSUPPORTED,
  buffer_error = CUGEO_RASTER_BUFFER_ERROR,
  resource_limit = CUGEO_RASTER_RESOURCE_LIMIT,
  io_error = CUGEO_RASTER_IO_ERROR,
  cuda_unavailable = CUGEO_RASTER_CUDA_UNAVAILABLE,
  cuda_error = CUGEO_RASTER_CUDA_ERROR,
  would_block = CUGEO_RASTER_WOULD_BLOCK,
  internal_error = CUGEO_RASTER_INTERNAL_ERROR,
};

namespace detail {

class error_category final : public std::error_category {
 public:
  const char *name() const noexcept override { return "cugeo-raster"; }

  std::string message(int value) const override {
    switch (static_cast<error_code>(static_cast<std::uint32_t>(value))) {
      case error_code::success:
        return "success";
      case error_code::invalid_argument:
        return "invalid argument";
      case error_code::unsupported:
        return "unsupported operation";
      case error_code::resource_limit:
        return "resource limit";
      case error_code::buffer_error:
        return "buffer error";
      case error_code::io_error:
        return "I/O error";
      case error_code::cuda_unavailable:
        return "CUDA unavailable";
      case error_code::cuda_error:
        return "CUDA error";
      case error_code::would_block:
        return "execution capacity busy";
      case error_code::internal_error:
        return "internal error";
    }
    return "unknown cugeo-raster error";
  }
};

}  // namespace detail

inline const std::error_category &error_category() noexcept {
  static const detail::error_category category;
  return category;
}

inline std::error_code make_error_code(error_code code) noexcept {
  return {static_cast<int>(static_cast<std::uint32_t>(code)), error_category()};
}

class error : public std::runtime_error {
 public:
  error(error_code code, std::string message)
      : std::runtime_error(std::move(message)), code_(code) {}

  error_code code() const noexcept { return code_; }
  std::error_code system_code() const noexcept { return make_error_code(code_); }

 private:
  error_code code_;
};

class cuda_context_ref final {
 public:
  explicit cuda_context_ref(std::uintptr_t value) : value_(value) {
    if (value == 0) {
      throw error(error_code::invalid_argument,
                  "an explicit CUDA context is required");
    }
  }

  [[nodiscard]] std::uintptr_t native_handle() const noexcept { return value_; }

 private:
  std::uintptr_t value_;
};

class cuda_stream_ref final {
 public:
  explicit constexpr cuda_stream_ref(std::uintptr_t value) noexcept : value_(value) {}

  [[nodiscard]] std::uintptr_t native_handle() const noexcept { return value_; }

 private:
  std::uintptr_t value_;
};

class resource_lease final {
 public:
  resource_lease() noexcept = default;

  template <typename T>
  resource_lease &retain(std::shared_ptr<T> owner) {
    if (!owner) {
      throw error(error_code::invalid_argument,
                  "a resource lease cannot retain a null owner");
    }
    if (size_ == owners_.size()) {
      throw error(error_code::invalid_argument,
                  "a resource lease supports at most eight owners");
    }
    owners_[size_++] = std::move(owner);
    return *this;
  }

  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  std::array<std::shared_ptr<const void>, 8> owners_{};
  std::size_t size_ = 0;
};

namespace detail {

inline std::string error_message(const cugeo_raster_error &value,
                                 const char *fallback) {
  std::size_t length = 0;
  while (length < CUGEO_RASTER_ERROR_MESSAGE_CAPACITY &&
         value.message[length] != '\0') {
    ++length;
  }
  if (length != 0) {
    return std::string(value.message, length);
  }
  return fallback;
}

[[noreturn]] inline void raise(error_code code, const char *message) {
  throw error(code, message);
}

inline void check(cugeo_raster_error_code result, const cugeo_raster_error &native,
                  const char *operation) {
  if (result != CUGEO_RASTER_SUCCESS) {
    throw error(static_cast<error_code>(static_cast<std::uint32_t>(result)),
                error_message(native, operation));
  }
}

inline void require_abi() {
  if (cugeo_raster_abi_version() != CUGEO_RASTER_ABI_VERSION) {
    raise(error_code::unsupported, "incompatible cugeo-raster native ABI");
  }
}

inline cugeo_raster_error error_record() noexcept {
  cugeo_raster_error result{};
  result.abi_size = sizeof(result);
  return result;
}

inline std::size_t checked_add(std::size_t left, std::size_t right,
                               const char *what) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    raise(error_code::resource_limit, what);
  }
  return left + right;
}

inline std::size_t checked_mul(std::size_t left, std::size_t right,
                               const char *what) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    raise(error_code::resource_limit, what);
  }
  return left * right;
}

inline std::uint64_t to_u64(std::size_t value) noexcept {
  static_assert(sizeof(std::size_t) == sizeof(std::uint64_t),
                "cugeo-raster ABI v1 is LP64");
  return static_cast<std::uint64_t>(value);
}

template <typename T>
struct sample_traits;

#define CUGEO_RASTER_CPP_SAMPLE_TRAIT(cpp_type, native_value)                       \
  template <>                                                                   \
  struct sample_traits<cpp_type> {                                              \
    static constexpr std::uint32_t native = native_value;                       \
  }

CUGEO_RASTER_CPP_SAMPLE_TRAIT(std::uint8_t, CUGEO_RASTER_SAMPLE_UINT8);
CUGEO_RASTER_CPP_SAMPLE_TRAIT(std::uint16_t, CUGEO_RASTER_SAMPLE_UINT16);
CUGEO_RASTER_CPP_SAMPLE_TRAIT(std::int16_t, CUGEO_RASTER_SAMPLE_INT16);
CUGEO_RASTER_CPP_SAMPLE_TRAIT(std::int32_t, CUGEO_RASTER_SAMPLE_INT32);
CUGEO_RASTER_CPP_SAMPLE_TRAIT(float, CUGEO_RASTER_SAMPLE_FLOAT32);
CUGEO_RASTER_CPP_SAMPLE_TRAIT(double, CUGEO_RASTER_SAMPLE_FLOAT64);
#undef CUGEO_RASTER_CPP_SAMPLE_TRAIT

template <typename T>
constexpr std::uint32_t native_sample_type() noexcept {
  return sample_traits<typename std::remove_cv<T>::type>::native;
}

template <typename T>
struct warp_traits;

#define CUGEO_RASTER_CPP_WARP_TRAIT(cpp_type, native_value)                         \
  template <>                                                                   \
  struct warp_traits<cpp_type> {                                                \
    static constexpr std::uint32_t dtype = native_value;                        \
  }

CUGEO_RASTER_CPP_WARP_TRAIT(std::uint8_t, CUGEO_RASTER_UINT8);
CUGEO_RASTER_CPP_WARP_TRAIT(std::uint16_t, CUGEO_RASTER_UINT16);
CUGEO_RASTER_CPP_WARP_TRAIT(float, CUGEO_RASTER_FLOAT32);
#undef CUGEO_RASTER_CPP_WARP_TRAIT

template <typename T>
constexpr std::uint32_t warp_dtype() noexcept {
  return warp_traits<typename std::remove_cv<T>::type>::dtype;
}

template <typename T, void(CUGEO_RASTER_CALL *Release)(T *)>
struct handle_deleter {
  void operator()(T *value) const noexcept { Release(value); }
};

template <typename T, void(CUGEO_RASTER_CALL *Release)(T *)>
using unique_handle = std::unique_ptr<T, handle_deleter<T, Release>>;

template <typename Native, auto Release>
class infallible_owner {
 public:
  infallible_owner() noexcept = default;
  infallible_owner(infallible_owner &&other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}
  infallible_owner &operator=(infallible_owner &&other) noexcept {
    if (this != &other) {
      close();
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }
  infallible_owner(const infallible_owner &) = delete;
  infallible_owner &operator=(const infallible_owner &) = delete;
  ~infallible_owner() noexcept { close(); }

  void close() noexcept {
    if (handle_ != nullptr) {
      Release(std::exchange(handle_, nullptr));
    }
  }
  bool is_open() const noexcept { return handle_ != nullptr; }
  Native *native_handle() noexcept { return handle_; }
  const Native *native_handle() const noexcept { return handle_; }

 protected:
  explicit infallible_owner(Native *handle) noexcept : handle_(handle) {}

  Native *require_open(const char *message) const {
    if (handle_ == nullptr) {
      raise(error_code::invalid_argument, message);
    }
    return handle_;
  }

 private:
  Native *handle_ = nullptr;
};

/* A void C release is already the ABI's last-resort drain. The explicit C++
 * close first uses the fallible wait boundary, so failure retains ownership.
 * Destruction cannot report an error: it waits, terminates if completion
 * cannot be proven, and only then calls the native release. */
template <typename Native, auto Query, auto Wait, auto Release,
          typename Complete = int>
class draining_async_owner {
 public:
  draining_async_owner() noexcept = default;
  draining_async_owner(draining_async_owner &&other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)),
        lease_(std::move(other.lease_)) {}
  draining_async_owner &operator=(draining_async_owner &&other) noexcept {
    if (this != &other) {
      cleanup_last_resort();
      handle_ = std::exchange(other.handle_, nullptr);
      lease_ = std::move(other.lease_);
    }
    return *this;
  }
  draining_async_owner(const draining_async_owner &) = delete;
  draining_async_owner &operator=(const draining_async_owner &) = delete;
  ~draining_async_owner() noexcept { cleanup_last_resort(); }

  bool query() {
    Complete complete = 0;
    cugeo_raster_error native_error = error_record();
    check(Query(require_open("asynchronous handle is closed"), &complete,
                &native_error),
          native_error, "querying asynchronous work failed");
    return complete != 0;
  }

  void wait() {
    cugeo_raster_error native_error = error_record();
    check(Wait(require_open("asynchronous handle is closed"), &native_error),
          native_error, "waiting for asynchronous work failed");
  }

  void close() {
    if (handle_ == nullptr) {
      return;
    }
    wait();
    Release(std::exchange(handle_, nullptr));
    lease_ = {};
  }

  bool is_open() const noexcept { return handle_ != nullptr; }
  Native *native_handle() noexcept { return handle_; }
  const Native *native_handle() const noexcept { return handle_; }

 protected:
  explicit draining_async_owner(Native *handle,
                                resource_lease lease = {}) noexcept
      : handle_(handle), lease_(std::move(lease)) {}

  Native *require_open(const char *message) const {
    if (handle_ == nullptr) {
      raise(error_code::invalid_argument, message);
    }
    return handle_;
  }

 private:
  void cleanup_last_resort() noexcept {
    if (handle_ == nullptr) {
      return;
    }
    cugeo_raster_error native_error = error_record();
    if (Wait(handle_, &native_error) != CUGEO_RASTER_SUCCESS) {
      std::terminate();
    }
    Release(std::exchange(handle_, nullptr));
    lease_ = {};
  }

  Native *handle_ = nullptr;
  resource_lease lease_{};
};

/* Fallible release is itself the C ABI's drain boundary and consumes the
 * handle only on success. Explicit close maps directly to that operation, so
 * it does not materialize optional results and retains the handle for retry.
 * Once C++ destruction starts there is no owner to return it to, so a failed
 * drain is fail-closed via terminate. */
template <typename Native, auto Query, auto Wait, auto Release,
          typename Complete = int>
class retryable_async_owner {
 public:
  retryable_async_owner() noexcept = default;
  retryable_async_owner(retryable_async_owner &&other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)),
        lease_(std::move(other.lease_)) {}
  retryable_async_owner &operator=(retryable_async_owner &&other) noexcept {
    if (this != &other) {
      cleanup_last_resort();
      handle_ = std::exchange(other.handle_, nullptr);
      lease_ = std::move(other.lease_);
    }
    return *this;
  }
  retryable_async_owner(const retryable_async_owner &) = delete;
  retryable_async_owner &operator=(const retryable_async_owner &) = delete;
  ~retryable_async_owner() noexcept { cleanup_last_resort(); }

  bool query() {
    Complete complete = 0;
    cugeo_raster_error native_error = error_record();
    check(Query(require_open("asynchronous handle is closed"), &complete,
                &native_error),
          native_error, "querying asynchronous work failed");
    return complete != 0;
  }

  void wait() {
    cugeo_raster_error native_error = error_record();
    check(Wait(require_open("asynchronous handle is closed"), &native_error),
          native_error, "waiting for asynchronous work failed");
  }

  void close() {
    if (handle_ == nullptr) {
      return;
    }
    cugeo_raster_error native_error = error_record();
    const cugeo_raster_error_code code = Release(handle_, &native_error);
    if (code == CUGEO_RASTER_SUCCESS) {
      handle_ = nullptr;
      lease_ = {};
    }
    check(code, native_error, "closing asynchronous work failed");
  }

  bool is_open() const noexcept { return handle_ != nullptr; }
  Native *native_handle() noexcept { return handle_; }
  const Native *native_handle() const noexcept { return handle_; }

 protected:
  explicit retryable_async_owner(Native *handle,
                                resource_lease lease = {}) noexcept
      : handle_(handle), lease_(std::move(lease)) {}

  Native *require_open(const char *message) const {
    if (handle_ == nullptr) {
      raise(error_code::invalid_argument, message);
    }
    return handle_;
  }

 private:
  void cleanup_last_resort() noexcept {
    if (handle_ == nullptr) {
      return;
    }
    cugeo_raster_error native_error = error_record();
    if (Release(handle_, &native_error) != CUGEO_RASTER_SUCCESS) {
      std::terminate();
    }
    handle_ = nullptr;
    lease_ = {};
  }

  Native *handle_ = nullptr;
  resource_lease lease_{};
};

template <typename Native, auto Release>
class retryable_owner {
 public:
  retryable_owner() noexcept = default;
  retryable_owner(retryable_owner &&other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}
  retryable_owner &operator=(retryable_owner &&other) noexcept {
    if (this != &other) {
      cleanup_last_resort();
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }
  retryable_owner(const retryable_owner &) = delete;
  retryable_owner &operator=(const retryable_owner &) = delete;
  ~retryable_owner() noexcept { cleanup_last_resort(); }

  void close() {
    if (handle_ == nullptr) {
      return;
    }
    cugeo_raster_error native_error = error_record();
    const cugeo_raster_error_code code = Release(handle_, &native_error);
    if (code == CUGEO_RASTER_SUCCESS) {
      handle_ = nullptr;
    }
    check(code, native_error, "closing native session failed");
  }

  bool is_open() const noexcept { return handle_ != nullptr; }
  Native *native_handle() noexcept { return handle_; }
  const Native *native_handle() const noexcept { return handle_; }

 protected:
  explicit retryable_owner(Native *handle) noexcept : handle_(handle) {}

  Native *require_open(const char *message) const {
    if (handle_ == nullptr) {
      raise(error_code::invalid_argument, message);
    }
    return handle_;
  }

 private:
  void cleanup_last_resort() noexcept {
    if (handle_ == nullptr) {
      return;
    }
    cugeo_raster_error native_error = error_record();
    if (Release(handle_, &native_error) != CUGEO_RASTER_SUCCESS) {
      std::terminate();
    }
    handle_ = nullptr;
  }

  Native *handle_ = nullptr;
};

template <typename Native, auto Destroy>
class retryable_destroy_owner {
 public:
  retryable_destroy_owner() noexcept = default;
  retryable_destroy_owner(retryable_destroy_owner &&other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)),
        lease_(std::move(other.lease_)) {}
  retryable_destroy_owner &operator=(retryable_destroy_owner &&other) noexcept {
    if (this != &other) {
      cleanup_last_resort();
      handle_ = std::exchange(other.handle_, nullptr);
      lease_ = std::move(other.lease_);
    }
    return *this;
  }
  retryable_destroy_owner(const retryable_destroy_owner &) = delete;
  retryable_destroy_owner &operator=(const retryable_destroy_owner &) = delete;
  ~retryable_destroy_owner() noexcept { cleanup_last_resort(); }

  void close() {
    if (handle_ == nullptr) {
      return;
    }
    cugeo_raster_error native_error = error_record();
    const cugeo_raster_error_code code = Destroy(&handle_, &native_error);
    if (code == CUGEO_RASTER_SUCCESS) {
      lease_ = {};
    }
    check(code, native_error, "destroying native handle failed");
  }

  bool is_open() const noexcept { return handle_ != nullptr; }
  Native *native_handle() noexcept { return handle_; }
  const Native *native_handle() const noexcept { return handle_; }

 protected:
  explicit retryable_destroy_owner(Native *handle,
                                   resource_lease lease = {}) noexcept
      : handle_(handle), lease_(std::move(lease)) {}

  Native *require_open(const char *message) const {
    if (handle_ == nullptr) {
      raise(error_code::invalid_argument, message);
    }
    return handle_;
  }

 private:
  void cleanup_last_resort() noexcept {
    if (handle_ == nullptr) {
      return;
    }
    cugeo_raster_error native_error = error_record();
    if (Destroy(&handle_, &native_error) != CUGEO_RASTER_SUCCESS) {
      std::terminate();
    }
    lease_ = {};
  }

  Native *handle_ = nullptr;
  resource_lease lease_{};
};

template <typename Native, auto Query, auto Wait, auto Destroy,
          typename Complete = int>
class retryable_destroy_async_owner
    : public retryable_destroy_owner<Native, Destroy> {
 public:
  using owner = retryable_destroy_owner<Native, Destroy>;
  retryable_destroy_async_owner() noexcept = default;
  retryable_destroy_async_owner(retryable_destroy_async_owner &&) noexcept =
      default;
  retryable_destroy_async_owner &operator=(
      retryable_destroy_async_owner &&) noexcept = default;

  bool query() {
    Complete complete = 0;
    cugeo_raster_error native_error = error_record();
    check(Query(owner::require_open("asynchronous handle is closed"), &complete,
                &native_error),
          native_error, "querying asynchronous work failed");
    return complete != 0;
  }

  void wait() {
    cugeo_raster_error native_error = error_record();
    check(Wait(owner::require_open("asynchronous handle is closed"),
               &native_error),
          native_error, "waiting for asynchronous work failed");
  }

 protected:
  explicit retryable_destroy_async_owner(Native *handle,
                                         resource_lease lease = {}) noexcept
      : owner(handle, std::move(lease)) {}
};

template <typename Native>
Native *require_created(Native *handle, const char *message) {
  if (handle == nullptr) {
    raise(error_code::internal_error, message);
  }
  return handle;
}

template <typename Function>
std::optional<std::string> copy_native_optional_string(Function &&function, const char *operation) {
  std::size_t required = 0;
  cugeo_raster_error native_error = error_record();
  check(function(nullptr, 0, &required, &native_error), native_error,
        operation);
  if (required == 0) {
    return {};
  }
  std::vector<char> buffer(required);
  native_error = error_record();
  check(function(buffer.data(), buffer.size(), &required, &native_error),
        native_error, operation);
  if (required == 0 || required > buffer.size() ||
      buffer[required - 1] != '\0') {
    raise(error_code::internal_error,
          "cugeo-raster returned an invalid string extent");
  }
  return std::string(buffer.data(), required - 1);
}

template <typename Function>
std::string copy_native_string(Function &&function, const char *operation) {
  return copy_native_optional_string(std::forward<Function>(function), operation).value_or("");
}

}  // namespace detail

}  // namespace cugeo::raster

namespace std {
template <>
struct is_error_code_enum<cugeo::raster::error_code> : true_type {};
}  // namespace std

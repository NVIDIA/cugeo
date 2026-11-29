// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"
#include "staging_call.hpp"

#include <algorithm>
#include <array>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <string_view>
#include <utility>

// 1 in the native runtime (CMakeLists.txt sets it on cugeo_geometry_cudf_runtime):
// boundary() classifies the CUDA errors libcudf, Thrust and CCCL raise. The
// descriptor-validation runtime, the record core, api_common and the CPU
// admission sources call nothing that raises one.
#ifndef CUGEO_GEOMETRY_CUDF_BOUNDARY_CUDA_ERRORS
#define CUGEO_GEOMETRY_CUDF_BOUNDARY_CUDA_ERRORS 0
#endif
#if CUGEO_GEOMETRY_CUDF_BOUNDARY_CUDA_ERRORS
#include "cuda_exhaustion.hpp"
#endif

namespace cugeo::geometry::cudf::detail {

class StatusError final : public std::exception {
 public:
  StatusError(cugeo_geometry_cudf_status status, char const* message,
              cugeo_geometry_cudf_diagnostic_reason reason = CUGEO_GEOMETRY_CUDF_REASON_NONE) noexcept
      : status_(status), reason_(reason) {
    assign(message);
  }
  StatusError(cugeo_geometry_cudf_status status, std::string_view message,
              cugeo_geometry_cudf_diagnostic_reason reason = CUGEO_GEOMETRY_CUDF_REASON_NONE) noexcept
      : status_(status), reason_(reason) {
    assign(message);
  }
  cugeo_geometry_cudf_status status() const noexcept { return status_; }
  cugeo_geometry_cudf_diagnostic_reason reason() const noexcept { return reason_; }
  char const* what() const noexcept override { return message_.data(); }
  // A decode marks its failure on a malformed record its row statuses name.
  // Only the row-error classifier inside a LIMIT's scope reads the mark
  // (stage_plan/stage_row_errors.hpp); no diagnostic carries it.
  void mark_row_rejection() noexcept { row_rejection_ = true; }
  bool row_rejection() const noexcept { return row_rejection_; }

 private:
  void assign(char const* message) noexcept {
    if (message == nullptr) return;
    std::size_t count{};
    while (count + 1 < message_.size() && message[count] != '\0') ++count;
    if (count != 0) std::memcpy(message_.data(), message, count);
  }

  void assign(std::string_view message) noexcept {
    auto const count = std::min(message.size(), message_.size() - 1);
    if (count != 0) std::memcpy(message_.data(), message.data(), count);
  }

  cugeo_geometry_cudf_status status_;
  cugeo_geometry_cudf_diagnostic_reason reason_;
  bool row_rejection_{};
  std::array<char, CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES> message_{};
};

inline bool identity_nonzero(cugeo_geometry_cudf_identity value) noexcept
{
  return value.hi != 0 || value.lo != 0;
}

inline bool reserved_zero(std::uint64_t const* values, std::size_t count) noexcept {
  for (std::size_t i = 0; i < count; ++i) {
    if (values[i] != 0) return false;
  }
  return true;
}

template <class T>
inline void require_header(T const& value, char const* subject) {
  if (value.struct_size != sizeof(T)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, subject);
  }
}

template <class T>
inline void require_output_header(T const& value, char const* subject) {
  if (value.struct_size != sizeof(T)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, subject);
  }
}

inline bool prepare_diagnostic(cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  if (diagnostic == nullptr) return true;
  if (diagnostic->struct_size != sizeof(cugeo_geometry_cudf_diagnostic)) {
    return false;
  }
  diagnostic->status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  diagnostic->reason = CUGEO_GEOMETRY_CUDF_REASON_NONE;
  std::memset(diagnostic->message, 0, sizeof(diagnostic->message));
  std::fill(std::begin(diagnostic->reserved), std::end(diagnostic->reserved), 0);
  return true;
}

inline cugeo_geometry_cudf_status finish(cugeo_geometry_cudf_diagnostic* diagnostic, cugeo_geometry_cudf_status status,
                           std::string_view message = {},
                           cugeo_geometry_cudf_diagnostic_reason reason = CUGEO_GEOMETRY_CUDF_REASON_NONE) noexcept {
  if (diagnostic != nullptr) {
    diagnostic->status = status;
    diagnostic->reason = reason;
    std::size_t count{};
    if (!message.empty()) {
      count = std::min(message.size(), sizeof(diagnostic->message) - 1);
      std::memcpy(diagnostic->message, message.data(), count);
    }
    diagnostic->message[count] = '\0';
  }
  return status;
}

// Host staging memory no source could supply: a pinned staging allocation
// the pageable fallback could not serve either (or may not serve on this
// platform), or a context's host_allocator refusing or returning memory that
// is not page-locked. Reported as CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED with what() as
// the message. Not an rmm::out_of_memory: spilling device memory frees no
// host memory.
class HostAllocationFailed final : public std::bad_alloc {
 public:
  explicit HostAllocationFailed(std::string_view reason) noexcept {
    auto const count = std::min(reason.size(), reason_.size() - 1);
    if (count != 0) std::memcpy(reason_.data(), reason.data(), count);
  }
  [[nodiscard]] char const* what() const noexcept override { return reason_.data(); }

 private:
  std::array<char, CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES> reason_{};
};

// A HostAllocationFailed with a printf-formatted reason, formatted into the
// exception's own array: formatting must not allocate, or a heap failure while reporting
// host exhaustion would replace it with a std::bad_alloc of its own.
[[gnu::format(printf, 1, 2)]] inline HostAllocationFailed host_allocation_failure(
    char const* format, ...) noexcept {
  std::array<char, CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES> reason{};
  va_list arguments;
  va_start(arguments, format);
  std::vsnprintf(reason.data(), reason.size(), format, arguments);
  va_end(arguments);
  return HostAllocationFailed{std::string_view{reason.data()}};
}

// The status of a caught allocation failure: CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED
// for HostAllocationFailed, else CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED.
[[nodiscard]] inline cugeo_geometry_cudf_status allocation_failure_status(
    std::bad_alloc const& error) noexcept {
  return dynamic_cast<HostAllocationFailed const*>(&error) != nullptr
             ? CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED
             : CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
}

// The message of a caught allocation failure: a HostAllocationFailed's own,
// else `otherwise`.
[[nodiscard]] inline char const* allocation_failure_message(
    std::bad_alloc const& error, char const* otherwise) noexcept {
  return dynamic_cast<HostAllocationFailed const*>(&error) != nullptr ? error.what()
                                                                      : otherwise;
}

// The two settings of CUGEO_GEOMETRY_CUDF_BOUNDARY_CUDA_ERRORS define these inline
// functions differently, and the record core and the native runtime link
// into one library: a namespace per setting keeps them distinct.
#if CUGEO_GEOMETRY_CUDF_BOUNDARY_CUDA_ERRORS
inline namespace classify_cuda_errors {
#else
inline namespace without_cuda_errors {
#endif

// Called from a handler of an exception that is neither a StatusError nor a
// std::bad_alloc: CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED for a CUDA error reporting device
// exhaustion (cuda_exhaustion.hpp), else CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE.
[[nodiscard]] inline cugeo_geometry_cudf_status unexpected_exception_status() noexcept {
#if CUGEO_GEOMETRY_CUDF_BOUNDARY_CUDA_ERRORS
  try {
    throw;
  } catch (std::exception const& error) {
    if (cuda_out_of_memory(error)) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  } catch (...) {
  }
#endif
  return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
}

// A failure as boundary() reports it. `message` points into the exception
// in flight (or is a literal) and is valid while its handler runs.
struct InFlightFailure final {
  cugeo_geometry_cudf_status status;
  char const* message;
  cugeo_geometry_cudf_diagnostic_reason reason;
};

// Called from a handler: the failure boundary() reports for the exception
// in flight. A StatusError is its status, message and reason; host staging
// exhaustion (HostAllocationFailed) is CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED; any
// other std::bad_alloc, rmm::out_of_memory included, and a CUDA error
// reporting device exhaustion (cuda_exhaustion.hpp) are
// CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED; anything else is CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE. A
// std::exception's what() is the message.
[[nodiscard]] inline InFlightFailure in_flight_failure() noexcept {
  try {
    throw;
  } catch (StatusError const& error) {
    return {error.status(), error.what(), error.reason()};
  } catch (HostAllocationFailed const& error) {
    return {CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED, error.what(), CUGEO_GEOMETRY_CUDF_REASON_NONE};
  } catch (std::bad_alloc const&) {
    return {CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, "allocation failed", CUGEO_GEOMETRY_CUDF_REASON_NONE};
  } catch (std::exception const& error) {
    return {unexpected_exception_status(), error.what(), CUGEO_GEOMETRY_CUDF_REASON_NONE};
  } catch (...) {
    return {CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "internal failure", CUGEO_GEOMETRY_CUDF_REASON_NONE};
  }
}

// Called from a handler: whether the exception in flight is a refusal of
// device memory, which smaller work may avoid: in_flight_failure() is
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED or CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED.
[[nodiscard]] inline bool device_memory_refused() noexcept {
  auto const status = in_flight_failure().status;
  return status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED || status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
}

// Runs `function` as a call of this library's (staging_call.hpp) and maps
// what it throws to in_flight_failure() in `diagnostic`.
template <class F>
cugeo_geometry_cudf_status boundary(cugeo_geometry_cudf_diagnostic* diagnostic, F&& function) noexcept {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  StagingCallBinding const call{kStagingCallCurrentDevice};
  try {
    function();
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_SUCCESS);
  } catch (...) {
    auto const failure = in_flight_failure();
    return finish(diagnostic, failure.status, failure.message, failure.reason);
  }
}

}  // inline namespace

inline cugeo_geometry_cudf_status deferred(cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return finish(diagnostic, CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "query execution is not operational");
}

template <class Handle>
void release_reference(Handle* value) noexcept {
  value->release();
}

// Holds a handle a call made until the call can no longer fail, its context
// pop included: publish() is the call's last step and hands the handle to
// the caller's output. A guard destroyed unpublished releases its handle with
// `Release`, so a failed call leaves its output NULL and holds nothing.
template <class Handle, void (*Release)(Handle*) = &release_reference<Handle>>
class Unpublished final {
 public:
  Unpublished() = default;
  explicit Unpublished(Handle* value) noexcept : value_(value) {}
  Unpublished(Unpublished&& other) noexcept : value_(std::exchange(other.value_, nullptr)) {}
  Unpublished& operator=(Unpublished&& other) noexcept {
    Unpublished{std::move(other)}.swap(*this);
    return *this;
  }
  ~Unpublished() {
    if (value_ != nullptr) Release(value_);
  }

  [[nodiscard]] Handle* get() const noexcept { return value_; }
  template <class Output>
  void publish(Output** output) noexcept {
    *output = std::exchange(value_, nullptr);
  }

 private:
  void swap(Unpublished& other) noexcept { std::swap(value_, other.value_); }

  Handle* value_{};
};

template <class T>
void clear_payload_preserve_header(T* value) noexcept {
  if (value == nullptr) return;
  auto const struct_size = value->struct_size;
  std::memset(value, 0, sizeof(T));
  value->struct_size = struct_size;
}

inline bool digest_nonzero(cugeo_geometry_cudf_digest256 const& digest) noexcept {
  for (auto byte : digest.bytes) {
    if (byte != 0) return true;
  }
  return false;
}

inline bool valid_utf8(std::uint8_t const* data, std::size_t size) noexcept {
  std::size_t i = 0;
  while (i < size) {
    std::uint8_t c = data[i++];
    if (c <= 0x7f) continue;
    unsigned remaining{};
    std::uint32_t value{};
    std::uint32_t minimum{};
    if ((c & 0xe0u) == 0xc0u) { remaining = 1; value = c & 0x1fu; minimum = 0x80; }
    else if ((c & 0xf0u) == 0xe0u) { remaining = 2; value = c & 0x0fu; minimum = 0x800; }
    else if ((c & 0xf8u) == 0xf0u) { remaining = 3; value = c & 0x07u; minimum = 0x10000; }
    else return false;
    if (remaining > size - i) return false;
    for (unsigned j = 0; j < remaining; ++j) {
      std::uint8_t next = data[i++];
      if ((next & 0xc0u) != 0x80u) return false;
      value = (value << 6u) | (next & 0x3fu);
    }
    if (value < minimum || value > 0x10ffffu ||
        (value >= 0xd800u && value <= 0xdfffu)) return false;
  }
  return true;
}

inline void require_bytes(cugeo_geometry_cudf_bytes bytes, std::uint64_t limit,
                          bool required, char const* subject) {
  if (bytes.size > limit) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, subject);
  }
  if ((bytes.size == 0) != (bytes.data == nullptr)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, subject);
  }
  if (required && bytes.size == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, subject);
  }
  if (bytes.size != 0 && !valid_utf8(bytes.data, static_cast<std::size_t>(bytes.size))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, subject);
  }
}

}

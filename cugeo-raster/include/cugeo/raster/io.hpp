// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <cugeo/raster/dataset.hpp>
#include <cugeo/raster/memory.hpp>

namespace cugeo::raster {

namespace io {

using ::cugeo::raster::read_geometry_request;
using ::cugeo::raster::read_geometry;
using ::cugeo::raster::normalize_read_geometry;

using backend_policy = ::cugeo::raster::read_backend_policy;
using read_policy = ::cugeo::raster::read_policy;
using read_batch_plan = ::cugeo::raster::read_batch_plan;
using read_cancellation = ::cugeo::raster::read_cancellation;
using raster_write_plan = ::cugeo::raster::raster_write_plan;
using raster_write_profile = ::cugeo::raster::raster_write_profile;
using raster_write_receipt = ::cugeo::raster::raster_write_receipt;
using write_band_metadata = ::cugeo::raster::write_band_metadata;

namespace nvtiff {

inline void configure_default_pool(const memory_resource &device,
                                   const memory_resource &pinned,
                                   std::size_t slots = 1) {
  cugeo_raster_error error = detail::error_record();
  detail::check(cugeo_raster_nvtiff_pool_configure_v1(
                    device.native_handle(), pinned.native_handle(), slots, &error),
                error, "configuring nvTIFF default pool failed");
}

inline void trim_default_pool() {
  cugeo_raster_error error = detail::error_record();
  detail::check(cugeo_raster_nvtiff_pool_trim_v1(&error), error,
                "trimming nvTIFF default pool failed");
}

inline void shutdown_default_pool() {
  cugeo_raster_error error = detail::error_record();
  detail::check(cugeo_raster_nvtiff_pool_shutdown_v1(&error), error,
                "shutting down nvTIFF default pool failed");
}

class decode final
    : public detail::retryable_destroy_async_owner<
          cugeo_raster_nvtiff_decode, cugeo_raster_nvtiff_decode_query,
          cugeo_raster_nvtiff_decode_wait, cugeo_raster_nvtiff_decode_close_v1> {
 public:
  using owner = detail::retryable_destroy_async_owner<
      cugeo_raster_nvtiff_decode, cugeo_raster_nvtiff_decode_query,
      cugeo_raster_nvtiff_decode_wait, cugeo_raster_nvtiff_decode_close_v1>;
  decode() noexcept = default;
  decode(decode &&) noexcept = default;
  decode &operator=(decode &&) noexcept = default;

  static decode enqueue(const std::string &path,
                        const cugeo_raster_raster &destination,
                        cuda_stream_ref stream,
                        resource_lease lease = {}) {
    return enqueue_impl(path, nullptr, destination, stream,
                        std::move(lease));
  }

  static decode enqueue(const std::string &path, const window &region,
                        const cugeo_raster_raster &destination,
                        cuda_stream_ref stream,
                        resource_lease lease = {}) {
    return enqueue_impl(path, &region.native(), destination, stream,
                        std::move(lease));
  }

  std::string explain() const {
    const cugeo_raster_nvtiff_decode *handle =
        require_open("nvTIFF decode is closed");
    return detail::copy_native_string(
        [handle](char *buffer, std::size_t capacity, std::size_t *required,
                 cugeo_raster_error *native_error) {
          return cugeo_raster_nvtiff_decode_explain(
              handle, buffer, capacity, required, native_error);
        },
        "querying nvTIFF decode diagnostics failed");
  }

 private:
  explicit decode(cugeo_raster_nvtiff_decode *handle,
                  resource_lease lease = {}) noexcept
      : owner(handle, std::move(lease)) {}

  static decode enqueue_impl(const std::string &path,
                             const cugeo_raster_window *region,
                             const cugeo_raster_raster &destination,
                             cuda_stream_ref stream,
                             resource_lease lease) {
    if (path.empty() || std::memchr(path.data(), '\0', path.size()) != nullptr) {
      detail::raise(error_code::invalid_argument,
                    "nvTIFF path must be non-empty and contain no NUL");
    }
    cugeo_raster_nvtiff_decode *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    const cugeo_raster_error_code code =
        region == nullptr
            ? cugeo_raster_decode_nvtiff(path.c_str(), &destination,
                                     stream.native_handle(), &raw,
                                     &native_error)
            : cugeo_raster_decode_nvtiff_window(path.c_str(), region, &destination,
                                            stream.native_handle(), &raw,
                                            &native_error);
    detail::check(code, native_error, "enqueuing nvTIFF decode failed");
    return decode(
        detail::require_created(raw,
                                "cugeo-raster returned a null nvTIFF decode"),
        std::move(lease));
  }

  friend class prepared;
};

class prepared final
    : public detail::retryable_destroy_owner<cugeo_raster_nvtiff_prepared,
                                             cugeo_raster_nvtiff_prepared_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<cugeo_raster_nvtiff_prepared,
                                                 cugeo_raster_nvtiff_prepared_close_v1>;
  prepared() noexcept = default;
  prepared(prepared &&) noexcept = default;
  prepared &operator=(prepared &&) noexcept = default;

  static prepared from_dataset(const dataset &source, std::uint64_t image_index,
      const std::uint64_t *mask_band, cuda_stream_ref stream,
      cugeo_raster_raster &source_info,
      const cugeo_raster_memory_resource *device = nullptr,
      const cugeo_raster_memory_resource *pinned = nullptr) {
    cugeo_raster_nvtiff_prepared *raw = nullptr;
    auto error = detail::error_record();
    source_info.abi_size = sizeof(source_info);
    detail::check(cugeo_raster_dataset_prepare_nvtiff(source.native_handle(),
        image_index, mask_band, stream.native_handle(), device, pinned, &raw,
        &source_info, &error), error, "preparing retained TIFF source failed");
    return prepared(detail::require_created(raw, "native TIFF preparation is null"), stream);
  }

  static prepared open(const std::string &path, cuda_stream_ref stream) {
    if (path.empty() || std::memchr(path.data(), '\0', path.size()) != nullptr) {
      detail::raise(error_code::invalid_argument,
                    "nvTIFF path must be non-empty and contain no NUL");
    }
    cugeo_raster_nvtiff_prepared *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_prepare_nvtiff(path.c_str(), stream.native_handle(),
                                          &raw, &native_error),
                  native_error, "preparing nvTIFF decode failed");
    return prepared(detail::require_created(
        raw, "cugeo-raster returned a null prepared nvTIFF decoder"), stream);
  }

  cugeo_raster_nvtiff_record_cost record_cost() const {
    cugeo_raster_nvtiff_record_cost result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_nvtiff_prepared_record_cost(
        require_open("prepared nvTIFF decoder is closed"), &result, &error),
        error, "querying TIFF native record costs failed");
    return result;
  }

  decode enqueue(const cugeo_raster_raster &destination,
                 std::optional<cuda_stream_ref> stream = std::nullopt,
                 resource_lease lease = {}) const {
    return enqueue_impl(nullptr, destination, stream, std::move(lease));
  }

  decode enqueue(const window &region,
                 const cugeo_raster_raster &destination,
                 std::optional<cuda_stream_ref> stream = std::nullopt,
                 resource_lease lease = {}) const {
    return enqueue_impl(&region.native(), destination, stream, std::move(lease));
  }

 private:
  explicit prepared(cugeo_raster_nvtiff_prepared *handle, cuda_stream_ref stream) noexcept
      : owner(handle), stream_(stream.native_handle()) {}

  std::uintptr_t stream_ = 0;

  decode enqueue_impl(const cugeo_raster_window *region,
                      const cugeo_raster_raster &destination,
                      std::optional<cuda_stream_ref> stream,
                      resource_lease lease) const {
    cugeo_raster_nvtiff_decode *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    const cugeo_raster_nvtiff_prepared *handle =
        require_open("prepared nvTIFF decoder is closed");
    const auto selected = stream ? stream->native_handle() : stream_;
    const cugeo_raster_error_code code =
        region == nullptr
            ? cugeo_raster_decode_nvtiff_prepared(handle, &destination, selected, &raw,
                                              &native_error)
            : cugeo_raster_decode_nvtiff_prepared_window(
                  handle, region, &destination, selected, &raw, &native_error);
    detail::check(code, native_error, "enqueuing prepared nvTIFF decode failed");
    return decode(
        detail::require_created(raw,
                                "cugeo-raster returned a null nvTIFF decode"),
        std::move(lease));
  }
};

class device_read_execution final
    : public detail::retryable_destroy_owner<
          cugeo_raster_device_read_execution,
          cugeo_raster_device_read_execution_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_device_read_execution, cugeo_raster_device_read_execution_close_v1>;

  device_read_execution() noexcept = default;
  device_read_execution(device_read_execution &&) noexcept = default;
  device_read_execution &operator=(device_read_execution &&) noexcept = default;

  bool query() {
    std::uint32_t complete = 0;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_device_read_execution_query_v1(
                      require_open("nvTIFF device-read execution is closed"),
                      &complete, &native_error),
                  native_error, "querying nvTIFF device read failed");
    return complete != 0;
  }

  cugeo_raster_device_read_receipt_v1 wait(
      cugeo_raster_device_read_result_v1 *results,
      std::size_t result_capacity) {
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_device_read_execution_wait_v1(
                      require_open("nvTIFF device-read execution is closed"),
                      results, result_capacity, &receipt_, &native_error),
                  native_error, "waiting for nvTIFF device read failed");
    return receipt_;
  }

  const cugeo_raster_device_read_receipt_v1 &submission_receipt() const {
    (void)require_open("nvTIFF device-read execution is closed");
    return receipt_;
  }

  cugeo_raster_device_read_pool_receipt_v1 pool_receipt() const {
    cugeo_raster_device_read_pool_receipt_v1 result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_device_read_execution_pool_receipt_v1(
                      require_open("nvTIFF device-read execution is closed"),
                      &result, &native_error),
                  native_error, "querying nvTIFF decoder-pool receipt failed");
    return result;
  }

  std::string explain() const {
    const cugeo_raster_device_read_execution *handle =
        require_open("nvTIFF device-read execution is closed");
    return detail::copy_native_string(
        [handle](char *buffer, std::size_t capacity, std::size_t *required,
                 cugeo_raster_error *native_error) {
          return cugeo_raster_device_read_execution_explain_v1(
              handle, buffer, capacity, required, native_error);
        },
        "querying nvTIFF device-read diagnostics failed");
  }

 private:
  device_read_execution(cugeo_raster_device_read_execution *handle,
                        const cugeo_raster_device_read_receipt_v1 &receipt,
                        resource_lease lease = {}) noexcept
      : owner(handle, std::move(lease)), receipt_(receipt) {}

  cugeo_raster_device_read_receipt_v1 receipt_{};
  friend class device_read_prepared;
  friend class device_read_pool;
};

class device_read_prepared final
    : public detail::retryable_destroy_owner<
          cugeo_raster_device_read_prepared,
          cugeo_raster_device_read_prepared_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_device_read_prepared, cugeo_raster_device_read_prepared_close_v1>;

  device_read_prepared() noexcept = default;
  device_read_prepared(device_read_prepared &&) noexcept = default;
  device_read_prepared &operator=(device_read_prepared &&) noexcept = default;

  const cugeo_raster_device_read_prepare_receipt_v1 &receipt() const {
    (void)require_open("prepared nvTIFF device reader is closed");
    return receipt_;
  }

  device_read_execution enqueue(
      const cugeo_raster_device_read_request_v1 *requests,
      std::size_t request_count, cugeo_raster_device_read_result_v1 *results,
      std::size_t result_capacity, resource_lease lease = {}) const {
    cugeo_raster_device_read_receipt_v1 receipt{};
    receipt.abi_size = sizeof(receipt);
    cugeo_raster_device_read_execution *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_device_read_prepared_enqueue_v1(
                      require_open("prepared nvTIFF device reader is closed"),
                      requests, request_count, results, result_capacity,
                      &receipt, &raw, &native_error),
                  native_error, "enqueuing nvTIFF device read failed");
    return device_read_execution(detail::require_created(
                                     raw, "cugeo-raster returned a null nvTIFF "
                                          "device-read execution"),
                                 receipt, std::move(lease));
  }

 private:
  device_read_prepared(
      cugeo_raster_device_read_prepared *handle,
      const cugeo_raster_device_read_prepare_receipt_v1 &receipt) noexcept
      : owner(handle), receipt_(receipt) {}

  cugeo_raster_device_read_prepare_receipt_v1 receipt_{};
  friend class device_read_plan;
};

class device_read_pool final
    : public detail::retryable_destroy_owner<
          cugeo_raster_device_read_pool, cugeo_raster_device_read_pool_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_device_read_pool, cugeo_raster_device_read_pool_close_v1>;

  device_read_pool() noexcept = default;
  device_read_pool(device_read_pool &&) noexcept = default;
  device_read_pool &operator=(device_read_pool &&) noexcept = default;

  void configure_default() const {
    cugeo_raster_error error = detail::error_record();
    detail::check(cugeo_raster_device_read_pool_configure_default_v1(
                      require_open("nvTIFF device-read decoder pool is closed"), &error),
                  error, "installing nvTIFF default pool failed");
  }

  const cugeo_raster_device_read_pool_info_v1 &prepare_info() const {
    (void)require_open("nvTIFF device-read decoder pool is closed");
    return prepare_info_;
  }

  cugeo_raster_device_read_pool_info_v1 info() const {
    cugeo_raster_device_read_pool_info_v1 result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_device_read_pool_get_info_v1(
                      require_open("nvTIFF device-read decoder pool is closed"),
                      &result, &native_error),
                  native_error, "querying nvTIFF decoder pool failed");
    return result;
  }

  std::string explain() const {
    const cugeo_raster_device_read_pool *handle =
        require_open("nvTIFF device-read decoder pool is closed");
    return detail::copy_native_string(
        [handle](char *buffer, std::size_t capacity, std::size_t *required,
                 cugeo_raster_error *native_error) {
          return cugeo_raster_device_read_pool_explain_v1(
              handle, buffer, capacity, required, native_error);
        },
        "querying nvTIFF decoder-pool diagnostics failed");
  }

  device_read_execution enqueue(
      const cugeo_raster_device_read_request_v1 *requests,
      std::size_t request_count, cugeo_raster_device_read_result_v1 *results,
      std::size_t result_capacity, resource_lease lease = {}) const {
    cugeo_raster_device_read_receipt_v1 receipt{};
    receipt.abi_size = sizeof(receipt);
    cugeo_raster_device_read_pool_receipt_v1 selection{};
    selection.abi_size = sizeof(selection);
    cugeo_raster_device_read_execution *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_device_read_pool_enqueue_v1(
                      require_open("nvTIFF device-read decoder pool is closed"),
                      requests, request_count, results, result_capacity,
                      &receipt, &selection, &raw, &native_error),
                  native_error, "enqueuing nvTIFF decoder-pool read failed");
    return device_read_execution(detail::require_created(
                                     raw, "cugeo-raster returned a null nvTIFF "
                                          "device-read execution"),
                                 receipt, std::move(lease));
  }

 private:
  device_read_pool(cugeo_raster_device_read_pool *handle,
                   const cugeo_raster_device_read_pool_info_v1 &info) noexcept
      : owner(handle), prepare_info_(info) {}

  cugeo_raster_device_read_pool_info_v1 prepare_info_{};
  friend class device_read_plan;
};

class device_read_plan final
    : public detail::infallible_owner<cugeo_raster_device_read_plan,
                                      cugeo_raster_device_read_plan_release> {
 public:
  using owner = detail::infallible_owner<cugeo_raster_device_read_plan,
                                          cugeo_raster_device_read_plan_release>;

  device_read_plan() noexcept = default;
  device_read_plan(device_read_plan &&) noexcept = default;
  device_read_plan &operator=(device_read_plan &&) noexcept = default;

  static device_read_plan create(
      const dataset &source,
      const cugeo_raster_device_read_request_spec_v1 *specifications,
      std::size_t specification_count) {
    if (!source.is_open()) {
      detail::raise(error_code::invalid_argument,
                    "device-read dataset is closed");
    }
    cugeo_raster_device_read_backend_policy_v1 policy{};
    policy.abi_size = sizeof(policy);
    policy.backend = CUGEO_RASTER_DEVICE_READ_BACKEND_NVTIFF;
    policy.allow_fallback = 0;
    policy.allow_subbatches = 0;
    cugeo_raster_device_read_plan *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_dataset_plan_device_reads_v1(
                      source.native_handle(), specifications,
                      specification_count, &policy, &raw, &native_error),
                  native_error, "planning nvTIFF device reads failed");
    return device_read_plan(detail::require_created(
        raw, "cugeo-raster returned a null nvTIFF device-read plan"));
  }

  cugeo_raster_device_read_plan_info_v1 info() const {
    cugeo_raster_device_read_plan_info_v1 result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_device_read_plan_get_info_v1(
                      require_open("nvTIFF device-read plan is closed"),
                      &result, &native_error),
                  native_error, "querying nvTIFF device-read plan failed");
    return result;
  }

  std::string explain() const {
    const cugeo_raster_device_read_plan *handle =
        require_open("nvTIFF device-read plan is closed");
    return detail::copy_native_string(
        [handle](char *buffer, std::size_t capacity, std::size_t *required,
                 cugeo_raster_error *native_error) {
          return cugeo_raster_device_read_plan_explain_v1(
              handle, buffer, capacity, required, native_error);
        },
        "querying nvTIFF device-read plan diagnostics failed");
  }

  device_read_prepared prepare(
      cuda_stream_ref stream,
      const cugeo_raster_device_read_prepare_options_v1 &options) const {
    cugeo_raster_device_read_prepare_receipt_v1 receipt{};
    receipt.abi_size = sizeof(receipt);
    cugeo_raster_device_read_prepared *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_device_read_plan_prepare_v1(
                      require_open("nvTIFF device-read plan is closed"),
                      stream.native_handle(), &options, &raw, &receipt,
                      &native_error),
                  native_error, "preparing nvTIFF device reader failed");
    return device_read_prepared(detail::require_created(
                                    raw, "cugeo-raster returned a null prepared "
                                         "nvTIFF device reader"),
                                receipt);
  }

  device_read_prepared prepare(
      cuda_stream_ref stream, const memory_resource &device_resource,
      const memory_resource &pinned_resource,
      const memory_admission &admission) const {
    cugeo_raster_device_read_prepare_options_v1 options{};
    options.abi_size = sizeof(options);
    options.device_resource = device_resource.native_handle();
    options.pinned_resource = pinned_resource.native_handle();
    options.admission = admission.native_handle();
    return prepare(stream, options);
  }

  device_read_pool prepare_pool(
      const cugeo_raster_device_read_pool_options_v1 &options) const {
    cugeo_raster_device_read_pool_info_v1 info{};
    info.abi_size = sizeof(info);
    cugeo_raster_device_read_pool *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_device_read_plan_prepare_pool_v1(
                      require_open("nvTIFF device-read plan is closed"),
                      &options, &raw, &info, &native_error),
                  native_error, "preparing nvTIFF decoder pool failed");
    return device_read_pool(detail::require_created(
                                raw, "cugeo-raster returned a null nvTIFF decoder "
                                     "pool"),
                            info);
  }

 private:
  explicit device_read_plan(cugeo_raster_device_read_plan *handle) noexcept
      : owner(handle) {}
};

}  // namespace nvtiff

namespace nvimagecodec {

class decode final
    : public detail::retryable_destroy_async_owner<
          cugeo_raster_nvimagecodec_decode, cugeo_raster_nvimagecodec_decode_query,
          cugeo_raster_nvimagecodec_decode_wait,
          cugeo_raster_nvimagecodec_decode_close_v1> {
 public:
  using owner = detail::retryable_destroy_async_owner<
      cugeo_raster_nvimagecodec_decode, cugeo_raster_nvimagecodec_decode_query,
      cugeo_raster_nvimagecodec_decode_wait,
      cugeo_raster_nvimagecodec_decode_close_v1>;
  decode() noexcept = default;
  decode(decode &&) noexcept = default;
  decode &operator=(decode &&) noexcept = default;

  static decode enqueue(const std::string &path,
                        const cugeo_raster_raster &destination,
                        cuda_stream_ref stream,
                        const char *extension_path = nullptr,
                        resource_lease lease = {}) {
    return enqueue_impl(path, extension_path, nullptr, destination, stream,
                        std::move(lease));
  }

  static decode enqueue(const std::string &path, const window &region,
                        const cugeo_raster_raster &destination,
                        cuda_stream_ref stream,
                        const char *extension_path = nullptr,
                        resource_lease lease = {}) {
    return enqueue_impl(path, extension_path, &region.native(), destination,
                        stream, std::move(lease));
  }

  std::string explain() const {
    const cugeo_raster_nvimagecodec_decode *handle =
        require_open("nvImageCodec decode is closed");
    return detail::copy_native_string(
        [handle](char *buffer, std::size_t capacity, std::size_t *required,
                 cugeo_raster_error *native_error) {
          return cugeo_raster_nvimagecodec_decode_explain(
              handle, buffer, capacity, required, native_error);
        },
        "querying nvImageCodec decode diagnostics failed");
  }

 private:
  explicit decode(cugeo_raster_nvimagecodec_decode *handle,
                  resource_lease lease = {}) noexcept
      : owner(handle, std::move(lease)) {}

  static decode enqueue_impl(const std::string &path,
                             const char *extension_path,
                             const cugeo_raster_window *region,
                             const cugeo_raster_raster &destination,
                             cuda_stream_ref stream,
                             resource_lease lease) {
    if (path.empty() || std::memchr(path.data(), '\0', path.size()) != nullptr) {
      detail::raise(error_code::invalid_argument,
                    "nvImageCodec path must be non-empty and contain no NUL");
    }
    cugeo_raster_nvimagecodec_decode *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    const cugeo_raster_error_code code =
        region == nullptr
            ? cugeo_raster_decode_nvimagecodec(path.c_str(), extension_path,
                                           &destination, stream.native_handle(),
                                           &raw, &native_error)
            : cugeo_raster_decode_nvimagecodec_window(
                  path.c_str(), extension_path, region, &destination,
                  stream.native_handle(), &raw, &native_error);
    detail::check(code, native_error,
                  "enqueuing nvImageCodec decode failed");
    return decode(
        detail::require_created(
            raw, "cugeo-raster returned a null nvImageCodec decode"),
        std::move(lease));
  }
};

}  // namespace nvimagecodec
}  // namespace io

}  // namespace cugeo::raster

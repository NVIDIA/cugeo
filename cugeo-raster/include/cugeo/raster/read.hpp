// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/raster/buffers.hpp>
#include <optional>
#include <cugeo/raster/metadata.hpp>

namespace cugeo::raster {

using read_geometry_request = cugeo_raster_read_geometry_request;
using read_geometry = cugeo_raster_read_geometry;

using decode_sampling_io = cugeo_raster_decode_sampling_io;
using nvtiff_window_receipt = cugeo_raster_nvtiff_window_receipt;

class nvtiff_window_prepared;

class nvtiff_window_execution final
    : public detail::retryable_destroy_owner<cugeo_raster_nvtiff_window_execution,
                                            cugeo_raster_nvtiff_window_close> {
 public:
  using owner = detail::retryable_destroy_owner<cugeo_raster_nvtiff_window_execution,
                                               cugeo_raster_nvtiff_window_close>;
  nvtiff_window_execution(nvtiff_window_execution &&) noexcept = default;
  nvtiff_window_execution &operator=(nvtiff_window_execution &&) noexcept = default;

  bool query() {
    int32_t complete = 0;
    auto error = detail::error_record();
    detail::check(cugeo_raster_nvtiff_window_query(
        require_open("TIFF window execution is closed"), &complete, &receipt_, &error),
        error, "querying TIFF window failed");
    return complete != 0;
  }

  void wait() {
    auto error = detail::error_record();
    detail::check(cugeo_raster_nvtiff_window_wait(
        require_open("TIFF window execution is closed"), &receipt_, &error),
        error, "waiting for TIFF window failed");
  }

  nvtiff_window_receipt receipt() const noexcept { return receipt_; }

 private:
  nvtiff_window_execution(cugeo_raster_nvtiff_window_execution *handle,
                          nvtiff_window_receipt receipt, resource_lease lease)
      : owner(handle, std::move(lease)), receipt_(receipt) {}
  nvtiff_window_receipt receipt_{};
  friend class nvtiff_window_prepared;
};

class nvtiff_window_prepared final
    : public detail::retryable_destroy_owner<cugeo_raster_nvtiff_window_prepared,
                                            cugeo_raster_nvtiff_window_prepared_close> {
 public:
  using owner = detail::retryable_destroy_owner<cugeo_raster_nvtiff_window_prepared,
                                               cugeo_raster_nvtiff_window_prepared_close>;
  nvtiff_window_prepared(nvtiff_window_prepared &&) noexcept = default;
  nvtiff_window_prepared &operator=(nvtiff_window_prepared &&) noexcept = default;

  static nvtiff_window_prepared create(const cugeo_raster_raster_source *source, size_t image_index,
      const read_geometry_request &request, uint32_t interpolation, cuda_stream_ref stream,
      bool ordinary_read = false, const cugeo_raster_memory_resource *device_resource = nullptr,
      const cugeo_raster_memory_resource *pinned_resource = nullptr) {
    cugeo_raster_nvtiff_window_prepared *raw = nullptr;
    nvtiff_window_receipt receipt{};
    receipt.abi_size = sizeof(receipt);
    auto error = detail::error_record();
    detail::check(cugeo_raster_nvtiff_window_prepare(source, image_index,
        &request, interpolation, stream.native_handle(), ordinary_read ? 1u : 0u,
        device_resource, pinned_resource, &raw, &receipt, &error),
        error, "preparing TIFF window failed");
    return nvtiff_window_prepared(detail::require_created(raw, "null TIFF window owner"), receipt);
  }

  cugeo_raster_nvtiff_record_cost record_cost() const {
    cugeo_raster_nvtiff_record_cost result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_nvtiff_window_record_cost(
        require_open("TIFF window preparation is closed"), &result, &error),
        error, "querying TIFF sampling record costs failed");
    return result;
  }

  nvtiff_window_receipt receipt() const noexcept { return receipt_; }

  nvtiff_window_execution enqueue(const decode_sampling_io &io, resource_lease lease = {}) {
    cugeo_raster_nvtiff_window_execution *raw = nullptr;
    nvtiff_window_receipt receipt{};
    receipt.abi_size = sizeof(receipt);
    auto error = detail::error_record();
    detail::check(cugeo_raster_nvtiff_window_enqueue(
        require_open("TIFF window preparation is closed"), &io, &raw, &receipt, &error),
        error, "enqueuing TIFF window failed");
    return nvtiff_window_execution(detail::require_created(raw, "null TIFF window execution"),
                                    receipt, std::move(lease));
  }

 private:
  nvtiff_window_prepared(cugeo_raster_nvtiff_window_prepared *raw, nvtiff_window_receipt receipt)
      : owner(raw), receipt_(receipt) {}
  nvtiff_window_receipt receipt_{};
};

inline read_geometry normalize_read_geometry(const read_geometry_request &request) {
  read_geometry result{};
  result.abi_size = sizeof(result);
  auto error = detail::error_record();
  detail::check(cugeo_raster_normalize_read_geometry(&request, &result, &error),
                error, "normalizing read geometry failed");
  return result;
}


using dataset_info = cugeo_raster_dataset_info_v1;
using image_info = cugeo_raster_image_info_v1;
using band_info = cugeo_raster_band_info_v1;
using georeference = cugeo_raster_georeference_v1;
using read_plan = cugeo_raster_read_plan_v1;
using write_band_metadata = cugeo_raster_write_band_metadata_v1;
using raster_write_profile = cugeo_raster_raster_write_profile_v1;
using raster_write_receipt = cugeo_raster_raster_write_receipt_v1;

using writer_value = cugeo_raster_writer_value;
using writer_option = cugeo_raster_writer_option;
using writer_session_options = cugeo_raster_writer_session_options;
using writer_profile_info = cugeo_raster_writer_profile_info;
using writer_budget = cugeo_raster_writer_budget;

class raster_writer {
 public:
  raster_writer(raster_writer &&) noexcept = default;
  raster_writer &operator=(raster_writer &&) noexcept = default;
  raster_writer(const raster_writer &) = delete;
  raster_writer &operator=(const raster_writer &) = delete;
  ~raster_writer() noexcept = default;

  static raster_writer create(const std::string &path,
                              const raster_write_profile &profile,
                              writer_session_options options = {}) {
    return create_impl(path, &profile, {}, options);
  }

  static raster_writer create(const std::string &path,
                              std::span<const writer_option> creation,
                              writer_session_options options = {}) {
    return create_impl(path, nullptr, creation, options);
  }

  template <typename T>
  void write(const raster_view<T> &source, std::size_t backing_bytes) {
    const auto native = source.native_read_view();
    auto error = detail::error_record();
    detail::check(cugeo_raster_writer_session_write(require_handle(), &native,
                      detail::to_u64(backing_bytes), 0, &error),
                  error, "completing host writer mutation failed");
  }

  template <typename T>
  void write(const raster_view<T> &source, std::size_t backing_bytes,
             cuda_stream_ref stream) {
    const auto native = source.native_read_view();
    auto error = detail::error_record();
    detail::check(cugeo_raster_writer_session_write(require_handle(), &native,
                      detail::to_u64(backing_bytes), stream.native_handle(), &error),
                  error, "completing CUDA writer mutation failed");
  }

  template <typename T>
  void write_mask(const raster_view<T> &source, std::size_t backing_bytes,
                  const read_geometry_request *window = nullptr) {
    const auto native = mask_source(source);
    auto error = detail::error_record();
    detail::check(cugeo_raster_writer_session_write_mask(require_handle(), &native,
                      detail::to_u64(backing_bytes), window, 0, &error),
                  error, "completing host mask mutation failed");
  }

  template <typename T>
  void write_mask(const raster_view<T> &source, std::size_t backing_bytes,
                  cuda_stream_ref stream,
                  const read_geometry_request *window = nullptr) {
    const auto native = mask_source(source);
    auto error = detail::error_record();
    detail::check(cugeo_raster_writer_session_write_mask(require_handle(), &native,
                      detail::to_u64(backing_bytes), window, stream.native_handle(), &error),
                  error, "completing CUDA mask mutation failed");
  }

  void preflight_device() const {
    auto error = detail::error_record();
    detail::check(cugeo_raster_writer_session_preflight_device(require_handle(), &error),
                  error, "CUDA writer capability is unavailable");
  }

  void close() {
    auto error = detail::error_record();
    detail::check(cugeo_raster_writer_session_close(require_handle(), &error),
                  error, "closing raster writer failed");
  }

  void abort() {
    auto error = detail::error_record();
    detail::check(cugeo_raster_writer_session_abort(require_handle(), &error),
                  error, "aborting raster writer failed");
  }

  std::optional<raster_write_receipt> receipt() const {
    raster_write_receipt output{};
    output.abi_size = sizeof(output);
    std::uint32_t present = 0;
    auto error = detail::error_record();
    detail::check(cugeo_raster_writer_session_get_receipt(require_handle(),
                      &output, &present, &error), error, "querying writer receipt failed");
    if (present == 0) return std::nullopt;
    return output;
  }

  writer_profile_info profile() const {
    writer_profile_info output{};
    output.abi_size = sizeof(output);
    auto error = detail::error_record();
    detail::check(cugeo_raster_writer_session_get_profile(require_handle(), &output,
                      &error), error, "querying writer profile failed");
    return output;
  }

  write_band_metadata band(std::uint64_t index) const {
    write_band_metadata output{};
    output.abi_size = sizeof(output);
    auto error = detail::error_record();
    detail::check(cugeo_raster_writer_session_get_band(require_handle(), index,
                      &output, &error), error, "querying writer band failed");
    return output;
  }

  writer_budget budget() const {
    writer_budget output{};
    output.abi_size = sizeof(output);
    auto error = detail::error_record();
    detail::check(cugeo_raster_writer_session_get_budget(require_handle(), &output,
                      &error), error, "querying writer budget failed");
    return output;
  }

  std::vector<std::uint64_t> overview_factors() const {
    auto error = detail::error_record();
    std::size_t required = 0;
    detail::check(cugeo_raster_writer_session_get_overviews(require_handle(), nullptr,
                      0, &required, &error), error, "querying writer overviews failed");
    std::vector<std::uint64_t> result(required);
    detail::check(cugeo_raster_writer_session_get_overviews(require_handle(), result.data(),
                      result.size(), &required, &error), error, "copying writer overviews failed");
    return result;
  }

  // Stored tag transport; text-only RPC remains in the metadata catalog.
  std::vector<double> rpc_coefficients() const {
    auto error = detail::error_record();
    std::size_t required = 0;
    detail::check(cugeo_raster_writer_session_get_rpc(require_handle(), nullptr,
                      0, &required, &error), error, "querying writer RPC failed");
    std::vector<double> result(required);
    detail::check(cugeo_raster_writer_session_get_rpc(require_handle(), result.data(),
                      result.size(), &required, &error), error, "copying writer RPC failed");
    return result;
  }

  bool is_open() const { return handle_ && profile().is_open != 0; }
  metadata_catalog metadata() const {
    cugeo_raster_metadata *output = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_writer_session_get_metadata(require_handle(), &output, &error),
                  error, "copying writer metadata failed");
    return detail::copy_metadata(output);
  }

  cugeo_raster_writer_session *native_handle() noexcept { return handle_.get(); }
  const cugeo_raster_writer_session *native_handle() const noexcept { return handle_.get(); }

 private:
  template <typename T>
  static cugeo_raster_native_raster_v1 mask_source(const raster_view<T> &source) {
    if constexpr (std::is_same_v<std::remove_cv_t<T>, bool>) {
      static_assert(sizeof(bool) == 1, "mask input requires byte-addressed bool");
      return raster_view<const std::uint8_t>::strided(
          reinterpret_cast<const std::uint8_t *>(source.data), source.extent_bytes,
          source.width, source.height, source.bands, source.row_stride_bytes,
          source.pixel_stride_bytes, source.band_stride_bytes,
          source.memory_layout, source.memory_residency).native_read_view();
    } else {
      return source.native_read_view();
    }
  }

  using handle_type = detail::unique_handle<
      cugeo_raster_writer_session, cugeo_raster_writer_session_release>;
  explicit raster_writer(cugeo_raster_writer_session *handle) noexcept : handle_(handle) {}

  static raster_writer create_impl(const std::string &path,
      const raster_write_profile *profile, std::span<const writer_option> creation,
      writer_session_options options) {
    if (cugeo_raster_abi_version() != CUGEO_RASTER_ABI_VERSION)
      detail::raise(error_code::unsupported, "native raster ABI does not match the writer header");
    if (options.abi_size == 0) options.abi_size = sizeof(options);
    cugeo_raster_writer_session *output = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_writer_session_create(path.c_str(), profile,
                      creation.data(), detail::to_u64(creation.size()), &options, &output, &error),
                  error, "creating raster writer failed");
    return raster_writer(detail::require_created(output, "writer creation returned no handle"));
  }

  cugeo_raster_writer_session *require_handle() const {
    if (!handle_) detail::raise(error_code::invalid_argument, "raster writer handle is empty");
    return handle_.get();
  }
  handle_type handle_{};
};

static_assert(!std::is_copy_constructible<raster_writer>::value,
              "raster writer must be move-only");
static_assert(std::is_nothrow_destructible<raster_writer>::value,
              "raster writer destruction aborts without throwing");

class raster_write_plan {
 public:
  raster_write_plan(raster_write_plan &&) noexcept = default;
  raster_write_plan &operator=(raster_write_plan &&) noexcept = default;
  raster_write_plan(const raster_write_plan &) = delete;
  raster_write_plan &operator=(const raster_write_plan &) = delete;
  ~raster_write_plan() noexcept = default;

  template <typename T>
  static raster_write_plan create(const raster_write_profile &profile,
                                  const raster_view<T> &source) {
    if (cugeo_raster_abi_version() != CUGEO_RASTER_ABI_VERSION)
      detail::raise(error_code::unsupported, "native raster ABI does not match the writer header");
    const cugeo_raster_native_raster_v1 native_source = source.native_read_view();
    cugeo_raster_raster_write_plan *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_raster_write_plan_create_v1(
                      &profile, &native_source, &raw, &native_error),
                  native_error, "creating raster write plan failed");
    return raster_write_plan(detail::require_created(
        raw, "raster write plan creation returned a null handle"));
  }

  template <typename T>
  raster_write_receipt write(const std::string &path,
                             const raster_view<T> &source, std::size_t backing_bytes) const {
    const cugeo_raster_native_raster_v1 native_source = source.native_read_view();
    raster_write_receipt receipt{};
    receipt.abi_size = sizeof(receipt);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_raster_write_plan_execute_v1(
                      require_open(), path.c_str(), &native_source, detail::to_u64(backing_bytes), 0, &receipt,
                      &native_error),
                  native_error, "executing raster write plan failed");
    return receipt;
  }

  template <typename T>
  raster_write_receipt write(const std::string &path,
                             const raster_view<T> &source, std::size_t backing_bytes,
                             cuda_stream_ref stream) const {
    const cugeo_raster_native_raster_v1 native_source = source.native_read_view();
    raster_write_receipt receipt{};
    receipt.abi_size = sizeof(receipt);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_raster_write_plan_execute_v1(
                      require_open(), path.c_str(), &native_source, detail::to_u64(backing_bytes),
                      stream.native_handle(), &receipt, &native_error),
                  native_error, "executing device raster write plan failed");
    return receipt;
  }

  void close() noexcept { handle_.reset(); }
  bool is_open() const noexcept { return static_cast<bool>(handle_); }
  cugeo_raster_raster_write_plan *native_handle() noexcept {
    return handle_.get();
  }
  const cugeo_raster_raster_write_plan *native_handle() const noexcept {
    return handle_.get();
  }

 private:
  using handle_type = detail::unique_handle<
      cugeo_raster_raster_write_plan, cugeo_raster_raster_write_plan_release_v1>;

  explicit raster_write_plan(cugeo_raster_raster_write_plan *handle) noexcept
      : handle_(handle) {}

  const cugeo_raster_raster_write_plan *require_open() const {
    if (!handle_) {
      detail::raise(error_code::invalid_argument,
                    "raster write plan is closed");
    }
    return handle_.get();
  }

  handle_type handle_{};
};

static_assert(!std::is_copy_constructible<raster_write_plan>::value,
              "raster write plan must be move-only");
static_assert(std::is_nothrow_destructible<raster_write_plan>::value,
              "raster write plan destruction must be noexcept");
using read_batch_plan_info = cugeo_raster_read_batch_plan_info_v1;
using read_worker_decision = cugeo_raster_read_worker_decision_v1;
using read_result = cugeo_raster_read_result_v1;
using read_batch_receipt = cugeo_raster_read_batch_receipt_v1;

enum class read_backend_policy : std::uint32_t {
  automatic = CUGEO_RASTER_READ_BACKEND_AUTO,
  native_tiff = CUGEO_RASTER_READ_BACKEND_NATIVE_TIFF,
};

struct read_policy {
  read_backend_policy selected_backend() const {
    if (backend != CUGEO_RASTER_READ_BACKEND_AUTO &&
        backend != CUGEO_RASTER_READ_BACKEND_NATIVE_TIFF) {
      detail::raise(error_code::invalid_argument,
                    "read policy backend is not public or qualified");
    }
    return static_cast<read_backend_policy>(backend);
  }

  read_policy &select_backend(read_backend_policy selected_backend) noexcept {
    backend = static_cast<std::uint32_t>(selected_backend);
    return *this;
  }

  std::uint32_t backend = CUGEO_RASTER_READ_BACKEND_AUTO;
  bool allow_sub_batches = true;
  std::uint32_t max_workers = 0;
  std::uint64_t memory_budget_bytes =
      CUGEO_RASTER_READ_DEFAULT_MEMORY_BUDGET_BYTES;

  cugeo_raster_read_policy_v1 native() const {
    if (backend != CUGEO_RASTER_READ_BACKEND_AUTO &&
        backend != CUGEO_RASTER_READ_BACKEND_NATIVE_TIFF) {
      detail::raise(error_code::invalid_argument,
                    "read policy backend is not public or qualified");
    }
    if (max_workers > 8) {
      detail::raise(error_code::invalid_argument,
                    "read policy max_workers must be zero or 1..8");
    }
    cugeo_raster_read_policy_v1 result{};
    result.abi_size = sizeof(result);
    result.backend = backend;
    result.allow_sub_batches = allow_sub_batches ? 1u : 0u;
    result.max_workers = max_workers;
    result.memory_budget_bytes = memory_budget_bytes;
    return result;
  }
};

using read_request_spec = cugeo_raster_read_request_spec_v1;
using read_request = cugeo_raster_read_request_v1;

template <typename T>
read_request_spec make_read_request_spec(
    std::uint64_t request_id, std::uint64_t image_index,
    const window &requested_window, const raster_view<T> &destination) {
  read_request_spec result{};
  result.abi_size = sizeof(result);
  result.request_id = request_id;
  result.image_index = image_index;
  result.window = requested_window.native();
  result.destination_sample_type = detail::native_sample_type<T>();
  result.destination_residency =
      static_cast<std::uint32_t>(destination.memory_residency);
  result.destination_width = detail::to_u64(destination.width);
  result.destination_height = detail::to_u64(destination.height);
  result.destination_bands = detail::to_u64(destination.bands);
  result.destination_row_stride_bytes =
      detail::to_u64(destination.row_stride_bytes);
  result.destination_pixel_stride_bytes =
      detail::to_u64(destination.pixel_stride_bytes);
  result.destination_band_stride_bytes =
      detail::to_u64(destination.band_stride_bytes);
  const std::size_t required = detail::checked_add(
      sizeof(typename std::remove_cv<T>::type),
      detail::checked_add(
          detail::checked_mul(destination.height - 1,
                              destination.row_stride_bytes,
                              "read request row extent overflows size_t"),
          detail::checked_add(
              detail::checked_mul(destination.width - 1,
                                  destination.pixel_stride_bytes,
                                  "read request pixel extent overflows size_t"),
              detail::checked_mul(destination.bands - 1,
                                  destination.band_stride_bytes,
                                  "read request band extent overflows size_t"),
              "read request extent overflows size_t"),
          "read request extent overflows size_t"),
      "read request extent overflows size_t");
  result.minimum_extent_bytes = detail::to_u64(required);
  return result;
}

template <typename T>
read_request make_read_request(std::uint64_t request_id,
                               std::uint64_t image_index,
                               const window &requested_window,
                               const raster_view<T> &destination) {
  static_assert(!std::is_const<T>::value,
                "read request destinations must be mutable");
  read_request result{};
  result.abi_size = sizeof(result);
  result.request_id = request_id;
  result.image_index = image_index;
  result.window = requested_window.native();
  result.destination = destination.native_read_view();
  return result;
}

static_assert(std::is_standard_layout<read_request_spec>::value,
              "read request specifications must remain native records");
static_assert(std::is_trivially_copyable<read_request_spec>::value,
              "read request specifications must remain native records");
static_assert(std::is_standard_layout<read_request>::value,
              "read requests must remain native records");
static_assert(std::is_trivially_copyable<read_request>::value,
              "read requests must remain native records");

class read_cancellation {
 public:
  read_cancellation() {
    cugeo_raster_read_batch_cancellation *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    const cugeo_raster_error_code code =
        cugeo_raster_read_batch_cancellation_create_v1(&raw, &native_error);
    handle_type owned(raw);
    detail::check(code, native_error, "creating read cancellation failed");
    if (!owned) {
      detail::raise(error_code::internal_error,
                    "cugeo-raster returned a null read cancellation");
    }
    handle_ = std::move(owned);
  }

  read_cancellation(read_cancellation &&) noexcept = default;
  read_cancellation &operator=(read_cancellation &&) noexcept = default;
  read_cancellation(const read_cancellation &) = delete;
  read_cancellation &operator=(const read_cancellation &) = delete;
  ~read_cancellation() noexcept = default;

  void cancel() {
    require_open();
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_read_batch_cancellation_cancel_v1(handle_.get(),
                                                              &native_error),
                  native_error, "cancelling reads failed");
  }

  void close() noexcept { handle_.reset(); }
  bool is_open() const noexcept { return handle_ != nullptr; }

 private:
  using handle_type = detail::unique_handle<
      cugeo_raster_read_batch_cancellation,
      cugeo_raster_read_batch_cancellation_release_v1>;

  void require_open() const {
    if (!handle_) {
      detail::raise(error_code::invalid_argument,
                    "read cancellation is closed");
    }
  }

  const cugeo_raster_read_batch_cancellation *native() const {
    require_open();
    return handle_.get();
  }

  handle_type handle_;
  friend class read_batch_plan;
  friend class dataset;
  friend class geolocation_plan;
};

struct read_batch_outcome {
  std::vector<read_result> results;
  read_batch_receipt receipt{};
};

class read_batch_error : public error {
 public:
  read_batch_error(error_code code, std::string message,
                   read_batch_outcome outcome)
      : error(code, std::move(message)), outcome_(std::move(outcome)) {}

  const read_batch_outcome &outcome() const noexcept { return outcome_; }

 private:
  read_batch_outcome outcome_;
};

/// Pending native point sampling. A lease can retain coordinate/output storage;
/// otherwise the caller retains both until close. Source handles may close.
class point_sample_execution final
    : public detail::retryable_destroy_async_owner<
          cugeo_raster_point_sample_execution, cugeo_raster_point_sample_query_v1,
          cugeo_raster_point_sample_wait_v1, cugeo_raster_point_sample_close_v1,
          std::uint32_t> {
 public:
  using owner = detail::retryable_destroy_async_owner<
      cugeo_raster_point_sample_execution, cugeo_raster_point_sample_query_v1,
      cugeo_raster_point_sample_wait_v1, cugeo_raster_point_sample_close_v1,
      std::uint32_t>;
  point_sample_execution(point_sample_execution &&) noexcept = default;
  point_sample_execution &operator=(point_sample_execution &&) noexcept = default;

  cugeo_raster_point_sample_receipt_v1 receipt() const {
    cugeo_raster_point_sample_receipt_v1 result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_point_sample_get_receipt_v1(
        require_open("point sample execution is closed"), &result, &error), error,
        "querying point sample receipt failed");
    return result;
  }

  static point_sample_execution submit(
      const cugeo_raster_dataset *tiff,
      const cugeo_raster_jpeg2000_source *jpeg2000,
      const cugeo_raster_point_sample_io_v1 &io,
      std::span<const std::uint32_t> indexes = {}, resource_lease lease = {}) {
    cugeo_raster_point_sample_execution *handle = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_point_sample_enqueue_v1(tiff, jpeg2000, &io,
        indexes.empty() ? nullptr : indexes.data(), indexes.size(), &handle, &error),
        error, "sampling native points failed");
    return point_sample_execution(handle, std::move(lease));
  }

 private:
  explicit point_sample_execution(cugeo_raster_point_sample_execution *handle,
                                 resource_lease lease) noexcept
      : owner(handle, std::move(lease)) {}
};

}  // namespace cugeo::raster

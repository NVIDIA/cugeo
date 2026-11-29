// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/raster/read.hpp>
#include <cugeo/raster/metadata.hpp>
#include <array>
#include <memory>
#include <cugeo/raster/memory.hpp>

namespace cugeo::raster {

namespace io::sentinel2 { class product; }

namespace io {

namespace jpeg2000 {

using info = cugeo_raster_jpeg2000_info_v1;
using prepare_receipt = cugeo_raster_jpeg2000_prepare_receipt_v1;
using execution_receipt = cugeo_raster_jpeg2000_execution_receipt_v1;
using affine_prepare_receipt = cugeo_raster_jpeg2000_affine_prepare_receipt_v1;
using affine_execution_receipt = cugeo_raster_jpeg2000_affine_execution_receipt_v1;

class pool;

class prepare_options final {
 public:
  prepare_options(cuda_context_ref context, cuda_stream_ref stream,
                  std::size_t maximum_compressed_bytes) {
    value_.abi_size = sizeof(value_);
    value_.backend_policy = CUGEO_RASTER_JPEG2000_BACKEND_DIRECT_NVJPEG2000;
    value_.context = context.native_handle();
    value_.stream = stream.native_handle();
    value_.max_compressed_bytes = detail::to_u64(maximum_compressed_bytes);
  }

  prepare_options(const prepare_options &) noexcept = default;
  prepare_options &operator=(const prepare_options &) noexcept = default;

  prepare_options &device_scratch(std::size_t capacity_bytes) noexcept {
    value_.device_scratch_kind = CUGEO_RASTER_JPEG2000_SCRATCH_EXPLICIT_CAPACITY;
    value_.device_scratch_capacity_bytes = detail::to_u64(capacity_bytes);
    return *this;
  }

  prepare_options &pinned_scratch(std::size_t capacity_bytes) noexcept {
    value_.pinned_scratch_kind = CUGEO_RASTER_JPEG2000_SCRATCH_EXPLICIT_CAPACITY;
    value_.pinned_scratch_capacity_bytes = detail::to_u64(capacity_bytes);
    return *this;
  }

  prepare_options &with_pool(const pool &owner);

  prepare_options &with_band_indexes(std::span<const std::uint32_t> indexes) {
    if (indexes.empty()) {
      detail::raise(error_code::invalid_argument,
                    "JPEG2000 band selection is empty");
    }
    indexes_ = std::make_shared<const std::vector<std::uint32_t>>(
        indexes.begin(), indexes.end());
    value_.band_indexes = indexes_->data();
    value_.band_index_count = indexes_->size();
    return *this;
  }

  [[nodiscard]] const cugeo_raster_jpeg2000_prepare_options_v1 &native()
      const noexcept {
    return value_;
  }

 private:
  std::shared_ptr<cugeo_raster_jpeg2000_pool> pool_;
  std::shared_ptr<const std::vector<std::uint32_t>> indexes_;
  cugeo_raster_jpeg2000_prepare_options_v1 value_{};
};

class selection final {
 public:
  explicit selection(std::uint32_t discard_levels) noexcept {
    value_.abi_size = sizeof(value_);
    value_.discard_levels = discard_levels;
  }

  selection(std::uint32_t discard_levels, const window &region) noexcept
      : selection(discard_levels) {
    value_.has_window = 1;
    value_.window_x = detail::to_u64(region.x());
    value_.window_y = detail::to_u64(region.y());
    value_.window_width = detail::to_u64(region.width());
    value_.window_height = detail::to_u64(region.height());
  }

  [[nodiscard]] const cugeo_raster_jpeg2000_selection_v1 &native()
      const noexcept {
    return value_;
  }

 private:
  cugeo_raster_jpeg2000_selection_v1 value_{};
};

class source final
    : public detail::retryable_destroy_owner<
          cugeo_raster_jpeg2000_source, cugeo_raster_jpeg2000_source_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_jpeg2000_source, cugeo_raster_jpeg2000_source_close_v1>;

  source() noexcept = default;
  cugeo_raster_file_source file_source() const {
    return {sizeof(cugeo_raster_file_source), CUGEO_RASTER_FILE_SOURCE_JPEG2000,
            owner::require_open("JPEG2000 source is closed")};
  }
  source(source &&) noexcept = default;
  source &operator=(source &&) noexcept = default;

  static source open(const std::string &path) {
    if (path.empty() || std::memchr(path.data(), '\0', path.size()) != nullptr) {
      detail::raise(error_code::invalid_argument,
                    "JPEG2000 path must be non-empty and contain no NUL");
    }
    cugeo_raster_jpeg2000_source *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_source_open_v1(
                      path.c_str(), &raw, &native_error),
                  native_error, "opening JPEG2000 source failed");
    return source(detail::require_created(
        raw, "cugeo-raster returned a null JPEG2000 source"));
  }

  point_sample_execution sample(
      const cugeo_raster_point_sample_io_v1 &io,
      std::span<const std::uint32_t> indexes = {}, resource_lease lease = {}) const {
    return point_sample_execution::submit(nullptr,
        require_open("JPEG2000 source is closed"), io, indexes, std::move(lease));
  }

  [[nodiscard]] info image_info() const {
    info value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_source_info_v1(
                      require_open("JPEG2000 source is closed"), &value,
                      &native_error),
                  native_error, "querying JPEG2000 source failed");
    return value;
  }

  [[nodiscard]] cugeo_raster_jpeg2000_record_cost record_cost() const {
    cugeo_raster_jpeg2000_record_cost result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_source_record_cost(
                      require_open("JPEG2000 source is closed"), &result, &error),
                  error, "querying retained JPEG2000 source records failed");
    return result;
  }

  [[nodiscard]] cugeo_raster_mask_source mask_source(std::uint64_t band) const {
    cugeo_raster_mask_source value{};
    value.abi_size = sizeof(value);
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_mask_source(
                      require_open("JPEG2000 source is closed"), band, &value,
                      &error),
                  error, "querying JPEG2000 mask source failed");
    return value;
  }

  [[nodiscard]] cugeo_raster_mask_sample_spec mask_sample_spec(
      const cugeo_raster_read_geometry_request &geometry, std::uint64_t band,
      std::uint32_t discard_levels = 0) const {
    cugeo_raster_mask_sample_spec value{};
    value.abi_size = sizeof(value);
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_mask_sample_spec(
                      require_open("JPEG2000 source is closed"), &geometry,
                      CUGEO_RASTER_NEAREST, discard_levels, band, &value, &error),
                  error, "querying JPEG2000 mask sampling failed");
    return value;
  }

  [[nodiscard]] cugeo_raster_mask_sample_spec coverage_sample_spec(
      const cugeo_raster_read_geometry_request &geometry,
      std::uint32_t discard_levels = 0) const {
    cugeo_raster_mask_sample_spec value{};
    value.abi_size = sizeof(value);
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_coverage_sample_spec(
                      require_open("JPEG2000 source is closed"), &geometry,
                      CUGEO_RASTER_NEAREST, discard_levels, &value, &error),
                  error, "querying JPEG2000 physical coverage failed");
    return value;
  }

  void admit_masks_cuda(const cugeo_raster_read_geometry_request &geometry,
                        std::uint64_t bands, bool dataset_mask, const cugeo_raster_native_raster_v1 &output,
                        const cugeo_raster_mask_cuda_options &options,
                        std::uint64_t max_compressed_bytes = 256U * 1024U * 1024U) const {
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_masks_cuda_admit(
                      require_open("JPEG2000 source is closed"), &geometry, bands, dataset_mask, max_compressed_bytes,
                      &output, &options, &error), error,
                  "validating JPEG2000 mask output failed");
  }

  /// Return ordinary metadata block (height, width), preserving physical info.
  [[nodiscard]] std::array<std::uint64_t, 2> block_shape() const {
    std::array<std::uint64_t, 2> value{};
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_source_get_block_shape(
                      require_open("JPEG2000 source is closed"), &value[0],
                      &value[1], &error),
                  error, "querying JPEG2000 block shape failed");
    return value;
  }

  [[nodiscard]] georeference georeference_info() const {
    georeference value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_source_georeference_v1(
                      require_open("JPEG2000 source is closed"), &value,
                      &native_error),
                  native_error, "querying JPEG2000 georeference failed");
    return value;
  }

  [[nodiscard]] metadata_catalog metadata() const {
    cugeo_raster_metadata *raw = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_source_get_metadata_v1(
                      require_open("JPEG2000 source is closed"), &raw, &error),
                  error, "querying JPEG2000 metadata failed");
    return detail::copy_metadata(raw);
  }

 private:
  friend class ::cugeo::raster::io::sentinel2::product;
  explicit source(cugeo_raster_jpeg2000_source *handle) noexcept : owner(handle) {}
};

class execution final
    : public detail::retryable_destroy_async_owner<
          cugeo_raster_jpeg2000_execution,
          cugeo_raster_jpeg2000_execution_query_v1,
          cugeo_raster_jpeg2000_execution_wait_v1,
          cugeo_raster_jpeg2000_execution_close_v1> {
 public:
  using owner = detail::retryable_destroy_async_owner<
      cugeo_raster_jpeg2000_execution, cugeo_raster_jpeg2000_execution_query_v1,
      cugeo_raster_jpeg2000_execution_wait_v1,
      cugeo_raster_jpeg2000_execution_close_v1>;

  execution() noexcept = default;
  execution(execution &&) noexcept = default;
  execution &operator=(execution &&) noexcept = default;

  [[nodiscard]] execution_receipt receipt() const {
    execution_receipt value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_execution_get_receipt_v1(
                      require_open("JPEG2000 execution is closed"), &value,
                      &native_error),
                  native_error, "querying JPEG2000 execution receipt failed");
    return value;
  }

 private:
  execution(cugeo_raster_jpeg2000_execution *handle,
            resource_lease lease = {}) noexcept
      : owner(handle, std::move(lease)) {}
  friend class prepared;
};

class prepared final
    : public detail::retryable_destroy_owner<
          cugeo_raster_jpeg2000_prepared, cugeo_raster_jpeg2000_prepared_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_jpeg2000_prepared, cugeo_raster_jpeg2000_prepared_close_v1>;

  prepared() noexcept = default;
  prepared(prepared &&) noexcept = default;
  prepared &operator=(prepared &&) noexcept = default;

  static prepared create(const source &input,
                         const prepare_options &options,
                         const memory_resource *device_resource = nullptr,
                         const memory_resource *pinned_resource = nullptr,
                         prepare_receipt *receipt = nullptr) {
    if (!input.is_open()) {
      detail::raise(error_code::invalid_argument,
                    "JPEG2000 source is closed");
    }
    if ((device_resource == nullptr) != (pinned_resource == nullptr) ||
        (device_resource != nullptr &&
         (device_resource->native_handle() == nullptr || pinned_resource->native_handle() == nullptr))) {
      detail::raise(error_code::invalid_argument, "JPEG2000 requires two open scratch resources");
    }
    prepare_receipt local{};
    if (receipt == nullptr) receipt = &local;
    receipt->abi_size = sizeof(*receipt);
    cugeo_raster_jpeg2000_prepared *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_prepare_device_v1(
                      input.native_handle(), &options.native(),
                      device_resource == nullptr ? nullptr : device_resource->native_handle(),
                      pinned_resource == nullptr ? nullptr : pinned_resource->native_handle(),
                      &raw, receipt,
                      &native_error),
                  native_error, "preparing direct JPEG2000 decode failed");
    return prepared(detail::require_created(
        raw, "cugeo-raster returned a null prepared JPEG2000 decoder"));
  }

  [[nodiscard]] prepare_receipt receipt() const {
    prepare_receipt value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_prepared_receipt_v1(
                      require_open("prepared JPEG2000 decoder is closed"),
                      &value, &native_error),
                  native_error, "querying JPEG2000 prepare receipt failed");
    return value;
  }

  /// Known payloads only; shared identities and excluded costs follow raster.h.
  [[nodiscard]] cugeo_raster_jpeg2000_record_cost record_cost(const source &input) const {
    if (!input.is_open()) detail::raise(error_code::invalid_argument, "JPEG2000 source is closed");
    cugeo_raster_jpeg2000_record_cost result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_prepared_record_cost(input.native_handle(),
        require_open("prepared JPEG2000 decoder is closed"), &result, &error), error,
        "querying JPEG2000 record cost failed");
    return result;
  }

  /// Project this native selection; coverage skips validity admission only.
  [[nodiscard]] cugeo_raster_mask_sample_spec mask_sample_spec(
      const source &input, const selection &requested, size_t band,
      bool coverage = false) const {
    if (!input.is_open()) detail::raise(error_code::invalid_argument, "JPEG2000 source is closed");
    cugeo_raster_mask_sample_spec result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_prepared_mask_sample_spec(
        input.native_handle(), require_open("prepared JPEG2000 decoder is closed"),
        &requested.native(), band, coverage ? 1U : 0U, &result, &error), error,
        "projecting prepared JPEG2000 validity failed");
    return result;
  }

  std::optional<execution> enqueue(const selection &requested,
                    const cugeo_raster_raster &destination, cuda_stream_ref stream,
                    bool wait_for_slot = false, resource_lease lease = {}) {
    for (;;) {
      execution_receipt submitted{};
      submitted.abi_size = sizeof(submitted);
      cugeo_raster_jpeg2000_execution *raw = nullptr;
      cugeo_raster_jpeg2000_batch_availability *available = nullptr;
      auto native_error = detail::error_record();
      detail::check(cugeo_raster_jpeg2000_prepared_enqueue_v1(
          require_open("prepared JPEG2000 decoder is closed"), stream.native_handle(),
          &requested.native(), &destination, &raw, &available, &submitted, &native_error),
          native_error, "enqueuing direct JPEG2000 decode failed");
      if (raw != nullptr) return execution(raw, std::move(lease));
      if (available == nullptr) detail::raise(error_code::internal_error, "missing JPEG2000 availability");
      const auto status = wait_for_slot
          ? cugeo_raster_jpeg2000_batch_availability_wait_v1(available, &native_error) : CUGEO_RASTER_SUCCESS;
      auto cleanup_error = detail::error_record();
      if (cugeo_raster_jpeg2000_batch_availability_close_v1(&available, &cleanup_error) != CUGEO_RASTER_SUCCESS)
        std::abort();
      detail::check(status, native_error, "waiting for JPEG2000 admission failed");
      if (!wait_for_slot) return std::nullopt;
    }
  }

 private:
  explicit prepared(cugeo_raster_jpeg2000_prepared *handle) noexcept
      : owner(handle) {}
};

class affine_execution final
    : public detail::retryable_destroy_owner<
          cugeo_raster_jpeg2000_affine_execution,
          cugeo_raster_jpeg2000_affine_execution_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_jpeg2000_affine_execution,
      cugeo_raster_jpeg2000_affine_execution_close_v1>;

  affine_execution() noexcept = default;
  affine_execution(affine_execution &&) noexcept = default;
  affine_execution &operator=(affine_execution &&) noexcept = default;

  bool query() {
    int complete = 0;
    receipt_.abi_size = sizeof(receipt_);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_affine_execution_query_v1(
                      require_open("JPEG2000 affine execution is closed"),
                      &complete, &receipt_, &native_error),
                  native_error, "querying JPEG2000 affine execution failed");
    return complete != 0;
  }

  const affine_execution_receipt &wait() {
    receipt_.abi_size = sizeof(receipt_);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_affine_execution_wait_v1(
                      require_open("JPEG2000 affine execution is closed"),
                      &receipt_, &native_error),
                  native_error, "waiting for JPEG2000 affine execution failed");
    return receipt_;
  }

  [[nodiscard]] affine_execution_receipt receipt() const {
    affine_execution_receipt value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_affine_execution_get_receipt_v1(
                      require_open("JPEG2000 affine execution is closed"),
                      &value, &native_error),
                  native_error,
                  "querying JPEG2000 affine execution receipt failed");
    return value;
  }

 private:
  affine_execution(cugeo_raster_jpeg2000_affine_execution *handle,
                   affine_execution_receipt receipt,
                   resource_lease lease = {}) noexcept
      : owner(handle, std::move(lease)), receipt_(receipt) {}

  affine_execution_receipt receipt_{};
  friend class affine_prepared;
};

class affine_prepared final
    : public detail::retryable_destroy_owner<
          cugeo_raster_jpeg2000_affine_prepared,
          cugeo_raster_jpeg2000_affine_prepared_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_jpeg2000_affine_prepared,
      cugeo_raster_jpeg2000_affine_prepared_close_v1>;

  affine_prepared() noexcept = default;
  affine_prepared(affine_prepared &&) noexcept = default;
  affine_prepared &operator=(affine_prepared &&) noexcept = default;

  static affine_prepared create(
      const source &input, const cugeo_raster_jpeg2000_affine_options_v1 &options,
      affine_prepare_receipt *receipt = nullptr) {
    if (!input.is_open()) {
      detail::raise(error_code::invalid_argument,
                    "JPEG2000 source is closed");
    }
    affine_prepare_receipt local{};
    if (receipt == nullptr) receipt = &local;
    receipt->abi_size = sizeof(*receipt);
    cugeo_raster_jpeg2000_affine_prepared *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_affine_prepare_device_v1(
                      input.native_handle(), &options, &raw, receipt,
                      &native_error),
                  native_error,
                  "preparing JPEG2000 decode-plus-affine failed");
    return affine_prepared(detail::require_created(
        raw, "cugeo-raster returned a null prepared JPEG2000 affine owner"));
  }

  static affine_prepared create_window(
      const source &input, const cugeo_raster_jpeg2000_window_options &options,
      affine_prepare_receipt *receipt = nullptr,
      const cugeo_raster_window *destination_window = nullptr) {
    if (!input.is_open()) detail::raise(error_code::invalid_argument, "JPEG2000 source is closed");
    affine_prepare_receipt local{};
    if (receipt == nullptr) receipt = &local;
    receipt->abi_size = sizeof(*receipt);
    cugeo_raster_jpeg2000_affine_prepared *raw = nullptr;
    auto native_error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_window_prepare_device(
        input.native_handle(), &options, destination_window, &raw, receipt, &native_error), native_error,
        "preparing JPEG2000 scalar window failed");
    return affine_prepared(detail::require_created(raw, "null prepared JPEG2000 window owner"));
  }

  [[nodiscard]] affine_prepare_receipt receipt() const {
    affine_prepare_receipt value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_affine_prepared_receipt_v1(
                      require_open("prepared JPEG2000 affine owner is closed"),
                      &value, &native_error),
                  native_error,
                  "querying JPEG2000 affine prepare receipt failed");
    return value;
  }

  /// Known payloads only; shared identities and excluded costs follow raster.h.
  [[nodiscard]] cugeo_raster_jpeg2000_record_cost record_cost(const source &input) const {
    if (!input.is_open()) detail::raise(error_code::invalid_argument, "JPEG2000 source is closed");
    cugeo_raster_jpeg2000_record_cost result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_affine_record_cost(input.native_handle(),
        require_open("prepared JPEG2000 affine owner is closed"), &result, &error), error,
        "querying JPEG2000 affine record cost failed");
    return result;
  }

  /// Project this actual nearest plan; no new read geometry is constructed.
  [[nodiscard]] cugeo_raster_mask_sample_spec mask_sample_spec(
      const source &input, size_t band, bool coverage = false) const {
    if (!input.is_open()) detail::raise(error_code::invalid_argument, "JPEG2000 source is closed");
    cugeo_raster_mask_sample_spec result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_affine_mask_sample_spec(
        input.native_handle(), require_open("prepared JPEG2000 affine owner is closed"),
        band, coverage ? 1U : 0U, &result, &error), error,
        "projecting prepared JPEG2000 affine validity failed");
    return result;
  }

  std::optional<affine_execution> enqueue(const cugeo_raster_decode_sampling_io &io,
                           cuda_stream_ref stream, bool wait_for_slot = false,
                           resource_lease lease = {}) {
    for (;;) {
      affine_execution_receipt submitted{};
      submitted.abi_size = sizeof(submitted);
      cugeo_raster_jpeg2000_affine_execution *raw = nullptr;
      cugeo_raster_jpeg2000_batch_availability *available = nullptr;
      auto native_error = detail::error_record();
      detail::check(cugeo_raster_jpeg2000_affine_prepared_enqueue_v1(
          require_open("prepared JPEG2000 affine owner is closed"), stream.native_handle(),
          &io, &raw, &available, &submitted, &native_error), native_error,
          "enqueuing JPEG2000 decode-plus-affine failed");
      if (raw != nullptr) return affine_execution(raw, submitted, std::move(lease));
      if (available == nullptr) detail::raise(error_code::internal_error, "missing JPEG2000 availability");
      const auto status = wait_for_slot
          ? cugeo_raster_jpeg2000_batch_availability_wait_v1(available, &native_error) : CUGEO_RASTER_SUCCESS;
      auto cleanup_error = detail::error_record();
      if (cugeo_raster_jpeg2000_batch_availability_close_v1(&available, &cleanup_error) != CUGEO_RASTER_SUCCESS)
        std::abort();
      detail::check(status, native_error, "waiting for JPEG2000 affine admission failed");
      if (!wait_for_slot) return std::nullopt;
    }
  }

 private:
  explicit affine_prepared(
      cugeo_raster_jpeg2000_affine_prepared *handle) noexcept
      : owner(handle) {}
};

static_assert(!std::is_copy_constructible_v<source>);
static_assert(!std::is_copy_constructible_v<prepared>);
static_assert(!std::is_copy_constructible_v<execution>);
static_assert(!std::is_copy_constructible_v<affine_prepared>);
static_assert(!std::is_copy_constructible_v<affine_execution>);

using pool_info = cugeo_raster_jpeg2000_pool_info_v1;

struct pool_options {
  cuda_context_ref context;
  const memory_resource &device;
  const memory_resource &pinned;
  const memory_admission *admission = nullptr;
  std::uint32_t decoder_lanes = 0;
  std::uint64_t arena_capacity_bytes = 0;

  cugeo_raster_jpeg2000_pool_options_v1 native() const noexcept {
    cugeo_raster_jpeg2000_pool_options_v1 value{};
    value.abi_size = sizeof(value);
    value.context = context.native_handle();
    value.device_resource = device.native_handle();
    value.pinned_resource = pinned.native_handle();
    value.admission = admission == nullptr ? nullptr : admission->native_handle();
    value.decoder_lanes = decoder_lanes;
    value.arena_capacity_bytes = arena_capacity_bytes;
    return value;
  }
};

class pending_batch final : public detail::retryable_destroy_owner<
    cugeo_raster_jpeg2000_batch, cugeo_raster_jpeg2000_batch_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<cugeo_raster_jpeg2000_batch,
      cugeo_raster_jpeg2000_batch_close_v1>;
  explicit pending_batch(cugeo_raster_jpeg2000_batch *value) noexcept : owner(value) {}
  bool query() const {
    int complete = 0;
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_batch_query_v1(require_open("JPEG2000 batch is closed"), &complete, &error), error, "query JPEG2000 batch");
    return complete != 0;
  }
  cugeo_raster_jpeg2000_batch_receipt_v1 complete() {
    cugeo_raster_jpeg2000_batch_receipt_v1 result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_batch_complete_v1(require_open("JPEG2000 batch is closed"), &result, &error), error, "complete JPEG2000 batch");
    return result;
  }
};

class batch_availability final : public detail::retryable_destroy_owner<
    cugeo_raster_jpeg2000_batch_availability, cugeo_raster_jpeg2000_batch_availability_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<cugeo_raster_jpeg2000_batch_availability,
      cugeo_raster_jpeg2000_batch_availability_close_v1>;
  explicit batch_availability(cugeo_raster_jpeg2000_batch_availability *value) noexcept : owner(value) {}
  void wait() const {
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_batch_availability_wait_v1(require_open("JPEG2000 availability is closed"), &error), error, "wait for JPEG2000 pool");
  }
};

struct batch_submission {
  std::optional<pending_batch> pending;
  std::optional<batch_availability> available;
};

class pool final : public detail::retryable_destroy_owner<
    cugeo_raster_jpeg2000_pool, cugeo_raster_jpeg2000_pool_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<cugeo_raster_jpeg2000_pool,
      cugeo_raster_jpeg2000_pool_close_v1>;
  pool(pool &&) noexcept = default;
  pool &operator=(pool &&) noexcept = default;
  static std::optional<pool> create(const pool_options &options) {
    auto value = options.native();
    std::uint32_t status = 0;
    cugeo_raster_jpeg2000_pool *raw = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_pool_create_v1(&value, &status, &raw, &error), error, "create JPEG2000 pool");
    return acquired(status, raw);
  }
  static void configure_default(const pool_options &options) {
    auto value = options.native();
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_default_pool_configure_v1(&value, &error), error, "configure default JPEG2000 pool");
  }
  /// Atomically constructs or shares the current context's default. Device
  /// scratch has no byte ceiling (SIZE_MAX in info) and 256 records. Pinned
  /// limits are 64 MiB and 128 records. Backing and decoder lanes grow on demand
  /// up to eight lanes per bank. Both
  /// banks can cache sixteen SDK slots under the aggregate limits. Configure to
  /// override. The borrowed context outlives every retained user; shutdown is terminal.
  static std::optional<pool> lookup_default() {
    std::uint32_t status = 0;
    cugeo_raster_jpeg2000_pool *raw = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_default_pool_lookup_v1(&status, &raw, &error), error, "lookup default JPEG2000 pool");
    return acquired(status, raw);
  }
  static pool lookup_default_wait() {
    cugeo_raster_jpeg2000_pool *raw = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_default_pool_lookup_wait_v1(&raw, &error), error, "wait for default JPEG2000 pool");
    return pool(detail::require_created(raw, "null default JPEG2000 pool"));
  }
  static void shutdown_default() {
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_default_pool_shutdown_v1(&error), error, "shutdown default JPEG2000 pool");
  }
  pool clone() const {
    cugeo_raster_jpeg2000_pool *raw = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_pool_clone_v1(require_open("JPEG2000 pool is closed"), &raw, &error), error, "clone JPEG2000 pool reference");
    return pool(detail::require_created(raw, "null JPEG2000 pool clone"));
  }
  pool_info info() const {
    pool_info value{};
    value.abi_size = sizeof(value);
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_pool_get_info_v1(require_open("JPEG2000 pool is closed"), &value, &error), error, "query JPEG2000 pool");
    return value;
  }
  memory_admission resolve_output_admission(std::optional<std::size_t> budget_bytes,
      std::size_t output_records, const memory_admission *requested_owner = nullptr) const {
    if (budget_bytes && *budget_bytes == 0)
      detail::raise(error_code::invalid_argument, "output budget must be positive");
    cugeo_raster_memory_admission *raw = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_pool_resolve_output_admission_v1(
        require_open("JPEG2000 pool is closed"), budget_bytes.value_or(0),
        requested_owner == nullptr ? nullptr : requested_owner->native_handle(),
        output_records, &raw, &error), error, "resolve JPEG2000 output admission");
    return memory_admission(raw);
  }
  void trim() const {
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_pool_trim_v1(require_open("JPEG2000 pool is closed"), &error), error, "trim JPEG2000 pool");
  }
  void shutdown() const {
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_pool_shutdown_v1(require_open("JPEG2000 pool is closed"), &error), error, "shutdown shared JPEG2000 acquisitions");
  }
  cugeo_raster_jpeg2000_batch_receipt_v1 read_many(const source &input,
      std::span<const cugeo_raster_window> windows,
      const cugeo_raster_jpeg2000_batch_output_v1 &output,
      const cugeo_raster_jpeg2000_batch_options_v1 &options) const {
    cugeo_raster_jpeg2000_batch_receipt_v1 result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_pool_read_many_device_v1(require_open("JPEG2000 pool is closed"), input.native_handle(), windows.data(), windows.size(), &output, &options, &result, &error), error, "read shared JPEG2000 batch");
    return result;
  }
  batch_submission submit(const source &input, std::span<const cugeo_raster_window> windows,
      const cugeo_raster_jpeg2000_batch_output_v1 &output,
      const cugeo_raster_jpeg2000_batch_options_v1 &options) const {
    cugeo_raster_jpeg2000_batch *pending = nullptr;
    cugeo_raster_jpeg2000_batch_availability *available = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_jpeg2000_pool_submit_many_device_v1(require_open("JPEG2000 pool is closed"), input.native_handle(), windows.data(), windows.size(), &output, &options, &pending, &available, &error), error, "submit shared JPEG2000 batch");
    batch_submission result;
    if (pending != nullptr) result.pending.emplace(pending);
    else if (available != nullptr) result.available.emplace(available);
    else detail::raise(error_code::internal_error, "missing JPEG2000 submission owner");
    return result;
  }
 private:
  explicit pool(cugeo_raster_jpeg2000_pool *value) noexcept : owner(value) {}
  static std::optional<pool> acquired(std::uint32_t status, cugeo_raster_jpeg2000_pool *raw) {
    if (status == CUGEO_RASTER_MEMORY_ADMISSION_WOULD_BLOCK && raw == nullptr) return std::nullopt;
    if (status != CUGEO_RASTER_MEMORY_ADMISSION_ACQUIRED || raw == nullptr)
      detail::raise(error_code::internal_error, "invalid JPEG2000 acquisition result");
    return pool(raw);
  }
};

inline prepare_options &prepare_options::with_pool(const pool &owner) {
  cugeo_raster_jpeg2000_pool *raw = nullptr;
  auto error = detail::error_record();
  detail::check(cugeo_raster_jpeg2000_pool_clone_v1(owner.native_handle(), &raw, &error), error,
                "retain JPEG2000 preparation pool");
  pool_.reset(raw, cugeo_raster_jpeg2000_pool_release);
  value_.pool = pool_.get();
  return *this;
}

}  // namespace jpeg2000


namespace sentinel2 {



/** Catalog epsg is valid only when has_epsg is set. */
using info = cugeo_raster_sentinel2_info_v1;
using band_descriptor = cugeo_raster_sentinel2_band_descriptor_v1;
/** Read epsg, transform and quantification only when their respective
 * has_epsg, has_transform and has_quantification indicators are set. */
using band_metadata = cugeo_raster_sentinel2_band_metadata_v1;

enum class asset_kind : std::uint32_t {
  tci = CUGEO_RASTER_SENTINEL2_ASSET_TCI,
  scl = CUGEO_RASTER_SENTINEL2_ASSET_SCL,
  cloud_probability = CUGEO_RASTER_SENTINEL2_ASSET_CLOUD_PROBABILITY,
  snow_probability = CUGEO_RASTER_SENTINEL2_ASSET_SNOW_PROBABILITY,
  aot = CUGEO_RASTER_SENTINEL2_ASSET_AOT,
  wvp = CUGEO_RASTER_SENTINEL2_ASSET_WVP,
};

struct asset_descriptor {
  asset_kind kind;
  std::uint32_t resolution_metres;
  std::string relative_path;
  bool present;
};

struct asset_view {
  jpeg2000::source source;
  cugeo_raster_sentinel2_asset_metadata_v1 metadata{};
  metadata_catalog details;
};

struct band_view {
  jpeg2000::source source;
  band_metadata metadata{};
};

struct subdataset_id {
  cugeo_raster_sentinel2_level_v1 level;
  cugeo_raster_sentinel2_subdataset_selector selector;
  std::uint32_t epsg;
  std::string xml_path;
};

class reader final
    : public detail::retryable_destroy_owner<
          cugeo_raster_sentinel2_reader, cugeo_raster_sentinel2_reader_close_v1> {
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_sentinel2_reader, cugeo_raster_sentinel2_reader_close_v1>;
  friend class product;
  friend class subdataset;
  explicit reader(cugeo_raster_sentinel2_reader *handle) noexcept : owner(handle) {}

 public:
  [[nodiscard]] band_metadata band(std::size_t index) const {
    band_metadata result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_reader_band_v1(
                      require_open("Sentinel-2 reader is closed"), index,
                      &result, &error), error, "query Sentinel-2 reader band");
    return result;
  }

  [[nodiscard]] cugeo_raster_jpeg2000_batch_receipt_v1 read_many(
      std::span<const cugeo_raster_window> windows,
      const cugeo_raster_jpeg2000_batch_output_v1 &output,
      const cugeo_raster_jpeg2000_batch_options_v1 &options,
      const jpeg2000::pool *session = nullptr) const {
    cugeo_raster_jpeg2000_batch_receipt_v1 result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    if (session != nullptr && session->native_handle() == nullptr) {
      detail::raise(error_code::invalid_argument, "JPEG2000 session is closed");
    }
    detail::check(cugeo_raster_sentinel2_reader_read_many_v1(
                      require_open("Sentinel-2 reader is closed"), windows.data(),
                      windows.size(), &output, &options,
                      session == nullptr ? nullptr : session->native_handle(),
                      &result, &error), error, "read Sentinel-2 windows");
    return result;
  }
};

class subdataset final
    : public detail::retryable_destroy_owner<
          cugeo_raster_sentinel2_subdataset, cugeo_raster_sentinel2_subdataset_close_v1> {
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_sentinel2_subdataset, cugeo_raster_sentinel2_subdataset_close_v1>;
  explicit subdataset(cugeo_raster_sentinel2_subdataset *handle) noexcept : owner(handle) {}

 public:
  [[nodiscard]] static subdataset open(const subdataset_id &id) {
    if (id.xml_path.find('\0') != std::string::npos) {
      detail::raise(error_code::invalid_argument, "SAFE XML path contains NUL");
    }
    cugeo_raster_sentinel2_subdataset_id_v1 native{
        sizeof(native), 0, id.level, id.selector, id.epsg, 0,
    };
    cugeo_raster_sentinel2_subdataset *raw = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_subdataset_open_v1(
                      &native, id.xml_path.c_str(), &raw, &error),
                  error, "open SAFE subdataset");
    return subdataset(detail::require_created(raw, "null SAFE subdataset"));
  }

  [[nodiscard]] cugeo_raster_sentinel2_subdataset_info_v1 info() const {
    cugeo_raster_sentinel2_subdataset_info_v1 result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_subdataset_get_info_v1(
                      require_open("SAFE subdataset is closed"), &result, &error),
                  error, "query SAFE subdataset");
    return result;
  }

  [[nodiscard]] std::string processing_baseline() const {
    const auto *handle = require_open("SAFE subdataset is closed");
    return detail::copy_native_string(
        [handle](char *buffer, std::size_t capacity, std::size_t *required,
                 cugeo_raster_error *error) {
          return cugeo_raster_sentinel2_subdataset_get_processing_baseline_v1(
              handle, buffer, capacity, required, error);
        }, "query SAFE subdataset processing baseline");
  }

  [[nodiscard]] metadata_catalog metadata() const {
    cugeo_raster_metadata *raw = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_subdataset_get_metadata_v1(
                      require_open("SAFE subdataset is closed"), &raw, &error),
                  error, "query SAFE subdataset metadata");
    return detail::copy_metadata(raw);
  }

  [[nodiscard]] reader select_bands(std::span<const std::size_t> indexes) const {
    cugeo_raster_sentinel2_reader *raw = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_subdataset_select_bands_v1(
                      require_open("SAFE subdataset is closed"), indexes.data(),
                      indexes.size(), &raw, &error), error, "select SAFE subdataset bands");
    return reader(detail::require_created(raw, "null SAFE reader"));
  }
};

class product final
    : public detail::retryable_destroy_owner<
          cugeo_raster_sentinel2_product, cugeo_raster_sentinel2_product_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_sentinel2_product, cugeo_raster_sentinel2_product_close_v1>;

  product() noexcept = default;
  product(product &&) noexcept = default;
  product &operator=(product &&) noexcept = default;

  static product open(const std::string &path) {
    if (path.empty() || std::memchr(path.data(), '\0', path.size()) != nullptr) {
      detail::raise(error_code::invalid_argument,
                    "Sentinel-2 path must be non-empty and contain no NUL");
    }
    cugeo_raster_sentinel2_product *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_product_open_v1(path.c_str(), &raw,
                                                      &native_error),
                  native_error, "opening Sentinel-2 product failed");
    return product(detail::require_created(
        raw, "cugeo-raster returned a null Sentinel-2 product"));
  }

  [[nodiscard]] info product_info() const {
    info value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_product_info_v1(
                      require_open("Sentinel-2 product is closed"), &value,
                      &native_error),
                  native_error, "querying Sentinel-2 product failed");
    return value;
  }

  [[nodiscard]] metadata_catalog metadata() const {
    cugeo_raster_metadata *raw = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_product_get_metadata_v1(
                      require_open("Sentinel-2 product is closed"), &raw, &error),
                  error, "querying Sentinel-2 metadata failed");
    return detail::copy_metadata(raw);
  }

  [[nodiscard]] std::vector<band_descriptor> bands() const {
    const auto *handle = require_open("Sentinel-2 product is closed");
    std::size_t required = 0;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_product_get_bands_v1(
                      handle, nullptr, 0, &required, &native_error),
                  native_error, "querying Sentinel-2 bands failed");
    std::vector<band_descriptor> result(required);
    for (auto &band : result) {
      band.abi_size = sizeof(band);
    }
    native_error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_product_get_bands_v1(
                      handle, result.data(), result.size(), &required,
                      &native_error),
                  native_error, "querying Sentinel-2 bands failed");
    return result;
  }

  [[nodiscard]] std::string root() const {
    const auto *handle = require_open("Sentinel-2 product is closed");
    return detail::copy_native_string(
        [handle](char *buffer, std::size_t capacity, std::size_t *required,
                 cugeo_raster_error *error) {
          return cugeo_raster_sentinel2_product_get_root_v1(
              handle, buffer, capacity, required, error);
        },
        "querying Sentinel-2 product root failed");
  }

  [[nodiscard]] std::string band_path(std::size_t index) const {
    const auto *handle = require_open("Sentinel-2 product is closed");
    return detail::copy_native_string(
        [handle, index](char *buffer, std::size_t capacity,
                        std::size_t *required, cugeo_raster_error *error) {
          return cugeo_raster_sentinel2_product_get_band_path_v1(
              handle, index, buffer, capacity, required, error);
        },
        "querying Sentinel-2 band path failed");
  }

  [[nodiscard]] std::string processing_baseline() const {
    const auto *handle = require_open("Sentinel-2 product is closed");
    return detail::copy_native_string(
        [handle](char *buffer, std::size_t capacity, std::size_t *required,
                 cugeo_raster_error *error) {
          return cugeo_raster_sentinel2_product_get_processing_baseline_v1(
              handle, buffer, capacity, required, error);
        },
        "querying Sentinel-2 product processing baseline failed");
  }

  [[nodiscard]] std::string source_text(const std::string &key) const {
    if (std::memchr(key.data(), '\0', key.size()) != nullptr) {
      detail::raise(error_code::invalid_argument, "Sentinel-2 source key contains NUL");
    }
    const auto *handle = require_open("Sentinel-2 product is closed");
    return detail::copy_native_string(
        [handle, &key](char *buffer, std::size_t capacity, std::size_t *required,
                       cugeo_raster_error *error) {
          return cugeo_raster_sentinel2_product_get_source_text_v1(
              handle, key.c_str(), buffer, capacity, required, error);
        }, "querying Sentinel-2 source text failed");
  }

  /* resolution_metres == 0 selects the band's only referenced resolution. */
  [[nodiscard]] band_view open_band(const std::string &name,
                                    std::uint32_t resolution_metres = 0) const {
    if (std::memchr(name.data(), '\0', name.size()) != nullptr) {
      detail::raise(error_code::invalid_argument,
                    "Sentinel-2 band name must contain no NUL");
    }
    band_view view;
    view.metadata.abi_size = sizeof(view.metadata);
    cugeo_raster_jpeg2000_source *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_product_open_band_v1(
                      require_open("Sentinel-2 product is closed"),
                      name.c_str(), resolution_metres, &view.metadata, &raw,
                      &native_error),
                  native_error, "opening Sentinel-2 band failed");
    view.source = jpeg2000::source(detail::require_created(
        raw, "cugeo-raster returned a null Sentinel-2 band source"));
    return view;
  }

  [[nodiscard]] std::vector<asset_descriptor> assets() const {
    const auto *handle = require_open("Sentinel-2 product is closed");
    std::size_t count = 0;
    auto error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_product_asset_count_v1(handle, &count, &error),
                  error, "count Sentinel-2 auxiliary images");
    std::vector<asset_descriptor> result;
    result.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
      cugeo_raster_sentinel2_asset_descriptor_v1 descriptor{};
      descriptor.abi_size = sizeof(descriptor);
      auto path = detail::copy_native_string(
          [handle, index, &descriptor](char *buffer, std::size_t capacity,
                                       std::size_t *required, cugeo_raster_error *native_error) {
            return cugeo_raster_sentinel2_product_get_asset_v1(
                handle, index, &descriptor, buffer, capacity, required, native_error);
          }, "query Sentinel-2 auxiliary image");
      result.push_back({static_cast<asset_kind>(descriptor.kind),
                        descriptor.resolution_metres, std::move(path),
                        descriptor.present != 0});
    }
    return result;
  }

  [[nodiscard]] asset_view open_asset(asset_kind kind,
                                      std::uint32_t resolution_metres = 0) const {
    asset_view view;
    view.metadata.abi_size = sizeof(view.metadata);
    cugeo_raster_jpeg2000_source *raw = nullptr;
    cugeo_raster_metadata *details = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_product_open_asset(
                      require_open("Sentinel-2 product is closed"),
                      static_cast<std::uint32_t>(kind), resolution_metres,
                      &view.metadata, &raw, &details, &error),
                  error, "open Sentinel-2 auxiliary image");
    view.source = jpeg2000::source(detail::require_created(
        raw, "cugeo-raster returned a null Sentinel-2 auxiliary source"));
    view.details = detail::copy_metadata(details);
    return view;
  }

  [[nodiscard]] std::vector<subdataset_id> subdatasets() const {
    const auto *handle = require_open("Sentinel-2 product is closed");
    std::size_t count = 0;
    auto error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_product_subdataset_count_v1(
                      handle, &count, &error), error, "count SAFE subdatasets");
    std::vector<subdataset_id> result;
    result.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
      cugeo_raster_sentinel2_subdataset_id_v1 id{};
      id.abi_size = sizeof(id);
      auto path = detail::copy_native_string(
          [handle, index, &id](char *buffer, std::size_t capacity, std::size_t *required,
                               cugeo_raster_error *native_error) {
            return cugeo_raster_sentinel2_product_get_subdataset_v1(
                handle, index, &id, buffer, capacity, required, native_error);
          }, "query SAFE subdataset");
      result.push_back({static_cast<cugeo_raster_sentinel2_level_v1>(id.level),
                        static_cast<cugeo_raster_sentinel2_subdataset_selector>(id.selector),
                        id.epsg, std::move(path)});
    }
    return result;
  }

  [[nodiscard]] reader open_bands(std::span<const std::string> names,
                                  std::uint32_t resolution_metres = 0) const {
    std::vector<const char *> inputs;
    inputs.reserve(names.size());
    for (const auto &name : names) {
      if (name.find('\0') != std::string::npos) {
        detail::raise(error_code::invalid_argument, "Sentinel-2 band name contains NUL");
      }
      inputs.push_back(name.c_str());
    }
    cugeo_raster_sentinel2_reader *raw = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_sentinel2_product_open_bands_v1(
                      require_open("Sentinel-2 product is closed"), inputs.data(),
                      inputs.size(), resolution_metres, &raw, &error),
                  error, "open Sentinel-2 spectral selection");
    return reader(detail::require_created(raw, "cugeo-raster returned a null Sentinel-2 reader"));
  }

 private:
  explicit product(cugeo_raster_sentinel2_product *handle) noexcept
      : owner(handle) {}
};

}  // namespace sentinel2

}  // namespace io

}  // namespace cugeo::raster

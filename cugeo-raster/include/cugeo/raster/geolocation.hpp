// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/raster/warp.hpp>
#include <cugeo/raster/memory.hpp>
#include <cugeo/raster/reproject.hpp>

namespace cugeo::raster {
namespace extensions::sentinel2 { class physical_grid; }

/// Describe native Float32/64 coordinate bytes without dereferencing them.
/// Dimensions/strides are HW bytes; separable axes use height1. Retain readable,
/// immutable-after-production storage through every consuming completion.
template <typename T>
cugeo_raster_geolocation_field geolocation_field(
    const T *data, std::size_t extent_bytes, std::size_t width, std::size_t height,
    std::size_t row_stride_bytes, std::size_t column_stride_bytes,
    residency memory_residency = residency::host) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  return {sizeof(cugeo_raster_geolocation_field), std::is_same_v<T, float> ? 0U : 1U,
          static_cast<std::uint32_t>(memory_residency), 0, data, extent_bytes,
          width, height, row_stride_bytes, column_stride_bytes};
}

/// Thread/process-affine execution. Close drains before borrowed leases end.
/// Query observes device completion; wait also checks native resource reports.
class geolocation_execution : public detail::retryable_destroy_async_owner<
    cugeo_raster_geolocation_execution, cugeo_raster_geolocation_execution_query,
    cugeo_raster_geolocation_execution_wait, cugeo_raster_geolocation_execution_close> {
  using owner = detail::retryable_destroy_async_owner<cugeo_raster_geolocation_execution,
      cugeo_raster_geolocation_execution_query, cugeo_raster_geolocation_execution_wait,
      cugeo_raster_geolocation_execution_close>;
 public:
  geolocation_execution(geolocation_execution &&) noexcept = default;
  geolocation_execution &operator=(geolocation_execution &&) noexcept = default;
  ~geolocation_execution() noexcept {
    try { close(); } catch (...) { std::terminate(); }
  }
  void close() {
    owner::close();
    fields_ = {};
  }
  cugeo_raster_compute_receipt_v1 receipt() const {
    cugeo_raster_compute_receipt_v1 value{};
    value.abi_size = sizeof(value);
    auto error = detail::error_record();
    detail::check(cugeo_raster_geolocation_execution_receipt(
        owner::require_open("geolocation execution is closed"), &value, &error),
        error, "geolocation receipt failed");
    return value;
  }
 private:
  friend class geolocation_prepared;
  geolocation_execution(cugeo_raster_geolocation_execution *handle,
                        resource_lease fields, resource_lease buffers) noexcept
      : owner(handle, std::move(buffers)), fields_(std::move(fields)) {}
  resource_lease fields_;
};

/// Context-bound bounded native workspace; one live execution per preparation.
class geolocation_prepared : public detail::retryable_destroy_owner<
    cugeo_raster_geolocation_prepared, cugeo_raster_geolocation_prepared_close> {
  using owner = detail::retryable_destroy_owner<cugeo_raster_geolocation_prepared,
      cugeo_raster_geolocation_prepared_close>;
 public:
  geolocation_prepared(geolocation_prepared &&) noexcept = default;
  geolocation_prepared &operator=(geolocation_prepared &&) noexcept = default;
  void close() { owner::close(); fields_ = {}; }
  std::string memory() const {
    return detail::copy_native_string([&](char *buffer, std::size_t capacity,
        std::size_t *required, cugeo_raster_error *error) {
      return cugeo_raster_geolocation_prepared_memory(
          owner::require_open("geolocation preparation is closed"), buffer, capacity, required, error);
    }, "geolocation memory facts failed");
  }
  geolocation_execution enqueue(const cugeo_raster_warp_io &io,
      cuda_stream_ref stream, std::span<const std::uintptr_t> producer_events = {},
      resource_lease buffers = {}) const {
    cugeo_raster_geolocation_execution *handle = nullptr;
    auto error = detail::error_record();
    const auto code = cugeo_raster_geolocation_enqueue_cuda(
        owner::require_open("geolocation preparation is closed"), &io, stream.native_handle(),
        producer_events.data(), producer_events.size(), &handle, &error);
    geolocation_execution result(handle, fields_, std::move(buffers));
    detail::check(code, error, "geolocation enqueue failed");
    return result;
  }
 private:
  friend class geolocation_plan;
  geolocation_prepared(cugeo_raster_geolocation_prepared *handle, resource_lease fields) noexcept
      : owner(handle, fields), fields_(std::move(fields)) {}
  resource_lease fields_;
};

class geolocation_plan : public detail::retryable_destroy_owner<
    cugeo_raster_geolocation_plan, cugeo_raster_geolocation_plan_close> {
  using owner = detail::retryable_destroy_owner<cugeo_raster_geolocation_plan,
      cugeo_raster_geolocation_plan_close>;
 public:
  geolocation_plan(geolocation_plan &&) noexcept = default;
  geolocation_plan &operator=(geolocation_plan &&) noexcept = default;
  void close() { owner::close(); fields_ = {}; }
  std::size_t retained_host_bytes() const {
    owner::require_open("geolocation plan is closed");
    return retained_host_bytes_;
  }
  template<class Source>
  file_warp_execution file(const Source &source,
      const cugeo_raster_file_warp_options &options, const cugeo_raster_warp_io &io,
      cuda_stream_ref stream, std::optional<std::span<const std::uint32_t>> indexes = std::nullopt,
      std::optional<std::size_t> retained_output_bytes = std::nullopt,
      std::span<const std::uintptr_t> producer_events = {}, resource_lease buffers = {},
      std::size_t image_index = 0, const read_cancellation *cancellation = nullptr) const {
    if (indexes && indexes->empty()) detail::raise(error_code::invalid_argument,"file indexes are empty");
    cugeo_raster_file_warp_execution *handle = nullptr;
    auto error = detail::error_record();
    const auto input = source.file_source();
    const auto code = cugeo_raster_geolocation_file_warp_cuda(
        owner::require_open("geolocation plan is closed"), &input, image_index,
        indexes ? indexes->data() : nullptr, indexes ? indexes->size() : 0, &options, &io,
        retained_output_bytes ? 1U : 0U, retained_output_bytes.value_or(0),
        cancellation ? cancellation->native() : nullptr, stream.native_handle(),
        producer_events.data(), producer_events.size(), &handle, &error);
    file_warp_execution result(handle, fields_, std::move(buffers));
    detail::check(code, error, "geolocation file warp failed");
    return result;
  }
  geolocation_prepared prepare(cuda_context_ref context, cuda_stream_ref stream,
      std::size_t maximum_pixels, std::size_t workspace_budget_bytes = 0) const {
    cugeo_raster_geolocation_prepared *handle = nullptr;
    auto error = detail::error_record();
    const auto code = cugeo_raster_geolocation_prepare_cuda(
        owner::require_open("geolocation plan is closed"), context.native_handle(), maximum_pixels,
        workspace_budget_bytes, stream.native_handle(), &handle, &error);
    geolocation_prepared result(handle, fields_);
    detail::check(code, error, "geolocation preparation failed");
    return result;
  }
 private:
  friend class geolocation_grid;
  geolocation_plan(cugeo_raster_geolocation_plan *handle, resource_lease fields,
                   std::size_t retained_host_bytes) noexcept
      : owner(handle, fields), fields_(std::move(fields)), retained_host_bytes_(retained_host_bytes) {}
  resource_lease fields_;
  std::size_t retained_host_bytes_;
};

/// Borrowed dense/separable registration and full CRS, without a node scan.
/// Every method, move consumer, close and destructor stays on the creating
/// thread/process. Leases are optional; unleased arrays remain caller-owned.
class geolocation_grid : public detail::retryable_destroy_owner<
    cugeo_raster_geolocation_grid, cugeo_raster_geolocation_grid_close> {
  using owner = detail::retryable_destroy_owner<cugeo_raster_geolocation_grid,
      cugeo_raster_geolocation_grid_close>;
 public:
  geolocation_grid(geolocation_grid &&) noexcept = default;
  geolocation_grid &operator=(geolocation_grid &&) noexcept = default;
  static geolocation_grid create(const cugeo_raster_geolocation_options &options,
                                resource_lease fields = {}) {
    cugeo_raster_geolocation_grid *handle = nullptr;
    auto error = detail::error_record();
    std::size_t retained = 0;
    const auto code = cugeo_raster_geolocation_grid_create(&options, &handle, &retained, &error);
    geolocation_grid result(handle, std::move(fields), retained);
    detail::check(code, error, "geolocation admission failed");
    return result;
  }
  /// Requested native admitted metadata/handle payload; zero is uncapped.
  std::size_t retained_host_bytes() const {
    owner::require_open("geolocation grid is closed");
    return retained_host_bytes_;
  }
  static geolocation_grid from_pair(cugeo_raster_geolocation_field x,
      cugeo_raster_geolocation_field y, std::size_t source_width,
      std::size_t source_height, const char *crs, resource_lease fields = {}) {
    cugeo_raster_geolocation_options options{};
    options.abi_size = sizeof(options); options.form = 2;
    options.source_width = source_width; options.source_height = source_height;
    options.x = x; options.y = y; options.crs = crs;
    return create(options, std::move(fields));
  }
  void close() { owner::close(); fields_ = {}; }
  std::string metadata() const {
    return detail::copy_native_string([&](char *buffer, std::size_t capacity,
        std::size_t *required, cugeo_raster_error *error) {
      return cugeo_raster_geolocation_grid_metadata(
          owner::require_open("geolocation grid is closed"), buffer, capacity, required, error);
    }, "geolocation metadata failed");
  }
  cugeo_raster_grid suggested_output(const char *destination_crs,
      cuda_context_ref context, cuda_stream_ref stream, const grid_override &request = {},
      const cugeo_raster_geolocation_planning_options &options = {
          sizeof(cugeo_raster_geolocation_planning_options), 0, 0, 0, 0, 0, 0},
      std::span<const std::uintptr_t> producer_events = {},
      cugeo_raster_geolocation_planning_receipt *receipt = nullptr) const {
    cugeo_raster_grid output{}; output.abi_size = sizeof(output);
    auto error = detail::error_record();
    detail::check(cugeo_raster_geolocation_grid_suggested_output(
        owner::require_open("geolocation grid is closed"), destination_crs, &request.native(),
        context.native_handle(), stream.native_handle(), &options,
        producer_events.data(), producer_events.size(), &output, receipt, &error),
        error, "geolocation geometry suggestion failed");
    return output;
  }
  geolocation_plan plan(const cugeo_raster_geolocation_plan_options &options) const {
    cugeo_raster_geolocation_plan *handle = nullptr;
    std::size_t retained_host_bytes = 0;
    auto error = detail::error_record();
    const auto code = cugeo_raster_geolocation_plan_create(
        owner::require_open("geolocation grid is closed"), &options, &handle, &retained_host_bytes, &error);
    geolocation_plan result(handle, fields_, retained_host_bytes);
    detail::check(code, error, "geolocation plan creation failed");
    return result;
  }
 private:
  geolocation_grid(cugeo_raster_geolocation_grid *handle, resource_lease fields,
                   std::size_t retained_host_bytes) noexcept
      : owner(handle, fields), fields_(std::move(fields)), retained_host_bytes_(retained_host_bytes) {}
  friend class extensions::sentinel2::physical_grid;
  resource_lease fields_;
  std::size_t retained_host_bytes_;
};

}  // namespace cugeo::raster

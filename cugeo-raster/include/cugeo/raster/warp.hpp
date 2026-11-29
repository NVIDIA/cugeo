// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/raster/buffers.hpp>

namespace cugeo::raster {

/// Apply a native-order affine to equally sized host row/column vectors.
/// Offsets are in pixels, before mapping. Results own their X/Y storage.
/// Native numerical errors throw; no extent, CRS or CUDA context is required.
inline std::pair<std::vector<double>, std::vector<double>> affine_xy(
    const std::array<double, 6> &transform, std::span<const double> rows,
    std::span<const double> columns, double column_offset = 0.5,
    double row_offset = 0.5) {
  if (rows.size() != columns.size()) {
    throw std::invalid_argument("affine row/column lengths differ");
  }
  std::pair<std::vector<double>, std::vector<double>> result{
      std::vector<double>(rows.size()), std::vector<double>(rows.size())};
  auto error = detail::error_record();
  detail::check(cugeo_raster_affine_xy(transform.data(), rows.data(), columns.data(),
      rows.size(), column_offset, row_offset, result.first.data(), result.second.data(), &error),
      error, "affine coordinate evaluation failed");
  return result;
}

/// Continuous or exact-floored inverse (row,column), without an integer bound.
/// Native inverse admission and errors apply; completes on the host.
inline std::pair<double, double> affine_rowcol(
    const std::array<double, 6> &transform, double x, double y, bool floor = true) {
  std::pair<double, double> result{};
  auto error = detail::error_record();
  detail::check(cugeo_raster_affine_rowcol(transform.data(), x, y, floor ? 1U : 0U,
      &result.first, &result.second, &error), error, "affine inverse evaluation failed");
  return result;
}

/// Override the completed suggestion's resolution or dimensions.
class grid_override {
 public:
  grid_override() { value_.abi_size = sizeof(value_); }
  static grid_override resolution(double xres, double yres) {
    grid_override result;
    result.value_.kind = CUGEO_RASTER_GRID_OVERRIDE_RESOLUTION;
    result.value_.resolution[0] = xres;
    result.value_.resolution[1] = yres;
    return result;
  }
  static grid_override dimensions(std::size_t width, std::size_t height) {
    grid_override result;
    result.value_.kind = CUGEO_RASTER_GRID_OVERRIDE_DIMENSIONS;
    result.value_.width = width;
    result.value_.height = height;
    return result;
  }
  const cugeo_raster_grid_override &native() const noexcept { return value_; }
 private:
  cugeo_raster_grid_override value_{};
};

/// Suggest a grid from a planning affine using the retained coordinate owner.
inline cugeo_raster_grid suggested_output(
    const cugeo_raster_grid &source, bool use_bounds_proxy, const char *source_crs,
    const char *target_crs, const grid_override &request = {}) {
  cugeo_raster_grid output{};
  output.abi_size = sizeof(output);
  auto error = detail::error_record();
  detail::check(cugeo_raster_suggested_output(&source, use_bounds_proxy ? 1U : 0U, source_crs, target_crs,
                                             &request.native(), &output, &error),
                error, "suggesting output failed");
  return output;
}

/// Build the bounds proxy natively and return its suggested corner grid.
inline cugeo_raster_grid calculate_default_transform(
    const char *source_crs, const char *target_crs,
    std::size_t width, std::size_t height, const std::array<double, 4> &bounds,
    const grid_override &request = {}) {
  cugeo_raster_grid output{};
  output.abi_size = sizeof(output);
  auto error = detail::error_record();
  detail::check(cugeo_raster_calculate_default_transform(width, height, bounds.data(),
                source_crs, target_crs, &request.native(), &output, &error), error,
                "calculating default transform failed");
  return output;
}

/// Align a north-up grid outward in its axis units; completes on the host.
inline cugeo_raster_grid aligned_target(const cugeo_raster_grid &source,
                                       double xres, double yres) {
  cugeo_raster_grid output{};
  output.abi_size = sizeof(output);
  auto error = detail::error_record();
  detail::check(cugeo_raster_aligned_target(&source, xres, yres, &output, &error),
                error, "aligning target failed");
  return output;
}

/// Densified edge envelope in target traditional X/Y units; no image access.
inline std::array<double, 4> transform_bounds(
    const char *source_crs, const char *target_crs,
    const std::array<double, 4> &bounds, std::size_t densify_pts = 21) {
  std::array<double, 4> output{};
  auto error = detail::error_record();
  detail::check(cugeo_raster_transform_bounds(source_crs, target_crs, bounds.data(),
                                             densify_pts, output.data(), &error),
                error, "transforming bounds failed");
  return output;
}

enum class interpolation : std::uint32_t {
  nearest = CUGEO_RASTER_NEAREST,
  bilinear = CUGEO_RASTER_BILINEAR,
};

enum class nodata_policy : std::uint32_t {
  any_band = CUGEO_RASTER_NODATA_ANY_BAND,
  all_bands = CUGEO_RASTER_NODATA_ALL_BANDS,
};

enum class invalid_output_policy : std::uint32_t {
  fill = CUGEO_RASTER_INVALID_OUTPUT_FILL,
  preserve = CUGEO_RASTER_INVALID_OUTPUT_PRESERVE,
};

/// Convert caller-owned HW boolean fields and packed validity in the declared
/// residency. CUDA queues on io.stream; retain buffers until it completes.
inline void convert_validity(const cugeo_raster_validity_io &io) {
  auto error = detail::error_record();
  detail::check(cugeo_raster_validity_convert(&io, &error), error,
                "converting validity failed");
}

class affine_warp {
 public:
  template <typename T>
  static affine_warp create(
      std::size_t source_width, std::size_t source_height,
      std::size_t destination_width, std::size_t destination_height,
      std::size_t bands, const std::array<double, 6> &destination_to_source,
      interpolation method = interpolation::nearest,
      std::optional<double> source_nodata = std::nullopt,
      double output_fill = 0.0,
      nodata_policy nodata = nodata_policy::any_band,
      invalid_output_policy invalid_output = invalid_output_policy::fill) {
    cugeo_raster_warp_options options{};
    options.abi_size = sizeof(options);
    options.source_width = source_width;
    options.source_height = source_height;
    options.destination_width = destination_width;
    options.destination_height = destination_height;
    options.bands = bands;
    options.dtype = detail::warp_dtype<T>();
    options.interpolation = static_cast<std::uint32_t>(method);
    for (std::size_t index = 0; index < destination_to_source.size(); ++index) {
      options.destination_to_source[index] = destination_to_source[index];
    }
    options.has_source_nodata = source_nodata.has_value() ? 1u : 0u;
    options.source_nodata = source_nodata.value_or(0.0);
    options.output_fill = output_fill;
    options.nodata_policy = static_cast<std::uint32_t>(nodata);
    options.invalid_output_policy = static_cast<std::uint32_t>(invalid_output);
    cugeo_raster_plan *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    const cugeo_raster_error_code code =
        cugeo_raster_plan_create(&options, &raw, &native_error);
    handle_type owned(raw);
    detail::check(code, native_error, "creating affine warp failed");
    if (!owned) {
      detail::raise(error_code::internal_error,
                    "cugeo-raster returned a null affine warp plan");
    }
    return affine_warp(std::move(owned));
  }

  affine_warp(affine_warp &&) noexcept = default;
  affine_warp &operator=(affine_warp &&) noexcept = default;
  affine_warp(const affine_warp &) = delete;
  affine_warp &operator=(const affine_warp &) = delete;
  ~affine_warp() noexcept = default;

  void close() noexcept { handle_.reset(); }
  bool is_open() const noexcept { return handle_ != nullptr; }

  template <typename T>
  void execute(const raster_view<const T> &source,
               const raster_view<T> &destination,
               const_bytes source_validity = {},
               mutable_bytes destination_validity = {},
               mutable_bytes status = {}, std::size_t destination_x = 0,
               std::size_t destination_y = 0) const {
    static_assert(!std::is_const<T>::value,
                  "affine warp destinations must be mutable");
    if ((source.memory_residency != residency::host &&
         source.memory_residency != residency::pinned_host) ||
        (destination.memory_residency != residency::host &&
         destination.memory_residency != residency::pinned_host)) {
      detail::raise(error_code::invalid_argument,
                    "host affine warp requires host-resident views");
    }
    cugeo_raster_warp_io io{};
    io.abi_size = sizeof(io);
    io.source = source.native_warp_view();
    io.destination = destination.native_warp_view();
    io.source_validity = source_validity.data;
    io.source_validity_bytes = source_validity.size;
    io.destination_validity = destination_validity.data;
    io.destination_validity_bytes = destination_validity.size;
    io.status = status.data;
    io.status_bytes = status.size;
    io.destination_x = destination_x;
    io.destination_y = destination_y;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_warp_host(require_open(), &io, &native_error),
                  native_error, "executing host affine warp failed");
  }

  cugeo_raster_plan *native_handle() noexcept { return handle_.get(); }
  const cugeo_raster_plan *native_handle() const noexcept { return handle_.get(); }

 private:
  using handle_type =
      detail::unique_handle<cugeo_raster_plan, cugeo_raster_plan_release>;

  explicit affine_warp(handle_type handle) noexcept : handle_(std::move(handle)) {}

  const cugeo_raster_plan *require_open() const {
    if (!handle_) {
      detail::raise(error_code::invalid_argument, "affine warp is closed");
    }
    return handle_.get();
  }

  handle_type handle_;
};

static_assert(!std::is_copy_constructible<affine_warp>::value,
              "affine warp owns its native handle");
static_assert(std::is_nothrow_destructible<affine_warp>::value,
              "affine warp cleanup must not throw");

}  // namespace cugeo::raster

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/raster/memory.hpp>

// Caller-selected raster strides require disjoint writable samples. Inputs and
// outputs, including pending executions, must obey the C ABI non-overlap
// preconditions; wrappers do not perform runtime alias validation.

namespace cugeo::raster {

class window {
 public:
  window(std::size_t x, std::size_t y, std::size_t width,
         std::size_t height) {
    if (width == 0 || height == 0) {
      detail::raise(error_code::invalid_argument,
                    "a cugeo-raster window must be non-empty");
    }
    (void)detail::checked_add(x, width, "window x extent overflows size_t");
    (void)detail::checked_add(y, height, "window y extent overflows size_t");
    value_.abi_size = sizeof(value_);
    value_.x = x;
    value_.y = y;
    value_.width = width;
    value_.height = height;
  }

  std::size_t x() const noexcept { return value_.x; }
  std::size_t y() const noexcept { return value_.y; }
  std::size_t width() const noexcept { return value_.width; }
  std::size_t height() const noexcept { return value_.height; }
  const cugeo_raster_window_v1 &native() const noexcept { return value_; }

 private:
  cugeo_raster_window_v1 value_{};
};

template <typename T>
struct raster_view {
  T *data;
  std::size_t extent_bytes;
  std::size_t width;
  std::size_t height;
  std::size_t bands;
  std::size_t row_stride_bytes;
  std::size_t pixel_stride_bytes;
  std::size_t band_stride_bytes;
  residency memory_residency;
  layout memory_layout;

  static raster_view strided(T *pointer, std::size_t extent,
                             std::size_t view_width,
                             std::size_t view_height,
                             std::size_t view_bands,
                             std::size_t row_stride,
                             std::size_t pixel_stride,
                             std::size_t band_stride,
                             layout view_layout = layout::strided,
                             residency view_residency = residency::host) {
    if (pointer == nullptr) {
      detail::raise(error_code::invalid_argument,
                    "a raster view requires a non-null data pointer");
    }
    if (view_width == 0 || view_height == 0 || view_bands == 0) {
      detail::raise(error_code::invalid_argument,
                    "a raster view must have a non-empty shape");
    }
    const std::size_t scalar = sizeof(typename std::remove_cv<T>::type);
    if (row_stride == 0 || pixel_stride == 0 || band_stride == 0 ||
        row_stride % scalar != 0 || pixel_stride % scalar != 0 ||
        band_stride % scalar != 0) {
      detail::raise(error_code::invalid_argument,
                    "raster strides must be positive and sample-aligned");
    }
    const std::size_t packed_pixel = detail::checked_mul(
        view_bands, scalar, "raster packed pixel stride overflows size_t");
    const std::size_t packed_row = detail::checked_mul(
        view_width, scalar, "raster packed row stride overflows size_t");
    if (view_layout == layout::bip &&
        (band_stride != scalar || pixel_stride != packed_pixel ||
         row_stride < detail::checked_mul(
                          view_width, pixel_stride,
                          "raster BIP row span overflows size_t"))) {
      detail::raise(error_code::invalid_argument,
                    "strides do not describe the declared BIP layout");
    }
    if (view_layout == layout::bil &&
        (pixel_stride != scalar || band_stride < packed_row ||
         row_stride < detail::checked_mul(
                          view_bands, band_stride,
                          "raster BIL row span overflows size_t"))) {
      detail::raise(error_code::invalid_argument,
                    "strides do not describe the declared BIL layout");
    }
    if (view_layout == layout::bsq &&
        (pixel_stride != scalar || row_stride < packed_row ||
         band_stride < detail::checked_mul(
                           view_height, row_stride,
                           "raster BSQ band span overflows size_t"))) {
      detail::raise(error_code::invalid_argument,
                    "strides do not describe the declared BSQ layout");
    }
    std::size_t required = scalar;
    required = detail::checked_add(
        required, detail::checked_mul(view_height - 1, row_stride,
                                      "raster row extent overflows size_t"),
        "raster extent overflows size_t");
    required = detail::checked_add(
        required, detail::checked_mul(view_width - 1, pixel_stride,
                                      "raster pixel extent overflows size_t"),
        "raster extent overflows size_t");
    required = detail::checked_add(
        required, detail::checked_mul(view_bands - 1, band_stride,
                                      "raster band extent overflows size_t"),
        "raster extent overflows size_t");
    if (extent < required) {
      detail::raise(error_code::buffer_error,
                    "raster extent is smaller than its addressed view");
    }
    return {pointer,
            extent,
            view_width,
            view_height,
            view_bands,
            row_stride,
            pixel_stride,
            band_stride,
            view_residency,
            view_layout};
  }

  static raster_view packed_bip(
      T *pointer, std::size_t element_count, std::size_t view_width,
      std::size_t view_height, std::size_t view_bands,
      residency view_residency = residency::host) {
    const std::size_t scalar = sizeof(typename std::remove_cv<T>::type);
    const std::size_t pixel = detail::checked_mul(
        view_bands, scalar, "packed BIP pixel stride overflows size_t");
    const std::size_t row = detail::checked_mul(
        view_width, pixel, "packed BIP row stride overflows size_t");
    const std::size_t extent = detail::checked_mul(
        element_count, scalar, "raster allocation extent overflows size_t");
    return strided(pointer, extent, view_width, view_height, view_bands, row,
                   pixel, scalar, layout::bip, view_residency);
  }

  static raster_view packed_bip(
      std::span<T> values, std::size_t view_width, std::size_t view_height,
      std::size_t view_bands,
      residency view_residency = residency::host) {
    return packed_bip(values.data(), values.size(), view_width, view_height,
                      view_bands, view_residency);
  }

  static raster_view packed_bil(
      T *pointer, std::size_t element_count, std::size_t view_width,
      std::size_t view_height, std::size_t view_bands,
      residency view_residency = residency::host) {
    const std::size_t scalar = sizeof(typename std::remove_cv<T>::type);
    const std::size_t band = detail::checked_mul(
        view_width, scalar, "packed BIL band stride overflows size_t");
    const std::size_t row = detail::checked_mul(
        view_bands, band, "packed BIL row stride overflows size_t");
    const std::size_t extent = detail::checked_mul(
        element_count, scalar, "raster allocation extent overflows size_t");
    return strided(pointer, extent, view_width, view_height, view_bands, row,
                   scalar, band, layout::bil, view_residency);
  }

  static raster_view packed_bil(
      std::span<T> values, std::size_t view_width, std::size_t view_height,
      std::size_t view_bands,
      residency view_residency = residency::host) {
    return packed_bil(values.data(), values.size(), view_width, view_height,
                      view_bands, view_residency);
  }

  static raster_view packed_bsq(
      T *pointer, std::size_t element_count, std::size_t view_width,
      std::size_t view_height, std::size_t view_bands,
      residency view_residency = residency::host) {
    const std::size_t scalar = sizeof(typename std::remove_cv<T>::type);
    const std::size_t row = detail::checked_mul(
        view_width, scalar, "packed BSQ row stride overflows size_t");
    const std::size_t band = detail::checked_mul(
        view_height, row, "packed BSQ band stride overflows size_t");
    const std::size_t extent = detail::checked_mul(
        element_count, scalar, "raster allocation extent overflows size_t");
    return strided(pointer, extent, view_width, view_height, view_bands, row,
                   scalar, band, layout::bsq, view_residency);
  }

  static raster_view packed_bsq(
      std::span<T> values, std::size_t view_width, std::size_t view_height,
      std::size_t view_bands,
      residency view_residency = residency::host) {
    return packed_bsq(values.data(), values.size(), view_width, view_height,
                      view_bands, view_residency);
  }

  cugeo_raster_native_raster_v1 native_read_view() const noexcept {
    cugeo_raster_native_raster_v1 result{};
    result.abi_size = sizeof(result);
    result.sample_type = detail::native_sample_type<T>();
    result.residency = static_cast<std::uint32_t>(memory_residency);
    result.data = const_cast<typename std::remove_const<T>::type *>(data);
    result.extent_bytes = extent_bytes;
    result.width = width;
    result.height = height;
    result.bands = bands;
    result.row_stride_bytes = row_stride_bytes;
    result.pixel_stride_bytes = pixel_stride_bytes;
    result.band_stride_bytes = band_stride_bytes;
    return result;
  }

  cugeo_raster_raster native_warp_view() const noexcept {
    cugeo_raster_raster result{};
    result.abi_size = sizeof(result);
    result.dtype = detail::warp_dtype<T>();
    result.data = const_cast<typename std::remove_const<T>::type *>(data);
    result.extent_bytes = extent_bytes;
    result.width = width;
    result.height = height;
    result.bands = bands;
    result.row_stride_bytes = row_stride_bytes;
    result.pixel_stride_bytes = pixel_stride_bytes;
    result.band_stride_bytes = band_stride_bytes;
    return result;
  }
};

namespace detail {
template <typename T>
struct mutable_sample {
  static_assert(!std::is_const<T>::value,
                "raster_view_mut sample type must not be const");
  using type = T;
};
}  // namespace detail

template <typename T>
using raster_view_mut = raster_view<typename detail::mutable_sample<T>::type>;

static_assert(std::is_standard_layout<raster_view_mut<std::uint16_t>>::value,
              "raster_view_mut must remain standard-layout");
static_assert(
    std::is_trivially_copyable<raster_view_mut<std::uint16_t>>::value,
    "raster_view_mut must remain a trivial non-owning record");

struct const_bytes {
  const std::uint8_t *data = nullptr;
  std::size_t size = 0;
};

struct mutable_bytes {
  std::uint8_t *data = nullptr;
  std::size_t size = 0;
};

}  // namespace cugeo::raster

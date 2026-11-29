// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include "cugeo/raster/cuda.h"
#include "cugeo/raster/raster.h"
#include "bilinear.cuh"
#include "sample_conversion.cuh"
#include "affine_coordinates.cuh"

#include <cmath>
#include <climits>
#include <cstdlib>
#include <cstddef>
#include <cstdint>

namespace {

enum : uint8_t {
  kValid = 0,
  kOutside = 1,
  kNodata = 2,
  kCoordinateFailure = 3
};

enum : uint32_t {
  kRouteSingleBand = 1,
  kRouteBip = 2,
  kRouteBsq = 3,
  kRouteGeneric = 4,
  kBackendGeneric = 2,
  kBackendMemcpy2D = 3,
  kBackendBipSpecialized = 4,
  kBackendU16BipPixelDouble = 5,
  kBackendU16BipQuarterFloat = 6,
};

__device__ bool bit(const uint8_t *bits, size_t index) {
  return bits == nullptr || (bits[index / 8] & (uint8_t{1} << (index % 8))) != 0;
}

template <typename T, uint32_t SourceRoute>
__device__ double load(const CugeoRasterCudaParams &p, size_t row, size_t column,
                       size_t band) {
  const auto *row_address = static_cast<const uint8_t *>(p.source) +
                            row * p.source_row_stride;
  if constexpr (SourceRoute == kRouteBip) {
    // Rust admits this route only for authoritative BIP strides. Keeping the
    // row pitch while folding pixel/band addressing into a typed array is the
    // distinct pitched-BIP path; it performs no repack or conversion.
    const auto *pixel = reinterpret_cast<const T *>(row_address) +
                        column * p.bands;
    return static_cast<double>(pixel[band]);
  } else {
    const auto *address = row_address + column * p.source_pixel_stride +
                          band * p.source_band_stride;
    return static_cast<double>(*reinterpret_cast<const T *>(address));
  }
}

template <typename T>
__device__ void store(const CugeoRasterCudaParams &p, size_t row, size_t column,
                      size_t band, T value) {
  auto *address = static_cast<uint8_t *>(p.destination) +
                  row * p.destination_row_stride +
                  column * p.destination_pixel_stride +
                  band * p.destination_band_stride;
  *reinterpret_cast<T *>(address) = value;
}

template <typename T>
__device__ bool is_nodata(const CugeoRasterCudaParams &p, T value) {
  if (!p.has_source_nodata) return false;
  const double converted = static_cast<double>(value);
  return (isnan(p.source_nodata) && isnan(converted)) ||
         converted == p.source_nodata;
}

template <typename T, uint32_t SourceRoute>
__device__ bool source_valid(const CugeoRasterCudaParams &p, size_t row,
                             size_t column) {
  if (!bit(p.source_validity, row * p.source_width + column)) return false;
  if (!p.has_source_nodata) return true;
  for (size_t band = 0; band < p.bands; ++band) {
    const bool matches = is_nodata(p, static_cast<T>(
        load<T, SourceRoute>(p, row, column, band)));
    if (p.nodata_policy == 0 && matches) return false;
    if (p.nodata_policy == 1 && !matches) return true;
  }
  return p.nodata_policy == 0;
}

using cugeo_raster_samples::convert;

template <typename T>
__device__ void fill(const CugeoRasterCudaParams &p, size_t row, size_t column) {
  if (p.invalid_output_policy == 1) return;
  for (size_t band = 0; band < p.bands; ++band)
    store<T>(p, row, column, band, convert<T>(p.output_fill));
}

template <typename T, uint32_t SourceRoute>
__device__ uint8_t nearest(const CugeoRasterCudaParams &p, size_t output_row,
                           size_t output_column, double x, double y) {
  if (!isfinite(x) || !isfinite(y)) {
    fill<T>(p, output_row, output_column);
    return kOutside;
  }
  if (x < 0.0 || y < 0.0 || x >= static_cast<double>(p.source_width) ||
      y >= static_cast<double>(p.source_height)) {
    fill<T>(p, output_row, output_column);
    return kOutside;
  }
  const auto source_column = static_cast<long long>(cugeo_raster::floor_coordinate(x));
  const auto source_row = static_cast<long long>(cugeo_raster::floor_coordinate(y));
  if (source_column < 0 || source_row < 0 ||
      static_cast<size_t>(source_column) >= p.source_width ||
      static_cast<size_t>(source_row) >= p.source_height) {
    fill<T>(p, output_row, output_column);
    return kOutside;
  }
  if ((p.source_validity != nullptr || p.has_source_nodata) &&
      !source_valid<T, SourceRoute>(p, source_row, source_column)) {
    fill<T>(p, output_row, output_column);
    return kNodata;
  }
  for (size_t band = 0; band < p.bands; ++band)
    store<T>(p, output_row, output_column, band,
             convert<T>(load<T, SourceRoute>(p, source_row, source_column,
                                              band)));
  return kValid;
}

template <typename T, uint32_t SourceRoute>
__device__ uint8_t bilinear(const CugeoRasterCudaParams &p, size_t output_row,
                            size_t output_column, double x, double y) {
  size_t x0, x1, y0, y1;
  double wx, wy;
  if (!cugeo_raster_sampling::bilinear_axis(x, p.source_width, x0, x1, wx) ||
      !cugeo_raster_sampling::bilinear_axis(y, p.source_height, y0, y1, wy)) {
    fill<T>(p, output_row, output_column);
    return kOutside;
  }
  if (!source_valid<T, SourceRoute>(p, static_cast<size_t>(floor(y)),
                                   static_cast<size_t>(floor(x)))) {
    fill<T>(p, output_row, output_column);
    return kNodata;
  }
  const size_t rows[] = {y0, y0, y1, y1};
  const size_t columns[] = {x0, x1, x0, x1};
  double weights[] = {(1.0 - wx) * (1.0 - wy), wx * (1.0 - wy),
                      (1.0 - wx) * wy, wx * wy};
  double weight_sum = 0.0;
  bool excluded = false;
  for (unsigned i = 0; i < 4; ++i) {
    if (weights[i] == 0.0) continue;
    if (!source_valid<T, SourceRoute>(p, rows[i], columns[i])) {
      weights[i] = 0.0;
      excluded = true;
    }
    weight_sum += weights[i];
  }
  if (weight_sum == 0.0) {
    fill<T>(p, output_row, output_column);
    return kNodata;
  }
  for (size_t band = 0; band < p.bands; ++band) {
    double value;
    if (excluded) {
      value = 0.0;
      for (unsigned i = 0; i < 4; ++i)
        if (weights[i] != 0.0)
          value += load<T, SourceRoute>(p, rows[i], columns[i], band) * weights[i];
      value /= weight_sum;
    } else {
      const double top = wx == 0.0 ? load<T, SourceRoute>(p, y0, x0, band) :
          load<T, SourceRoute>(p, y0, x0, band) * (1.0 - wx) +
          load<T, SourceRoute>(p, y0, x1, band) * wx;
      const double bottom = wy == 0.0 ? 0.0 :
          wx == 0.0 ? load<T, SourceRoute>(p, y1, x0, band) :
          load<T, SourceRoute>(p, y1, x0, band) * (1.0 - wx) +
          load<T, SourceRoute>(p, y1, x1, band) * wx;
      value = wy == 0.0 ? top : top * (1.0 - wy) + bottom * wy;
    }
    store<T>(p, output_row, output_column, band,
             convert<T>(value));
  }
  return kValid;
}

template <typename T, bool kNearest, bool kWriteValidity,
          uint32_t SourceRoute>
__global__ void warp(CugeoRasterCudaParams params) {
  const size_t byte_index = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t first_pixel = byte_index * 8;
  const size_t pixel_count = params.destination_width * params.destination_height;
  if (first_pixel >= pixel_count) return;
  uint8_t validity = 0;
  if constexpr (kWriteValidity) {
    if (pixel_count - first_pixel < 8)
      validity = params.destination_validity[byte_index];
  }
  for (size_t lane = 0; lane < 8 && first_pixel + lane < pixel_count; ++lane) {
    const size_t index = first_pixel + lane;
    const size_t row = index / params.destination_width;
    const size_t column = index % params.destination_width;
    uint8_t result;
    if (params.coordinate_status != nullptr &&
        params.coordinate_status[index] != 0) {
      fill<T>(params, row, column);
      result = params.coordinate_status_mode ==
                       CUGEO_RASTER_CUDA_COORDINATE_STATUS_PRESERVE
                   ? params.coordinate_status[index]
                   : kCoordinateFailure;
    } else {
      double source_x, source_y;
      if (params.coordinate_x != nullptr && params.coordinate_y != nullptr) {
        const double coordinate_x = params.coordinate_x[index];
        const double coordinate_y = params.coordinate_y[index];
        cugeo_raster::affine_coordinates(params.coordinate_to_source_pixel,
                                        coordinate_x, coordinate_y,
                                        source_x, source_y);
      } else {
        const double destination_x =
            static_cast<double>(params.destination_x + column) + 0.5;
        const double destination_y =
            static_cast<double>(params.destination_y + row) + 0.5;
        source_x = params.destination_to_source[0] +
                   params.destination_to_source[1] * destination_x +
                   params.destination_to_source[2] * destination_y;
        source_y = params.destination_to_source[3] +
                   params.destination_to_source[4] * destination_x +
                   params.destination_to_source[5] * destination_y;
      }
      if (params.source_region &&
          (!isfinite(source_x) || !isfinite(source_y) ||
           source_x < params.source_bounds[0] || source_y < params.source_bounds[1] ||
           source_x >= params.source_bounds[2] || source_y >= params.source_bounds[3])) {
        fill<T>(params, row, column);
        result = kOutside;
      } else {
        source_x -= params.source_origin[0];
        source_y -= params.source_origin[1];
        if constexpr (kNearest)
          result = nearest<T, SourceRoute>(params, row, column, source_x, source_y);
        else
          result = bilinear<T, SourceRoute>(params, row, column, source_x, source_y);
      }
    }
    params.status[index] = result;
    if constexpr (kWriteValidity) {
      const uint8_t mask = uint8_t{1} << lane;
      validity = result == kValid ? validity | mask : validity & ~mask;
    }
  }
  if constexpr (kWriteValidity)
    params.destination_validity[byte_index] = validity;
}

template <typename Coordinate>
__device__ uint16_t convert_u16(Coordinate value);

template <>
__device__ uint16_t convert_u16<double>(double value) {
  return static_cast<uint16_t>(
      __double2uint_rn(fmin(65535.0, fmax(0.0, value))));
}

template <>
__device__ uint16_t convert_u16<float>(float value) {
  return static_cast<uint16_t>(
      __float2uint_rn(fminf(65535.0F, fmaxf(0.0F, value))));
}

template <typename Coordinate, bool kNearest>
__device__ uint8_t restricted_u16_bip_pixel(const CugeoRasterCudaParams &p,
                                             size_t row, size_t column) {
  const Coordinate destination_x = static_cast<Coordinate>(column) +
                                   static_cast<Coordinate>(0.5);
  const Coordinate destination_y =
      static_cast<Coordinate>(row) + static_cast<Coordinate>(0.5);
  const Coordinate source_x =
      static_cast<Coordinate>(p.destination_to_source[0]) +
      static_cast<Coordinate>(p.destination_to_source[1]) * destination_x +
      static_cast<Coordinate>(p.destination_to_source[2]) * destination_y;
  const Coordinate source_y =
      static_cast<Coordinate>(p.destination_to_source[3]) +
      static_cast<Coordinate>(p.destination_to_source[4]) * destination_x +
      static_cast<Coordinate>(p.destination_to_source[5]) * destination_y;
  auto *output = reinterpret_cast<uint16_t *>(
                     static_cast<uint8_t *>(p.destination) +
                     row * p.destination_row_stride) +
                 column * p.bands;
  auto fill_zero = [&]() {
    if (p.invalid_output_policy == 1) return;
    for (size_t band = 0; band < p.bands; ++band) output[band] = 0;
  };
  if (!isfinite(source_x) || !isfinite(source_y)) {
    fill_zero();
    return kOutside;
  }
  if constexpr (kNearest) {
    if (source_x < static_cast<Coordinate>(0) ||
        source_y < static_cast<Coordinate>(0) ||
        source_x >= static_cast<Coordinate>(p.source_width) ||
        source_y >= static_cast<Coordinate>(p.source_height)) {
      fill_zero();
      return kOutside;
    }
    const size_t source_column = static_cast<size_t>(cugeo_raster::floor_coordinate(source_x));
    const size_t source_row = static_cast<size_t>(cugeo_raster::floor_coordinate(source_y));
    const auto *input = reinterpret_cast<const uint16_t *>(
                            static_cast<const uint8_t *>(p.source) +
                            source_row * p.source_row_stride) +
                        source_column * p.bands;
    for (size_t band = 0; band < p.bands; ++band)
      output[band] = input[band];
    return kValid;
  }

  size_t x0, x1, y0, y1;
  Coordinate wx, wy;
  if (!cugeo_raster_sampling::bilinear_axis(source_x, p.source_width, x0, x1, wx) ||
      !cugeo_raster_sampling::bilinear_axis(source_y, p.source_height, y0, y1, wy)) {
    fill_zero();
    return kOutside;
  }
  const auto *top_left = reinterpret_cast<const uint16_t *>(
                             static_cast<const uint8_t *>(p.source) +
                             y0 * p.source_row_stride) +
                         x0 * p.bands;
  const auto *top_right = reinterpret_cast<const uint16_t *>(
                              static_cast<const uint8_t *>(p.source) +
                              y0 * p.source_row_stride) +
                          x1 * p.bands;
  const auto *bottom_left = reinterpret_cast<const uint16_t *>(
                                static_cast<const uint8_t *>(p.source) +
                                y1 * p.source_row_stride) +
                            x0 * p.bands;
  const auto *bottom_right = reinterpret_cast<const uint16_t *>(
                                 static_cast<const uint8_t *>(p.source) +
                                 y1 * p.source_row_stride) +
                             x1 * p.bands;
  for (size_t band = 0; band < p.bands; ++band) {
    const Coordinate top =
        static_cast<Coordinate>(top_left[band]) *
            (static_cast<Coordinate>(1) - wx) +
        static_cast<Coordinate>(top_right[band]) * wx;
    const Coordinate bottom =
        static_cast<Coordinate>(bottom_left[band]) *
            (static_cast<Coordinate>(1) - wx) +
        static_cast<Coordinate>(bottom_right[band]) * wx;
    output[band] = convert_u16(
        top * (static_cast<Coordinate>(1) - wy) + bottom * wy);
  }
  return kValid;
}

template <typename Coordinate, bool kNearest>
__global__ void restricted_u16_bip_warp(CugeoRasterCudaParams params) {
  const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t pixel_count =
      params.destination_width * params.destination_height;
  if (index >= pixel_count) return;
  const size_t row = index / params.destination_width;
  const size_t column = index - row * params.destination_width;
  params.status[index] =
      restricted_u16_bip_pixel<Coordinate, kNearest>(params, row, column);
}

__global__ void pack_status_validity(const uint8_t *__restrict__ status,
                                     size_t pixel_count,
                                     uint8_t *__restrict__ validity) {
  const size_t byte_index = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t first_pixel = byte_index * 8;
  if (first_pixel >= pixel_count) return;
  const size_t remaining = pixel_count - first_pixel;
  const unsigned lanes = remaining < 8 ? static_cast<unsigned>(remaining) : 8;
  uint8_t bits = lanes < 8 ? validity[byte_index] : 0;
  for (unsigned lane = 0; lane < lanes; ++lane) {
    const uint8_t mask = static_cast<uint8_t>(1U << lane);
    bits = status[first_pixel + lane] == kValid ? bits | mask : bits & ~mask;
  }
  validity[byte_index] = bits;
}

template <typename T, bool kNearest, uint32_t SourceRoute>
void launch_warp(const CugeoRasterCudaParams &params, unsigned blocks,
                 cudaStream_t stream) {
  constexpr unsigned threads = 256;
  if (params.destination_validity == nullptr)
    warp<T, kNearest, false, SourceRoute><<<blocks, threads, 0, stream>>>(
        params);
  else
    warp<T, kNearest, true, SourceRoute><<<blocks, threads, 0, stream>>>(
        params);
}

template <typename T, bool kNearest>
void dispatch_warp(const CugeoRasterCudaParams &params, unsigned blocks,
                   cudaStream_t stream) {
  if (params.source_compute_route == kRouteBip)
    launch_warp<T, kNearest, kRouteBip>(params, blocks, stream);
  else
    launch_warp<T, kNearest, kRouteGeneric>(params, blocks, stream);
}

__global__ void grid_coordinates(CugeoRasterGridParams params) {
  const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t count = params.width * params.height;
  if (index >= count) return;
  const size_t row = index / params.width;
  const size_t column = index % params.width;
  const double pixel_x =
      static_cast<double>(params.destination_x + column) + 0.5;
  const double pixel_y = static_cast<double>(params.destination_y + row) + 0.5;
  params.x[index] = params.transform[0] + params.transform[1] * pixel_x +
                    params.transform[2] * pixel_y;
  params.y[index] = params.transform[3] + params.transform[4] * pixel_x +
                    params.transform[5] * pixel_y;
}

__global__ void set_validity_tail(uint8_t *validity, size_t byte_index,
                                  uint8_t active_mask) {
  validity[byte_index] =
      (validity[byte_index] & static_cast<uint8_t>(~active_mask)) | active_mask;
}

bool can_copy_identity(const CugeoRasterCudaParams &params, size_t item_size) {
  const size_t packed_pixel = params.bands * item_size;
  return !params.source_region &&
         params.coordinate_x == nullptr && params.coordinate_y == nullptr &&
         params.coordinate_status == nullptr &&
         params.source_validity == nullptr && !params.has_source_nodata &&
         params.destination_to_source[0] == 0.0 &&
         params.destination_to_source[1] == 1.0 &&
         params.destination_to_source[2] == 0.0 &&
         params.destination_to_source[3] == 0.0 &&
         params.destination_to_source[4] == 0.0 &&
         params.destination_to_source[5] == 1.0 &&
         params.source_band_stride == item_size &&
         params.destination_band_stride == item_size &&
         params.source_pixel_stride == packed_pixel &&
         params.destination_pixel_stride == packed_pixel &&
         params.destination_x <= params.source_width &&
         params.destination_y <= params.source_height &&
         params.destination_width <= params.source_width - params.destination_x &&
         params.destination_height <=
             params.source_height - params.destination_y;
}

bool checked_mul(size_t left, size_t right, size_t *value) {
  if (left != 0 && right > SIZE_MAX / left) return false;
  *value = left * right;
  return true;
}

bool is_pitched_bip(const CugeoRasterCudaParams &params, size_t item_size) {
  size_t pixel_bytes;
  size_t packed_row_bytes;
  return checked_mul(params.bands, item_size, &pixel_bytes) &&
         checked_mul(params.source_width, pixel_bytes, &packed_row_bytes) &&
         params.source_band_stride == item_size &&
         params.source_pixel_stride == pixel_bytes &&
         params.source_row_stride >= packed_row_bytes;
}

bool is_destination_pitched_bip(const CugeoRasterCudaParams &params,
                                size_t item_size) {
  size_t pixel_bytes;
  size_t packed_row_bytes;
  return checked_mul(params.bands, item_size, &pixel_bytes) &&
         checked_mul(params.destination_width, pixel_bytes,
                     &packed_row_bytes) &&
         params.destination_band_stride == item_size &&
         params.destination_pixel_stride == pixel_bytes &&
         params.destination_row_stride >= packed_row_bytes;
}

bool restricted_u16_bip_common(const CugeoRasterCudaParams &params) {
  // The Rust owner derives this route from authoritative strides before
  // submission. In particular, CUDA C1 is intentionally `generic-direct`
  // rather than BIP because its interleave is physically ambiguous. Require
  // the attested route here so this leaf cannot enqueue work that its owner
  // must subsequently reject as a route/backend mismatch.
  return !params.source_region &&
         params.source_compute_route == kRouteBip && params.dtype == 2 &&
         (params.bands == 3 || params.bands == 4) &&
         params.coordinate_x == nullptr && params.coordinate_y == nullptr &&
         params.coordinate_status == nullptr &&
         params.source_validity == nullptr && !params.has_source_nodata &&
         params.destination_x == 0 && params.destination_y == 0 &&
         params.output_fill == 0.0 && is_pitched_bip(params, sizeof(uint16_t)) &&
         is_destination_pitched_bip(params, sizeof(uint16_t));
}

bool is_frozen_quarter_translation(const CugeoRasterCudaParams &params) {
  return params.source_width <= 8192 && params.destination_width <= 8192 &&
         params.destination_to_source[0] == 0.25 &&
         params.destination_to_source[1] == 1.0 &&
         params.destination_to_source[2] == 0.0 &&
         params.destination_to_source[3] == 0.25 &&
         params.destination_to_source[4] == 0.0 &&
         params.destination_to_source[5] == 1.0;
}

}  // namespace

extern "C" int cugeo_raster_cuda_generate_grid_coordinates(
    const CugeoRasterGridParams *params, uintptr_t stream_value) {
  if (params == nullptr || params->x == nullptr ||
      params->y == nullptr ||
      params->width == 0 || params->height == 0)
    return cudaErrorInvalidValue;
  size_t count;
  if (!checked_mul(params->width, params->height, &count))
    return cudaErrorInvalidValue;
  constexpr unsigned threads = 256;
  const size_t block_count = (count + threads - 1) / threads;
  if (block_count > static_cast<size_t>(UINT_MAX)) return cudaErrorInvalidValue;
  grid_coordinates<<<static_cast<unsigned>(block_count), threads, 0,
                     reinterpret_cast<cudaStream_t>(stream_value)>>>(*params);
  return cudaPeekAtLastError();
}

static int enqueue(const CugeoRasterCudaParams *params,
                   uintptr_t stream_value, void **event_out,
                   uint32_t *backend_out, cudaEvent_t provided_event) {
  if (params == nullptr || event_out == nullptr || backend_out == nullptr)
    return cudaErrorInvalidValue;
  *event_out = nullptr;
  *backend_out = 0;
  if (params->source_region > 1 || params->nodata_policy > 1 ||
      params->invalid_output_policy > 1) return cudaErrorInvalidValue;
  if (params->coordinate_status_mode !=
          CUGEO_RASTER_CUDA_COORDINATE_STATUS_AS_COORDINATE_FAILURE &&
      params->coordinate_status_mode !=
          CUGEO_RASTER_CUDA_COORDINATE_STATUS_PRESERVE)
    return cudaErrorInvalidValue;
  if (params->source_compute_route != kRouteBip &&
      params->source_compute_route != kRouteGeneric)
    return cudaErrorInvalidValue;
  size_t pixels;
  if (!checked_mul(params->destination_width, params->destination_height,
                   &pixels) ||
      pixels == 0 || pixels > SIZE_MAX - 7)
    return cudaErrorInvalidValue;
  const size_t bytes = (pixels + 7) / 8;
  constexpr size_t threads = 256;
  const size_t block_count = (bytes + threads - 1) / threads;
  const size_t pixel_block_count = (pixels + threads - 1) / threads;
  if (block_count > static_cast<size_t>(UINT_MAX) ||
      pixel_block_count > static_cast<size_t>(UINT_MAX))
    return cudaErrorInvalidValue;
  const size_t item_size =
      params->dtype == 1 ? 1 : (params->dtype == 2 ? 2 :
                               (params->dtype == 3 ? 4 : 0));
  if (item_size == 0) return cudaErrorInvalidValue;
  if (params->source_compute_route == kRouteBip &&
      !is_pitched_bip(*params, item_size))
    return cudaErrorInvalidValue;
  cudaEvent_t event = provided_event;
  cudaError_t result = cudaSuccess;
  if (event == nullptr) {
    result = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    if (result != cudaSuccess) return result;
  }
  const unsigned blocks = static_cast<unsigned>(block_count);
  auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  if (can_copy_identity(*params, item_size)) {
    *backend_out = kBackendMemcpy2D;
    const size_t row_bytes =
        params->destination_width * params->destination_pixel_stride;
    const auto *source = static_cast<const uint8_t *>(params->source) +
                         params->destination_y * params->source_row_stride +
                         params->destination_x * params->source_pixel_stride;
    result = cudaMemcpy2DAsync(
        params->destination, params->destination_row_stride, source,
        params->source_row_stride, row_bytes, params->destination_height,
        cudaMemcpyDeviceToDevice, stream);
    if (result == cudaSuccess)
      result = cudaMemsetAsync(params->status, kValid, pixels, stream);
    if (result == cudaSuccess && params->destination_validity != nullptr) {
      const size_t whole_bytes = pixels / 8;
      if (whole_bytes != 0)
        result = cudaMemsetAsync(params->destination_validity, 0xff,
                                 whole_bytes, stream);
      const unsigned tail_bits = static_cast<unsigned>(pixels % 8);
      if (result == cudaSuccess && tail_bits != 0) {
        const uint8_t active_mask =
            static_cast<uint8_t>((uint8_t{1} << tail_bits) - 1);
        set_validity_tail<<<1, 1, 0, stream>>>(
            params->destination_validity, whole_bytes, active_mask);
      }
    }
  } else if (restricted_u16_bip_common(*params) &&
             is_frozen_quarter_translation(*params)) {
    *backend_out = kBackendU16BipQuarterFloat;
    if (params->interpolation == 1)
      restricted_u16_bip_warp<float, true>
          <<<static_cast<unsigned>(pixel_block_count), threads, 0, stream>>>(
              *params);
    else
      restricted_u16_bip_warp<float, false>
          <<<static_cast<unsigned>(pixel_block_count), threads, 0, stream>>>(
              *params);
    result = cudaPeekAtLastError();
    if (result == cudaSuccess && params->destination_validity != nullptr)
      pack_status_validity<<<blocks, threads, 0, stream>>>(
          params->status, pixels, params->destination_validity);
  } else if (restricted_u16_bip_common(*params) &&
             params->interpolation == 1) {
    *backend_out = kBackendU16BipPixelDouble;
    restricted_u16_bip_warp<double, true>
        <<<static_cast<unsigned>(pixel_block_count), threads, 0, stream>>>(
            *params);
    result = cudaPeekAtLastError();
    if (result == cudaSuccess && params->destination_validity != nullptr)
      pack_status_validity<<<blocks, threads, 0, stream>>>(
          params->status, pixels, params->destination_validity);
  } else {
    *backend_out = params->source_compute_route == kRouteBip
                       ? kBackendBipSpecialized
                       : kBackendGeneric;
    const bool nearest = params->interpolation == 1;
    switch (params->dtype) {
      case 1:
        if (nearest)
          dispatch_warp<uint8_t, true>(*params, blocks, stream);
        else
          dispatch_warp<uint8_t, false>(*params, blocks, stream);
        break;
      case 2:
        if (nearest)
          dispatch_warp<uint16_t, true>(*params, blocks, stream);
        else
          dispatch_warp<uint16_t, false>(*params, blocks, stream);
        break;
      case 3:
        if (nearest)
          dispatch_warp<float, true>(*params, blocks, stream);
        else
          dispatch_warp<float, false>(*params, blocks, stream);
        break;
    }
  }
  if (result == cudaSuccess) result = cudaPeekAtLastError();
  if (result == cudaSuccess) result = cudaEventRecord(event, stream);
  if (result != cudaSuccess) {
    *backend_out = 0;
    const cudaError_t drain = cudaStreamSynchronize(stream);
    if (drain != cudaSuccess) {
      // Work may already reference caller-owned buffers, but this error path
      // cannot return an execution owner. Continuing would end those borrows
      // without a completion proof.
      std::abort();
    }
    if (provided_event == nullptr && cudaEventDestroy(event) != cudaSuccess) std::abort();
    return result;
  }
  *event_out = event;
  return cudaSuccess;
}

extern "C" int cugeo_raster_cuda_enqueue(const CugeoRasterCudaParams *params,
    uintptr_t stream, void **event, uint32_t *backend) {
  return enqueue(params, stream, event, backend, nullptr);
}

extern "C" int cugeo_raster_cuda_enqueue_with_event(const CugeoRasterCudaParams *params,
    uintptr_t stream, void *event, uint32_t *backend) {
  if (event == nullptr) return cudaErrorInvalidValue;
  void *completion = nullptr;
  return enqueue(params, stream, &completion, backend, static_cast<cudaEvent_t>(event));
}

namespace {
template <typename T, bool Nearest>
cudaError_t prepare_map_sampler(cudaStream_t stream) {
  const CugeoRasterCudaParams empty{};
  warp<T, Nearest, false, kRouteBip><<<1, 256, 0, stream>>>(empty);
  cudaError_t result = cudaPeekAtLastError();
  if (result == cudaSuccess) {
    warp<T, Nearest, true, kRouteBip><<<1, 256, 0, stream>>>(empty);
    result = cudaPeekAtLastError();
  }
  if (result == cudaSuccess) {
    warp<T, Nearest, false, kRouteGeneric><<<1, 256, 0, stream>>>(empty);
    result = cudaPeekAtLastError();
  }
  if (result == cudaSuccess) {
    warp<T, Nearest, true, kRouteGeneric><<<1, 256, 0, stream>>>(empty);
    result = cudaPeekAtLastError();
  }
  const cudaError_t completed = cudaStreamSynchronize(stream);
  return result == cudaSuccess ? completed : result;
}
}
extern "C" int cugeo_raster_cuda_prepare_source_pixel_map(uint32_t dtype, uint32_t interpolation, uintptr_t stream_value) {
  if (interpolation != 1 && interpolation != 2) return cudaErrorInvalidValue;
  const auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  const CugeoRasterGridParams empty{};
  grid_coordinates<<<1, 256, 0, stream>>>(empty);
  const cudaError_t result = cudaPeekAtLastError();
  if (result != cudaSuccess) return result;
  switch (dtype) {
    case 1: return interpolation == 1 ? prepare_map_sampler<uint8_t, true>(stream) : prepare_map_sampler<uint8_t, false>(stream);
    case 2: return interpolation == 1 ? prepare_map_sampler<uint16_t, true>(stream) : prepare_map_sampler<uint16_t, false>(stream);
    case 3: return interpolation == 1 ? prepare_map_sampler<float, true>(stream) : prepare_map_sampler<float, false>(stream);
    default: return cudaErrorInvalidValue;
  }
}

extern "C" int cugeo_raster_cuda_event_query(void *event_value, int *complete) {
  if (event_value == nullptr || complete == nullptr) return cudaErrorInvalidValue;
  const cudaError_t result = cudaEventQuery(static_cast<cudaEvent_t>(event_value));
  if (result == cudaSuccess) {
    *complete = 1;
    return cudaSuccess;
  }
  if (result == cudaErrorNotReady) {
    *complete = 0;
    return cudaSuccess;
  }
  return result;
}

extern "C" int cugeo_raster_cuda_event_wait(void *event_value) {
  if (event_value == nullptr) return cudaErrorInvalidValue;
  return cudaEventSynchronize(static_cast<cudaEvent_t>(event_value));
}

extern "C" int cugeo_raster_cuda_event_close(void *event_value) {
  if (event_value == nullptr) return cudaSuccess;
  const auto event = static_cast<cudaEvent_t>(event_value);
  cudaError_t result = cudaEventSynchronize(event);
  if (result != cudaSuccess) return result;
  return cudaEventDestroy(event);
}

extern "C" void cugeo_raster_cuda_event_release(void *event_value) {
  if (cugeo_raster_cuda_event_close(event_value) != cudaSuccess) std::abort();
}

extern "C" const char *cugeo_raster_cuda_error_string(int code) {
  return cudaGetErrorString(static_cast<cudaError_t>(code));
}

namespace {
__global__ void convert_validity(cugeo_raster_validity_io io) {
  const size_t byte = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t pixels = io.width * io.height;
  if (byte >= pixels / 8 + (pixels % 8 != 0)) return;
  uint8_t bits = io.direction == CUGEO_RASTER_VALIDITY_PACK &&
                         pixels - byte * 8 >= 8 ? 0 : io.bitmap[byte];
  for (size_t lane = 0; lane < 8 && byte * 8 + lane < pixels; ++lane) {
    const size_t index = byte * 8 + lane;
    auto *value = io.booleans + (index / io.width) * io.row_stride_bytes +
                  (index % io.width) * io.pixel_stride_bytes;
    const uint8_t mask = static_cast<uint8_t>(1U << lane);
    if (io.direction == CUGEO_RASTER_VALIDITY_PACK)
      bits = *value != 0 ? bits | mask : bits & ~mask;
    else
      *value = (bits & mask) != 0;
  }
  if (io.direction == CUGEO_RASTER_VALIDITY_PACK) io.bitmap[byte] = bits;
}
}  // namespace

extern "C" int cugeo_raster_cuda_convert_validity(
    const cugeo_raster_validity_io *io) {
  const size_t pixels = io->width * io->height;
  const size_t bytes = pixels / 8 + (pixels % 8 != 0);
  constexpr unsigned threads = 256;
  const size_t blocks = bytes / threads + (bytes % threads != 0);
  if (blocks > static_cast<size_t>(UINT_MAX)) return cudaErrorInvalidValue;
  auto argument = *io;
  void *arguments[] = {&argument};
  return cudaLaunchKernel(reinterpret_cast<const void *>(convert_validity),
                          dim3(static_cast<unsigned>(blocks)), dim3(threads),
                          arguments, 0, reinterpret_cast<cudaStream_t>(io->stream));
}

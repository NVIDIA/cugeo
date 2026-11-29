// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "terrain_sampling.cuh"
#include "rpc.cuh"
#include "bilinear.cuh"
#include "cugeo/raster/orthorect_cuda.h"

#include <math_constants.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

constexpr unsigned kThreads = 256;
constexpr unsigned kMaximumBlocks = 65535;
constexpr unsigned kMaximumReductionBlocks = 1024;
constexpr size_t kMaximumExactHalfInteger = size_t{1} << 52;
constexpr size_t kMaximumExactInteger = size_t{1} << 53;
constexpr unsigned kDetailFailureCount = CUGEO_RASTER_ORTHO_DETAIL_FAILURE_COUNT;

struct alignas(8) BoundsPartial {
  double min_x;
  double min_y;
  double max_x;
  double max_y;
  uint64_t valid_count;
  uint64_t invalid_count;
  uint64_t detailed_status_counts[kDetailFailureCount];
  uint64_t reserved;
};

struct alignas(8) SampleStatusPartial {
  uint64_t status_counts[6];
};

static_assert(sizeof(BoundsPartial) == 144, "unexpected bounds partial size");
static_assert(offsetof(BoundsPartial, detailed_status_counts) == 48,
              "unexpected bounds partial counter offset");
static_assert(offsetof(BoundsPartial, reserved) == 136,
              "unexpected bounds partial reserved offset");
static_assert(sizeof(SampleStatusPartial) == 48,
              "unexpected sample-status partial size");
static_assert(sizeof(cugeo_raster_ortho_sample_status_result_v1) == 64,
              "unexpected sample-status result size");
static_assert(sizeof(cugeo_raster_ortho_sample_status_params_v1) == 64,
              "unexpected sample-status params size");
static_assert(sizeof(cugeo_raster_ortho_bounds_result_v1) == 64,
              "unexpected v1 bounds result size");
static_assert(offsetof(cugeo_raster_ortho_bounds_result_v1, invalid_count) == 48,
              "unexpected v1 invalid-count offset");
static_assert(offsetof(cugeo_raster_ortho_bounds_result_v1, reserved) == 56,
              "unexpected v1 reserved offset");
static_assert(sizeof(cugeo_raster_ortho_bounds_result_v2) == 152,
              "unexpected v2 bounds result size");
static_assert(offsetof(cugeo_raster_ortho_bounds_result_v2, valid_count) == 8,
              "unexpected v2 valid-count offset");
static_assert(offsetof(cugeo_raster_ortho_bounds_result_v2, min_x) == 16,
              "unexpected v2 bounds offset");
static_assert(offsetof(cugeo_raster_ortho_bounds_result_v2, invalid_count) == 48,
              "unexpected v2 invalid-count offset");
static_assert(
    offsetof(cugeo_raster_ortho_bounds_result_v2, detailed_status_counts) == 56,
    "unexpected v2 detailed-counter offset");
static_assert(offsetof(cugeo_raster_ortho_bounds_result_v2, reserved) == 144,
              "unexpected v2 reserved offset");
static_assert(sizeof(cugeo_raster_ortho_bounds_params_v2) == 136,
              "unexpected v2 bounds params size");
static_assert(offsetof(cugeo_raster_ortho_bounds_params_v2, result) == 120,
              "unexpected v2 result-pointer offset");

bool checked_add(size_t left, size_t right, size_t *out) noexcept {
  if (left > std::numeric_limits<size_t>::max() - right) return false;
  *out = left + right;
  return true;
}

bool checked_mul(size_t left, size_t right, size_t *out) noexcept {
  if (left != 0 && right > std::numeric_limits<size_t>::max() / left)
    return false;
  *out = left * right;
  return true;
}

bool required_raster_bytes(size_t width, size_t height, size_t row_stride,
                           size_t pixel_stride, size_t item_size,
                           size_t *out) noexcept {
  if (width == 0 || height == 0) return false;
  size_t row_offset, column_offset, last_offset;
  return checked_mul(height - 1, row_stride, &row_offset) &&
         checked_mul(width - 1, pixel_stride, &column_offset) &&
         checked_add(row_offset, column_offset, &last_offset) &&
         checked_add(last_offset, item_size, out);
}

bool address_range_valid(const void *pointer, size_t required,
                         size_t alignment) noexcept {
  if (pointer == nullptr || required == 0) return false;
  const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
  return address % alignment == 0 &&
         address <= std::numeric_limits<uintptr_t>::max() - required;
}

bool required_buffer_valid(const void *pointer, size_t extent, size_t required,
                           size_t alignment) noexcept {
  return extent >= required && address_range_valid(pointer, required, alignment);
}

bool optional_buffer_valid(const void *pointer, size_t extent, size_t required,
                           size_t alignment) noexcept {
  if (pointer == nullptr) return extent == 0;
  return required_buffer_valid(pointer, extent, required, alignment);
}

bool ranges_overlap(const void *left, size_t left_bytes, const void *right,
                    size_t right_bytes) noexcept {
  if (left == nullptr || right == nullptr || left_bytes == 0 || right_bytes == 0)
    return false;
  const uintptr_t left_start = reinterpret_cast<uintptr_t>(left);
  const uintptr_t right_start = reinterpret_cast<uintptr_t>(right);
  return left_start < right_start + right_bytes &&
         right_start < left_start + left_bytes;
}

bool exact_alias(const void *left, size_t left_bytes, const void *right,
                 size_t right_bytes) noexcept {
  return left == right && left_bytes == right_bytes;
}

bool finite_values(const double *values, size_t count) noexcept {
  for (size_t index = 0; index < count; ++index) {
    if (!std::isfinite(values[index])) return false;
  }
  return true;
}

unsigned block_count(size_t count, unsigned maximum = kMaximumBlocks) noexcept {
  size_t blocks = count / kThreads + (count % kThreads != 0 ? 1 : 0);
  if (blocks > maximum) blocks = maximum;
  return static_cast<unsigned>(blocks);
}


bool valid_grid(const cugeo_raster_ortho_grid_params_v1 &p) noexcept {
  if (p.abi_size != sizeof(p) || p.flags != 0 || p.width == 0 ||
      p.height == 0 || !finite_values(p.transform, 6))
    return false;
  size_t count, coordinate_bytes, last_x, last_y;
  if (!checked_mul(p.width, p.height, &count) ||
      !checked_mul(count, sizeof(double), &coordinate_bytes) ||
      !checked_add(p.destination_x, p.width - 1, &last_x) ||
      !checked_add(p.destination_y, p.height - 1, &last_y) ||
      last_x >= kMaximumExactHalfInteger || last_y >= kMaximumExactHalfInteger ||
      !required_buffer_valid(p.x, p.x_extent_bytes, coordinate_bytes,
                             alignof(double)) ||
      !required_buffer_valid(p.y, p.y_extent_bytes, coordinate_bytes,
                             alignof(double)) ||
      ranges_overlap(p.x, coordinate_bytes, p.y, coordinate_bytes))
    return false;
  return true;
}

template <typename T>
bool valid_nodata(double value) noexcept;

template <>
bool valid_nodata<int16_t>(double value) noexcept {
  return std::isfinite(value) && std::trunc(value) == value &&
         value >= static_cast<double>(std::numeric_limits<int16_t>::min()) &&
         value <= static_cast<double>(std::numeric_limits<int16_t>::max());
}

template <>
bool valid_nodata<int32_t>(double value) noexcept {
  return std::isfinite(value) && std::trunc(value) == value &&
         value >= static_cast<double>(std::numeric_limits<int32_t>::min()) &&
         value <= static_cast<double>(std::numeric_limits<int32_t>::max());
}

template <>
bool valid_nodata<float>(double value) noexcept {
  return std::isnan(value) ||
         (std::isfinite(value) && std::isfinite(static_cast<float>(value)));
}

template <>
bool valid_nodata<double>(double value) noexcept {
  return std::isnan(value) || std::isfinite(value);
}

template <typename T>
bool valid_dem(const cugeo_raster_ortho_dem_params_v1 &p) noexcept {
  if (p.abi_size != sizeof(p) || p.flags != 0 || p.reserved != 0 ||
      p.count == 0 || p.dem_width == 0 || p.dem_height == 0 ||
      p.dem_width > kMaximumExactInteger ||
      p.dem_height > kMaximumExactInteger ||
      p.dem_row_stride < sizeof(T) || p.dem_pixel_stride < sizeof(T) ||
      p.dem_row_stride % alignof(T) != 0 ||
      p.dem_pixel_stride % alignof(T) != 0 || p.has_nodata > 1 ||
      !std::isfinite(p.scale) || !std::isfinite(p.offset) ||
      (p.has_nodata != 0 && !valid_nodata<T>(p.nodata)) ||
      !finite_values(p.coordinate_to_dem_pixel, 6))
    return false;

  size_t dem_bytes, dem_pixels, validity_bytes, coordinate_bytes;
  if (!required_raster_bytes(p.dem_width, p.dem_height, p.dem_row_stride,
                             p.dem_pixel_stride, sizeof(T), &dem_bytes) ||
      !checked_mul(p.dem_width, p.dem_height, &dem_pixels) ||
      !checked_mul(p.count, sizeof(double), &coordinate_bytes))
    return false;
  validity_bytes = dem_pixels / 8 + (dem_pixels % 8 != 0 ? 1 : 0);
  if (p.dem_origin_x >= kMaximumExactHalfInteger ||
      p.dem_origin_y >= kMaximumExactHalfInteger ||
      !required_buffer_valid(p.dem, p.dem_extent_bytes, dem_bytes, alignof(T)) ||
      !optional_buffer_valid(p.validity, p.validity_extent_bytes, validity_bytes,
                             alignof(uint8_t)) ||
      !required_buffer_valid(p.coordinate_x, p.coordinate_x_extent_bytes,
                             coordinate_bytes, alignof(double)) ||
      !required_buffer_valid(p.coordinate_y, p.coordinate_y_extent_bytes,
                             coordinate_bytes, alignof(double)) ||
      !optional_buffer_valid(p.coordinate_status,
                             p.coordinate_status_extent_bytes, p.count,
                             alignof(uint8_t)) ||
      !required_buffer_valid(p.height_out, p.height_out_extent_bytes,
                             coordinate_bytes, alignof(double)) ||
      !required_buffer_valid(p.detail_status, p.detail_status_extent_bytes,
                             p.count, alignof(uint8_t)))
    return false;

  if (ranges_overlap(p.height_out, coordinate_bytes, p.detail_status, p.count) ||
      ranges_overlap(p.height_out, coordinate_bytes, p.dem, dem_bytes) ||
      ranges_overlap(p.height_out, coordinate_bytes, p.validity,
                     validity_bytes) ||
      ranges_overlap(p.height_out, coordinate_bytes, p.coordinate_x,
                     coordinate_bytes) ||
      ranges_overlap(p.height_out, coordinate_bytes, p.coordinate_y,
                     coordinate_bytes) ||
      ranges_overlap(p.height_out, coordinate_bytes, p.coordinate_status,
                     p.count) ||
      ranges_overlap(p.detail_status, p.count, p.dem, dem_bytes) ||
      ranges_overlap(p.detail_status, p.count, p.validity, validity_bytes) ||
      ranges_overlap(p.detail_status, p.count, p.coordinate_x,
                     coordinate_bytes) ||
      ranges_overlap(p.detail_status, p.count, p.coordinate_y,
                     coordinate_bytes))
    return false;
  if (p.coordinate_status != nullptr &&
      ranges_overlap(p.detail_status, p.count, p.coordinate_status, p.count) &&
      !exact_alias(p.detail_status, p.count, p.coordinate_status, p.count))
    return false;
  return true;
}

bool valid_rpc(const cugeo_raster_ortho_rpc_params_v1 &p) noexcept {
  constexpr uint32_t kAllowedFlags = CUGEO_RASTER_ORTHO_RPC_HAS_FOOTPRINT;
  if (p.abi_size != sizeof(p) || (p.flags & ~kAllowedFlags) != 0 ||
      p.count == 0 || !finite_values(p.rpc, CUGEO_RASTER_ORTHO_RPC_VALUE_COUNT) ||
      !finite_values(p.correction, 6))
    return false;
  for (size_t index = 7; index <= 11; ++index) {
    if (p.rpc[index] <= 0.0) return false;
  }
  if ((p.flags & CUGEO_RASTER_ORTHO_RPC_HAS_FOOTPRINT) != 0 &&
      (!std::isfinite(p.footprint_min_longitude) ||
       !std::isfinite(p.footprint_min_latitude) ||
       !std::isfinite(p.footprint_max_longitude) ||
       !std::isfinite(p.footprint_max_latitude) ||
       p.footprint_min_longitude == p.footprint_max_longitude ||
       p.footprint_min_latitude >= p.footprint_max_latitude))
    return false;

  size_t coordinate_bytes;
  if (!checked_mul(p.count, sizeof(double), &coordinate_bytes) ||
      !required_buffer_valid(p.longitude_sample,
                             p.longitude_sample_extent_bytes, coordinate_bytes,
                             alignof(double)) ||
      !required_buffer_valid(p.latitude_line, p.latitude_line_extent_bytes,
                             coordinate_bytes, alignof(double)) ||
      !required_buffer_valid(p.height, p.height_extent_bytes, coordinate_bytes,
                             alignof(double)) ||
      !optional_buffer_valid(p.terrain_status, p.terrain_status_extent_bytes,
                             p.count, alignof(uint8_t)) ||
      !optional_buffer_valid(p.horizontal_status,
                             p.horizontal_status_extent_bytes, p.count,
                             alignof(uint8_t)) ||
      !required_buffer_valid(p.detail_status, p.detail_status_extent_bytes,
                             p.count, alignof(uint8_t)) ||
      !required_buffer_valid(p.public_status, p.public_status_extent_bytes,
                             p.count, alignof(uint8_t)))
    return false;

  if (ranges_overlap(p.longitude_sample, coordinate_bytes, p.latitude_line,
                     coordinate_bytes) ||
      ranges_overlap(p.longitude_sample, coordinate_bytes, p.height,
                     coordinate_bytes) ||
      ranges_overlap(p.latitude_line, coordinate_bytes, p.height,
                     coordinate_bytes) ||
      ranges_overlap(p.longitude_sample, coordinate_bytes, p.terrain_status,
                     p.count) ||
      ranges_overlap(p.longitude_sample, coordinate_bytes, p.horizontal_status,
                     p.count) ||
      ranges_overlap(p.latitude_line, coordinate_bytes, p.terrain_status,
                     p.count) ||
      ranges_overlap(p.latitude_line, coordinate_bytes, p.horizontal_status,
                     p.count) ||
      ranges_overlap(p.detail_status, p.count, p.public_status, p.count) ||
      ranges_overlap(p.detail_status, p.count, p.longitude_sample,
                     coordinate_bytes) ||
      ranges_overlap(p.detail_status, p.count, p.latitude_line,
                     coordinate_bytes) ||
      ranges_overlap(p.detail_status, p.count, p.height, coordinate_bytes) ||
      ranges_overlap(p.public_status, p.count, p.longitude_sample,
                     coordinate_bytes) ||
      ranges_overlap(p.public_status, p.count, p.latitude_line,
                     coordinate_bytes) ||
      ranges_overlap(p.public_status, p.count, p.height, coordinate_bytes))
    return false;
  if (p.terrain_status != nullptr &&
      ranges_overlap(p.detail_status, p.count, p.terrain_status, p.count) &&
      !exact_alias(p.detail_status, p.count, p.terrain_status, p.count))
    return false;
  if (p.horizontal_status != nullptr &&
      ranges_overlap(p.public_status, p.count, p.horizontal_status, p.count) &&
      !exact_alias(p.public_status, p.count, p.horizontal_status, p.count))
    return false;
  if (ranges_overlap(p.detail_status, p.count, p.horizontal_status, p.count) ||
      ranges_overlap(p.public_status, p.count, p.terrain_status, p.count))
    return false;
  return true;
}

bool valid_roi_adjust(const cugeo_raster_ortho_roi_adjust_params_v1 &p) noexcept {
  if (p.abi_size != sizeof(p) || p.flags != 0 || p.count == 0 ||
      p.source_origin_x >= kMaximumExactHalfInteger ||
      p.source_origin_y >= kMaximumExactHalfInteger)
    return false;
  size_t coordinate_bytes;
  return checked_mul(p.count, sizeof(double), &coordinate_bytes) &&
         required_buffer_valid(p.x, p.x_extent_bytes, coordinate_bytes,
                               alignof(double)) &&
         required_buffer_valid(p.y, p.y_extent_bytes, coordinate_bytes,
                               alignof(double)) &&
         required_buffer_valid(p.public_status, p.public_status_extent_bytes,
                               p.count, alignof(uint8_t)) &&
         !ranges_overlap(p.x, coordinate_bytes, p.y, coordinate_bytes) &&
         !ranges_overlap(p.x, coordinate_bytes, p.public_status, p.count) &&
         !ranges_overlap(p.y, coordinate_bytes, p.public_status, p.count);
}

size_t reduction_blocks(size_t count) noexcept {
  return block_count(count, kMaximumReductionBlocks);
}

bool bounds_scratch_bytes(size_t count, size_t *bytes) noexcept {
  if (count == 0 || bytes == nullptr) return false;
  return checked_mul(reduction_blocks(count), sizeof(BoundsPartial), bytes);
}

bool valid_bounds(const cugeo_raster_ortho_bounds_params_v2 &p) noexcept {
  if (p.abi_size != sizeof(p) || p.flags != 0 || p.reserved != 0 ||
      p.count == 0 || p.source_width == 0 || p.source_height == 0 ||
      p.source_width > kMaximumExactInteger ||
      p.source_height > kMaximumExactInteger ||
      (p.interpolation != CUGEO_RASTER_ORTHO_DEM_NEAREST &&
       p.interpolation != CUGEO_RASTER_ORTHO_DEM_BILINEAR))
    return false;
  size_t coordinate_bytes, required_scratch;
  if (!checked_mul(p.count, sizeof(double), &coordinate_bytes) ||
      !bounds_scratch_bytes(p.count, &required_scratch) ||
      !required_buffer_valid(p.x, p.x_extent_bytes, coordinate_bytes,
                             alignof(double)) ||
      !required_buffer_valid(p.y, p.y_extent_bytes, coordinate_bytes,
                             alignof(double)) ||
      !required_buffer_valid(p.detail_status, p.detail_status_extent_bytes,
                             p.count, alignof(uint8_t)) ||
      !required_buffer_valid(p.public_status, p.public_status_extent_bytes,
                             p.count, alignof(uint8_t)) ||
      !required_buffer_valid(p.scratch, p.scratch_bytes, required_scratch,
                             alignof(BoundsPartial)) ||
      !required_buffer_valid(p.result, p.result_extent_bytes,
                             sizeof(cugeo_raster_ortho_bounds_result_v2),
                             alignof(cugeo_raster_ortho_bounds_result_v2)))
    return false;
  return !ranges_overlap(p.x, coordinate_bytes, p.y, coordinate_bytes) &&
         !ranges_overlap(p.scratch, required_scratch, p.x, coordinate_bytes) &&
         !ranges_overlap(p.scratch, required_scratch, p.y, coordinate_bytes) &&
         !ranges_overlap(p.scratch, required_scratch, p.detail_status, p.count) &&
         !ranges_overlap(p.scratch, required_scratch, p.public_status, p.count) &&
         !ranges_overlap(p.detail_status, p.count, p.public_status, p.count) &&
         !ranges_overlap(p.detail_status, p.count, p.x, coordinate_bytes) &&
         !ranges_overlap(p.detail_status, p.count, p.y, coordinate_bytes) &&
         !ranges_overlap(p.public_status, p.count, p.x, coordinate_bytes) &&
         !ranges_overlap(p.public_status, p.count, p.y, coordinate_bytes) &&
         !ranges_overlap(p.result, sizeof(*p.result), p.scratch,
                         required_scratch) &&
         !ranges_overlap(p.result, sizeof(*p.result), p.x, coordinate_bytes) &&
         !ranges_overlap(p.result, sizeof(*p.result), p.y, coordinate_bytes) &&
         !ranges_overlap(p.result, sizeof(*p.result), p.detail_status, p.count) &&
         !ranges_overlap(p.result, sizeof(*p.result), p.public_status, p.count);
}

bool valid_sample_status(
    const cugeo_raster_ortho_sample_status_params_v1 &p) noexcept {
  size_t required_scratch;
  if (p.abi_size != sizeof(p) || p.flags != 0 || p.count == 0 ||
      !checked_mul(reduction_blocks(p.count), sizeof(SampleStatusPartial),
                   &required_scratch) ||
      !required_buffer_valid(p.status, p.status_extent_bytes, p.count,
                             alignof(uint8_t)) ||
      !required_buffer_valid(p.scratch, p.scratch_bytes, required_scratch,
                             alignof(SampleStatusPartial)) ||
      !required_buffer_valid(p.result, p.result_extent_bytes,
                             sizeof(cugeo_raster_ortho_sample_status_result_v1),
                             alignof(cugeo_raster_ortho_sample_status_result_v1)))
    return false;
  return !ranges_overlap(p.scratch, required_scratch, p.status, p.count) &&
         !ranges_overlap(p.result, sizeof(*p.result), p.status, p.count) &&
         !ranges_overlap(p.result, sizeof(*p.result), p.scratch,
                         required_scratch);
}

__global__ void generate_grid(cugeo_raster_ortho_grid_params_v1 p) {
  const size_t count = p.width * p.height;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += stride) {
    const size_t row = index / p.width;
    const size_t column = index % p.width;
    const double pixel_x = static_cast<double>(p.destination_x + column) + 0.5;
    const double pixel_y = static_cast<double>(p.destination_y + row) + 0.5;
    p.x[index] = p.transform[0] + p.transform[1] * pixel_x +
                 p.transform[2] * pixel_y;
    p.y[index] = p.transform[3] + p.transform[4] * pixel_x +
                 p.transform[5] * pixel_y;
  }
}

__device__ bool validity_bit(const uint8_t *validity, size_t index) {
  return validity == nullptr ||
         (validity[index / 8] & (uint8_t{1} << (index % 8))) != 0;
}

template <typename T>
__device__ uint8_t load_height(const cugeo_raster_ortho_dem_params_v1 &p,
                               size_t row, size_t column, double *height) {
  const size_t validity_index = row * p.dem_width + column;
  if (!validity_bit(p.validity, validity_index))
    return CUGEO_RASTER_ORTHO_DETAIL_DEM_MASKED;
  const auto *address = static_cast<const uint8_t *>(p.dem) +
                        row * p.dem_row_stride + column * p.dem_pixel_stride;
  const T raw_value = *reinterpret_cast<const T *>(address);
  const double raw = static_cast<double>(raw_value);
  if (p.has_nodata != 0) {
    const T typed_nodata = static_cast<T>(p.nodata);
    if ((isnan(p.nodata) && isnan(raw)) || raw_value == typed_nodata)
      return CUGEO_RASTER_ORTHO_DETAIL_DEM_NODATA;
  }
  if (!isfinite(raw)) return CUGEO_RASTER_ORTHO_DETAIL_DEM_NONFINITE_SAMPLE;
  const double converted = raw * p.scale + p.offset;
  if (!isfinite(converted)) return CUGEO_RASTER_ORTHO_DETAIL_DEM_NONFINITE_HEIGHT;
  *height = converted;
  return CUGEO_RASTER_ORTHO_DETAIL_OK;
}

template <typename T>
__device__ uint8_t sample_nearest(const cugeo_raster_ortho_dem_params_v1 &p,
                                  double x, double y, double *height) {
  if (x < 0.0 || y < 0.0 || x >= static_cast<double>(p.dem_width) ||
      y >= static_cast<double>(p.dem_height))
    return CUGEO_RASTER_ORTHO_DETAIL_DEM_COVERAGE;
  return load_height<T>(p, static_cast<size_t>(floor(y)),
                        static_cast<size_t>(floor(x)), height);
}

template <typename T>
__device__ uint8_t sample_bilinear(const cugeo_raster_ortho_dem_params_v1 &p,
                                   double x, double y, double *height) {
  if (!isfinite(x) || !isfinite(y))
    return CUGEO_RASTER_ORTHO_DETAIL_DEM_COORDINATE;
  uint8_t status=CUGEO_RASTER_ORTHO_DETAIL_DEM_COVERAGE;
  const bool valid=cugeo::raster::terrain::bilinear(
      x-0.5,y-0.5,p.dem_width,p.dem_height,
      [&](size_t row,size_t column,double &value) {
        status=load_height<T>(p,row,column,&value);
        return status==CUGEO_RASTER_ORTHO_DETAIL_OK;
      },*height);
  if (!valid && status==CUGEO_RASTER_ORTHO_DETAIL_OK)
    return CUGEO_RASTER_ORTHO_DETAIL_DEM_NONFINITE_HEIGHT;
  return status;
}

template <typename T, bool kNearest>
__global__ void sample_dem(cugeo_raster_ortho_dem_params_v1 p) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < p.count; index += stride) {
    uint8_t status = CUGEO_RASTER_ORTHO_DETAIL_OK;
    double height = nan("");
    if (p.coordinate_status != nullptr && p.coordinate_status[index] != 0) {
      status = CUGEO_RASTER_ORTHO_DETAIL_DEM_COORDINATE;
    } else {
      const double coordinate_x = p.coordinate_x[index];
      const double coordinate_y = p.coordinate_y[index];
      double pixel_x = p.coordinate_to_dem_pixel[0] +
                       p.coordinate_to_dem_pixel[1] * coordinate_x +
                       p.coordinate_to_dem_pixel[2] * coordinate_y;
      double pixel_y = p.coordinate_to_dem_pixel[3] +
                       p.coordinate_to_dem_pixel[4] * coordinate_x +
                       p.coordinate_to_dem_pixel[5] * coordinate_y;
      pixel_x -= static_cast<double>(p.dem_origin_x);
      pixel_y -= static_cast<double>(p.dem_origin_y);
      if (!isfinite(pixel_x) || !isfinite(pixel_y)) {
        status = CUGEO_RASTER_ORTHO_DETAIL_DEM_COORDINATE;
      } else if constexpr (kNearest) {
        status = sample_nearest<T>(p, pixel_x, pixel_y, &height);
      } else {
        status = sample_bilinear<T>(p, pixel_x, pixel_y, &height);
      }
    }
    p.height_out[index] = status == CUGEO_RASTER_ORTHO_DETAIL_OK ? height : nan("");
    p.detail_status[index] = status;
  }
}

__device__ void rpc_failure(const cugeo_raster_ortho_rpc_params_v1 &p,
                            size_t index, uint8_t detail,
                            uint8_t public_status) {
  p.longitude_sample[index] = nan("");
  p.latitude_line[index] = nan("");
  p.detail_status[index] = detail;
  p.public_status[index] = public_status;
}

__global__ void evaluate_rpc00b(cugeo_raster_ortho_rpc_params_v1 p) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < p.count; index += stride) {
    const uint8_t terrain =
        p.terrain_status == nullptr ? uint8_t{0} : p.terrain_status[index];
    const uint8_t horizontal =
        p.horizontal_status == nullptr ? uint8_t{0} : p.horizontal_status[index];
    if (terrain != CUGEO_RASTER_ORTHO_DETAIL_OK) {
      rpc_failure(p, index, terrain, CUGEO_RASTER_ORTHO_PIXEL_TERRAIN);
      continue;
    }
    if (horizontal != 0) {
      rpc_failure(p, index, CUGEO_RASTER_ORTHO_DETAIL_HORIZONTAL_COORDINATE,
                  CUGEO_RASTER_ORTHO_PIXEL_HORIZONTAL_COORDINATE);
      continue;
    }
    const double longitude = p.longitude_sample[index];
    const double latitude = p.latitude_line[index];
    const double height = p.height[index];
    if (!isfinite(longitude) || !isfinite(latitude) || !isfinite(height)) {
      rpc_failure(p, index, CUGEO_RASTER_ORTHO_DETAIL_RPC_NUMERICAL,
                  CUGEO_RASTER_ORTHO_PIXEL_SENSOR);
      continue;
    }
    const bool crosses_antimeridian =
        p.footprint_min_longitude > p.footprint_max_longitude;
    const bool longitude_outside =
        crosses_antimeridian
            ? (longitude < p.footprint_min_longitude &&
               longitude > p.footprint_max_longitude)
            : (longitude < p.footprint_min_longitude ||
               longitude > p.footprint_max_longitude);
    if ((p.flags & CUGEO_RASTER_ORTHO_RPC_HAS_FOOTPRINT) != 0 &&
        (longitude_outside || latitude < p.footprint_min_latitude ||
         latitude > p.footprint_max_latitude)) {
      rpc_failure(p, index, CUGEO_RASTER_ORTHO_DETAIL_RPC_FOOTPRINT,
                  CUGEO_RASTER_ORTHO_PIXEL_SENSOR);
      continue;
    }
    double sample, line;
    if (!cugeo_rpc_evaluate(p.rpc, p.correction, longitude, latitude, height, sample, line)) {
      rpc_failure(p, index, CUGEO_RASTER_ORTHO_DETAIL_RPC_NUMERICAL,
                  CUGEO_RASTER_ORTHO_PIXEL_SENSOR);
      continue;
    }
    p.longitude_sample[index] = sample;
    p.latitude_line[index] = line;
    p.detail_status[index] = CUGEO_RASTER_ORTHO_DETAIL_OK;
    p.public_status[index] = CUGEO_RASTER_ORTHO_PIXEL_VALID;
  }
}

__global__ void adjust_roi_origin(cugeo_raster_ortho_roi_adjust_params_v1 p) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < p.count; index += stride) {
    if (p.public_status[index] == CUGEO_RASTER_ORTHO_PIXEL_VALID) {
      p.x[index] -= static_cast<double>(p.source_origin_x);
      p.y[index] -= static_cast<double>(p.source_origin_y);
    }
  }
}

__device__ void reduce_shared(double *min_x, double *min_y, double *max_x,
                              double *max_y, uint64_t *valid,
                              uint64_t *invalid,
                              uint64_t detailed_status_counts
                                  [kDetailFailureCount][kThreads]) {
  for (unsigned offset = blockDim.x / 2; offset != 0; offset /= 2) {
    __syncthreads();
    if (threadIdx.x < offset) {
      const unsigned other = threadIdx.x + offset;
      min_x[threadIdx.x] = fmin(min_x[threadIdx.x], min_x[other]);
      min_y[threadIdx.x] = fmin(min_y[threadIdx.x], min_y[other]);
      max_x[threadIdx.x] = fmax(max_x[threadIdx.x], max_x[other]);
      max_y[threadIdx.x] = fmax(max_y[threadIdx.x], max_y[other]);
      valid[threadIdx.x] += valid[other];
      invalid[threadIdx.x] += invalid[other];
      for (unsigned detail = 0; detail < kDetailFailureCount; ++detail) {
        detailed_status_counts[detail][threadIdx.x] +=
            detailed_status_counts[detail][other];
      }
    }
  }
  __syncthreads();
}

__device__ bool source_footprint_fully_inside(double x, double y,
                                              size_t source_width,
                                              size_t source_height,
                                              uint32_t interpolation) {
  if (!isfinite(x) || !isfinite(y)) return false;
  if (interpolation == CUGEO_RASTER_ORTHO_DEM_NEAREST)
    return x >= 0.0 && y >= 0.0 && x < static_cast<double>(source_width) &&
           y < static_cast<double>(source_height);
  size_t x0, x1, y0, y1;
  double wx, wy;
  return cugeo_raster_sampling::bilinear_axis(x, source_width, x0, x1, wx) &&
         cugeo_raster_sampling::bilinear_axis(y, source_height, y0, y1, wy);
}

__global__ void reduce_bounds_partials(
    const double *x, const double *y, uint8_t *detail_status,
    uint8_t *public_status, size_t source_width, size_t source_height,
    uint32_t interpolation, size_t count, BoundsPartial *partials) {
  __shared__ double shared_min_x[kThreads];
  __shared__ double shared_min_y[kThreads];
  __shared__ double shared_max_x[kThreads];
  __shared__ double shared_max_y[kThreads];
  __shared__ uint64_t shared_valid[kThreads];
  __shared__ uint64_t shared_invalid[kThreads];
  __shared__ uint64_t
      shared_detailed_status_counts[kDetailFailureCount][kThreads];
  double min_x = CUDART_INF;
  double min_y = CUDART_INF;
  double max_x = -CUDART_INF;
  double max_y = -CUDART_INF;
  uint64_t valid = 0;
  uint64_t invalid = 0;
  for (unsigned detail = 0; detail < kDetailFailureCount; ++detail) {
    shared_detailed_status_counts[detail][threadIdx.x] = 0;
  }
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += stride) {
    const double coordinate_x = x[index];
    const double coordinate_y = y[index];
    if (public_status[index] != CUGEO_RASTER_ORTHO_PIXEL_VALID) {
      ++invalid;
    } else if (!isfinite(coordinate_x) || !isfinite(coordinate_y)) {
      detail_status[index] = CUGEO_RASTER_ORTHO_DETAIL_RPC_NUMERICAL;
      public_status[index] = CUGEO_RASTER_ORTHO_PIXEL_SENSOR;
      ++invalid;
    } else if (!source_footprint_fully_inside(
                   coordinate_x, coordinate_y, source_width, source_height,
                   interpolation)) {
      detail_status[index] = CUGEO_RASTER_ORTHO_DETAIL_SOURCE_OUTSIDE;
      public_status[index] = CUGEO_RASTER_ORTHO_PIXEL_OUTSIDE_SOURCE;
      ++invalid;
    } else {
      min_x = fmin(min_x, coordinate_x);
      min_y = fmin(min_y, coordinate_y);
      max_x = fmax(max_x, coordinate_x);
      max_y = fmax(max_y, coordinate_y);
      ++valid;
    }
    if (public_status[index] != CUGEO_RASTER_ORTHO_PIXEL_VALID) {
      const uint8_t detail = detail_status[index];
      if (detail >= CUGEO_RASTER_ORTHO_DETAIL_DEM_COORDINATE &&
          detail <= CUGEO_RASTER_ORTHO_DETAIL_SOURCE_OUTSIDE) {
        ++shared_detailed_status_counts[detail - 1][threadIdx.x];
      }
    }
  }
  shared_min_x[threadIdx.x] = min_x;
  shared_min_y[threadIdx.x] = min_y;
  shared_max_x[threadIdx.x] = max_x;
  shared_max_y[threadIdx.x] = max_y;
  shared_valid[threadIdx.x] = valid;
  shared_invalid[threadIdx.x] = invalid;
  reduce_shared(shared_min_x, shared_min_y, shared_max_x, shared_max_y,
                shared_valid, shared_invalid, shared_detailed_status_counts);
  if (threadIdx.x == 0) {
    BoundsPartial result;
    result.min_x = shared_min_x[0];
    result.min_y = shared_min_y[0];
    result.max_x = shared_max_x[0];
    result.max_y = shared_max_y[0];
    result.valid_count = shared_valid[0];
    result.invalid_count = shared_invalid[0];
    for (unsigned detail = 0; detail < kDetailFailureCount; ++detail) {
      result.detailed_status_counts[detail] =
          shared_detailed_status_counts[detail][0];
    }
    result.reserved = 0;
    partials[blockIdx.x] = result;
  }
}

__global__ void finalize_bounds(const BoundsPartial *partials,
                                size_t partial_count,
                                cugeo_raster_ortho_bounds_result_v2 *result) {
  __shared__ double shared_min_x[kThreads];
  __shared__ double shared_min_y[kThreads];
  __shared__ double shared_max_x[kThreads];
  __shared__ double shared_max_y[kThreads];
  __shared__ uint64_t shared_valid[kThreads];
  __shared__ uint64_t shared_invalid[kThreads];
  __shared__ uint64_t
      shared_detailed_status_counts[kDetailFailureCount][kThreads];
  double min_x = CUDART_INF;
  double min_y = CUDART_INF;
  double max_x = -CUDART_INF;
  double max_y = -CUDART_INF;
  uint64_t valid = 0;
  uint64_t invalid = 0;
  for (unsigned detail = 0; detail < kDetailFailureCount; ++detail) {
    shared_detailed_status_counts[detail][threadIdx.x] = 0;
  }
  for (size_t index = threadIdx.x; index < partial_count; index += blockDim.x) {
    const BoundsPartial partial = partials[index];
    min_x = fmin(min_x, partial.min_x);
    min_y = fmin(min_y, partial.min_y);
    max_x = fmax(max_x, partial.max_x);
    max_y = fmax(max_y, partial.max_y);
    valid += partial.valid_count;
    invalid += partial.invalid_count;
    for (unsigned detail = 0; detail < kDetailFailureCount; ++detail) {
      shared_detailed_status_counts[detail][threadIdx.x] +=
          partial.detailed_status_counts[detail];
    }
  }
  shared_min_x[threadIdx.x] = min_x;
  shared_min_y[threadIdx.x] = min_y;
  shared_max_x[threadIdx.x] = max_x;
  shared_max_y[threadIdx.x] = max_y;
  shared_valid[threadIdx.x] = valid;
  shared_invalid[threadIdx.x] = invalid;
  reduce_shared(shared_min_x, shared_min_y, shared_max_x, shared_max_y,
                shared_valid, shared_invalid, shared_detailed_status_counts);
  if (threadIdx.x == 0) {
    result->abi_size = sizeof(*result);
    result->flags = shared_valid[0] == 0 ? 0 : CUGEO_RASTER_ORTHO_BOUNDS_HAS_VALID;
    result->valid_count = shared_valid[0];
    result->min_x = shared_valid[0] == 0 ? nan("") : shared_min_x[0];
    result->min_y = shared_valid[0] == 0 ? nan("") : shared_min_y[0];
    result->max_x = shared_valid[0] == 0 ? nan("") : shared_max_x[0];
    result->max_y = shared_valid[0] == 0 ? nan("") : shared_max_y[0];
    result->invalid_count = shared_invalid[0];
    for (unsigned detail = 0; detail < kDetailFailureCount; ++detail) {
      result->detailed_status_counts[detail] =
          shared_detailed_status_counts[detail][0];
    }
    result->reserved = 0;
  }
}

__device__ void reduce_status_shared(uint64_t counts[6][kThreads]) {
  for (unsigned offset = blockDim.x / 2; offset != 0; offset /= 2) {
    __syncthreads();
    if (threadIdx.x < offset) {
      for (unsigned status = 0; status < 6; ++status)
        counts[status][threadIdx.x] += counts[status][threadIdx.x + offset];
    }
  }
  __syncthreads();
}

__global__ void reduce_sample_status_partials(
    const uint8_t *status, size_t count, SampleStatusPartial *partials) {
  __shared__ uint64_t shared_counts[6][kThreads];
  for (unsigned code = 0; code < 6; ++code)
    shared_counts[code][threadIdx.x] = 0;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += stride) {
    const uint8_t code = status[index];
    if (code < 6) ++shared_counts[code][threadIdx.x];
  }
  reduce_status_shared(shared_counts);
  if (threadIdx.x == 0) {
    SampleStatusPartial result{};
    for (unsigned code = 0; code < 6; ++code)
      result.status_counts[code] = shared_counts[code][0];
    partials[blockIdx.x] = result;
  }
}

__global__ void finalize_sample_status(
    const SampleStatusPartial *partials, size_t partial_count,
    cugeo_raster_ortho_sample_status_result_v1 *result) {
  __shared__ uint64_t shared_counts[6][kThreads];
  for (unsigned code = 0; code < 6; ++code)
    shared_counts[code][threadIdx.x] = 0;
  for (size_t index = threadIdx.x; index < partial_count;
       index += blockDim.x) {
    for (unsigned code = 0; code < 6; ++code)
      shared_counts[code][threadIdx.x] += partials[index].status_counts[code];
  }
  reduce_status_shared(shared_counts);
  if (threadIdx.x == 0) {
    result->abi_size = sizeof(*result);
    result->flags = 0;
    for (unsigned code = 0; code < 6; ++code)
      result->status_counts[code] = shared_counts[code][0];
    result->reserved = 0;
  }
}

template <typename T>
int launch_dem(const cugeo_raster_ortho_dem_params_v1 *params,
               uint32_t interpolation, uintptr_t stream_value) noexcept {
  if (params == nullptr || !valid_dem<T>(*params) ||
      (interpolation != CUGEO_RASTER_ORTHO_DEM_NEAREST &&
       interpolation != CUGEO_RASTER_ORTHO_DEM_BILINEAR))
    return cudaErrorInvalidValue;
  const unsigned blocks = block_count(params->count);
  const auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  if (interpolation == CUGEO_RASTER_ORTHO_DEM_NEAREST)
    sample_dem<T, true><<<blocks, kThreads, 0, stream>>>(*params);
  else
    sample_dem<T, false><<<blocks, kThreads, 0, stream>>>(*params);
  return cudaPeekAtLastError();
}

}  // namespace

extern "C" uint32_t cugeo_raster_ortho_cuda_abi_version(void) noexcept {
  return CUGEO_RASTER_ORTHO_CUDA_ABI_VERSION;
}

extern "C" int cugeo_raster_ortho_cuda_generate_grid(
    const cugeo_raster_ortho_grid_params_v1 *params, uintptr_t stream_value) noexcept {
  if (params == nullptr || !valid_grid(*params))
    return cudaErrorInvalidValue;
  generate_grid<<<block_count(params->width * params->height), kThreads, 0,
                  reinterpret_cast<cudaStream_t>(stream_value)>>>(*params);
  return cudaPeekAtLastError();
}

extern "C" int cugeo_raster_ortho_cuda_sample_dem_i16(
    const cugeo_raster_ortho_dem_params_v1 *params, uint32_t interpolation,
    uintptr_t stream) noexcept {
  return launch_dem<int16_t>(params, interpolation, stream);
}

extern "C" int cugeo_raster_ortho_cuda_sample_dem_i32(
    const cugeo_raster_ortho_dem_params_v1 *params, uint32_t interpolation,
    uintptr_t stream) noexcept {
  return launch_dem<int32_t>(params, interpolation, stream);
}

extern "C" int cugeo_raster_ortho_cuda_sample_dem_f32(
    const cugeo_raster_ortho_dem_params_v1 *params, uint32_t interpolation,
    uintptr_t stream) noexcept {
  return launch_dem<float>(params, interpolation, stream);
}

extern "C" int cugeo_raster_ortho_cuda_sample_dem_f64(
    const cugeo_raster_ortho_dem_params_v1 *params, uint32_t interpolation,
    uintptr_t stream) noexcept {
  return launch_dem<double>(params, interpolation, stream);
}

extern "C" int cugeo_raster_ortho_cuda_evaluate_rpc00b(
    const cugeo_raster_ortho_rpc_params_v1 *params,
    uintptr_t stream_value) noexcept {
  if (params == nullptr || !valid_rpc(*params))
    return cudaErrorInvalidValue;
  evaluate_rpc00b<<<block_count(params->count), kThreads, 0,
                    reinterpret_cast<cudaStream_t>(stream_value)>>>(*params);
  return cudaPeekAtLastError();
}

extern "C" int cugeo_raster_ortho_cuda_adjust_roi_origin(
    const cugeo_raster_ortho_roi_adjust_params_v1 *params,
    uintptr_t stream_value) noexcept {
  if (params == nullptr || !valid_roi_adjust(*params))
    return cudaErrorInvalidValue;
  adjust_roi_origin<<<block_count(params->count), kThreads, 0,
                      reinterpret_cast<cudaStream_t>(stream_value)>>>(*params);
  return cudaPeekAtLastError();
}

extern "C" int cugeo_raster_ortho_cuda_bounds_scratch_bytes(
    size_t count, size_t *scratch_bytes) noexcept {
  if (!bounds_scratch_bytes(count, scratch_bytes)) return cudaErrorInvalidValue;
  return cudaSuccess;
}

extern "C" int cugeo_raster_ortho_cuda_reduce_bounds(
    const cugeo_raster_ortho_bounds_params_v2 *params,
    uintptr_t stream_value) noexcept {
  if (params == nullptr || !valid_bounds(*params))
    return cudaErrorInvalidValue;
  const size_t blocks = reduction_blocks(params->count);
  auto *partials = static_cast<BoundsPartial *>(params->scratch);
  const auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  reduce_bounds_partials<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
      params->x, params->y, params->detail_status, params->public_status,
      params->source_width, params->source_height, params->interpolation,
      params->count, partials);
  cudaError_t result = cudaPeekAtLastError();
  if (result != cudaSuccess) return result;
  finalize_bounds<<<1, kThreads, 0, stream>>>(partials, blocks, params->result);
  return cudaPeekAtLastError();
}

extern "C" int cugeo_raster_ortho_cuda_reduce_sample_status(
    const cugeo_raster_ortho_sample_status_params_v1 *params,
    uintptr_t stream_value) noexcept {
  if (params == nullptr || !valid_sample_status(*params))
    return cudaErrorInvalidValue;
  const size_t blocks = reduction_blocks(params->count);
  auto *partials = static_cast<SampleStatusPartial *>(params->scratch);
  const auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  reduce_sample_status_partials<<<static_cast<unsigned>(blocks), kThreads, 0,
                                  stream>>>(params->status, params->count,
                                            partials);
  cudaError_t result = cudaPeekAtLastError();
  if (result != cudaSuccess) return result;
  finalize_sample_status<<<1, kThreads, 0, stream>>>(partials, blocks,
                                                     params->result);
  return cudaPeekAtLastError();
}

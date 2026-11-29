// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "table_validity_kernels.hpp"
#include "cub_launch_limit.hpp"
#include "cuda_status.hpp"

#include <cub/device/device_for.cuh>
#include <cuda_runtime_api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

namespace cugeo::geometry::cudf::detail {
namespace {

__device__ bool row_valid(DeviceContentRequest const request,
                          std::uint64_t row,
                          DeviceValidationStatus* status) {
  if (request.validity_encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID) return true;
  auto const* validity = reinterpret_cast<std::uint8_t const*>(request.validity);
  if (request.validity_encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW) {
    auto const value = validity[row];
    if (value > 1) {
      atomicMax(&status->content_error, kDeviceContentInvalidValidity);
      return false;
    }
    return value != 0;
  }
  auto const bit = request.validity_bit_offset + row;
  return (validity[bit / 8] & (std::uint8_t{1} << (bit % 8))) != 0;
}

__device__ bool valid_utf8(std::uint8_t const* data, std::uint64_t size) {
  std::uint64_t index{};
  while (index < size) {
    auto const first = data[index++];
    if (first <= 0x7f) continue;
    std::uint32_t codepoint{};
    std::uint32_t continuation{};
    std::uint32_t minimum{};
    if (first >= 0xc2 && first <= 0xdf) {
      codepoint = first & 0x1f; continuation = 1; minimum = 0x80;
    } else if (first >= 0xe0 && first <= 0xef) {
      codepoint = first & 0x0f; continuation = 2; minimum = 0x800;
    } else if (first >= 0xf0 && first <= 0xf4) {
      codepoint = first & 0x07; continuation = 3; minimum = 0x10000;
    } else {
      return false;
    }
    if (continuation > size - index) return false;
    for (std::uint32_t count = 0; count < continuation; ++count) {
      auto const byte = data[index++];
      if ((byte & 0xc0) != 0x80) return false;
      codepoint = (codepoint << 6) | (byte & 0x3f);
    }
    if (codepoint < minimum || codepoint > 0x10ffff ||
        (codepoint >= 0xd800 && codepoint <= 0xdfff)) return false;
  }
  return true;
}

__device__ std::int64_t text_offset(DeviceContentRequest const& request,
                                    std::uint64_t index) {
  if (request.text_offset_width == sizeof(std::int64_t)) {
    return reinterpret_cast<std::int64_t const*>(request.text_offsets)[index];
  }
  return reinterpret_cast<std::int32_t const*>(request.text_offsets)[index];
}

__global__ void validate_content(DeviceContentRequest request,
                                 DeviceValidationStatus* status) {
  auto const offsets_layout = request.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT ||
                              request.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
  if (request.row_count == 0 && offsets_layout && blockIdx.x == 0 &&
      threadIdx.x == 0) {
    auto const initial = text_offset(request, 0);
    if (initial < 0 ||
        static_cast<std::uint64_t>(initial) > request.text_chars_bytes) {
      atomicMax(&status->content_error, kDeviceContentInvalidTextOffsets);
    }
  }
  for (auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row < request.row_count;
       row += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    auto const valid = row_valid(request, row, status);
    if (!valid) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&status->null_count), 1ULL);
    }
    if (valid && request.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) {
      auto const value = reinterpret_cast<std::uint8_t const*>(request.values)[row];
      if (value > 1) {
        atomicMax(&status->content_error, kDeviceContentInvalidBoolean);
      }
    } else if (offsets_layout) {
      auto const start = text_offset(request, row);
      auto const end = text_offset(request, row + 1);
      if (start < 0 || end < start ||
          static_cast<std::uint64_t>(end) > request.text_chars_bytes) {
        atomicMax(&status->content_error,
                  kDeviceContentInvalidTextOffsets);
      } else if (!valid && end != start) {
        atomicMax(&status->content_error,
                  kDeviceContentInvalidTextNullRange);
      } else if (valid && end != start &&
                 request.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT &&
                 !valid_utf8(
                     reinterpret_cast<std::uint8_t const*>(request.text_chars) +
                         start,
                     static_cast<std::uint64_t>(end - start))) {
        atomicMax(&status->content_error, kDeviceContentInvalidUtf8);
      }
    }
  }
}

// Writes word `word` of the packed LSB0 mask: the validity of rows
// [32 * word, 32 * word + 32) below row_count; the bits past row_count are clear.
// A bitmask source is read only in the bytes that hold those rows.
struct PackMaskWord final {
  DeviceMaskPackRequest request;
  __device__ void operator()(std::uint64_t word) const {
    reinterpret_cast<unsigned int*>(request.output)[word] = packed(word);
  }
  __device__ unsigned int packed(std::uint64_t word) const {
    auto const* validity = reinterpret_cast<std::uint8_t const*>(request.validity);
    auto const first = word * 32;
    auto const count = request.row_count - first < 32 ? request.row_count - first : 32;
    if (request.validity_encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW) {
      unsigned int bits{};
#pragma unroll
      for (unsigned bit = 0; bit < 32; ++bit) {
        if (bit < count && validity[first + bit] != 0) bits |= 1U << bit;
      }
      return bits;
    }
    auto const start = request.validity_bit_offset + first;
    auto const last_byte = (start + count - 1) / 8;
    std::uint64_t bits{};
#pragma unroll
    for (unsigned byte = 0; byte < 5; ++byte) {
      if (start / 8 + byte <= last_byte) {
        bits |= std::uint64_t{validity[start / 8 + byte]} << (8 * byte);
      }
    }
    bits >>= start % 8;
    return static_cast<unsigned int>(count == 32 ? bits : bits & ((std::uint64_t{1} << count) - 1));
  }
};

struct FlagStatus final {
  std::uint8_t* statuses;
  std::uint8_t first_failure;
  bool keep_status;
  std::uint64_t refusal_statuses;
  DeviceFlagSummary* summary;
  __device__ void operator()(std::uint64_t row) const {
    auto const status = statuses[row];
    auto const flagged = status >= first_failure;
    statuses[row] = flagged ? (keep_status ? status : std::uint8_t{1}) : std::uint8_t{0};
    if (!flagged || summary == nullptr) return;
    if (status < 64 && (refusal_statuses & (std::uint64_t{1} << status)) != 0) {
      atomicMin(&summary->refusal, static_cast<unsigned long long>(row) << 8 | status);
    }
    atomicAdd(&summary->rows, 1ull);
    atomicMin(&summary->first, static_cast<unsigned long long>(row) << 8 | status);
  }
};

struct RejectionMarks final {
  std::uint8_t const* marks;
  cugeo_geometry_cudf_rejection_encoding encoding;
  DeviceRejectionMarks* summary;
  __device__ void operator()(std::uint64_t row) const {
    auto const mark = marks[row];
    if (mark == 0) return;
    bool const valid = encoding == CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS
        ? mark <= CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN ||
          (mark >= CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE && mark <= CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX)
        : mark == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH || mark == CUGEO_GEOMETRY_CUDF_IO_ERROR;
    if (valid) atomicOr(&summary->present, 1u << mark);
    else atomicOr(&summary->invalid, 1u);
  }
};
static_assert(CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX < 32 && CUGEO_GEOMETRY_CUDF_IO_ERROR < 32 && CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH < 32);

unsigned grid_size(std::uint64_t rows) noexcept {
  if (rows == 0) return 0;
  auto const blocks = (rows + 255) / 256;
  return static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
}

}

cugeo_geometry_cudf_status launch_rejection_marks_kernel(std::uint8_t const* marks, std::uint64_t rows,
    cugeo_geometry_cudf_rejection_encoding encoding, DeviceRejectionMarks* summary, ::cuda::stream_ref stream) noexcept {
  if (rows > kCubLaunchItems) return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  (void)cudaGetLastError();
  return cuda_status(cub::DeviceFor::Bulk(rows, RejectionMarks{marks, encoding, summary}, stream.get()));
}

cugeo_geometry_cudf_status launch_table_content_validation_kernel(
    DeviceContentRequest const& request, CUdeviceptr status,
    ::cuda::stream_ref stream) noexcept {
  auto const blocks = request.row_count == 0 &&
                              (request.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT ||
                               request.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY)
                        ? 1U
                        : grid_size(request.row_count);
  if (blocks == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  (void)cudaGetLastError();
  validate_content<<<blocks, 256, 0, stream.get()>>>(
      request, reinterpret_cast<DeviceValidationStatus*>(status));
  return cuda_status(cudaGetLastError());
}

cugeo_geometry_cudf_status launch_table_mask_pack_kernel(
    DeviceMaskPackRequest const& request, ::cuda::stream_ref stream) noexcept {
  if (request.row_count == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  auto const words = request.row_count / 32 + (request.row_count % 32 == 0 ? 0 : 1);
  if (words > kCubLaunchItems) return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  (void)cudaGetLastError();
  return cuda_status(cub::DeviceFor::Bulk(words, PackMaskWord{request}, stream.get()));
}

cugeo_geometry_cudf_status launch_status_flags_kernel(std::uint8_t* statuses, std::uint64_t rows,
                                        std::uint8_t first_failure, bool keep_status,
                                        std::uint64_t refusal_statuses,
                                        DeviceFlagSummary* summary,
                                        ::cuda::stream_ref stream) noexcept {
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (rows > kCubLaunchItems) return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  (void)cudaGetLastError();
  return cuda_status(cub::DeviceFor::Bulk(
      rows, FlagStatus{statuses, first_failure, keep_status, refusal_statuses, summary}, stream.get()));
}

}

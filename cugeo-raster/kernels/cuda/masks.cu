// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/raster/masks_cuda_internal.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include "sample_conversion.cuh"

namespace {
constexpr size_t threads = 256;

unsigned blocks(size_t count) {
  const size_t needed = count / threads + (count % threads != 0);
  return static_cast<unsigned>(needed < 65535 ? needed : 65535);
}

template <typename T>
__device__ uint8_t mask_value(const uint8_t *address, uint32_t kind, double nodata) {
  const T sample = *reinterpret_cast<const T *>(address);
  if (kind == 1) {
    const double value = static_cast<double>(sample);
    return (isnan(nodata) ? isnan(value) : value == nodata) ? 0 : 255;
  }
  if (kind == 2 && sizeof(T) == sizeof(uint16_t)) {
    const unsigned value = static_cast<unsigned>(sample);
    return value == 0 ? 0 : static_cast<uint8_t>(max(1u, value * 255u / 65535u));
  }
  return static_cast<uint8_t>(sample);
}

__global__ void sample_mask(CugeoRasterMaskSampleParams p) {
  const size_t count = p.destination_width * p.destination_height;
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    const size_t row = i / p.destination_width;
    const size_t col = i % p.destination_width;
    const auto *map = p.destination_to_source;
    const double x = map[0] + map[1] * (static_cast<double>(p.destination_x + col) + 0.5);
    const double y = map[3] + map[5] * (static_cast<double>(p.destination_y + row) + 0.5);
    uint8_t value = 0;
    if (p.has_source && x >= 0 && y >= 0 && x < static_cast<double>(p.image_width) &&
        y < static_cast<double>(p.image_height) &&
        x >= p.physical_bounds[0] && y >= p.physical_bounds[1] &&
        x < p.physical_bounds[2] && y < p.physical_bounds[3]) {
      if (p.kind == 0) {
        value = 255;
      } else {
        const size_t sx = static_cast<size_t>(fmin(floor(x * p.storage_scale[0]), static_cast<double>(p.storage_width - 1)));
        const size_t sy = static_cast<size_t>(fmin(floor(y * p.storage_scale[1]), static_cast<double>(p.storage_height - 1)));
        if (sx >= p.source_x && sy >= p.source_y && sx - p.source_x < p.source_width &&
            sy - p.source_y < p.source_height) {
          const auto *address = static_cast<const uint8_t *>(p.source) +
              (sy - p.source_y) * p.source_row_stride + (sx - p.source_x) * p.source_pixel_stride;
          switch (p.dtype) {
            case 1: value = mask_value<uint8_t>(address, p.kind, p.nodata); break;
            case 2: value = mask_value<uint16_t>(address, p.kind, p.nodata); break;
            case 3: value = mask_value<int16_t>(address, p.kind, p.nodata); break;
            case 4: value = mask_value<int32_t>(address, p.kind, p.nodata); break;
            case 5: value = mask_value<float>(address, p.kind, p.nodata); break;
            case 6: value = mask_value<double>(address, p.kind, p.nodata); break;
          }
        }
      }
    }
    p.destination[row * p.destination_row_stride + col * p.destination_pixel_stride] = value;
  }
}

__global__ void combine_masks(CugeoRasterMaskCombineParams p) {
  const size_t count = p.width * p.height;
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    const size_t row = i / p.width, col = i % p.width;
    const auto *input = p.source + row * p.source_row_stride + col * p.source_pixel_stride;
    uint8_t value = 0;
    for (size_t band = 0; band < p.bands; ++band) {
      if (input[band * p.source_band_stride] != 0) { value = 255; break; }
    }
    p.destination[row * p.destination_row_stride + col * p.destination_pixel_stride] = value;
  }
}

__global__ void unpack_mask(CugeoRasterMaskUnpackParams p) {
  const size_t count = p.width * p.height;
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    const size_t row = i / p.width, col = i % p.width;
    const size_t bit = p.source_bit_offset + col;
    const unsigned shift = p.fill_order == 1 ? 7 - bit % 8 : bit % 8;
    const uint8_t value = (p.source[row * p.source_row_stride + bit / 8] >> shift) & 1;
    p.destination[row * p.destination_row_stride + col * p.destination_pixel_stride] = value ? 255 : 0;
  }
}

template <typename Source, typename Destination>
__global__ void finish_pixels(CugeoRasterMaskFinishParams p) {
  const size_t count = p.width * p.height;
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += step) {
    const size_t row = i / p.width, col = i % p.width;
    const bool replace =
        (p.mode == 1 && p.mask[row * p.mask_row_stride + col * p.mask_pixel_stride] == 0) ||
        (p.mode == 2 && p.coverage[row * p.coverage_row_stride + col * p.coverage_pixel_stride] == 0);
    const auto *source = reinterpret_cast<const Source *>(p.source + row * p.source_row_stride + col * p.source_pixel_stride);
    auto *destination = reinterpret_cast<Destination *>(p.destination + row * p.destination_row_stride + col * p.destination_pixel_stride);
    if (replace) *destination = cugeo_raster_samples::read_convert<Destination>(p.fill);
    else if constexpr (std::is_same_v<Source, Destination>) *destination = *source;
    else *destination = cugeo_raster_samples::read_convert<Destination>(static_cast<double>(*source));
  }
}

template <typename Source>
cudaError_t finish_destination(const CugeoRasterMaskFinishParams &p, cudaStream_t stream) {
  const auto grid = blocks(p.width * p.height);
  switch (p.destination_dtype) {
    case 1: finish_pixels<Source, uint8_t><<<grid, threads, 0, stream>>>(p); break;
    case 2: finish_pixels<Source, uint16_t><<<grid, threads, 0, stream>>>(p); break;
    case 3: finish_pixels<Source, int16_t><<<grid, threads, 0, stream>>>(p); break;
    case 4: finish_pixels<Source, int32_t><<<grid, threads, 0, stream>>>(p); break;
    case 5: finish_pixels<Source, float><<<grid, threads, 0, stream>>>(p); break;
    case 6: finish_pixels<Source, double><<<grid, threads, 0, stream>>>(p); break;
    default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

__global__ void pack_mask(CugeoRasterMaskPackParams p) {
  const size_t row_bytes = (p.width + 7) / 8;
  const size_t count = row_bytes * p.height;
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += step) {
    const size_t row = i / row_bytes, byte = i % row_bytes;
    uint8_t packed = 0;
    for (unsigned bit = 0; bit < 8; ++bit) {
      const size_t col = byte * 8 + bit;
      if (col < p.width && p.source[row * p.source_row_stride + col] != 0)
        packed |= static_cast<uint8_t>(1u << (7 - bit));
    }
    p.destination[row * p.destination_row_stride + byte] = packed;
  }
}

struct FinishLaunch {
  const CugeoRasterMaskFinishParams *parameters;
  size_t bands;
};

template <typename Params, typename Launch>
int enqueue(const Params *params, uintptr_t stream_value, void **event_out, Launch launch) {
  if (event_out == nullptr) return cudaErrorInvalidValue;
  *event_out = nullptr;
  if (params == nullptr) return cudaErrorInvalidValue;
  cudaEvent_t event = nullptr;
  auto result = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
  if (result != cudaSuccess) return result;
  const auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  result = launch(*params, stream);
  if (result == cudaSuccess) result = cudaGetLastError();
  if (result == cudaSuccess) result = cudaEventRecord(event, stream);
  if (result != cudaSuccess) {
    if (cudaStreamSynchronize(stream) != cudaSuccess || cudaEventDestroy(event) != cudaSuccess)
      std::abort();
    return result;
  }
  *event_out = event;
  return cudaSuccess;
}
} // namespace

extern "C" int cugeo_raster_masks_cuda_sample(const CugeoRasterMaskSampleParams *p,
                                              uintptr_t stream, void **event) {
  return enqueue(p, stream, event, [](const auto &v, cudaStream_t s) {
    sample_mask<<<blocks(v.destination_width * v.destination_height), threads, 0, s>>>(v);
    return cudaSuccess;
  });
}
extern "C" int cugeo_raster_masks_cuda_combine(const CugeoRasterMaskCombineParams *p,
                                               uintptr_t stream, void **event) {
  return enqueue(p, stream, event, [](const auto &v, cudaStream_t s) {
    combine_masks<<<blocks(v.width * v.height), threads, 0, s>>>(v);
    return cudaSuccess;
  });
}
extern "C" int cugeo_raster_masks_cuda_unpack(const CugeoRasterMaskUnpackParams *p,
                                              uintptr_t stream, void **event) {
  return enqueue(p, stream, event, [](const auto &v, cudaStream_t s) {
    unpack_mask<<<blocks(v.width * v.height), threads, 0, s>>>(v);
    return cudaSuccess;
  });
}

extern "C" int cugeo_raster_masks_cuda_unpack_uploaded(const CugeoRasterMaskUnpackParams *p,
    const uint8_t *host, uint8_t *device, size_t bytes, uintptr_t stream, void **event) {
  return enqueue(p, stream, event, [=](const auto &v, cudaStream_t s) {
    const auto result = cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, s);
    if (result != cudaSuccess) return result;
    unpack_mask<<<blocks(v.width * v.height), threads, 0, s>>>(v);
    return cudaSuccess;
  });
}

extern "C" int cugeo_raster_masks_cuda_finish_pixels(const CugeoRasterMaskFinishParams *p,
    size_t bands, uintptr_t stream, void **event) {
  const FinishLaunch launch{p, bands};
  return enqueue(&launch, stream, event, [](const auto &v, cudaStream_t s) {
    for (size_t band = 0; band < v.bands; ++band) {
      const auto &item = v.parameters[band];
      cudaError_t status;
      switch (item.source_dtype) {
        case 1: status = finish_destination<uint8_t>(item, s); break;
        case 2: status = finish_destination<uint16_t>(item, s); break;
        case 3: status = finish_destination<int16_t>(item, s); break;
        case 4: status = finish_destination<int32_t>(item, s); break;
        case 5: status = finish_destination<float>(item, s); break;
        case 6: status = finish_destination<double>(item, s); break;
        default: return cudaErrorInvalidValue;
      }
      if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
  });
}

extern "C" int cugeo_raster_masks_cuda_pack(const CugeoRasterMaskPackParams *p,
    uintptr_t stream, void **event) {
  return enqueue(p, stream, event, [](const auto &v, cudaStream_t s) {
    pack_mask<<<blocks(((v.width + 7) / 8) * v.height), threads, 0, s>>>(v);
    return cudaSuccess;
  });
}

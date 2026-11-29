// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <nvtx3/nvToolsExt.h>

namespace {
__global__ void u16_to_f32(const uint16_t* source, float* destination, size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += size_t(blockDim.x) * gridDim.x) {
    destination[i] = static_cast<float>(source[i]);
  }
}

__global__ void inverse_status(const uint8_t* input, uint8_t* output,
                               size_t count, unsigned long long* counts) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const unsigned mask = __activemask();
  const unsigned code = i < count ? input[i] : 7;
  if (i < count) output[i] = code <= 1 ? uint8_t(code) : uint8_t(3);
  for (unsigned kind = 0; kind < 7; ++kind) {
    const unsigned selected = __ballot_sync(mask, i < count && (code < 6 ? code : 6) == kind);
    if ((threadIdx.x & 31) == 0 && selected)
      atomicAdd(counts + kind, static_cast<unsigned long long>(__popc(selected)));
  }
}
}

extern "C" int cugeo_local_ortho_cast(const uint16_t* source, float* destination,
                                      size_t count, cudaStream_t stream) {
  if (source == nullptr || destination == nullptr || count == 0 || stream == nullptr)
    return int(cudaErrorInvalidValue);
  const size_t blocks = (count + 255) / 256;
  u16_to_f32<<<unsigned(blocks), 256, 0, stream>>>(source, destination, count);
  return int(cudaGetLastError());
}

extern "C" int cugeo_local_ortho_status(const uint8_t* input, uint8_t* output,
                                       size_t count, unsigned long long* counts,
                                       cudaStream_t stream) {
  if (!input || !output || !counts || !stream) return int(cudaErrorInvalidValue);
  if (count == 0) return int(cudaSuccess);
  inverse_status<<<unsigned((count + 255) / 256), 256, 0, stream>>>(input, output, count, counts);
  return int(cudaGetLastError());
}

extern "C" void cugeo_local_ortho_range_push(const char* label) {
  nvtxRangePushA(label);
}
extern "C" void cugeo_local_ortho_range_pop() {
  nvtxRangePop();
}

namespace {
__global__ void merge_validity(const uint8_t* tile, uint8_t* full, size_t offset, size_t count) {
  const size_t first = offset / 8;
  const size_t last = (offset + count - 1) / 8;
  for (size_t byte = first + size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       byte <= last; byte += size_t(blockDim.x) * gridDim.x) {
    uint8_t mask = 0, value = 0;
    for (unsigned bit = 0; bit < 8; ++bit) {
      const size_t index = byte * 8 + bit;
      if (index >= offset && index - offset < count) {
        const size_t local = index - offset;
        mask |= uint8_t(1u << bit);
        value |= uint8_t(((tile[local / 8] >> (local % 8)) & 1u) << bit);
      }
    }
    full[byte] = uint8_t((full[byte] & uint8_t(~mask)) | value);
  }
}

__global__ void summarize_result(const float* pixels, const uint8_t* status,
                                const uint8_t* validity, size_t count,
                                unsigned long long* summary) {
  for (size_t base = size_t(blockIdx.x) * blockDim.x; base < count;
       base += size_t(blockDim.x) * gridDim.x) {
    const size_t i = base + threadIdx.x;
    const unsigned code = i < count ? status[i] : 7;
    const unsigned mask = __activemask();
    bool bad = false;
    if (i < count) {
      const bool valid = ((validity[i / 8] >> (i % 8)) & 1u) != 0;
      bad = code > 3 || valid != (code == 0) || !isfinite(pixels[i]) || ((pixels[i] != 0.f) != valid);
    }
    for (unsigned kind = 0; kind < 5; ++kind) {
      const unsigned selected = __ballot_sync(mask, i < count && (kind == 4 ? bad : code == kind));
      if ((threadIdx.x & 31) == 0 && selected)
        atomicAdd(summary + kind, static_cast<unsigned long long>(__popc(selected)));
    }
  }
}
}

extern "C" int cugeo_local_ortho_merge_validity(const uint8_t* tile, uint8_t* full,
                                                size_t offset, size_t count, cudaStream_t stream) {
  if (!tile || !full || !stream || count == 0 || offset > SIZE_MAX - count)
    return int(cudaErrorInvalidValue);
  const size_t bytes = (offset + count - 1) / 8 - offset / 8 + 1;
  merge_validity<<<unsigned(std::min(size_t(65535), (bytes + 255) / 256)), 256, 0, stream>>>(tile, full, offset, count);
  return int(cudaGetLastError());
}

extern "C" int cugeo_local_ortho_summarize(const float* pixels, const uint8_t* status,
                                          const uint8_t* validity, size_t count,
                                          unsigned long long* summary, cudaStream_t stream) {
  if (!pixels || !status || !validity || !summary || !stream || count == 0)
    return int(cudaErrorInvalidValue);
  summarize_result<<<unsigned(std::min(size_t(65535), (count + 255) / 256)), 256, 0, stream>>>(pixels, status, validity, count, summary);
  return int(cudaGetLastError());
}

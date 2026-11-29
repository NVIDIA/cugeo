// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

__global__ void produce_bytes(unsigned char *destination,const unsigned char *source,std::size_t count) {
  for(std::size_t i=threadIdx.x;i<count;i+=blockDim.x) destination[i]=source[i];
}
extern "C" int cugeo_geolocation_trace_produce(void *destination,const void *source,std::size_t count,std::uintptr_t stream) {
  produce_bytes<<<1,128,0,reinterpret_cast<cudaStream_t>(stream)>>>(static_cast<unsigned char *>(destination),static_cast<const unsigned char *>(source),count);
  return static_cast<int>(cudaGetLastError());
}

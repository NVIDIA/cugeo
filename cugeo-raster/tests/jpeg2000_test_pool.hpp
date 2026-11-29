// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cugeo/raster/raster.h"
#include <cstdlib>
#include <stdexcept>

class Jpeg2000TestPool {
 public:
  cugeo_raster_jpeg2000_pool *handle = nullptr;
  Jpeg2000TestPool(uintptr_t context, cugeo_raster_memory_resource *device,
                  cugeo_raster_memory_resource *pinned) {
    cugeo_raster_jpeg2000_pool_options_v1 options{};
    options.abi_size = sizeof(options);
    options.context = context;
    options.device_resource = device;
    options.pinned_resource = pinned;
    options.decoder_lanes = 2;
    cugeo_raster_error error{}; error.abi_size = sizeof(error);
    uint32_t status = 0;
    if (cugeo_raster_jpeg2000_pool_create_v1(&options, &status, &handle, &error) != 0 || status != 1 || !handle)
      throw std::runtime_error("create explicit test pool");
  }
  Jpeg2000TestPool(uintptr_t context, uint64_t device_bytes, uint64_t pinned_bytes) {
    cugeo_raster_memory_resource *resources[2]{};
    cugeo_raster_error error{}; error.abi_size = sizeof(error);
    for (unsigned side = 0; side != 2; ++side) {
      cugeo_raster_memory_resource_options_v1 options{};
      options.abi_size = sizeof(options);
      options.kind = CUGEO_RASTER_MEMORY_RESOURCE_CUDA_ASYNC_POOL;
      options.residency = side == 0 ? CUGEO_RASTER_RESIDENCY_CUDA_DEVICE : CUGEO_RASTER_RESIDENCY_PINNED_HOST;
      options.cuda_context = context;
      options.guaranteed_alignment_bytes = 256;
      options.hard_capacity_bytes = side == 0 ? device_bytes : pinned_bytes;
      options.record_capacity = 128;
      if (cugeo_raster_memory_resource_create_cuda_async_pool_v1(&options, &resources[side], &error) != 0)
        throw std::runtime_error("create test pool resource");
    }
    {
      Jpeg2000TestPool owner(context, resources[0], resources[1]);
      handle = owner.handle; owner.handle = nullptr;
    }
    for (auto *resource : resources) cugeo_raster_memory_resource_release(resource);
  }
  Jpeg2000TestPool(const Jpeg2000TestPool &) = delete;
  void close() {
    if (cugeo_raster_jpeg2000_pool_close_v1(&handle, nullptr) != 0) std::abort();
  }
  ~Jpeg2000TestPool() { close(); }
};

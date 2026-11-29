// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda.h>
#include <cstdint>
#include <stdexcept>

// Maps only the source bytes above a two-GiB virtual hole. Tests 64-bit source
// addressing with a small physical allocation rather than a giant input file.
class SparseDeviceSource final {
public:
  explicit SparseDeviceSource(std::size_t bytes, int device) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    std::size_t granularity{};
    check(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    offset = ((std::uint64_t{1} << 31) + granularity - 1) / granularity * granularity;
    mapped_ = (bytes + granularity - 1) / granularity * granularity;
    reserved_ = offset + mapped_;
    check(cuMemAddressReserve(&base_, reserved_, granularity, 0, 0));
    try {
      check(cuMemCreate(&handle_, mapped_, &prop, 0));
      created_ = true;
      check(cuMemMap(base_ + offset, mapped_, 0, handle_, 0));
      mapped_live_ = true;
      CUmemAccessDesc access{};
      access.location = prop.location;
      access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      check(cuMemSetAccess(base_ + offset, mapped_, &access, 1));
    } catch (...) { release(); throw; }
  }
  SparseDeviceSource(SparseDeviceSource const&) = delete;
  SparseDeviceSource& operator=(SparseDeviceSource const&) = delete;
  ~SparseDeviceSource() { release(); }
  std::uint8_t* data() const { return reinterpret_cast<std::uint8_t*>(base_); }
  std::uint64_t offset{};
private:
  static void check(CUresult status) {
    if (status != CUDA_SUCCESS) throw std::runtime_error("test sparse device source driver error " + std::to_string(status));
  }
  void release() noexcept {
    if (mapped_live_) (void)cuMemUnmap(base_ + offset, mapped_);
    if (created_) (void)cuMemRelease(handle_);
    if (base_) (void)cuMemAddressFree(base_, reserved_);
  }
  CUdeviceptr base_{};
  CUmemGenericAllocationHandle handle_{};
  std::size_t mapped_{}, reserved_{};
  bool mapped_live_{}, created_{};
};

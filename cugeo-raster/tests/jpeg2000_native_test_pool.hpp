// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
static int explicit_state_preparation(SourceBytes source, uintptr_t stream,
    uint64_t device_capacity, uint64_t pinned_capacity,
    void *device_resource, void *pinned_resource, void **out,
    NativeInfo *info, char *error, size_t cap) {
  if (out == nullptr) return kInvalid;
  *out = nullptr;
  void *owner = nullptr;
  int status = cugeo_raster_nvjpeg2k_decoder_open_impl(source, device_capacity,
      pinned_capacity, 1, {}, {}, device_resource, pinned_resource, &owner, info, error, cap);
  if (status == 0) {
    status = cugeo_raster_nvjpeg2k_prepare_impl(source, stream, owner, out, info, error, cap);
    if (cugeo_raster_nvjpeg2k_decoder_close_impl(owner) != 0) std::abort();
  }
  return status;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cugeo/raster/buffers.hpp>
#include <cugeo/raster/error.hpp>
#include <cugeo/raster/example.h>
#include <span>

namespace cugeo::raster::example {
inline void copy_shift_host(const raster_view<const std::uint16_t> &source,
                            const raster_view<std::uint16_t> &scratch,
                            const raster_view<std::uint16_t> &destination,
                            std::span<std::uint8_t> status) {
  for (auto location : {source.memory_residency, scratch.memory_residency,
                        destination.memory_residency}) {
    if (location != residency::host && location != residency::pinned_host)
      throw error(error_code::invalid_argument,
                  "example wrapper requires host views");
  }
  const auto src = source.native_warp_view();
  const auto tmp = scratch.native_warp_view();
  const auto dst = destination.native_warp_view();
  cugeo_raster_error diagnostic{};
  diagnostic.abi_size = sizeof(diagnostic);
  const auto code = cugeo_raster_example_copy_shift_host(
      &src, &tmp, &dst, status.data(), status.size(), &diagnostic);
  if (code != CUGEO_RASTER_SUCCESS)
    throw error(static_cast<error_code>(code), diagnostic.message);
}
} // namespace cugeo::raster::example

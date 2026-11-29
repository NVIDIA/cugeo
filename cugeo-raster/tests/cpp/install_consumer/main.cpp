// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/buffers.hpp>
#include <cugeo/raster/composite.hpp>
#include <cugeo/raster/cuda.hpp>
#include <cugeo/raster/error.hpp>
#include <cugeo/raster/io.hpp>
#include <cugeo/raster/jpeg2000.hpp>
#include <cugeo/raster/memory.hpp>
#include <cugeo/raster/ortho.hpp>
#include <cugeo/raster/warp.hpp>

#include <cstdint>
#include <type_traits>

int main(int argc, char **argv) {
  static_assert(!std::is_copy_constructible_v<cugeo::raster::dataset>);
  if (argc != 2) return 2;
  auto source = cugeo::raster::dataset::open(argv[1]);
  const auto info = source.image(0);
  return info.width == 1001 && info.height == 1001 &&
                 info.sample_type == CUGEO_RASTER_SAMPLE_UINT16
             ? 0
             : 1;
}

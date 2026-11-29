// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/raster.hpp>

#include <cstdint>
#include <type_traits>

static_assert(std::is_standard_layout<
                  cugeo::raster::raster_view_mut<std::uint16_t>>::value,
              "C++ raster view layout");
static_assert(std::is_trivially_copyable<
                  cugeo::raster::raster_view_mut<std::uint16_t>>::value,
              "C++ raster view ownership");
static_assert(!std::is_copy_constructible<cugeo::raster::memory_resource>::value,
              "C++ memory resource must retain one unique C handle");
static_assert(std::is_nothrow_move_constructible<
                  cugeo::raster::memory_resource>::value,
              "C++ memory resource move construction");
static_assert(!std::is_copy_constructible<cugeo::raster::memory_admission>::value,
              "C++ memory admission must retain one unique C handle");
static_assert(std::is_nothrow_move_constructible<
                  cugeo::raster::memory_lease>::value,
              "C++ memory lease move construction");

static_assert(!std::is_copy_constructible<cugeo::raster::io::jpeg2000::pool>::value,
              "C++ pool references use explicit clone");
static_assert(std::is_nothrow_move_constructible<cugeo::raster::io::jpeg2000::pool>::value,
              "C++ pool handles transfer ownership on move");

int main() { return 0; }

[[maybe_unused]] cugeo::raster::file_warp jpeg2000_file_consumer(
    const cugeo::raster::reproject_plan &geometry,
    const cugeo::raster::io::jpeg2000::source &source,
    const cugeo_raster_file_warp_options &options) {
  return cugeo::raster::file_warp::create(geometry, source, options);
}

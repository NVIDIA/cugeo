// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/raster.hpp>

#include <array>
#include <cstdint>

#if defined(CUGEO_RASTER_TEST_CONST_MUTABLE_VIEW)
using invalid_mutable_view = cugeo::raster::raster_view_mut<const std::uint16_t>;
int main() { return static_cast<int>(sizeof(invalid_mutable_view)); }
#elif defined(CUGEO_RASTER_TEST_CONST_WARP_DESTINATION)
int main() {
  std::array<std::uint16_t, 1> storage{};
  const auto source = cugeo::raster::raster_view<const std::uint16_t>::packed_bip(
      storage.data(), storage.size(), 1, 1, 1);
  const auto invalid_destination =
      cugeo::raster::raster_view<const std::uint16_t>::packed_bip(
          storage.data(), storage.size(), 1, 1, 1);
  auto warp = cugeo::raster::affine_warp::create<std::uint16_t>(
      1, 1, 1, 1, 1, {0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
  warp.execute<const std::uint16_t>(source, invalid_destination);
  return 0;
}
#else
#error "select a negative compile test"
#endif

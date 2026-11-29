// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api_boundary.hpp"
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
namespace cugeo::geometry::cudf::detail::osm_pbf {
inline unsigned grid(std::uint64_t n) {
  unsigned cap=65535;
  if(auto* text=std::getenv("CUGEO_GEOMETRY_CUDF_TEST_OSM_PBF_MAX_BLOCKS")) {
    auto end=text+std::strlen(text);auto parsed=std::from_chars(text,end,cap);
    if(parsed.ec!=std::errc{}||parsed.ptr!=end||!cap||cap>65535)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"OSM PBF test launch extent");
  }
  return static_cast<unsigned>(std::min<std::uint64_t>((n+127)/128,cap));
}
}

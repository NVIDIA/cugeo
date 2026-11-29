// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry_literal_contract.hpp"

extern "C" std::int32_t spatial_cases_postgis_srid(std::int32_t srid) noexcept {
  return cugeo::geometry::cudf::detail::canonical_postgis_srid(srid);
}

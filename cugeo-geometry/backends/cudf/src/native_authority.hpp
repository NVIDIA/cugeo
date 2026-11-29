// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <array>

namespace cugeo::geometry::cudf::detail {

struct NativeAuthorityResult final {
  cugeo_geometry_cudf_status status{CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE};
  std::array<char, CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES> diagnostic{};
  cugeo_geometry_cudf_digest256 qualification_digest{};
};

NativeAuthorityResult const& native_authority() noexcept;
bool spatial_contract_matches() noexcept;

}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "checked_gather.hpp"

namespace cugeo::geometry::cudf::detail {

cugeo_geometry_cudf_status launch_checked_gather_validation_kernel(
    DeviceCheckedGatherRequest const& request, void* status,
    ::cuda::stream_ref stream) noexcept;

}

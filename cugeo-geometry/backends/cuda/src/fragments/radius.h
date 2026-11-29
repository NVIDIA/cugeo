// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cugeo/geometry/cuda/api.h"
// Pure host descriptor validation. Does not read any binary64 radius payload.
// Prefix/extension/reserved checks belong to the public API envelope.
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_cpp_radius_validate(const cugeo_geometry_cuda_radius_desc*,uint64_t declared_pairs,const char**);

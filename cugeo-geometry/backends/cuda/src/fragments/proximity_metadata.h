// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "prepared_view.h"
#include <cstddef>
extern "C" int cugeo_geometry_cuda_cpp_proximity_metadata_start(uint64_t,uint8_t*,uint64_t*,int*,void*);
extern "C" int cugeo_geometry_cuda_cpp_proximity_metadata_step(const cugeo_geometry_cuda_prepared_view*,uint64_t,uint8_t*,uint64_t*,int*,void*);
extern "C" int cugeo_geometry_cuda_cpp_proximity_metadata_parents(uint64_t,uint8_t*,void*);
extern "C" int cugeo_geometry_cuda_cpp_proximity_metadata_reduce(const cugeo_geometry_cuda_prepared_view*,uint8_t*,void*,size_t*,int*,void*);

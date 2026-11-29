// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"
#include "../geometry/zones_view.h"
#include "group_domain.h"

namespace cugeo_geometry_cuda::preparation {
// Private synchronous entry for the C++ SDK. Dictionary and increasing-key
// proposals are call-scoped and checked over the complete uploaded key domain.
// The public device entry supplies neither proposal.
int prepare_device(const cugeo_geometry_cuda_rt_zones*,const cugeo_geometry_cuda_rt_options*,void* stream,cugeo_geometry_cuda_rt_cancel_token*,
    cugeo_geometry_cuda_rt_query_session**,cugeo_geometry_cuda_rt_query_stats*,uint64_t* d2d_bytes,
    const cugeo_geometry_cuda_group_dictionary::Dictionary*,bool increasing_keys = false);

// Prepare a physically compacted region relation while retaining its stable
// original-row lineage for pair consumers. The selected geometry and lineage
// are copied into the same retained index owner before this call returns.
int prepare_selected_device(const geometry::ZonesView*,const uint64_t* source_rows,
    const cugeo_geometry_cuda_rt_options*,void* stream,cugeo_geometry_cuda_rt_cancel_token*,cugeo_geometry_cuda_rt_query_session**,
    cugeo_geometry_cuda_rt_query_stats*,uint64_t* d2d_bytes,
    const cugeo_geometry_cuda_group_dictionary::Dictionary* = nullptr);
}

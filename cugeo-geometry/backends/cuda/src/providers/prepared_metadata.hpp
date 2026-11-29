// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Host request metadata only. This builder is shared by blocking execution,
// job execution, cursor construction and the package-private validation stage.
// The view contains device pointers, but the builder never dereferences them.
#include "cuda_cpp_internal.hpp"
#include "../fragments/query.h"
namespace cugeo_geometry_cuda::cuda_cpp {
struct Prepared {
    cugeo_geometry_cuda_prepared_view view{};
    cugeo_geometry_cuda_query_domain domain{};
    Prepared(Context* c,Geometry* points,Index* index,const cugeo_geometry_cuda_prepared_request& request) {
        require_point_region_families(index->family_mask);
        const auto& actual=index->identity; const auto& expected=request.expected_region_identity;
        require(same_identity(expected,actual),
            CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,"prepared region identity does not match expected geometry version");
        require(request.expected_key_version_hi==index->key_hi && request.expected_key_version_lo==index->key_lo,
            CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,"prepared group key version does not match expected key version");
        const bool point_left=request.operand_order==CUGEO_GEOMETRY_CUDA_POINT_REGION;
        const uint64_t extent = point_left ? points->rows : index->rows;
        require(request.left_offset<=extent && request.left_count<=extent-request.left_offset,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"declared SQL-left domain is out of range");
        domain = {point_left ? request.left_offset : 0, point_left ? request.left_count : points->rows,
                  point_left ? 0 : request.left_offset, point_left ? index->rows : request.left_count};
        domain.bounded_metrics=cugeo_geometry_cuda_cpp_pair_count_fits(domain.point_count,domain.region_count);
        domain.bounded_counts=cugeo_geometry_cuda_cpp_signed_pair_count_fits(domain.point_count,domain.region_count);
        view.struct_size=sizeof(view); view.abi_version=1;
        require(!cugeo_geometry_cuda_cpp_get_prepared_view(index->session,&view),CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"prepared provider view is unavailable");
        require(view.context==c->context,CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"prepared view belongs to another CUDA context");
    }
};
}

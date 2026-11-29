// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "sample_data.h"
#include <algorithm>
#include <iostream>
#include <vector>
using namespace cugeo::geometry::cuda;
int main() {
    try {
        sample_data data; sample_initialize(&data); auto c=create_context(sample_options());
        auto points=upload(c,data.point_desc),regions=upload(c,data.region_desc);
        auto keys=descriptor<cugeo_geometry_cuda_group_keys>(); keys.rows=2; keys.values=data.keys; keys.validity=data.key_validity;
        auto prepared=prepare(c,regions,keys); auto metadata=info(prepared); auto request=descriptor<cugeo_geometry_cuda_prepared_request>();
        request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS; request.left_count=7; request.expected_region_identity=metadata.region_identity;
        request.expected_key_version_hi=metadata.key_version_hi; request.expected_key_version_lo=metadata.key_version_lo;
        request.consumer=CUGEO_GEOMETRY_CUDA_NOT_EXISTS; auto pending=submit_prepared(c,points,prepared,request); auto selected=wait(pending);
        std::vector<uint64_t> rows(info(selected).length); auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_result_copy_selection_host(selected.get(),rows.data(),rows.size(),&d),d);
        if (rows!=std::vector<uint64_t>({2,3,4})) throw std::runtime_error("NOT EXISTS row domain mismatch");
        request.consumer=CUGEO_GEOMETRY_CUDA_EMIT_PAIRS; auto cursor=create_cursor(c,points,prepared,request);
        points.reset(); regions.reset(); prepared.reset(); c.reset();
        std::vector<std::pair<uint64_t,uint64_t>> actual;
        do {
            auto batch=next(cursor,1); if (info(batch).length) { uint64_t left=0,right=0;
                check(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(),&left,&right,1,&d),d); actual.emplace_back(left,right); }
        } while (info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
        std::sort(actual.begin(),actual.end());
        const std::vector<std::pair<uint64_t,uint64_t>> expected{{0,0},{0,1},{1,0},{5,1},{6,0},{6,1}};
        if (actual!=expected || info(cursor).state!=CUGEO_GEOMETRY_CUDA_CURSOR_DONE) throw std::runtime_error("cursor bag mismatch");
        std::cout<<"prepared NOT EXISTS: [2,3,4]; capacity-one cursor: six original row pairs\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "sample_data.h"
#include <array>
#include <iostream>
using namespace cugeo::geometry::cuda;
int main() {
    try {
        sample_data data; sample_initialize(&data); auto c=create_context(sample_options());
        auto points=upload(c,data.point_desc),regions=upload(c,data.region_desc);
        auto request=descriptor<cugeo_geometry_cuda_dwithin_pairs_request>(); request.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED; request.pair_count=7;
        const std::array<uint64_t,7> point_rows{0,1,2,3,4,5,6}; request.left_indices=point_rows.data(); request.right_indices=data.targets;
        request.left_indices_bytes=request.right_indices_bytes=56; request.radius=descriptor<cugeo_geometry_cuda_radius_desc>();
        request.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR; request.radius.scalar_validity=1; request.radius.count=1; request.radius.scalar_value=0;
        auto job=submit_dwithin_pairs(c,points,regions,request); points.reset(); regions.reset(); c.reset(); auto result=wait(job);
        std::array<uint8_t,7> values{},validity{}; auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_result_copy_booleans_host(result.get(),values.data(),validity.data(),7,&d),d);
        const std::array<uint8_t,7> expected_values{1,1,0,0,0,1,0},expected_validity{1,1,1,0,1,1,0};
        if(validity!=expected_validity) return 2;
        for(unsigned i=0;i<7;++i) if(validity[i] && values[i]!=expected_values[i]) return 2;
        std::cout<<"DWithin radius zero: true,true,false,NULL,false,true,NULL\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

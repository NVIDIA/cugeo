// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "constructor_client.h"
#include "cugeo/geometry/cuda/api.hpp"
#include "sample_data.h"
#include <iostream>
int main() {
    try {
        sample_data data; sample_initialize(&data);
        auto context=cugeo::geometry::cuda::create_context(sample_options());
        if (constructor_client(context.get())) return 3;
        auto points=cugeo::geometry::cuda::upload(context,data.point_desc),regions=cugeo::geometry::cuda::upload(context,data.region_desc);
        auto keys=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>(); keys.values=data.keys; keys.validity=data.key_validity; keys.rows=2;
        auto index=cugeo::geometry::cuda::prepare(context,regions,keys); regions.reset();
        // Intersects CountRows over every point row, bound to this exact index.
        const auto metadata=cugeo::geometry::cuda::info(index); auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_prepared_request>();
        request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS; request.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION; request.consumer=CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
        request.left_count=cugeo::geometry::cuda::info(context,points).rows; request.expected_region_identity=metadata.region_identity;
        request.expected_key_version_hi=metadata.key_version_hi; request.expected_key_version_lo=metadata.key_version_lo;
        auto result=cugeo::geometry::cuda::execute_prepared(context,points,index,request);
        if (cugeo::geometry::cuda::info(result).length!=2) return 2;
        int64_t ids[3],counts[3]; uint8_t validity[3]; auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_counts_host(result.get(),ids,validity,counts,3,&d),d);
        bool saw_key=false,saw_null=false;
        for (unsigned i=0;i<2;++i) { if (counts[i]!=3) return 3; if (validity[i] && ids[i]==7) saw_key=true; if (!validity[i]) saw_null=true; }
        if (!saw_key || !saw_null) return 4;
        std::cout<<"direct C++17 grouped Intersects: key 7 = 3, NULL = 3\n";
    } catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}

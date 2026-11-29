// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "../../examples/sample_data.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <vector>
using namespace cugeo::geometry::cuda;
int main() {
    try {
        sample_data data; sample_initialize(&data); constexpr uint64_t n=10000;
        std::vector<double> coordinates(n*4,1); std::vector<uint8_t> states(n,2),dimensions(n);
        auto descriptor=data.point_desc; descriptor.rows=descriptor.vertices=n; descriptor.coordinates=coordinates.data(); descriptor.coordinates_bytes=n*32;
        descriptor.states=states.data(); descriptor.states_bytes=n; descriptor.dimensions=dimensions.data(); descriptor.dimensions_bytes=n;
        auto options=sample_options(); options.point_tile=4096; options.work_per_launch=128; options.output_rows=n; options.host_output_bytes=4ull<<20;
        auto c=create_context(options); auto p=upload(c,descriptor),z=upload(c,data.region_desc);
        auto keys=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>(); keys.rows=2; keys.values=data.keys; keys.validity=data.key_validity; auto index=prepare(c,z,keys);
        auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_prepared_request>(); const auto metadata=info(index);
        request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS; request.left_count=n; request.expected_region_identity=metadata.region_identity;
        request.expected_key_version_hi=metadata.key_version_hi; request.expected_key_version_lo=metadata.key_version_lo;
        auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        std::cout<<"{\"points\":"<<n<<",\"regions\":2,\"pair_matches\":"<<2*n<<",\"cursor_capacity\":4096,\"samples\":{";
        for (unsigned method=1;method<7;++method) {
            std::vector<double> times;
            for (unsigned iteration=0;iteration<13;++iteration) {
                const auto begin=std::chrono::steady_clock::now();
                if (method==4 || method==6) {
                    request.operation=method==6 ? CUGEO_GEOMETRY_CUDA_CONTAINS : CUGEO_GEOMETRY_CUDA_INTERSECTS;
                    request.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION; request.consumer=CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
                    auto cursor=create_cursor(c,p,index,request); uint64_t total=0;
                    do { auto batch=next(cursor,4096); total+=info(batch).length; } while (info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
                    if (total!=(method==6 ? 0 : 2*n)) throw std::runtime_error("cursor cardinality mismatch");
                } else {
                    request.operation=method==5 ? CUGEO_GEOMETRY_CUDA_WITHIN : CUGEO_GEOMETRY_CUDA_INTERSECTS;
                    request.consumer=method<2 || method==5 ? CUGEO_GEOMETRY_CUDA_COUNT_ROWS : method==2 ? CUGEO_GEOMETRY_CUDA_EXISTS : CUGEO_GEOMETRY_CUDA_NOT_EXISTS;
                    auto out=execute_prepared(c,p,index,request);
                    const auto length=info(out).length,expected=method<2 ? 2 : method==5 ? 1 : method==2 ? n : 0;
                    if (length!=expected) throw std::runtime_error("result cardinality mismatch");
                    if (!iteration && method<2) { int64_t k[2],counts[2]; uint8_t valid[2];
                        check(cugeo_geometry_cuda_result_copy_counts_host(out.get(),k,valid,counts,2,&d),d);
                        if (counts[0]!=n || counts[1]!=n) throw std::runtime_error("count mismatch"); }
                    if (!iteration && method==2) { std::vector<uint64_t> ids(n); check(cugeo_geometry_cuda_result_copy_selection_host(out.get(),ids.data(),n,&d),d);
                        for (uint64_t i=0;i<n;++i) if (ids[i]!=i) throw std::runtime_error("selection identity mismatch"); }
                }
                const double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
                if (iteration>=3) times.push_back(elapsed);
            }
            const char* names[]={nullptr,"prepared_counts","exists","not_exists","cursor_complete_bag","within_counts","cursor_sparse_exact"};
            if (method>1) std::cout<<','; std::cout<<'"'<<names[method]<<"\":[";
            for (size_t i=0;i<times.size();++i) { if (i) std::cout<<','; std::cout<<times[i]; } std::cout<<']';
        }
        auto memory=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>(); check(cugeo_geometry_cuda_context_get_memory_info(c.get(),&memory,&d),d);
        std::cout<<"},\"peak_owned_bytes\":"<<memory.owned_device_peak_bytes<<"}\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

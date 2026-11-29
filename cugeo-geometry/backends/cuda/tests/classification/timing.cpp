// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Standalone installed-library timing client. This file has no private native
// headers and can be copied outside the checkout and compiled with a C++17
// compiler, -I<prefix>/include -L<prefix>/lib -lcugeo_geometry_cuda.
#include <cugeo/geometry/cuda/api.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <vector>
using namespace cugeo::geometry::cuda;
int main() {
    try {
        constexpr uint64_t rows=65536;
        std::vector<double> coordinates(rows*4);
        std::vector<uint8_t> states(rows,2),dimensions(rows,0);
        std::vector<uint64_t> targets(rows,0);
        for (uint64_t i=0;i<rows;++i) {
            coordinates[4*i]=i%3==0 ? 0 : i%3==1 ? .5 : 2;
            coordinates[4*i+1]=.5;
        }
        const double polygon[]={0,0,0,0,1,0,0,0,1,1,0,0,0,1,0,0,0,0,0,0};
        const uint64_t row_parts[]={0,1},part_rings[]={0,1},ring_coordinates[]={0,5};
        const uint8_t state=2,dimension=0,family=3;
        auto options=descriptor<cugeo_geometry_cuda_context_options>(); options.profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes=256ull<<20;  options.host_output_bytes=1ull<<20;
        options.output_rows=rows; options.point_tile=rows; options.work_per_launch=256;
        auto c=create_context(options); auto pd=descriptor<cugeo_geometry_cuda_geometry_desc>(),zd=descriptor<cugeo_geometry_cuda_geometry_desc>();
        pd.kind=CUGEO_GEOMETRY_CUDA_POINT; pd.rows=pd.vertices=rows; pd.coordinate_stride_bytes=32;
        pd.coordinates=coordinates.data(); pd.coordinates_bytes=coordinates.size()*8; pd.states=states.data(); pd.states_bytes=rows;
        pd.dimensions=dimensions.data(); pd.dimensions_bytes=rows; pd.identity={1,1,1,1,CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,0};
        zd.kind=CUGEO_GEOMETRY_CUDA_REGION; zd.rows=zd.parts=zd.rings=1; zd.vertices=5; zd.coordinate_stride_bytes=32;
        zd.coordinates=polygon; zd.coordinates_bytes=sizeof(polygon); zd.states=&state; zd.dimensions=&dimension; zd.families=&family;
        zd.states_bytes=zd.dimensions_bytes=zd.families_bytes=1;
        zd.row_parts=row_parts; zd.row_parts_bytes=sizeof(row_parts); zd.part_rings=part_rings; zd.part_rings_bytes=sizeof(part_rings);
        zd.ring_coordinates=ring_coordinates; zd.ring_coordinates_bytes=sizeof(ring_coordinates); zd.identity={2,2,2,2,CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,0};
        auto p=upload(c,pd),z=upload(c,zd);
        auto request=descriptor<cugeo_geometry_cuda_point_region_request>(); request.targets=targets.data(); request.target_count=rows;
        auto legacy=descriptor<cugeo_geometry_cuda_pairs_request>(); legacy.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS; legacy.targets=targets.data(); legacy.target_count=rows;
        auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); std::vector<uint8_t> values(rows),valid(rows);
        for (uint32_t operation=0;operation<=5;++operation) {
            request.operation=operation; request.operand_order=(operation==CUGEO_GEOMETRY_CUDA_CONTAINS || operation==CUGEO_GEOMETRY_CUDA_COVERS) ? CUGEO_GEOMETRY_CUDA_REGION_POINT : CUGEO_GEOMETRY_CUDA_POINT_REGION;
            std::vector<double> samples; uint64_t launches=0,scratch=0;
            for (unsigned iteration=0;iteration<35;++iteration) {
                const auto start=std::chrono::steady_clock::now();
                auto stats=descriptor<cugeo_geometry_cuda_stats>(); cugeo_geometry_cuda_result* raw=nullptr;
                const auto status=operation ? cugeo_geometry_cuda_evaluate_point_region(c.get(),p.get(),z.get(),&request,&raw,&stats,&d)
                                            : cugeo_geometry_cuda_evaluate_pairs(c.get(),p.get(),z.get(),&legacy,&raw,&stats,&d);
                check(status,d); result r(raw); r.reset();
                const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                if (iteration>=5) samples.push_back(ms);
                launches=stats.kernel_launches; scratch=stats.scratch_bytes;
            }
            // Correctness is checked separately from the timed device-result
            // lifecycle, including the output resource's release.
            cugeo_geometry_cuda_result* raw=nullptr;
            check(operation ? cugeo_geometry_cuda_evaluate_point_region(c.get(),p.get(),z.get(),&request,&raw,nullptr,&d)
                            : cugeo_geometry_cuda_evaluate_pairs(c.get(),p.get(),z.get(),&legacy,&raw,nullptr,&d),d);
            result r(raw); check(cugeo_geometry_cuda_result_copy_booleans_host(r.get(),values.data(),valid.data(),rows,&d),d);
            for (uint64_t i=0;i<rows;++i) {
                const bool expected=operation==CUGEO_GEOMETRY_CUDA_CONTAINS || operation==CUGEO_GEOMETRY_CUDA_WITHIN ? i%3==1 : i%3!=2;
                if (valid[i]!=1 || values[i]!=expected) throw std::runtime_error("timed output mismatch");
            }
            std::sort(samples.begin(),samples.end());
            std::cout<<"{\"rows\":"<<rows<<",\"operation\":"<<operation<<",\"warm_samples\":30,\"median_ms\":"<<samples[15]
                     <<",\"p95_ms\":"<<samples[28]<<",\"custom_launches\":"<<launches<<",\"scratch_bytes\":"<<scratch<<"}\n";
        }
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

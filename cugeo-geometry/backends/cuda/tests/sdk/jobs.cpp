// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "../count_rows.hpp"
#include "../../examples/sample_data.h"
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>
#define EXPECT(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #x); } while (0)
// Grouped counts as (validity, key, count) triples for exact comparison.
static std::vector<int64_t> counts(const cugeo::geometry::cuda::result& result) {
    auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>(); const auto metadata=cugeo::geometry::cuda::info(result);
    EXPECT(metadata.kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS);
    std::vector<int64_t> keys(metadata.length),values(metadata.length),out; std::vector<uint8_t> valid(metadata.length);
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_counts_host(result.get(),keys.data(),valid.data(),values.data(),metadata.length,&d),d);
    for (uint64_t i=0;i<metadata.length;++i) { out.push_back(valid[i]); out.push_back(valid[i] ? keys[i] : 0); out.push_back(values[i]); }
    return out;
}
int main() {
    try {
        sample_data data; sample_initialize(&data); auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        auto options=sample_options(); options.work_per_launch=1; options.point_tile=32;
        auto context=cugeo::geometry::cuda::create_context(options);
        auto points=cugeo::geometry::cuda::upload(context,data.point_desc),regions=cugeo::geometry::cuda::upload(context,data.region_desc);
        auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pairs_request>(); request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS; request.targets=data.targets; request.target_count=7;
        auto job=cugeo::geometry::cuda::submit_pairs(context,points,regions,request);
        for (auto& target:data.targets) target=UINT64_MAX;
        auto result=cugeo::geometry::cuda::wait(job); uint8_t values[7],validity[7];
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_booleans_host(result.get(),values,validity,7,&diagnostic),diagnostic);
        const uint8_t ev[7]={1,1,0,0,0,1,0},en[7]={1,1,1,0,1,1,0};
        EXPECT(!std::memcmp(values,ev,7) && !std::memcmp(validity,en,7));
        auto info=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_job_info>();
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_job_query(job.get(),&info,&diagnostic),diagnostic);
        EXPECT(info.state==CUGEO_GEOMETRY_CUDA_JOB_SUCCEEDED && info.execution_status==CUGEO_GEOMETRY_CUDA_SUCCESS && info.submission_progress>0 && info.host_staging_bytes==0);
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_job_cancel(job.get(),&diagnostic),diagnostic);
        EXPECT(cugeo_geometry_cuda_job_wait(job.get(),0,&diagnostic)==CUGEO_GEOMETRY_CUDA_SUCCESS);
        job.reset(); result.reset();
        // A large, tiled job makes cancellation observable after executed work.
        constexpr uint64_t rows=4096; std::vector<double> coordinates(rows*4,1); std::vector<uint8_t> states(rows,2),dimensions(rows,0);
        auto large=data.point_desc; large.rows=large.vertices=rows; large.coordinates=coordinates.data(); large.coordinates_bytes=coordinates.size()*8;
        large.states=states.data(); large.states_bytes=rows; large.dimensions=dimensions.data(); large.dimensions_bytes=rows;
        auto many=cugeo::geometry::cuda::upload(context,large); auto keys=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();
        keys.values=data.keys; keys.validity=data.key_validity; keys.rows=2; auto index=cugeo::geometry::cuda::prepare(context,regions,keys);
        const auto expected=counts(cugeo::geometry::cuda::wait(cugeo::geometry::cuda::test::submit_count_rows(context,many,index)));
        auto cancelled=cugeo::geometry::cuda::test::submit_count_rows(context,many,index);
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
        do {
            cugeo::geometry::cuda::check(cugeo_geometry_cuda_job_query(cancelled.get(),&info,&diagnostic),diagnostic);
            EXPECT(std::chrono::steady_clock::now()<deadline);
            if (!info.submission_progress) std::this_thread::yield();
        } while (!info.submission_progress && info.state<CUGEO_GEOMETRY_CUDA_JOB_SUCCEEDED);
        EXPECT(info.submission_progress>0);
        // A cancel that reaches an already terminal job is a successful no-op
        // (api.h), and nothing gates this job, so it can retire between the
        // progress observation and the cancel. An accepted cancel publishes
        // nothing; a late one publishes the complete counts.
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_job_cancel(cancelled.get(),&diagnostic),diagnostic);
        const auto status=cugeo_geometry_cuda_job_wait(cancelled.get(),UINT64_MAX,&diagnostic);
        EXPECT(status==CUGEO_GEOMETRY_CUDA_CANCELLED || status==CUGEO_GEOMETRY_CUDA_SUCCESS);
        cugeo_geometry_cuda_result* raw=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        EXPECT(cugeo_geometry_cuda_job_get_result(cancelled.get(),&raw,&diagnostic)==status); cugeo::geometry::cuda::result published(raw);
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_job_query(cancelled.get(),&info,&diagnostic),diagnostic); EXPECT(!info.host_staging_bytes);
        if (status==CUGEO_GEOMETRY_CUDA_CANCELLED) EXPECT(info.state==CUGEO_GEOMETRY_CUDA_JOB_CANCELLED && !published);
        else EXPECT(info.state==CUGEO_GEOMETRY_CUDA_JOB_SUCCEEDED && published && counts(published)==expected);
        auto stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>(); cugeo::geometry::cuda::check(cugeo_geometry_cuda_job_get_stats(cancelled.get(),&stats,&diagnostic),diagnostic);
        EXPECT(stats.kernel_launches>0); published.reset(); cancelled.reset();
        // Last job release must join an outstanding worker; parent and all input
        // references can be dropped first without self-join or stale buffers.
        auto early=cugeo::geometry::cuda::test::submit_count_rows(context,many,index);
        context.reset(); points.reset(); regions.reset(); many.reset(); index.reset();
        early.reset();
        // Immediate cancellation races completion. Both outcomes are legal when
        // cancellation reaches an already terminal job; an accepted cancel
        // publishes nothing and a late one publishes the complete answer.
        for (unsigned iteration=0;iteration<8;++iteration) {
            sample_initialize(&data); auto c=cugeo::geometry::cuda::create_context(sample_options());
            auto p=cugeo::geometry::cuda::upload(c,data.point_desc),z=cugeo::geometry::cuda::upload(c,data.region_desc);
            auto race=cugeo::geometry::cuda::submit_pairs(c,p,z,request); cugeo::geometry::cuda::check(cugeo_geometry_cuda_job_cancel(race.get(),&diagnostic),diagnostic);
            const auto status=cugeo_geometry_cuda_job_wait(race.get(),UINT64_MAX,&diagnostic);
            EXPECT(status==CUGEO_GEOMETRY_CUDA_CANCELLED || status==CUGEO_GEOMETRY_CUDA_SUCCESS);
            cugeo_geometry_cuda_result* output=nullptr; const auto retrieval=cugeo_geometry_cuda_job_get_result(race.get(),&output,&diagnostic);
            EXPECT(retrieval==status && ((status==CUGEO_GEOMETRY_CUDA_SUCCESS)==(output!=nullptr))); cugeo::geometry::cuda::result published(output);
            if (status==CUGEO_GEOMETRY_CUDA_SUCCESS) {
                uint8_t raced[7],raced_validity[7];
                cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_booleans_host(published.get(),raced,raced_validity,7,&diagnostic),diagnostic);
                EXPECT(!std::memcmp(raced,ev,7) && !std::memcmp(raced_validity,en,7));
            }
        }
        std::cout<<"jobs: copied requests, completion, executed cancellation, completion race, early context/input/job release pass\n";
    } catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}

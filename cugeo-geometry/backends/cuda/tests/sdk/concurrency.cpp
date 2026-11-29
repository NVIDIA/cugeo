// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "../count_rows.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "../../examples/sample_data.h"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include <chrono>
#include <iostream>
#include <thread>
#include <vector>
#define EXPECT(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #x); } while (0)
struct Inputs {
    cugeo::geometry::cuda::geometry points,regions;
    cugeo::geometry::cuda::index index;
};
static Inputs prepare(const cugeo::geometry::cuda::context& context,const cugeo_geometry_cuda_geometry_desc& points,sample_data& data) {
    Inputs in; in.points=cugeo::geometry::cuda::upload(context,points); in.regions=cugeo::geometry::cuda::upload(context,data.region_desc);
    auto keys=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>(); keys.values=data.keys; keys.validity=data.key_validity; keys.rows=2;
    in.index=cugeo::geometry::cuda::prepare(context,in.regions,keys); return in;
}
// Grouped counts as (validity, key, count) triples for exact comparison.
static std::vector<int64_t> counts(const cugeo::geometry::cuda::result& result) {
    auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>(); const auto metadata=cugeo::geometry::cuda::info(result);
    EXPECT(metadata.kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS);
    std::vector<int64_t> keys(metadata.length),values(metadata.length),out; std::vector<uint8_t> valid(metadata.length);
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_counts_host(result.get(),keys.data(),valid.data(),values.data(),metadata.length,&d),d);
    for (uint64_t i=0;i<metadata.length;++i) { out.push_back(valid[i]); out.push_back(valid[i] ? keys[i] : 0); out.push_back(values[i]); }
    return out;
}
using cugeo::geometry::cuda::test_support::memory;
int main() {
    try {
        sample_data data; sample_initialize(&data); auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        constexpr uint64_t rows=65536; std::vector<double> coordinates(rows*4,1); std::vector<uint8_t> states(rows,2),dimensions(rows,0);
        auto descriptor=data.point_desc; descriptor.rows=descriptor.vertices=rows; descriptor.coordinates=coordinates.data(); descriptor.coordinates_bytes=rows*32;
        descriptor.states=states.data(); descriptor.states_bytes=rows; descriptor.dimensions=dimensions.data(); descriptor.dimensions_bytes=rows;
        auto options=sample_options(); options.owned_device_bytes=64*1024*1024; options.point_tile=32; options.work_per_launch=1;
        auto a=cugeo::geometry::cuda::create_context(options),b=cugeo::geometry::cuda::create_context(options);
        auto ia=prepare(a,descriptor,data),ib=prepare(b,descriptor,data);
        const auto expected=counts(cugeo::geometry::cuda::wait(cugeo::geometry::cuda::test::submit_count_rows(a,ia.points,ia.index)));
        auto ja=cugeo::geometry::cuda::test::submit_count_rows(a,ia.points,ia.index),jb=cugeo::geometry::cuda::test::submit_count_rows(b,ib.points,ib.index);
        auto sa=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_job_info>(),sb=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_job_info>();
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10); bool overlap=false;
        do {
            cugeo::geometry::cuda::check(cugeo_geometry_cuda_job_query(ja.get(),&sa,&d),d); cugeo::geometry::cuda::check(cugeo_geometry_cuda_job_query(jb.get(),&sb,&d),d);
            overlap=sa.state==CUGEO_GEOMETRY_CUDA_JOB_RUNNING && sb.state==CUGEO_GEOMETRY_CUDA_JOB_RUNNING && sa.submission_progress && sb.submission_progress;
            if (overlap || sa.state>=CUGEO_GEOMETRY_CUDA_JOB_SUCCEEDED || sb.state>=CUGEO_GEOMETRY_CUDA_JOB_SUCCEEDED) break;
            std::this_thread::yield();
        } while (std::chrono::steady_clock::now()<deadline);
        EXPECT(overlap);
        // Either job can retire between the overlap observation and its cancel;
        // a cancel that reaches a terminal job is a successful no-op (api.h).
        // An accepted cancel publishes nothing; a late one publishes the
        // complete counts of an uncancelled run.
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_job_cancel(ja.get(),&d),d); cugeo::geometry::cuda::check(cugeo_geometry_cuda_job_cancel(jb.get(),&d),d);
        for (auto* pending:{&ja,&jb}) {
            const auto status=cugeo_geometry_cuda_job_wait(pending->get(),UINT64_MAX,&d); EXPECT(status==CUGEO_GEOMETRY_CUDA_CANCELLED || status==CUGEO_GEOMETRY_CUDA_SUCCESS);
            cugeo_geometry_cuda_result* raw=reinterpret_cast<cugeo_geometry_cuda_result*>(1); EXPECT(cugeo_geometry_cuda_job_get_result(pending->get(),&raw,&d)==status);
            cugeo::geometry::cuda::result published(raw); EXPECT((status==CUGEO_GEOMETRY_CUDA_SUCCESS)==bool(published));
            if (published) EXPECT(counts(published)==expected);
        }
        ja.reset(); jb.reset();
        // Retained inputs/index only: both jobs and any published result are released.
        const auto ma=memory(a),mb=memory(b);
        EXPECT(ma.owned_device_peak_bytes<=ma.owned_device_limit && mb.owned_device_peak_bytes<=mb.owned_device_limit);
        EXPECT(ma.owned_device_bytes==mb.owned_device_bytes && ma.owned_device_bytes>0);
        // A separate context with exactly enough physical bytes for its retained
        // inputs/index must reject output/scratch before executing a result.
        auto tight_options=options; tight_options.owned_device_bytes=ma.owned_device_bytes;
        auto tight=cugeo::geometry::cuda::create_context(tight_options);
        Inputs it; it.regions=cugeo::geometry::cuda::upload(tight,data.region_desc);
        auto keys=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>(); keys.values=data.keys; keys.validity=data.key_validity; keys.rows=2;
        it.index=cugeo::geometry::cuda::prepare(tight,it.regions,keys); it.points=cugeo::geometry::cuda::upload(tight,descriptor);
        cugeo_geometry_cuda_result* output=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        const auto tight_request=cugeo::geometry::cuda::test::count_rows_request(tight,it.points,it.index);
        EXPECT(cugeo_geometry_cuda_execute_prepared(tight.get(),it.points.get(),it.index.get(),&tight_request,&output,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY && !output);
        EXPECT(memory(tight).owned_device_peak_bytes<=tight_options.owned_device_bytes);
        // Every available matching-architecture ordinal uses its own primary
        // context and restores the caller's previous current context.
        int devices=0; EXPECT(cuDeviceGetCount(&devices)==CUDA_SUCCESS); CUcontext before=nullptr,after=nullptr;
        EXPECT(cuCtxGetCurrent(&before)==CUDA_SUCCESS);
        auto unavailable=options; unavailable.device_ordinal=devices; cugeo_geometry_cuda_context* rejected=nullptr;
        EXPECT(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&unavailable,&rejected,&d)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !rejected);
        int primary_major=0,primary_minor=0;
        EXPECT(cuDeviceGetAttribute(&primary_major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,options.device_ordinal)==CUDA_SUCCESS);
        EXPECT(cuDeviceGetAttribute(&primary_minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,options.device_ordinal)==CUDA_SUCCESS);
        for (int ordinal=1;ordinal<devices;++ordinal) {
            int major=0,minor=0; EXPECT(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,ordinal)==CUDA_SUCCESS);
            EXPECT(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,ordinal)==CUDA_SUCCESS);
            if (major!=primary_major || minor!=primary_minor) continue;
            auto selected=sample_options(); selected.device_ordinal=ordinal; auto other=cugeo::geometry::cuda::create_context(selected);
            auto inputs=prepare(other,data.point_desc,data); auto result=cugeo::geometry::cuda::test::count_rows(other,inputs.points,inputs.index);
            EXPECT(cugeo::geometry::cuda::info(result).length==2); CUcontext actual=nullptr; int32_t actual_ordinal=-1;
            cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_cuda_identity(other.get(),&actual,&actual_ordinal,&d),d); EXPECT(actual_ordinal==ordinal && actual);
        }
        EXPECT(cuCtxGetCurrent(&after)==CUDA_SUCCESS && after==before);
        std::cout<<"independent contexts: overlapping native progress, cancellation, exact owned caps, unavailable ordinal and available matching-architecture ordinals pass (devices="<<devices<<")\n";
    } catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}

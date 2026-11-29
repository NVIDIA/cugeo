// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "../count_rows.hpp"
#include "row_ordinal_index.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "../../examples/sample_data.h"
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#define EXPECT(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #x); } while (0)
int main() {
    try {
        sample_data data; sample_initialize(&data); auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        EXPECT(cuInit(0)==CUDA_SUCCESS); CUcontext before=nullptr,after=nullptr; EXPECT(cuCtxGetCurrent(&before)==CUDA_SUCCESS);
        auto context=cugeo::geometry::cuda::create_context(sample_options()); EXPECT(cuCtxGetCurrent(&after)==CUDA_SUCCESS && after==before);
        auto regions=cugeo::geometry::cuda::upload(context,data.region_desc);
        const auto region_info=cugeo::geometry::cuda::info(context,regions);
        EXPECT(region_info.provider==CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP && region_info.profile==CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS);
        EXPECT(region_info.kind==CUGEO_GEOMETRY_CUDA_REGION && region_info.rows==2 && region_info.parts==2 && region_info.rings==2 && region_info.vertices==10);
        EXPECT(region_info.family_mask==(CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON) && region_info.axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY);
        EXPECT(region_info.allocation_evidence==CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN);
        EXPECT(region_info.identity.hi==data.region_desc.identity.hi && region_info.identity.srid==4326 && region_info.owned_device_bytes);
        auto bad=data.point_desc; bad.coordinates_bytes-=8; cugeo_geometry_cuda_geometry* output=reinterpret_cast<cugeo_geometry_cuda_geometry*>(1);
        EXPECT(cugeo_geometry_cuda_geometry_upload(context.get(),&bad,&output,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !output);
        bad=data.point_desc; bad.identity.assurance_hi=999;
        EXPECT(cugeo_geometry_cuda_geometry_upload(context.get(),&bad,&output,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !output);
        bad=data.point_desc; bad.identity.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID+1;
        EXPECT(cugeo_geometry_cuda_geometry_upload(context.get(),&bad,&output,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !output);
        for (const auto tag : {CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID}) {
            auto unchecked=data.point_desc; unchecked.identity.assurance=tag; unchecked.identity.assurance_hi=999;
            auto geometry=cugeo::geometry::cuda::upload(context,unchecked);
            EXPECT(cugeo::geometry::cuda::info(context,geometry).identity.assurance==tag);
        }
        bad=data.point_desc; bad.coordinate_stride_bytes=16;
        EXPECT(cugeo_geometry_cuda_geometry_upload(context.get(),&bad,&output,&d)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !output);
        data.points[0]=std::numeric_limits<double>::infinity();
        { auto infinite=cugeo::geometry::cuda::upload(context,data.point_desc); EXPECT(cugeo::geometry::cuda::info(context,infinite).rows==7); } data.points[0]=1;
        auto points=cugeo::geometry::cuda::upload(context,data.point_desc); data.points[0]=99; data.coordinates[0]=99;
        const auto point_info=cugeo::geometry::cuda::info(context,points);
        EXPECT(point_info.kind==CUGEO_GEOMETRY_CUDA_POINT && point_info.rows==7 && point_info.vertices==7 && !point_info.parts && !point_info.rings);
        EXPECT(point_info.family_mask==CUGEO_GEOMETRY_CUDA_FAMILY_POINT && point_info.axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY);
        auto keys=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>(); keys.values=data.keys; keys.validity=data.key_validity; keys.rows=2;
        auto index=cugeo::geometry::cuda::prepare(context,regions,keys);
        auto second=cugeo::geometry::cuda::create_context(sample_options()); cugeo_geometry_cuda_result* raw_result=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        const auto count_request=cugeo::geometry::cuda::test::count_rows_request(context,points,index);
        EXPECT(cugeo_geometry_cuda_execute_prepared(second.get(),points.get(),index.get(),&count_request,&raw_result,nullptr,&d)==CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !raw_result);
        auto result=cugeo::geometry::cuda::test::count_rows(context,points,index);
        EXPECT(cugeo::geometry::cuda::info(result).length==2); int64_t ids[3]={99,99,99},counts[3]={99,99,99}; uint8_t valid[3]={99,99,99};
        EXPECT(cugeo_geometry_cuda_result_copy_counts_host(result.get(),ids,valid,counts,1,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY && ids[0]==99);
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_counts_host(result.get(),ids,valid,counts,3,&d),d);
        EXPECT(counts[0]==3 && counts[1]==3 && counts[2]==99);
        // Immutable prepared state is safe for concurrent callers; the context
        // serializes scratch reuse and reservations until independent jobs land.
        std::exception_ptr thread_error;
        std::thread worker([&] { try { auto parallel=cugeo::geometry::cuda::test::count_rows(context,points,index); EXPECT(cugeo::geometry::cuda::info(parallel).length==2); }
            catch (...) { thread_error=std::current_exception(); } });
        auto concurrent=cugeo::geometry::cuda::test::count_rows(context,points,index); worker.join(); if (thread_error) std::rethrow_exception(thread_error);
        EXPECT(cugeo::geometry::cuda::info(concurrent).length==2); concurrent.reset();
        auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pairs_request>(); request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS; request.targets=data.targets; request.target_count=7;
        auto pairs=cugeo::geometry::cuda::evaluate_pairs(context,points,regions,request);
        uint8_t values[7],validity[7]; const uint8_t ev[7]={1,1,0,0,0,1,0},en[7]={1,1,1,0,1,1,0};
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_booleans_host(pairs.get(),values,validity,7,&d),d);
        EXPECT(!std::memcmp(values,ev,7) && !std::memcmp(validity,en,7));
        request.operation=99; EXPECT(cugeo_geometry_cuda_evaluate_pairs(context.get(),points.get(),regions.get(),&request,&raw_result,nullptr,&d)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !raw_result);
        auto tiny=sample_options(); tiny.owned_device_bytes=1;
        auto tiny_context=cugeo::geometry::cuda::create_context(tiny);
        EXPECT(cugeo_geometry_cuda_geometry_upload(tiny_context.get(),&data.point_desc,&output,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY && !output);
        auto limited=sample_options(); limited.output_rows=1; auto limited_context=cugeo::geometry::cuda::create_context(limited);
        sample_initialize(&data); auto lp=cugeo::geometry::cuda::upload(limited_context,data.point_desc),lz=cugeo::geometry::cuda::upload(limited_context,data.region_desc);
        auto li=cugeo::geometry::cuda::prepare(limited_context,lz,keys);
        const auto limited_request=cugeo::geometry::cuda::test::count_rows_request(limited_context,lp,li);
        EXPECT(cugeo_geometry_cuda_execute_prepared(limited_context.get(),lp.get(),li.get(),&limited_request,&raw_result,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY && !raw_result);
        // Dense grouping bounds SDK output by actual distinct nullable keys,
        // preserving repeated region multiplicity without a rows+1 result quota.
        auto dense_options=sample_options(); dense_options.output_rows=1; dense_options.host_output_bytes=17;
        auto dense_context=cugeo::geometry::cuda::create_context(dense_options);
        auto dp=cugeo::geometry::cuda::upload(dense_context,data.point_desc),dz=cugeo::geometry::cuda::upload(dense_context,data.region_desc);
        data.keys[1]=7; data.key_validity[1]=1;
        auto di=cugeo::geometry::cuda::prepare(dense_context,dz,keys); auto dense=cugeo::geometry::cuda::test::count_rows(dense_context,dp,di);
        EXPECT(cugeo::geometry::cuda::info(dense).capacity==1 && cugeo::geometry::cuda::info(dense).host_output_bytes==17);
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_counts_host(dense.get(),ids,valid,counts,1,&d),d);
        EXPECT(ids[0]==7 && valid[0] && counts[0]==6); dense.reset(); di.reset();
        data.key_validity[0]=data.key_validity[1]=0;
        di=cugeo::geometry::cuda::prepare(dense_context,dz,keys); dense=cugeo::geometry::cuda::test::count_rows(dense_context,dp,di);
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_counts_host(dense.get(),ids,valid,counts,1,&d),d);
        EXPECT(!valid[0] && counts[0]==6); dense.reset(); di.reset();
        auto empty=data.region_desc; const uint64_t zero=0;
        empty.rows=empty.parts=empty.rings=empty.vertices=0; empty.coordinates=nullptr; empty.coordinates_bytes=0;
        empty.states=empty.dimensions=empty.families=nullptr; empty.states_bytes=empty.dimensions_bytes=empty.families_bytes=0;
        empty.row_parts=empty.part_rings=empty.ring_coordinates=&zero; empty.row_parts_bytes=empty.part_rings_bytes=empty.ring_coordinates_bytes=8;
        auto empty_regions=cugeo::geometry::cuda::upload(dense_context,empty);
        auto empty_index=row_ordinal_index::prepare(dense_context,empty_regions); auto empty_counts=cugeo::geometry::cuda::test::count_rows(dense_context,dp,empty_index);
        EXPECT(cugeo::geometry::cuda::info(empty_counts).capacity==0 && cugeo::geometry::cuda::info(empty_counts).length==0);
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_counts_host(empty_counts.get(),nullptr,nullptr,nullptr,0,&d),d);
        auto memory=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_get_memory_info(dense_context.get(),&memory,&d),d);
        EXPECT(memory.owned_device_bytes<=memory.owned_device_peak_bytes && memory.owned_device_peak_bytes<=memory.owned_device_limit);
        EXPECT(memory.host_reserved_bytes<=memory.host_reserved_peak_bytes && memory.host_reserved_peak_bytes<=memory.host_limit);
        sample_initialize(&data);
        request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
        // Replacing key spans creates independent grouping over the same immutable
        // geometry, including both signed extremes beside the nullable bucket.
        data.keys[0]=INT64_MIN; data.keys[1]=INT64_MAX; data.key_validity[1]=1;
        auto extremes=cugeo::geometry::cuda::prepare(context,regions,keys); auto extreme_counts=cugeo::geometry::cuda::test::count_rows(context,points,extremes);
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_counts_host(extreme_counts.get(),ids,valid,counts,3,&d),d);
        EXPECT(valid[0] && valid[1] && counts[0]==3 && counts[1]==3);
        EXPECT((ids[0]==INT64_MIN && ids[1]==INT64_MAX) || (ids[1]==INT64_MIN && ids[0]==INT64_MAX));
        extremes.reset(); extreme_counts.reset();
        // Host import rejects malformed offsets without touching dependent data.
        data.row_parts[1]=UINT64_MAX;
        EXPECT(cugeo_geometry_cuda_geometry_upload(context.get(),&data.region_desc,&output,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !output);
        data.row_parts[1]=1;
        CUcontext foreign=nullptr; EXPECT(cuCtxCreate(&foreign,nullptr,0,0)==CUDA_SUCCESS);
        cugeo_geometry_cuda_context* forbidden=nullptr; auto normal_options=sample_options();
        EXPECT(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&normal_options,&forbidden,&d)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !forbidden);
        EXPECT(cuCtxGetCurrent(&after)==CUDA_SUCCESS && after==foreign);
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_counts_host(result.get(),ids,valid,counts,3,&d),d);
        EXPECT(cuCtxGetCurrent(&after)==CUDA_SUCCESS && after==foreign);
        EXPECT(cuCtxDestroy(foreign)==CUDA_SUCCESS); EXPECT(cuCtxSetCurrent(before)==CUDA_SUCCESS);
        points.reset(); regions.reset(); index.reset(); context.reset();
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_counts_host(result.get(),ids,valid,counts,3,&d),d);
        EXPECT(counts[0]==3 && counts[1]==3);
        EXPECT(cuCtxGetCurrent(&after)==CUDA_SUCCESS && after==before);
        EXPECT(cuCtxSetCurrent(before)==CUDA_SUCCESS);
        std::cout<<"SDK device ownership, context restoration, wrong owner, immutable upload, budgets and result lifetime pass\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

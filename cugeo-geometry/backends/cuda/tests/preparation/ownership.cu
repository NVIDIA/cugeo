// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "runtime/query_internal.h"
#include "preparation/point_region_y_policy.h"
#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
using cugeo_geometry_cuda::geometry::RegionView;
using cugeo_geometry_cuda::geometry::region_view;
using cugeo_geometry_cuda::runtime::Drain;
using cugeo_geometry_cuda::runtime::RunContext;
using cugeo_geometry_cuda::runtime::RunScope;
using cugeo_geometry_cuda::runtime::coverage_cells_per_vertex;
using cugeo_geometry_cuda::runtime::coverage_scan_bytes;
using cugeo_geometry_cuda::runtime::observe;
using cugeo_geometry_cuda::runtime::box_facts_bytes;
using cugeo_geometry_cuda::runtime::upload;
using sx::check;
using Clock=std::chrono::steady_clock;
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include <array>
#include <iostream>
#include <thread>
#include <vector>
#include "sanitizer_budget.h"

namespace proof {
uint64_t checks=0;
void expect(bool value,const char* why) {++checks;if(!value)throw std::runtime_error(why);}
using cugeo::geometry::cuda::test_support::seam_symbol;
constexpr const char* preparation_faults="LD_PRELOAD libcugeo_geometry_cuda_preparation_faults";
struct Fixture {
    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts,part_rings,ring_coordinates;
    std::vector<uint8_t> states,families,dimensions,valid;
    std::vector<int64_t> keys;
    Fixture(uint64_t n):coordinates(n*20),row_parts(n+1),part_rings(n+1),ring_coordinates(n+1),
        states(n,2),families(n,3),dimensions(n),valid(n,1),keys(n,9) {
        const double xy[10]={0,0,2,0,2,2,0,2,0,0};
        for (uint64_t i=0;i<n;++i) {
            for (unsigned j=0;j<5;++j) {coordinates[20*i+4*j]=xy[2*j];coordinates[20*i+4*j+1]=xy[2*j+1];}
            row_parts[i+1]=part_rings[i+1]=i+1;ring_coordinates[i+1]=5*(i+1);
        }
    }
    cugeo_geometry_cuda_rt_zones view() const {
        const auto n=keys.size();
        return {coordinates.data(),row_parts.data(),part_rings.data(),ring_coordinates.data(),states.data(),families.data(),
                dimensions.data(),keys.data(),valid.data(),n,n,n,5*n,{2,0,2,0,1,4326}};
    }
};
struct DenseFixture {
    static constexpr uint64_t subdivisions=500000;
    static constexpr uint64_t vertices=2*subdivisions+3;
    std::vector<double> coordinates;
    std::array<uint64_t,2> row_parts{0,1},part_rings{0,1},ring_coordinates{0,vertices};
    std::array<uint8_t,1> states{2},families{3},dimensions{0},valid{1};
    std::array<int64_t,1> keys{9};
    DenseFixture():coordinates(vertices*4) {
        uint64_t vertex=0;
        const auto point=[&](double x,double y) {
            coordinates[4*vertex]=x;coordinates[4*vertex+1]=y;++vertex;
        };
        point(0,0);
        for(uint64_t i=1;i<=subdivisions;++i) point(100.*double(i)/double(subdivisions),0);
        point(100,100);
        for(uint64_t i=1;i<=subdivisions;++i) point(100.-100.*double(i)/double(subdivisions),100);
        point(0,0);expect(vertex==vertices,"dense ownership fixture drifted");
    }
    cugeo_geometry_cuda_rt_zones view() const {
        return {coordinates.data(),row_parts.data(),part_rings.data(),ring_coordinates.data(),states.data(),families.data(),
                dimensions.data(),keys.data(),valid.data(),1,1,1,vertices,{3,0,3,0,1,4326}};
    }
};
struct TierFixture {
    static constexpr uint64_t vertices=1000003,active_edges=4096;
    std::vector<double> coordinates;
    std::array<uint64_t,2> row_parts{0,1},part_rings{0,1},ring_coordinates{0,vertices};
    std::array<uint8_t,1> states{2},families{3},dimensions{0},valid{1};
    std::array<int64_t,1> keys{9};
    TierFixture():coordinates(vertices*4) {
        uint64_t vertex=0;
        const auto point=[&](double x,double y) {
            coordinates[4*vertex]=x;coordinates[4*vertex+1]=y;++vertex;
        };
        point(0,0);
        for(uint64_t i=1;i<=active_edges;++i) point(double(i),i&1 ? 100. : 0.);
        while(vertex+1<vertices) point(double(active_edges),0);
        point(0,0);expect(vertex==vertices,"tier ownership fixture drifted");
    }
    cugeo_geometry_cuda_rt_zones view() const {
        return {coordinates.data(),row_parts.data(),part_rings.data(),ring_coordinates.data(),states.data(),families.data(),
                dimensions.data(),keys.data(),valid.data(),1,1,1,vertices,{4,0,4,0,1,4326}};
    }
};
struct SparseMultiPartFixture {
    // Every part owns fewer than minimum_part_bins bins of the finest density.
    static constexpr uint64_t parts=512,vertices_per_part=200;
    static constexpr uint64_t vertices=parts*vertices_per_part;
    std::vector<double> coordinates;
    std::array<uint64_t,2> row_parts{0,parts};
    std::vector<uint64_t> part_rings,ring_coordinates;
    std::array<uint8_t,1> states{2},families{6},dimensions{0},valid{1};
    std::array<int64_t,1> keys{9};
    SparseMultiPartFixture():coordinates(vertices*4),part_rings(parts+1),
        ring_coordinates(parts+1) {
        uint64_t vertex=0;
        const auto point=[&](double x,double y) {
            coordinates[4*vertex]=x;coordinates[4*vertex+1]=y;++vertex;
        };
        for(uint64_t part=0;part<parts;++part) {
            const auto xmin=4.*double(part);
            point(xmin,0);
            for(uint64_t i=1;i<=vertices_per_part-3;++i)
                point(xmin+2.*double(i)/double(vertices_per_part-3),0);
            point(xmin+2.,2);point(xmin,0);
            part_rings[part+1]=part+1;
            ring_coordinates[part+1]=vertex;
        }
        expect(vertex==vertices,"sparse multi-part ownership fixture drifted");
    }
    cugeo_geometry_cuda_rt_zones view() const {
        return {coordinates.data(),row_parts.data(),part_rings.data(),ring_coordinates.data(),states.data(),families.data(),
                dimensions.data(),keys.data(),valid.data(),1,parts,parts,vertices,{5,0,5,0,1,4326}};
    }
};
struct Stream {
    cudaStream_t value=nullptr;
    Stream() {check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));}
    ~Stream() {cudaStreamDestroy(value);}
};
struct DeviceFixture {
    sx::DeviceArena owner;
    cugeo_geometry_cuda_rt_zones z;
    DeviceFixture(const cugeo_geometry_cuda_rt_zones& source,cudaStream_t stream):z(source) {
        owner.reserve(sx::layout_bytes({source.vertices*32,(source.rows+1)*8,(source.parts+1)*8,
            (source.rings+1)*8,source.rows,source.rows,source.rows,source.rows*8,source.rows}),64ull<<20,0);
        RunContext context;context.stream=stream;RunScope scope(context);Drain drain;cugeo_geometry_cuda_rt_query_stats stats{};
        #define INPUT(field,type,count) {auto* p=owner.allocate<type>(count);upload(p,source.field,count,stats);z.field=p;}
        INPUT(coordinates,double,source.vertices*4);INPUT(row_parts,uint64_t,source.rows+1);
        INPUT(part_rings,uint64_t,source.parts+1);INPUT(ring_coordinates,uint64_t,source.rings+1);
        INPUT(states,uint8_t,source.rows);INPUT(families,uint8_t,source.rows);INPUT(dimensions,uint8_t,source.rows);
        INPUT(ids,int64_t,source.rows);INPUT(id_valid,uint8_t,source.rows);
        #undef INPUT
    }
};
void run() {
    auto calls=seam_symbol<uint64_t(*)(unsigned)>("live_page_calls",preparation_faults);
    auto fault=seam_symbol<void(*)(int,int)>("live_page_fault",preparation_faults);
    auto injected=seam_symbol<unsigned(*)()>("live_page_injected",preparation_faults);
    auto arm=seam_symbol<void(*)(void*,void(*)(void*))>("preparation_cancel_arm",preparation_faults);
    auto arm_kernel=seam_symbol<void(*)(void*,void(*)(void*),const char*)>("preparation_cancel_arm_kernel",preparation_faults);
    auto tally_begin=seam_symbol<int(*)()>("preparation_launch_tally_begin",preparation_faults);
    auto tally_end=seam_symbol<void(*)(uint64_t*,uint64_t*,uint64_t*)>("preparation_launch_tally_end",preparation_faults);
    auto gate=seam_symbol<unsigned(*)()>("preparation_gate_state",preparation_faults);
    auto release=seam_symbol<void(*)()>("preparation_gate_release",preparation_faults);
    const cugeo_geometry_cuda_rt_options options{preparation_test::memory_cap_with_headroom(2ull<<30),128,32768};
    Fixture fixture(65536); const auto z=fixture.view();
    Stream stream;DeviceFixture device(z,stream.value);Fixture tiny(1);DeviceFixture device_tiny(tiny.view(),stream.value);
    cugeo_geometry_cuda_rt_query_stats diagnostic_residency{};observe(diagnostic_residency);
    expect(diagnostic_residency.observed_peak>diagnostic_residency.planned_peak,
           "device-wide telemetry was incorrectly constrained by an owned allocation plan");
    const auto prepare=[&](const cugeo_geometry_cuda_rt_zones& input,bool device_input,cugeo_geometry_cuda_rt_query_session** out,cugeo_geometry_cuda_rt_query_stats* stats,cugeo_geometry_cuda_rt_cancel_token* token=nullptr) {
        if (device_input) {uint64_t d2d=0;return cugeo_geometry_cuda_rt_prepare_zones_stream(&input,&options,stream.value,token,out,stats,&d2d);}
        RunContext context;context.cancel=token;RunScope scope(context);return cugeo_geometry_cuda_rt_prepare_zones(&input,&options,out,stats);
    };
    const bool instrumented=preparation_test::begin_budget()!=nullptr;
    const auto success=[&](const cugeo_geometry_cuda_rt_zones& input,const cugeo_geometry_cuda_rt_zones& expected,bool joined,bool device_input) {
        cugeo_geometry_cuda_rt_query_session* raw=nullptr; cugeo_geometry_cuda_rt_query_stats stats{};
        // Reserve before the counter snapshot. The first launch retires this
        // separately traced owner; its release is accounted below, never hidden.
        preparation_test::SanitizerBudget prepare_budget;
        const auto creates=calls(1),releases=calls(5);
        const auto status=prepare(input,device_input,&raw,&stats);
        if (status) throw std::runtime_error(std::string("ownership prepare: ")+cugeo_geometry_cuda_rt_query_error());
        prepare_budget.finish();
        std::unique_ptr<cugeo_geometry_cuda_rt_query_session,decltype(&cugeo_geometry_cuda_rt_release_zones)> session(raw,cugeo_geometry_cuda_rt_release_zones);
        expect(session->z.coordinate_stride==2,"prepared coordinate stride differs");
        expect(bool(stats.scratch_bytes==0)==joined,"joined or separate owner selection differs");
        expect(calls(1)-creates==(joined ? 1u : 2u),"unexpected physical owner count");
        expect(stats.retained_bytes==session->arena.physical_bytes(),"retained owner accounting omits build tail");
        std::vector<double> actual(input.vertices*2);
        check(cudaMemcpy(actual.data(),session->z.coordinates,actual.size()*8,cudaMemcpyDeviceToHost));
        for (uint64_t i=0;i<input.vertices;++i)
            expect(actual[2*i]==expected.coordinates[4*i] && actual[2*i+1]==expected.coordinates[4*i+1],"retained XY payload differs");
        const double coordinate[4]={1,1,0,0};const uint8_t state=2,dimension=0;
        const cugeo_geometry_cuda_rt_points point{coordinate,&state,&dimension,1,{1,0,1,0,1,4326}};
        std::vector<int64_t> ids(input.rows+1),counts(input.rows+1);std::vector<uint8_t> valid(input.rows+1);
        {
            preparation_test::SanitizerBudget query_budget;
            const auto query_status=cugeo_geometry_cuda_rt_execute_counts(
                session.get(),&point,&input.identity,&options,ids.data(),
                valid.data(),counts.data(),input.rows+1,&stats);
            if (query_status) {
                const auto query_failure=std::string("joined prepared query failed (")+
                    std::to_string(query_status)+"): "+cugeo_geometry_cuda_rt_query_error();
                expect(false,query_failure.c_str());
            } else expect(true,"joined prepared query failed");
        }
        expect(stats.output_count==1 && ids[0]==9 && valid[0]==1 && counts[0]==int64_t(input.rows),"all-equal spatial key query differs");
        session.reset();expect(calls(5)-releases==(joined ? 2u : 3u)+(instrumented ? 2u : 0u),"physical owners did not retire after query and release");
    };
    success(z,z,true,false);success(tiny.view(),tiny.view(),false,false);
    success(device.z,z,true,true);success(device_tiny.z,tiny.view(),false,true);
    {
        // api.h: kernel_launches counts direct custom launches and
        // primitive_calls CUB calls; providers/cuda_cpp.cpp reports
        // cugeo_geometry_cuda_rt_query_stats.launches and this thread's primitive telemetry as
        // those two. Cancellation armed on the XY projection kernel stops the
        // prepare at that projection's checkpoint, so both counters are read
        // with the projection the last submission, beside the launches traced
        // up to it.
        for (bool device_input:{false,true}) {
            cugeo_geometry_cuda_rt_cancel_token token;
            arm_kernel(&token,[](void* p){cugeo_geometry_cuda_rt_cancel_request(static_cast<cugeo_geometry_cuda_rt_cancel_token*>(p));},"project_xy_bits");
            std::atomic<bool> finished{false};int status=-1;cugeo_geometry_cuda_rt_query_session* raw=nullptr;cugeo_geometry_cuda_rt_query_stats stats{};
            uint64_t custom=0,projections=0,unnamed=0,primitive=0,bytes=0;bool nested=false;
            std::thread worker([&]{
                nested=tally_begin();
                status=prepare(device_input ? device.z : z,device_input,&raw,&stats,&token);
                tally_end(&custom,&projections,&unnamed);cugeo_geometry_cuda_cpp_primitive_telemetry(&primitive,&bytes);
                finished=true;});
            const auto until=Clock::now()+std::chrono::seconds(10);
            while (!(gate()&4) && !finished.load(std::memory_order_acquire) && Clock::now()<until) std::this_thread::yield();
            release();worker.join();
            expect(!nested && status==7 && !raw && projections==1 && !unnamed,"cancellation at the first XY projection differs");
            expect(stats.launches==custom+projections,"XY projection kernel not counted as a custom kernel launch");
            expect(primitive==0,"XY projection kernel counted as a primitive call");
        }
    }
    for (bool device_input:{false,true}) for (unsigned api=0;api<4;++api) {
        // Acquire the test owner before arming the actual query's fault. Keep it
        // live until all rollback counts are checked; no failing query launches.
        preparation_test::SanitizerBudget fault_budget;
        const auto count=injected();uint64_t before[7];for(unsigned j=0;j<7;++j)before[j]=calls(j);
        fault(api,api<2 ? CUDA_ERROR_OUT_OF_MEMORY : CUDA_ERROR_INVALID_VALUE);
        cugeo_geometry_cuda_rt_query_session* raw=nullptr;cugeo_geometry_cuda_rt_query_stats stats{};
        const auto status=prepare(device_input ? device.z : z,device_input,&raw,&stats);
        expect(status==(api<2 ? 2 : 3) && !raw && injected()==count+1,"VMM fault boundary/status differs");
        expect(calls(0)-before[0]==calls(6)-before[6],"failed address reservation leaked");
        expect(calls(1)-before[1]==calls(5)-before[5],"failed physical owner leaked");
        expect(calls(2)-before[2]==calls(4)-before[4],"failed mapping leaked");
    }
    // A successful real projection precedes cancellation. The queued host gate
    // keeps the stream busy so early unmap/return cannot pass by completing fast.
    std::array<std::string,2> worker_budgets;
    for (bool device_input:{false,true}) {
    struct Cancellation {
        cugeo_geometry_cuda_rt_cancel_token token;preparation_test::BudgetStats budget{};std::atomic<bool> seen{false};
    } cancellation;
    arm(&cancellation,[](void* p){
        auto& c=*static_cast<Cancellation*>(p);
        if (auto read=preparation_test::read_budget()) read(&c.budget);
        c.seen.store(true,std::memory_order_release);
        cugeo_geometry_cuda_rt_cancel_request(&c.token);
    });
    std::atomic<bool> finished{false};int status=-1;cugeo_geometry_cuda_rt_query_session* raw=nullptr;cugeo_geometry_cuda_rt_query_stats stats{};
    std::atomic<bool> budget_ready{false},begin_work{false};std::string worker_error;
    std::thread worker([&]{try {
        preparation_test::SanitizerBudget budget;
        budget_ready.store(true,std::memory_order_release);
        while(!begin_work.load(std::memory_order_acquire)) std::this_thread::yield();
        status=prepare(device_input ? device.z : z,device_input,&raw,&stats,&cancellation.token);
        budget.finish();worker_budgets[device_input]=preparation_test::budget_json();
        }catch(const std::exception& error){worker_error=error.what();}
        finished.store(true,std::memory_order_release);});
    const auto budget_until=Clock::now()+std::chrono::seconds(5);
    while (!budget_ready.load(std::memory_order_acquire) && !finished.load(std::memory_order_acquire)
           && Clock::now()<budget_until) std::this_thread::yield();
    const bool ready=budget_ready.load(std::memory_order_acquire);
    const auto unmaps=calls(4),creates=calls(1),releases=calls(5);
    begin_work.store(true,std::memory_order_release);
    const auto until=Clock::now()+std::chrono::seconds(5);
    while ((!(gate()&4) || !cancellation.seen.load(std::memory_order_acquire))
           && !finished.load(std::memory_order_acquire) && Clock::now()<until) std::this_thread::yield();
    const bool seen=cancellation.seen.load(std::memory_order_acquire);
    const auto& b=cancellation.budget;
    const bool retired=seen && b.live==0 && b.errors==0 && b.scope_releases==0
        && b.windows==(instrumented ? 1u : 0u) && b.launch_releases==b.windows
        && b.peak==(instrumented ? 256ull<<20 : 0) && b.allowance==b.peak;
    // The callback observes the worker's retired test reservation before setting
    // seen. Exactly that one unmap may precede the pending-work gate; a query
    // owner unmap would exceed this count and fail the original lifetime test.
    const bool held=ready && retired && (gate()&4) && !finished.load(std::memory_order_acquire)
        && calls(4)-unmaps==(instrumented ? 1u : 0u);
    release();worker.join();
    if (!worker_error.empty()) throw std::runtime_error(worker_error);
    if (!held || gate()!=1) {
        std::cerr<<"cancellation diagnostic: device_input="<<device_input
                 <<" ready="<<ready<<" seen="<<seen<<" retired="<<retired
                 <<" gate="<<gate()<<" finished="<<finished.load(std::memory_order_acquire)
                 <<" unmaps="<<(calls(4)-unmaps)<<" instrumented="<<instrumented
                 <<" budget={live:"<<b.live<<",errors:"<<b.errors
                 <<",scope_releases:"<<b.scope_releases<<",windows:"<<b.windows
                 <<",launch_releases:"<<b.launch_releases<<",peak:"<<b.peak
                 <<",allowance:"<<b.allowance<<"}\n";
    }
    expect(held && gate()==1,"cancelled import returned or unmapped before queued work retired");
    expect(status==7 && !raw && cancellation.token.submissions.load()>0,"queued cancellation did not reject publication");
    expect(calls(1)-creates==1 && calls(5)-releases==(instrumented ? 2u : 1u),"cancelled joined owner did not retire exactly once");
    }
    // Cancel after the real >=1M-edge directory scatter has all preliminary,
    // persistent and sorting phases in flight. The held stream proves the two
    // unpublished owners remain mapped until drain; a clean retry must then
    // publish the directory and retire both session owners exactly once.
    DenseFixture dense;const auto dense_view=dense.view();cugeo_geometry_cuda_rt_cancel_token dense_token;
    arm_kernel(&dense_token,[](void* p){cugeo_geometry_cuda_rt_cancel_request(static_cast<cugeo_geometry_cuda_rt_cancel_token*>(p));},"scatter_memberships");
    const auto dense_creates=calls(1),dense_releases=calls(5),dense_reserves=calls(0),dense_frees=calls(6);
    std::atomic<bool> dense_finished{false};int dense_status=-1;cugeo_geometry_cuda_rt_query_session* dense_raw=nullptr;cugeo_geometry_cuda_rt_query_stats dense_stats{};
    std::thread dense_worker([&]{dense_status=prepare(dense_view,false,&dense_raw,&dense_stats,&dense_token);dense_finished=true;});
    const auto dense_until=Clock::now()+std::chrono::seconds(10);
    while (!(gate()&4) && !dense_finished.load(std::memory_order_acquire) && Clock::now()<dense_until) std::this_thread::yield();
    const auto live_directory_owners=(calls(1)-dense_creates)-(calls(5)-dense_releases);
    const bool directory_held=(gate()&4) && !dense_finished.load(std::memory_order_acquire) && live_directory_owners==3;
    release();dense_worker.join();
    expect(directory_held&&gate()==1,"directory cancellation did not hold base/persistent/sort owners through drain");
    expect(dense_status==7&&!dense_raw&&dense_token.submissions.load()>0,"directory cancellation published a partial session");
    expect(calls(1)-dense_creates==calls(5)-dense_releases,"directory cancellation leaked a physical owner");
    expect(calls(0)-dense_reserves==calls(6)-dense_frees,"directory cancellation leaked an address reservation");
    const auto retry_creates=calls(1),retry_releases=calls(5);dense_raw=nullptr;dense_stats={};
    expect(!prepare(dense_view,false,&dense_raw,&dense_stats),"directory retry after cancellation failed");
    std::unique_ptr<cugeo_geometry_cuda_rt_query_session,decltype(&cugeo_geometry_cuda_rt_release_zones)> dense_session(dense_raw,cugeo_geometry_cuda_rt_release_zones);
    namespace ydir=cugeo_geometry_cuda::preparation::point_region_y;
    const auto finest=ydir::edges_per_bin_tiers.front();
    const auto dense_bins=ydir::part_bins(DenseFixture::vertices-1,finest);
    expect(dense_session->point_region_y.entries&&
               dense_session->point_region_y.edges_per_bin==finest&&
               dense_session->point_region_y.bins==dense_bins&&
               dense_session->point_region_y.slots==dense_bins&&
               dense_session->point_region_y.indexed_parts==1,
           "directory retry did not publish the finest per-part tier");
    expect(dense_stats.retained_bytes==dense_session->arena.physical_bytes()+dense_session->point_region_y_arena.physical_bytes(),
           "directory retry retained-byte receipt omitted an owner");
    const double dense_coordinate[4]={20,50,0,0};const uint8_t dense_state=2,dense_dimension=0;
    const cugeo_geometry_cuda_rt_points dense_point{dense_coordinate,&dense_state,&dense_dimension,1,{3,0,3,0,1,4326}};
    std::array<int64_t,2> dense_ids{},dense_counts{};std::array<uint8_t,2> dense_valid{};
    expect(!cugeo_geometry_cuda_rt_execute_counts(dense_session.get(),&dense_point,&dense_view.identity,&options,
                              dense_ids.data(),dense_valid.data(),dense_counts.data(),2,&dense_stats),
           "legacy grouped count did not consume the published directory");
    expect(dense_stats.output_count==1&&dense_ids[0]==9&&dense_valid[0]&&dense_counts[0]==1,
           "legacy grouped count directory result differs");
    expect(dense_stats.retained_bytes==dense_session->arena.physical_bytes()+dense_session->point_region_y_arena.physical_bytes(),
           "reused directory query retained-byte receipt omitted an owner");
    dense_session.reset();expect(calls(1)-retry_creates==calls(5)-retry_releases,
                                 "directory retry owners did not retire after release");
    // A multi-part shape whose every part is below the per-part minimum bin
    // count declines as a shape and retains no directory owner. It still
    // executes through the exact fixed-range authority.
    SparseMultiPartFixture sparse;const auto sparse_view=sparse.view();
    expect(!ydir::part_bins(SparseMultiPartFixture::vertices_per_part-1,finest)&&
               sparse_view.vertices>ydir::minimum_part_edges(finest),
           "sparse multi-part fixture crossed the per-part admission boundary");
    const auto sparse_creates=calls(1),sparse_releases=calls(5);
    cugeo_geometry_cuda_rt_query_session* sparse_raw=nullptr;cugeo_geometry_cuda_rt_query_stats sparse_stats{};
    expect(!prepare(sparse_view,false,&sparse_raw,&sparse_stats),
           "sparse multi-part exact fallback preparation failed");
    std::unique_ptr<cugeo_geometry_cuda_rt_query_session,decltype(&cugeo_geometry_cuda_rt_release_zones)> sparse_session(
        sparse_raw,cugeo_geometry_cuda_rt_release_zones);
    expect(!sparse_session->point_region_y.entries&&
               sparse_session->point_region_y.decline_reason==
                   cugeo_geometry_cuda::geometry::PointRegionYDirectoryShape,
           "sparse multi-part shape did not retain fixed-range fallback");
    expect(!sparse_session->point_region_y.memberships&&
               !sparse_session->point_region_y.persistent_bytes&&
               !sparse_session->point_region_y.build_peak_bytes&&
               !sparse_session->point_region_y_arena.physical_bytes(),
           "sparse multi-part decline retained directory build state");
    uint64_t sparse_primitive_calls=UINT64_MAX,sparse_primitive_bytes=UINT64_MAX;
    cugeo_geometry_cuda_cpp_primitive_telemetry(
        &sparse_primitive_calls,&sparse_primitive_bytes);
    // Exactly the rows' box facts reduction and the coverage-grid scan: the
    // singleton row needs no grouping sort, and the validated largest part
    // edge count declines the directory before any directory primitive.
    const RegionView sparse_region=region_view(sparse_view);
    expect(sparse_primitive_calls==2&&
               sparse_primitive_bytes==std::max(box_facts_bytes(sparse_view.rows),
                                                coverage_scan_bytes(sparse_region,coverage_cells_per_vertex)),
           "sparse multi-part decline submitted a directory primitive");
    expect(calls(1)-sparse_creates==1&&sparse_stats.scratch_bytes==0&&
               sparse_stats.retained_bytes==sparse_session->arena.physical_bytes(),
           "sparse multi-part decline allocated a directory owner");
    const double sparse_coordinate[4]={1.5,.5,0,0};
    const uint8_t sparse_state=2,sparse_dimension=0;
    const cugeo_geometry_cuda_rt_points sparse_point{
        sparse_coordinate,&sparse_state,&sparse_dimension,1,{5,0,5,0,1,4326}};
    std::array<int64_t,2> sparse_ids{},sparse_counts{};
    std::array<uint8_t,2> sparse_valid{};
    expect(!cugeo_geometry_cuda_rt_execute_counts(
               sparse_session.get(),&sparse_point,&sparse_view.identity,&options,
               sparse_ids.data(),sparse_valid.data(),sparse_counts.data(),2,
               &sparse_stats),
           "sparse multi-part fixed-range query failed");
    expect(sparse_stats.output_count==1&&sparse_ids[0]==9&&
               sparse_valid[0]&&sparse_counts[0]==1,
           "sparse multi-part fixed-range result differs");
    sparse_session.reset();
    expect(calls(1)-sparse_creates==calls(5)-sparse_releases,
           "sparse multi-part fallback owners did not retire");
    // Derive each next admission envelope from the previous tier's exact
    // physical peak, minus one allocation granule. Every zig-zag edge spans
    // the whole part height, so its memberships scale with the part's bin
    // count and each coarser density tier is materially smaller; the
    // duplicate tail remains exact but contributes no directory memberships.
    TierFixture tier_fixture;const auto tier_view=tier_fixture.view();
    const auto gran=sx::DeviceArena::granularity(0);uint64_t tier_room=2ull<<30;
    uint64_t admitted_tiers=0;uint32_t previous_density=0;
    for(;;) {
        const cugeo_geometry_cuda_rt_options tier_options{preparation_test::memory_cap_with_headroom(tier_room),128,32768};
        cugeo_geometry_cuda_rt_query_session* tier_raw=nullptr;cugeo_geometry_cuda_rt_query_stats tier_stats{};
        const auto tier_prepare=[&] {
            RunContext context;RunScope scope(context);
            return cugeo_geometry_cuda_rt_prepare_zones(&tier_view,&tier_options,&tier_raw,&tier_stats);
        };
        expect(!tier_prepare(),"capacity-tier directory preparation failed");
        std::unique_ptr<cugeo_geometry_cuda_rt_query_session,decltype(&cugeo_geometry_cuda_rt_release_zones)> tier_session(tier_raw,cugeo_geometry_cuda_rt_release_zones);
        if(!tier_session->point_region_y.entries) {
            expect(admitted_tiers>=2,"capacity tiers did not step through coarser densities");
            break;
        }
        const auto density=tier_session->point_region_y.edges_per_bin;
        expect(density>previous_density&&
                   tier_session->point_region_y.bins==ydir::part_bins(TierFixture::vertices-1,density),
               "directory capacity decline skipped to a finer or inconsistent tier");
        const auto requirement=tier_session->arena.physical_bytes()+tier_session->point_region_y.build_peak_bytes;
        expect(requirement<=tier_room&&requirement>gran,"directory tier physical peak receipt differs from admission");
        tier_session.reset();tier_room=requirement-gran;previous_density=density;
        ++admitted_tiers;
    }
    const cugeo_geometry_cuda_rt_options decline_options{preparation_test::memory_cap_with_headroom(tier_room),128,32768};
    cugeo_geometry_cuda_rt_query_session* decline_raw=nullptr;cugeo_geometry_cuda_rt_query_stats decline_stats{};
    {RunContext context;RunScope scope(context);
     expect(!cugeo_geometry_cuda_rt_prepare_zones(&tier_view,&decline_options,&decline_raw,&decline_stats),
            "all-tier capacity decline rejected exact preparation");}
    std::unique_ptr<cugeo_geometry_cuda_rt_query_session,decltype(&cugeo_geometry_cuda_rt_release_zones)> decline_session(decline_raw,cugeo_geometry_cuda_rt_release_zones);
    expect(!decline_session->point_region_y.entries&&
           decline_session->point_region_y.decline_reason==cugeo_geometry_cuda::geometry::PointRegionYDirectoryCapacity,
           "all-tier capacity decline did not retain exact fixed-range fallback");
    decline_session.reset();
    const auto budget_after_ownership=preparation_test::budget_json();
    std::cout<<"{\"passed\":true,\"joined_and_separate_queries\":4,\"vmm_fault_boundaries\":8,\"queued_cancellation_drains\":3,\"directory_cancel_retry\":true,\"directory_dense_bins\":"<<dense_bins<<",\"directory_capacity_tiers\":"<<admitted_tiers<<",\"assertions\":"<<checks
             <<",\"sanitizer_budget\":"<<budget_after_ownership
             <<",\"worker_sanitizer_budgets\":["<<worker_budgets[0]<<","<<worker_budgets[1]<<"],\"qualification\":false}\n";
}
}
int main() {try{check(cudaSetDevice(0));check(cudaFree(nullptr));proof::run();return 0;}
catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

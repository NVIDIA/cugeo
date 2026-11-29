// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "../../examples/sample_data.h"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
using namespace cugeo::geometry::cuda;
constexpr uint64_t MiB=1024*1024;
void expect(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
void gpu(CUresult status){expect(status==CUDA_SUCCESS,"CUDA resource fixture setup");}
using cugeo::geometry::cuda::test_support::memory;
struct Fixture {
 context c;geometry p,z;cugeo::geometry::cuda::index i;cugeo_geometry_cuda_prepared_request r{};
 Fixture(cugeo_geometry_cuda_context_options options){sample_data data;sample_initialize(&data);c=create_context(options);p=upload(c,data.point_desc);z=upload(c,data.region_desc);auto k=descriptor<cugeo_geometry_cuda_group_keys>();k.values=data.keys;k.validity=data.key_validity;k.rows=2;i=prepare(c,z,k);auto meta=info(i);r=descriptor<cugeo_geometry_cuda_prepared_request>();r.operation=CUGEO_GEOMETRY_CUDA_CONTAINS;r.operand_order=CUGEO_GEOMETRY_CUDA_REGION_POINT;r.consumer=CUGEO_GEOMETRY_CUDA_COUNT_ROWS;r.left_count=2;r.expected_region_identity=meta.region_identity;r.expected_key_version_hi=meta.key_version_hi;r.expected_key_version_lo=meta.key_version_lo;}
 result run(){return execute_prepared(c,p,i,r);}
};
int main(){try{
 // Acquisition and one actual generic query load all modules before the fixed
 // budgets and deliberate pending-work gates are established.
 {Fixture warm(sample_options());auto out=warm.run();expect(info(out).length==2,"warm grouped bag");}
 gpu(cuInit(0));CUcontext primary=nullptr;gpu(cuDevicePrimaryCtxRetain(&primary,0));gpu(cuCtxSetCurrent(primary));
 auto options=sample_options();options.owned_device_bytes=12*MiB;options.host_output_bytes=286;options.output_rows=2;const char* lane=std::getenv("CUGEO_GEOMETRY_CUDA_TEST_INSTRUMENTED_RESIDENCY_MIB");
 expect(!lane || std::strcmp(lane,"256")==0,"undeclared instrumented residency lane");
 const uint64_t external_bytes=(lane ? 256 : 8)*MiB;
 std::cout<<"resource_lane="<<(lane ? "instrumented_256MiB" : "normal_8MiB")<<", owned_limit="<<options.owned_device_bytes<<", host_limit="<<options.host_output_bytes<<", output_rows="<<options.output_rows<<", external_pressure_bytes="<<external_bytes<<"\n";
 Fixture f(options);auto d=descriptor<cugeo_geometry_cuda_diagnostic>();const auto retained=memory(f.c);expect(retained.owned_device_bytes==6*MiB,"fixture retained physical bytes changed");
 auto held=f.run();auto view=descriptor<cugeo_geometry_cuda_cuda_result_view>();CUstream consumer=nullptr;gpu(cuStreamCreate(&consumer,CU_STREAM_NON_BLOCKING));cugeo_geometry_cuda_device_lease* lease=nullptr;check(cugeo_geometry_cuda_result_borrow_device(held.get(),consumer,&view,&lease,&d),d);held.reset();
 // Device results are not charged to the host budget; only the Lease is.
 expect(memory(f.c).host_reserved_bytes==16,"lease failed to retain its exact host reservation");
 // Copied request arrays count against the SAME live export reservation.
 uint64_t left[2]={0,1},right[2]={0,1};double radius[2]={0,0};uint8_t valid[2]={1,1};auto dq=descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();dq.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;dq.pair_count=2;dq.left_indices=left;dq.right_indices=right;dq.left_indices_bytes=dq.right_indices_bytes=16;dq.radius=descriptor<cugeo_geometry_cuda_radius_desc>();dq.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR;dq.radius.count=2;dq.radius.host_values=radius;dq.radius.host_values_bytes=16;dq.radius.host_validity=valid;dq.radius.host_validity_bytes=2;
 uint64_t large_left[8]={0,1,0,1,0,1,0,1},large_right[8]={0,1,0,1,0,1,0,1};double large_radius[8]={};uint8_t large_valid[8]={1,1,1,1,1,1,1,1};auto large=dq;large.pair_count=8;large.left_indices=large_left;large.right_indices=large_right;large.left_indices_bytes=large.right_indices_bytes=64;large.radius.count=8;large.radius.host_values=large_radius;large.radius.host_values_bytes=64;large.radius.host_validity=large_valid;large.radius.host_validity_bytes=8;
 cugeo_geometry_cuda_job* staged=reinterpret_cast<cugeo_geometry_cuda_job*>(1);expect(cugeo_geometry_cuda_evaluate_dwithin_pairs_submit(f.c.get(),f.p.get(),f.z.get(),&large,&staged,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY&&!staged,"copied maps/radii ignored live host reservation");expect(memory(f.c).host_reserved_bytes==16,"rejected host staging leaked reservation");
 // External allocations leave context budgets unchanged. The context reports
 // the residency of the process's latest reading of the device.
 CUdeviceptr external=0;gpu(cuMemAlloc(&external,external_bytes));auto reading=descriptor<cugeo_geometry_cuda_device_free_memory>();check(cugeo_geometry_cuda_device_free_memory_get(&reading,&d),d);
 const auto pressured=memory(f.c);expect(pressured.global_residency_bytes==reading.driver_total_bytes-reading.driver_free_bytes&&pressured.global_residency_bytes>=external_bytes,"external residency pressure not established");
 {auto admitted=submit_prepared(f.c,f.p,f.i,f.r);auto pressured_out=wait(admitted);expect(info(pressured_out).length==2,"external residency pressure refused a job within the context budgets");}expect(memory(f.c).owned_device_bytes==retained.owned_device_bytes+2*MiB&&memory(f.c).host_reserved_bytes==16,"pressured job leaked result/scratch reservation");gpu(cuMemFree(external));cugeo_geometry_cuda_result* none=nullptr;
 // The next job succeeds with ALL limits active: live lease + job output +
 // admitted CUB selection scratch, exactly12MiB owned; the unified request
 // includes its inactive radius descriptor in the copied host reservation.
 constexpr const char* fence_hint="LD_PRELOAD libcugeo_geometry_cuda_fence_faults";auto arm=cugeo::geometry::cuda::test_support::seam_symbol<void(*)(int,void*)>("cugeo_geometry_cuda_test_fence_arm",fence_hint);auto release=cugeo::geometry::cuda::test_support::seam_symbol<void(*)()>("cugeo_geometry_cuda_test_fence_release",fence_hint);auto state=cugeo::geometry::cuda::test_support::seam_symbol<int(*)(int)>("cugeo_geometry_cuda_test_fence_info",fence_hint);
 struct Cleanup {void(*release)();~Cleanup(){release();}} cleanup{release};
 arm(4,nullptr);auto work=submit_prepared(f.c,f.p,f.i,f.r);auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);while(!state(1)&&std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
 auto ji=descriptor<cugeo_geometry_cuda_job_info>();check(cugeo_geometry_cuda_job_query(work.get(),&ji,&d),d);const bool running=ji.state==CUGEO_GEOMETRY_CUDA_JOB_RUNNING&&state(1);release();auto out=wait(work);expect(running&&!state(3)&&!state(4),"bounded job did not hold real work/resources concurrently");arm(0,nullptr);
 auto stats=descriptor<cugeo_geometry_cuda_stats>();check(cugeo_geometry_cuda_job_get_stats(work.get(),&stats,&d),d);expect(stats.primitive_calls>0&&stats.primitive_scratch_bytes>0&&stats.scratch_bytes>0,"successful pressure job did not execute charged CUB scratch");const auto full=memory(f.c);std::cout<<"observed_query_residency="<<stats.observed_peak<<", owned_peak="<<full.owned_device_peak_bytes<<", host_peak="<<full.host_reserved_peak_bytes<<", primitive_calls="<<stats.primitive_calls<<", primitive_scratch_bytes="<<stats.primitive_scratch_bytes<<"\n";expect(full.owned_device_peak_bytes==options.owned_device_bytes&&full.host_reserved_bytes==16&&full.host_reserved_peak_bytes>full.host_reserved_bytes&&full.host_reserved_peak_bytes<=full.host_limit,"simultaneous budget accounting mismatch");expect(info(out).capacity==options.output_rows&&info(out).length==2,"output row cap mismatch");
 // Retained lease and output exhaust mandatory owned scratch admission: one
 // more valid query fails, then succeeds after its owners release their bytes.
 none=reinterpret_cast<cugeo_geometry_cuda_result*>(1);expect(cugeo_geometry_cuda_execute_prepared(f.c.get(),f.p.get(),f.i.get(),&f.r,&none,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY&&!none,"live output owned budget was ignored");
 auto pairs=descriptor<cugeo_geometry_cuda_pairing_request>();pairs.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;pairs.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;pairs.pair_count=3;uint64_t pm[3]={0,0,0},zm[3]={0,0,0};pairs.point_indices=pm;pairs.region_indices=zm;pairs.point_indices_bytes=pairs.region_indices_bytes=24;none=reinterpret_cast<cugeo_geometry_cuda_result*>(1);expect(cugeo_geometry_cuda_evaluate_pairing(f.c.get(),f.p.get(),f.z.get(),&pairs,&none,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY&&!none,"explicit output row cap was ignored");
 int64_t device_counts[2]={};gpu(cuMemcpyDtoHAsync(device_counts,reinterpret_cast<CUdeviceptr>(view.counts),16,consumer));check(cugeo_geometry_cuda_device_lease_release(lease,&d),d);lease=nullptr;expect(device_counts[0]>0&&device_counts[1]>0,"live lease count output lost under pressure");out.reset();work.reset();{auto retry=f.run();expect(info(retry).length==2,"released reservations did not restore admission");}{auto retried=submit_dwithin_pairs(f.c,f.p,f.z,dq);auto answer=wait(retried);expect(info(answer).length==2,"host staging remained unavailable after lease release");}
 f.i.reset();f.p.reset();f.z.reset();expect(memory(f.c).owned_device_bytes==0&&memory(f.c).host_reserved_bytes==0,"context budget failed to retire all resources");f.c.reset();gpu(cuStreamDestroy(consumer));
 // The identical finite-cap policy with10MiB owned fits one query, but another
 // retained output prevents its mandatory scratch admission. No cap changes.
 {auto tight_options=options;tight_options.owned_device_bytes=10*MiB;Fixture tight(tight_options);auto live=tight.run();const auto before=memory(tight.c);auto failed=submit_prepared(tight.c,tight.p,tight.i,tight.r);expect(cugeo_geometry_cuda_job_wait(failed.get(),UINT64_MAX,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY,"owned pressure admitted mandatory scratch");failed.reset();auto after=memory(tight.c);expect(after.owned_device_bytes==before.owned_device_bytes&&after.host_reserved_bytes==before.host_reserved_bytes&&after.owned_device_peak_bytes<=tight_options.owned_device_bytes,"owned rejection leaked or exceeded physical cap");live.reset();auto accepted=tight.run();expect(info(accepted).length==2,"owned reservation release did not restore admission");}
 gpu(cuDevicePrimaryCtxRelease(0));
 std::cout<<"simultaneous owned/host/output limits with live lease, job result and CUB scratch; external residency admitted; exact rollback/retry: PASS\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo/geometry/cuda/arrow_c_device.h"
#include "../../examples/sample_data.h"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include <chrono>
#include <atomic>
#include <array>
#include <cstring>
#include <iostream>
#include <thread>
using namespace cugeo::geometry::cuda;
using cugeo::geometry::cuda::test_support::seam_symbol;
using cugeo::geometry::cuda::test_support::StreamGate;
constexpr const char* fence_hint="LD_PRELOAD libcugeo_geometry_cuda_fence_faults";
void expect(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
void gpu(CUresult status){expect(status==CUDA_SUCCESS,"CUDA test setup failed");}
struct Fault {
 void (*arm)(int,void*)=seam_symbol<void(*)(int,void*)>("cugeo_geometry_cuda_test_fence_arm",fence_hint);
 void (*release)()=seam_symbol<void(*)()>("cugeo_geometry_cuda_test_fence_release",fence_hint);
 int (*info)(int)=seam_symbol<int(*)(int)>("cugeo_geometry_cuda_test_fence_info",fence_hint);
 ~Fault(){release();arm(0,nullptr);}
 void pending(){auto until=std::chrono::steady_clock::now()+std::chrono::seconds(5);while(!(info(0)&&info(1))&&std::chrono::steady_clock::now()<until)std::this_thread::yield();if(!(info(0)&&info(1)))throw std::runtime_error("real delayed work/fence failure not reached: injected="+std::to_string(info(0))+", held="+std::to_string(info(1))+", retired="+std::to_string(info(2)));}
};
using cugeo::geometry::cuda::test_support::memory;
cugeo_geometry_cuda_prepared_request request(const cugeo::geometry::cuda::index& i){auto r=descriptor<cugeo_geometry_cuda_prepared_request>();auto m=info(i);r.operation=CUGEO_GEOMETRY_CUDA_CONTAINS;r.operand_order=CUGEO_GEOMETRY_CUDA_REGION_POINT;r.consumer=CUGEO_GEOMETRY_CUDA_COUNT_ROWS;r.left_count=m.rows;r.expected_region_identity=m.region_identity;r.expected_key_version_hi=m.key_version_hi;r.expected_key_version_lo=m.key_version_lo;return r;}
void jobs(){
 sample_data data;sample_initialize(&data);auto c=create_context(sample_options());auto p=upload(c,data.point_desc),z=upload(c,data.region_desc);
 auto k=descriptor<cugeo_geometry_cuda_group_keys>();k.rows=2;k.values=data.keys;k.validity=data.key_validity;auto i=prepare(c,z,k);auto r=request(i);
 {auto warm=execute_prepared(c,p,i,r);expect(info(warm).length==2,"warm grouped result");}
 const auto before=memory(c);auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
 for(int variant=0;variant<2;++variant){
  Fault fault;fault.arm(1,nullptr);std::cout<<"retirement variant="<<variant<<", fence_gate="<<(fault.info(6)?"after_copy":"before_copy")<<"\n";job work;
  if(variant==0)work=submit_prepared(c,p,i,r);
  else{uint64_t left[7]={0,1,2,3,4,5,6},right[7]={0,0,0,0,0,1,UINT64_MAX};double radii[7]={};uint8_t valid[7]={1,1,1,1,1,1,1};auto q=descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();q.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;q.pair_count=7;q.left_indices=left;q.left_indices_bytes=56;q.right_indices=right;q.right_indices_bytes=56;q.radius=descriptor<cugeo_geometry_cuda_radius_desc>();q.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR;q.radius.count=7;q.radius.host_values=radii;q.radius.host_values_bytes=56;q.radius.host_validity=valid;q.radius.host_validity_bytes=7;work=submit_dwithin_pairs(c,p,z,q);}
  fault.pending();auto state=descriptor<cugeo_geometry_cuda_job_info>();check(cugeo_geometry_cuda_job_query(work.get(),&state,&d),d);expect(state.state==CUGEO_GEOMETRY_CUDA_JOB_RUNNING,"failed fence published completion before draining");expect(!fault.info(2)&&!fault.info(3),"pending query freed allocations");
  fault.release();expect(cugeo_geometry_cuda_job_wait(work.get(),UINT64_MAX,&d)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"fence failure status lost");expect(std::strcmp(d.message,cudaGetErrorString(cudaErrorUnknown))==0,"fence diagnostic lost while draining");
  cugeo_geometry_cuda_result* output=reinterpret_cast<cugeo_geometry_cuda_result*>(1);expect(cugeo_geometry_cuda_job_get_result(work.get(),&output,&d)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&!output,"failed job published result");
  check(cugeo_geometry_cuda_job_query(work.get(),&state,&d),d);expect(state.state==CUGEO_GEOMETRY_CUDA_JOB_FAILED&&state.host_staging_bytes==0,"failed job retained host staging");expect(fault.info(2)&&!fault.info(3)&&!fault.info(4),"fence retirement did not drain before free");
  work.reset();auto after=memory(c);expect(after.owned_device_bytes==before.owned_device_bytes&&after.host_reserved_bytes==before.host_reserved_bytes,"failed query leaked resource budget");
 }
 {auto retry=execute_prepared(c,p,i,r);expect(info(retry).length==2,"context unusable after injected recoverable fence failure");}
 {z.reset();Fault fault;fault.arm(1,nullptr);auto work=submit_prepared(c,p,i,r);fault.pending();p.reset();i.reset();c.reset();std::atomic<bool> done{false};std::thread dropping([&]{work.reset();done=true;});std::this_thread::sleep_for(std::chrono::milliseconds(2));const bool waited=!done;fault.release();dropping.join();expect(waited&&done&&fault.info(2)&&!fault.info(3)&&!fault.info(4),"last job release failed to join pending failed work");}
}
void geometry_leases(){
 sample_data data;sample_initialize(&data);auto c=create_context(sample_options());auto p=upload(c,data.point_desc);auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
 CUcontext current=nullptr;int32_t ordinal=-1;check(cugeo_geometry_cuda_context_cuda_identity(c.get(),&current,&ordinal,&d),d);gpu(cuCtxSetCurrent(current));CUstream stream=nullptr;gpu(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
 Fault fault;auto view=descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();cugeo_geometry_cuda_device_lease* lease=nullptr;const auto before=memory(c);
 // A release after the consumer's own host read completed its stream adds no
 // wait to the host-call budget (cugeo-geometry-cudf contracts/host-calls.md): a
 // fence on that stream would hit the armed failure.
 {auto finished=descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();cugeo_geometry_cuda_device_lease* read=nullptr;check(cugeo_geometry_cuda_geometry_borrow_row_states_device(p.get(),stream,&finished,&read,&d),d);
  uint8_t states[7]={};gpu(cuMemcpyDtoHAsync(states,reinterpret_cast<CUdeviceptr>(finished.states),7,stream));gpu(cuStreamSynchronize(stream));
  fault.arm(2,stream);const auto released=cugeo_geometry_cuda_device_lease_release(read,&d);const bool fenced=fault.info(0);fault.arm(0,nullptr);
  expect(released==CUGEO_GEOMETRY_CUDA_SUCCESS&&!fenced,"release after consumer completion waited on the finished stream");
  expect(states[0]==CUGEO_GEOMETRY_CUDA_NONEMPTY&&states[3]==CUGEO_GEOMETRY_CUDA_NULL&&states[4]==CUGEO_GEOMETRY_CUDA_EMPTY,"geometry state bytes read before release");
  expect(memory(c).host_reserved_bytes==before.host_reserved_bytes,"release after consumer completion kept its lease charge");}
 fault.arm(3,nullptr);expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(p.get(),stream,&view,&lease,&d)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&!lease,"geometry readiness event error published lease");
 expect(memory(c).host_reserved_bytes==before.host_reserved_bytes&&memory(c).owned_device_bytes==before.owned_device_bytes,"failed geometry readiness changed tracked memory");
 fault.arm(0,nullptr);check(cugeo_geometry_cuda_geometry_borrow_row_states_device(p.get(),stream,&view,&lease,&d),d);const auto live=memory(c);
 expect(live.host_reserved_bytes==before.host_reserved_bytes+16&&live.owned_device_bytes==before.owned_device_bytes,"geometry lease charge or owned memory changed");
 auto* observer=c.get();cugeo_geometry_cuda_context_retain(observer);p.reset();c.reset();StreamGate pending(reinterpret_cast<cudaStream_t>(stream));fault.arm(2,stream);
 expect(cugeo_geometry_cuda_device_lease_release(lease,&d)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&fault.info(0),"failed geometry consumer fence must retain retryable lease");
 const auto failed=memory(observer);expect(failed.host_reserved_bytes==live.host_reserved_bytes&&failed.owned_device_bytes==live.owned_device_bytes,"failed geometry release retired live charge/storage");
 pending.open();uint8_t states[7]={};gpu(cuMemcpyDtoHAsync(states,reinterpret_cast<CUdeviceptr>(view.states),7,stream));pending.open();check(cugeo_geometry_cuda_device_lease_release(lease,&d),d);lease=nullptr;expect(!pending.expired(),"consumer gate expired before release retry");
 expect(states[0]==CUGEO_GEOMETRY_CUDA_NONEMPTY&&states[3]==CUGEO_GEOMETRY_CUDA_NULL&&states[4]==CUGEO_GEOMETRY_CUDA_EMPTY,"geometry state bytes lost across release retry");
 const auto retired=memory(observer);expect(!retired.host_reserved_bytes&&!retired.owned_device_bytes,"geometry lease retry did not retire charge/storage");
 cugeo_geometry_cuda_context_release(observer);gpu(cuStreamDestroy(stream));
}
void leases(){
 sample_data data;sample_initialize(&data);auto c=create_context(sample_options());auto p=upload(c,data.point_desc),z=upload(c,data.region_desc);
 auto q=descriptor<cugeo_geometry_cuda_pairs_request>();q.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;q.targets=data.targets;q.target_count=7;auto result=evaluate_pairs(c,p,z,q);
 auto d=descriptor<cugeo_geometry_cuda_diagnostic>();CUcontext current=nullptr;int32_t ordinal=-1;check(cugeo_geometry_cuda_context_cuda_identity(c.get(),&current,&ordinal,&d),d);gpu(cuCtxSetCurrent(current));CUstream stream=nullptr;gpu(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
 Fault fault;auto view=descriptor<cugeo_geometry_cuda_cuda_result_view>();cugeo_geometry_cuda_device_lease* lease=nullptr;
 const auto events=fault.info(5);fault.arm(3,nullptr);expect(cugeo_geometry_cuda_result_borrow_device(result.get(),stream,&view,&lease,&d)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&!lease,"event-record error published lease");expect(fault.info(0)&&fault.info(5)==events,"failed event publication leaked event");
 fault.arm(0,nullptr);check(cugeo_geometry_cuda_result_borrow_device(result.get(),stream,&view,&lease,&d),d);
 uint8_t* values=nullptr;gpu(cuMemAllocHost(reinterpret_cast<void**>(&values),7));
 // Retire unrelated VMM inputs before the final exact consumer warmup;
 // initcheck may synchronize launches after an intervening VMM unmap.
 result.reset();p.reset();z.reset();c.reset();StreamGate pending(reinterpret_cast<cudaStream_t>(stream));fault.arm(2,stream);
 expect(cugeo_geometry_cuda_device_lease_release(lease,&d)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&fault.info(0),"failed consumer fence must retain retryable lease");expect(cuStreamQuery(stream)==CUDA_ERROR_NOT_READY,"consumer was not actually pending on failed lease release");
 pending.open();gpu(cuMemcpyDtoHAsync(values,reinterpret_cast<CUdeviceptr>(view.values),7,stream));pending.open();check(cugeo_geometry_cuda_device_lease_release(lease,&d),d);lease=nullptr;expect(!pending.expired(),"consumer gate expired before release retry");expect(values[0]==1&&values[1]==1&&values[2]==0,"retained result was not readable through consumer completion");gpu(cuMemFreeHost(values));gpu(cuStreamDestroy(stream));
}
void geometry_completion(){
 sample_data data;sample_initialize(&data);auto c=create_context(sample_options());auto points=upload(c,data.point_desc);
 auto d=descriptor<cugeo_geometry_cuda_diagnostic>();CUcontext current=nullptr;int32_t ordinal=-1;
 check(cugeo_geometry_cuda_context_cuda_identity(c.get(),&current,&ordinal,&d),d);gpu(cuCtxSetCurrent(current));
 struct Device {CUdeviceptr pointer=0;explicit Device(size_t bytes){gpu(cuMemAlloc(&pointer,bytes));}~Device(){cuMemFree(pointer);}};
 struct Stream {CUstream value=nullptr;Stream(){gpu(cuStreamCreate(&value,CU_STREAM_NON_BLOCKING));}~Stream(){cuStreamDestroy(value);}} stream;
 Device values(7*sizeof(double)),valid(7);
 auto measure=descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();measure.measure=CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMIN;
 measure.values=reinterpret_cast<void*>(values.pointer);measure.values_bytes=7*sizeof(double);
 measure.valid=reinterpret_cast<uint8_t*>(valid.pointer);measure.valid_bytes=7;
 measure.cuda_context=current;measure.device_ordinal=ordinal;measure.producer_stream=stream.value;
 auto export_request=descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
 export_request.effective_srids=nullptr; export_request.effective_srids_bytes=0;
 export_request.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BBOX; export_request.row_count=7;
 struct Export {
  ArrowSchema schema{};ArrowDeviceArray array{};
  ~Export(){if(schema.release)schema.release(&schema);if(array.array.release)array.array.release(&array.array);}
 };
 auto read=[&](void* host,const void* device,size_t bytes){gpu(cuMemcpyDtoHAsync(host,reinterpret_cast<CUdeviceptr>(device),bytes,stream.value));gpu(cuStreamSynchronize(stream.value));};
 const auto before=memory(c);
 {
  check(cugeo_geometry_cuda_geometry_measure_device(c.get(),points.get(),&measure,nullptr,&d),d);
  Export warm;check(cugeo_geometry_cuda_geometry_export_arrow_device(c.get(),points.get(),&export_request,&warm.schema,&warm.array,nullptr,nullptr,&d),d);
 }
 // The public measures are blocking; export's plan and write barriers both
 // drain before publication (cuda_interop/geometry_export.h).
 for(int variant:{5,1,6}){
  Fault fault;fault.arm(variant,nullptr);Export output;std::atomic<bool> done{false};cugeo_geometry_cuda_status status=CUGEO_GEOMETRY_CUDA_SUCCESS;
  std::thread worker([&]{
   status=variant==5 ? cugeo_geometry_cuda_geometry_measure_device(c.get(),points.get(),&measure,nullptr,&d):
    cugeo_geometry_cuda_geometry_export_arrow_device(c.get(),points.get(),&export_request,&output.schema,&output.array,nullptr,nullptr,&d);
   done=true;
  });
  struct Join {std::thread& worker;Fault& fault;~Join(){fault.release();if(worker.joinable())worker.join();}} join{worker,fault};
  fault.pending();const bool blocked=!done.load();fault.release();worker.join();
  expect(blocked,"blocking geometry call returned while failed fence work was pending");
  expect(status==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&std::strcmp(d.message,cudaGetErrorString(cudaErrorUnknown))==0,"geometry fence failure lost status or original diagnostic");
  expect(!output.schema.release&&!output.array.array.release,"failed export published Arrow storage");
  expect(fault.info(2)&&!fault.info(3)&&!fault.info(4),"geometry failure released storage before draining");
  auto after=memory(c);expect(after.owned_device_bytes==before.owned_device_bytes&&after.host_reserved_bytes==before.host_reserved_bytes,"failed geometry call leaked tracked resources");
  fault.arm(0,nullptr);
  check(cugeo_geometry_cuda_geometry_measure_device(c.get(),points.get(),&measure,nullptr,&d),d);
  std::array<double,7> x{};std::array<uint8_t,7> defined{};
  read(x.data(),measure.values,sizeof(x));read(defined.data(),measure.valid,sizeof(defined));
  for(size_t row=0;row<defined.size();++row){
   const bool present=data.point_states[row]==CUGEO_GEOMETRY_CUDA_NONEMPTY;
   expect(bool(defined[row])==present,"completed point XMIN preserves NULL and EMPTY validity");
   if(present)expect(x[row]==data.points[4*row],"completed point XMIN readable on independent stream");
  }
  {
   Export retry;check(cugeo_geometry_cuda_geometry_export_arrow_device(c.get(),points.get(),&export_request,&retry.schema,&retry.array,nullptr,nullptr,&d),d);
   expect(!retry.array.sync_event&&retry.array.array.length==7&&retry.array.array.n_children==4,"completed bbox publishes ready complete Arrow rows");
   uint8_t bits=0;read(&bits,retry.array.array.buffers[0],1);
   for(size_t column=0;column<4;++column){
    std::array<double,7> bound{};read(bound.data(),retry.array.array.children[column]->buffers[1],sizeof(bound));
    for(size_t row=0;row<bound.size();++row){
     const bool present=data.point_states[row]==CUGEO_GEOMETRY_CUDA_NONEMPTY;
     expect(bool(bits&(1u<<row))==present,"completed bbox preserves NULL and EMPTY validity");
     if(present)expect(bound[row]==data.points[4*row+column%2],"completed point bounds readable on independent stream");
    }
   }
  }
  after=memory(c);expect(after.owned_device_bytes==before.owned_device_bytes&&after.host_reserved_bytes==before.host_reserved_bytes,"geometry retry and final Arrow release balance tracked resources");
 }
}
int main(){try{jobs();geometry_leases();leases();geometry_completion();std::cout<<"pending fence failure, failed event publication, copied request retirement and retryable geometry/result leases: PASS\n";}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "convergence_cases.h"
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <proj.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#include <utility>

static void require(bool condition,const char *message) {
  if(!condition){std::fprintf(stderr,"convergence: %s\n",message);std::exit(1);}
}
static void cuda_check(cudaError_t status) {require(status==cudaSuccess,cudaGetErrorString(status));}
static cugeo_proj_buffer buffer(double *pointer,size_t count,size_t bytes) {
  return {sizeof(cugeo_proj_buffer),0,pointer,bytes,8,16,count};
}
static cugeo_proj_prepared *prepare(uint32_t source,uint32_t target,CUcontext context) {
  cugeo_proj_plan_options options{sizeof(options),source,target,2,1,0,0,0};
  cugeo_proj_plan *plan=nullptr;cugeo_proj_prepared *prepared=nullptr;
  cugeo_proj_error error{};error.abi_size=sizeof(error);
  require(cugeo_proj_plan_create(&options, 0, 0, nullptr, &plan,&error)==0,error.message);
  require(cugeo_proj_prepare_cuda(plan,reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr, &prepared,&error)==0,error.message);
  cugeo_proj_plan_release(plan);
  return prepared;
}
int main(int argc, char **argv) {
  const bool adversarial=argc>1 && !std::strcmp(argv[1],"--adversarial-only");
  if(cudaSetDevice(0)!=cudaSuccess) {std::puts("UNTESTED: no usable CUDA device");return 77;}
  CUcontext context=nullptr;require(cuCtxGetCurrent(&context)==CUDA_SUCCESS,"current context");
  cudaStream_t stream;cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  constexpr size_t capacity=32000,bytes=capacity*16+8;
  std::vector<double> lon(bytes/8,1234),lat(bytes/8,1234),host(bytes/8,1234),gpu(bytes/8,1234),expected(capacity);
  std::vector<unsigned char> host_status(capacity*3,0xA5),gpu_status(capacity*3,0xA5);
  double *dx,*dy,*out;unsigned char *status;
  cuda_check(cudaMalloc(&dx,bytes));cuda_check(cudaMalloc(&dy,bytes));cuda_check(cudaMalloc(&out,bytes));cuda_check(cudaMalloc(&status,capacity*3));
  double maximum=0;size_t compared=0,failures=0;
  std::vector<unsigned char> expected_status(capacity);
  proj_log_level(nullptr,PJ_LOG_NONE);
  for(unsigned zone=1;zone<=60;zone++)for(unsigned south=0;south<2;south++) {
    const uint32_t epsg=(south?32700:32600)+zone;
    auto *prepared=(zone+south)%2?prepare(4326,epsg,context):prepare(epsg,4326,context);
    size_t count=0;
    char definition[128];std::snprintf(definition,sizeof definition,"+proj=utm +zone=%u %s +ellps=WGS84",zone,south?"+south":"");
    PJ *reference=proj_create(nullptr,definition);require(reference,"PROJ oracle creation");
    count=convergence_cases(zone,south,adversarial,lon.data(),lat.data(),capacity);
    for(size_t i=0;i<count;++i)
      expected_status[i]=convergence_oracle(reference,lon[2*i+1],lat[2*i+1],&expected[i]);
    proj_destroy(reference);
    require(count<=capacity,"sample capacity");
    cugeo_proj_convergence_io io{sizeof(io),0,buffer(lon.data(),count,bytes),buffer(lat.data(),count,bytes),buffer(host.data(),count,bytes),{sizeof(cugeo_proj_status_buffer),0,host_status.data(),host_status.size(),1,3,count}};
    cugeo_proj_error error{};error.abi_size=sizeof(error);
    require(cugeo_proj_utm_convergence_host(zone,south,&io,&error)==0,error.message);
    cuda_check(cudaMemcpyAsync(dx,lon.data(),bytes,cudaMemcpyHostToDevice,stream));
    cuda_check(cudaMemcpyAsync(dy,lat.data(),bytes,cudaMemcpyHostToDevice,stream));
    cuda_check(cudaMemcpyAsync(out,gpu.data(),bytes,cudaMemcpyHostToDevice,stream));
    cuda_check(cudaMemsetAsync(status,0xA5,capacity*3,stream));
    io.longitude.data=dx;io.latitude.data=dy;io.convergence.data=out;io.status.data=status;
    require(cugeo_proj_utm_convergence_enqueue(prepared,&io,reinterpret_cast<uintptr_t>(stream),&error)==0,error.message);
    cuda_check(cudaMemcpyAsync(gpu.data(),out,bytes,cudaMemcpyDeviceToHost,stream));
    cuda_check(cudaMemcpyAsync(gpu_status.data(),status,capacity*3,cudaMemcpyDeviceToHost,stream));
    cuda_check(cudaStreamSynchronize(stream));
    cugeo_proj_prepared_release(prepared);
    for(size_t i=0;i<count;i++) {
      const unsigned char wanted=expected_status[i];
      const double gpu_error=convergence_compare(gpu[2*i+1],gpu_status[3*i+1],expected[i],wanted,"CUDA",zone,south,lon[2*i+1],lat[2*i+1]);
      const double host_error=convergence_compare(host[2*i+1],host_status[3*i+1],expected[i],wanted,"host",zone,south,lon[2*i+1],lat[2*i+1]);
      maximum=std::max(maximum,std::max(host_error,gpu_error));
      require(gpu_status[3*i]==0xA5&&gpu_status[3*i+2]==0xA5,"status stride guards");
      require(gpu[2*i]==1234&&host[2*i]==1234,"output stride guards");
      if(wanted==CUGEO_PROJ_ROW_OK)++compared;else ++failures;
    }
  }
  auto *prepared=prepare(32631,4326,context);
  cugeo_proj_convergence_io io{sizeof(io),0,buffer(dx,1,bytes),buffer(dy,1,bytes),buffer(out,1,bytes),{sizeof(cugeo_proj_status_buffer),0,status,capacity*3,1,3,1}};
  cugeo_proj_error error{};error.abi_size=sizeof(error);
  require(cugeo_proj_utm_convergence_host(0,0,&io,&error)==1,"host invalid zone rejection");
  require(cugeo_proj_utm_convergence_enqueue(nullptr,&io,reinterpret_cast<uintptr_t>(stream),&error)==CUGEO_PROJ_INVALID_ARGUMENT,"null prepared rejection");
  for(auto pair:{std::pair<uint32_t,uint32_t>{4326,3857},{32631,32731}}) {
    auto *unrelated=prepare(pair.first,pair.second,context);
    require(cugeo_proj_utm_convergence_enqueue(unrelated,&io,reinterpret_cast<uintptr_t>(stream),&error)==CUGEO_PROJ_UNSUPPORTED,"unrelated or composed prepared rejection");
    cugeo_proj_prepared_release(unrelated);
  }
  const auto saved=io.convergence;io.convergence=io.longitude;
  require(cugeo_proj_utm_convergence_enqueue(prepared,&io,reinterpret_cast<uintptr_t>(stream),&error)==4,"alias rejection");io.convergence=saved;
  require(cugeo_proj_utm_convergence_enqueue(prepared,&io,0,&error)==1,"default stream rejection");
  const auto saved_status=io.status;
  io.status.data=reinterpret_cast<unsigned char *>(out);io.status.offset_bytes=8;
  require(cugeo_proj_utm_convergence_enqueue(prepared,&io,reinterpret_cast<uintptr_t>(stream),&error)==CUGEO_PROJ_BUFFER_ERROR,"status/output overlap");
  io.status=saved_status;
  CUdevice device;require(cuCtxGetDevice(&device)==CUDA_SUCCESS,"current device");
  CUcontext other;
#if CUDA_VERSION >= 13000
  require(cuCtxCreate(&other,nullptr,0,device)==CUDA_SUCCESS,"secondary context");
#else
  require(cuCtxCreate(&other,0,device)==CUDA_SUCCESS,"secondary context");
#endif
  CUdeviceptr foreign;CUstream foreign_stream;
  require(cuMemAlloc(&foreign,bytes)==CUDA_SUCCESS,"secondary allocation");
  require(cuStreamCreate(&foreign_stream,CU_STREAM_NON_BLOCKING)==CUDA_SUCCESS,"secondary stream");
  require(cugeo_proj_utm_convergence_enqueue(prepared,&io,reinterpret_cast<uintptr_t>(stream),&error)==CUGEO_PROJ_CUDA_ERROR,"noncurrent bound context");
  require(cuCtxSetCurrent(context)==CUDA_SUCCESS,"restore context");
  require(cugeo_proj_utm_convergence_enqueue(prepared,&io,reinterpret_cast<uintptr_t>(foreign_stream),&error)==CUGEO_PROJ_CUDA_ERROR,"foreign stream");
  const auto saved_longitude=io.longitude;io.longitude.data=reinterpret_cast<void *>(foreign);
  require(cugeo_proj_utm_convergence_enqueue(prepared,&io,reinterpret_cast<uintptr_t>(stream),&error)==CUGEO_PROJ_CUDA_ERROR,"foreign device pointer");
  io.longitude=saved_longitude;
  require(cuCtxSetCurrent(other)==CUDA_SUCCESS,"secondary cleanup context");
  require(cuStreamDestroy(foreign_stream)==CUDA_SUCCESS,"secondary stream cleanup");
  require(cuMemFree(foreign)==CUDA_SUCCESS,"secondary allocation cleanup");
  require(cuCtxDestroy(other)==CUDA_SUCCESS,"secondary context cleanup");
  require(cuCtxSetCurrent(context)==CUDA_SUCCESS,"restore context after cleanup");
  const double shared=3;
  cuda_check(cudaMemcpyAsync(dx+1,&shared,8,cudaMemcpyHostToDevice,stream));
  const auto saved_latitude=io.latitude;io.latitude=io.longitude;
  require(cugeo_proj_utm_convergence_enqueue(prepared,&io,reinterpret_cast<uintptr_t>(stream),&error)==0,"shared longitude/latitude input");
  double shared_result;unsigned char shared_status;
  cuda_check(cudaMemcpyAsync(&shared_result,out+1,8,cudaMemcpyDeviceToHost,stream));
  cuda_check(cudaMemcpyAsync(&shared_status,status+1,1,cudaMemcpyDeviceToHost,stream));
  cuda_check(cudaStreamSynchronize(stream));
  PJ *shared_reference=proj_create(nullptr,"+proj=utm +zone=31 +ellps=WGS84");require(shared_reference,"shared-input oracle");
  double shared_expected;const unsigned char shared_wanted=convergence_oracle(shared_reference,3,3,&shared_expected);
  convergence_compare(shared_result,shared_status,shared_expected,shared_wanted,"CUDA shared inputs",31,0,3,3);
  proj_destroy(shared_reference);io.latitude=saved_latitude;
  const double capture_lon=177,capture_lat=40;
  PJ *capture_reference=proj_create(nullptr,"+proj=utm +zone=60 +south +ellps=WGS84");
  require(capture_reference,"capture oracle");
  double capture_expected;
  require(convergence_oracle(capture_reference,capture_lon,capture_lat,&capture_expected)==CUGEO_PROJ_ROW_OK,"capture oracle status");
  proj_destroy(capture_reference);
  cuda_check(cudaMemcpyAsync(dx+1,&capture_lon,8,cudaMemcpyHostToDevice,stream));
  cuda_check(cudaMemcpyAsync(dy+1,&capture_lat,8,cudaMemcpyHostToDevice,stream));
  cudaGraph_t graph;cudaGraphExec_t executable;
  auto *capture_prepared=prepare(4326,32760,context);
  cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
  require(cugeo_proj_utm_convergence_enqueue(capture_prepared,&io,reinterpret_cast<uintptr_t>(stream),&error)==0,"graph capture enqueue");
  cuda_check(cudaStreamEndCapture(stream,&graph));cuda_check(cudaGraphInstantiate(&executable,graph,0));
  cuda_check(cudaMemsetAsync(out,0xff,bytes,stream));
  cuda_check(cudaGraphLaunch(executable,stream));
  double replay=NAN;
  cuda_check(cudaMemcpyAsync(&replay,out+1,sizeof(replay),cudaMemcpyDeviceToHost,stream));
  cuda_check(cudaStreamSynchronize(stream));require(std::isfinite(replay)&&std::abs(replay-capture_expected)<=1e-7,"graph replay output");
  cuda_check(cudaGraphExecDestroy(executable));cuda_check(cudaGraphDestroy(graph));
  cugeo_proj_prepared_release(capture_prepared);
  io.longitude.count=io.latitude.count=io.convergence.count=io.status.count=0;
  io.longitude.data=io.latitude.data=io.convergence.data=io.status.data=nullptr;
  require(cugeo_proj_utm_convergence_enqueue(prepared,&io,reinterpret_cast<uintptr_t>(stream),&error)==0,"empty batch");
  cugeo_proj_prepared_release(prepared);
  cuda_check(cudaFree(dx));cuda_check(cudaFree(dy));cuda_check(cudaFree(out));cuda_check(cudaFree(status));cuda_check(cudaStreamDestroy(stream));
  require(compared!=0 && failures!=0,"successful and rejected oracle comparisons");std::printf("%zu successful, %zu rejected host/CUDA PROJ %s factors; maximum error %.12g degrees\n",compared,failures,proj_info().version,maximum);
}

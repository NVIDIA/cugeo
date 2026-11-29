// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/proj/arrow.h"
#include "cuda_api_error_probes.h"
#include "support/cuda_harness.cuh"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cmath>
#include <cstdio>

using cugeo_proj_test::check;

static int releases=0;
static void release_schema(ArrowSchema* value){++releases;value->release=nullptr;}
static void release_array(ArrowArray* value){++releases;value->release=nullptr;}

int main(){
  if(cuInit(0)!=CUDA_SUCCESS){std::puts("UNTESTED: CUDA driver initialization failed");return 77;}int devices=0;if(cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices){std::puts("UNTESTED: no CUDA device");return 77;}CUdevice d;CUcontext context;cuDeviceGet(&d,0);cuDevicePrimaryCtxRetain(&context,d);cuCtxSetCurrent(context);
  double input_x[4]={99,3,6,99},input_y[4]={99,0,45,99};double *dx,*dy,*ox,*oy;uint8_t *in_valid,*out_valid,*status;cudaMalloc(&dx,sizeof(input_x));cudaMalloc(&dy,sizeof(input_y));cudaMalloc(&ox,sizeof(input_x));cudaMalloc(&oy,sizeof(input_y));cudaMalloc(&in_valid,1);cudaMalloc(&out_valid,4);cudaMemset(out_valid,0,4);cudaMalloc(&status,4);cudaMemcpy(dx,input_x,sizeof(input_x),cudaMemcpyHostToDevice);cudaMemcpy(dy,input_y,sizeof(input_y),cudaMemcpyHostToDevice);uint8_t bits=0b00000110;cudaMemcpy(in_valid,&bits,1,cudaMemcpyHostToDevice);
  ArrowSchema ix{ "g",nullptr,nullptr,0,0,nullptr,nullptr,release_schema,nullptr},iy=ix,oxs=ix,oys=ix;ArrowSchema* in_children[2]={&ix,&iy};ArrowSchema* out_children[2]={&oxs,&oys};ArrowSchema input_schema{"+s",nullptr,nullptr,2,2,in_children,nullptr,release_schema,nullptr};ArrowSchema output_schema{"+s",nullptr,nullptr,2,2,out_children,nullptr,release_schema,nullptr};ArrowSchema status_schema{"C",nullptr,nullptr,0,0,nullptr,nullptr,release_schema,nullptr};
  const void* ix_buffers[2]={nullptr,dx};const void* iy_buffers[2]={nullptr,dy};const void* ox_buffers[2]={nullptr,ox};const void* oy_buffers[2]={nullptr,oy};ArrowArray ixa{4,0,0,2,0,ix_buffers,nullptr,nullptr,nullptr,nullptr},iya=ixa,oxa=ixa,oya=ixa;iya.buffers=iy_buffers;oxa.buffers=ox_buffers;oya.buffers=oy_buffers;ArrowArray* input_children[2]={&ixa,&iya};ArrowArray* output_children[2]={&oxa,&oya};const void* input_buffers[1]={in_valid};const void* output_buffers[1]={out_valid};ArrowArray input_array{2,0,1,1,2,input_buffers,input_children,nullptr,release_array,nullptr};ArrowArray output_array{2,0,1,1,2,output_buffers,output_children,nullptr,release_array,nullptr};const void* status_buffers[2]={nullptr,status};ArrowArray status_array{2,0,1,2,0,status_buffers,nullptr,nullptr,release_array,nullptr};cudaEvent_t ready;cudaEventCreateWithFlags(&ready,cudaEventDisableTiming);cudaEventRecord(ready,0);ArrowDeviceArray input{input_array,0,ARROW_DEVICE_CUDA,&ready,{0,0,0}},output{output_array,0,ARROW_DEVICE_CUDA,nullptr,{0,0,0}},statuses{status_array,0,ARROW_DEVICE_CUDA,nullptr,{0,0,0}};
  cugeo_proj_error error{sizeof(error),0,{0}};cugeo_proj_arrow_binding* binding=nullptr;check(cugeo_proj_arrow_binding_create(&input_schema,&input,&output_schema,&output,&status_schema,&statuses,&binding,&error),error,"arrow bind");if(input.array.release||output.array.release||statuses.array.release||input_schema.release||output_schema.release||status_schema.release)return 2;
  cugeo_proj_plan_options options{sizeof(options),4326,32631,2,1,0,0,0};cugeo_proj_plan* plan=nullptr;cugeo_proj_prepared* prepared=nullptr;cugeo_proj_workspace* workspace=nullptr;check(cugeo_proj_plan_create(&options, 0, 0, nullptr, &plan,&error),error,"plan");check(cugeo_proj_prepare_cuda(plan,reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr, &prepared,&error),error,"prepare");check(cugeo_proj_workspace_create(prepared, 0, 0, nullptr, &workspace,&error),error,"workspace");cudaStream_t stream;cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking);cugeo_proj_execution* execution=nullptr;
  // A failed Arrow dependency wait owns its CUDA runtime error. The failure
  // must not poison the immediate retry on the same host thread. A null event
  // fails deterministically; waiting on a destroyed event is undefined.
  if(cuda_api_error_probe("Arrow dependency wait on a null event")){cudaEvent_t valid_ready=ready;ready=nullptr;if(cugeo_proj_arrow_enqueue(binding,prepared,workspace,reinterpret_cast<uintptr_t>(stream),&execution,&error)!=CUGEO_PROJ_CUDA_ERROR||execution!=nullptr)return 5;if(cudaPeekAtLastError()!=cudaSuccess)return 6;ready=valid_ready;}
  check(cugeo_proj_arrow_enqueue(binding,prepared,workspace,reinterpret_cast<uintptr_t>(stream),&execution,&error),error,"arrow enqueue retry after failed wait");check(cugeo_proj_execution_wait(execution,&error),error,"wait");cugeo_proj_execution_release(execution);double got[4];uint8_t got_status[4];cudaMemcpy(got,ox,sizeof(got),cudaMemcpyDeviceToHost);cudaMemcpy(got_status,status,4,cudaMemcpyDeviceToHost);if(!std::isfinite(got[1])||std::abs(got[1]-500000.0)>1e-6||got_status[1]!=0||got_status[2]!=0)return 3;
  cugeo_proj_arrow_binding_release(binding);if(releases!=6){std::fprintf(stderr,"expected 6 releases, got %d\n",releases);return 4;}cugeo_proj_workspace_release(workspace);cugeo_proj_prepared_release(prepared);cugeo_proj_plan_release(plan);cudaStreamDestroy(stream);cudaEventDestroy(ready);cudaFree(dx);cudaFree(dy);cudaFree(ox);cudaFree(oy);cudaFree(in_valid);cudaFree(out_valid);cudaFree(status);cuDevicePrimaryCtxRelease(d);std::puts("PASS: Arrow Device sliced nullable zero-copy binding and release callbacks");return 0;
}

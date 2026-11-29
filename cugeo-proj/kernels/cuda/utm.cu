// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2018, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// Poder/Engsager order-6 Transverse Mercator implementation.
//
// The Clenshaw evaluation and conformal-latitude formulation are based on
// NVIDIA RAPIDS cuProj and PROJ Transverse Mercator work, and the convergence
// factor-domain guards on PROJ's factors.cpp; see THIRD_PARTY_NOTICES.md.
// Modified for cugeo-proj's buffer, domain, row-status, stream, and lifetime
// contracts.
#include "cugeo/proj/proj.h"
#include "cugeo/proj/convergence.h"
#include "common/abi_validation.cuh"
#include "common/native_status.cuh"
#include "common/runtime.cuh"
#include "resources/device_memory.cuh"
#include "cugeo/proj/experimental/device/detail/utm_row.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <climits>
#include <initializer_list>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>

static_assert(CUGEO_PROJ_UTM_DOUBLE_ANGLE == CUGEO_PROJ_CUDA_VARIANT_UTM_ARITHMETIC_DOUBLE_ANGLE);
static_assert(CUGEO_PROJ_UTM_AUXILIARY_LATITUDE == CUGEO_PROJ_CUDA_VARIANT_UTM_ARITHMETIC_AUXILIARY_LATITUDE);
static_assert(CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_SOUTH_POLE_STRICT == CUGEO_PROJ_CUDA_VARIANT_UTM_ARITHMETIC_AUXILIARY_LATITUDE_SOUTH_POLE_STRICT);
static_assert(CUGEO_PROJ_UTM_DOUBLE_ANGLE_FUSED == CUGEO_PROJ_CUDA_VARIANT_UTM_ARITHMETIC_DOUBLE_ANGLE_FUSED);
static_assert(CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_FUSED == CUGEO_PROJ_CUDA_VARIANT_UTM_ARITHMETIC_AUXILIARY_LATITUDE_FUSED);
static_assert(CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED == CUGEO_PROJ_CUDA_VARIANT_UTM_ARITHMETIC_AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED);
static_assert(CUGEO_PROJ_UTM_DOUBLE_ANGLE_FUSED_LOOP == CUGEO_PROJ_CUDA_VARIANT_UTM_ARITHMETIC_DOUBLE_ANGLE_FUSED_LOOP);
static_assert(CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_FUSED_LOOP == CUGEO_PROJ_CUDA_VARIANT_UTM_ARITHMETIC_AUXILIARY_LATITUDE_FUSED_LOOP);
static_assert(CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED_LOOP == CUGEO_PROJ_CUDA_VARIANT_UTM_ARITHMETIC_AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED_LOOP);

namespace {
using DeviceIo = cugeo_proj_device_io;

namespace device = cugeo::proj::experimental::device_v1::detail;

bool contiguous_without_validity(const DeviceIo& io){return !io.has_input_validity&&!io.has_output_validity&&io.x.stride_bytes==sizeof(double)&&io.y.stride_bytes==sizeof(double)&&io.out_x.stride_bytes==sizeof(double)&&io.out_y.stride_bytes==sizeof(double)&&io.status.stride_bytes==1;}

// Beyond this forward northing magnitude a one-ulp difference in the
// reference's host sine or cosine can move a GRS80 row by more than 1e-6 m.
constexpr double kGrs80MaximumForwardNorthingMetres = 1e8;

template <typename Ellipsoid>
__device__ __forceinline__ uint8_t plan_row(double a,double b,unsigned zone,bool south,unsigned arithmetic,unsigned direction,double* ox,double* oy){
  const uint8_t status=device::transform_row(a,b,device::zone_parameters<Ellipsoid>{zone,south,arithmetic},direction,ox,oy);
  if constexpr(std::is_same_v<Ellipsoid,device::grs80_ellipsoid>){
    if(status==CUGEO_PROJ_ROW_OK&&direction==CUGEO_PROJ_DEVICE_UTM_FORWARD&&!(fabs(*oy)<=kGrs80MaximumForwardNorthingMetres))return CUGEO_PROJ_ROW_OUTSIDE_LIMITS;
  }
  return status;
}

template <typename Ellipsoid>
__global__ void transform_kernel(DeviceIo io,unsigned zone,bool south,unsigned arithmetic,unsigned direction){
  size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=io.x.count)return;
  // Both inputs are loaded before either output is written, including in-place layouts.
  const double a=cugeo_proj_load64(io.x,i),b=cugeo_proj_load64(io.y,i); double ox=NAN,oy=NAN; uint8_t status=CUGEO_PROJ_ROW_OK;
  if(!cugeo_proj_valid_at(io.has_input_validity?&io.input_validity:nullptr,i)) status=CUGEO_PROJ_ROW_NULL_INPUT;
  else status=plan_row<Ellipsoid>(a,b,zone,south,arithmetic,direction,&ox,&oy);
  cugeo_proj_store64(io.out_x,i,status==CUGEO_PROJ_ROW_OK?ox:NAN);cugeo_proj_store64(io.out_y,i,status==CUGEO_PROJ_ROW_OK?oy:NAN);cugeo_proj_status_at(io.status,i,status);
}

template <typename Ellipsoid>
__global__ void transform_contiguous_kernel(const double* input_x,const double* input_y,double* output_x,double* output_y,uint8_t* statuses,size_t count,unsigned zone,bool south,unsigned arithmetic,unsigned direction){
  size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;
  const double a=input_x[i],b=input_y[i];double ox=NAN,oy=NAN;
  const uint8_t status=plan_row<Ellipsoid>(a,b,zone,south,arithmetic,direction,&ox,&oy);
  output_x[i]=status==CUGEO_PROJ_ROW_OK?ox:NAN;output_y[i]=status==CUGEO_PROJ_ROW_OK?oy:NAN;statuses[i]=status;
}

template <typename Ellipsoid>
void launch_fixed_zone(const DeviceIo& device_io,const cugeo_proj_transform_io* io,unsigned blocks,unsigned threads,cudaStream_t stream,unsigned zone,bool south,unsigned arithmetic,unsigned direction){
  if(contiguous_without_validity(device_io)){const double* ix=reinterpret_cast<const double*>(reinterpret_cast<const char*>(io->x.data)+io->x.offset_bytes);const double* iy=reinterpret_cast<const double*>(reinterpret_cast<const char*>(io->y.data)+io->y.offset_bytes);double* ox=reinterpret_cast<double*>(reinterpret_cast<char*>(io->out_x.data)+io->out_x.offset_bytes);double* oy=reinterpret_cast<double*>(reinterpret_cast<char*>(io->out_y.data)+io->out_y.offset_bytes);uint8_t* st=reinterpret_cast<uint8_t*>(reinterpret_cast<char*>(io->status.data)+io->status.offset_bytes);transform_contiguous_kernel<Ellipsoid><<<blocks,threads,0,stream>>>(ix,iy,ox,oy,st,io->x.count,zone,south,arithmetic,direction);}
  else transform_kernel<Ellipsoid><<<blocks,threads,0,stream>>>(device_io,zone,south,arithmetic,direction);
}

bool grs80_fixed_zone(const cugeo_proj_cuda_plan* plan){return plan->method==CUGEO_PROJ_CUDA_UTM&&plan->variant==CUGEO_PROJ_CUDA_VARIANT_UTM_FIXED_ZONE&&plan->parameters[CUGEO_PROJ_CUDA_SLOT_UTM_FIXED_ELLIPSOID]==CUGEO_PROJ_CUDA_VARIANT_UTM_ELLIPSOID_GRS80;}

int fail(char* message,size_t cap,const char* where,CUresult result){const char* name=nullptr;const char* detail=nullptr;cuGetErrorName(result,&name);cuGetErrorString(result,&detail);if(message&&cap)snprintf(message,cap,"%s: %s (%s)",where,name?name:"CUDA_ERROR",detail?detail:"no detail");return cugeo_proj_driver_failure(result);}
int fail_rt(char* message,size_t cap,const char* where,cudaError_t result){if(message&&cap)snprintf(message,cap,"%s: %s",where,cudaGetErrorString(result));return cugeo_proj_runtime_failure(result);}
// An error already in the thread slot belongs to an earlier call, so it never
// classifies this one as exhaustion.
int fail_inherited(char* message,size_t cap,const char* where,cudaError_t result){fail_rt(message,cap,where,result);return CUGEO_PROJ_NATIVE_FAILED;}
int pointer_context(void* p,CUcontext expected,char* message,size_t cap){if(cugeo_proj_abi::pointer_in_context(p,expected))return 0;if(message&&cap)snprintf(message,cap,"device pointer is not device memory of the expected CUDA context");return 1;}

// Writes each row's cause when `causes` is not null, then its public status.
__global__ void finalize_status_kernel(uint8_t* status,size_t status_stride,uint8_t* causes,size_t causes_stride,size_t count){
  size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;const uint8_t value=status[i*status_stride];
  if(causes)causes[i*causes_stride]=cugeo_proj_status_failure(value);
  if(value==CUGEO_PROJ_ROW_OUTSIDE_LIMITS)status[i*status_stride]=CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
}

// Launches after the kernels that write the final statuses, on their stream.
int launch_finalize_statuses(uint8_t* status,size_t status_stride,uint8_t* causes,size_t causes_stride,size_t count,cudaStream_t stream,char* message,size_t cap){
  if(!count)return 0;constexpr unsigned threads=256;size_t block_count=(count-1)/threads+1;if(block_count>INT_MAX){if(message&&cap)snprintf(message,cap,"row count exceeds CUDA grid coverage");return 1;}
  cudaError_t r=cugeo_proj_cuda_launch_ready();if(r!=cudaSuccess)return fail_inherited(message,cap,"pre-existing CUDA runtime error before status finalization launch",r);
  finalize_status_kernel<<<unsigned(block_count),threads,0,stream>>>(status,status_stride,causes,causes_stride,count);r=cugeo_proj_cuda_launch_result();return r==cudaSuccess?0:fail_rt(message,cap,"status finalization kernel launch",r);
}
}

extern "C" cudaError_t cugeo_proj_launch_cylindrical(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream);
extern "C" cudaError_t cugeo_proj_launch_tmerc_general(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream, int derived);
extern "C" cudaError_t cugeo_proj_launch_conformal(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream);
extern "C" cudaError_t cugeo_proj_launch_equal_area(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream);
extern "C" cudaError_t cugeo_proj_launch_azimuthal(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream);
extern "C" cudaError_t cugeo_proj_launch_sinu_robin(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream);
extern "C" cudaError_t cugeo_proj_launch_world(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream);
extern "C" cudaError_t cugeo_proj_launch_specialized(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream);
extern "C" cudaError_t cugeo_proj_launch_repair(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream);
extern "C" cudaError_t cugeo_proj_validate_cylindrical(const cugeo_proj_cuda_plan* plan);
extern "C" cudaError_t cugeo_proj_validate_tmerc_general(const cugeo_proj_cuda_plan* plan);
extern "C" cudaError_t cugeo_proj_validate_conformal(const cugeo_proj_cuda_plan* plan);
extern "C" cudaError_t cugeo_proj_validate_equal_area(const cugeo_proj_cuda_plan* plan);
extern "C" cudaError_t cugeo_proj_validate_azimuthal(const cugeo_proj_cuda_plan* plan);
extern "C" cudaError_t cugeo_proj_validate_sinu_robin(const cugeo_proj_cuda_plan* plan);
extern "C" cudaError_t cugeo_proj_validate_world(const cugeo_proj_cuda_plan* plan);
extern "C" cudaError_t cugeo_proj_validate_specialized(const cugeo_proj_cuda_plan* plan);
extern "C" cudaError_t cugeo_proj_validate_repair(const cugeo_proj_cuda_plan* plan);

namespace {
// Requires a successful cuInit in this process; cugeo_proj_cuda_validate_context runs it at preparation.
int current_context_matches(uintptr_t expected,char* message,size_t cap){
  CUcontext current=nullptr;CUresult r=cuCtxGetCurrent(&current);if(r!=CUDA_SUCCESS)return fail(message,cap,"cuCtxGetCurrent",r);if(!current){if(message&&cap)snprintf(message,cap,"no CUDA context is current");return 2;}if(reinterpret_cast<uintptr_t>(current)!=expected){if(message&&cap)snprintf(message,cap,"current CUDA context does not match prepared context");return 1;}return 0;
}
int stream_context_matches(uintptr_t expected,uintptr_t stream_value,char* message,size_t cap){
  int result=current_context_matches(expected,message,cap);if(result)return result;
  CUcontext actual=nullptr;
  CUresult status=cuStreamGetCtx(reinterpret_cast<CUstream>(stream_value),&actual);
  if(status!=CUDA_SUCCESS)return fail(message,cap,"cuStreamGetCtx",status);
  if(actual!=reinterpret_cast<CUcontext>(expected)){
    if(message&&cap)snprintf(message,cap,"stream belongs to a different CUDA context");return 1;
  }
  return 0;
}
}

extern "C" int cugeo_proj_cuda_validate_context(uintptr_t expected,char* message,size_t cap){
  CUresult r=cuInit(0);if(r!=CUDA_SUCCESS)return fail(message,cap,"cuInit",r);return current_context_matches(expected,message,cap);
}
extern "C" int cugeo_proj_cuda_event_create(void** out,char* message,size_t cap){cudaEvent_t event=nullptr;cudaError_t r=cudaEventCreateWithFlags(&event,cudaEventDisableTiming);if(r!=cudaSuccess){cugeo_proj_cuda_consume_owned_runtime_error(r);return fail_rt(message,cap,"cudaEventCreateWithFlags",r);}*out=event;return 0;}
extern "C" void cugeo_proj_cuda_event_destroy(void* event){if(event)cudaEventDestroy(static_cast<cudaEvent_t>(event));}
extern "C" int cugeo_proj_cuda_event_query(void* event,int* complete,char* message,size_t cap){cudaError_t r=cudaEventQuery(static_cast<cudaEvent_t>(event));if(r==cudaSuccess){*complete=1;return 0;}if(r==cudaErrorNotReady){*complete=0;return 0;}cugeo_proj_cuda_consume_owned_runtime_error(r);return fail_rt(message,cap,"cudaEventQuery",r);}
extern "C" int cugeo_proj_cuda_event_wait(void* event,char* message,size_t cap){cudaError_t r=cudaEventSynchronize(static_cast<cudaEvent_t>(event));if(r!=cudaSuccess)cugeo_proj_cuda_consume_owned_runtime_error(r);return r==cudaSuccess?0:fail_rt(message,cap,"cudaEventSynchronize",r);}
extern "C" int cugeo_proj_cuda_event_record(void* event,uintptr_t stream_value,char* message,size_t cap){cudaError_t r=cudaEventRecord(static_cast<cudaEvent_t>(event),reinterpret_cast<cudaStream_t>(stream_value));if(r!=cudaSuccess)cugeo_proj_cuda_consume_owned_runtime_error(r);return r==cudaSuccess?0:fail_rt(message,cap,"cudaEventRecord",r);}
extern "C" int cugeo_proj_cuda_stream_query(uintptr_t stream_value,int* complete,char* message,size_t cap){CUresult r=cuStreamQuery(reinterpret_cast<CUstream>(stream_value));if(r==CUDA_SUCCESS){*complete=1;return 0;}if(r==CUDA_ERROR_NOT_READY){*complete=0;return 0;}return fail(message,cap,"cuStreamQuery",r);}
extern "C" int cugeo_proj_cuda_stream_wait(uintptr_t stream_value,char* message,size_t cap){CUresult r=cuStreamSynchronize(reinterpret_cast<CUstream>(stream_value));return r==CUDA_SUCCESS?0:fail(message,cap,"cuStreamSynchronize",r);}

// Checks the plan header and family parameters once, at preparation; launches trust an accepted plan.
extern "C" int cugeo_proj_cuda_validate_plan(const cugeo_proj_cuda_plan* plan,char* message,size_t cap){
  if(!plan||plan->argument_layout_version!=CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION||(plan->direction!=1&&plan->direction!=2)){if(message&&cap)snprintf(message,cap,"invalid prepared CUDA plan or IO descriptor");return 1;}
  cudaError_t r=cudaSuccess;
  if(plan->method==CUGEO_PROJ_CUDA_UTM&&plan->variant==CUGEO_PROJ_CUDA_VARIANT_UTM_GENERAL_TMERC)r=cugeo_proj_validate_tmerc_general(plan);
  else if(plan->method==CUGEO_PROJ_CUDA_UTM){if(plan->variant!=CUGEO_PROJ_CUDA_VARIANT_UTM_FIXED_ZONE){if(message&&cap)snprintf(message,cap,"invalid prepared UTM variant");return 1;}unsigned zone=unsigned(plan->parameters[CUGEO_PROJ_CUDA_SLOT_UTM_FIXED_ZONE]);double arithmetic_value=plan->parameters[CUGEO_PROJ_CUDA_SLOT_UTM_FIXED_ARITHMETIC_PROFILE];if(!cugeo::proj::experimental::device_v1::detail::supported_arithmetic(arithmetic_value)){if(message&&cap)snprintf(message,cap,"unsupported UTM arithmetic profile");return 1;}if(zone<1||zone>60){if(message&&cap)snprintf(message,cap,"invalid prepared UTM zone");return 1;}const double ellipsoid=plan->parameters[CUGEO_PROJ_CUDA_SLOT_UTM_FIXED_ELLIPSOID];if(ellipsoid!=CUGEO_PROJ_CUDA_VARIANT_UTM_ELLIPSOID_WGS84&&ellipsoid!=CUGEO_PROJ_CUDA_VARIANT_UTM_ELLIPSOID_GRS80){if(message&&cap)snprintf(message,cap,"invalid prepared UTM ellipsoid");return 1;}}
  else if(plan->method>=CUGEO_PROJ_CUDA_WEB_MERCATOR&&plan->method<=CUGEO_PROJ_CUDA_EQUIDISTANT_CYLINDRICAL)r=cugeo_proj_validate_cylindrical(plan);
  else if(plan->method==CUGEO_PROJ_CUDA_LAMBERT_CONFORMAL_CONIC||plan->method==CUGEO_PROJ_CUDA_POLAR_STEREOGRAPHIC)r=cugeo_proj_validate_conformal(plan);
  else if(plan->method>=CUGEO_PROJ_CUDA_ALBERS_EQUAL_AREA&&plan->method<=CUGEO_PROJ_CUDA_LAMBERT_AZIMUTHAL_EQUAL_AREA)r=cugeo_proj_validate_equal_area(plan);
  else if(plan->method>=CUGEO_PROJ_CUDA_ORTHOGRAPHIC&&plan->method<=CUGEO_PROJ_CUDA_AZIMUTHAL_EQUIDISTANT)r=cugeo_proj_validate_azimuthal(plan);
  else if(plan->method==CUGEO_PROJ_CUDA_SINUSOIDAL||plan->method==CUGEO_PROJ_CUDA_ROBINSON)r=cugeo_proj_validate_sinu_robin(plan);
  else if((plan->method>=CUGEO_PROJ_CUDA_EQUAL_EARTH&&plan->method<=CUGEO_PROJ_CUDA_ECKERT_VI)||plan->method==CUGEO_PROJ_CUDA_NATURAL_EARTH)r=cugeo_proj_validate_world(plan);
  else if(plan->method>=CUGEO_PROJ_CUDA_OBLIQUE_MERCATOR&&plan->method<=CUGEO_PROJ_CUDA_GEOSTATIONARY)r=cugeo_proj_validate_specialized(plan);
  else if(plan->method==CUGEO_PROJ_CUDA_OBLIQUE_STEREOGRAPHIC||plan->method==CUGEO_PROJ_CUDA_WINKEL_TRIPEL)r=cugeo_proj_validate_repair(plan);
  else r=cudaErrorInvalidValue;
  return r==cudaSuccess?0:fail_rt(message,cap,"projection transform kernel launch",r);
}

extern "C" int cugeo_proj_cuda_validate_enqueue(const cugeo_proj_transform_io* io,const cugeo_proj_cuda_plan* plan,uintptr_t expected,uintptr_t stream_value,int* captured,char* message,size_t cap){
  if(!io||!plan||!captured||plan->argument_layout_version!=CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION||(plan->direction!=1&&plan->direction!=2)){if(message&&cap)snprintf(message,cap,"invalid prepared CUDA plan or IO descriptor");return 1;}
  int v=stream_context_matches(expected,stream_value,message,cap);if(v)return v;CUcontext expected_ctx=reinterpret_cast<CUcontext>(expected);CUstream stream=reinterpret_cast<CUstream>(stream_value);
  cudaError_t inherited=cugeo_proj_cuda_launch_ready();if(inherited!=cudaSuccess)return fail_inherited(message,cap,"pre-existing CUDA runtime error before enqueue validation",inherited);
  cudaStreamCaptureStatus capture_status;cudaError_t capture_result=cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream),&capture_status);if(capture_result!=cudaSuccess){cugeo_proj_cuda_consume_owned_runtime_error(capture_result);return fail_rt(message,cap,"cudaStreamIsCapturing",capture_result);}*captured=capture_status!=cudaStreamCaptureStatusNone;
  if(io->x.count){size_t block_count=(io->x.count-1)/256+1;if(block_count>INT_MAX){if(message&&cap)snprintf(message,cap,"row count exceeds CUDA grid coverage");return 1;}void* ptrs[]={io->x.data,io->y.data,io->out_x.data,io->out_y.data,io->status.data,io->input_validity?io->input_validity->data:nullptr,io->output_validity?io->output_validity->data:nullptr,io->failure_causes?io->failure_causes->data:nullptr};for(void* p:ptrs)if(pointer_context(p,expected_ctx,message,cap))return 1;}
  return 0;
}

// Launches a plan that cugeo_proj_cuda_validate_plan accepted on IO that cugeo_proj_cuda_validate_enqueue accepted,
// on the same thread and stream. Records event unless captured is nonzero or event is null. With finalize, the
// statuses are public and io->failure_causes, when present, holds the causes; without it, a row outside an
// implementation bound keeps CUGEO_PROJ_ROW_OUTSIDE_LIMITS for a later stage, merge or route step to read.
extern "C" int cugeo_proj_cuda_launch(const cugeo_proj_transform_io* io,const cugeo_proj_cuda_plan* plan,uintptr_t stream_value,void* event,int captured,int finalize,int derived,char* message,size_t cap){
  cudaError_t r=cugeo_proj_cuda_launch_ready();
  if(r!=cudaSuccess)return fail_inherited(message,cap,"pre-existing CUDA runtime error before enqueue",r);
  DeviceIo device_io{};device_io.x=io->x;device_io.y=io->y;device_io.out_x=io->out_x;device_io.out_y=io->out_y;device_io.status=io->status;device_io.has_input_validity=io->input_validity!=nullptr;device_io.has_output_validity=io->output_validity!=nullptr;if(io->input_validity)device_io.input_validity=*io->input_validity;if(io->output_validity)device_io.output_validity=*io->output_validity;
  cudaStream_t runtime_stream=reinterpret_cast<cudaStream_t>(stream_value);unsigned threads=256,blocks=0;r=cudaSuccess;if(io->x.count)blocks=unsigned((io->x.count-1)/threads+1);
  if(plan->method==CUGEO_PROJ_CUDA_UTM&&plan->variant==CUGEO_PROJ_CUDA_VARIANT_UTM_GENERAL_TMERC)r=cugeo_proj_launch_tmerc_general(device_io,plan,runtime_stream,derived);
  else if(plan->method==CUGEO_PROJ_CUDA_UTM){unsigned zone=unsigned(plan->parameters[CUGEO_PROJ_CUDA_SLOT_UTM_FIXED_ZONE]);bool south=plan->parameters[CUGEO_PROJ_CUDA_SLOT_UTM_FIXED_SOUTH]!=0.0;unsigned arithmetic=unsigned(plan->parameters[CUGEO_PROJ_CUDA_SLOT_UTM_FIXED_ARITHMETIC_PROFILE]);if(io->x.count){r=cugeo_proj_cuda_launch_ready();if(r!=cudaSuccess)return fail_inherited(message,cap,"pre-existing CUDA runtime error before UTM launch",r);if(grs80_fixed_zone(plan))launch_fixed_zone<device::grs80_ellipsoid>(device_io,io,blocks,threads,runtime_stream,zone,south,arithmetic,plan->direction);else launch_fixed_zone<device::wgs84_ellipsoid>(device_io,io,blocks,threads,runtime_stream,zone,south,arithmetic,plan->direction);}r=cugeo_proj_cuda_launch_result();if(r!=cudaSuccess)return fail_rt(message,cap,"UTM transform kernel launch",r);if(io->output_validity&&io->x.count){size_t end_bit=io->output_validity->bit_offset+io->x.count;size_t last=end_bit/8+(end_bit%8!=0);size_t bytes=last-io->output_validity->bit_offset/8;size_t validity_blocks=bytes/threads+(bytes%threads!=0);if(validity_blocks>INT_MAX){if(message&&cap)snprintf(message,cap,"validity count exceeds CUDA grid coverage");return 1;}r=cugeo_proj_cuda_launch_ready();if(r!=cudaSuccess)return fail_inherited(message,cap,"pre-existing CUDA runtime error before validity launch",r);cugeo_proj_validity_kernel<<<unsigned(validity_blocks),threads,0,runtime_stream>>>(device_io);r=cugeo_proj_cuda_launch_result();if(r!=cudaSuccess)return fail_rt(message,cap,"validity kernel launch",r);}}
  else if(plan->method>=CUGEO_PROJ_CUDA_WEB_MERCATOR&&plan->method<=CUGEO_PROJ_CUDA_EQUIDISTANT_CYLINDRICAL)r=cugeo_proj_launch_cylindrical(device_io,plan,runtime_stream);
  else if(plan->method==CUGEO_PROJ_CUDA_LAMBERT_CONFORMAL_CONIC||plan->method==CUGEO_PROJ_CUDA_POLAR_STEREOGRAPHIC)r=cugeo_proj_launch_conformal(device_io,plan,runtime_stream);
  else if(plan->method>=CUGEO_PROJ_CUDA_ALBERS_EQUAL_AREA&&plan->method<=CUGEO_PROJ_CUDA_LAMBERT_AZIMUTHAL_EQUAL_AREA)r=cugeo_proj_launch_equal_area(device_io,plan,runtime_stream);
  else if(plan->method>=CUGEO_PROJ_CUDA_ORTHOGRAPHIC&&plan->method<=CUGEO_PROJ_CUDA_AZIMUTHAL_EQUIDISTANT)r=cugeo_proj_launch_azimuthal(device_io,plan,runtime_stream);
  else if(plan->method==CUGEO_PROJ_CUDA_SINUSOIDAL||plan->method==CUGEO_PROJ_CUDA_ROBINSON)r=cugeo_proj_launch_sinu_robin(device_io,plan,runtime_stream);
  else if((plan->method>=CUGEO_PROJ_CUDA_EQUAL_EARTH&&plan->method<=CUGEO_PROJ_CUDA_ECKERT_VI)||plan->method==CUGEO_PROJ_CUDA_NATURAL_EARTH)r=cugeo_proj_launch_world(device_io,plan,runtime_stream);
  else if(plan->method>=CUGEO_PROJ_CUDA_OBLIQUE_MERCATOR&&plan->method<=CUGEO_PROJ_CUDA_GEOSTATIONARY)r=cugeo_proj_launch_specialized(device_io,plan,runtime_stream);
  else if(plan->method==CUGEO_PROJ_CUDA_OBLIQUE_STEREOGRAPHIC||plan->method==CUGEO_PROJ_CUDA_WINKEL_TRIPEL)r=cugeo_proj_launch_repair(device_io,plan,runtime_stream);
  else r=cudaErrorInvalidValue;
  if(r!=cudaSuccess)return fail_rt(message,cap,"projection transform kernel launch",r);
  // Fixed-zone WGS84 UTM has no implementation bound, so only a cause request finalizes it.
  const bool bounded=!(plan->method==CUGEO_PROJ_CUDA_UTM&&plan->variant==CUGEO_PROJ_CUDA_VARIANT_UTM_FIXED_ZONE&&!grs80_fixed_zone(plan));
  if(finalize&&(io->failure_causes||bounded)){int c=launch_finalize_statuses(io->status.data+io->status.offset_bytes,io->status.stride_bytes,io->failure_causes?io->failure_causes->data+io->failure_causes->offset_bytes:nullptr,io->failure_causes?io->failure_causes->stride_bytes:0,io->x.count,runtime_stream,message,cap);if(c)return c;}
  if(captured||!event)return 0;r=cudaEventRecord(static_cast<cudaEvent_t>(event),runtime_stream);if(r!=cudaSuccess)cugeo_proj_cuda_consume_owned_runtime_error(r);return r==cudaSuccess?0:fail_rt(message,cap,"cudaEventRecord",r);
}

extern "C" int cugeo_proj_cuda_enqueue(const cugeo_proj_transform_io* io,const cugeo_proj_cuda_plan* plan,uintptr_t expected,uintptr_t stream_value,void* event,int* captured,int finalize,int derived,char* message,size_t cap){
  int v=cugeo_proj_cuda_validate_enqueue(io,plan,expected,stream_value,captured,message,cap);if(v)return v;return cugeo_proj_cuda_launch(io,plan,stream_value,event,*captured,finalize,derived,message,cap);
}

__global__ void cugeo_proj_merge_status_kernel(const uint8_t* first,size_t first_stride,uint8_t* final_status,size_t final_stride,size_t count){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count&&first[i*first_stride]!=CUGEO_PROJ_ROW_OK)final_status[i*final_stride]=first[i*first_stride];}
extern "C" int cugeo_proj_cuda_merge_statuses(const uint8_t* first,size_t first_stride,uint8_t* final_status,size_t final_stride,size_t count,uintptr_t expected,uintptr_t stream_value,char* message,size_t cap){
  int v=stream_context_matches(expected,stream_value,message,cap);if(v)return v;CUcontext expected_ctx=reinterpret_cast<CUcontext>(expected);CUstream stream=reinterpret_cast<CUstream>(stream_value);if(!count)return 0;constexpr unsigned threads=256;size_t block_count=(count-1)/threads+1;if(block_count>INT_MAX){if(message&&cap)snprintf(message,cap,"row count exceeds CUDA grid coverage");return 1;}if(pointer_context(const_cast<uint8_t*>(first),expected_ctx,message,cap)||pointer_context(final_status,expected_ctx,message,cap))return 1;cudaError_t r=cugeo_proj_cuda_launch_ready();if(r!=cudaSuccess)return fail_inherited(message,cap,"pre-existing CUDA runtime error before status merge",r);cugeo_proj_merge_status_kernel<<<unsigned(block_count),threads,0,reinterpret_cast<cudaStream_t>(stream)>>>(first,first_stride,final_status,final_stride,count);r=cugeo_proj_cuda_launch_result();return r==cudaSuccess?0:fail_rt(message,cap,"composition status merge kernel launch",r);
}

// Makes the final statuses public and, when causes is not null, writes the causes.
extern "C" int cugeo_proj_cuda_finalize_statuses(uint8_t* status,size_t status_stride,uint8_t* causes,size_t causes_stride,size_t count,uintptr_t expected,uintptr_t stream_value,char* message,size_t cap){
  int v=stream_context_matches(expected,stream_value,message,cap);if(v)return v;CUcontext expected_ctx=reinterpret_cast<CUcontext>(expected);CUstream stream=reinterpret_cast<CUstream>(stream_value);if(!count)return 0;if(pointer_context(status,expected_ctx,message,cap)||(causes&&pointer_context(causes,expected_ctx,message,cap)))return 1;
  return launch_finalize_statuses(status,status_stride,causes,causes_stride,count,reinterpret_cast<cudaStream_t>(stream_value),message,cap);
}

extern "C" int cugeo_proj_convergence_launch(const cugeo_proj_convergence_io*,unsigned,unsigned,unsigned,uintptr_t,uintptr_t,char*,size_t);

// Runs every launch shape of `plan` once on scratch from `resource`: on the
// resource's stream, or on a private stream for the built-in allocator.
namespace {
  constexpr size_t maximum_count=33;constexpr size_t strided_stride=16;constexpr size_t region=(maximum_count-1)*strided_stride+sizeof(double);constexpr size_t bitmap_offset=(4*region+2*maximum_count+CUGEO_PROJ_BITMAP_WORD_BYTES-1)/CUGEO_PROJ_BITMAP_WORD_BYTES*CUGEO_PROJ_BITMAP_WORD_BYTES;constexpr size_t bitmap_bytes=((maximum_count+7)/8+CUGEO_PROJ_BITMAP_WORD_BYTES-1)/CUGEO_PROJ_BITMAP_WORD_BYTES*CUGEO_PROJ_BITMAP_WORD_BYTES;constexpr size_t total=bitmap_offset+2*bitmap_bytes;
}
extern "C" size_t cugeo_proj_cuda_preload_bytes(){
  return total;
}

extern "C" int cugeo_proj_cuda_preload(const cugeo_proj_cuda_plan* plan,uintptr_t expected,const cugeo_proj_device_resource* resource,char* message,size_t cap){
  int validation=cugeo_proj_cuda_validate_context(expected,message,cap);if(validation)return validation;
  validation=cugeo_proj_cuda_validate_plan(plan,message,cap);if(validation)return validation;
  validation=cugeo_proj_device_resource_admit(resource,expected,message,cap);if(validation)return validation;
  void* allocation=nullptr;int allocated=cugeo_proj_device_allocate(resource,cugeo_proj_cuda_preload_bytes(),&allocation,message,cap);if(allocated)return allocated;uint8_t* storage=static_cast<uint8_t*>(allocation);
  const bool private_stream=resource==nullptr;cudaStream_t stream=reinterpret_cast<cudaStream_t>(cugeo_proj_device_resource_stream(resource));cudaError_t result=cudaSuccess;
  if(private_stream){result=cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking);if(result!=cudaSuccess){cugeo_proj_cuda_consume_owned_runtime_error(result);cugeo_proj_device_deallocate(resource,storage,total);return fail_rt(message,cap,"kernel preload stream creation",result);}}
  auto release_storage=[&]{if(private_stream)cudaStreamDestroy(stream);cugeo_proj_device_deallocate(resource,storage,total);};
  result=cudaMemsetAsync(storage,0,total,stream);if(result!=cudaSuccess){cugeo_proj_cuda_consume_owned_runtime_error(result);release_storage();return fail_rt(message,cap,"kernel preload initialization",result);}
  auto run=[&](size_t count,size_t stride,bool validity,int derived=0){
    cugeo_proj_buffer x{sizeof(cugeo_proj_buffer),0,storage,total,0,stride,count};cugeo_proj_buffer y=x;y.offset_bytes=region;cugeo_proj_buffer out_x=x;out_x.offset_bytes=2*region;cugeo_proj_buffer out_y=x;out_y.offset_bytes=3*region;
    cugeo_proj_status_buffer status{sizeof(cugeo_proj_status_buffer),0,storage,total,4*region,1,count};cugeo_proj_status_buffer causes=status;causes.offset_bytes=4*region+maximum_count;
    cugeo_proj_bitmap input{sizeof(cugeo_proj_bitmap),0,storage+bitmap_offset,bitmap_bytes,0,count};cugeo_proj_bitmap output=input;output.data=input.data+bitmap_bytes;
    cugeo_proj_transform_io io{sizeof(cugeo_proj_transform_io),0,x,y,out_x,out_y,validity?&input:nullptr,validity?&output:nullptr,status,validity?&causes:nullptr};int captured=0;return cugeo_proj_cuda_enqueue(&io,plan,expected,reinterpret_cast<uintptr_t>(stream),nullptr,&captured,1,derived,message,cap);
  };
  int code=run(1,sizeof(double),false);if(code==0)code=run(maximum_count,sizeof(double),false);if(code==0)code=run(maximum_count,strided_stride,true);if(code==0)code=cugeo_proj_cuda_merge_statuses(storage+4*region,1,storage+4*region,1,maximum_count,expected,reinterpret_cast<uintptr_t>(stream),message,cap);
  if(code==0 && plan->direction==1 && plan->method==CUGEO_PROJ_CUDA_UTM && plan->variant==CUGEO_PROJ_CUDA_VARIANT_UTM_GENERAL_TMERC) {
    code=run(1,sizeof(double),false,1);if(code==0)code=run(maximum_count,sizeof(double),false,1);if(code==0)code=run(maximum_count,strided_stride,true,1);
  }
  if(code==0 && plan->method==CUGEO_PROJ_CUDA_UTM && plan->variant==CUGEO_PROJ_CUDA_VARIANT_UTM_FIXED_ZONE && !grs80_fixed_zone(plan)) {
    cugeo_proj_buffer longitude{sizeof(cugeo_proj_buffer),0,storage,total,0,sizeof(double),1};
    cugeo_proj_buffer latitude=longitude;latitude.offset_bytes=region;
    cugeo_proj_buffer convergence=longitude;convergence.offset_bytes=2*region;
    cugeo_proj_status_buffer status{sizeof(cugeo_proj_status_buffer),0,storage,total,4*region,1,1};
    cugeo_proj_convergence_io io{sizeof(cugeo_proj_convergence_io),0,longitude,latitude,convergence,status};
    code=cugeo_proj_convergence_launch(&io,unsigned(plan->parameters[CUGEO_PROJ_CUDA_SLOT_UTM_FIXED_ZONE]),unsigned(plan->parameters[CUGEO_PROJ_CUDA_SLOT_UTM_FIXED_SOUTH]),unsigned(plan->parameters[CUGEO_PROJ_CUDA_SLOT_UTM_FIXED_ARITHMETIC_PROFILE]),expected,reinterpret_cast<uintptr_t>(stream),message,cap);
  }
  cudaError_t synchronized=cudaStreamSynchronize(stream);if(synchronized!=cudaSuccess)cugeo_proj_cuda_consume_owned_runtime_error(synchronized);release_storage();if(code)return code;return synchronized==cudaSuccess?0:fail_rt(message,cap,"kernel preload synchronization",synchronized);
}

namespace {
__global__ void convergence_kernel(cugeo_proj_convergence_io io,unsigned zone,bool south,unsigned arithmetic) {
  using namespace cugeo::proj::experimental::device_v1::detail;
  const wgs84_zone_parameters p{zone,south,arithmetic};
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<io.longitude.count;i+=size_t(gridDim.x)*blockDim.x) {
    const double lon=cugeo_proj_load64(io.longitude,i),lat=cugeo_proj_load64(io.latitude,i);
    double gamma=NAN; uint8_t status=CUGEO_PROJ_ROW_OK;
    if(!isfinite(lon)||!isfinite(lat))status=CUGEO_PROJ_ROW_INVALID_INPUT;
    else if(lon < -180 || lon>180 || lat < -80 || lat>84)status=CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
    else {
      constexpr double h=1e-5;
      const double lambda=normalize_radians(__dsub_rn(__ddiv_rn(multiply(lon,pi),180.0),meridian_radians(zone)));
      const double phi=__ddiv_rn(multiply(lat,pi),180.0);
      const double east=__dadd_rn(lambda,h),north=__dadd_rn(phi,h);
      const double south=__dsub_rn(north,2*h),west=__dsub_rn(east,2*h);
      double xne,yne,xse,yse,xsw,ysw,xnw,ynw;
      const auto ne=forward_coordinates<true,true>(north,east,p,&xne,&yne);
      const auto se=forward_coordinates<true,true>(south,east,p,&xse,&yse);
      const auto sw=forward_coordinates<true,true>(south,west,p,&xsw,&ysw);
      const auto nw=forward_coordinates<true,true>(__dadd_rn(south,2*h),west,p,&xnw,&ynw);
      if(ne||se||sw||nw)status=CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
      else {
        const double xp=__dadd_rn(__dsub_rn(__dsub_rn(xne,xse),xsw),xnw)/(4*h);
        const double yp=__dadd_rn(__dsub_rn(__dsub_rn(yne,yse),ysw),ynw)/(4*h);
        const double xl=__dsub_rn(__dsub_rn(__dadd_rn(xne,xse),xsw),xnw)/(4*h);
        const double yl=__dsub_rn(__dsub_rn(__dadd_rn(yne,yse),ysw),ynw)/(4*h);
        constexpr double f=1/298.257223563,es=f*(2-f);
        double sine,cosine;precise_sincos(phi,&sine,&cosine);
        const double t=1-multiply(es,multiply(sine,sine));
        const double meridional=hypot(xp,yp)*t*sqrt(t)/(1-es);
        const double parallel=hypot(xl,yl)/cosine*sqrt(t);
        const double area=__dsub_rn(multiply(yp,xl),multiply(xp,yl))*(t*t/(1-es))/cosine;
        const double theta=area/(meridional*parallel);
        const double sum=__dadd_rn(multiply(meridional,meridional),multiply(parallel,parallel));
        const double a=sqrt(__dadd_rn(sum,2*area)),b=sqrt(fmax(__dsub_rn(sum,2*area),0.0));
        const double minor=0.5*(a-b),major=0.5*(a+b);
        const double omega=(major-minor)/(major+minor);
        if(fabs(theta)>1.00000000000001 || fabs(omega)>1.00000000000001)status=CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
        else gamma=-atan2(xp,yp)*(180/pi);
      }
      if(!isfinite(gamma)&&status==CUGEO_PROJ_ROW_OK)status=CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
    }
    cugeo_proj_store64(io.convergence,i,gamma);cugeo_proj_status_at(io.status,i,status);
  }
}
}
extern "C" int cugeo_proj_convergence_launch(const cugeo_proj_convergence_io *io,unsigned zone,unsigned south,unsigned arithmetic,uintptr_t context,uintptr_t stream,char* message,size_t cap) {
  int validation=stream_context_matches(context,stream,message,cap);if(validation)return validation;
  if(!io->longitude.count)return 0;
  for(void *pointer:{io->longitude.data,io->latitude.data,io->convergence.data,static_cast<void *>(io->status.data)}) {
    if(pointer_context(pointer,reinterpret_cast<CUcontext>(context),message,cap))return 1;
  }
  const size_t blocks=(io->longitude.count-1)/256+1;
  auto ready=cugeo_proj_cuda_launch_ready();if(ready!=cudaSuccess)return fail_inherited(message,cap,"pre-existing CUDA runtime error before convergence launch",ready);
  convergence_kernel<<<unsigned(blocks<65535?blocks:65535),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(*io,zone,south!=0,arithmetic);
  const auto result=cugeo_proj_cuda_launch_result();
  return result==cudaSuccess?0:fail_rt(message,cap,"convergence kernel launch",result);
}

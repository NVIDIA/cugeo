// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/proj/arrow.h"
#include "common/launch_safety.cuh"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstring>
#include <new>

struct cugeo_proj_arrow_binding {
  ArrowSchema input_schema,output_schema,status_schema;
  ArrowDeviceArray input,output,status;
  cugeo_proj_transform_io io;
  cugeo_proj_bitmap input_validity,output_validity;
};

namespace {
cugeo_proj_error_code fail(cugeo_proj_error* out,cugeo_proj_error_code code,const char* message){if(out){out->code=code;std::snprintf(out->message,sizeof(out->message),"%s",message);}return code;}
bool format(const ArrowSchema* s,const char* expected){return s&&s->format&&std::strcmp(s->format,expected)==0&&s->release;}
bool coordinates(const ArrowSchema* s,const ArrowDeviceArray* a){return format(s,"+s")&&s->n_children==2&&s->children&&format(s->children[0],"g")&&format(s->children[1],"g")&&a&&a->array.release&&a->device_type==ARROW_DEVICE_CUDA&&a->array.length>=0&&a->array.offset>=0&&a->array.n_buffers==1&&a->array.buffers&&a->array.n_children==2&&a->array.children&&a->array.children[0]&&a->array.children[1]&&a->array.children[0]->n_buffers==2&&a->array.children[1]->n_buffers==2&&a->array.children[0]->buffers&&a->array.children[1]->buffers&&a->array.children[0]->buffers[1]&&a->array.children[1]->buffers[1]&&a->array.children[0]->null_count==0&&a->array.children[1]->null_count==0;}
bool same_device(const ArrowDeviceArray& a,const ArrowDeviceArray& b){return a.device_type==b.device_type&&a.device_id==b.device_id;}
bool arrow_reserved(const ArrowDeviceArray& a){return a.reserved[0]==0&&a.reserved[1]==0&&a.reserved[2]==0;}
bool range(const void* pointer,size_t byte_offset,size_t count,size_t element,cugeo_proj_buffer* out){CUdeviceptr base=0;size_t size=0;if(cuMemGetAddressRange(&base,&size,reinterpret_cast<CUdeviceptr>(pointer))!=CUDA_SUCCESS)return false;size_t inner=reinterpret_cast<uintptr_t>(pointer)-static_cast<uintptr_t>(base);if(byte_offset>SIZE_MAX-inner)return false;*out=cugeo_proj_buffer{sizeof(*out),0,reinterpret_cast<void*>(base),size,inner+byte_offset,element,count};return true;}
bool bitmap_range(const void* pointer,size_t bit_offset,size_t count,cugeo_proj_bitmap* out){CUdeviceptr base=0;size_t size=0;if(cuMemGetAddressRange(&base,&size,reinterpret_cast<CUdeviceptr>(pointer))!=CUDA_SUCCESS)return false;size_t inner=reinterpret_cast<uintptr_t>(pointer)-static_cast<uintptr_t>(base);*out=cugeo_proj_bitmap{sizeof(*out),0,reinterpret_cast<uint8_t*>(base),size,inner*8+bit_offset,count};return true;}
bool status_range(const void* pointer,size_t offset,size_t count,cugeo_proj_status_buffer* out){CUdeviceptr base=0;size_t size=0;if(cuMemGetAddressRange(&base,&size,reinterpret_cast<CUdeviceptr>(pointer))!=CUDA_SUCCESS)return false;size_t inner=reinterpret_cast<uintptr_t>(pointer)-static_cast<uintptr_t>(base);*out=cugeo_proj_status_buffer{sizeof(*out),0,reinterpret_cast<uint8_t*>(base),size,inner+offset,1,count};return true;}
void release_schema(ArrowSchema& s){if(s.release)s.release(&s);s.release=nullptr;}
void release_array(ArrowDeviceArray& a){if(a.array.release)a.array.release(&a.array);a.array.release=nullptr;}
void wait_event(ArrowDeviceArray& a,cudaStream_t stream,cugeo_proj_error* out,cugeo_proj_error_code* result){if(!a.sync_event||*result!=CUGEO_PROJ_SUCCESS)return;cudaEvent_t event=*static_cast<cudaEvent_t*>(a.sync_event);cudaError_t e=cudaStreamWaitEvent(stream,event,0);if(e!=cudaSuccess){cugeo_proj_cuda_consume_owned_runtime_error(e);*result=fail(out,CUGEO_PROJ_CUDA_ERROR,cudaGetErrorString(e));}}
}

extern "C" cugeo_proj_error_code cugeo_proj_arrow_binding_create_impl(ArrowSchema* si,ArrowDeviceArray* ai,ArrowSchema* so,ArrowDeviceArray* ao,ArrowSchema* ss,ArrowDeviceArray* as,cugeo_proj_arrow_binding** out,cugeo_proj_error* err){
  if(out)*out=nullptr;if(!out||!si||!ai||!so||!ao||!ss||!as)return fail(err,CUGEO_PROJ_INVALID_ARGUMENT,"Arrow binding argument is NULL");
  if(!coordinates(si,ai)||!coordinates(so,ao)||!format(ss,"C")||!as->array.release||as->device_type!=ARROW_DEVICE_CUDA||as->array.n_buffers!=2||!as->array.buffers||!as->array.buffers[1])return fail(err,CUGEO_PROJ_UNSUPPORTED,"expected CUDA +s<f64,f64> input/output and uint8 status arrays");
  if(!arrow_reserved(*ai)||!arrow_reserved(*ao)||!arrow_reserved(*as))return fail(err,CUGEO_PROJ_INVALID_ARGUMENT,"ArrowDeviceArray reserved fields must be zero");
  if(!same_device(*ai,*ao)||!same_device(*ai,*as)||ai->array.length!=ao->array.length||ai->array.length!=as->array.length)return fail(err,CUGEO_PROJ_INVALID_ARGUMENT,"Arrow device identities and lengths must match");
  auto* b=new(std::nothrow)cugeo_proj_arrow_binding{};if(!b)return fail(err,CUGEO_PROJ_INTERNAL_ERROR,"Arrow binding allocation failed");b->input_schema=*si;b->output_schema=*so;b->status_schema=*ss;b->input=*ai;b->output=*ao;b->status=*as;size_t n=static_cast<size_t>(ai->array.length);b->io.abi_size=sizeof(b->io);
  auto child_buffer=[](ArrowDeviceArray& parent,int child,size_t n,cugeo_proj_buffer* out){ArrowArray* a=parent.array.children[child];return range(a->buffers[1],static_cast<size_t>(a->offset+parent.array.offset)*8,n,8,out);};
  bool ok=child_buffer(b->input,0,n,&b->io.x)&&child_buffer(b->input,1,n,&b->io.y)&&child_buffer(b->output,0,n,&b->io.out_x)&&child_buffer(b->output,1,n,&b->io.out_y)&&status_range(b->status.array.buffers[1],static_cast<size_t>(b->status.array.offset),n,&b->io.status);
  if(ok&&b->input.array.buffers[0]){ok=bitmap_range(b->input.array.buffers[0],static_cast<size_t>(b->input.array.offset),n,&b->input_validity);b->io.input_validity=&b->input_validity;}
  if(ok&&b->output.array.buffers[0]){ok=bitmap_range(b->output.array.buffers[0],static_cast<size_t>(b->output.array.offset),n,&b->output_validity);b->io.output_validity=&b->output_validity;}
  if(!ok){delete b;return fail(err,CUGEO_PROJ_BUFFER_ERROR,"could not determine a CUDA allocation range for an Arrow buffer");}
  si->release=nullptr;so->release=nullptr;ss->release=nullptr;ai->array.release=nullptr;ao->array.release=nullptr;as->array.release=nullptr;*out=b;return CUGEO_PROJ_SUCCESS;
}
extern "C" cugeo_proj_error_code cugeo_proj_arrow_enqueue_impl(cugeo_proj_arrow_binding* b,const cugeo_proj_prepared* p,cugeo_proj_workspace* w,uintptr_t stream,cugeo_proj_execution** out,cugeo_proj_error* err){if(!b)return fail(err,CUGEO_PROJ_INVALID_ARGUMENT,"Arrow binding is NULL");cugeo_proj_error_code result=CUGEO_PROJ_SUCCESS;auto s=reinterpret_cast<cudaStream_t>(stream);wait_event(b->input,s,err,&result);wait_event(b->output,s,err,&result);wait_event(b->status,s,err,&result);if(result!=CUGEO_PROJ_SUCCESS)return result;return cugeo_proj_enqueue(p,w,&b->io,stream,out,err);}
extern "C" void cugeo_proj_arrow_binding_release_impl(cugeo_proj_arrow_binding* b){if(!b)return;release_array(b->input);release_array(b->output);release_array(b->status);release_schema(b->input_schema);release_schema(b->output_schema);release_schema(b->status_schema);delete b;}

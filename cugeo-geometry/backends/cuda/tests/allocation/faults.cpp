// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package-only tracer: forwards every call unchanged unless one explicitly
// armed reserve/create/map/access failure is requested by the contract fixture.
#include <cuda.h>
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
namespace {
constexpr unsigned max_records=16384;
struct Record {unsigned api;uint64_t bytes,address,handle;int status;bool injected;};
Record records[max_records]; std::atomic<unsigned> used{0};
std::atomic<int> fault{-1}, code{CUDA_ERROR_INVALID_VALUE};
std::atomic<uint64_t> minimum_bytes{0};
std::atomic<unsigned> injected_count{0};
std::atomic<bool> persistent{false};
void append(unsigned api,uint64_t bytes,uint64_t address,uint64_t handle,CUresult status,bool injected) {
    if(injected)++injected_count;
    const unsigned i=used.fetch_add(1); if(i<max_records) records[i]={api,bytes,address,handle,int(status),injected};
}
bool inject(unsigned api,uint64_t bytes) {
    if(bytes<minimum_bytes.load())return false;
    if(persistent.load())return fault.load()==int(api);
    int expected=int(api);return fault.compare_exchange_strong(expected,-1);
}
}
extern "C" void live_page_fault(int api,int result) {fault=-1;persistent=false;minimum_bytes=0;code=result;fault=api;}
// Fails every `api` call whose byte extent is at least `bytes` until rearmed
// (api -1 disarms), so a fixture can model real exhaustion of large
// allocations inside a provider call, including the provider's own retry.
extern "C" void live_page_fault_min_bytes(int api,int result,uint64_t bytes) {fault=-1;persistent=true;minimum_bytes=bytes;code=result;fault=api;}
extern "C" unsigned live_page_injected() {return injected_count.load();}
extern "C" uint64_t live_page_calls(unsigned api) {
    uint64_t count=0;for(unsigned i=0;i<used.load()&&i<max_records;++i)
        count+=records[i].api==api && records[i].status==CUDA_SUCCESS;
    return count;
}
extern "C" int live_page_trace(const char* path) {
    FILE* f=std::fopen(path,"w"); if(!f)return 1;
    const unsigned n=used.load(); std::fprintf(f,"{\"dropped\":%u,\"records\":[",n>max_records?n-max_records:0);
    for(unsigned i=0;i<n&&i<max_records;++i) {auto&r=records[i];std::fprintf(f,
      "%s{\"api\":%u,\"bytes\":%llu,\"address\":%llu,\"handle\":%llu,\"status\":%d,\"injected\":%s}",
      i?",":"",r.api,(unsigned long long)r.bytes,(unsigned long long)r.address,
      (unsigned long long)r.handle,r.status,r.injected?"true":"false");}
    std::fprintf(f,"]}\n");return std::fclose(f);
}
#define FN(id,name,params,args,bytes,address,handle) \
extern "C" CUresult name params {using F=CUresult(*)params;static F real=cugeo::geometry::cuda::test_support::driver_symbol<F>(#name); \
    const bool injected=inject(id,uint64_t(bytes)); const CUresult status=injected?CUresult(code.load()):real args; \
    append(id,bytes,address,handle,status,injected);return status;}
FN(0,cuMemAddressReserve,(CUdeviceptr*p,size_t bytes,size_t alignment,CUdeviceptr address,unsigned long long flags),(p,bytes,alignment,address,flags),bytes,status==CUDA_SUCCESS?*p:0,0)
FN(1,cuMemCreate,(CUmemGenericAllocationHandle*h,size_t bytes,const CUmemAllocationProp*p,unsigned long long flags),(h,bytes,p,flags),bytes,0,status==CUDA_SUCCESS?*h:0)
FN(2,cuMemMap,(CUdeviceptr address,size_t bytes,size_t offset,CUmemGenericAllocationHandle h,unsigned long long flags),(address,bytes,offset,h,flags),bytes,address,h)
FN(3,cuMemSetAccess,(CUdeviceptr address,size_t bytes,const CUmemAccessDesc*p,size_t count),(address,bytes,p,count),bytes,address,0)
FN(4,cuMemUnmap,(CUdeviceptr address,size_t bytes),(address,bytes),bytes,address,0)
FN(5,cuMemRelease,(CUmemGenericAllocationHandle h),(h),0,0,h)
FN(6,cuMemAddressFree,(CUdeviceptr address,size_t bytes),(address,bytes),bytes,address,0)

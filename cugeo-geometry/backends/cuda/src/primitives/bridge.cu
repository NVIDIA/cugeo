// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bridge.h"
#include "call_site.h"
#include "cccl_policy.cuh"
#include "context_probe.cuh"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cub/version.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_for.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cuda/std/limits>
#include <climits>
#include <cstddef>

#ifdef CUB_DETAIL_DEBUG_ENABLE_SYNC
#error "The asynchronous primitive bridge forbids CUB debug synchronization"
#endif
static_assert(sizeof(size_t)==8 && sizeof(cugeo_geometry_cuda_checked_sum)==16,"private primitive ABI requires 64-bit host");
namespace {
constexpr uint64_t limit=cuda::std::numeric_limits<int64_t>::max();
// Reserve headroom for key/value double buffers, auxiliary arrays and alignment.
// CUB DeviceScan's signed tile count must not exceed INT_MAX. The conservative
// 512-items-per-tile floor bounds it independently of architecture tuning.
// DeviceSelect::If partitions internally, so it uses wide_count_limit.
using cugeo_geometry_cuda::cccl::scan_num_tiles_limit;
using cugeo_geometry_cuda::cccl::wide_count_limit;
struct CheckedInput {
    __host__ __device__ cugeo_geometry_cuda_checked_sum operator()(uint64_t x) const {
        return {x>limit ? limit : x,uint64_t(x>limit)};
    }
};
struct CheckedAdd {
    __host__ __device__ cugeo_geometry_cuda_checked_sum operator()(cugeo_geometry_cuda_checked_sum a,cugeo_geometry_cuda_checked_sum b) const {
        const bool overflow=a.overflow || b.overflow || b.value>limit-a.value;
        return {overflow ? limit : a.value+b.value,uint64_t(overflow)};
    }
};
struct Sequence {
    uint64_t* output;
    uint64_t first;
    __device__ void operator()(int64_t i) const { output[i]=first+uint64_t(i); }
};
struct Nonzero {
    const uint64_t* values;
    __device__ bool operator()(uint64_t i) const { return values[i]!=0; }
};
int shape(const cugeo_geometry_cuda_primitive_context* c,const cugeo_geometry_cuda_primitive_request* r) {
    if (!c || !r || c->struct_size!=sizeof(*c) || c->abi_version!=CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI ||
        c->reserved || r->struct_size!=sizeof(*r)) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    if (c->provider!=CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_PROVIDER;
    if (r->operation<CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64 || r->operation>CUGEO_GEOMETRY_CUDA_PRIMITIVE_SEQUENCE_U64 || c->device<0 || !c->context) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    if (r->count>wide_count_limit) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY;
    if (r->operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64 && r->count>scan_num_tiles_limit) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY;
    if (r->operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64 ||
        r->operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64) {
        if (r->begin_bit>=r->end_bit || r->end_bit>64) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    } else if (r->begin_bit || r->end_bit) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    if (r->first && r->operation!=CUGEO_GEOMETRY_CUDA_PRIMITIVE_SEQUENCE_U64) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    int device=-1; CUcontext current=nullptr;
    if (cudaGetDevice(&device)!=cudaSuccess || cuCtxGetCurrent(&current)!=CUDA_SUCCESS) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA;
    if (device!=c->device || current!=c->context) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    if (c->stream) {
        CUcontext owner=nullptr;
        if (cuStreamGetCtx(static_cast<CUstream>(c->stream),&owner)!=CUDA_SUCCESS) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA;
        if (owner!=current) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    }
    return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
}
cudaError_t dispatch(const cugeo_geometry_cuda_primitive_context& c,const cugeo_geometry_cuda_primitive_request& r,void* scratch,size_t& bytes,uint32_t* selected=nullptr,bool execute=false) {
    // CUB's host entry consumes the last error and fails the call when one is
    // pending, so a pending error is consumed here first. A sticky one fails
    // the probe, is returned and stays pending. A context broken by an error
    // drained before this call passes unseen here; only CUDA work that
    // observes the failure reports it.
    if (cudaGetLastError()!=cudaSuccess) {
        const auto sticky=cugeo_geometry_cuda::primitives::sticky_error();
        if (sticky!=cudaSuccess) return sticky;
    }
    auto stream=static_cast<cudaStream_t>(c.stream);
    const auto* in=static_cast<const uint64_t*>(r.input.data);
    auto* out=static_cast<uint64_t*>(r.output.data);
    switch (r.operation) {
    case CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64: {
        cub::DoubleBuffer<uint64_t> keys(static_cast<uint64_t*>(r.input.data),out);
        const auto status=cub::DeviceRadixSort::SortKeys(scratch,bytes,keys,
            int64_t(r.count),int(r.begin_bit),int(r.end_bit),stream);
        if (selected) *selected=keys.selector;
        return status;
    }
    case CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64: {
        cub::DoubleBuffer<uint64_t> keys(static_cast<uint64_t*>(r.input.data),out);
        cub::DoubleBuffer<uint64_t> values(static_cast<uint64_t*>(r.values_input.data),static_cast<uint64_t*>(r.values_output.data));
        const auto status=cub::DeviceRadixSort::SortPairs(scratch,bytes,keys,values,
            int64_t(r.count),int(r.begin_bit),int(r.end_bit),stream);
        if (selected) *selected=keys.selector;
        return keys.selector==values.selector ? status : cudaErrorInvalidValue;
    }
    case CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64:
        // int64_t(r.count) here fixes NumItemsT for this call; both the
        // nullptr-sizing query and the real launch run this identical source
        // line (dispatch() is shared by cugeo_geometry_cuda_primitive_query and
        // cugeo_geometry_cuda_primitive_execute), so OffsetT (cub::detail::choose_offset_t)
        // is guaranteed identical between the sizing call and the real one.
        return cub::DeviceScan::ExclusiveSum(scratch,bytes,in,out,int64_t(r.count),stream);
    case CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64:
        // DeviceSelect::If's num_items parameter is not a template parameter
        // at the CCCL 3.3 floor: it is hardcoded cuda::std::int64_t, and the
        // dispatch internally partitions arbitrarily large inputs into
        // multiple bounded launches, so there is no int32 tile-count hazard
        // here (contrast the scan case above). d_num_selected_out is passed
        // as a uint64_t* (NumSelectedIteratorT is inferred from it), so the
        // selected count is written as a full 64-bit value, not truncated to
        // a 32-bit int.
        return cub::DeviceSelect::If(scratch,bytes,thrust::make_counting_iterator(uint64_t(0)),out,
            static_cast<uint64_t*>(r.values_output.data),int64_t(r.count),Nonzero{in},stream);
    case CUGEO_GEOMETRY_CUDA_PRIMITIVE_REDUCE_CHECKED_U64:
        return cub::DeviceReduce::Reduce(scratch,bytes,thrust::make_transform_iterator(in,CheckedInput{}),
            static_cast<cugeo_geometry_cuda_checked_sum*>(r.output.data),int64_t(r.count),CheckedAdd{},cugeo_geometry_cuda_checked_sum{0,0},stream);
    case CUGEO_GEOMETRY_CUDA_PRIMITIVE_SEQUENCE_U64:
        if (execute) return cub::DeviceFor::Bulk(int64_t(r.count),Sequence{out,r.first},stream);
        bytes=0;
        return cudaSuccess;
    default:
        return cudaErrorInvalidValue;
    }
}
int spans(const cugeo_geometry_cuda_primitive_context& c,const cugeo_geometry_cuda_primitive_request& r,cugeo_geometry_cuda_primitive_span scratch,uint64_t needed) {
    const uint64_t n=r.count*8;
    cugeo_geometry_cuda_primitive_span live[5]={r.input,r.output,r.values_input,r.values_output,scratch};
    uint64_t sizes[5]={n,n,0,0,needed};
    if (r.operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64) sizes[2]=sizes[3]=n;
    if (r.operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64) sizes[3]=8;
    if (r.operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_REDUCE_CHECKED_U64) sizes[1]=sizeof(cugeo_geometry_cuda_checked_sum);
    if (r.operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_SEQUENCE_U64) sizes[0]=0;
    for (unsigned i=0;i<5;++i) {
        if (live[i].bytes<sizes[i]) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY;
        if (!sizes[i]) continue;
        const auto begin=reinterpret_cast<uintptr_t>(live[i].data);
        const auto alignment=i==4 ? 256u : 8u;
        if (!begin || begin%alignment || live[i].bytes>UINTPTR_MAX-begin) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr,live[i].data)!=cudaSuccess) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA;
        if (attr.type!=cudaMemoryTypeDevice || attr.device!=c.device) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
        for (unsigned j=0;j<i;++j) if (sizes[j]) {
            const auto other=reinterpret_cast<uintptr_t>(live[j].data);
            if (r.operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64 && i==1 && j==0 && begin==other && live[i].bytes==live[j].bytes) continue;
            if (begin<other+live[j].bytes && other<begin+live[i].bytes) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
        }
    }
    return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
}
}
extern "C" int cugeo_geometry_cuda_primitive_query(const cugeo_geometry_cuda_primitive_context* c,const cugeo_geometry_cuda_primitive_request* r,cugeo_geometry_cuda_primitive_requirements* out) {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::Primitive);
    if (!out) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    *out={}; const int status=shape(c,r); if (status) return status;
    size_t bytes=0;
    if (dispatch(*c,*r,nullptr,bytes)!=cudaSuccess) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA;
    *out={uint64_t(bytes),256,
        r->operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64 ? scan_num_tiles_limit : wide_count_limit};
    return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
}
extern "C" int cugeo_geometry_cuda_primitive_execute(const cugeo_geometry_cuda_primitive_context* c,const cugeo_geometry_cuda_primitive_request* r,cugeo_geometry_cuda_primitive_span scratch,uint32_t* selected) {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::Primitive);
    cugeo_geometry_cuda_primitive_requirements required{};
    int status=cugeo_geometry_cuda_primitive_query(c,r,&required); if (status) return status;
    if ((r->operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64 ||
         r->operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64) && !selected)
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    status=spans(*c,*r,scratch,required.scratch_bytes); if (status) return status;
    size_t bytes=scratch.bytes;
    const auto result=dispatch(*c,*r,scratch.data,bytes,selected,true);
    return result==cudaSuccess ? CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK : (result==cudaErrorMemoryAllocation ? CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY : CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA);
}

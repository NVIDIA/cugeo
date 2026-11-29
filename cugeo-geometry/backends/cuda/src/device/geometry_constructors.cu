// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry_constructors.h"
#include "../fragments/kernel_residency.cuh"
#include "segments/primitives.cuh"
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/iterator>
#include <cuda_runtime.h>

namespace {
constexpr unsigned kBlock=256;
using Facts=cugeo_geometry_cuda_cpp_constructor_facts;
__device__ uint64_t ordinate(const cugeo_geometry_cuda_cuda_float64_column_desc& c,uint64_t row) {
    return reinterpret_cast<const uint64_t*>(c.values)[c.length==1 ? 0 : row];
}
__device__ bool nan_bits(uint64_t bits) { return (bits&0x7fffffffffffffffull)>0x7ff0000000000000ull; }
__device__ bool valid(const cugeo_geometry_cuda_cuda_float64_column_desc& c,uint64_t row,bool& invalid) {
    const auto i=c.length==1 ? 0 : row;
    if (c.validity_encoding==CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID) return true;
    if (c.validity_encoding==CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8) {
        const auto v=c.validity[i];
        invalid=invalid || v>1;
        return v==1;
    }
    const auto bit=c.validity_bit_offset+i;
    return (c.validity[bit/8]>>(bit%8))&1;
}
// Strict validity and demand; flags a U8 validity or demand byte above 1.
__device__ bool present(const cugeo_geometry_cuda_cuda_geometry_construct_desc& in,uint64_t row,bool& invalid) {
    bool result=true;
    const auto n=in.operation==CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT ? 2 : 4;
    for (int a=0;a<n;++a) result=valid(in.ordinates[a],row,invalid) && result;
    if (in.selected) {
        const auto s=in.selected[row];
        invalid=invalid || s>1;
        result=result && s==1;
    }
    return result;
}
// A NONEMPTY Point whose XY are both NaN, which the producer claims.
__device__ bool claimed(const cugeo_geometry_cuda_cuda_geometry_construct_desc& in,uint64_t row) {
    return in.operation==CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT &&
        nan_bits(ordinate(in.ordinates[0],row)) && nan_bits(ordinate(in.ordinates[1],row));
}
__global__ void __launch_bounds__(kBlock) count_rows(cugeo_geometry_cuda_cuda_geometry_construct_desc in,Facts* out) {
    unsigned long long rows=0,claims=0;bool invalid=false;
    for (auto i=cugeo_geometry_cuda::segments::thread_index();i<in.rows;i+=cugeo_geometry_cuda::segments::thread_count()) {
        const bool p=present(in,i,invalid);
        rows+=p;claims+=p && claimed(in,i);
    }
    using Sum=cub::BlockReduce<unsigned long long,kBlock>;
    __shared__ typename Sum::TempStorage temp;
    const auto block_rows=Sum(temp).Sum(rows);
    __syncthreads();
    const auto block_claims=Sum(temp).Sum(claims);
    const bool block_invalid=__syncthreads_or(invalid);
    if (threadIdx.x) return;
    if (block_rows) atomicAdd(reinterpret_cast<unsigned long long*>(&out->present),block_rows);
    if (block_claims) atomicAdd(reinterpret_cast<unsigned long long*>(&out->nan_points),block_claims);
    if (block_invalid) atomicOr(&out->invalid,1u);
}
__device__ void word(uint8_t* out,uint64_t value,unsigned bytes) {
    for (unsigned j=0;j<bytes;++j) out[j]=uint8_t(value>>(j*8));
}
// Fixed layout: row i owns bytes [i*record, (i+1)*record) and a NULL row's
// slot holds zeros. Packed layout: offsets come from the presence scan and a
// NULL row has no bytes.
__global__ void __launch_bounds__(kBlock) write_rows(cugeo_geometry_cuda_cuda_geometry_construct_desc in,
    cugeo_geometry_cuda_cpp_wkb_view view,uint64_t record,bool packed) {
    auto* offsets=const_cast<int64_t*>(view.offsets);
    for (auto i=cugeo_geometry_cuda::segments::thread_index();i<in.rows;i+=cugeo_geometry_cuda::segments::thread_count()) {
        if (!packed) offsets[i]=int64_t(i*record);
        if (!packed && i+1==in.rows) offsets[in.rows]=int64_t(in.rows*record);
        bool invalid=false;
        const bool p=present(in,i,invalid);
        const bool point=in.operation==CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT;
        const_cast<uint8_t*>(view.states)[i]=p ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_NULL;
        const_cast<uint8_t*>(view.dimensions)[i]=CUGEO_GEOMETRY_CUDA_XY;
        const_cast<uint8_t*>(view.families)[i]=p ? (point ? 1 : 3) : 0;
        auto* out=const_cast<uint8_t*>(view.payload)+(packed ? uint64_t(offsets[i]) : i*record);
        if (!p) {
            if (!packed) for (uint64_t j=0;j<record;++j) out[j]=0;
            continue;
        }
        out[0]=1;word(out+1,point ? 1 : 3,4);
        const auto x1=ordinate(in.ordinates[0],i),y1=ordinate(in.ordinates[1],i);
        if (point) {
            word(out+5,x1,8);word(out+13,y1,8);
        } else {
            const auto x2=ordinate(in.ordinates[2],i),y2=ordinate(in.ordinates[3],i);
            word(out+5,1,4);word(out+9,5,4);
            const uint64_t xy[10]={x1,y1,x1,y2,x2,y2,x2,y1,x1,y1};
            for (unsigned a=0;a<10;++a) word(out+13+8*a,xy[a],8);
        }
    }
}
struct Slot {
    cugeo_geometry_cuda_cuda_geometry_construct_desc in;
    uint64_t record;
    __device__ uint64_t operator()(uint64_t row) const {
        bool invalid=false;
        return row<in.rows && present(in,row,invalid) ? record : 0;
    }
};
struct Header {
    uint64_t record;
    const int64_t* offsets;
    __device__ uint64_t operator()(uint64_t row) const { return offsets ? uint64_t(offsets[row]) : row*record; }
};
struct Claimed {
    cugeo_geometry_cuda_cuda_geometry_construct_desc in;
    __device__ bool operator()(uint64_t row) const {
        bool invalid=false;
        return present(in,row,invalid) && claimed(in,row);
    }
};
template<auto Kernel,class... Args>
int launch(uint64_t items,cudaStream_t stream,Args... args) {
    constexpr decltype(Kernel) variants[]={Kernel};
    static cugeo_geometry_cuda::fragments::KernelResidency<decltype(Kernel),1> residency(variants,kBlock);
    typename decltype(residency)::Launch shape;
    if (const auto error=residency.launch(shape)) return error;
    shape.kernel<<<residency.grid(shape,items),kBlock,0,stream>>>(args...);
    return cudaGetLastError();
}
}
extern "C" int cugeo_geometry_cuda_cpp_constructor_count(cugeo_geometry_cuda_cuda_geometry_construct_desc in,Facts* out,void* stream) {
    const auto s=static_cast<cudaStream_t>(stream);
    if (const auto e=cudaMemsetAsync(out,0,sizeof(*out),s)) return e;
    return launch<count_rows>(in.rows,s,in,out);
}
extern "C" int cugeo_geometry_cuda_cpp_constructor_offsets(cugeo_geometry_cuda_cuda_geometry_construct_desc in,uint64_t record,
    int64_t* offsets,void* scratch,uint64_t* bytes,void* stream) {
    size_t n=*bytes;
    const auto sizes=cuda::transform_iterator(cuda::counting_iterator<uint64_t>(0),Slot{in,record});
    const auto e=cub::DeviceScan::ExclusiveSum(scratch,n,sizes,reinterpret_cast<uint64_t*>(offsets),
        int64_t(in.rows+1),static_cast<cudaStream_t>(stream));
    *bytes=n;return e;
}
extern "C" int cugeo_geometry_cuda_cpp_constructor_write(cugeo_geometry_cuda_cuda_geometry_construct_desc in,
    cugeo_geometry_cuda_cpp_wkb_view view,uint64_t record,int packed,void* stream) {
    if (!in.rows) return cudaMemsetAsync(const_cast<int64_t*>(view.offsets),0,8,static_cast<cudaStream_t>(stream));
    return launch<write_rows>(in.rows,static_cast<cudaStream_t>(stream),in,view,record,packed!=0);
}
extern "C" int cugeo_geometry_cuda_cpp_constructor_claims(cugeo_geometry_cuda_cuda_geometry_construct_desc in,uint64_t record,
    const int64_t* offsets,uint64_t* claims,uint64_t* selected,void* scratch,uint64_t* bytes,void* stream) {
    size_t n=*bytes;
    const auto headers=cuda::transform_output_iterator(claims,Header{record,offsets});
    const auto e=cub::DeviceSelect::If(scratch,n,cuda::counting_iterator<uint64_t>(0),headers,selected,
        int64_t(in.rows),Claimed{in},static_cast<cudaStream_t>(stream));
    *bytes=n;return e;
}

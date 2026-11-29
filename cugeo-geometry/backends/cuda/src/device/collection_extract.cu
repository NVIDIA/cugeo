// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "collection_extract.h"

#include "../fragments/kernel_residency.cuh"
#include "../io/wkb_walk.cuh"

#include <cub/device/device_memcpy.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

namespace {

// The lossless walk of a Multi or GeometryCollection root, which keeps the
// nonempty leaves of the target family in record order (the recursion of
// ST_CollectionExtract) and, when sources is set, records each
// leaf's copy and its NaN Point claim at the row's running indexes.
struct ExtractPolicy : PrivatePolicy {
    uint32_t target = 0;
    const uint8_t* payload_base = nullptr;
    uint64_t bytes = 0, components = 0, claims = 0;
    bool named = false;
    const uint8_t** sources = nullptr;
    uint8_t** destinations = nullptr;
    uint64_t* sizes = nullptr;
    uint64_t* claim_out = nullptr;
    uint8_t* output = nullptr;
    uint64_t position = 0;
    __device__ bool point(uint64_t header, const uint8_t* coordinates, uint8_t order) {
        const uint64_t before = next;
        const bool present = PrivatePolicy::point(header, coordinates, order);
        named = next != before;
        return present;
    }
    __device__ void component(uint64_t header, uint64_t end, uint32_t family, bool nonempty) {
        if (family != target || !nonempty) return;
        const uint64_t n = end - header;
        const bool claim = family == 1 && named;
        if (sources) {
            sources[components] = payload_base + header;
            destinations[components] = output + position + bytes;
            sizes[components] = n;
            if (claim) claim_out[claims] = position + bytes;
        }
        bytes += n;
        ++components;
        claims += claim;
    }
};

__device__ void put32(uint8_t* out, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) out[i] = uint8_t(value >> (8 * i));
}
// A little-endian ISO WKB header of family at dimension.
__device__ void put_header(uint8_t* out, uint32_t family, unsigned dimension) {
    out[0] = 1;
    put32(out + 1, family + 1000u * dimension);
}

// What an output row holds: NULL (present false), or a root of family and
// dimension, either a copy of the input record (whole), an EMPTY atomic row
// of the target family, or a Multi of the target family whose members the
// walk copies.
struct Row {
    bool present = false, whole = false, multi = false;
    uint32_t family = 0;
    unsigned dimension = 0;
    uint64_t start = 0, end = 0, srid_bytes = 0;
    uint8_t order = 0;
};

__device__ Row row_of(const cugeo_geometry_cuda_cpp_extract_request& r, uint64_t i, uint64_t& row) {
    Row result;
    if (r.failure && *r.failure) return result;
    row = r.rows ? r.rows[i] : i;
    if (row == UINT64_MAX || row >= r.input.rows || (r.selected && !r.selected[i]) ||
        r.input.states[row] == CUGEO_GEOMETRY_CUDA_NULL)
        return result;
    result.present = true;
    result.start = uint64_t(r.input.offsets[row]);
    result.end = uint64_t(r.input.ends ? r.input.ends[row] : r.input.offsets[row + 1]);
    result.order = r.input.payload[result.start];
    const WkbType header = wkb_type(u32(r.input.payload + result.start + 1, result.order));
    result.dimension = header.dimension;
    result.srid_bytes = header.srid_bytes;
    result.multi = header.family > 3;
    result.whole = header.family == r.family;
    result.family = result.multi ? r.family + 3 : r.family;
    return result;
}

__device__ Walk<ExtractPolicy> walk_of(const cugeo_geometry_cuda_cpp_extract_request& r, const Row& row) {
    Walk<ExtractPolicy> walk{};
    walk.exceptions = r.input.nan_points;
    walk.next = cugeo_geometry_cuda_cpp_wkb_claim_begin(r.input, row.start);
    walk.last = cugeo_geometry_cuda_cpp_wkb_claim_begin(r.input, row.end);
    walk.target = r.family;
    walk.payload_base = r.input.payload;
    walk.payload = r.input.payload;
    walk.cursor = row.start + 5 + row.srid_bytes;
    walk.end = row.end;
    walk.dimension = row.dimension;
    walk.stride = uint64_t(ordinates(row.dimension)) * 8;
    return walk;
}

__device__ void run(Walk<ExtractPolicy>& walk, const cugeo_geometry_cuda_cpp_extract_request& r, const Row& row) {
    const WkbType header = wkb_type(u32(r.input.payload + row.start + 1, row.order));
    bool mixed = false;
    if (walk.body(header.family, row.order, row.start))
        while ((walk.leaves || walk.pending) && walk.member(row.order, mixed)) {}
}

__device__ bool claimed_root(const cugeo_geometry_cuda_cpp_extract_request& r, const Row& row) {
    const uint64_t claim = cugeo_geometry_cuda_cpp_wkb_claim_begin(r.input, row.start);
    return r.family == 1 && claim < (r.input.nan_points_count ? *r.input.nan_points_count : r.input.nan_points_bytes / 8) && r.input.nan_points[claim] == row.start;
}

__device__ uint64_t empty_bytes(uint32_t family, unsigned dimension) {
    return family == 1 ? 5 + 8 * uint64_t(ordinates(dimension)) : 9;
}

__global__ void plan_rows(cugeo_geometry_cuda_cpp_extract_request r, cugeo_geometry_cuda_cpp_extract_plan* plan, unsigned long long* bad) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < r.count;
         i += uint64_t(blockDim.x) * gridDim.x) {
        uint64_t source = 0;
        const Row row = row_of(r, i, source);
        if (source != UINT64_MAX && source >= r.input.rows) atomicMin(bad, i);
        cugeo_geometry_cuda_cpp_extract_plan p{0, 0, 0};
        if (row.present && row.multi) {
            auto walk = walk_of(r, row);
            run(walk, r, row);
            p = {9 + walk.bytes, walk.components, walk.claims};
        } else if (row.present && row.whole) {
            p = {row.end - row.start, 1, claimed_root(r, row) ? 1u : 0u};
        } else if (row.present) {
            p = {empty_bytes(r.family, row.dimension), 0, 0};
        }
        plan[i] = p;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) plan[r.count] = {0, 0, 0};
}

__global__ void write_rows(cugeo_geometry_cuda_cpp_extract_request r, const cugeo_geometry_cuda_cpp_extract_plan* plan,
                           cugeo_geometry_cuda_cpp_wkb_view out, const uint8_t** sources, uint8_t** destinations,
                           uint64_t* sizes) {
    auto* offsets = const_cast<int64_t*>(out.offsets);
    auto* payload = const_cast<uint8_t*>(out.payload);
    auto* states = const_cast<uint8_t*>(out.states);
    auto* dimensions = const_cast<uint8_t*>(out.dimensions);
    auto* families = const_cast<uint8_t*>(out.families);
    auto* claims = const_cast<uint64_t*>(out.nan_points);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < r.count;
         i += uint64_t(blockDim.x) * gridDim.x) {
        const cugeo_geometry_cuda_cpp_extract_plan p = plan[i];
        offsets[i] = int64_t(p.bytes);
        uint64_t source = 0;
        const Row row = row_of(r, i, source);
        if (!row.present) {
            states[i] = CUGEO_GEOMETRY_CUDA_NULL;
            dimensions[i] = CUGEO_GEOMETRY_CUDA_XY;
            families[i] = 0;
            continue;
        }
        dimensions[i] = uint8_t(row.dimension);
        families[i] = uint8_t(row.family);
        uint8_t* at = payload + p.bytes;
        if (row.multi) {
            const uint64_t members = plan[i + 1].components - p.components;
            put_header(at, row.family, row.dimension);
            put32(at + 5, uint32_t(members));
            auto walk = walk_of(r, row);
            walk.sources = sources;
            walk.destinations = destinations;
            walk.sizes = sizes;
            walk.claim_out = claims;
            walk.output = payload;
            walk.position = p.bytes + 9;
            walk.components = p.components;
            walk.claims = p.claims;
            run(walk, r, row);
            states[i] = members ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
        } else if (row.whole) {
            sources[p.components] = r.input.payload + row.start;
            destinations[p.components] = at;
            sizes[p.components] = row.end - row.start;
            if (claimed_root(r, row)) claims[p.claims] = p.bytes;
            states[i] = r.input.states[source];
        } else {
            put_header(at, row.family, row.dimension);
            if (row.family == 1) {
                for (unsigned axis = 0; axis < ordinates(row.dimension); ++axis)
                    for (unsigned b = 0; b < 8; ++b)
                        at[5 + 8 * axis + b] = uint8_t(0x7ff8000000000000ull >> (8 * b));
            } else {
                put32(at + 5, 0);
            }
            states[i] = CUGEO_GEOMETRY_CUDA_EMPTY;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) offsets[r.count] = int64_t(plan[r.count].bytes);
}

struct PlanSum {
    __host__ __device__ cugeo_geometry_cuda_cpp_extract_plan operator()(const cugeo_geometry_cuda_cpp_extract_plan& a,
                                                          const cugeo_geometry_cuda_cpp_extract_plan& b) const {
        return {a.bytes + b.bytes, a.components + b.components, a.claims + b.claims};
    }
};

constexpr unsigned kBlock = 256;
template<auto Kernel,class... Args>
int launch_rows(uint64_t rows,void* stream,uint64_t* launches,Args... args) {
    constexpr decltype(Kernel) variants[]={Kernel};
    static cugeo_geometry_cuda::fragments::KernelResidency<decltype(Kernel),1> residency(variants,kBlock);
    typename decltype(residency)::Launch launch;
    if (const auto error=residency.launch(launch)) return error;
    launch.kernel<<<residency.grid(launch,rows),kBlock,0,static_cast<cudaStream_t>(stream)>>>(args...);
    if (launches) ++*launches;
    return cudaGetLastError();
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_extract_plan_rows(cugeo_geometry_cuda_cpp_extract_request request, cugeo_geometry_cuda_cpp_extract_plan* plan,
                                           unsigned long long* bad, void* stream, uint64_t* launches) {
    if (!plan || !bad || request.family < 1 || request.family > 3) return cudaErrorInvalidValue;
    return launch_rows<plan_rows>(request.count,stream,launches,request,plan,bad);
}

extern "C" int cugeo_geometry_cuda_cpp_extract_scan_scratch(uint64_t count, uint64_t* bytes, void* stream) {
    if (!bytes) return cudaErrorInvalidValue;
    size_t value = 0;
    cugeo_geometry_cuda_cpp_extract_plan* none = nullptr;
    const auto status = cub::DeviceScan::ExclusiveScan(nullptr, value, none, none, PlanSum{},
                                                       cugeo_geometry_cuda_cpp_extract_plan{0, 0, 0}, int64_t(count),
                                                       static_cast<cudaStream_t>(stream));
    *bytes = value;
    return status;
}

extern "C" int cugeo_geometry_cuda_cpp_extract_scan(cugeo_geometry_cuda_cpp_extract_plan* plan, uint64_t count, void* scratch,
                                      uint64_t scratch_bytes, void* stream, uint64_t* primitive_calls) {
    size_t bytes = scratch_bytes;
    const auto status = cub::DeviceScan::ExclusiveScan(scratch, bytes, plan, plan, PlanSum{},
                                                       cugeo_geometry_cuda_cpp_extract_plan{0, 0, 0}, int64_t(count),
                                                       static_cast<cudaStream_t>(stream));
    if (status == cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}

extern "C" int cugeo_geometry_cuda_cpp_extract_write(cugeo_geometry_cuda_cpp_extract_request request, const cugeo_geometry_cuda_cpp_extract_plan* plan,
                                       cugeo_geometry_cuda_cpp_wkb_view output, uint64_t components, const uint8_t** sources,
                                       uint8_t** destinations, uint64_t* sizes, void* scratch,
                                       uint64_t* scratch_bytes, void* stream, uint64_t* launches,
                                       uint64_t* primitive_calls) {
    if (!scratch_bytes) return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    size_t bytes = *scratch_bytes;
    if (!scratch) {
        const auto status = cub::DeviceMemcpy::Batched(nullptr, bytes, sources, destinations, sizes,
                                                       int64_t(components), s);
        *scratch_bytes = bytes;
        return status;
    }
    if (const auto error=cudaMemsetAsync(sources,0,components*sizeof(*sources),s)) return error;
    if (const auto error=cudaMemsetAsync(destinations,0,components*sizeof(*destinations),s)) return error;
    if (const auto error=cudaMemsetAsync(sizes,0,components*sizeof(*sizes),s)) return error;
    if (const auto error=launch_rows<write_rows>(request.count,stream,launches,request,plan,output,sources,destinations,sizes))
        return error;
    if (!components) return cudaSuccess;
    const auto status = cub::DeviceMemcpy::Batched(scratch, bytes, sources, destinations, sizes,
                                                   int64_t(components), s);
    if (status == cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}

namespace {
__global__ void publish_extract(const unsigned long long* refused,const uint64_t* input_failure,
    const cugeo_geometry_cuda_cpp_wkb_validation* validation,uint64_t* failure) {
    uint64_t value=input_failure ? *input_failure : 0;
    if (!value && *refused!=UINT64_MAX) value=~((*refused<<8)|uint64_t(CUGEO_GEOMETRY_CUDA_CPP_STREAM_EXTRACT_RANGE));
    if (!value && validation && (validation->malformed || validation->crs_mismatch)) value=~uint64_t(CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);
    *failure=value;
}
// Prefix monotonicity proves that duplicated rows did not wrap the logical
// byte/claim domain before a consumer allocates or writes contiguous storage.
__global__ void check_extract_plan(const cugeo_geometry_cuda_cpp_extract_plan* plan,uint64_t rows,uint64_t* failure) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<=rows;i+=uint64_t(gridDim.x)*blockDim.x)
        if ((i<rows && (plan[i].bytes>plan[i+1].bytes || plan[i].claims>plan[i+1].claims)) ||
            (i==rows && plan[i].bytes>uint64_t(INT64_MAX)))
            atomicMax(reinterpret_cast<unsigned long long*>(failure),~uint64_t(CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_CAPACITY));
}

}
extern "C" int cugeo_geometry_cuda_cpp_extract_publish(const cugeo_geometry_cuda_cpp_extract_plan* plan,uint64_t rows,
    const unsigned long long* refused,const uint64_t* input_failure,
    const cugeo_geometry_cuda_cpp_wkb_validation* validation,uint64_t* failure,void* stream,uint64_t* launches) {
    const auto s=static_cast<cudaStream_t>(stream);
    publish_extract<<<1,1,0,s>>>(refused,input_failure,validation,failure);
    if (launches) ++*launches;
    if (const auto error=cudaGetLastError()) return error;
    if (validation) {
        return launch_rows<check_extract_plan>(rows+1,stream,launches,plan,rows,failure);
    }
    return cudaGetLastError();
}

namespace {
__global__ void extract_demand(cugeo_geometry_cuda_cpp_extract_request r,uint64_t input_rows,const uint64_t* input_map,
    const uint8_t* states,uint64_t* map,uint8_t* demanded,unsigned long long* refused) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<r.count;i+=uint64_t(gridDim.x)*blockDim.x) {
        auto row=r.rows ? r.rows[i] : i;
        map[i]=UINT64_MAX;
        if (row!=UINT64_MAX && row>=input_rows) { atomicMin(refused,i);continue; }
        if ((r.failure && *r.failure) || row==UINT64_MAX || (r.selected && !r.selected[i]) || !states[row]) continue;
        if (input_map) row=input_map[row];
        if (row==UINT64_MAX) continue;
        map[i]=row;
        atomicOr(reinterpret_cast<unsigned*>(demanded)+(row>>2),1u<<((row&3)*8));
    }
}
__global__ void extract_map(cugeo_geometry_cuda_cpp_wkb_view physical,cugeo_geometry_cuda_cpp_wkb_view logical,const uint64_t* map,
    cugeo_geometry_cuda_cpp_extract_plan* plan) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<logical.rows;i+=uint64_t(gridDim.x)*blockDim.x) {
        const auto row=map[i];
        const bool present=row!=UINT64_MAX && physical.states[row];
        const auto begin=present ? physical.offsets[row] : 0,end=present ? physical.offsets[row+1] : 0;
        const_cast<int64_t*>(logical.offsets)[i]=begin;
        const_cast<int64_t*>(logical.ends)[i]=end;
        const_cast<uint8_t*>(logical.states)[i]=present ? physical.states[row] : CUGEO_GEOMETRY_CUDA_NULL;
        const_cast<uint8_t*>(logical.dimensions)[i]=present ? physical.dimensions[row] : CUGEO_GEOMETRY_CUDA_XY;
        const_cast<uint8_t*>(logical.families)[i]=present ? physical.families[row] : 0;
        plan[i]={uint64_t(end-begin),0,cugeo_geometry_cuda_cpp_wkb_claim_begin(physical,end)-cugeo_geometry_cuda_cpp_wkb_claim_begin(physical,begin)};
    }
    if (!blockIdx.x && !threadIdx.x) {
        plan[logical.rows]={};
        const_cast<int64_t*>(logical.offsets)[logical.rows]=physical.offsets[physical.rows];
    }
}
__global__ void compact_rows(cugeo_geometry_cuda_cpp_wkb_view source,cugeo_geometry_cuda_cpp_wkb_view output,
    const cugeo_geometry_cuda_cpp_extract_plan* plan,const uint8_t** sources,uint8_t** destinations,uint64_t* sizes) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<source.rows;i+=uint64_t(gridDim.x)*blockDim.x) {
        const auto first=source.offsets[i],end=source.ends[i];
        sources[i]=source.payload+first; destinations[i]=const_cast<uint8_t*>(output.payload)+plan[i].bytes;
        sizes[i]=uint64_t(end-first);
        const_cast<int64_t*>(output.offsets)[i]=int64_t(plan[i].bytes);
        const_cast<uint8_t*>(output.states)[i]=source.states[i];
        const_cast<uint8_t*>(output.dimensions)[i]=source.dimensions[i];
        const_cast<uint8_t*>(output.families)[i]=source.families[i];
        const auto begin=cugeo_geometry_cuda_cpp_wkb_claim_begin(source,first),last=cugeo_geometry_cuda_cpp_wkb_claim_begin(source,end);
        for (auto k=begin;k<last;++k) const_cast<uint64_t*>(output.nan_points)[plan[i].claims+k-begin]=
            plan[i].bytes+source.nan_points[k]-uint64_t(first);
    }
    if (!blockIdx.x && !threadIdx.x) const_cast<int64_t*>(output.offsets)[source.rows]=int64_t(plan[source.rows].bytes);
}
}
extern "C" int cugeo_geometry_cuda_cpp_extract_demand(cugeo_geometry_cuda_cpp_extract_request r,uint64_t input_rows,
    const uint64_t* input_map,const uint8_t* states,uint64_t* map,uint8_t* demanded,
    unsigned long long* refused,void* stream,uint64_t* launches) {
    return launch_rows<extract_demand>(r.count,stream,launches,r,input_rows,input_map,states,map,demanded,refused);
}
extern "C" int cugeo_geometry_cuda_cpp_extract_map(cugeo_geometry_cuda_cpp_wkb_view p,cugeo_geometry_cuda_cpp_wkb_view l,const uint64_t* map,
    cugeo_geometry_cuda_cpp_extract_plan* plan,void* stream,uint64_t* launches) {
    return launch_rows<extract_map>(l.rows+1,stream,launches,p,l,map,plan);
}
extern "C" int cugeo_geometry_cuda_cpp_extract_compact(cugeo_geometry_cuda_cpp_wkb_view source,cugeo_geometry_cuda_cpp_wkb_view output,
    const cugeo_geometry_cuda_cpp_extract_plan* plan,const uint8_t** sources,uint8_t** destinations,uint64_t* sizes,
    void* scratch,uint64_t* scratch_bytes,void* stream,uint64_t* launches,uint64_t* primitives) {
    const auto s=static_cast<cudaStream_t>(stream);size_t bytes=*scratch_bytes;
    if (scratch) {
        if (const auto error=launch_rows<compact_rows>(source.rows+1,stream,launches,source,output,plan,sources,destinations,sizes))
            return error;
    }
    const auto error=cub::DeviceMemcpy::Batched(scratch,bytes,sources,destinations,sizes,int64_t(source.rows),s);
    *scratch_bytes=bytes;if (!error && scratch && primitives) ++*primitives;return error;
}

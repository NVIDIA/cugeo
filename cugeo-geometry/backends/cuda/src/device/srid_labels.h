// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>
#include "../geometry/geometry_column.h"

// Numeric label bounds over present rows of one ordered domain. Keys are
// uint32(label) ^ 0x80000000; the rows witness each bound. UINT64_MAX rows
// denote an empty domain. NULL rows are absent; nonempty_only also omits EMPTY.
struct cugeo_geometry_cuda_srid_domain {
    const uint8_t* states;
    const int32_t* labels;
    int32_t uniform;
    uint32_t nonempty_only;
    uint64_t first, count;
    const uint64_t* rows=nullptr;
    cugeo_geometry_cuda::geometry::OperandRows operand_rows{};
};
struct cugeo_geometry_cuda_srid_bounds {
    uint32_t min_key=UINT32_MAX, max_key=0;
    uint64_t min_row=UINT64_MAX, max_row=UINT64_MAX;
};

// CUB reduction scratch query when scratch is null. Otherwise writes one
// bounds record on stream. The caller validates the domain and owns every
// input, output and scratch span through stream completion.
extern "C" int cugeo_geometry_cuda_cpp_srid_bounds(cugeo_geometry_cuda_srid_domain, void* scratch,
                                     uint64_t* scratch_bytes, cugeo_geometry_cuda_srid_bounds*, void* stream);

extern "C" int cugeo_geometry_cuda_cpp_srid_gather(const int32_t* source,const uint64_t* keys,
    const uint8_t* states,uint64_t count,int32_t* output,uint32_t key_shift,void* stream);

struct cugeo_geometry_cuda_srid_pair_control {
    unsigned long long invalid, mixed;
};

// Each domain's count bounds its source row extent; rows optionally maps the
// output positions. UINT64_MAX maps to NULL. Strict pairs keep the left label.
extern "C" int cugeo_geometry_cuda_cpp_srid_pair_labels(cugeo_geometry_cuda_srid_domain left,cugeo_geometry_cuda_srid_domain right,
    uint64_t count,int32_t output_uniform,uint32_t output_per_value,int32_t* output,
    cugeo_geometry_cuda_srid_pair_control*,void* stream);

// Independent bounds for the offset intervals of one validated membership.
extern "C" int cugeo_geometry_cuda_cpp_srid_group_bounds(cugeo_geometry_cuda_srid_domain,const uint64_t* offsets,
    uint64_t groups,void* scratch,uint64_t* scratch_bytes,cugeo_geometry_cuda_srid_bounds*,void* stream);

#if defined(__CUDACC__)
#include "cugeo/geometry/cuda/api.h"
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_for.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/iterator>
#include <cuda_runtime.h>

namespace cugeo_geometry_cuda::srid_labels {
struct GatherLabels {
    const int32_t* source;
    const uint64_t* keys;
    const uint8_t* states;
    int32_t* output;
    uint32_t key_shift;
    __device__ void operator()(uint64_t i) const {
        output[i]=states[i]==CUGEO_GEOMETRY_CUDA_NULL ? 0 : source[keys ? keys[i]>>key_shift : i];
    }
};
struct PairLabels {
    cugeo_geometry_cuda_srid_domain left, right;
    int32_t uniform;
    uint32_t per_value;
    int32_t* output;
    cugeo_geometry_cuda_srid_pair_control* control;
    __device__ void operator()(uint64_t i) const {
        const auto l=left.rows ? left.rows[i] : i,r=right.rows ? right.rows[i] : i;
        if (output) output[i]=0;
        if ((l!=UINT64_MAX && l>=left.count) || (r!=UINT64_MAX && r>=right.count)) {
            atomicMin(&control->invalid,static_cast<unsigned long long>(i));return;
        }
        if (l==UINT64_MAX || r==UINT64_MAX || left.states[left.operand_rows.slot(l)]==CUGEO_GEOMETRY_CUDA_NULL || right.states[right.operand_rows.slot(r)]==CUGEO_GEOMETRY_CUDA_NULL) return;
        const auto ls=left.labels ? left.labels[left.operand_rows.slot(l)] : left.uniform;
        const auto rs=right.labels ? right.labels[right.operand_rows.slot(r)] : right.uniform;
        if (per_value && (ls<0 || ls>999999)) {
            atomicMin(&control->invalid,static_cast<unsigned long long>(i));return;
        }
        if (ls!=rs || (!per_value && ls!=uniform)) atomicMin(&control->mixed,static_cast<unsigned long long>(i));
        if (output) output[i]=ls;
    }
};
inline int pair_labels(cugeo_geometry_cuda_srid_domain left,cugeo_geometry_cuda_srid_domain right,uint64_t count,
    int32_t uniform,uint32_t per_value,int32_t* output,cugeo_geometry_cuda_srid_pair_control* control,void* stream) {
    const auto s=static_cast<cudaStream_t>(stream);
    const auto status=cudaMemsetAsync(control,255,sizeof(*control),s);
    if (status || !count) return int(status);
    return int(cub::DeviceFor::Bulk(count,PairLabels{left,right,uniform,per_value,output,control},s));
}
struct LabelFact {
    cugeo_geometry_cuda_srid_domain domain;
    __device__ cugeo_geometry_cuda_srid_bounds operator()(uint64_t offset) const {
        const auto row=domain.rows ? domain.rows[offset] : domain.first+offset;
        const auto slot=domain.operand_rows.slot(row);
        const auto state=domain.states[slot];
        if (state==CUGEO_GEOMETRY_CUDA_NULL || (domain.nonempty_only && state!=CUGEO_GEOMETRY_CUDA_NONEMPTY))
            return {UINT32_MAX,0,UINT64_MAX,UINT64_MAX};
        const auto label=domain.labels ? domain.labels[slot] : domain.uniform;
        const auto key=uint32_t(label)^0x80000000u;
        return {key,key,row,row};
    }
};
struct Merge {
    __host__ __device__ cugeo_geometry_cuda_srid_bounds operator()(cugeo_geometry_cuda_srid_bounds a,cugeo_geometry_cuda_srid_bounds b) const {
        if (b.min_key<a.min_key || (b.min_key==a.min_key && b.min_row<a.min_row)) {
            a.min_key=b.min_key;a.min_row=b.min_row;
        }
        if (b.max_key>a.max_key || (b.max_key==a.max_key && b.max_row<a.max_row)) {
            a.max_key=b.max_key;a.max_row=b.max_row;
        }
        return a;
    }
};

inline int bounds(cugeo_geometry_cuda_srid_domain domain,void* scratch,uint64_t* bytes,
                  cugeo_geometry_cuda_srid_bounds* result,void* stream) {
    size_t size=*bytes;
    auto input=cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},LabelFact{domain});
    const auto status=cub::DeviceReduce::Reduce(scratch,size,input,result,int64_t(domain.count),
        Merge{},cugeo_geometry_cuda_srid_bounds{UINT32_MAX,0,UINT64_MAX,UINT64_MAX},static_cast<cudaStream_t>(stream));
    *bytes=size;
    return int(status);
}
inline int group_bounds(cugeo_geometry_cuda_srid_domain domain,const uint64_t* offsets,uint64_t groups,
                        void* scratch,uint64_t* bytes,cugeo_geometry_cuda_srid_bounds* result,void* stream) {
    size_t size=*bytes;
    auto input=cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},LabelFact{domain});
    const auto status=cub::DeviceSegmentedReduce::Reduce(scratch,size,input,result,int64_t(groups),
        offsets,offsets+1,Merge{},cugeo_geometry_cuda_srid_bounds{UINT32_MAX,0,UINT64_MAX,UINT64_MAX},
        static_cast<cudaStream_t>(stream));
    *bytes=size;
    return int(status);
}
}  // namespace cugeo_geometry_cuda::srid_labels
#endif

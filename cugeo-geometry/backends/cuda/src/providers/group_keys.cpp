// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "group_keys.hpp"
#include "primitive_bridge.hpp"

#include "../preparation/group_order.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

void write_row_ordinals(Context* c, int64_t* values, uint8_t* validity, uint64_t rows) {
    const auto context=primitive_context(c);
    cugeo_geometry_cuda_primitive_request request{};
    request.struct_size=sizeof(request);
    request.operation=CUGEO_GEOMETRY_CUDA_PRIMITIVE_SEQUENCE_U64;
    request.count=rows;
    request.output={values,mul(rows,8)};
    uint32_t unused=0;
    primitive_check(cugeo_geometry_cuda_primitive_execute(&context,&request,{nullptr,0},&unused),
                    "row-ordinal group key generation failed");
    launched(cudaMemsetAsync(validity,1,rows,static_cast<cudaStream_t>(c->stream)),
             "row-ordinal group key validity failed");
}

}  // namespace

uint64_t write_group_keys(Context* c, const cugeo_geometry_cuda_group_keys& keys, int64_t* values,
                          uint8_t* validity) {
    if (!keys.rows) return 0;
    if (keys.form==CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS) {
        write_row_ordinals(c,values,validity,keys.rows);
        return 0;
    }
    upload(c,values,keys.values,mul(keys.rows,8));
    upload(c,validity,keys.validity,keys.rows);
    return mul(keys.rows,9);
}

KeyVersion group_key_version(const cugeo_geometry_cuda_group_keys& keys, const cugeo_geometry_cuda_rt_identity& geometry) {
    if (keys.form==CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS) return {geometry.hi,geometry.lo};
    return {keys.version_hi,keys.version_lo};
}

KeyHints group_key_hints(const cugeo_geometry_cuda_group_keys& keys) {
    const auto sample_rows=std::min(keys.rows,cugeo_geometry_cuda_group_dictionary::sample_rows);
    std::array<int64_t,cugeo_geometry_cuda_group_dictionary::sample_rows> ordinal_values{};
    std::array<uint8_t,cugeo_geometry_cuda_group_dictionary::sample_rows> ordinal_validity{};
    const int64_t* values=keys.values;
    const uint8_t* validity=keys.validity;
    if (keys.form==CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS) {
        for (uint64_t row=0;row<sample_rows;++row) {
            ordinal_values[row]=static_cast<int64_t>(row);
            ordinal_validity[row]=1;
        }
        values=ordinal_values.data();
        validity=ordinal_validity.data();
    }
    KeyHints hints;
    for (uint64_t row=0;row<sample_rows && hints.increasing;++row)
        hints.increasing=preparation::increasing_key(values,validity,row);
    hints.sampled=keys.rows>=cugeo_geometry_cuda_group_dictionary::minimum_rows;
    if (hints.sampled) hints.dictionary=cugeo_geometry_cuda_group_dictionary::sample(values,validity,sample_rows);
    return hints;
}

}  // namespace cugeo_geometry_cuda::cuda_cpp

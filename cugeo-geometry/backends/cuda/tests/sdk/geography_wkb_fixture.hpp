// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "geography_cast_fixture.hpp"
#include "wkb_result_fixture.hpp"

namespace geography_wkb_fixture {
using namespace geography_cast_fixture;
namespace wire = wkb_result_fixture;
using Bytes = std::vector<uint8_t>;

inline Bytes bytes(const std::string& text) {
    Bytes out;
    for (size_t i=0;i<text.size();i+=2) out.push_back(uint8_t(std::stoul(text.substr(i,2),nullptr,16)));
    return out;
}
inline double real(uint64_t word) { double value;std::memcpy(&value,&word,8);return value; }

struct WkbColumn {
    Bytes payload,states,dimensions,families;
    std::vector<int64_t> offsets{0};
    std::vector<uint64_t> claims;
    uint64_t parts=0,rings=0,vertices=0;
    uint32_t family_mask=0,axes_mask=0;
    void append(const Bytes& record,const wire::Row& tree) {
        payload.insert(payload.end(),record.begin(),record.end());offsets.push_back(payload.size());
        if (!tree) {
            states.push_back(CUGEO_GEOMETRY_CUDA_NULL);dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);families.push_back(0);axes_mask|=1;return;
        }
        bool occupied=false;
        wire::visit(*tree,[&](const auto&,const wire::Tree& t) {
            if (t.family>3) return;
            ++parts;
            if (t.family==3) rings+=t.rings.size();
            for (const auto& sequence:t.rings) {
                if (t.family==1 && std::isnan(real(sequence[0][0])) && std::isnan(real(sequence[0][1]))) continue;
                vertices+=sequence.size();occupied=occupied || !sequence.empty();
            }
        });
        states.push_back(occupied ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY);
        dimensions.push_back(uint8_t(tree->axes));families.push_back(uint8_t(tree->family));
        family_mask|=1u<<(tree->family-1);axes_mask|=1u<<tree->axes;
    }
    static int fill(void* opaque,const cugeo_geometry_cuda_cuda_geometry_desc* storage) {
        const auto& self=*static_cast<const WkbColumn*>(opaque);const auto& g=storage->geometry;
        const auto stream=reinterpret_cast<cudaStream_t>(storage->producer_stream);
        auto copy=[&](const auto& from,const void* to) {
            return from.empty() || cudaMemcpyAsync(const_cast<void*>(to),from.data(),from.size()*sizeof(from[0]),
                cudaMemcpyHostToDevice,stream)==cudaSuccess;
        };
        return !(copy(self.payload,g.wkb_payload) && copy(self.offsets,g.wkb_offsets) &&
            copy(self.states,g.states) && copy(self.dimensions,g.dimensions) && copy(self.families,g.families) &&
            copy(self.claims,g.wkb_nan_points));
    }
    Geometry make(Fixture& f,int srid) const {
        auto shape=descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();auto& g=shape.geometry;
        g=descriptor<cugeo_geometry_cuda_geometry_desc>();g.kind=CUGEO_GEOMETRY_CUDA_WKB;g.rows=states.size();
        g.parts=parts;g.rings=rings;g.vertices=vertices;
        g.states_bytes=g.dimensions_bytes=g.families_bytes=g.rows;
        g.wkb_offsets_bytes=offsets.size()*8;g.wkb_payload_bytes=payload.size();g.wkb_nan_points_bytes=claims.size()*8;
        g.identity.hi=121;g.identity.lo=122;g.identity.srid=srid;
        shape.family_mask=family_mask;shape.axes_mask=axes_mask;
        shape.cuda_context=f.native;shape.device_ordinal=f.ordinal;shape.producer_stream=reinterpret_cast<CUstream>(f.stream);
        Geometry out;
        check(cugeo_geometry_cuda_geometry_fill_device(f.context,&shape,WkbColumn::fill,const_cast<WkbColumn*>(this),&out.value,nullptr,&f.diagnostic),f.diagnostic);
        return out;
    }
};
}  // namespace geography_wkb_fixture

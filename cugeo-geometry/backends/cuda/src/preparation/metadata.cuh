// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"
#include "cugeo/geometry/cuda/device_arena.hpp"
#include "../geometry/geometry_column.h"
#include <array>
#include <cstring>

namespace cugeo_geometry_cuda::preparation::metadata {
// IDs are intentionally absent: NULL group-key payloads must not be interpreted.
enum class Field : uint32_t { RowParts, PartRings, RingCoordinates, States, Families, Dimensions };
struct Span {
    Field field;
    const void* source;
    uint64_t source_bytes;
    void* destination;
    uint64_t destination_bytes,count;
};
struct Item { uint64_t destination,count,first,step; uint32_t width,encoded; };
struct Parameters { Item items[6]; };
static_assert(sizeof(Item)==40 && sizeof(Parameters)==240,"private metadata parameter layout");
inline void require(bool value,const char* why) { if (!value) throw sx::Failure(1,why); }
inline uint64_t width(Field field) {
    require(static_cast<unsigned>(field)<6,"unsupported metadata field");
    return static_cast<unsigned>(field)<3 ? 8 : 1;
}
inline uint64_t address_end(const void* p,uint64_t bytes) {
    const auto address=reinterpret_cast<uintptr_t>(p);
    require(bytes<=UINTPTR_MAX-address,"metadata address extent overflow"); return address+bytes;
}
inline uint64_t validate(const Span& span) {
    const auto bytes=sx::mul(span.count,width(span.field));
    require(bytes<=span.source_bytes && bytes<=span.destination_bytes,"short metadata span");
    require(!bytes || (span.source && span.destination),"missing metadata span");
    (void)address_end(span.source,bytes); (void)address_end(span.destination,bytes);
    require(!bytes || width(span.field)==1 || reinterpret_cast<uintptr_t>(span.destination)%8==0,
            "unaligned device metadata destination");
    return bytes;
}
inline uint64_t load_le64(const unsigned char* source) {
    uint64_t value; std::memcpy(&value,source,8);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    value=__builtin_bswap64(value);
#endif
    return value;
}

// Bounded resumable host recognition, adapted from the tested experiment.
// Every value is checked. Modular recurrences reproduce even malformed offsets
// exactly; the existing GPU validators still decide semantic admissibility.
class Recognition {
    std::array<Span,6> spans_;
    std::array<uint64_t,6> bytes_{},position_{},mismatch_{};
    uint64_t field_=0;
    void skip_completed() { while (field_<6 && position_[field_]==spans_[field_].count) ++field_; }
public:
    Parameters parameters{};
    uint64_t scanned_bytes=0,materialized_bytes=0;
    explicit Recognition(const std::array<Span,6>& spans,uint64_t minimum_bytes=65536):spans_(spans) {
        // Validate all descriptors before reading even the first affine seed.
        for (unsigned i=0;i<6;++i) {
            require(static_cast<unsigned>(spans[i].field)==i,"metadata field ordering differs");
            bytes_[i]=validate(spans[i]);
            for (unsigned j=0;j<i;++j) {
                if (!bytes_[i] || !bytes_[j]) continue;
                const auto a=reinterpret_cast<uintptr_t>(spans[i].destination),b=reinterpret_cast<uintptr_t>(spans[j].destination);
                require(address_end(spans[i].destination,bytes_[i])<=b || address_end(spans[j].destination,bytes_[j])<=a,
                        "metadata output spans alias");
            }
        }
        for (unsigned i=0;i<6;++i) {
            const auto& span=spans[i]; auto& item=parameters.items[i];
            item={reinterpret_cast<uint64_t>(span.destination),span.count,0,0,uint32_t(width(span.field)),0};
            if (!bytes_[i] || bytes_[i]<minimum_bytes) { position_[i]=span.count; continue; }
            const auto* data=static_cast<const unsigned char*>(span.source);
            if (item.width==8) { item.first=load_le64(data); item.step=span.count>1 ? load_le64(data+8)-item.first : 0; }
            else item.first=data[0];
        }
        skip_completed();
    }
    bool done() const { return field_==6; }
    uint64_t advance(uint64_t budget=UINT64_C(1)<<20) {
        require(budget>=8,"recognition slice must hold one offset value");
        uint64_t consumed=0;
        while (field_<6) {
            auto& item=parameters.items[field_]; const auto start=position_[field_];
            const auto take=std::min(item.count-start,(budget-consumed)/item.width);
            if (!take) break;
            const auto* data=static_cast<const unsigned char*>(spans_[field_].source);
            if (item.width==8) {
                uint64_t expected=item.first+item.step*start,acc=mismatch_[field_];
                for (uint64_t i=0;i<take;++i) { acc|=load_le64(data+8*(start+i))^expected; expected+=item.step; }
                mismatch_[field_]=acc;
            } else {
                unsigned acc=static_cast<unsigned>(mismatch_[field_]);
                for (uint64_t i=0;i<take;++i) acc|=unsigned(data[start+i])^unsigned(item.first);
                mismatch_[field_]=acc;
            }
            const auto bytes=take*item.width; scanned_bytes+=bytes; consumed+=bytes; position_[field_]+=take;
            if (position_[field_]==item.count) {
                item.encoded=mismatch_[field_]==0;
                if (item.encoded) materialized_bytes+=bytes_[field_];
                ++field_; skip_completed();
            }
            if (consumed==budget) break;
        }
        return consumed;
    }
};

__global__ void materialize(Parameters parameters) {
    for (unsigned field=0;field<6;++field) {
        const auto item=parameters.items[field]; if (!item.encoded) continue;
        for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<item.count;i+=uint64_t(gridDim.x)*blockDim.x) {
            if (item.width==8) reinterpret_cast<uint64_t*>(item.destination)[i]=item.first+item.step*i;
            else reinterpret_cast<unsigned char*>(item.destination)[i]=static_cast<unsigned char>(item.first);
        }
    }
}

template<class Upload,class Checkpoint,class Launched>
void upload(const std::array<Span,6>& spans,cudaStream_t stream,Upload copy,Checkpoint checkpoint,Launched launched) {
    Recognition state(spans);
    while (!state.done()) { checkpoint(); state.advance(); }
    uint64_t maximum=0;
    for (unsigned i=0;i<6;++i) {
        const auto& span=spans[i]; const auto bytes=sx::mul(span.count,width(span.field));
        if (state.parameters.items[i].encoded) maximum=std::max(maximum,span.count);
        else if (bytes) { checkpoint(); copy(span.destination,span.source,bytes); }
    }
    if (maximum) {
        checkpoint(); const auto blocks=static_cast<unsigned>(std::min<uint64_t>(256,(maximum-1)/128+1));
        materialize<<<blocks,128,0,stream>>>(state.parameters); launched();
    }
}

inline std::array<Span,6> spans(const cugeo_geometry_cuda_rt_zones& source,const geometry::GeometryColumn& destination) {
    using sx::add; using sx::mul;
    return {{
        {Field::RowParts,source.row_parts,mul(add(source.rows,1),8),const_cast<uint64_t*>(destination.row_parts),mul(add(source.rows,1),8),add(source.rows,1)},
        {Field::PartRings,source.part_rings,mul(add(source.parts,1),8),const_cast<uint64_t*>(destination.part_rings),mul(add(source.parts,1),8),add(source.parts,1)},
        {Field::RingCoordinates,source.ring_coordinates,mul(add(source.rings,1),8),const_cast<uint64_t*>(destination.ring_coordinates),mul(add(source.rings,1),8),add(source.rings,1)},
        {Field::States,source.states,source.rows,const_cast<uint8_t*>(destination.states),source.rows,source.rows},
        {Field::Families,source.families,source.rows,const_cast<uint8_t*>(destination.families),source.rows,source.rows},
        {Field::Dimensions,source.dimensions,source.rows,const_cast<uint8_t*>(destination.dimensions),source.rows,source.rows}}};
}
}

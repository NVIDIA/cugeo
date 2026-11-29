// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "encoding.cuh"

namespace cooperative {
namespace codec=metadata_encoding;
constexpr uint64_t slice_bytes=UINT64_C(1)<<20;
struct State {
    std::array<codec::Span,6> spans;
    codec::Parameters parameters{};
    codec::Stats stats{};
    std::array<uint64_t,6> bytes{},position{},mismatch{};
    uint64_t field=0,slices=0;
    explicit State(const std::array<codec::Span,6>& input,uint64_t minimum_bytes=65536):spans(input){
        // Complete descriptor preflight precedes even the first affine seed.
        for(unsigned i=0;i<6;++i){
            codec::require(static_cast<unsigned>(spans[i].field)==i,"metadata field ordering or identity differs");
            bytes[i]=codec::validate(spans[i]);
            for(unsigned j=0;j<i;++j){if(!bytes[i]||!bytes[j])continue;
                const auto a=reinterpret_cast<uintptr_t>(spans[i].destination),b=reinterpret_cast<uintptr_t>(spans[j].destination);
                codec::require(codec::address_end(spans[i].destination,bytes[i])<=b||codec::address_end(spans[j].destination,bytes[j])<=a,"metadata output spans alias");}
        }
        for(unsigned i=0;i<6;++i){const auto& span=spans[i];auto& item=parameters.items[i];
            item={reinterpret_cast<uint64_t>(span.destination),span.count,0,0,uint32_t(codec::width(span.field)),0};
            if(!bytes[i]||bytes[i]<minimum_bytes){position[i]=span.count;continue;}
            const auto* data=static_cast<const unsigned char*>(span.source);
            if(item.width==8){item.first=codec::load_le64(data);item.step=span.count>1?codec::load_le64(data+8)-item.first:0;}
            else item.first=data[0];
        }
        skip_completed();
    }
    void skip_completed(){while(field<6&&position[field]==spans[field].count)++field;}
    bool done()const{return field==6;}
    uint64_t advance(uint64_t budget=slice_bytes){
        codec::require(budget>=8,"recognition slice must hold one offset value");
        if(done())return 0;
        ++slices;uint64_t consumed=0;
        while(field<6){auto& item=parameters.items[field];const auto start=position[field];
            const auto take=std::min<uint64_t>(item.count-start,(budget-consumed)/item.width);
            if(!take)break;
            const auto* data=static_cast<const unsigned char*>(spans[field].source);
            if(item.width==8){uint64_t expected=item.first+item.step*start,acc=mismatch[field];
                for(uint64_t i=0;i<take;++i){acc|=codec::load_le64(data+8*(start+i))^expected;expected+=item.step;}
                mismatch[field]=acc;
            }else{unsigned acc=static_cast<unsigned>(mismatch[field]);
                for(uint64_t i=0;i<take;++i)acc|=unsigned(data[start+i])^unsigned(item.first);
                mismatch[field]=acc;
            }
            const auto scanned=take*item.width;stats.scanned_bytes+=scanned;consumed+=scanned;position[field]+=take;
            if(position[field]==item.count){item.encoded=mismatch[field]==0;
                if(item.encoded){++stats.encoded_fields;stats.materialized_bytes+=bytes[field];stats.encoded_value_bytes+=item.width==1?1:16;}
                ++field;skip_completed();}
            if(consumed==budget)break;
        }
        return consumed;
    }
    void finish(){while(!done())advance();}
};
}

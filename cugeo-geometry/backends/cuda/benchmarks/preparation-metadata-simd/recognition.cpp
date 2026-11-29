// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "recognition.hpp"
// Both object variants compile this exact body; only the ISA options and the
// external symbol differ. No accumulator or recognition algorithm changes.
extern "C" Measurement RECOGNIZER_NAME(const Spans& spans,uint64_t threshold) {
    namespace codec=metadata_encoding;
    using Clock=std::chrono::steady_clock;
    const auto start=Clock::now();Measurement result;
    std::array<uint64_t,6> bytes{};
    for(unsigned i=0;i<6;++i) {
        codec::require(static_cast<unsigned>(spans[i].field)==i,"metadata field ordering or identity differs");
        bytes[i]=codec::validate(spans[i]);
        for(unsigned j=0;j<i;++j) {
            if(!bytes[i]||!bytes[j])continue;
            const auto a=reinterpret_cast<uintptr_t>(spans[i].destination),b=reinterpret_cast<uintptr_t>(spans[j].destination);
            codec::require(codec::address_end(spans[i].destination,bytes[i])<=b || codec::address_end(spans[j].destination,bytes[j])<=a,"metadata output spans alias");
        }
    }
    const auto recognition=Clock::now();
    for(unsigned i=0;i<6;++i) {
        const auto field_start=Clock::now();
        result.parameters.items[i]=codec::recognize(spans[i],threshold,result.stats);
        result.field_ms[i]=std::chrono::duration<double,std::milli>(Clock::now()-field_start).count();
    }
    result.stats.recognition_ms=std::chrono::duration<double,std::milli>(Clock::now()-recognition).count();
    result.stats.complete_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    return result;
}

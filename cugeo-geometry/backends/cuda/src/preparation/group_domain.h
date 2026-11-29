// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>

namespace cugeo_geometry_cuda_group_dictionary {
constexpr unsigned capacity=16;
constexpr uint64_t sample_rows=128;
constexpr uint64_t minimum_rows=65536;
struct Dictionary {
    int64_t keys[capacity]{};
    uint8_t valid[capacity]{};
    unsigned count=0;
    bool eligible=true;
};
struct Observation {
    uint64_t rows=0;
    uint32_t attempted=0, sampled_rejection=0, device_rejection=0, selected=0, groups=0;
};

// Call only for already-validated, host-resident inputs. The sample proposes a
// domain; the full device check below is required before that domain is usable.
inline Dictionary sample(const int64_t* keys,const uint8_t* valid,uint64_t count) {
    Dictionary out{};
    const auto limit=count<sample_rows ? count : sample_rows;
    for(uint64_t i=0;i<limit;++i) {
        const uint8_t present=valid[i];
        const int64_t key=present ? keys[i] : 0;
        unsigned at=0;
        while(at<out.count && (out.valid[at]<present ||
              (out.valid[at]==present && present && out.keys[at]<key))) ++at;
        if(at<out.count && out.valid[at]==present && (!present || out.keys[at]==key)) continue;
        if(out.count==capacity) {out.eligible=false;return out;}
        for(unsigned j=out.count;j>at;--j) {out.keys[j]=out.keys[j-1];out.valid[j]=out.valid[j-1];}
        out.keys[at]=key;out.valid[at]=present;++out.count;
    }
    return out;
}

// Hints are private and bounded. Malformed/duplicate domains bypass the fast
// path before any GPU reads or writes use their count.
inline bool well_formed(const Dictionary& d) {
    if (!d.eligible || !d.count || d.count>capacity) return false;
    for (unsigned i=0;i<d.count;++i) {
        if (d.valid[i]>1 || (!d.valid[i] && d.keys[i]!=0)) return false;
        if (i && (d.valid[i]<d.valid[i-1] || (d.valid[i]==d.valid[i-1] &&
            (!d.valid[i] || d.keys[i]<=d.keys[i-1])))) return false;
    }
    return true;
}
}

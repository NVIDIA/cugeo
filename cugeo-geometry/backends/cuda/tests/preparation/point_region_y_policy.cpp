// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_y_policy.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
namespace ydir = cugeo_geometry_cuda::preparation::point_region_y;

void expect(bool value,const char* message) {
    if (!value) throw std::runtime_error(message);
}
}

int main() {
    try {
        expect(ydir::edges_per_bin_tiers.front()==32,
               "finest density tier is not the fixed 32-edge block size");
        for (size_t i=1;i<ydir::edges_per_bin_tiers.size();++i)
            expect(ydir::edges_per_bin_tiers[i]>ydir::edges_per_bin_tiers[i-1],
                   "density tiers are not ordered finest to coarsest");
        // Measured admission floor: parts below it keep fixed ranges.
        expect(ydir::minimum_indexed_part_edges==1000000 &&
                   ydir::part_bins(999999,32)==0 && ydir::part_bins(1000000,32)==31250,
               "per-part admission floor is not exact");
        expect(ydir::part_bins(345000,32)==0,
               "a part below the measured floor was admitted");
        // Per-part bins are proportional to that part's own edge count.
        expect(ydir::minimum_part_edges(32)==256 &&
                   ydir::part_bins(255,32,0)==0 && ydir::part_bins(256,32,0)==8,
               "32-edge minimum per-part boundary is not exact");
        expect(ydir::part_bins(511,64,0)==0 && ydir::part_bins(512,64,0)==8,
               "64-edge minimum per-part boundary is not exact");
        expect(ydir::part_bins(345000,32,0)==10781 && ydir::part_bins(345000,512,0)==673,
               "per-part bin count is not proportional to edge count");
        expect(ydir::part_bins(UINT64_MAX,32)==ydir::maximum_part_bins,
               "per-part bin count is not capped");
        expect(!ydir::part_bins(UINT64_MAX,0,0) && !ydir::part_bins(0,32,0),
               "empty per-part domains were admitted");
        // sum(edges_p/e) over parts never exceeds vertices/e.
        expect(ydir::maximum_slots(1000003,32)==31250 && ydir::maximum_slots(7,0)==0,
               "slot upper bound differs");
        expect(ydir::retained_budget_divisor>=2,
               "directory may retain the whole remaining preparation room");
        std::cout<<"point-region per-part Y-directory policy passes\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}

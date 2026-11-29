// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>

namespace cugeo_geometry_cuda::cuda_cpp {

// Pair pages, classification and dense reduction share the same bounded
// device continuation policy. Whole-domain passes start with a one-launch
// progress probe and double the launches per host progress read up to this
// per-checkpoint maximum.
constexpr uint64_t kPointRegionMaxLaunchesPerCheckpoint = 64;
constexpr uint64_t kPointRegionWorkPerCheckpoint = 8192;
constexpr uint64_t kPointRegionProximityWorkQuantumScale = 64;
constexpr uint64_t kPointRegionThreadsPerBlock = 128;
constexpr uint64_t kPointRegionMaximumBlocks = 65535;
constexpr uint64_t kPointRegionMaximumSingleLaneRows =
    kPointRegionThreadsPerBlock * kPointRegionMaximumBlocks;

// DWithin's resumable exact evaluator otherwise pays one device-to-host
// control copy and stream fence per context-wide work quantum.  Both pair-page
// and dense-reduction consumers use this bounded private quantum so predicate
// progress is identical regardless of the output sink.  The branch before
// multiplication also makes the UINT64_MAX admission boundary overflow-safe.
constexpr uint64_t point_region_proximity_work_quantum(
    uint64_t configured_work) {
    if (configured_work >=
        kPointRegionWorkPerCheckpoint /
            kPointRegionProximityWorkQuantumScale)
        return kPointRegionWorkPerCheckpoint;
    return std::max<uint64_t>(1, configured_work) *
           kPointRegionProximityWorkQuantumScale;
}

constexpr uint64_t point_region_saturating_product(uint64_t left,
                                                    uint64_t right) {
    return right && left > UINT64_MAX / right ? UINT64_MAX : left * right;
}

constexpr uint64_t point_region_state_capacity_rows(uint64_t capacity_bytes,
                                                     uint64_t granularity,
                                                     uint64_t state_bytes) {
    if (!granularity || !state_bytes) return 0;
    return ((capacity_bytes / granularity) * granularity) / state_bytes;
}

// Pair cursors, classification and the dense reducer run persistent lanes
// (fragments/persistent_lanes.cuh): a lane that completes its Point claims
// the next unstarted one. Every lane advances
// concurrently, so as long as the lane count does not exceed the device's
// resident-thread capacity for the step kernel, one launch remains bounded by
// work_per_launch transitions per lane exactly as a configured tile is. The
// configured tile is the admitted floor; the resident capacity widens it,
// bounded by the Point domain, one grid of single-state threads, and the
// state rows the provider admits from memory. The nearest cursor sizes its
// query tile, one lane per query, by the same rule.
constexpr uint64_t point_region_pair_lane_rows(uint64_t point_count,
                                               uint64_t configured_tile,
                                               uint64_t resident_lanes,
                                               uint64_t capacity_rows) {
    const auto baseline = std::min(point_count, configured_tile);
    const auto wide =
        std::min({point_count, resident_lanes, capacity_rows,
                  kPointRegionMaximumSingleLaneRows});
    return std::max(baseline, wide);
}

// Warp-cooperative group traversal (fragments/point_region_group.cuh): a
// warp owns one group of at most 32 Points and splits that group's BVH, part
// and edge walk across its 32 lanes. A sparse selection forms about one group
// per Point, so sizing lanes by Points (one warp per 32 Points) would leave
// most groups queued behind a few warps. Group consumers therefore request 32
// lanes per Point, i.e. one warp per possible group, with the same resident,
// memory and grid bounds as point_region_pair_lane_rows; surplus warps observe
// the exhausted claim counter and return.
constexpr uint64_t point_region_group_lane_rows(uint64_t point_count,
                                                uint64_t configured_tile,
                                                uint64_t resident_lanes,
                                                uint64_t capacity_rows) {
    const auto baseline = std::min(point_count, configured_tile);
    const auto wide = std::min(
        {point_region_saturating_product(point_count, 32), resident_lanes,
         capacity_rows, kPointRegionMaximumSingleLaneRows});
    return std::max(baseline, wide);
}

// Lanes beyond one resident wave of the launched step kernel run as a partial
// further wave on every launch, so a lane count above one wave (`wave`: SMs x
// resident blocks x block size of that kernel) is rounded down to whole waves.
// The result never exceeds `lanes`, so the state sized for `lanes` holds it.
constexpr uint64_t point_region_whole_waves(uint64_t lanes, uint64_t wave) {
    return wave && lanes > wave ? lanes / wave * wave : lanes;
}

// Admits the persistent lane state: the wide lane count when it exceeds the
// configured tile and its allocation succeeds, otherwise the configured tile.
// Only an allocation-stage capacity failure of the optional wide state falls
// back; every other failure propagates. Returns the admitted lane count.
template <class Failure, class Allocate>
uint64_t admit_pair_lanes(uint64_t wide, uint64_t baseline,
                          decltype(Failure::status) capacity_status,
                          Allocate&& allocate) {
    if (wide > baseline) {
        try {
            allocate(wide);
            return wide;
        } catch (const Failure& failure) {
            if (failure.status != capacity_status) throw;
        }
    }
    allocate(baseline);
    return baseline;
}

// Launches between host progress checks. Pair pages need a fence only when
// the page may have filled or the domain may have finished. With a measured
// per-launch pair yield, check once the page is expected to be full; with no
// yield yet (or none recently), grow the interval geometrically so tail
// continuations and match-free stretches stop paying one fence per launch.
constexpr uint64_t point_region_pair_launch_batch(uint64_t remaining_capacity,
                                                  uint64_t yield_per_launch,
                                                  uint64_t quiet_batch,
                                                  uint64_t launch_budget) {
    if (!launch_budget) return 0;
    const auto batch =
        yield_per_launch
            ? remaining_capacity / yield_per_launch +
                  (remaining_capacity % yield_per_launch != 0)
            : quiet_batch;
    return std::clamp<uint64_t>(batch, 1, launch_budget);
}

static_assert(point_region_proximity_work_quantum(0) == 64);
static_assert(point_region_proximity_work_quantum(1) == 64);
static_assert(point_region_proximity_work_quantum(2) == 128);
static_assert(point_region_proximity_work_quantum(127) == 8128);
static_assert(point_region_proximity_work_quantum(128) == 8192);
static_assert(point_region_proximity_work_quantum(8192) == 8192);
static_assert(point_region_proximity_work_quantum(~uint64_t{0}) == 8192);
static_assert(point_region_pair_lane_rows(6000000, 4096, 218112, UINT64_MAX) ==
              218112);
static_assert(point_region_pair_lane_rows(6000000, 4096, 218112, 1000) ==
              4096);
static_assert(point_region_pair_lane_rows(200, 17, 218112, UINT64_MAX) == 200);
static_assert(point_region_pair_lane_rows(1, 1, 218112, UINT64_MAX) == 1);
static_assert(point_region_pair_lane_rows(0, 4096, 218112, UINT64_MAX) == 0);
static_assert(point_region_pair_lane_rows(20000000, 1 << 24, 218112,
                                          UINT64_MAX) == 1 << 24);
static_assert(point_region_group_lane_rows(37, 4096, 218112, UINT64_MAX) ==
              1184);
static_assert(point_region_group_lane_rows(1000, 4096, 218112, UINT64_MAX) ==
              32000);
static_assert(point_region_group_lane_rows(6000000, 4096, 218112,
                                           UINT64_MAX) == 218112);
static_assert(point_region_group_lane_rows(37, 4096, 218112, 100) == 100);
static_assert(point_region_group_lane_rows(37, 4096, 218112, 10) == 37);
static_assert(point_region_group_lane_rows(0, 4096, 218112, UINT64_MAX) == 0);
static_assert(point_region_group_lane_rows(UINT64_MAX, 1, 218112,
                                           UINT64_MAX) == 218112);
static_assert(point_region_whole_waves(65536, 54528) == 54528);
static_assert(point_region_whole_waves(1 << 20, 54528) == 1036032);
static_assert(point_region_whole_waves(54528, 54528) == 54528);
static_assert(point_region_whole_waves(32768, 54528) == 32768);
static_assert(point_region_whole_waves(4096, 3840) == 3840);
static_assert(point_region_whole_waves(4096, 0) == 4096);
static_assert(point_region_pair_launch_batch(4096, 0, 8, 64) == 8);
static_assert(point_region_pair_launch_batch(4096, 5000, 8, 64) == 1);
static_assert(point_region_pair_launch_batch(4096, 1000, 1, 64) == 5);
static_assert(point_region_pair_launch_batch(4096, 1, 1, 64) == 64);
static_assert(point_region_pair_launch_batch(4096, 0, 128, 3) == 3);
static_assert(point_region_pair_launch_batch(0, 7, 1, 64) == 1);
static_assert(point_region_pair_launch_batch(4096, 0, 1, 0) == 0);
static_assert(point_region_state_capacity_rows(20ull << 20, 2ull << 20, 80) ==
              262144);
static_assert(point_region_state_capacity_rows(UINT64_MAX, 0, 80) == 0);
static_assert(point_region_state_capacity_rows(UINT64_MAX, 1, 0) == 0);

}  // namespace cugeo_geometry_cuda::cuda_cpp

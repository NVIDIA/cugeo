// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the edge corpus of proximity_traversal_policy (the underflow-range
// generator and the kernel that evaluates the point/point, point/segment,
// ring-edge and segment-pair units on every edge case) and the subnormal
// sliver witness through both traversals.
// Does not own: main() or the host oracle checks (traversal_policy.cu), the
// membership and overflow generators (traversal_policy_membership.cu,
// traversal_policy_membership_overflow.cu) or the shared helpers
// (traversal_policy_harness.cuh).

#include "traversal_policy_harness.cuh"

namespace {

// Multiples of 2^-5 of magnitude at most 2^19: the fixed-lattice domain.
__device__ __forceinline__ double lattice_sample(uint64_t& state) {
    return double(int64_t(mix(state) % (uint64_t(1) << 25)) - (int64_t(1) << 24)) * 0x1p-5;
}

__device__ void build_edge(EdgeCase& e, uint64_t& state, unsigned regime) {
    switch (regime) {
        case 0:  // unrestricted magnitudes, including subnormal and near-overflow
            e.ax = magnitude_sample(state, -1074, 1020);
            e.ay = magnitude_sample(state, -1074, 1020);
            e.bx = magnitude_sample(state, -1074, 1020);
            e.by = magnitude_sample(state, -1074, 1020);
            e.px = magnitude_sample(state, -1074, 1020);
            e.py = magnitude_sample(state, -1074, 1020);
            break;
        case 1:  // ordinary projected-coordinate scale
            e.ax = magnitude_sample(state, -20, 24);
            e.ay = magnitude_sample(state, -20, 24);
            e.bx = magnitude_sample(state, -20, 24);
            e.by = magnitude_sample(state, -20, 24);
            e.px = magnitude_sample(state, -20, 24);
            e.py = magnitude_sample(state, -20, 24);
            break;
        case 2: {  // an exactly vertical or horizontal edge of subnormal extent,
                   // the query point level with its first endpoint, an
                   // ordinary gap
            const bool vertical = (mix(state) & 1) != 0;
            const double extent = ldexp(1., -1074 + int(mix(state) % 40));
            const double gap = signed_uniform(state) * 0.49;
            e.ax = 0.; e.ay = 0.;
            e.bx = vertical ? 0. : extent;
            e.by = vertical ? extent : 0.;
            e.px = vertical ? gap : 0.;
            e.py = vertical ? 0. : gap;
            break;
        }
        case 3: {  // both extents in the underflow band, arbitrary query point
            e.ax = magnitude_sample(state, -30, 30);
            e.ay = magnitude_sample(state, -30, 30);
            e.bx = e.ax + magnitude_sample(state, -1074, -520);
            e.by = e.ay + magnitude_sample(state, -1074, -520);
            e.px = magnitude_sample(state, -30, 30);
            e.py = magnitude_sample(state, -30, 30);
            break;
        }
        case 4:  // everything at the subnormal floor
            e.ax = magnitude_sample(state, -1074, -1000);
            e.ay = magnitude_sample(state, -1074, -1000);
            e.bx = magnitude_sample(state, -1074, -1000);
            e.by = magnitude_sample(state, -1074, -1000);
            e.px = magnitude_sample(state, -1074, -1000);
            e.py = magnitude_sample(state, -1074, -1000);
            break;
        case 5:  // products overflow to infinity
            e.ax = magnitude_sample(state, 990, 1023);
            e.ay = magnitude_sample(state, 990, 1023);
            e.bx = magnitude_sample(state, 990, 1023);
            e.by = magnitude_sample(state, 990, 1023);
            e.px = magnitude_sample(state, 990, 1023);
            e.py = magnitude_sample(state, 990, 1023);
            break;
        case 6:  // mixed extreme scales
            e.ax = magnitude_sample(state, -1000, -900);
            e.ay = magnitude_sample(state, 900, 1000);
            e.bx = magnitude_sample(state, -1000, -900);
            e.by = magnitude_sample(state, 900, 1000);
            e.px = magnitude_sample(state, -60, 60);
            e.py = magnitude_sample(state, -60, 60);
            break;
        case 8: {  // an axis-aligned edge at ordinary scale and a query point
                   // beside its interior at a gap whose square is subnormal
            const bool vertical = (mix(state) & 1) != 0;
            const double from = magnitude_sample(state, -8, 8);
            const double length = ldexp(1. + 0.5 * signed_uniform(state), int(mix(state) % 8));
            const double level = magnitude_sample(state, -8, 8);
            const double along = from + length * (0.05 + 0.9 * (0.5 + 0.5 * signed_uniform(state)));
            const double gap = magnitude_sample(state, -1074, -500);
            e.ax = vertical ? level : from; e.ay = vertical ? from : level;
            e.bx = vertical ? level : from + length; e.by = vertical ? from + length : level;
            e.px = vertical ? level + gap : along; e.py = vertical ? along : level + gap;
            break;
        }
        case 9:  // the fixed lattice
            e.ax = lattice_sample(state);
            e.ay = lattice_sample(state);
            e.bx = (mix(state) & 3) ? lattice_sample(state) : e.ax;
            e.by = lattice_sample(state);
            e.px = lattice_sample(state);
            e.py = (mix(state) & 3) ? lattice_sample(state) : e.ay;
            break;
        default: {  // repeated and axis-coincident endpoints at ordinary scale
            e.ax = magnitude_sample(state, -8, 8);
            e.ay = magnitude_sample(state, -8, 8);
            const uint64_t kind = mix(state) % 3;
            e.bx = (kind == 0 || kind == 1) ? e.ax : magnitude_sample(state, -8, 8);
            e.by = (kind == 0 || kind == 2) ? e.ay : magnitude_sample(state, -8, 8);
            e.px = magnitude_sample(state, -8, 8);
            e.py = magnitude_sample(state, -8, 8);
            break;
        }
    }
}

}  // namespace

// Case i draws regime i % kEdgeRegimes.
__global__ void generate_underflow_edges(EdgeCase* cases, unsigned count, uint64_t seed) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint64_t state = seed ^ (uint64_t(i) * 0xbf58476d1ce4e5b9ULL);
    if (!state) state = 1;
    for (unsigned k = 0; k < 4; ++k) mix(state);
    EdgeCase e{};
    build_edge(e, state, i % kEdgeRegimes);
    pair_point(e, state);
    cases[i] = e;
}

__global__ void evaluate_edges(const EdgeCase* cases, EdgeResult* results, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const EdgeCase e = cases[i];
    const double inf = __longlong_as_double(0x7ff0000000000000ULL);
    EdgeResult r{inf, inf, 0., 0., 0, 0};
    cugeo_geometry_cuda::proximity::point_metric(r.point, e.px, e.py, e.ax, e.ay);
    cugeo_geometry_cuda::proximity::segment_metric(r.segment, e.px, e.py, e.ax, e.ay, e.bx, e.by);
    r.pair = cugeo_geometry_cuda::distance::detail::segment_pair(e.ax, e.ay, e.bx, e.by, e.px, e.py, e.qx, e.qy);
    r.reversed =
        cugeo_geometry_cuda::distance::detail::segment_pair(e.px, e.py, e.qx, e.qy, e.ax, e.ay, e.bx, e.by);
    const auto m = cugeo_geometry_cuda::proximity::membership_edge(e.px, e.py, e.ax, e.ay, e.bx, e.by);
    r.crossing = m.crossing;
    r.boundary = m.boundary;
    results[i] = r;
}

// The subnormal sliver ring through both traversals: a query point above the
// sliver's y extent, so membership skips every edge and the metric alone
// decides the answer.
__global__ void verify_underflow_witness(int* failure) {
    const double subnormal = 0x1p-1074;
    double coordinates[] = {
        0, 0, 0, 0,
        0, subnormal, 0, 0,
        subnormal, subnormal, 0, 0,
        subnormal, 0, 0, 0,
        0, 0, 0, 0,
    };
    uint64_t rows[] = {0, 1}, parts[] = {0, 1}, rings[] = {0, 5};
    cugeo_geometry_cuda_rt_zones sliver{};
    sliver.coordinates = coordinates;
    sliver.row_parts = rows;
    sliver.part_rings = parts;
    sliver.ring_coordinates = rings;
    sliver.rows = 1; sliver.parts = 1; sliver.rings = 1; sliver.vertices = 5;

    // The nearest sliver point is (0, 2^-1074), within 2^-1074 of the origin.
    const double qx = .25, qy = .5;
    const double truth = sqrt(qx * qx + qy * qy);
    cugeo_geometry_cuda::proximity::RegionState nearest{};
    nearest.best = __longlong_as_double(0x7ff0000000000000ULL);
    expect(exact(nearest, sliver, qx, qy) == 1, 52, failure);
    expect(near(nearest.best, truth, 1.), 53, failure);

    cugeo_geometry_cuda::proximity::RegionState within{};
    expect(dwithin(within, sliver, qx, qy, .1) == 0, 54, failure);
    cugeo_geometry_cuda::proximity::RegionState hit{};
    expect(dwithin(hit, sliver, qx, qy, 1.) == 1, 55, failure);
}

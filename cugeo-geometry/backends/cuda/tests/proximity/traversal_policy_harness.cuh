// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: device helpers shared by the proximity_traversal_policy translation
// units (failure recording, the DWithin and exact-distance traversal drivers,
// the random corpus generators, the edge, ring and closure-demand records) and
// the declarations of the kernels that main() in traversal_policy.cu launches
// from the other units.
// Does not own: any check or kernel body (the .cu units), or the membership
// helpers (traversal_policy_membership.cuh).
#pragma once
#include "../../src/runtime/runtime.h"

#include "geometry/distance.cuh"
#include "geometry/proximity.cuh"
#include "geometry/proximity_index.cuh"

#include <cuda_runtime.h>

#include <cuda/std/cmath>
#include <cuda/std/limits>

#include <cfloat>
#include <cstdint>

namespace {

__device__ void expect(bool condition, int code, int* failure) {
    if (!condition && !*failure) *failure = code;
}

template <class Regions>
__device__ int dwithin(cugeo_geometry_cuda::proximity::RegionState& state,
                       const Regions& regions, double px, double py,
                       double radius) {
    int status = -1;
    for (unsigned step = 0; step < 128 && status == -1; ++step)
        status = cugeo_geometry_cuda::proximity::step(state, regions, px, py, radius);
    return status;
}

template <class Regions>
__device__ int exact(cugeo_geometry_cuda::proximity::RegionState& state,
                     const Regions& regions, double px, double py) {
    int status = -1;
    for (unsigned step = 0; step < 128 && status == -1; ++step)
        status = cugeo_geometry_cuda::proximity::distance_step(state, regions, px, py);
    return status;
}

// <cmath>'s nextafter is host-only under nvcc; libcu++ supplies a device one,
// which also gets the negative side right without a hand-rolled bit step.
__device__ __forceinline__ double lower_neighbor(double value) {
    return cuda::std::nextafter(value, -cuda::std::numeric_limits<double>::infinity());
}

__device__ __forceinline__ double upper_neighbor(double value) {
    return cuda::std::nextafter(value, cuda::std::numeric_limits<double>::infinity());
}

__device__ __forceinline__ uint64_t mix(uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

__device__ __forceinline__ double uniform(uint64_t& state) {
    return double(mix(state) >> 11) * 0x1p-53;
}

__device__ __forceinline__ double signed_uniform(uint64_t& state) {
    return 2. * uniform(state) - 1.;
}

// A signed double with a uniformly chosen binary exponent, so the corpus
// reaches the subnormal floor and the overflow ceiling rather than clustering
// around one.
__device__ __forceinline__ double magnitude_sample(uint64_t& state, int lowest, int highest) {
    const int exponent = lowest + int(mix(state) % (uint64_t)(highest - lowest + 1));
    double significand = signed_uniform(state);
    const uint64_t shape = mix(state) & 7;
    if (shape == 0) significand = 0.;
    else if (shape == 1) significand = (mix(state) & 1) ? 1. : -1.;
    return ldexp(significand, exponent);
}

// Within the candidate bound 2^-48 E + 2^-511 of `expected`, for an extent
// bound `extent`, and positive.
__device__ __forceinline__ bool near(double value, double expected, double extent) {
    return value > 0. && fabs(value - expected) <= 0x1p-48 * extent + 0x1p-511;
}

}  // namespace

// The records the kernels of the four translation units exchange, outside the
// anonymous namespace so one type crosses them.

// One edge case: P against the edge A->B (U0 against A, U1, U2), and the
// segment pair [A, B] x [P, Q] (U3).
struct EdgeCase { double px, py, ax, ay, bx, by, qx, qy; };

// The units' outputs for one EdgeCase, each accumulator started at +inf so a
// candidate that leaves it unchanged reads back +inf (U3 returns NaN there).
struct EdgeResult {
    double point, segment, pair, reversed;
    int crossing, boundary;
};

// A closed ring of up to eight vertices and a query point.
struct RingCase {
    double x[9], y[9];
    int vertices;  // including the closing vertex
    double px, py;
};

struct RingResult {
    long long winding;
    int boundary;
};

// One distance::rows evaluation: row left_row of `left` against row
// right_row of `right`, with the goal {stop, prune}; both sides' evaluation
// failure sink is the case's ClosureResult::failed.
struct ClosureCase {
    cugeo_geometry_cuda::distance::Side left, right;
    uint64_t left_row, right_row;
    double stop, prune;
};

// The value and whether the evaluation failure was raised; `failed` starts
// false.
struct ClosureResult {
    double value;
    bool failed;
};

namespace {

constexpr unsigned kEdgeFamilies = 3;  // underflow, membership, overflow generators
constexpr unsigned kEdgeRegimes = 10;

// Second segment endpoint for the U3 pair [A, B] x [P, Q]: touching at B, a
// translate of A->B through P, the rounded extension of A->B beyond B, or the
// rounded reflection of P through A.
__device__ __forceinline__ void pair_point(EdgeCase& e, uint64_t& state) {
    switch (mix(state) % 4) {
        case 0: e.qx = e.bx; e.qy = e.by; break;
        case 1: e.qx = e.px + (e.bx - e.ax); e.qy = e.py + (e.by - e.ay); break;
        case 2: e.qx = e.ax + 2. * (e.bx - e.ax); e.qy = e.ay + 2. * (e.by - e.ay); break;
        default: e.qx = 2. * e.ax - e.px; e.qy = 2. * e.ay - e.py; break;
    }
}

}  // namespace

__global__ void verify_underflow_witness(int* failure);
__global__ void generate_underflow_edges(EdgeCase* cases, unsigned count, uint64_t seed);
__global__ void generate_membership_edges(EdgeCase* cases, unsigned count, uint64_t seed);
__global__ void generate_overflow_edges(EdgeCase* cases, unsigned count, uint64_t seed);
__global__ void evaluate_edges(const EdgeCase* cases, EdgeResult* results, unsigned count);
__global__ void generate_rings(RingCase* cases, unsigned count, uint64_t seed);
__global__ void locate_rings(const RingCase* cases, RingResult* results, unsigned count);
__global__ void verify_membership_witness(int* failure);
__global__ void verify_membership_structures(int* failure, unsigned long long* hard);
__global__ void verify_membership_parity(int* failure, unsigned long long* counters,
                                         unsigned cases_per_thread);
__global__ void verify_membership_overflow_parity(int* failure, unsigned long long* counters,
                                                  unsigned cases_per_thread);
__global__ void verify_membership_overflow_witness(int* failure);
__global__ void evaluate_closure(const ClosureCase* cases, ClosureResult* results);
__global__ void evaluate_certain(const double* o, const double* b, uint8_t* accepted,
                                 unsigned count);

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the membership-scan helpers shared by the membership checks: the
// explicit ring scan over the shipped edge unit, the predicate that marks an
// edge whose rounded orientation terms leave the normal range, and the
// small-integer ring corpus of the dyadic rescaling parity oracles.
// Does not own: the checks themselves (traversal_policy_membership.cu,
// traversal_policy_membership_overflow.cu) or the generic harness
// (traversal_policy_harness.cuh).
#pragma once

#include "traversal_policy_harness.cuh"

namespace {

struct Membership { long long winding; bool boundary; };

// The ring membership scan over an explicit vertex list: every edge's
// contribution, summed.
__device__ Membership ring_membership(const double* xs, const double* ys, int vertices,
                                      double px, double py) {
    Membership result{0, false};
    for (int edge = 0; edge + 1 < vertices; ++edge) {
        const cugeo_geometry_cuda::proximity::MembershipEdge step = cugeo_geometry_cuda::proximity::membership_edge(
            px, py, xs[edge], ys[edge], xs[edge + 1], ys[edge + 1]);
        if (step.boundary) { result.boundary = true; return result; }
        result.winding += step.crossing;
    }
    return result;
}

// Whether the rounded orientation terms (B - A).x * (P - A).y and
// (B - A).y * (P - A).x of an edge whose closed y-range holds P leave the
// normal range: a difference or product overflows, or a product of nonzero
// factors falls below DBL_MIN. These are the edges a rounded orientation
// sign can misjudge.
__device__ bool hard_edge(double px, double py, double ax, double ay, double bx, double by) {
    if (!((ay <= py && py <= by) || (by <= py && py <= ay))) return false;
    const double ex = bx - ax, ey = by - ay, sx = px - ax, sy = py - ay;
    const double first = ex * sy, second = ey * sx;
    if (!isfinite(ex) || !isfinite(ey) || !isfinite(sx) || !isfinite(sy)) return true;
    if (!isfinite(first) || !isfinite(second)) return true;
    return (ex != 0. && sy != 0. && fabs(first) < DBL_MIN) ||
           (ey != 0. && sx != 0. && fabs(second) < DBL_MIN);
}

// ---------------------------------------------------------------------------
// Dyadic rescaling parity oracle.
//
// (x,y) -> (x*2^a, y*2^b) is a homeomorphism of the plane, so it preserves
// inside, outside and boundary exactly. On rings whose coordinates are small
// integers every difference and product in the determinant is exact, so the
// unscaled integer evaluation is ground truth; scaling one axis into the
// subnormal or saturated range is what a rounded orientation sign misjudges.
// ---------------------------------------------------------------------------

__device__ __forceinline__ double integer_sample(uint64_t& state, int bound) {
    return double(int(mix(state) % (uint64_t)(2 * bound + 1)) - bound);
}

// A closed ring of up to eight integer vertices, wound either way, with a query
// point drawn from the classifications that matter: interior-ish, exactly a
// vertex, exactly a vertex's y (the half-open interval's hinge), an edge
// midpoint, and off the ring. Every coordinate is a small signed integer, so
// every difference and product in the determinant is exact.
struct IntegerRing { double x[9], y[9]; int vertices; double qx, qy; };

__device__ void build_integer_ring(IntegerRing& r, uint64_t& state) {
    const int vertices = 4 + int(mix(state) % 5);
    r.vertices = vertices;
    double* ix = r.x;
    double* iy = r.y;
    const int bound = 1 << (1 + int(mix(state) % 12));
    for (int v = 0; v < vertices; ++v) {
        ix[v] = integer_sample(state, bound);
        iy[v] = integer_sample(state, bound);
    }
    ix[vertices] = ix[0];
    iy[vertices] = iy[0];
    if (mix(state) & 1) {  // reverse the winding
        for (int v = 0; v < (vertices + 1) / 2; ++v) {
            double tx = ix[v]; ix[v] = ix[vertices - v]; ix[vertices - v] = tx;
            double ty = iy[v]; iy[v] = iy[vertices - v]; iy[vertices - v] = ty;
        }
    }

    double qx = 0, qy = 0;
    const unsigned kind = unsigned(mix(state) % 6);
    const int pick = int(mix(state) % (uint64_t)vertices);
    switch (kind) {
        case 0: qx = integer_sample(state, bound); qy = integer_sample(state, bound); break;
        case 1: qx = ix[pick]; qy = iy[pick]; break;
        case 2: qx = integer_sample(state, bound); qy = iy[pick]; break;
        case 3: qx = ix[pick]; qy = integer_sample(state, bound); break;
        case 4: {  // an edge's doubled midpoint, so the whole case stays integral
            const int next = (pick + 1) % vertices;
            for (int v = 0; v <= vertices; ++v) { ix[v] *= 2.; iy[v] *= 2.; }
            qx = ix[pick] + (ix[next] - ix[pick]) * .5;
            qy = iy[pick] + (iy[next] - iy[pick]) * .5;
            break;
        }
        default: qx = integer_sample(state, 2 * bound); qy = integer_sample(state, 2 * bound); break;
    }
    r.qx = qx;
    r.qy = qy;
}

}  // namespace

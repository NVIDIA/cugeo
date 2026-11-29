// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the saturated-range membership checks of proximity_traversal_policy:
// the witnesses with their non-finite-input coverage, the upward dyadic
// rescaling parity oracle and the saturated-range edge generator.
// Does not own: the subnormal-range checks (traversal_policy_membership.cu),
// the shared membership helpers (traversal_policy_membership.cuh) or main()
// (traversal_policy.cu).

#include "traversal_policy_membership.cuh"

// ---------------------------------------------------------------------------
// The parity oracle aimed at the top of the exponent range. Scaling up is the
// same homeomorphism and is equally exact on these coordinates -- a whole
// integer below 2^15 shifted by at most 1009 binary orders keeps its
// significand and stays finite -- so the unscaled integer ring is still ground
// truth. Once the two shifts sum past 1024 every nonzero orientation term
// saturates to an infinity.
// ---------------------------------------------------------------------------

__global__ void verify_membership_overflow_parity(int* failure, unsigned long long* counters,
                                                  unsigned cases_per_thread) {
    const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t state = 0x8ebc6af09c88c6e3ULL ^ (uint64_t(lane) * 0xd6e8feb86659fd93ULL);
    if (!state) state = 1;
    for (unsigned i = 0; i < 4; ++i) mix(state);
    unsigned long long checked = 0, saturating = 0;

    for (unsigned c = 0; c < cases_per_thread; ++c) {
        IntegerRing ring{};
        build_integer_ring(ring, state);
        const int vertices = ring.vertices;
        double* ix = ring.x;
        double* iy = ring.y;
        const double qx = ring.qx, qy = ring.qy;

        const Membership truth = ring_membership(ix, iy, vertices + 1, qx, qy);

        // Three shift regimes. The first two saturate the products while every
        // coordinate difference stays finite; the third pushes the coordinates
        // themselves to within one binary order of DBL_MAX, so the signed
        // differences overflow before either product runs. Coordinates here are
        // at most 2^14 in magnitude, so 1009 is the largest shift that keeps
        // every vertex finite.
        int shift_x = 0, shift_y = 0;
        const unsigned regime = unsigned(mix(state) % 3);
        if (regime == 2) {
            shift_x = 1008 + int(mix(state) % 2);
            shift_y = 1008 + int(mix(state) % 2);
        } else {
            shift_x = 520 + int(mix(state) % 481);
            shift_y = 560 + int(mix(state) % 441);
        }
        if (mix(state) & 1) { const int swap = shift_x; shift_x = shift_y; shift_y = swap; }

        double sx[9], sy[9];
        for (int v = 0; v <= vertices; ++v) {
            sx[v] = ldexp(ix[v], shift_x);
            sy[v] = ldexp(iy[v], shift_y);
            expect(isfinite(sx[v]) && isfinite(sy[v]), 96, failure);
        }
        const double spx = ldexp(qx, shift_x);
        const double spy = ldexp(qy, shift_y);

        const Membership scaled = ring_membership(sx, sy, vertices + 1, spx, spy);

        expect(scaled.boundary == truth.boundary, 94, failure);
        expect(scaled.boundary || scaled.winding == truth.winding, 95, failure);
        ++checked;
        for (int edge = 0; edge < vertices; ++edge)
            if (hard_edge(spx, spy, sx[edge], sy[edge], sx[edge + 1], sy[edge + 1])) {
                ++saturating;
                break;
            }
    }
    atomicAdd(&counters[0], checked);
    atomicAdd(&counters[1], saturating);
}

// Saturated-range witnesses and the non-finite placements of every edge
// coordinate.
__global__ void verify_membership_overflow_witness(int* failure) {
    const double inf = __longlong_as_double(0x7ff0000000000000ULL);
    const double quiet = __longlong_as_double(0x7ff8000000000000ULL);

    // The edge (0,0)-(1e308,1e308) with the query point at (1e307, 5e307):
    // both orientation terms overflow, the point is left of this upward edge
    // and owes exactly one crossing.
    const cugeo_geometry_cuda::proximity::MembershipEdge left =
        cugeo_geometry_cuda::proximity::membership_edge(1e307, 5e307, 0., 0., 1e308, 1e308);
    expect(!left.boundary && left.crossing == 1, 161, failure);
    // Mirrored across the edge: no crossing.
    const cugeo_geometry_cuda::proximity::MembershipEdge right =
        cugeo_geometry_cuda::proximity::membership_edge(5e307, 1e307, 0., 0., 1e308, 1e308);
    expect(!right.boundary && right.crossing == 0, 163, failure);
    // A point on the edge is a boundary point.
    expect(cugeo_geometry_cuda::proximity::membership_edge(5e307, 5e307, 0., 0., 1e308, 1e308).boundary,
           164, failure);

    // The half-open hinge at a vertex: at py == ay the lower end counts, at
    // py == by the upper end belongs to the next edge.
    const cugeo_geometry_cuda::proximity::MembershipEdge low_right =
        cugeo_geometry_cuda::proximity::membership_edge(1e307, 0., 0., 0., 1e308, 1e308);
    expect(!low_right.boundary && low_right.crossing == 0, 165, failure);
    const cugeo_geometry_cuda::proximity::MembershipEdge low_left =
        cugeo_geometry_cuda::proximity::membership_edge(-1e307, 0., 0., 0., 1e308, 1e308);
    expect(!low_left.boundary && low_left.crossing == 1, 166, failure);
    const cugeo_geometry_cuda::proximity::MembershipEdge high =
        cugeo_geometry_cuda::proximity::membership_edge(1e307, 1e308, 0., 0., 1e308, 1e308);
    expect(!high.boundary && high.crossing == 0, 167, failure);

    // The coordinate differences themselves overflow: the edge spans (-M,-M)
    // to (M,M) and the point (M,0) is right of it, (-M,0) left of it.
    const double M = 1.7e308;
    const cugeo_geometry_cuda::proximity::MembershipEdge spanning =
        cugeo_geometry_cuda::proximity::membership_edge(M, 0., -M, -M, M, M);
    expect(!spanning.boundary && spanning.crossing == 0, 176, failure);
    const cugeo_geometry_cuda::proximity::MembershipEdge spanning_left =
        cugeo_geometry_cuda::proximity::membership_edge(-M, 0., -M, -M, M, M);
    expect(!spanning_left.boundary && spanning_left.crossing == 1, 177, failure);

    // Non-finite coordinates are valid payloads. An edge reading one
    // contributes no crossing; P is a boundary point only when it equals an
    // endpoint (IEEE) of an edge of two distinct endpoints and no coordinate
    // is NaN.
    const double exotic[4] = {inf, -inf, quiet, -quiet};
    const double ordinary[4] = {0., 1., -1., 1e308};
    for (unsigned slot = 0; slot < 6; ++slot)
        for (unsigned which = 0; which < 4; ++which)
            for (unsigned fill = 0; fill < 4; ++fill)
                for (unsigned equal = 0; equal < 2; ++equal) {
                    double c[6] = {ordinary[fill], ordinary[(fill + 1) % 4],
                                   -ordinary[(fill + 2) % 4], -ordinary[(fill + 3) % 4],
                                   ordinary[(fill + 2) % 4], ordinary[(fill + 3) % 4]};
                    c[slot] = exotic[which];
                    if (equal) { c[0] = c[2]; c[1] = c[3]; }
                    const bool in_range =
                        (c[3] <= c[1] && c[1] <= c[5]) || (c[5] <= c[1] && c[1] <= c[3]);
                    bool nan = false;
                    for (double v : c) nan = nan || isnan(v);
                    const bool vertex =
                        (c[0] == c[2] && c[1] == c[3]) || (c[0] == c[4] && c[1] == c[5]);
                    const bool distinct = !(c[2] == c[4] && c[3] == c[5]);
                    const cugeo_geometry_cuda::proximity::MembershipEdge live =
                        cugeo_geometry_cuda::proximity::membership_edge(c[0], c[1], c[2], c[3], c[4], c[5]);
                    expect(live.crossing == 0 &&
                               live.boundary == (in_range && !nan && vertex && distinct),
                           170, failure);
                }

    // A shell with a hole at a scale where every determinant term saturates.
    // Membership is read directly off each ring, in both windings, and must
    // match the same rings at unit scale: a dyadic shift is a homeomorphism.
    const double shell[5][2] = {{0, 0}, {8, 0}, {8, 8}, {0, 8}, {0, 0}};
    const double hole[5][2] = {{2, 2}, {6, 2}, {6, 6}, {2, 6}, {2, 2}};
    // Interior of the shell and outside the hole, inside the hole, outside
    // both, on a shell edge and on a shell vertex.
    const double probes[5][2] = {{1, 1}, {4, 4}, {9, 4}, {0, 4}, {8, 8}};
    for (unsigned reversed = 0; reversed < 2; ++reversed) {
        double ux[2][5], uy[2][5], sx[2][5], sy[2][5];
        for (unsigned ring = 0; ring < 2; ++ring)
            for (unsigned v = 0; v < 5; ++v) {
                const double* vertex = (ring == 0) ? shell[reversed ? 4 - v : v]
                                                   : hole[reversed ? 4 - v : v];
                ux[ring][v] = vertex[0];
                uy[ring][v] = vertex[1];
                sx[ring][v] = ldexp(vertex[0], 1000);
                sy[ring][v] = ldexp(vertex[1], 1000);
            }
        for (unsigned p = 0; p < 5; ++p) {
            const double px = ldexp(probes[p][0], 1000), py = ldexp(probes[p][1], 1000);
            for (unsigned ring = 0; ring < 2; ++ring) {
                const Membership truth =
                    ring_membership(ux[ring], uy[ring], 5, probes[p][0], probes[p][1]);
                const Membership scaled =
                    ring_membership(sx[ring], sy[ring], 5, px, py);
                expect(scaled.boundary == truth.boundary, 178, failure);
                expect(scaled.boundary || scaled.winding == truth.winding, 179, failure);
            }
        }
    }

    // The same region through the traversal. The interior probe publishes
    // zero; the probe in the hole lies 2^1001 from it and the probe outside
    // the shell 2^1000, each measured within the candidate bound, here far
    // below 2^-40 of the distance.
    double coordinates[10 * 4];
    for (unsigned v = 0; v < 10; ++v) {
        const double* vertex = (v < 5) ? shell[v] : hole[v - 5];
        coordinates[4 * v + 0] = ldexp(vertex[0], 1000);
        coordinates[4 * v + 1] = ldexp(vertex[1], 1000);
        coordinates[4 * v + 2] = 0;
        coordinates[4 * v + 3] = 0;
    }
    uint64_t rows[] = {0, 1}, parts[] = {0, 2}, rings[] = {0, 5, 10};
    cugeo_geometry_cuda_rt_zones region{};
    region.coordinates = coordinates;
    region.row_parts = rows;
    region.part_rings = parts;
    region.ring_coordinates = rings;
    region.rows = 1; region.parts = 1; region.rings = 2; region.vertices = 10;
    const double distances[3] = {0., ldexp(1., 1001), ldexp(1., 1000)};
    for (unsigned p = 0; p < 3; ++p) {
        const double px = ldexp(probes[p][0], 1000), py = ldexp(probes[p][1], 1000);
        cugeo_geometry_cuda::proximity::RegionState state{};
        state.best = inf;
        expect(exact(state, region, px, py) == 1, 185, failure);
        expect(p == 0 ? state.best == 0. && !signbit(state.best)
                      : fabs(state.best - distances[p]) <= 0x1p-40 * distances[p],
               186 + int(p), failure);
    }
}

namespace {

// Edges at the top of the exponent range, with non-finite placements, the
// query point in the edge's closed y-range.
__device__ void build_overflow_edge(EdgeCase& e, uint64_t& state, unsigned regime) {
    switch (regime) {
        case 0:  // the lane's witness family: a long edge reaching DBL_MAX
            e.ax = 0.; e.ay = 0.;
            e.bx = magnitude_sample(state, 1000, 1023);
            e.by = magnitude_sample(state, 1000, 1023);
            e.px = magnitude_sample(state, 1000, 1023);
            break;
        case 1:  // everything at the top of the exponent range
            e.ax = magnitude_sample(state, 1010, 1023);
            e.ay = magnitude_sample(state, 1010, 1023);
            e.bx = magnitude_sample(state, 1010, 1023);
            e.by = magnitude_sample(state, 1010, 1023);
            e.px = magnitude_sample(state, 1010, 1023);
            break;
        case 2:  // opposite-signed extremes, so the differences overflow first
            e.ax = -fabs(magnitude_sample(state, 1021, 1023));
            e.ay = -fabs(magnitude_sample(state, 1021, 1023));
            e.bx = fabs(magnitude_sample(state, 1021, 1023));
            e.by = fabs(magnitude_sample(state, 1021, 1023));
            e.px = magnitude_sample(state, 1021, 1023);
            break;
        case 3:  // one axis huge against an ordinary other, so only one term saturates
            e.ax = magnitude_sample(state, 1000, 1023);
            e.ay = magnitude_sample(state, -4, 4);
            e.bx = magnitude_sample(state, 1000, 1023);
            e.by = magnitude_sample(state, -4, 4);
            e.px = magnitude_sample(state, 1000, 1023);
            break;
        case 4: {  // a non-finite input coordinate
            e.ax = magnitude_sample(state, -8, 8);
            e.ay = magnitude_sample(state, -8, 8);
            e.bx = magnitude_sample(state, -8, 8);
            e.by = magnitude_sample(state, -8, 8);
            e.px = magnitude_sample(state, -8, 8);
            const double exotic[4] = {__longlong_as_double(0x7ff0000000000000ULL),
                                      __longlong_as_double(0xfff0000000000000ULL),
                                      __longlong_as_double(0x7ff8000000000000ULL),
                                      __longlong_as_double(0xfff8000000000000ULL)};
            const double value = exotic[mix(state) % 4];
            switch (mix(state) % 5) {
                case 0: e.px = value; break;
                case 1: e.ax = value; break;
                case 2: e.ay = value; break;
                case 3: e.bx = value; break;
                default: e.by = value; break;
            }
            break;
        }
        case 5:  // unrestricted, so the corpus spans the whole range
            e.ax = magnitude_sample(state, -1074, 1023);
            e.ay = magnitude_sample(state, -1074, 1023);
            e.bx = magnitude_sample(state, -1074, 1023);
            e.by = magnitude_sample(state, -1074, 1023);
            e.px = magnitude_sample(state, -1074, 1023);
            break;
        case 6:  // ordinary projected-coordinate scale
            e.ax = magnitude_sample(state, -20, 24);
            e.ay = magnitude_sample(state, -20, 24);
            e.bx = magnitude_sample(state, -20, 24);
            e.by = magnitude_sample(state, -20, 24);
            e.px = magnitude_sample(state, -20, 24);
            break;
        default: {  // repeated and axis-coincident endpoints at extreme scale
            e.ax = magnitude_sample(state, 1015, 1023);
            e.ay = magnitude_sample(state, 1015, 1023);
            const uint64_t kind = mix(state) % 3;
            e.bx = (kind == 0 || kind == 1) ? e.ax : magnitude_sample(state, 1015, 1023);
            e.by = (kind == 0 || kind == 2) ? e.ay : magnitude_sample(state, 1015, 1023);
            e.px = magnitude_sample(state, 1015, 1023);
            break;
        }
    }
    const double lo = fmin(e.ay, e.by), hi = fmax(e.ay, e.by);
    switch (mix(state) % 6) {
        case 0: e.py = lo; break;
        case 1: e.py = hi; break;
        case 2: e.py = lower_neighbor(hi); break;
        case 3: e.py = upper_neighbor(lo); break;
        case 4: e.py = fmin(hi, fmax(lo, lo + (hi - lo) * uniform(state))); break;
        default: e.py = magnitude_sample(state, -1074, 1023); break;
    }
}

}  // namespace

// Case i draws regime i % kEdgeRegimes.
__global__ void generate_overflow_edges(EdgeCase* cases, unsigned count, uint64_t seed) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint64_t state = seed ^ (uint64_t(i) * 0x9e3779b97f4a7c15ULL);
    if (!state) state = 1;
    for (unsigned k = 0; k < 4; ++k) mix(state);
    EdgeCase e{};
    build_overflow_edge(e, state, i % kEdgeRegimes);
    pair_point(e, state);
    cases[i] = e;
}

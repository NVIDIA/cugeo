// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the subnormal-range membership checks of proximity_traversal_policy:
// the sliver witness, the multipart structure checks, the dyadic rescaling
// parity oracle into the subnormal range, the membership edge generator and
// the random ring corpus the host grades against exact rationals.
// Does not own: the saturated-range checks
// (traversal_policy_membership_overflow.cu), the shared membership helpers
// (traversal_policy_membership.cuh) or main() (traversal_policy.cu).

#include "traversal_policy_membership.cuh"

__global__ void verify_membership_witness(int* failure) {
    const double unit = 0x1p-1074;

    // A ring edge one subnormal unit tall at the origin and a query point a
    // quarter unit away in x, level with the edge's first endpoint: right of
    // the upward edge, so no crossing and no boundary. Both orientation terms
    // round to zero here.
    const cugeo_geometry_cuda::proximity::MembershipEdge right =
        cugeo_geometry_cuda::proximity::membership_edge(.25, 0., 0., 0., 0., unit);
    expect(!right.boundary && right.crossing == 0, 71, failure);
    // Mirrored, left of it: exactly one crossing.
    const cugeo_geometry_cuda::proximity::MembershipEdge mirrored =
        cugeo_geometry_cuda::proximity::membership_edge(-.25, 0., 0., 0., 0., unit);
    expect(!mirrored.boundary && mirrored.crossing == 1, 72, failure);
    expect(!cugeo_geometry_cuda::proximity::membership_edge(.5, 0., 0., 0., 0., unit).boundary, 74, failure);
    expect(cugeo_geometry_cuda::proximity::membership_edge(0., 0., 0., 0., 0., unit).boundary, 75, failure);

    // The same sliver as a closed ring, through both traversals.
    double coordinates[] = {
        0, 0, 0, 0,
        0, unit, 0, 0,
        unit, unit, 0, 0,
        unit, 0, 0, 0,
        0, 0, 0, 0,
    };
    uint64_t rows[] = {0, 1}, parts[] = {0, 1}, rings[] = {0, 5};
    cugeo_geometry_cuda_rt_zones sliver{};
    sliver.coordinates = coordinates;
    sliver.row_parts = rows;
    sliver.part_rings = parts;
    sliver.ring_coordinates = rings;
    sliver.rows = 1; sliver.parts = 1; sliver.rings = 1; sliver.vertices = 5;

    cugeo_geometry_cuda::proximity::RegionState nearest{};
    nearest.best = __longlong_as_double(0x7ff0000000000000ULL);
    expect(exact(nearest, sliver, .25, 0.) == 1 && near(nearest.best, .25, .25), 77, failure);
    cugeo_geometry_cuda::proximity::RegionState within{};
    expect(dwithin(within, sliver, .25, 0., .1) == 0, 78, failure);
    cugeo_geometry_cuda::proximity::RegionState hit{};
    expect(dwithin(hit, sliver, .25, 0., .5) == 1, 79, failure);

    // A point on the sliver is at distance +0.
    cugeo_geometry_cuda::proximity::RegionState on_ring{};
    on_ring.best = __longlong_as_double(0x7ff0000000000000ULL);
    expect(exact(on_ring, sliver, 0., 0.) == 1 && on_ring.best == 0. && !signbit(on_ring.best),
           80, failure);

    // The sliver shifted so the query point's x lies inside the ring's x
    // span: still outside.
    double shifted[] = {
        -unit, 0, 0, 0,
        -unit, unit, 0, 0,
        unit, unit, 0, 0,
        unit, 0, 0, 0,
        -unit, 0, 0, 0,
    };
    cugeo_geometry_cuda_rt_zones shifted_ring = sliver;
    shifted_ring.coordinates = shifted;
    cugeo_geometry_cuda::proximity::RegionState off_ring{};
    off_ring.best = __longlong_as_double(0x7ff0000000000000ULL);
    expect(exact(off_ring, shifted_ring, .25, 0.) == 1 && off_ring.best > .2, 81, failure);
}

// Structural coverage: a multipart region with a hole, its rings scanned
// individually so the membership answer is read directly rather than through
// the distance the traversal publishes. A dyadic shift of one axis is a
// homeomorphism, so no ring's classification of a probe may change under it.
// Each case is run again with every ring reversed, so both windings are
// covered. `hard` counts probes with an edge whose rounded orientation terms
// leave the normal range.
__global__ void verify_membership_structures(int* failure, unsigned long long* hard) {
    // Shell (0,0)-(8,0)-(8,8)-(0,8) with hole (2,2)-(6,2)-(6,6)-(2,6), plus a
    // second part, a triangle at x in [20,24].
    const double shell[5][2] = {{0, 0}, {8, 0}, {8, 8}, {0, 8}, {0, 0}};
    const double hole[5][2] = {{2, 2}, {6, 2}, {6, 6}, {2, 6}, {2, 2}};
    const double part[4][2] = {{20, 0}, {24, 0}, {22, 4}, {20, 0}};

    // Interior, inside the hole, outside, on a shell edge, on a shell vertex,
    // on a hole edge, level with a vertex's y, inside the second part, above
    // its apex, and on the hole's own vertex.
    const double probes[10][2] = {{1, 1}, {4, 4}, {9, 4}, {0, 4}, {8, 8},
                                  {2, 4}, {4, 0}, {22, 1}, {22, 6}, {6, 6}};

    // Per-axis dyadic shifts. Coordinates here are whole numbers below 32, so
    // every shifted value down to 2^-1074 is an exact multiple of 2^-1074 and
    // every shifted value up to 2^1018 keeps its significand: the shifted ring
    // is the same ring either way. The mixed downward pairs are the ones that
    // vanish a determinant term; the upward pairs are the ones that saturate
    // it, every nonzero term reaching infinity once the two shifts sum past
    // 1024. These rings are nonnegative, so no coordinate difference overflows
    // here; the parity oracle below covers that with signed rings.
    const int shifts[13][2] = {{0, 0}, {-12, -1071}, {-1071, -12}, {-30, -1050},
                               {-1050, -30}, {0, -1074}, {-1074, 0}, {-40, -1040},
                               {540, 540}, {1000, 100}, {100, 1000},
                               {1018, 1018}, {1018, 8}};
    for (unsigned variant = 0; variant < 26; ++variant) {
        const bool reversed = (variant & 1) != 0;
        const int shift_x = shifts[variant / 2][0];
        const int shift_y = shifts[variant / 2][1];

        double xs[3][5], ys[3][5];
        int counts[3] = {5, 5, 4};
        double ix[3][5], iy[3][5], fx[3][5], fy[3][5];
        for (unsigned ring = 0; ring < 3; ++ring) {
            for (int v = 0; v < counts[ring]; ++v) {
                const int source = reversed ? (counts[ring] - 1 - v) : v;
                const double* vertex = (ring == 0) ? shell[source]
                                     : (ring == 1) ? hole[source] : part[source];
                const double* forward = (ring == 0) ? shell[v]
                                      : (ring == 1) ? hole[v] : part[v];
                ix[ring][v] = vertex[0];
                iy[ring][v] = vertex[1];
                fx[ring][v] = forward[0];
                fy[ring][v] = forward[1];
                xs[ring][v] = ldexp(vertex[0], shift_x);
                ys[ring][v] = ldexp(vertex[1], shift_y);
            }
        }

        for (unsigned p = 0; p < 10; ++p) {
            const double px = ldexp(probes[p][0], shift_x);
            const double py = ldexp(probes[p][1], shift_y);
            for (unsigned ring = 0; ring < 3; ++ring) {
                const Membership truth = ring_membership(ix[ring], iy[ring],
                                                         counts[ring], probes[p][0],
                                                         probes[p][1]);
                const Membership scaled = ring_membership(xs[ring], ys[ring],
                                                          counts[ring], px, py);
                expect(scaled.boundary == truth.boundary, 110, failure);
                expect(scaled.boundary || scaled.winding == truth.winding, 111, failure);
                // Reversing a ring negates its crossing count and preserves its
                // boundary, which is what keeps membership winding-agnostic.
                const Membership forward = ring_membership(fx[ring], fy[ring],
                                                           counts[ring], probes[p][0],
                                                           probes[p][1]);
                expect(forward.boundary == truth.boundary, 112, failure);
                expect(forward.boundary ||
                           truth.winding == (reversed ? -forward.winding : forward.winding),
                       113, failure);
                for (int edge = 0; edge + 1 < counts[ring]; ++edge)
                    if (hard_edge(px, py, xs[ring][edge], ys[ring][edge], xs[ring][edge + 1],
                                  ys[ring][edge + 1])) {
                        atomicAdd(hard, 1ull);
                        break;
                    }
            }
        }
    }

    // The whole traversal at ordinary scale, so the multipart/hole selection in
    // `finish_membership` is pinned end to end.
    double coordinates[14 * 4];
    unsigned at = 0;
    for (unsigned ring = 0; ring < 3; ++ring) {
        const unsigned count = (ring == 2) ? 4 : 5;
        for (unsigned v = 0; v < count; ++v) {
            const double* vertex = (ring == 0) ? shell[v] : (ring == 1) ? hole[v] : part[v];
            coordinates[4 * at + 0] = vertex[0];
            coordinates[4 * at + 1] = vertex[1];
            coordinates[4 * at + 2] = 0;
            coordinates[4 * at + 3] = 0;
            ++at;
        }
    }
    uint64_t rows[] = {0, 2}, parts[] = {0, 2, 3}, rings[] = {0, 5, 10, 14};
    cugeo_geometry_cuda_rt_zones region{};
    region.coordinates = coordinates;
    region.row_parts = rows;
    region.part_rings = parts;
    region.ring_coordinates = rings;
    region.rows = 1; region.parts = 2; region.rings = 3; region.vertices = 14;

    // Contained: interior, on a shell edge, on a shell vertex, on a hole edge,
    // level with a vertex's y, and inside the second part. Not contained: the
    // hole's interior, outside the shell, and above the triangle's apex.
    const bool contained[10] = {true, false, false, true, true,
                                true, true, true, false, true};
    const double expected[10] = {0, 2, 1, 0, 0, 0, 0, 0, 2, 0};
    for (unsigned p = 0; p < 10; ++p) {
        cugeo_geometry_cuda::proximity::RegionState state{};
        state.best = __longlong_as_double(0x7ff0000000000000ULL);
        expect(exact(state, region, probes[p][0], probes[p][1]) == 1, 130, failure);
        expect(expected[p] == 0. ? state.best == 0. && !signbit(state.best)
                                 : near(state.best, expected[p], 16.),
               131 + int(p), failure);
        expect((state.best == 0.) == contained[p], 141 + int(p), failure);
        cugeo_geometry_cuda::proximity::RegionState probe{};
        expect((dwithin(probe, region, probes[p][0], probes[p][1], 0.) == 1) == contained[p],
               151 + int(p), failure);
    }
}

__global__ void verify_membership_parity(int* failure, unsigned long long* counters,
                                         unsigned cases_per_thread) {
    const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t state = 0xb5026f5aa96619e9ULL ^ (uint64_t(lane) * 0xa24baed4963ee407ULL);
    if (!state) state = 1;
    for (unsigned i = 0; i < 4; ++i) mix(state);
    unsigned long long checked = 0, hard = 0, boundaries = 0;

    for (unsigned c = 0; c < cases_per_thread; ++c) {
        IntegerRing ring{};
        build_integer_ring(ring, state);
        const int vertices = ring.vertices;
        double* ix = ring.x;
        double* iy = ring.y;
        const double qx = ring.qx, qy = ring.qy;

        // Ground truth on the integer ring: every product here is below 2^50,
        // so every rounded orientation term is exact.
        const Membership truth = ring_membership(ix, iy, vertices + 1, qx, qy);

        // Now push the same configuration into the subnormal range along one
        // axis, and optionally out along the other. Powers of two are exact on
        // these coordinates, so the scaled ring is the same ring.
        // Integer coordinates stay exact under a dyadic shift: below 2^-1022
        // they are whole multiples of 2^-1074, and above it they are unchanged
        // significands. `down` reaches the subnormal floor and `up` reaches
        // small enough x that a term flushes to zero outright.
        const int down = -1074 + int(mix(state) % 30);
        const int up = -int(mix(state) % 45);
        double sx[9], sy[9];
        const bool y_down = (mix(state) & 1) != 0;
        for (int v = 0; v <= vertices; ++v) {
            sx[v] = ldexp(ix[v], y_down ? up : down);
            sy[v] = ldexp(iy[v], y_down ? down : up);
        }
        const double spx = ldexp(qx, y_down ? up : down);
        const double spy = ldexp(qy, y_down ? down : up);

        const Membership scaled = ring_membership(sx, sy, vertices + 1, spx, spy);

        // Parity: the scaled ring classifies exactly as the integer ring,
        // boundary and winding alike.
        expect(scaled.boundary == truth.boundary, 91, failure);
        expect(scaled.boundary || scaled.winding == truth.winding, 92, failure);
        ++checked;
        if (truth.boundary) ++boundaries;
        for (int edge = 0; edge < vertices; ++edge)
            if (hard_edge(spx, spy, sx[edge], sy[edge], sx[edge + 1], sy[edge + 1])) {
                ++hard;
                break;
            }
    }
    atomicAdd(&counters[0], checked);
    atomicAdd(&counters[1], hard);
    atomicAdd(&counters[2], boundaries);
}

namespace {

// Membership edges, the query point in the edge's closed y-range.

__device__ void build_membership_edge(EdgeCase& e, uint64_t& state, unsigned regime) {
    switch (regime) {
        case 0:
            e.ax = magnitude_sample(state, -1074, 1020);
            e.ay = magnitude_sample(state, -1074, 1020);
            e.bx = magnitude_sample(state, -1074, 1020);
            e.by = magnitude_sample(state, -1074, 1020);
            e.px = magnitude_sample(state, -1074, 1020);
            break;
        case 1:
            e.ax = magnitude_sample(state, -20, 24);
            e.ay = magnitude_sample(state, -20, 24);
            e.bx = magnitude_sample(state, -20, 24);
            e.by = magnitude_sample(state, -20, 24);
            e.px = magnitude_sample(state, -20, 24);
            break;
        case 2: {  // the witness family: a subnormal y extent and an ordinary gap
            const double extent = ldexp(1., -1074 + int(mix(state) % 40));
            e.ax = 0.; e.ay = 0.;
            e.bx = (mix(state) & 1) ? 0. : extent;
            e.by = extent;
            e.px = signed_uniform(state) * 0.6;
            break;
        }
        case 3:  // both extents in the underflow band
            e.ax = magnitude_sample(state, -30, 30);
            e.ay = magnitude_sample(state, -30, 30);
            e.bx = e.ax + magnitude_sample(state, -1074, -900);
            e.by = e.ay + magnitude_sample(state, -1074, -900);
            e.px = magnitude_sample(state, -30, 30);
            break;
        case 4:
            e.ax = magnitude_sample(state, -1074, -1000);
            e.ay = magnitude_sample(state, -1074, -1000);
            e.bx = magnitude_sample(state, -1074, -1000);
            e.by = magnitude_sample(state, -1074, -1000);
            e.px = magnitude_sample(state, -1074, -1000);
            break;
        case 5:  // ordinary x reach against a subnormal y extent
            e.ax = magnitude_sample(state, -4, 4);
            e.ay = ldexp(signed_uniform(state), -1074 + int(mix(state) % 30));
            e.bx = magnitude_sample(state, -4, 4);
            e.by = ldexp(signed_uniform(state), -1074 + int(mix(state) % 30));
            e.px = magnitude_sample(state, -4, 4);
            break;
        case 6:  // opposite extremes of the exponent range
            e.ax = magnitude_sample(state, -1000, -900);
            e.ay = magnitude_sample(state, 900, 1000);
            e.bx = magnitude_sample(state, -1000, -900);
            e.by = magnitude_sample(state, 900, 1000);
            e.px = magnitude_sample(state, -60, 60);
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
        default: {  // repeated and axis-coincident endpoints at ordinary scale
            e.ax = magnitude_sample(state, -8, 8);
            e.ay = magnitude_sample(state, -8, 8);
            const uint64_t kind = mix(state) % 3;
            e.bx = (kind == 0 || kind == 1) ? e.ax : magnitude_sample(state, -8, 8);
            e.by = (kind == 0 || kind == 2) ? e.ay : magnitude_sample(state, -8, 8);
            e.px = magnitude_sample(state, -8, 8);
            break;
        }
    }
    // The scan only sees a point inside the edge's closed y interval, so put
    // py there: at either endpoint, at a bit-step inside, or interpolated.
    const double lo = fmin(e.ay, e.by), hi = fmax(e.ay, e.by);
    switch (mix(state) % 6) {
        case 0: e.py = lo; break;
        case 1: e.py = hi; break;
        case 2: e.py = lower_neighbor(hi); break;
        case 3: e.py = upper_neighbor(lo); break;
        case 4: e.py = fmin(hi, fmax(lo, lo + (hi - lo) * uniform(state))); break;
        default: e.py = magnitude_sample(state, -1074, 1020); break;
    }
}

}  // namespace

// Case i draws regime i % kEdgeRegimes.
__global__ void generate_membership_edges(EdgeCase* cases, unsigned count, uint64_t seed) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint64_t state = seed ^ (uint64_t(i) * 0xda942042e4dd58b5ULL);
    if (!state) state = 1;
    for (unsigned k = 0; k < 4; ++k) mix(state);
    EdgeCase e{};
    build_membership_edge(e, state, i % kEdgeRegimes);
    pair_point(e, state);
    cases[i] = e;
}

namespace {

__device__ double ring_sample(uint64_t& state, unsigned regime, bool y) {
    switch (regime) {
        case 0:
        case 6: return magnitude_sample(state, -8, 8);
        case 1: return magnitude_sample(state, -1074, -1000);
        case 2: return magnitude_sample(state, 990, 1023);
        case 3:
            return y ? magnitude_sample(state, 900, 1000) : magnitude_sample(state, -1074, -1000);
        case 4: return magnitude_sample(state, -60, 60);
        default: return magnitude_sample(state, -1074, 1023);
    }
}

}  // namespace

// Closed rings of three to eight distinct draws in one of six coordinate
// regimes, the query point drawn from the same regime, at a vertex, level
// with a vertex, or at a rounded point of an edge (on or within rounding of
// the boundary). A seventh regime makes one vertex coordinate infinite or
// none, and draws the point with a NaN or infinite coordinate, at that vertex,
// or finite.
__global__ void generate_rings(RingCase* cases, unsigned count, uint64_t seed) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint64_t state = seed ^ (uint64_t(i) * 0x9e3779b97f4a7c15ULL);
    if (!state) state = 1;
    for (unsigned k = 0; k < 4; ++k) mix(state);
    const unsigned regime = i % 7;
    RingCase r{};
    const int n = 3 + int(mix(state) % 6);
    for (int v = 0; v < n; ++v) {
        r.x[v] = ring_sample(state, regime, false);
        r.y[v] = ring_sample(state, regime, true);
    }
    r.x[n] = r.x[0];
    r.y[n] = r.y[0];
    r.vertices = n + 1;
    const int pick = int(mix(state) % uint64_t(n));
    const int next = pick + 1;
    if (regime == 6) {
        const double inf = (mix(state) & 1) ? INFINITY : -INFINITY;
        const uint64_t form = mix(state) % 3;
        if (form == 0) r.x[pick] = inf;
        else if (form == 1) r.y[pick] = inf;
        r.x[n] = r.x[0];
        r.y[n] = r.y[0];
        const double finite = ring_sample(state, regime, false);
        const bool on_x = mix(state) & 1;
        switch (mix(state) % 4) {
            case 0: r.px = on_x ? NAN : finite; r.py = on_x ? finite : NAN; break;
            case 1: r.px = on_x ? inf : finite; r.py = on_x ? finite : inf; break;
            case 2: r.px = r.x[pick]; r.py = r.y[pick]; break;
            default: r.px = finite; r.py = ring_sample(state, regime, true); break;
        }
        cases[i] = r;
        return;
    }
    switch (mix(state) % 5) {
        case 0:
            r.px = ring_sample(state, regime, false);
            r.py = ring_sample(state, regime, true);
            break;
        case 1: r.px = r.x[pick]; r.py = r.y[pick]; break;
        case 2: r.px = ring_sample(state, regime, false); r.py = r.y[pick]; break;
        case 3: r.px = r.x[pick] + (r.x[next] - r.x[pick]) * .5;
                r.py = r.y[pick] + (r.y[next] - r.y[pick]) * .5; break;
        default: {
            const double t = uniform(state);
            r.px = r.x[pick] + (r.x[next] - r.x[pick]) * t;
            r.py = r.y[pick] + (r.y[next] - r.y[pick]) * t;
            break;
        }
    }
    cases[i] = r;
}

__global__ void locate_rings(const RingCase* cases, RingResult* results, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const RingCase r = cases[i];
    const Membership m = ring_membership(r.x, r.y, r.vertices, r.px, r.py);
    results[i] = {m.boundary ? 0 : m.winding, m.boundary};
}

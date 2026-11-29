// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "traversal_policy_harness.cuh"

#include "../geometry/exact_distance_reference.hpp"
#include "fragments/proximity_group.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

__global__ void verify_traversal_policies(int* failure) {
    // The first part is valid and one unit from the probe. The second part has
    // a short ring. DWithin may finish on the first part; exact distance must
    // continue and report the later malformed topology.
    double malformed_coordinates[] = {
        0, 0, 0, 0, 2, 0, 0, 0, 2, 2, 0, 0, 0, 2, 0, 0,
        0, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 5, 0, 0, 0,
    };
    uint64_t malformed_rows[] = {0, 2};
    uint64_t malformed_parts[] = {0, 1, 2};
    uint64_t malformed_rings[] = {0, 5, 8};
    cugeo_geometry_cuda_rt_zones malformed{};
    malformed.coordinates = malformed_coordinates;
    malformed.row_parts = malformed_rows;
    malformed.part_rings = malformed_parts;
    malformed.ring_coordinates = malformed_rings;
    malformed.rows = 1;
    malformed.parts = 2;
    malformed.rings = 2;
    malformed.vertices = 8;

    // The radius lies between the distance 1 and the next candidate, sqrt(2),
    // clear of both by more than the candidate bound, so the scan stops on
    // the last edge of the first part.
    cugeo_geometry_cuda::proximity::RegionState radius_hit{};
    const int radius_status = dwithin(radius_hit, malformed, -1, 1, 1.25);
    expect(radius_status == 1 && radius_hit.phase == cugeo_geometry_cuda::proximity::Finished &&
               near(radius_hit.best, 1., 4.),
           1, failure);

    cugeo_geometry_cuda::proximity::RegionState radius_miss{};
    expect(dwithin(radius_miss, malformed, -1, 1, 0) == -2 &&
               near(radius_miss.best, 1., 4.),
           2, failure);

    cugeo_geometry_cuda::proximity::RegionState malformed_exact{};
    malformed_exact.best = __longlong_as_double(0x7ff0000000000000ULL);
    expect(exact(malformed_exact, malformed, -1, 1) == -2 &&
               near(malformed_exact.best, 1., 4.),
           3, failure);

    // A radius past ten may stop at the first part. Exact nearest refinement
    // must visit the second part and lower the result from ten to two.
    double multipart_coordinates[] = {
        10, 0, 0, 0, 12, 0, 0, 0, 12, 2, 0, 0, 10, 2, 0, 0,
        10, 0, 0, 0, 2, 0, 0, 0, 4, 0, 0, 0, 4, 2, 0, 0,
        2, 2, 0, 0, 2, 0, 0, 0,
    };
    uint64_t multipart_rows[] = {0, 2};
    uint64_t multipart_parts[] = {0, 1, 2};
    uint64_t multipart_rings[] = {0, 5, 10};
    cugeo_geometry_cuda_rt_zones multipart{};
    multipart.coordinates = multipart_coordinates;
    multipart.row_parts = multipart_rows;
    multipart.part_rings = multipart_parts;
    multipart.ring_coordinates = multipart_rings;
    multipart.rows = 1;
    multipart.parts = 2;
    multipart.rings = 2;
    multipart.vertices = 10;

    // The radius lies between 10 and the first part's next candidate,
    // sqrt(101).
    cugeo_geometry_cuda::proximity::RegionState bounded{};
    expect(dwithin(bounded, multipart, 0, 1, 10.01) == 1 && near(bounded.best, 10., 16.),
           4, failure);
    cugeo_geometry_cuda::proximity::RegionState nearest{};
    nearest.best = __longlong_as_double(0x7ff0000000000000ULL);
    expect(exact(nearest, multipart, 0, 1) == 1 && near(nearest.best, 2., 16.),
           5, failure);

    // Distance membership advances through a containing shell and measures
    // the first containing hole rather than treating the point as distance 0.
    double hole_coordinates[] = {
        0, 0, 0, 0, 10, 0, 0, 0, 10, 10, 0, 0, 0, 10, 0, 0,
        0, 0, 0, 0, 4, 4, 0, 0, 6, 4, 0, 0, 6, 6, 0, 0,
        4, 6, 0, 0, 4, 4, 0, 0,
    };
    uint64_t hole_rows[] = {0, 1};
    uint64_t hole_parts[] = {0, 2};
    uint64_t hole_rings[] = {0, 5, 10};
    cugeo_geometry_cuda_rt_zones hole{};
    hole.coordinates = hole_coordinates;
    hole.row_parts = hole_rows;
    hole.part_rings = hole_parts;
    hole.ring_coordinates = hole_rings;
    hole.rows = 1;
    hole.parts = 1;
    hole.rings = 2;
    hole.vertices = 10;

    cugeo_geometry_cuda::proximity::RegionState hole_exact{};
    hole_exact.best = __longlong_as_double(0x7ff0000000000000ULL);
    expect(exact(hole_exact, hole, 5, 5) == 1 && near(hole_exact.best, 1., 16.),
           6, failure);
    cugeo_geometry_cuda::proximity::RegionState hole_zero{};
    expect(dwithin(hole_zero, hole, 5, 5, 0) == 0 && near(hole_zero.best, 1., 16.),
           7, failure);
    // A point on a shell edge is at distance +0, and DWithin at radius 0 holds.
    cugeo_geometry_cuda::proximity::RegionState on_shell{};
    on_shell.best = __longlong_as_double(0x7ff0000000000000ULL);
    expect(exact(on_shell, hole, 2, 0) == 1 && on_shell.best == 0. && !signbit(on_shell.best),
           8, failure);
    cugeo_geometry_cuda::proximity::RegionState on_shell_zero{};
    expect(dwithin(on_shell_zero, hole, 2, 0, 0) == 1, 9, failure);
}

// A bound must not reject a radius accepted by the unpruned evaluator.
// Monotonicity reduces this obligation to the evaluated distance.

// Step a positive binary64 by whole units in the last place.
__device__ __forceinline__ double step_up(double value, uint64_t units) {
    if (!(value > 0.)) return value;
    return __longlong_as_double(__double_as_longlong(value) + (long long)units);
}

__device__ __forceinline__ double step_down(double value, uint64_t units) {
    if (!(value > 0.)) return value;
    return __longlong_as_double(__double_as_longlong(value) - (long long)units);
}

// Multiples of 1/32 inside 2^19 are the fixed-lattice policy's exact domain.
__device__ __forceinline__ double snap(double value) {
    const double clamped = fmin(fmax(value, -0x1p19), 0x1p19);
    return trunc(clamped * cugeo_geometry_cuda::proximity_index::scale) / cugeo_geometry_cuda::proximity_index::scale;
}

struct Case {
    double coordinates[20];
    uint64_t row_parts[2];
    uint64_t part_rings[2];
    uint64_t ring_coordinates[2];
    double px, py;
};

// A closed convex quadrilateral plus a query point, in one of several
// coordinate regimes. Regime 0 is the lattice policy; the rest exercise the
// general finite-bounds policy only.
__device__ cugeo_geometry_cuda::geometry::Box build(Case& c, uint64_t& state, unsigned regime) {
    double cx = 0, cy = 0, hx = 1, hy = 1, reach = 4;
    switch (regime) {
        case 0: cx = signed_uniform(state) * 4096.; cy = signed_uniform(state) * 4096.;
                hx = uniform(state) * 64. + 1.; hy = uniform(state) * 64. + 1.; reach = 128.; break;
        case 1: cx = signed_uniform(state); cy = signed_uniform(state);
                hx = uniform(state) * .5 + 1e-3; hy = uniform(state) * .5 + 1e-3; reach = 2.; break;
        case 2: cx = 1e12 + signed_uniform(state); cy = 1e12 + signed_uniform(state);
                hx = uniform(state) + 1e-3; hy = uniform(state) + 1e-3; reach = 4.; break;
        case 3: cx = signed_uniform(state) * 10.; cy = signed_uniform(state) * 10.;
                hx = uniform(state) * 1e-12 + 1e-15; hy = uniform(state) * 1e-12 + 1e-15; reach = 1.; break;
        case 4: cx = signed_uniform(state) * 1e-8; cy = signed_uniform(state) * 1e-8;
                hx = uniform(state) * 1e-9 + 1e-12; hy = uniform(state) * 1e-9 + 1e-12; reach = 1e-8; break;
        case 5: cx = signed_uniform(state) * 1e30; cy = signed_uniform(state) * 1e30;
                hx = uniform(state) * 1e28 + 1.; hy = uniform(state) * 1e28 + 1.; reach = 1e30; break;
        // Exact binary32 bounds remove outward-rounding slack, isolating the
        // general policy's ULP guard.
        case 6: cx = signed_uniform(state) * 1e7; cy = signed_uniform(state) * 1e7;
                hx = uniform(state) * 1e3 + 1.; hy = uniform(state) * 1e3 + 1.; reach = 1e4; break;
        default: cx = signed_uniform(state) * 3.; cy = signed_uniform(state) * 3.;
                 hx = uniform(state) * 2. + 1e-6; hy = uniform(state) * 2. + 1e-6; reach = 6.; break;
    }
    // A quarter of the quadrilaterals stay axis aligned. Their long edges lie
    // exactly on the bound rectangle, which is the configuration where the
    // rounded terminal metric can fall below the rectangle gap.
    const bool aligned = (mix(state) & 3) == 0;
    const double angle = uniform(state) * 6.283185307179586;
    const double ca = aligned ? 1. : cos(angle), sa = aligned ? 0. : sin(angle);
    const double corner[4][2] = {{-hx, -hy}, {hx, -hy}, {hx, hy}, {-hx, hy}};
    for (unsigned v = 0; v < 5; ++v) {
        const double lx = corner[v % 4][0], ly = corner[v % 4][1];
        double x = cx + ca * lx - sa * ly, y = cy + sa * lx + ca * ly;
        if (regime == 0) { x = snap(x); y = snap(y); }
        if (regime == 6) { x = double(float(x)); y = double(float(y)); }
        c.coordinates[4 * v] = x;
        c.coordinates[4 * v + 1] = y;
        c.coordinates[4 * v + 2] = 0;
        c.coordinates[4 * v + 3] = 0;
    }

    cugeo_geometry_cuda::geometry::Box box = cugeo_geometry_cuda::geometry::empty_box();
    for (unsigned v = 0; v < 5; ++v)
        box = cugeo_geometry_cuda::geometry::merge(box, cugeo_geometry_cuda::geometry::point_box(
                  c.coordinates[4 * v], c.coordinates[4 * v + 1]));
    const double midx = .5 * (double(box.xmin) + double(box.xmax));
    const double midy = .5 * (double(box.ymin) + double(box.ymax));
    const double magnitude = fmax(1., fmax(fmax(fabs(double(box.xmin)), fabs(double(box.xmax))),
                                           fmax(fabs(double(box.ymin)), fabs(double(box.ymax)))));

    // Sample within the ULP guard, where a rounded box gap can overstate distance.
    const unsigned kind = unsigned(mix(state) % 12);
    const double jitter = signed_uniform(state);
    switch (kind) {
        case 0: c.px = cx + jitter * reach; c.py = cy + signed_uniform(state) * reach; break;
        case 1: c.px = cx + hx * (1. + 1e-9 * jitter); c.py = cy; break;
        case 2: c.px = c.coordinates[0]; c.py = cy + jitter * reach; break;
        case 3: c.px = cx + jitter * reach; c.py = c.coordinates[1]; break;
        case 4: c.px = cx; c.py = cy; break;
        case 5: c.px = c.coordinates[4 * (mix(state) % 4)];
                c.py = c.coordinates[4 * (mix(state) % 4) + 1]; break;
        case 6: c.px = step_up(double(box.xmax), mix(state) % 4096 + 1); c.py = midy; break;
        case 7: c.px = step_down(double(box.xmin), mix(state) % 4096 + 1); c.py = midy; break;
        case 8: c.px = midx; c.py = step_up(double(box.ymax), mix(state) % 4096 + 1); break;
        case 9: c.px = step_up(double(box.xmax), mix(state) % 4096 + 1);
                c.py = step_up(double(box.ymax), mix(state) % 4096 + 1); break;
        // Straight outward from the vertex that defines the rectangle's right
        // face: the rectangle gap and the true distance then coincide, so only
        // rounding separates the bound from the evaluator.
        case 10: {
            unsigned extreme = 0;
            for (unsigned v = 1; v < 4; ++v)
                if (c.coordinates[4 * v] > c.coordinates[4 * extreme]) extreme = v;
            c.px = step_up(double(box.xmax), mix(state) % 4096 + 1);
            c.py = c.coordinates[4 * extreme + 1];
            break;
        }
        // A random multiple of the guard width, spanning both sides of it.
        default: {
            const double span = 4. * uniform(state) * 64. * DBL_EPSILON * magnitude;
            c.px = double(box.xmax) + span;
            c.py = ((mix(state) & 1) ? midy : double(box.ymax) + span);
            break;
        }
    }
    if (regime == 0) { c.px = snap(c.px); c.py = snap(c.py); }
    c.row_parts[0] = 0; c.row_parts[1] = 1;
    c.part_rings[0] = 0; c.part_rings[1] = 1;
    c.ring_coordinates[0] = 0; c.ring_coordinates[1] = 5;
    return box;
}

__device__ void view(cugeo_geometry_cuda_rt_zones& z, Case& c) {
    z = cugeo_geometry_cuda_rt_zones{};
    z.coordinates = c.coordinates;
    z.row_parts = c.row_parts;
    z.part_rings = c.part_rings;
    z.ring_coordinates = c.ring_coordinates;
    z.rows = 1;
    z.parts = 1;
    z.rings = 1;
    z.vertices = 5;
}

__global__ void verify_index_bound(int* failure, unsigned long long* counters,
                                   unsigned cases_per_thread) {
    const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t state = 0x9e3779b97f4a7c15ULL ^ (uint64_t(lane) * 0xbf58476d1ce4e5b9ULL);
    if (!state) state = 1;
    for (unsigned i = 0; i < 4; ++i) mix(state);
    unsigned long long checked = 0, pruned = 0, both_policies = 0;
    unsigned long long offered = 0, old_pruned = 0, decided = 0, skipped = 0, enveloped = 0;

    for (unsigned c = 0; c < cases_per_thread; ++c) {
        Case data{};
        const unsigned regime = (lane + c) % 8;
        const cugeo_geometry_cuda::geometry::Box box = build(data, state, regime);
        cugeo_geometry_cuda_rt_zones z{};
        view(z, data);

        uint8_t policies = 0xff;
        for (unsigned v = 0; v < 5; ++v)
            policies = uint8_t(policies &
                cugeo_geometry_cuda::proximity_index::coordinate_policies(data.coordinates[4 * v]) &
                cugeo_geometry_cuda::proximity_index::coordinate_policies(data.coordinates[4 * v + 1]));
        if (!cugeo_geometry_cuda::geometry::present(box)) continue;
        // rejects() intersects the node metadata with the point's own
        // policies; every policy-dependent check below selects the same way.
        const uint8_t effective = uint8_t(policies &
            cugeo_geometry_cuda::proximity_index::point_policies(data.px, data.py));
        if (regime == 0)
            expect(policies == (cugeo_geometry_cuda::proximity_index::fixed_lattice |
                                cugeo_geometry_cuda::proximity_index::finite_bounds),
                   20, failure);

        cugeo_geometry_cuda::proximity::RegionState exact_state{};
        exact_state.best = __longlong_as_double(0x7ff0000000000000ULL);
        const int exact_status = exact(exact_state, z, data.px, data.py);
        expect(exact_status == 1, 21, failure);
        if (exact_status != 1) return;
        const double best = exact_state.best;

        expect(!cugeo_geometry_cuda::proximity_index::rejects(box, policies, data.px, data.py, best),
               22, failure);

        const double gap = cugeo_geometry_cuda::proximity_index::euclidean_gap(box, data.px, data.py);
        const double magnitude = fmax(1., fmax(fmax(fabs(data.px), fabs(data.py)),
            fmax(fmax(fabs(double(box.xmin)), fabs(double(box.xmax))),
                 fmax(fabs(double(box.ymin)), fabs(double(box.ymax))))));
        if (gap > best) {
            const unsigned long long absolute =
                (unsigned long long)((gap - best) / (DBL_EPSILON * magnitude) * 1048576. + 1.);
            atomicMax(&counters[3], absolute);
            expect(absolute < 64ull * 1048576ull, 31, failure);
            if (effective & cugeo_geometry_cuda::proximity_index::fixed_lattice) {
                const unsigned long long relative =
                    (unsigned long long)((gap - best) / gap / 0x1p-53 * 1048576. + 1.);
                atomicMax(&counters[4], relative);
                expect(relative < 8ull * 1048576ull, 32, failure);
            }
        }

        const double radii[10] = {
            0., -0., 0x1p-1074, best, lower_neighbor(best),
            upper_neighbor(best), best * .5,
            lower_neighbor(lower_neighbor(best)),
            best - best * 0x1p-40, best + best * 0x1p-40,
        };
        for (unsigned r = 0; r < 10; ++r) {
            const double radius = radii[r];
            if (!(radius >= 0) || radius >= cugeo_geometry_cuda::proximity::initial_distance) continue;
            const bool rejected =
                cugeo_geometry_cuda::proximity_index::rejects(box, policies, data.px, data.py, radius);
            if (!rejected) continue;
            ++pruned;
            cugeo_geometry_cuda::proximity::RegionState probe{};
            const int status = dwithin(probe, z, data.px, data.py, radius);
            expect(status == 0, 23, failure);
        }

        const auto point = cugeo_geometry_cuda::geometry::point_box(data.px, data.py);
        for (unsigned r = 0; r < 10; ++r) {
            const double radius = radii[r];
            const auto f = cugeo_geometry_cuda::proximity_index::filter(radius);
            const int decision = cugeo_geometry_cuda::proximity_index::decide(f, point, box);
            expect(cugeo_geometry_cuda::proximity_index::decide(
                       f, cugeo_geometry_cuda::geometry::point_box(0x1p129, data.py), box) == 0 &&
                   cugeo_geometry_cuda::proximity_index::decide(
                       f, cugeo_geometry_cuda::geometry::point_box(data.px, -0x1p129), box) == 0,
                   37, failure);
            if (!(radius >= 0) || radius >= cugeo_geometry_cuda::proximity::initial_distance) {
                expect(decision == 0, 33, failure);
                continue;
            }
            if (!(policies & cugeo_geometry_cuda::proximity_index::finite_bounds)) continue;
            if (decision) {
                ++decided;
                expect((decision < 0) == cugeo_geometry_cuda::proximity_index::rejects(
                           box, policies, data.px, data.py, radius),
                       34, failure);
            }
            for (unsigned v = 0; v < 4; ++v) {
                const double* a = data.coordinates + 4 * v;
                const auto edge = cugeo_geometry_cuda::geometry::merge(
                    cugeo_geometry_cuda::geometry::point_box(a[0], a[1]),
                    cugeo_geometry_cuda::geometry::point_box(a[4], a[5]));
                if (cugeo_geometry_cuda::proximity_index::decide(f, point, edge) >= 0) continue;
                ++skipped;
                double metric = cugeo_geometry_cuda::proximity::initial_distance;
                cugeo_geometry_cuda::proximity::segment_metric(metric, data.px, data.py, a[0],
                                                 a[1], a[4], a[5]);
                expect(metric > radius, 35, failure);
            }
        }
        expect(cugeo_geometry_cuda::proximity_index::decide(
                   cugeo_geometry_cuda::proximity_index::filter(
                       __longlong_as_double(0x7ff8000000000000ULL)), point, box) == 0,
               36, failure);

        // The group envelope test, for an envelope holding the Point's
        // outward box (the box itself, or widened), rejects only where
        // rejects does.
        if (policies & cugeo_geometry_cuda::proximity_index::finite_bounds) {
            uint64_t local = state ^ 0x632be59bd9b4e019ULL;
            const double span = double(box.xmax) - double(box.xmin);
            const auto envelope = (mix(local) & 1)
                ? point
                : cugeo_geometry_cuda::geometry::merge(point, cugeo_geometry_cuda::geometry::point_box(
                      data.px + signed_uniform(local) * span,
                      data.py + signed_uniform(local) * span));
            for (unsigned r = 0; r < 10; ++r) {
                const double radius = radii[r];
                if (!cugeo_geometry_cuda::fragments::proximity_envelope_rejects(
                        box, envelope, cugeo_geometry_cuda::proximity_index::radius_above(radius)))
                    continue;
                ++enveloped;
                expect(cugeo_geometry_cuda::proximity_index::rejects(box, cugeo_geometry_cuda::proximity_index::finite_bounds,
                                                       data.px, data.py, radius),
                       38, failure);
            }
        }

        // Guard radii must never prune, whatever the geometry.
        expect(!cugeo_geometry_cuda::proximity_index::rejects(box, policies, data.px, data.py, -1.), 24, failure);
        expect(!cugeo_geometry_cuda::proximity_index::rejects(box, policies, data.px, data.py,
                                                -0x1p-1074), 25, failure);
        expect(!cugeo_geometry_cuda::proximity_index::rejects(box, policies, data.px, data.py,
                                                __longlong_as_double(0x7ff8000000000000ULL)),
               26, failure);
        expect(!cugeo_geometry_cuda::proximity_index::rejects(box, policies, data.px, data.py,
                                                cugeo_geometry_cuda::proximity::initial_distance),
               27, failure);
        expect(!cugeo_geometry_cuda::proximity_index::rejects(box, 0, data.px, data.py, 0.), 28, failure);
        // A point inside the outward rectangle has a zero gap and never prunes.
        expect(!cugeo_geometry_cuda::proximity_index::rejects(box, policies,
                                                .5 * (double(box.xmin) + double(box.xmax)),
                                                .5 * (double(box.ymin) + double(box.ymax)), 0.),
               29, failure);
        // Every radius below the conservative L-infinity/2 bound must prune.
        const double old_gap = fmax(0., fmax(fmax(__dsub_rd(double(box.xmin), data.px),
                                                  __dsub_rd(data.px, double(box.xmax))),
                                             fmax(__dsub_rd(double(box.ymin), data.py),
                                                  __dsub_rd(data.py, double(box.ymax)))));
        double old_bound = __dmul_rd(old_gap, .5);
        if (!(effective & cugeo_geometry_cuda::proximity_index::fixed_lattice))
            old_bound = __dmul_rd(fmax(0., __dsub_rd(old_gap,
                            __dmul_ru(64. * DBL_EPSILON, magnitude))), .5);
        if (!effective) old_bound = 0.;
        if (old_bound > 0.) {
            const double under = lower_neighbor(old_bound);
            expect(cugeo_geometry_cuda::proximity_index::rejects(box, policies, data.px, data.py, under),
                   30, failure);
        }
        for (unsigned r = 0; r < 10; ++r) {
            const double radius = radii[r];
            if (!(radius >= 0) || radius >= cugeo_geometry_cuda::proximity::initial_distance) continue;
            ++offered;
            if (radius < old_bound) ++old_pruned;
        }
        if (effective & cugeo_geometry_cuda::proximity_index::fixed_lattice) ++both_policies;
        ++checked;
    }
    atomicAdd(&counters[0], checked);
    atomicAdd(&counters[1], pruned);
    atomicAdd(&counters[2], both_policies);
    atomicAdd(&counters[5], offered);
    atomicAdd(&counters[6], old_pruned);
    atomicAdd(&counters[7], decided);
    atomicAdd(&counters[8], skipped);
    atomicAdd(&counters[9], enveloped);
}

__global__ void verify_binary32_table(int* failure, unsigned long long* counters) {
    namespace index = cugeo_geometry_cuda::proximity_index;
    struct Row {
        double px, py;
        cugeo_geometry_cuda::geometry::Box box;
        double radii[4];
    };
    const double guard = 0x1p-46 * double(10000001.f);
    const Row rows[] = {
        {1e7, 0., {9999999.f, 0.001f, 10000001.f, 1.f},
         {double(0.001f) - .5 * guard, double(0.001f) - 2. * guard, double(0.001f), 0.0009}},
        {1e7, 0., {9999999.f, 0.0125f, 10000001.f, 1.f},
         {double(0.0125f) - .5 * guard, double(0.0125f) - 2. * guard, 0.0124, 0.0126}},
        {0x1p22, -0x1p-24, {0x1p22f - 1.f, 0x1.000002p0f, 0x1p22f, 2.f},
         {0x1.000002p0, 0x1.000001fffffffp0, 1., 0x1.000003p0}},
        {0x1p-1060, 0., {0x1p-133f, 0x1p-133f, 0x1p-132f, 0x1p-132f},
         {0x1p-133, 0x1p-134, 0x1p-1074, 1.}},
        {-0x1p-149, 0x1p-149, {0x1p-149f, -0x1p-148f, 0x1p-148f, 0x1p-149f},
         {0x1p-149, 0x1p-150, 1e-45, 1.}},
        {1e19, 0., {1.1e19f, -1.f, 1.2e19f, 1.f}, {5e17, 9e17, 1e18, 1.1e18}},
        {3e38, 0., {3.3e38f, -1.f, 3.39e38f, 1.f}, {2e37, 3e37, 1e38, 1.}},
        {double(FLT_MAX), 0., {-FLT_MAX, -1.f, -3e38f, 1.f}, {3e38, 1e30, 1., 0.}},
        {0x1p129, 0., {3e38f, -1.f, FLT_MAX, 1.f}, {1e38, 1e30, 1., 0.}},
        {0.3, 0.7, {1.f, 1.f, 2.f, 2.f}, {.25, .5, .75, 1.}},
    };
    const double nan = __longlong_as_double(0x7ff8000000000000ULL);
    const double inf = __longlong_as_double(0x7ff0000000000000ULL);
    const double initial = cugeo_geometry_cuda::proximity::initial_distance;
    const double common[] = {0., -0., nextafter(initial, 0.), nan, -1., -0x1p-1074,
                             inf, -inf, initial, nextafter(initial, inf)};
    unsigned long long decided = 0, enveloped = 0;
    for (const auto& row : rows) {
        const auto point = cugeo_geometry_cuda::geometry::point_box(row.px, row.py);
        const uint8_t corners = uint8_t(
            index::coordinate_policies(row.box.xmin) & index::coordinate_policies(row.box.ymin) &
            index::coordinate_policies(row.box.xmax) & index::coordinate_policies(row.box.ymax));
        const bool bounded = index::point_policies(row.px, row.py) & index::finite_bounds;
        for (unsigned r = 0; r < 14; ++r) {
            const double radius = r < 4 ? row.radii[r] : common[r - 4];
            const bool never = !(radius >= 0) || radius >= initial;
            const int decision = index::decide(index::filter(radius), point, row.box);
            for (const uint8_t policies : {index::finite_bounds, corners}) {
                if (!(policies & index::finite_bounds)) continue;
                const bool rejected = index::rejects(row.box, policies, row.px, row.py, radius);
                if (never)
                    expect(!decision && !rejected, 40, failure);
                else if (decision)
                    expect((decision < 0) == rejected, 39, failure);
            }
            decided += !never && decision;
            if (bounded && cugeo_geometry_cuda::fragments::proximity_envelope_rejects(
                               row.box, point, index::radius_above(radius))) {
                ++enveloped;
                expect(index::rejects(row.box, index::finite_bounds, row.px, row.py, radius),
                       38, failure);
            }
        }
    }
    counters[10] = decided;
    counters[11] = enveloped;
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
}

namespace oracle = exact_distance;

bool finite(std::initializer_list<double> values) {
    for (double v : values)
        if (!std::isfinite(v)) return false;
    return true;
}

bool any_nan(std::initializer_list<double> values) {
    for (double v : values)
        if (std::isnan(v)) return true;
    return false;
}

// Multiples of 2^-5 of magnitude at most 2^19.
bool lattice(std::initializer_list<double> values) {
    for (double v : values)
        if (!(std::fabs(v) <= 0x1p19) || v * 32. != std::trunc(v * 32.)) return false;
    return true;
}

bool positive_zero(double v) { return v == 0. && !std::signbit(v); }

struct EdgeTally {
    unsigned long long cases = 0, nonfinite = 0, zeros = 0, values = 0, left = 0,
                       lattice = 0, beyond16 = 0, boundaries = 0, crossings = 0;
};

// One finite candidate against the oracle: +0 iff the true distance is 0,
// else within the bound; an unchanged accumulator (`left`) only where
// d + tau >= FLT_MAX; on the lattice, also d^ >= (1 - 3u) d.
std::string grade(double value, bool left, const oracle::Square& d2, const oracle::Dyadic& e2,
                  bool on_lattice, EdgeTally& tally) {
    if (left) {
        ++tally.left;
        return oracle::may_leave(d2, e2) ? "" : "left the accumulator below FLT_MAX";
    }
    if (!oracle::meets(value, d2, e2)) return "outside the candidate bound or wrong zero";
    if (d2.num.sign() == 0) {
        ++tally.zeros;
        return "";
    }
    ++tally.values;
    if (!oracle::meets(value, d2, e2, 16)) ++tally.beyond16;
    if (on_lattice) {
        ++tally.lattice;
        if (!oracle::lattice_holds(value, d2)) return "below (1 - 3u) d on the lattice";
    }
    return "";
}

// Every unit of one edge case against the contract; an empty string passes.
std::string grade_edge(const EdgeCase& e, const EdgeResult& r, EdgeTally& tally) {
    ++tally.cases;
    const oracle::Point p{e.px, e.py}, a{e.ax, e.ay}, b{e.bx, e.by}, q{e.qx, e.qy};
    std::string why;
    // U0, P against A.
    if (finite({e.px, e.py, e.ax, e.ay})) {
        why = grade(r.point, std::isinf(r.point), oracle::point_point2(p, a),
                    oracle::extent2(p, a), lattice({e.px, e.py, e.ax, e.ay}), tally);
        if (!why.empty()) return "point_metric " + why;
    } else {
        ++tally.nonfinite;
        if (!std::isinf(r.point)) return "point_metric on non-finite input";
    }
    // U1, P against [A, B].
    if (finite({e.px, e.py, e.ax, e.ay, e.bx, e.by})) {
        why = grade(r.segment, std::isinf(r.segment), oracle::point_segment2(p, a, b),
                    oracle::extent2(p, a, b), lattice({e.px, e.py, e.ax, e.ay, e.bx, e.by}),
                    tally);
        if (!why.empty()) return "segment_metric " + why;
    } else {
        const bool zero = !any_nan({e.px, e.py, e.ax, e.ay, e.bx, e.by}) &&
                          (oracle::equal(p, a) || oracle::equal(p, b));
        if (zero ? !positive_zero(r.segment) : !std::isinf(r.segment))
            return "segment_metric on non-finite input";
    }
    // U2, the edge's contribution.
    const bool in_range = (e.ay <= e.py && e.py <= e.by) || (e.by <= e.py && e.py <= e.ay);
    if (finite({e.px, e.py, e.ax, e.ay, e.bx, e.by})) {
        const bool boundary = !oracle::equal(a, b) && oracle::on_segment(p, a, b);
        if (bool(r.boundary) != boundary) return "membership_edge boundary";
        if (r.crossing < -1 || r.crossing > 1) return "membership_edge crossing out of range";
        if (r.crossing && (boundary || !in_range || oracle::equal(a, b)))
            return "membership_edge crossing where none is owed";
        tally.boundaries += boundary;
        tally.crossings += r.crossing != 0;
    } else {
        const bool boundary = in_range && !any_nan({e.px, e.py, e.ax, e.ay, e.bx, e.by}) &&
                              (oracle::equal(p, a) || oracle::equal(p, b)) &&
                              !oracle::equal(a, b);
        if (r.crossing || bool(r.boundary) != boundary)
            return "membership_edge on non-finite input";
    }
    // U3, [A, B] x [P, Q], both argument orders.
    if (finite({e.ax, e.ay, e.bx, e.by, e.px, e.py, e.qx, e.qy})) {
        const auto d2 = oracle::segment_segment2(a, b, p, q);
        const auto e2 = oracle::extent2(a, b, p, q);
        const bool on = lattice({e.ax, e.ay, e.bx, e.by, e.px, e.py, e.qx, e.qy});
        for (double v : {r.pair, r.reversed}) {
            why = grade(v, std::isnan(v), d2, e2, on, tally);
            if (!why.empty()) return "segment_pair " + why;
        }
    } else {
        const bool zero = !any_nan({e.ax, e.ay, e.bx, e.by, e.px, e.py, e.qx, e.qy}) &&
                          (oracle::equal(a, p) || oracle::equal(a, q) || oracle::equal(b, p) ||
                           oracle::equal(b, q));
        for (double v : {r.pair, r.reversed})
            if (zero ? !positive_zero(v) : !std::isnan(v)) return "segment_pair on non-finite input";
    }
    return "";
}

std::string describe(const EdgeCase& e) {
    std::ostringstream out;
    out << std::hexfloat << "P(" << e.px << ", " << e.py << ") A(" << e.ax << ", " << e.ay
        << ") B(" << e.bx << ", " << e.by << ") Q(" << e.qx << ", " << e.qy << ")";
    return out.str();
}

std::vector<EdgeResult> evaluate(const std::vector<EdgeCase>& cases) {
    EdgeCase* device_cases = nullptr;
    EdgeResult* device_results = nullptr;
    const unsigned count = unsigned(cases.size());
    check(cudaMallocManaged(&device_cases, count * sizeof(EdgeCase)), "allocate edge cases");
    check(cudaMallocManaged(&device_results, count * sizeof(EdgeResult)), "allocate edge results");
    std::copy(cases.begin(), cases.end(), device_cases);
    evaluate_edges<<<(count + 255) / 256, 256>>>(device_cases, device_results, count);
    check(cudaGetLastError(), "launch edge evaluation");
    check(cudaDeviceSynchronize(), "synchronize edge evaluation");
    std::vector<EdgeResult> results(device_results, device_results + count);
    check(cudaFree(device_cases), "free edge cases");
    check(cudaFree(device_results), "free edge results");
    return results;
}

// The behavioural witnesses of the units: each graded by the oracle, then
// against its stated decision.
void verify_witness_edges() {
    const double unit = 0x1p-1074, inf = INFINITY, M = 1.7e308;
    const std::vector<EdgeCase> cases = {
        {.25, 0., 0., 0., 0., unit, 1., 0.},          // 0 subnormal vertical edge
        {-.25, 0., 0., 0., 0., unit, -1., 0.},        // 1 mirrored
        {.5, 1e-170, 0., 0., 1., 0., .5, 1.},         // 2 underflowed gap above an edge
        {-1e-170, 0., 0., 0., 1., 0., -1e-170, 1.},   // 3 line pair 1e-170 apart
        {1e307, 5e307, 0., 0., 1e308, 1e308, 0., 0.}, // 4 saturated terms, left
        {5e307, 5e307, 0., 0., 1e308, 1e308, 0., 0.}, // 5 on the edge
        {5e307, 1e307, 0., 0., 1e308, 1e308, 0., 0.}, // 6 right
        {M, 0., -M, -M, M, M, M, 1.},                 // 7 overflowed differences, right
        {-M, 0., -M, -M, M, M, -M, 1.},               // 8 left
        {0., 2., 0., 0., 2., 2., 2., 0.},             // 9 crossing segments
        {1., 0., 0., 0., 1., 0., 2., 5.},             // 10 touching at an endpoint
        {1., 0., 0., 0., 2., 0., 3., 0.},             // 11 collinear overlap
        {2., 0., 0., 0., 1., 0., 3., 0.},             // 12 collinear, apart
        {2., 2. + 0x1p-50, 0., 0., 1., 1., 3., 3.},   // 13 nearly collinear, apart
        {inf, 2., inf, 2., 3., 2., inf, 4.},          // 14 infinite vertex equal to P
        {NAN, 2., NAN, 2., 3., 2., 3., 4.},           // 15 NaN
    };
    const auto results = evaluate(cases);
    EdgeTally tally;
    for (size_t i = 0; i < cases.size(); ++i) {
        const std::string why = grade_edge(cases[i], results[i], tally);
        if (!why.empty())
            throw std::runtime_error("witness edge " + std::to_string(i) + ": " + why + " at " +
                                     describe(cases[i]));
    }
    const auto& r = results;
    const auto require = [](bool condition, int index, const char* what) {
        if (!condition)
            throw std::runtime_error("witness edge " + std::to_string(index) + ": " + what);
    };
    require(r[0].crossing == 0 && !r[0].boundary && r[0].segment > 0., 0, "{0,false}, gap .25");
    require(r[1].crossing == 1 && !r[1].boundary, 1, "one crossing, no boundary");
    require(r[2].segment > 0., 2, "a positive gap");
    require(r[3].pair > 0. && r[3].reversed > 0., 3, "a positive gap");
    require(r[4].crossing == 1 && !r[4].boundary, 4, "one crossing");
    require(r[5].boundary, 5, "boundary");
    require(r[6].crossing == 0 && !r[6].boundary, 6, "{0,false}");
    require(r[7].crossing == 0 && !r[7].boundary, 7, "{0,false}");
    require(r[8].crossing == 1 && !r[8].boundary, 8, "one crossing");
    for (int i : {9, 10, 11})
        require(positive_zero(r[i].pair) && positive_zero(r[i].reversed), i, "+0");
    for (int i : {12, 13}) require(r[i].pair > 0. && r[i].reversed > 0., i, "a positive gap");
    require(std::isinf(r[14].point) && positive_zero(r[14].segment) && r[14].boundary &&
                r[14].crossing == 0,
            14, "no point candidate; +0 and boundary at an equal infinite vertex");
    require(std::isinf(r[15].point) && std::isinf(r[15].segment) && !r[15].boundary &&
                r[15].crossing == 0 && std::isnan(r[15].pair),
            15, "no candidate and {0,false} for NaN");
    std::cout << "unit witnesses: " << cases.size()
              << " edge cases graded against exact rationals and their stated decisions\n";
}

// Generate `count` cases per family on the device, evaluate every unit, and
// grade each case on the host; print counts per family and regime.
void verify_edge_corpus(unsigned count) {
    EdgeCase* cases = nullptr;
    check(cudaMallocManaged(&cases, count * sizeof(EdgeCase)), "allocate edge corpus");
    const char* names[kEdgeFamilies] = {"underflow", "membership", "overflow"};
    unsigned long long total = 0, values = 0, zeros = 0, left = 0, nonfinite = 0, lattice = 0,
                       beyond16 = 0, boundaries = 0, crossings = 0;
    for (unsigned family = 0; family < kEdgeFamilies; ++family) {
        const uint64_t seed = 0x2545f4914f6cdd1dULL + family;
        const unsigned blocks = (count + 255) / 256;
        if (family == 0) generate_underflow_edges<<<blocks, 256>>>(cases, count, seed);
        if (family == 1) generate_membership_edges<<<blocks, 256>>>(cases, count, seed);
        if (family == 2) generate_overflow_edges<<<blocks, 256>>>(cases, count, seed);
        check(cudaGetLastError(), "launch edge generation");
        check(cudaDeviceSynchronize(), "synchronize edge generation");
        const std::vector<EdgeCase> corpus(cases, cases + count);
        const auto results = evaluate(corpus);
        EdgeTally tally[kEdgeRegimes];
        for (unsigned i = 0; i < count; ++i) {
            const std::string why = grade_edge(corpus[i], results[i], tally[i % kEdgeRegimes]);
            if (!why.empty())
                throw std::runtime_error(std::string(names[family]) + " edge corpus case " +
                                         std::to_string(i) + ": " + why + " at " +
                                         describe(corpus[i]));
        }
        std::cout << names[family] << " edge corpus, per regime:"
                  << " cases/values/zeros/left/non-finite/lattice/boundaries/crossings\n";
        for (unsigned regime = 0; regime < kEdgeRegimes; ++regime) {
            const EdgeTally& t = tally[regime];
            std::cout << "  regime " << regime << ": " << t.cases << "/" << t.values << "/"
                      << t.zeros << "/" << t.left << "/" << t.nonfinite << "/" << t.lattice
                      << "/" << t.boundaries << "/" << t.crossings << "\n";
            total += t.cases; values += t.values; zeros += t.zeros; left += t.left;
            nonfinite += t.nonfinite; lattice += t.lattice; beyond16 += t.beyond16;
            boundaries += t.boundaries; crossings += t.crossings;
        }
    }
    check(cudaFree(cases), "free edge corpus");
    if (!values || !zeros || !left || !nonfinite || !lattice || !boundaries || !crossings)
        throw std::runtime_error("edge corpus left a graded class empty");
    std::cout << "edge corpus: " << total << " cases; " << values << " positive candidates within"
              << " 2^-48 E + 2^-511 (" << beyond16 << " beyond 16uE), " << zeros
              << " exact zeros, " << left << " unchanged past FLT_MAX, " << nonfinite
              << " non-finite cases, " << lattice << " lattice candidates at or above (1 - 3u) d, "
              << boundaries << " boundary edges, " << crossings << " crossings\n";
}

// Random rings in seven regimes, located on the device by the shipped edge
// unit and on the host by exact rationals: boundary, then the winding number;
// with a non-finite coordinate, by the contract's non-finite rule.
void verify_ring_corpus(unsigned count) {
    RingCase* cases = nullptr;
    RingResult* results = nullptr;
    check(cudaMallocManaged(&cases, count * sizeof(RingCase)), "allocate ring corpus");
    check(cudaMallocManaged(&results, count * sizeof(RingResult)), "allocate ring results");
    generate_rings<<<(count + 255) / 256, 256>>>(cases, count, 0x8ebc6af09c88c6e3ULL);
    check(cudaGetLastError(), "launch ring generation");
    locate_rings<<<(count + 255) / 256, 256>>>(cases, results, count);
    check(cudaGetLastError(), "launch ring location");
    check(cudaDeviceSynchronize(), "synchronize ring corpus");
    unsigned long long boundary = 0, inside = 0, outside = 0, nonfinite = 0,
                       nonfinite_boundary = 0;
    for (unsigned i = 0; i < count; ++i) {
        const RingCase& r = cases[i];
        std::vector<oracle::Point> ring;
        bool all_finite = std::isfinite(r.px) && std::isfinite(r.py);
        for (int v = 0; v < r.vertices; ++v) {
            ring.push_back({r.x[v], r.y[v]});
            all_finite = all_finite && oracle::finite(ring.back());
        }
        if (!all_finite) {
            // contracts/distance-pairs.md: P lies on an edge of nonzero length
            // when it IEEE-equals an endpoint and the edge has no NaN; an edge
            // that reads NaN or an infinity adds no winding; finite edges
            // against a finite P as the exact oracle.
            const oracle::Point p{r.px, r.py};
            bool on = false;
            long long winding = 0;
            for (size_t e = 0; e + 1 < ring.size(); ++e) {
                const oracle::Point a = ring[e], b = ring[e + 1];
                if (oracle::finite(p) && oracle::finite(a) && oracle::finite(b)) {
                    if (!oracle::equal(a, b) && oracle::on_segment(p, a, b)) on = true;
                    else winding += oracle::winding_number({a, b}, p);
                } else if ((oracle::equal(p, a) || oracle::equal(p, b)) && !oracle::equal(a, b) &&
                           !any_nan({a.x, a.y, b.x, b.y})) {
                    on = true;
                }
            }
            ++nonfinite;
            nonfinite_boundary += on;
            if (bool(results[i].boundary) != on || (!on && results[i].winding != winding))
                throw std::runtime_error("ring corpus case " + std::to_string(i) +
                                         ": non-finite location differs from the contract");
            continue;
        }
        const oracle::Point p{r.px, r.py};
        const auto where = oracle::locate(ring, p);
        const bool on = where == oracle::Location::boundary;
        if (bool(results[i].boundary) != on ||
            (!on && results[i].winding != oracle::winding_number(ring, p)))
            throw std::runtime_error("ring corpus case " + std::to_string(i) +
                                     ": location differs from the exact winding number");
        (on ? boundary : where == oracle::Location::inside ? inside : outside) += 1;
    }
    check(cudaFree(cases), "free ring corpus");
    check(cudaFree(results), "free ring results");
    if (!boundary || !inside || !outside || !nonfinite || !nonfinite_boundary)
        throw std::runtime_error("ring corpus left a location empty");
    std::cout << "ring corpus: " << count << " rings located exactly (" << boundary
              << " boundary, " << inside << " inside, " << outside << " outside, " << nonfinite
              << " with a non-finite coordinate, " << nonfinite_boundary
              << " of them on the boundary)\n";
}

// A region-layout column of hand-built rows in managed memory.
struct Column {
    struct Row {
        uint8_t family;  // 1 Point, 2 LineString, 3 Polygon, 6 MultiPolygon
        std::vector<std::vector<std::vector<oracle::Point>>> parts;
    };
    std::vector<Row> rows;
    std::vector<void*> owned;

    template <class T>
    T* managed(const std::vector<T>& values) {
        T* data = nullptr;
        check(cudaMallocManaged(&data, std::max<size_t>(1, values.size()) * sizeof(T)),
              "allocate closure column");
        std::copy(values.begin(), values.end(), data);
        owned.push_back(data);
        return data;
    }

    cugeo_geometry_cuda::geometry::GeometryColumn view() {
        std::vector<double> coordinates;
        std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
        std::vector<uint8_t> states, families, dimensions;
        for (const auto& row : rows) {
            for (const auto& part : row.parts) {
                for (const auto& ring : part) {
                    for (const auto& v : ring) coordinates.insert(coordinates.end(), {v.x, v.y, 0, 0});
                    ring_coordinates.push_back(coordinates.size() / 4);
                }
                part_rings.push_back(ring_coordinates.size() - 1);
            }
            row_parts.push_back(part_rings.size() - 1);
            states.push_back(2);
            families.push_back(row.family);
            dimensions.push_back(0);
        }
        return {managed(coordinates), managed(row_parts), managed(part_rings),
                managed(ring_coordinates), managed(states), managed(families),
                managed(dimensions), rows.size(), part_rings.size() - 1,
                ring_coordinates.size() - 1, coordinates.size() / 4};
    }

    std::vector<oracle::Part> exact(size_t row) const {
        const auto kind = rows[row].family == 1   ? oracle::Part::point
                          : rows[row].family == 2 ? oracle::Part::line
                                                  : oracle::Part::polygon;
        std::vector<oracle::Part> out;
        for (const auto& part : rows[row].parts) out.push_back({kind, part});
        return out;
    }

    ~Column() {
        for (void* data : owned) cudaFree(data);
    }
};

std::vector<oracle::Point> square(double x, double y, double side, bool closed = true) {
    return {{x, y}, {x + side, y}, {x + side, y + side}, {x, y + side},
            closed ? oracle::Point{x, y} : oracle::Point{x, y + side / 2}};
}

// Closure is demanded only for consulted rings (contracts/distance-pairs.md).
// A pruned Point/Polygon pair still consults its shell.
void verify_closure_demand() {
    using P = std::vector<std::vector<oracle::Point>>;
    Column left, right;
    const auto point = [](double x, double y) {
        return Column::Row{1, {P{std::vector<oracle::Point>{{x, y}}}}};
    };
    const auto line = [](std::vector<oracle::Point> v) { return Column::Row{2, {P{v}}}; };
    left.rows = {point(1, 1),  point(10, 10),        point(0, 0),
                 point(3, 3),  point(7, 7),          line({{7, 7}, {9, 9}}),
                 line({{7, 7}, {7.5, 7.5}}),         Column::Row{3, {P{square(0, 0, 1)}}}};
    right.rows = {
        // 0, 1: an unclosed part and a closed part holding (1, 1), both orders.
        Column::Row{6, {P{square(0, 0, 4, false)}, P{square(0.5, 0.5, 1)}}},
        Column::Row{6, {P{square(0.5, 0.5, 1)}, P{square(0, 0, 4, false)}}},
        // 2: a closed hole holding (3, 3) before an unclosed hole holding (7, 7).
        Column::Row{3, {P{square(0, 0, 10), square(2, 2, 2), square(6, 6, 2, false)}}},
        // 3: the unclosed hole first.
        Column::Row{3, {P{square(0, 0, 10), square(2, 2, 2, false), square(6, 6, 2)}}},
        // 4: a closed part sqrt(2) from (0, 0), then an unclosed shell far away.
        Column::Row{6, {P{square(1, 1, 1)}, P{square(100, 100, 4, false)}}},
        // 5: as 4 with the far shell closed.
        Column::Row{6, {P{square(1, 1, 1)}, P{square(100, 100, 4)}}},
        // 6: an unclosed shell inside the unit square; 7: one far from it.
        Column::Row{3, {P{square(0.25, 0.25, 0.5, false)}}},
        Column::Row{3, {P{square(50, 50, 1, false)}}},
    };
    struct Case {
        uint64_t l, r;
        double radius;  // NaN: ST_Distance
        bool failed;
    };
    const double distance = std::nan("");
    const std::vector<Case> wanted = {
        {0, 0, distance, false},  // the closed second part decides
        {0, 1, distance, false},  // ... and as the first
        {1, 0, distance, true},   // no part decides
        {3, 2, distance, false},  // the closed first hole decides
        {4, 2, distance, true},   // the unclosed hole is consulted
        {4, 3, distance, true},   // the unclosed first hole is consulted before the second
        {5, 2, distance, false},  // the line meets the unclosed hole's curve
        {6, 2, distance, true},   // the line lies inside it, apart from its curve
        {6, 2, 1., false},        // ... within the radius of its curve
        {2, 4, distance, true},   // the pruned far shell is unclosed
        {2, 5, distance, false},  // ... closed
        {2, 4, 2., false},        // the near part decides within the radius
        {2, 4, 1., true},         // both parts pruned, the far shell unclosed
        {7, 6, distance, true},   // overlapping boxes consult the unclosed shell
        {7, 7, distance, false},  // boxes apart consult nothing
    };
    const auto l = left.view(), r = right.view();
    ClosureCase* cases = nullptr;
    ClosureResult* results = nullptr;
    check(cudaMallocManaged(&cases, wanted.size() * sizeof(ClosureCase)), "allocate closure cases");
    check(cudaMallocManaged(&results, wanted.size() * sizeof(ClosureResult)),
          "allocate closure results");
    for (size_t i = 0; i < wanted.size(); ++i) {
        const auto& w = wanted[i];
        const bool dwithin = !std::isnan(w.radius);
        cugeo_geometry_cuda::distance::Side a, b;
        a.regions = cugeo_geometry_cuda::geometry::RegionView(l);
        b.regions = cugeo_geometry_cuda::geometry::RegionView(r);
        a.region = b.region = true;
        a.evaluation_failure = b.evaluation_failure = &results[i].failed;
        cases[i] = {a, b, w.l, w.r, dwithin ? w.radius : 0., dwithin ? w.radius : INFINITY};
        results[i] = {0., false};
    }
    evaluate_closure<<<unsigned(wanted.size()), 32>>>(cases, results);
    check(cudaGetLastError(), "launch closure demand");
    check(cudaDeviceSynchronize(), "synchronize closure demand");
    unsigned long long failures = 0, zeros = 0;
    std::string errors;
    for (size_t i = 0; i < wanted.size(); ++i) {
        const auto& w = wanted[i];
        const auto& got = results[i];
        const bool meet = oracle::rows_meet(left.exact(w.l), right.exact(w.r));
        const bool dwithin = !std::isnan(w.radius);
        bool ok = got.failed == w.failed && got.value >= 0. && !std::signbit(got.value);
        if (!dwithin) ok = ok && (got.value == 0.) == meet;
        else if (!w.failed) ok = ok && got.value <= w.radius;
        if (!ok)
            errors += "\n  case " + std::to_string(i) + ": failed " + std::to_string(got.failed) +
                      " value " + std::to_string(got.value) + ", rows_meet " +
                      std::to_string(meet);
        failures += got.failed;
        zeros += !dwithin && meet;
    }
    check(cudaFree(cases), "free closure cases");
    check(cudaFree(results), "free closure results");
    if (!errors.empty()) throw std::runtime_error("closure demand differs from the contract" + errors);
    if (!failures || failures == wanted.size() || !zeros)
        throw std::runtime_error("closure demand cases decide one way only");
    std::cout << "closure demand: " << wanted.size() << " row pairs, " << failures
              << " owing the evaluation failure, " << zeros << " meeting by rows_meet\n";
}

// Accepted signs must satisfy (1 - 3u - 2^-100)|o| >
// (5u + 2^-100)|b| + 2^-1073, u = 2^-53; compare exactly at binade boundaries.
void verify_certain_margin() {
    std::vector<double> o, b;
    const auto binade_low = [](int e) {
        return e == 0 ? 0x1p-1074 : e == 2047 ? INFINITY : std::ldexp(1., e - 1023);
    };
    const auto binade_high = [](int e) {
        return e == 0 ? 0x1p-1022 - 0x1p-1074 : e == 2047 ? INFINITY : std::ldexp(2. - 0x1p-52, e - 1023);
    };
    for (int eo = 0; eo <= 2047; ++eo) {
        for (int eb = std::max(0, eo - 2); eb <= std::min(2047, eo + 52); ++eb)
            for (const double sign : {1., -1.}) {
                o.push_back(binade_low(eo));
                b.push_back(sign * binade_high(eb));
            }
        for (const double other : {0., std::nan("")}) {
            o.push_back(binade_low(eo));
            b.push_back(other);
        }
    }
    for (const double bad : {0., -0., std::nan("")}) {
        o.push_back(bad);
        b.push_back(1.);
    }
    const auto count = unsigned(o.size());
    double *d_o = nullptr, *d_b = nullptr;
    uint8_t* accepted = nullptr;
    check(cudaMallocManaged(&d_o, count * sizeof(double)), "allocate certain o");
    check(cudaMallocManaged(&d_b, count * sizeof(double)), "allocate certain b");
    check(cudaMallocManaged(&accepted, count), "allocate certain results");
    std::copy(o.begin(), o.end(), d_o);
    std::copy(b.begin(), b.end(), d_b);
    evaluate_certain<<<(count + 255) / 256, 256>>>(d_o, d_b, accepted, count);
    check(cudaGetLastError(), "launch certain");
    check(cudaDeviceSynchronize(), "synchronize certain");
    const auto bound_o = oracle::Dyadic::power(0) - oracle::Dyadic::power(-53) * oracle::Dyadic::of(3.) -
                         oracle::Dyadic::power(-100);
    const auto bound_b = oracle::Dyadic::power(-53) * oracle::Dyadic::of(5.) + oracle::Dyadic::power(-100);
    const auto floor = oracle::Dyadic::power(-1073);
    unsigned long long taken = 0;
    std::vector<uint8_t> strongest(2048, 0);
    for (unsigned i = 0; i < count; ++i) {
        if (!accepted[i]) continue;
        ++taken;
        const bool sound = std::isfinite(o[i]) && std::isfinite(b[i]) &&
                           compare(bound_o * oracle::Dyadic::of(std::fabs(o[i])),
                                   bound_b * oracle::Dyadic::of(std::fabs(b[i])) + floor) > 0;
        if (!sound) {
            char text[96];
            std::snprintf(text, sizeof(text), "o %a, b %a", o[i], b[i]);
            throw std::runtime_error(std::string("certain accepts a pair its bound does not cover: ") +
                                     text);
        }
        int eo = 0, eb = 0;
        std::frexp(o[i], &eo);
        std::frexp(b[i], &eb);
        if (o[i] >= 0x1p-1022 && std::fabs(b[i]) >= 0x1p-1022 && eb - eo == 48)
            strongest[eo + 1022] = 1;
    }
    for (int eo = 1; eo + 48 <= 2046; ++eo)
        if (!strongest[eo])
            throw std::runtime_error("certain rejects Eb = Eo + 48 at Eo " + std::to_string(eo));
    check(cudaFree(d_o), "free certain o");
    check(cudaFree(d_b), "free certain b");
    check(cudaFree(accepted), "free certain results");
    std::cout << "orientation filter margin: " << count << " boundary pairs, " << taken
              << " accepted, each within the operation sequence's bound\n";
}

}  // namespace

int main() {
    try {
        int* failure = nullptr;
        check(cudaMallocManaged(&failure, sizeof(*failure)), "allocate result");
        *failure = 0;
        verify_traversal_policies<<<1, 1>>>(failure);
        check(cudaGetLastError(), "launch traversal policy checks");
        check(cudaDeviceSynchronize(), "synchronize traversal policy checks");
        const int result = *failure;
        if (result) {
            check(cudaFree(failure), "free result");
            throw std::runtime_error("traversal policy check " +
                                     std::to_string(result) + " failed");
        }

        *failure = 0;
        verify_underflow_witness<<<1, 1>>>(failure);
        check(cudaGetLastError(), "launch sliver witness");
        check(cudaDeviceSynchronize(), "synchronize sliver witness");
        const int witness_result = *failure;
        if (witness_result) {
            check(cudaFree(failure), "free result");
            throw std::runtime_error("subnormal sliver witness " +
                                     std::to_string(witness_result) + " failed");
        }
        verify_witness_edges();

        unsigned long long* counters = nullptr;
        check(cudaMallocManaged(&counters, 12 * sizeof(*counters)), "allocate counters");
        for (unsigned i = 0; i < 12; ++i) counters[i] = 0;
        *failure = 0;
        constexpr unsigned blocks = 1024, threads = 256, per_thread = 64;
        verify_index_bound<<<blocks, threads>>>(failure, counters, per_thread);
        check(cudaGetLastError(), "launch index bound checks");
        check(cudaDeviceSynchronize(), "synchronize index bound checks");
        if (!*failure) {
            verify_binary32_table<<<1, 1>>>(failure, counters);
            check(cudaGetLastError(), "launch binary32 table");
            check(cudaDeviceSynchronize(), "synchronize binary32 table");
        }
        const int bound_result = *failure;
        const unsigned long long checked = counters[0], pruned = counters[1],
                                 lattice = counters[2], deficit = counters[3],
                                 lattice_deficit = counters[4], offered = counters[5],
                                 old_pruned = counters[6], decided = counters[7],
                                 skipped = counters[8], enveloped = counters[9],
                                 table_decided = counters[10],
                                 table_enveloped = counters[11];
        check(cudaFree(counters), "free counters");
        if (bound_result)
            throw std::runtime_error("proximity index bound check " +
                                     std::to_string(bound_result) + " failed");
        if (!checked || !pruned || !decided || !skipped || !enveloped || !table_decided ||
            !table_enveloped)
            throw std::runtime_error("proximity index bound harness exercised nothing");
        std::cout << "proximity index bound differential: " << checked
                  << " cases (" << lattice << " lattice), " << pruned
                  << " pruning rejections verified against the unpruned evaluator;"
                  << " worst gap deficit " << (double(deficit) / 1048576.)
                  << " DBL_EPSILON*magnitude (guard 64), worst lattice relative"
                  << " deficit " << (double(lattice_deficit) / 1048576.)
                  << "u (shave 8u); pruned " << pruned << " of " << offered
                  << " probes against " << old_pruned
                  << " for the retired L-infinity/two bound; binary32 decided "
                  << decided << " probes and skipped " << skipped
                  << " edges, each checked; the envelope test rejected " << enveloped
                  << " probes; the fixed table decided " << table_decided
                  << " probes and its envelope test rejected " << table_enveloped << "\n";
        *failure = 0;
        unsigned long long* hard = nullptr;
        check(cudaMallocManaged(&hard, sizeof(*hard)), "allocate structure counter");
        *hard = 0;
        verify_membership_structures<<<1, 1>>>(failure, hard);
        check(cudaGetLastError(), "launch membership structures");
        check(cudaDeviceSynchronize(), "synchronize membership structures");
        const int structure_result = *failure;
        const unsigned long long structure_hard = *hard;
        check(cudaFree(hard), "free structure counter");
        if (structure_result) {
            check(cudaFree(failure), "free result");
            throw std::runtime_error("membership structure check " +
                                     std::to_string(structure_result) + " failed");
        }
        if (!structure_hard)
            throw std::runtime_error("membership structure checks never left the normal range");
        std::cout << "membership structure checks: multipart shell/hole/second part,"
                  << " both windings, per-axis dyadic shifts to the subnormal floor and to"
                  << " saturation; " << structure_hard
                  << " ring probes with an orientation term outside the normal range\n";

        *failure = 0;
        verify_membership_witness<<<1, 1>>>(failure);
        check(cudaGetLastError(), "launch membership witness");
        check(cudaDeviceSynchronize(), "synchronize membership witness");
        const int membership_witness_result = *failure;
        if (membership_witness_result) {
            check(cudaFree(failure), "free result");
            throw std::runtime_error("subnormal membership witness " +
                                     std::to_string(membership_witness_result) + " failed");
        }

        *failure = 0;
        verify_membership_overflow_witness<<<1, 1>>>(failure);
        check(cudaGetLastError(), "launch membership overflow witness");
        check(cudaDeviceSynchronize(), "synchronize membership overflow witness");
        const int overflow_witness_result = *failure;
        if (overflow_witness_result) {
            check(cudaFree(failure), "free result");
            throw std::runtime_error("saturated membership witness " +
                                     std::to_string(overflow_witness_result) + " failed");
        }

        unsigned long long* parity = nullptr;
        check(cudaMallocManaged(&parity, 3 * sizeof(*parity)), "allocate parity counters");
        for (unsigned i = 0; i < 3; ++i) parity[i] = 0;
        *failure = 0;
        verify_membership_parity<<<blocks, threads>>>(failure, parity, 5 * per_thread);
        check(cudaGetLastError(), "launch membership parity oracle");
        check(cudaDeviceSynchronize(), "synchronize membership parity oracle");
        const int parity_result = *failure;
        const unsigned long long parity_checked = parity[0], parity_hard = parity[1],
                                 parity_boundaries = parity[2];
        check(cudaFree(parity), "free parity counters");
        if (parity_result)
            throw std::runtime_error("membership parity oracle " +
                                     std::to_string(parity_result) + " failed");
        if (!parity_checked || !parity_hard)
            throw std::runtime_error("membership parity oracle never reached the "
                                     "subnormal regime");
        std::cout << "membership dyadic parity oracle: " << parity_checked
                  << " integer rings rescaled into the subnormal range (" << parity_boundaries
                  << " on the boundary, " << parity_hard
                  << " with an orientation term outside the normal range) classify exactly as"
                  << " unscaled\n";

        unsigned long long* overflow_parity = nullptr;
        check(cudaMallocManaged(&overflow_parity, 2 * sizeof(*overflow_parity)),
              "allocate overflow parity counters");
        for (unsigned i = 0; i < 2; ++i) overflow_parity[i] = 0;
        *failure = 0;
        verify_membership_overflow_parity<<<blocks, threads>>>(failure, overflow_parity,
                                                              5 * per_thread);
        check(cudaGetLastError(), "launch membership overflow parity oracle");
        check(cudaDeviceSynchronize(), "synchronize membership overflow parity oracle");
        const int overflow_parity_result = *failure;
        const unsigned long long overflow_checked = overflow_parity[0],
                                 overflow_saturating = overflow_parity[1];
        check(cudaFree(overflow_parity), "free overflow parity counters");
        if (overflow_parity_result)
            throw std::runtime_error("membership overflow parity oracle " +
                                     std::to_string(overflow_parity_result) + " failed");
        if (!overflow_checked || !overflow_saturating)
            throw std::runtime_error("membership overflow parity oracle never reached the "
                                     "saturated regime");
        std::cout << "membership dyadic parity oracle, overflow end: " << overflow_checked
                  << " integer rings rescaled until their orientation terms saturate ("
                  << overflow_saturating << " with a saturated edge) classify exactly as"
                  << " unscaled\n";

        verify_edge_corpus(1u << 16);
        verify_ring_corpus(1u << 16);
        verify_closure_demand();
        verify_certain_margin();

        check(cudaFree(failure), "free result");
        std::cout << "proximity traversal policies pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

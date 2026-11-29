// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: hand-built adversarial corpora for the ring clip and ring facts
// differentials, against the box [0, 10]^2 and degenerate boxes (zero width,
// zero height, a point, signed-zero sides, inverted, touching, unbounded):
// - the box itself in both orientations and every rotation, vertices on its
//   sides and corners, collinear runs along each side, rings inside, beyond
//   each side, in each corner region and around the box;
// - rings that leave and re-enter one side in teeth of 3 to 33 points, and
//   runs of 3 to 6 and 31 to 66 points beyond one side starting at every
//   offset around 32-point chunk and 1024-point group ends (some with a
//   point on or beyond another side's line, or with a NaN ordinate, at the
//   run's first, middle or last point), each at every rotation or every
//   rotation near a run end (so point 0 lies inside, outside and at each end
//   of a run);
// - whole chunks or 1024-point groups beyond one side with one point whose
//   region their boxes do not show (on another side's line, at a corner, or
//   with a NaN ordinate; see Special); short last chunks beyond one side
//   after whole chunks beyond another;
// - unclosed stored rings whose last chunk lies beyond a side;
// - repeated vertices, repeated closing vertices, rings of one or two
//   distinct points, signed zeros on the box sides, subnormal and huge
//   coordinates (crossings that overflow);
// - contacts with sides at +0 and -0 by points with zeros of either sign
//   (kept in small): stored points on a side or at a corner entered or
//   left from outside, crossings along a zero ordinate, rings that return
//   from outside to the point they left C through, to q0 or to a point of
//   their exit segment short of the exit, rings that leave C and return
//   to a repeat of a stored point in C before a stored zero on a side or
//   at a corner, rings that pass a corner outside C and enter at it, and a
//   last stored point equal to point 0;
// - ccw cases: flat rings, highest point repeated, at index 0, at chunk
//   ends, plateaus, bow ties and zero-area spikes, huge magnitudes, NaN and
//   infinite ordinates.
// And a group-aligned corpus with an empty second column, and a long batch:
// rings with no run beyond a side whose segments total more than 2^25.
// Does not own: the generated corpora (ring_corpus.hpp), the code under test
// or its oracle.

#include "ring_corpus.hpp"

#include <algorithm>
#include <cfloat>

namespace ring_corpus {

// An open ring (no closing point) closed after starting at vertex k.
inline Ring rotated(const Ring& open, uint64_t k) {
    Ring out;
    for (uint64_t i = 0; i < open.size(); ++i) out.push_back(open[(k + i) % open.size()]);
    return closed(out);
}

inline Ring scaled(Ring r, double s, P shift = {0, 0}) {
    for (P& p : r) p = {p.x * s + shift.x, p.y * s + shift.y};
    return r;
}

// A point beyond side `edge` of [0, 10]^2 (0 bottom, 1 right, 2 top, 3
// left) by `o` (o = 0: on the side), at parameter t along the side.
inline P past(int edge, double t, double o) {
    switch (edge) {
        case 0: return {0.5 + 9.0 * t, -o};
        case 1: return {10.0 + o, 0.5 + 9.0 * t};
        case 2: return {9.5 - 9.0 * t, 10.0 + o};
        default: return {-o, 9.5 - 9.0 * t};
    }
}

// Points of a run beyond side `edge` of [0, 10]^2 whose region the run's
// chunk and group boxes do not show (they leave NaN ordinates out):
// - kOnBottom, kOnRight, kOnTop, kOnLeft: the run's first point on that
//   side's line (any side but the run's own);
// - kNanX, kNanY, kNanXY: the run's first point with NaN ordinates, after a
//   point below the box;
// - kCorner, kOtherCorner: a point of the run at a corner of the run's side
//   and another one, after a point far beyond the run's side.
enum Special { kOnBottom, kOnRight, kOnTop, kOnLeft, kNanX, kNanY, kNanXY, kCorner, kOtherCorner, kSpecials };

// Whether `special` applies to a run past `edge`.
constexpr bool applies(int special, int edge) {
    if (special <= kOnLeft) return special != edge;
    if (special == kCorner) return edge > 0;
    if (special == kOtherCorner) return edge == 3;
    return true;
}

constexpr int on_line_specials(int edge) {
    int n = 0;
    for (int special = kOnBottom; special <= kOnLeft; ++special) n += applies(special, edge);
    return n;
}
static_assert(on_line_specials(0) == 3 && on_line_specials(1) == 3 && on_line_specials(2) == 3 &&
                  on_line_specials(3) == 3,
              "every run gets an on-line special on each of the other three sides");

// Makes the run point `at` of `open` (and the one before it) `special`.
inline void mark(Rng& rng, Ring& open, uint64_t at, int edge, int special) {
    P& p = open[at];
    P& before = open[(at + open.size() - 1) % open.size()];
    switch (special) {
        case kOnBottom: p.y = 0.0; return;
        case kOnRight: p.x = 10.0; return;
        case kOnTop: p.y = 10.0; return;
        case kOnLeft: p.x = 0.0; return;
        case kNanX: p.x = NAN; break;
        case kNanY: p.y = NAN; break;
        case kNanXY: p = {NAN, NAN}; break;
        default: {
            // The corner of the run's side and side `k`.
            const int k = edge == 1 ? 0 : (edge == 2 ? 1 : (special == kCorner ? 0 : 2));
            p = {edge == 3 ? 0.0 : 10.0, (k == 2 || edge == 2) ? 10.0 : 0.0};
            before = past(edge, rng.uniform(), rng.range(100.0, 1000.0));
            return;
        }
    }
    before = {rng.range(0.5, 9.5), -rng.range(0.1, 3.0)};
}

inline Corpus edge_cases(uint64_t seed, bool small) {
    Rng rng(seed);
    Corpus c;
    c.name = "edges-" + std::to_string(seed);
    const std::vector<seg::Box> boxes = {
        {0, 0, 10, 10},           {5, 0, 5, 10},       {0, 5, 10, 5},
        {5, 5, 5, 5},             {-0.0, -0.0, 10, 10}, {0, 0, 0, 10},
        {10, 10, 0, 0},           {10, 0, 20, 10},      {-1e308, -1e308, 1e308, 1e308},
        {2.5, 2.5, 7.5, 7.5}};
    // Every ring against every box, and one box fitted to it (small: a third
    // of the rings, against the first box, another one and the fitted one).
    auto add = [&](const Ring& r) {
        if (small && !rng.chance(1.0 / 3.0)) return;
        const auto added = c.add(r, rng);
        if (small) {
            c.clip(added, boxes[0]);
            c.clip(added, boxes[1 + rng.below(boxes.size() - 1)]);
        } else {
            for (const auto& b : boxes) c.clip(added, b);
        }
        c.clip(added, box_for(rng, r));
    };
    // All rotations of an open ring, or those within `near` of a listed start.
    auto rotations = [&](const Ring& open, const std::vector<uint64_t>& starts, uint64_t near) {
        if (starts.empty() || open.size() <= 64) {
            for (uint64_t k = 0; k < open.size(); ++k) add(rotated(open, k));
            return;
        }
        for (uint64_t s : starts)
            for (uint64_t d = 0; d <= 2 * near; ++d)
                add(rotated(open, (s + open.size() + d - near) % open.size()));
    };
    auto reversed = [](Ring r) {
        std::reverse(r.begin(), r.end());
        return r;
    };

    // The box, its edges and corners.
    const Ring square{{0, 0}, {10, 0}, {10, 10}, {0, 10}};
    const Ring octagon{{0, 0}, {5, 0}, {10, 0}, {10, 5}, {10, 10}, {5, 10}, {0, 10}, {0, 5}};
    rotations(square, {}, 0);
    rotations(reversed(square), {}, 0);
    rotations(octagon, {}, 0);
    rotations(reversed(octagon), {}, 0);
    // Collinear runs exactly on each edge, closed through the centre or a far
    // point.
    for (int edge = 0; edge < 4; ++edge)
        for (uint64_t run : {3, 4, 5, 6, 7, 33, 40}) {
            for (int far = 0; far < 2; ++far) {
                Ring open;
                for (uint64_t i = 0; i <= run; ++i)
                    open.push_back(past(edge, double(i) / double(run), 0.0));
                open.push_back(far ? P{5.0 + 40.0 * (edge == 1) - 40.0 * (edge == 3),
                                       5.0 + 40.0 * (edge == 2) - 40.0 * (edge == 0)}
                                   : P{5, 5});
                rotations(open, {0, run}, small ? 1 : 3);
            }
        }
    // Inside, past each edge, in each corner region, around the box.
    add(closed({{3, 3}, {7, 3}, {7, 7}, {3, 7}}));
    for (const P& at : std::vector<P>{{25, 5}, {5, 25}, {-15, 5}, {5, -15}, {25, 25}, {-15, -15},
                                      {25, -15}, {-15, 25}})
        add(star(rng, at, 40, 2.0, 4.0));
    add(closed({{-5, -5}, {15, -5}, {15, 15}, {-5, 15}}));
    add(closed({{-5, -5}, {-5, 15}, {15, 15}, {15, -5}}));

    // Teeth leaving and re-entering one edge: `tooth` points past it, then
    // `tooth` inside, repeated; every rotation of short rings.
    for (int edge = 0; edge < 4; ++edge)
        for (uint64_t tooth : {3, 4, 5, 6, 31, 32, 33}) {
            Ring open;
            const uint64_t teeth = tooth > 6 ? 3 : 4;
            for (uint64_t k = 0; k < 2 * teeth; ++k)
                for (uint64_t i = 0; i < tooth; ++i) {
                    const double t = double(k * tooth + i) / double(2 * teeth * tooth);
                    open.push_back(past(edge, t, k % 2 == 0 ? rng.range(0.0, 3.0) : -rng.range(0.5, 4.0)));
                }
            std::vector<uint64_t> starts;
            for (uint64_t k = 0; k < 2 * teeth; ++k) starts.push_back(k * tooth);
            rotations(open, starts, small ? 1 : 3);
        }
    // Runs of `run` points beyond one side starting at `start` of a ring
    // otherwise crossing the box, at chunk ends; the runs beyond sides 1-3
    // also reach a corner region in half the rings.
    const std::vector<uint64_t> runs = small ? std::vector<uint64_t>{4, 5, 32, 33, 65}
                                             : std::vector<uint64_t>{3, 4, 5, 6, 31, 32, 33, 34,
                                                                     63, 64, 65, 66};
    const std::vector<uint64_t> starts = small ? std::vector<uint64_t>{0, 31, 32}
                                               : std::vector<uint64_t>{0, 1, 27, 28, 31, 32, 33,
                                                                       59, 63, 64};
    for (int edge = 0; edge < 4; ++edge)
        for (uint64_t run : runs)
            for (uint64_t start : starts) {
                const uint64_t n = 140;
                const bool corner = rng.chance(0.5), nan = !corner && rng.chance(0.3);
                // The run's first, middle or last point is the special one.
                const uint64_t at = start + std::vector<uint64_t>{0, run / 2, run - 1}[rng.below(3)];
                Ring open;
                for (uint64_t i = 0; i < n; ++i) {
                    if (i >= start && i < start + run) {
                        P p = past(edge, double(i - start) / double(run), rng.range(0.0, 2.0));
                        // One point on (or beyond) another side's line, or
                        // with a NaN ordinate.
                        if (nan && i == at) {
                            if (rng.chance(0.5)) p.x = NAN;
                            else p.y = NAN;
                        } else if (corner && i == at) {
                            const double o = rng.chance(0.7) ? 0.0 : rng.range(0.0, 2.0);
                            switch ((edge + 1 + rng.below(3)) % 4) {
                                case 0: p.y = -o; break;
                                case 1: p.x = 10.0 + o; break;
                                case 2: p.y = 10.0 + o; break;
                                default: p.x = -o; break;
                            }
                        }
                        open.push_back(p);
                    } else {
                        open.push_back({rng.range(-3, 13), rng.range(-3, 13)});
                    }
                }
                add(closed(open));
                if (!small) add(rotated(open, (start + run) % n));
            }
    // Two whole chunks beyond one side with a special point (`mark`), after a
    // point inside the box, at the ring's start and later.
    for (int edge = 0; edge < 4; ++edge)
        for (int special = 0; special < kSpecials; ++special)
            for (uint64_t start : {0ull, 32ull, 64ull}) {
                if (!applies(special, edge)) continue;
                const uint64_t n = 160, run = 65;
                Ring open;
                for (uint64_t i = 0; i < n; ++i)
                    open.push_back(i >= start && i < start + run
                                       ? past(edge, double(i - start) / double(run), rng.range(0.1, 2.0))
                                       : P{rng.range(0.5, 9.5), rng.range(0.5, 9.5)});
                mark(rng, open, special >= kCorner ? start + 16 : start, edge, special);
                add(closed(open));
                if (!small) add(rotated(open, start + run));
            }
    // A short last chunk beyond side 1, 2 or 3 after 32 k points beyond side
    // 0.
    for (int edge = 1; edge < 4; ++edge)
        for (uint64_t chunks : {1ull, 2ull})
            for (uint64_t tail = 1; tail <= 6; ++tail)
                for (int variant = 0; variant < (small ? 1 : 4); ++variant) {
                    Ring open;
                    for (uint64_t i = 0; i < 32 * chunks; ++i)
                        open.push_back(past(0, (double(i) + 0.5) / double(32 * chunks),
                                            rng.range(0.1, 3.0)));
                    for (uint64_t i = 0; i < tail; ++i)
                        open.push_back(past(edge, (double(i) + 0.5) / double(tail),
                                            variant % 2 ? 0.0 : rng.range(0.1, 3.0)));
                    add(closed(open));
                }
    // The same at the end of a 1024-point chunk group.
    for (int edge = 0; edge < 4; ++edge)
        for (uint64_t start : {1000ull, 1019ull, 1020ull, 1023ull, 1024ull}) {
            Ring open;
            for (uint64_t i = 0; i < 1200; ++i)
                open.push_back(i >= start && i < start + 70
                                   ? past(edge, double(i - start) / 70.0, rng.range(0.0, 2.0))
                                   : (i < 990 ? past(edge, double(i) / 990.0, rng.range(0.0, 2.0))
                                              : P{rng.range(-3, 13), rng.range(-3, 13)}));
            add(closed(open));
            add(rotated(open, start));
            add(rotated(open, start + 1));
        }

    // Repeated vertices and closings, one or two distinct points.
    for (uint64_t r : {2, 3, 33}) {
        Ring open;
        for (const P& p : octagon)
            for (uint64_t k = 0; k < r; ++k) open.push_back(p);
        rotations(open, {0, r - 1, r}, 1);
    }
    {
        Ring r = closed(octagon);
        r.push_back(r.front());
        r.push_back(r.front());
        add(r);
        add(Ring(40, P{5, 5}));
        add(Ring(40, P{0, 0}));
        Ring two;
        for (int i = 0; i < 41; ++i) two.push_back(i % 2 ? P{20, 5} : P{5, 5});
        add(two);
        add(Ring{{5, 5}, {5, 5}});
        add(Ring{{5, 5}});
        add(Ring{});
    }
    // Signed zeros on the edges of a box at 0.
    for (int k = 0; k < (small ? 4 : 16); ++k) {
        Ring open;
        for (const P& p : octagon)
            open.push_back({p.x == 0 && rng.chance(0.5) ? -0.0 : p.x,
                            p.y == 0 && rng.chance(0.5) ? -0.0 : p.y});
        open.push_back({-0.0, 5});
        open.push_back({5, -0.0});
        rotations(open, {}, 0);
    }
    // Contacts with zero sides, at every rotation: boxes [0, 2]^2 and
    // [-2, 0]^2 with zeros of either sign, rings near the zero corner
    // (mirrored for the second) with zeros of either sign.
    for (const double zb : {0.0, -0.0}) {
        const seg::Box low{zb, zb, 2, 2}, high{-2, -2, zb, zb};
        for (const double z : {0.0, -0.0})
            for (const double w : {0.0, -0.0}) {
                const std::vector<Ring> contacts = {
                    {{-1, 1}, {z, 0.5}, {1, 1}},
                    {{1, -1}, {0.5, z}, {1, 1}},
                    {{1, 1}, {z, 0.5}, {-1, 1}},
                    {{-1, -1}, {z, w}, {1, 1}, {-1, 1}},
                    {{-1, 1}, {z, w}, {1, -1}, {1, 1}},
                    {{1, 1}, {z, w}, {-1, -1}, {1, 0.5}},
                    {{-1, w}, {1, w}, {1, 1}, {-1, 1}},
                    {{z, -1}, {z, 1}, {1, 1}, {1, -1}},
                    {{1, 0.5}, {-1, 0.5}, {z, 0.5}, {1, 1.5}},
                    {{0.5, 1}, {0.5, -1}, {0.5, z}, {1.5, 1}},
                    {{-1, 0.5}, {z, 0.5}, {1, 1}, {1, 0.2}},
                    {{w, 0.5}, {1, 0}, {1, 1}, {z, 0.5}},
                    {{1, 1}, {1, -1}, {-1, -1}, {-1, w}, {z, w}},
                    {{1, 1}, {-1, 1}, {-1, -1}, {z, -1}, {z, w}},
                    {{z, 1}, {z, 3}, {w, 1.5}, {1, 1}},
                    {{1, z}, {3, z}, {1.5, w}, {1, 1}},
                    {{1, 1}, {-1, 1}, {1, 1}, {z, 1}, {1, w}},
                    {{1, 1}, {1, -1}, {1, 1}, {1, z}, {w, 1}},
                    {{1, 1}, {z, 1}, {1, 1}, {-1, 1}, {1, 1}, {w, 1}, {1, 0.5}},
                    {{1, 1}, {-1, -1}, {1, 1}, {z, w}, {1, 0.5}},
                    {{1, 1}, {-1, 1}, {1, 1}, {1, 1}, {z, 1}, {z, 1}, {1, 0.5}}};
                for (const Ring& open : contacts)
                    for (uint64_t k = 0; k < open.size(); ++k) {
                        const Ring ring = rotated(open, k);
                        Ring mirror;
                        for (const P& p : ring) mirror.push_back({-p.x, -p.y});
                        const auto a = c.add(ring, rng), b = c.add(mirror, rng);
                        c.clip(a, low);
                        c.clip(b, high);
                    }
            }
    }
    // A ring that leaves C along a side and returns to a stored -0 on that
    // side below its exit, and one that leaves C at (0, 1), returns to a
    // repeat of a stored point in C and then reaches a stored (-0, 1).
    for (const Ring& ring : {closed({{0, 1}, {0, 3}, {-0.0, 1.5}, {1, 1}}),
                             closed({{1, 1}, {-1, 1}, {1, 1}, {-0.0, 1}, {1, 0}})}) {
        const auto added = c.add(ring, rng);
        c.clip(added, {0, -2, 2, 2});
    }
    // Subnormal and huge coordinates, crossings that overflow.
    for (double s : {1e-310, 1e300, 1.7e307}) {
        add(scaled(closed(octagon), s));
        add(scaled(star(rng, {5, 5}, 50, 1.0, 9.0), s));
    }
    // Unclosed stored rings (point n - 1 read as point 0, which lies inside):
    // every stored point but point 0 beyond one side, so the last chunk's
    // box lies beyond it while its last segment enters the box. Kept in
    // small too.
    for (int edge = 0; edge < 4; ++edge)
        for (uint64_t n : {40, 64, 65, 97}) {
            Ring open{{5, 5}};
            for (uint64_t i = 1; i < n; ++i)
                open.push_back(past(edge, double(i) / double(n), rng.range(0.5, 3.0)));
            Ring back{open.front()};
            back.insert(back.end(), open.rbegin(), open.rend() - 1);
            for (const Ring& ring : {open, back}) {
                const auto added = c.add(ring, rng);
                c.clip(added, boxes[0]);
                c.clip(added, box_for(rng, ring));
            }
        }
    add(closed({{-DBL_MAX, 5}, {DBL_MAX, 5}, {5, DBL_MAX}, {5, -DBL_MAX}}));
    add(closed({{-DBL_MAX, -DBL_MAX}, {DBL_MAX, 7}, {7, DBL_MAX}}));

    // ccw: flat, repeated top, top first, plateaus, bow ties, spikes.
    const std::vector<Ring> orient = {
        {{0, 5}, {10, 5}, {5, 5}, {0, 5}},
        {{0, 0}, {5, 10}, {5, 10}, {10, 0}, {0, 0}},
        {{5, 10}, {0, 0}, {10, 0}, {5, 10}},
        {{5, 10}, {10, 0}, {0, 0}, {5, 10}},
        {{0, 0}, {2, 10}, {4, 0}, {6, 10}, {8, 0}, {0, 0}},
        {{0, 0}, {2, 10}, {6, 10}, {8, 0}, {0, 0}},
        {{0, 0}, {8, 0}, {6, 10}, {2, 10}, {0, 0}},
        {{0, 0}, {10, 10}, {10, 0}, {0, 10}, {0, 0}},
        {{0, 0}, {10, 0}, {10, 10}, {10, 0}, {0, 0}},
        {{0, 0}, {10, 0}, {5, 10}, {5, 10}, {5, 10}, {0, 0}},
        {{0, NAN}, {10, 0}, {5, 10}, {0, NAN}},
        {{0, 0}, {10, NAN}, {5, 10}, {0, 0}},
        {{0, 0}, {10, 0}, {5, INFINITY}, {0, 0}},
        {{0, -INFINITY}, {10, 0}, {5, 10}, {0, -INFINITY}},
        {{1e15, 1e15}, {1e15 + 1, 1e15 + 2}, {1e15 + 2, 1e15 + 4}, {1e15 + 1, 1e15}, {1e15, 1e15}},
        {{0, 0}, {1e-300, 1e-300}, {2e-300, 0}, {0, 0}}};
    for (const Ring& r : orient) {
        add(r);
        Ring open(r.begin(), r.end() - 1);
        for (uint64_t k = 1; k < open.size(); ++k) add(rotated(open, k));
    }
    // The highest point at and around chunk ends.
    for (uint64_t top : {0, 1, 30, 31, 32, 33, 63, 64, 65}) {
        Ring open;
        const uint64_t n = 70;
        for (uint64_t i = 0; i < n; ++i) {
            const double a = 2.0 * M_PI * double((i + n - top) % n) / double(n) + M_PI / 2;
            open.push_back({5 + 4 * std::cos(a), 5 + 4 * std::sin(a)});
        }
        add(closed(open));
        add(closed(reversed(open)));
        open[(top + 1) % n].y = open[top].y;  // a plateau across the chunk end
        add(closed(open));
    }
    return c;
}

// Rings whose first or second 1024-point chunk group lies beyond one side,
// with a special point (`mark`) or none. Every ring is in the first column
// and holds a whole number of groups, so its groups are the column's; the
// second column is empty.
inline Corpus group_runs(uint64_t seed) {
    Rng rng(seed);
    Corpus c;
    c.name = "group-runs";
    const seg::Box unit{0, 0, 10, 10};
    for (int edge = 0; edge < 4; ++edge)
        for (int special = -1; special < kSpecials; ++special)
            for (uint64_t group : {0ull, 1ull}) {
                if (special >= 0 && !applies(special, edge)) continue;
                // Stored points 0..3071, the last closing: the group and the
                // point after it are beyond the side.
                const uint64_t n = 3071, start = 1024 * group;
                Ring open;
                for (uint64_t i = 0; i < n; ++i)
                    open.push_back(i >= start && i <= start + 1024
                                       ? past(edge, double(i - start) / 1024.0, rng.range(0.1, 2.0))
                                       : P{rng.range(-3.0, 13.0), rng.range(-3.0, 13.0)});
                if (special >= 0) mark(rng, open, special >= kCorner ? start + 512 : start, edge, special);
                const uint64_t ring = c.column[0].add(closed(open));
                c.clip({0, ring}, unit);
            }
    return c;
}

// Rings that alternate inside and outside the box, so no chunk is beyond
// a side, whose segments total more than 2^25 (more than the shortest
// pieces of a batch fill on the devices the tests run on).
inline Corpus long_batch(uint64_t seed) {
    Rng rng(seed);
    Corpus c;
    c.name = "long-batch";
    const seg::Box unit{0, 0, 10, 10};
    while (c.segments() <= (uint64_t(1) << 25)) {
        const auto added = c.add(zigzag(rng, unit, 30000 + rng.below(1000)), rng);
        c.clip(added, unit);
    }
    return c;
}

}  // namespace ring_corpus

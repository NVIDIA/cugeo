// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the oracle test of the buffer curves' vertex filter
// (src/device/buffer_points.cu write_curves) over generated candidates:
// every curve's points equal, bit for bit, those one thread gets by feeding
// the same candidates to the model's filter (buffer_model::Filter,
// buffer_curve_model.cuh) and closing it, a curve of fewer than 2 points
// dropped and a copied ring kept as it is. Candidates: anchor-free runs over many tiles
// whose candidates lie a fixed fraction of the minimum distance apart, so
// the states a tile may be entered in never merge, from half a candidate
// to more candidates per minimum distance than a tile walks states (those
// tiles entered beyond the walked states, which the test shows happen);
// tiles entered at chosen depths around the entry states' warps and their
// end; random spacing with repeats and anchors; dense and sparse stretches
// mixed; NaN and infinite candidates at and around tile boundaries; curves
// of 0, 1 and 2 candidates, curves ending on tile boundaries and copied
// rings in one call; a curve starting inside a tile where its predecessor
// ends; distances below and above the anchors' range and the band the root
// is taken in; the keep test's boundary (a candidate exactly the minimum
// distance from the last kept one, and the band's edges); and, without
// --small, a run of more tiles than one grid of the entry walks covers whose
// last tiles need the walks run last. Each fixture runs at the device's
// shape (write_curves as the buffer calls it) and through the shaped entry
// at 32 wide by 32 entries (the narrowest the device rule picks) and 256
// wide by 64 (entries below the width); a call at a forced shape allocates
// what the same call at the device's shape does but for the tile records,
// whose bytes are the contract's exactly, partial last tiles among them.
// The device's shape is the
// rule's at its lanes and wave, entries equal to the width, and the rule is
// pinned at chosen lanes and waves; the cutoff weighs resolve_kernel's hops
// (a short run that one wave of entry walks would shorten but its hops
// lengthen is walked by one thread); invalid shapes are refused. Each
// workspace allocation starts as 0xa5 bytes.
// Does not own: the candidates' generation (buffer_curves_reference.cu).

#include "buffer_curve_model.cuh"
#include "region_union_harness.hpp"
#include "src/device/buffer_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <tuple>

namespace {

using namespace buffer_fixture;
namespace detail = cugeo_geometry_cuda::buffer::detail;
namespace curve = cugeo_geometry_cuda::geometry::buffer_curve;
using detail::Point;

struct Curve {
    uint8_t kind = detail::kLine;
    uint8_t reverse = 0;
    std::vector<Point> points;
};

// A thread per curve: the model's filter (buffer_model::Filter) over its
// candidates, its kept points at out[begin[s] + s, ...) and the candidates
// they came from (the closing point aside), counts[s] of them, counts[s] -
// 1 before closing when closed[s]; a copied ring's points as they are.
__global__ void sequential_kernel(const Point* points, const uint64_t* begin, const uint8_t* kinds,
                                  uint64_t n, double minimum, Point* out, uint64_t* source,
                                  uint64_t* counts, uint8_t* closed) {
    for (uint64_t s = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; s < n;
         s += uint64_t(gridDim.x) * blockDim.x) {
        Point* o = out + begin[s] + s;
        uint64_t* from = source + begin[s] + s;
        buffer_model::Filter filter{minimum};
        for (uint64_t e = begin[s]; e < begin[s + 1]; ++e) {
            const uint64_t k = filter.count;
            if (kinds[s] == detail::kCopy) ++filter.count;
            else if (!filter.add(points[e])) continue;
            o[k] = points[e];
            from[k] = e;
        }
        closed[s] = kinds[s] != detail::kCopy && filter.close();
        if (closed[s]) o[filter.count - 1] = filter.first;
        counts[s] = filter.count;
    }
}

// Fills each allocation with 0xa5, so that a read before a write sees no
// earlier call's values and no value the filter writes as a marker; counts
// the bytes allocated.
class PoisonedWorkspace : public union_harness::TestWorkspace {
  public:
    uint64_t allocated = 0;
    void* allocate(uint64_t bytes) override {
        void* p = TestWorkspace::allocate(bytes);
        checked(cudaMemsetAsync(p, 0xa5, bytes, stream), "workspace poison");
        allocated += bytes;
        return p;
    }
};

// The shape the fixtures run at: the device's own (write_curves as the
// buffer calls it) or a forced one; `device`, the device's shape and the
// resident lanes and wave cost of its entry walks.
struct Shape {
    detail::FilterShape shape;
    bool forced;
    detail::FilterDevice device;
    uint64_t width() const { return shape.width; }
    uint64_t entries() const { return shape.entries; }
};
Shape g_shape;
// Calls at a forced shape whose workspace the tile records' bytes were
// checked against, and those among them ending in a partial tile.
uint64_t g_bytes_checked = 0, g_bytes_partial = 0;

// The filter's scratch beyond rank and the candidates' flags
// (contracts/region-union.md): with the tile passes (more than 2 + wave
// tiles) 24 bytes per tile and 528; the exits fit in rank.
int64_t tile_bytes(uint64_t count, uint64_t width, uint64_t wave) {
    const uint64_t tiles = (count + width - 1) / width;
    return tiles > 2 + wave ? int64_t(24 * tiles + 528) : 0;
}

// Tile starts by how far back the last kept candidate before them lies: 2
// to 32 (the first warp of entry states), 33 to the entries (later warps),
// beyond (walked by one thread); and those whose walk, at that depth, a
// grid of the resident lanes reaches only in a later grid-stride iteration.
struct Stats {
    uint64_t first_warp = 0, later_warps = 0, walked = 0, later_iteration = 0;
};

// Runs the filter at g_shape and the sequential reference over `curves` at
// `distance`; adds the entry states of the tiles inside line curves to
// *stats.
int agree(const std::string& label, const std::vector<Curve>& curves, double distance,
          Stats* stats = nullptr) {
    const std::string name = label + " [" + std::to_string(g_shape.width()) + "/" +
                             std::to_string(g_shape.entries()) + "]";
    std::vector<Point> points;
    std::vector<uint64_t> begin{0};
    std::vector<uint8_t> kinds;
    std::vector<detail::Slot> slots(curves.size());
    for (size_t s = 0; s < curves.size(); ++s) {
        points.insert(points.end(), curves[s].points.begin(), curves[s].points.end());
        begin.push_back(points.size());
        kinds.push_back(curves[s].kind);
        slots[s] = {};
        slots[s].kind = curves[s].kind;
        slots[s].reverse = curves[s].reverse;
    }
    const uint64_t count = points.size(), n = curves.size();
    DeviceArray<Point> device_points(points);
    DeviceArray<uint64_t> device_begin(begin), curve_points(n + 1);
    DeviceArray<uint8_t> device_kinds(kinds);
    DeviceArray<detail::Slot> device_slots(slots);
    PoisonedWorkspace workspace;
    const detail::Candidates candidates{device_points.data, device_begin.data, count};
    double* xy = nullptr;
    uint64_t total = 0;
    const cugeo_geometry_cuda::buffer::Params params{distance, 8};
    expect((g_shape.forced ? detail::write_curves(params, device_slots.data, n, candidates,
                                                  device_points.data, curve_points.data, &xy,
                                                  &total, g_shape.shape, workspace)
                           : detail::write_curves(params, device_slots.data, n, candidates,
                                                  device_points.data, curve_points.data, &xy,
                                                  &total, workspace)) == 0,
           name + ": write_curves");
    checked(cudaDeviceSynchronize(), "filter");
    // At a forced shape the workspace differs from the same call's at the
    // device's shape by the tile records alone, exactly; write_curves takes
    // tiles of 32 at a wave of 1 for at most 3 * 32 candidates.
    if (g_shape.forced) {
        const bool queried = count > 3 * 32;
        const int64_t expected =
            tile_bytes(count, g_shape.width(), g_shape.device.wave) -
            tile_bytes(count, queried ? g_shape.device.shape.width : 32,
                       queried ? g_shape.device.wave : 1);
        PoisonedWorkspace own;
        DeviceArray<uint64_t> own_points(n + 1);
        double* own_xy = nullptr;
        uint64_t own_total = 0;
        expect(detail::write_curves(params, device_slots.data, n, candidates, device_points.data,
                                    own_points.data, &own_xy, &own_total, own) == 0,
               name + ": write_curves at the device's shape");
        checked(cudaDeviceSynchronize(), "filter at the device's shape");
        own.release(own_xy);
        if (int64_t(workspace.allocated - own.allocated) != expected) {
            std::cerr << name << ": " << workspace.allocated << " bytes allocated, "
                      << own.allocated << " at the device's shape, not " << expected
                      << " more\n";
            workspace.release(xy);
            return 1;
        }
        if (tile_bytes(count, g_shape.width(), g_shape.device.wave) != 0) {
            ++g_bytes_checked;
            g_bytes_partial += count % g_shape.width() != 0;
        }
    }
    const auto offsets = curve_points.host(n + 1);
    const auto got = union_harness::DeviceView<double>{xy}.host(2 * total);
    workspace.release(xy);

    const double minimum = cugeo_geometry_cuda::geometry::planar::mul(std::fabs(distance), curve::kFilterFactor);
    DeviceArray<Point> out(count + n);
    DeviceArray<uint64_t> source(count + n), counts(n);
    DeviceArray<uint8_t> closed(n);
    sequential_kernel<<<(n + 127) / 128, 128>>>(device_points.data, device_begin.data,
                                                device_kinds.data, n, minimum, out.data,
                                                source.data, counts.data, closed.data);
    checked(cudaGetLastError(), "sequential launch");
    const auto expected = out.host(count + n);
    const auto kept = source.host(count + n);
    const auto kept_count = counts.host(n);
    const auto closes = closed.host(n);

    int failures = 0;
    for (uint64_t s = 0; s < n && failures < 5; ++s) {
        const uint64_t m = kept_count[s] < 2 ? 0 : kept_count[s];
        std::vector<double> want;
        for (uint64_t k = 0; k < m; ++k) {
            const Point p = expected[begin[s] + s + (curves[s].reverse ? m - 1 - k : k)];
            want.insert(want.end(), {p.x, p.y});
        }
        const uint64_t at = offsets[s], size = offsets[s + 1] - offsets[s];
        if (size != m || (m && std::memcmp(want.data(), got.data() + 2 * at,
                                           want.size() * sizeof(double)) != 0)) {
            ++failures;
            std::cerr << name << ": curve " << s << " has " << size << " points, the sequential "
                      << "filter " << m << (size == m ? " (bits differ)" : "") << "\n";
        }
        if (!stats || curves[s].kind != detail::kLine) continue;
        const uint64_t* first = kept.data() + begin[s] + s;
        const uint64_t* last = first + kept_count[s] - closes[s];
        const uint64_t width = g_shape.width(), entries = g_shape.entries();
        const uint64_t tiles = (count + width - 1) / width;
        for (uint64_t a = (begin[s] / width + 1) * width; a < begin[s + 1]; a += width) {
            const uint64_t back = a - *(std::lower_bound(first, last, a) - 1);
            stats->first_warp += back > 1 && back <= 32;
            stats->later_warps += back > 32 && back <= entries;
            stats->walked += back > entries;
            stats->later_iteration += back <= entries && (back - 1) / 32 * tiles + a / width >=
                                                             g_shape.device.lanes / 32;
        }
    }
    if (offsets[n] != total) ++failures;
    return failures;
}

// n candidates `step` apart (in angle) on the circle of radius r about c.
std::vector<Point> arc(uint64_t n, double step, Point c = {0, 0}, double r = 1) {
    std::vector<Point> out(n);
    for (uint64_t i = 0; i < n; ++i)
        out[i] = {c.x + r * std::cos(double(i) * step), c.y + r * std::sin(double(i) * step)};
    return out;
}

Curve line_of(std::vector<Point> points, uint8_t reverse = 0) {
    return {detail::kLine, reverse, std::move(points)};
}

constexpr double kDistance = 0.1, kMinimum = kDistance * 1e-4;

// Anchor-free runs of 40 tiles, `per` candidates per minimum distance.
int uniform_runs() {
    int failures = 0;
    const double entries = double(g_shape.entries());
    for (const double per : {0.5, 1.1, 6.06, 33.0, 200.0, 1500.0, 3000.0}) {
        Stats stats;
        failures += agree("uniform " + std::to_string(per),
                          {line_of(arc(40 * g_shape.width() + 17, kMinimum / per))}, kDistance,
                          &stats);
        const bool reached[] = {per < 2 || per > 200 || stats.first_warp != 0,
                                per < 64 || entries <= 32 || per > 16 * entries ||
                                    stats.later_warps != 0,
                                per < entries || stats.walked != 0};
        for (int i = 0; i < 3; ++i)
            if (!reached[i]) {
                ++failures;
                std::cerr << "uniform " << per << ": no tile entered in a state "
                          << (i == 0 ? "of the first warp" : i == 1 ? "of a later warp"
                                                                    : "beyond the walked ones")
                          << "\n";
            }
    }
    return failures;
}

// Steps of repeated candidates 2 minimum distances apart (each step's first
// kept, no anchors), tiles entered `back` candidates after their step's
// first: the first and last states of the first and last warps of entry
// states, the first beyond them, and further; then 40 tiles 0.4 minimum
// distances apart, a run long enough for entry walks.
int staircase() {
    const uint64_t e = g_shape.entries(), width = g_shape.width();
    std::vector<Point> points;
    double x = 1;
    uint64_t a = 1;
    for (const uint64_t back : {uint64_t(1), uint64_t(32), uint64_t(33), e - 31, e, e + 1,
                                e + 2, 2 * e}) {
        const uint64_t end = std::max<uint64_t>(points.size() + 1, a) + back;
        a = (end + width - 1) / width * width;
        while (points.size() < a - back) points.push_back({x, 0});
        x += 2 * kMinimum;
    }
    points.resize(a + width, {x, 0});
    for (uint64_t i = 0; i < 40 * width; ++i)
        points.push_back({x += 0.4 * kMinimum, 0});
    Stats stats;
    int failures = agree("staircase", {line_of(points)}, kDistance, &stats);
    if (!stats.first_warp || (e > 32 && !stats.later_warps) || !stats.walked) {
        ++failures;
        std::cerr << "staircase: a tile entry depth was not reached\n";
    }
    return failures;
}

// Random steps in units of the minimum distance: mostly below it, some
// repeats, some anchors; random headings.
int random_spacing() {
    std::mt19937_64 random(935);
    const auto unit = [&] { return double(random() >> 11) * 0x1p-53; };
    int failures = 0;
    for (int round = 0; round < 4; ++round) {
        std::vector<Point> points{{0, 0}};
        double heading = 0;
        for (int i = 1; i < 30000; ++i) {
            const double u = unit(), kind = unit();
            const double step = kind < 0.1 ? 0 : kind < 0.8 ? 1.5 * u : kind < 0.9 ? 1 + 1.9 * u
                                                                                   : 3.1 + 7 * u;
            heading += 0.6 * (unit() - 0.5);
            points.push_back({points.back().x + step * kMinimum * std::cos(heading),
                              points.back().y + step * kMinimum * std::sin(heading)});
        }
        failures += agree("random spacing", {line_of(points, uint8_t(round % 2))}, kDistance);
    }
    return failures;
}

// Stretches of 3000 candidates 50 per minimum distance between stretches of
// 100 candidates 4 minimum distances apart (anchors).
int mixed_density() {
    std::vector<Point> points;
    double t = 0;
    for (int stretch = 0; stretch < 10; ++stretch)
        for (int i = 0; i < 3100; ++i, t += i < 3000 ? kMinimum / 50 : 4 * kMinimum)
            points.push_back({std::cos(t), std::sin(t)});
    return agree("mixed density", {line_of(points)}, kDistance);
}

// Curves of 0, 1, 2 and 3 candidates, curves ending on tile boundaries,
// reversed curves, a copied ring and a curve of 48 tiles (whose run takes
// entry walks while the short ones' runs take none), 9 candidates per
// minimum distance.
int many_curves() {
    std::vector<Curve> curves;
    uint64_t total = 0;
    const auto add = [&](uint64_t n, uint8_t kind = detail::kLine) {
        Curve c = line_of(arc(n, kMinimum / 9, {3.0 * double(curves.size()), 0}),
                          uint8_t(curves.size() % 2));
        c.kind = kind;
        curves.push_back(std::move(c));
        total += n;
    };
    for (const uint64_t n : {0, 1, 2, 3, 1021}) add(n);
    add(g_shape.width() - total % g_shape.width());
    add(2 * g_shape.width());
    add(5000);
    add(1500, detail::kCopy);
    add(0);
    add(1);
    add(7000);
    add(48 * g_shape.width());
    add(3);
    return agree("many curves", curves, kDistance);
}

// A curve that starts 32 candidates into a tile (16 in a tile of 32) at its
// predecessor's last candidate (kept as its first, though within the
// minimum distance of the predecessor's last kept one), and runs 7 per
// minimum distance over the 48 tiles after it.
int adjacent_curves() {
    const uint64_t width = g_shape.width();
    const auto first = arc(width + std::min<uint64_t>(32, width / 2), kMinimum / 7);
    auto second = arc(48 * width, kMinimum / 7);
    for (auto& p : second) {
        p.x += first.back().x - 1;
        p.y += first.back().y;
    }
    second.front() = first.back();
    return agree("adjacent curves", {line_of(first), line_of(second)}, kDistance);
}

// A NaN or infinite candidate in a run of 48 tiles 7 per minimum distance:
// the last before a tile, a tile's first, inside a tile, and a curve's
// first.
int non_finite() {
    const double nan = std::nan("");
    const uint64_t tile = g_shape.width();
    int failures = 0;
    for (const uint64_t at : {40 * tile - 1, 41 * tile, 40 * tile + tile / 2, uint64_t(0)})
        for (const Point bad : {Point{nan, 0}, Point{1, INFINITY}, Point{-INFINITY, nan}}) {
            auto points = arc(48 * tile, kMinimum / 7);
            points[at] = bad;
            failures += agree("non-finite at " + std::to_string(at), {line_of(points)}, kDistance);
        }
    return failures;
}

// Minimum distances below 2^-400 and above 2^400 (no anchors beyond the
// curves' first candidates), and below 2^-500 and above 2^500 (no band
// either), runs of 48 tiles 7 candidates per minimum distance.
int extreme_distances() {
    int failures = 0;
    for (const double distance : {1e-125, 1e130, 1e-152, 1e155}) {
        const double minimum = distance * 1e-4, r = minimum * 1e9;
        failures += agree("distance " + std::to_string(std::log10(distance)),
                          {line_of(arc(48 * g_shape.width(), minimum / 7 / r, {r, -r}, r))},
                          distance);
    }
    return failures;
}

// The distance near target / 1e-4 whose minimum distance (distance * 1e-4,
// rounded as the filter rounds it) lies in [low, high] nearest `target`.
double distance_for(double target, double low, double high) {
    double d = target / curve::kFilterFactor, best = 0, gap = INFINITY;
    for (int i = 0; i < 64; ++i) d = std::nextafter(d, 0.0);
    for (int i = 0; i < 129; ++i, d = std::nextafter(d, INFINITY)) {
        const double m = d * curve::kFilterFactor;
        if (m >= low && m <= high && std::fabs(m - target) < gap) {
            gap = std::fabs(m - target);
            best = d;
        }
    }
    if (gap == INFINITY) throw std::runtime_error("no distance for the boundary case");
    return best;
}

// The keep test at its boundary: two-point curves (0, 0), (x, 0) at x = m,
// its neighbours, and m (1 + k 2^-52) for k about +-2048 (the edges of the
// band the root is taken in), and (0, 0), (m, 0), (0, 0); at m = 1e-5, at
// 2^-400 and 2^400 and the nearest minimum distances outside them (the
// anchors' range), at 2^-500 and 2^500 and the nearest outside them (the
// band's), and at minimum distances whose square is subnormal, with
// significands other than 1: at 2^-512, where m^2 still rounds within the
// band's margins, and from 2^-518 on, where it does not and a test of the
// rounded square alone would keep or drop x wrongly.
int boundary() {
    int failures = 0;
    const double below = -INFINITY, above = INFINITY;
    for (const auto& [target, low, high] :
         std::initializer_list<std::tuple<double, double, double>>{
             {1e-5, 1e-5, 1e-5},
             {0x1p-400, 0x1p-400, above},
             {0x1p-400, 0, std::nextafter(0x1p-400, 0.0)},
             {0x1p400, below, 0x1p400},
             {0x1p400, std::nextafter(0x1p400, above), above},
             {0x1p-500, 0x1p-500, above},
             {0x1p-500, 0, std::nextafter(0x1p-500, 0.0)},
             {0x1p500, below, 0x1p500},
             {0x1p500, std::nextafter(0x1p500, above), above},
             {0x1.6a09e667f3bcdp-512, below, above},
             {0x1.5e93b06796860p-518, below, above},
             {0x1.41de4e7167f8fp-520, below, above},
             {0x1.ebfe3b1c5a7d2p-525, below, above},
             {0x1.3c6ef372fe94fp-525, below, above},
             {0x1.e4834c7d16f0bp-530, below, above},
             {0x1.098a7f251e526p-535, below, above},
             {0x1.8200f21207154p-535, below, above}}) {
        const double distance = distance_for(target, low, high);
        const double m = cugeo_geometry_cuda::geometry::planar::mul(distance, curve::kFilterFactor);
        std::vector<Curve> curves;
        for (const double x : {m, std::nextafter(m, 0.0), std::nextafter(m, INFINITY)})
            curves.push_back(line_of({{0, 0}, {x, 0}}));
        for (const int k : {-2049, -2048, -2047, -1, 1, 2047, 2048, 2049})
            curves.push_back(line_of({{0, 0}, {m * (1 + k * 0x1p-52), 0}}));
        curves.push_back(line_of({{0, 0}, {m, 0}, {0, 0}}));
        char name[64];
        std::snprintf(name, sizeof name, "boundary m=%a", m);
        failures += agree(name, curves, distance);
    }
    return failures;
}

// One run of more tiles than a grid of the resident lanes walks at a lane
// per tile and entry state (and at least 16400): candidates 0.4 minimum
// distances apart, then, over its last 1024 tiles, steps of a tile's width
// of repeated candidates 2 minimum distances apart that enter each of those
// tiles entries - 23 candidates after its step's first, so that the
// following tile reads the exit of a walk from the last warp of entry
// states, which the grid reaches only in a later grid-stride iteration.
int many_tiles() {
    const uint64_t tile = g_shape.width(),
                   tiles = std::max<uint64_t>(16400, g_shape.device.lanes / 32 + 1040),
                   steps = (tiles - 1024) * tile - (g_shape.entries() - 23);
    std::vector<Point> points;
    double x = 1;
    while (points.size() < steps) points.push_back({x += 0.4 * kMinimum, 0});
    while (points.size() < tiles * tile) {
        x += 2 * kMinimum;
        for (uint64_t i = 0; i < tile && points.size() < tiles * tile; ++i)
            points.push_back({x, 0});
    }
    Stats stats;
    int failures = agree("many tiles", {line_of(points)}, kDistance, &stats);
    if (stats.later_iteration < 1000) {
        ++failures;
        std::cerr << "many tiles: " << stats.later_iteration
                  << " tiles entered in a state walked in a later grid-stride iteration\n";
    }
    return failures;
}

// write_curves refuses a shape whose exits would not fit (16 bits, rank's
// bytes) or whose tiles the passes cannot index: below 32 or not a power of
// two wide, wider than 32768, entries not a positive multiple of 32 or
// above the width.
int invalid_shapes() {
    const std::vector<Point> points = arc(4096, kMinimum / 7);
    const std::vector<uint64_t> begin{0, points.size()};
    std::vector<detail::Slot> slots(1);
    slots[0] = {};
    slots[0].kind = detail::kLine;
    DeviceArray<Point> device_points(points);
    DeviceArray<uint64_t> device_begin(begin), curve_points(2);
    DeviceArray<detail::Slot> device_slots(slots);
    const detail::Candidates candidates{device_points.data, device_begin.data, points.size()};
    int failures = 0;
    for (const detail::FilterShape shape : {detail::FilterShape{16, 16}, {48, 32}, {65536, 32},
                                            {64, 128}, {1024, 48}, {1024, 0}}) {
        PoisonedWorkspace workspace;
        double* xy = nullptr;
        uint64_t total = 0;
        const int status = detail::write_curves({kDistance, 8}, device_slots.data, 1,
                                                candidates, device_points.data, curve_points.data,
                                                &xy, &total, shape, workspace);
        if (status != int(cudaErrorInvalidValue) || xy != nullptr) {
            ++failures;
            std::cerr << "shape " << shape.width << "/" << shape.entries << ": status " << status
                      << ", not refused\n";
        }
        if (xy) workspace.release(xy);
    }
    return failures;
}

}  // namespace

// The device's shape is the rule's (detail::filter_shape) at the device's
// lanes and wave, entries equal to the width, the wave the contract's
// max(1, single to double precision ratio / 16) and the lanes those of
// resident blocks of 256; the rule at chosen lanes and waves: sqrt(26 lanes
// / wave) to the nearest power of two in [32, 32768].
int production_shape(const detail::FilterDevice& device) {
    int failures = 0;
    const auto differ = [&](const char* what, uint64_t got, uint64_t want) {
        if (got == want) return;
        ++failures;
        std::cerr << what << ": " << got << ", not " << want << "\n";
    };
    int id = 0, ratio = 0, processors = 0, threads = 0;
    checked(cudaGetDevice(&id), "device");
    checked(cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, id),
            "ratio");
    checked(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, id), "SMs");
    checked(cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, id),
            "threads");
    differ("device wave", device.wave, uint64_t(std::max(1, ratio / 16)));
    differ("device lanes beyond whole blocks of 256 per SM", device.lanes % (256ull * processors),
           0);
    if (device.lanes == 0 || device.lanes > uint64_t(processors) * uint64_t(threads)) {
        ++failures;
        std::cerr << "device lanes " << device.lanes << " outside (0, " << processors << " x "
                  << threads << "]\n";
    }
    const detail::FilterShape rule = detail::filter_shape(device.lanes, device.wave);
    differ("device width", device.shape.width, rule.width);
    differ("device entries", device.shape.entries, device.shape.width);
    for (const auto& [lanes, wave, width] :
         std::initializer_list<std::tuple<uint64_t, uint64_t, uint32_t>>{
             {181760, 4, 1024},  // 142 SMs x 5 x 256, 1/64-rate doubles
             {61440, 4, 512},    // 48 SMs x 5 x 256
             {204800, 1, 2048},  // 160 SMs x 5 x 256, full-rate doubles
             {204800, 4, 1024},
             {256, 4, 32},
             {1, 1, 32},
             {uint64_t(1) << 40, 1, 32768}}) {
        const detail::FilterShape shape = detail::filter_shape(lanes, wave);
        const std::string at = "rule at lanes " + std::to_string(lanes) + ", wave " +
                               std::to_string(wave);
        differ((at + ": width").c_str(), shape.width, width);
        differ((at + ": entries").c_str(), shape.entries, width);
    }
    return failures;
}

// The cutoff entry_kernel's blocks choose for one run of `tiles` tiles after
// its tile with an anchor, each walked from `entries` states.
uint64_t cutoff_of(uint64_t tiles, uint64_t entries, const detail::FilterDevice& device) {
    uint64_t work[64] = {};
    for (uint64_t d = 2; d <= tiles; ++d)
        work[63 - __builtin_clzll(d - 1)] += (entries + 31) / 32 * 32;
    PoisonedWorkspace workspace;
    uint64_t cutoff = 0;
    checked(cudaError_t(detail::filter_cutoff(work, tiles, device, workspace, cutoff)),
            "filter_cutoff");
    return cutoff;
}

// The cutoff weighs resolve_kernel's hops: six tiles of 32 walked from 32
// states each on 256 resident lanes at a wave of 4 take one wave of entry
// walks past a cutoff of 1 (32 + 4 x 32 steps) but five hops (5 x 26)
// against the run walked by one thread (6 x 32), so the run is walked by
// one thread; 4096 tiles of 1024 on 181760 lanes take entry walks.
int cutoffs() {
    int failures = 0;
    const uint64_t crossover = cutoff_of(6, 32, {256, 4, {32, 32}});
    if (crossover != 6) {
        ++failures;
        std::cerr << "six tiles of 32 on 256 lanes: cutoff " << crossover
                  << ", not 6 (no entry walks)\n";
    }
    const uint64_t walked = cutoff_of(4096, 1024, {181760, 4, {1024, 1024}});
    if (walked >= 4096) {
        ++failures;
        std::cerr << "4096 tiles of 1024 on 181760 lanes: no entry walks\n";
    }
    return failures;
}

int main(int argc, char** argv) {
    const bool small = argc > 1 && std::strcmp(argv[1], "--small") == 0;
    try {
        detail::FilterDevice device{};
        checked(cudaError_t(detail::filter_device(device)), "filter_device");
        std::printf("buffer filter: the device's shape %u/%u (resident lanes %llu, wave %llu)\n",
                    device.shape.width, device.shape.entries,
                    (unsigned long long)device.lanes, (unsigned long long)device.wave);
        int failures = invalid_shapes() + production_shape(device) + cutoffs();
        for (const Shape shape : {Shape{device.shape, false, device},
                                  Shape{{32, 32}, true, device}, Shape{{256, 64}, true, device}}) {
            g_shape = shape;
            g_bytes_checked = g_bytes_partial = 0;
            failures += uniform_runs() + staircase() + random_spacing() + mixed_density() +
                        many_curves() + adjacent_curves() + non_finite() + extreme_distances() +
                        boundary();
            if (!small) failures += many_tiles();
            if (shape.forced && g_bytes_partial == 0) {
                ++failures;
                std::cerr << "shape " << shape.shape.width << "/" << shape.shape.entries
                          << ": " << g_bytes_checked << " calls' tile records checked, none "
                          << "ending in a partial tile\n";
            }
        }
        if (failures) {
            std::cerr << failures << " failure(s)\n";
            return 1;
        }
        std::printf("buffer filter: identical to the sequential filter at every shape\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the differential test of the region union's copy passes, the noded
// edges (count_runs, write_runs) bit for bit against a host model of the
// run rule, the ring points (write_ring_points) against a one-thread-per-edge
// pass, and the chunk lists the run passes take for long runs (capacity
// refusal, failed counter zeroing, workspace release on an allocation
// failure). The run model is host code
// over the same inputs and states the run rule: run k joins nodes k and
// k + 1 when both are nodes of one line; its candidates are node k, the
// line's vertices after node k's vertex through node k + 1's, then node
// k + 1; a candidate equal (IEEE ==, both ordinates) to the last kept point
// is dropped; a run of fewer than 2 kept points is no run.
#include "region_union_harness.hpp"
#include "src/device/region_union_internal.cuh"
#include "src/device/segments/chunk_list.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {

using union_harness::TestWorkspace;
using buffer_fixture::DeviceArray;
using buffer_fixture::checked;
using buffer_fixture::expect;
namespace detail = cugeo_geometry_cuda::region_union::detail;
namespace planar = cugeo_geometry_cuda::geometry::planar;
namespace seg = cugeo_geometry_cuda::segments;
using detail::Lines;
using detail::Node;
using detail::Point;

constexpr uint64_t kNone = UINT64_MAX;


// The run rule over host copies of the inputs, as count_runs and write_runs
// state their results: counts[k] for k in [0, nodes] (0 for no run),
// points of every run in run order, curve[k] for k < nodes (kNone for no
// run). Counts past a device count are these counts padded with 0.
struct ModelRuns {
    std::vector<uint64_t> counts, curve;
    std::vector<Point> points;
};

ModelRuns model_runs(const std::vector<Point>& xy, const std::vector<uint64_t>& line_of,
                     const std::vector<Node>& nodes) {
    const uint64_t count = nodes.size();
    ModelRuns m{std::vector<uint64_t>(count + 1, 0), std::vector<uint64_t>(count, kNone), {}};
    std::vector<Point> kept;
    for (uint64_t k = 0; k + 1 < count; ++k) {
        const Node& a = nodes[k];
        const Node& b = nodes[k + 1];
        if (a.vertex == kNone || b.vertex == kNone || line_of[a.vertex] != line_of[b.vertex])
            continue;
        kept.clear();
        auto take = [&](Point p) {
            if (kept.empty() || !(p.x == kept.back().x && p.y == kept.back().y))
                kept.push_back(p);
        };
        take({a.x, a.y});
        for (uint64_t v = a.vertex + 1; v <= b.vertex; ++v) take(xy[v]);
        take({b.x, b.y});
        if (kept.size() < 2) continue;
        m.counts[k] = kept.size();
        m.curve[k] = line_of[a.vertex];
        m.points.insert(m.points.end(), kept.begin(), kept.end());
    }
    return m;
}

__global__ void serial_ring_points(Lines runs, const uint64_t* edges, uint64_t count,
                                   const int8_t* direction, const uint64_t* min_label,
                                   const uint64_t* ring_of, const uint64_t* starts, bool second,
                                   const uint64_t* ring_offsets, const uint64_t* edge_offset,
                                   Point* points) {
    const uint64_t skip = second ? 1 : 0;
    for (uint64_t e = seg::thread_index(); e < count; e += seg::thread_count()) {
        const uint64_t ring = ring_of[min_label[e]];
        const uint64_t run = edges[e];
        const uint64_t b = runs.line_points[run], n = runs.line_points[run + 1] - b;
        const bool forward = direction[run] > 0;
        auto at = [&](uint64_t k) { return runs.xy[forward ? b + k : b + n - 1 - k]; };
        Point* out = points + ring_offsets[ring] + edge_offset[e];
        for (uint64_t k = 0; k + 1 < n; ++k) out[k] = at(k + skip);
        if (e == starts[ring]) points[ring_offsets[ring + 1] - 1] = at(skip);
    }
}

std::vector<Point> circle(uint64_t n, uint64_t salt) {
    std::vector<Point> r(n);
    for (uint64_t i = 0; i < n; ++i) {
        const double t = 2 * M_PI * double(i) / double(n) + double(salt);
        r[i] = {std::cos(t), std::sin(t)};
    }
    return r;
}

// Point sets of n points: distinct, from a small grid (repeats), one
// repeated point, a repeated run across chunk boundaries, NaN inside and as
// the last point, and signed zeros.
std::vector<std::pair<std::string, std::vector<Point>>> shapes(uint64_t n, std::mt19937_64& rng) {
    std::uniform_int_distribution<int> grid(0, 2);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::pair<std::string, std::vector<Point>>> out;
    out.emplace_back("circle", circle(n, n));
    std::vector<Point> r(n);
    for (auto& p : r) p = {double(grid(rng)), double(grid(rng) % 2)};
    out.emplace_back("grid", r);
    out.emplace_back("one point", std::vector<Point>(n, Point{3.0, -1.0}));
    for (uint64_t i = 0; i < n; ++i) r[i] = i < n / 2 ? Point{3.0, -1.0} : Point{4.0, -1.0};
    out.emplace_back("two points", r);
    r = circle(n, 1);
    for (uint64_t i = n / 3; i < n / 3 + 70 && i < n; ++i) r[i] = r[n / 3];
    out.emplace_back("repeated across chunks", r);
    r = circle(n, 2);
    r[n / 2] = {nan, 0.0};
    if (n > 3) r[n / 2 + 1] = {nan, 0.0};
    out.emplace_back("NaN", r);
    r = circle(n, 8);
    r[n - 1] = {nan, 0.0};
    out.emplace_back("NaN at the end", r);
    for (uint64_t i = 0; i < n; ++i)
        r[i] = (i / 5) % 2 ? Point{-0.0, 0.0} : Point{0.0, (i % 3) ? -0.0 : 1.0};
    out.emplace_back("signed zeros", r);
    return out;
}

struct Curves {
    std::vector<Point> xy;
    std::vector<uint64_t> line_points{0}, row_lines{0}, line_of;
    std::vector<Node> nodes;
    std::vector<std::string> names;  // per line
    void add(std::string name, const std::vector<Point>& points, uint64_t interior_at,
             bool twice) {
        const uint64_t b = xy.size(), line = names.size();
        xy.insert(xy.end(), points.begin(), points.end());
        line_of.insert(line_of.end(), points.size(), line);
        line_points.push_back(xy.size());
        row_lines.push_back(line_points.size() - 1);
        names.push_back(std::move(name));
        const uint64_t last = xy.size() - 1;
        nodes.push_back({b, xy[b].x, xy[b].y, 0u, 0u});
        // Interior nodes on the segment from interior_at: one, or two at a
        // quarter and three quarters of it; interior_at == 0 adds none.
        if (interior_at > 0 && b + interior_at < last) {
            const Point p = xy[b + interior_at], q = xy[b + interior_at + 1];
            for (const double t : twice ? std::vector<double>{0.25, 0.75} : std::vector<double>{0.5})
                nodes.push_back({b + interior_at, p.x + t * (q.x - p.x), p.y + t * (q.y - p.y),
                                 1u, 1u});
        }
        // A vertex node inside the line: a run ending and one starting there.
        if (points.size() > 4 && interior_at == 1)
            nodes.push_back({b + 2, xy[b + 2].x, xy[b + 2].y, 0u, 0u});
        nodes.push_back({last, xy[last].x, xy[last].y, 0u, 0u});
    }
    // An interior node on every `step`-th segment: each run between two of
    // them has `step` vertices after its first node and step + 2 points.
    void add_dense(std::string name, const std::vector<Point>& points, uint64_t step) {
        const uint64_t b = xy.size(), line = names.size();
        xy.insert(xy.end(), points.begin(), points.end());
        line_of.insert(line_of.end(), points.size(), line);
        line_points.push_back(xy.size());
        row_lines.push_back(line_points.size() - 1);
        names.push_back(std::move(name));
        const uint64_t last = xy.size() - 1;
        nodes.push_back({b, xy[b].x, xy[b].y, 0u, 0u});
        for (uint64_t v = b + step; v < last; v += step) {
            const Point p = xy[v], q = xy[v + 1];
            nodes.push_back({v, 0.5 * (p.x + q.x), 0.5 * (p.y + q.y), 1u, 1u});
        }
        nodes.push_back({last, xy[last].x, xy[last].y, 0u, 0u});
    }
};

Curves corpus(std::mt19937_64& rng, bool large) {
    const uint64_t t = detail::kSerialRunPoints;
    std::vector<uint64_t> sizes{2, 3, 4, 5, 31, 32, 33, 34, 63, 64, 65, t - 2, t - 1, t,
                                t + 1, t + 2, t + 31, t + 32, t + 33, 4 * t + 17};
    if (large) sizes.push_back(uint64_t(1) << 20);
    Curves c;
    for (const uint64_t n : sizes)
        for (auto& [shape, points] : shapes(n, rng))
            for (const uint64_t at : {uint64_t(0), uint64_t(1), n / 2, n > 3 ? n - 3 : 0})
                for (const bool twice : {false, true}) {
                    if (twice && at == 0) continue;
                    c.add(shape + " of " + std::to_string(n) + ", node at " +
                              std::to_string(at) + (twice ? " twice" : ""),
                          points, at, twice);
                }
    return c;
}

struct Injected {};

// A workspace that counts its allocations and the live ones (every pass
// releases what it allocates before it returns or throws), throws Injected
// at allocation throw_at (0: never), and records the status a failure
// names.
class CountingWorkspace : public TestWorkspace {
  public:
    void* allocate(uint64_t bytes) override {
        if (++allocations == throw_at) throw Injected{};
        ++live;
        return TestWorkspace::allocate(bytes);
    }
    void release(void* p) override {
        --live;
        TestWorkspace::release(p);
    }
    [[noreturn]] void fail(cudaError_t status, const char* message) override {
        failed = status;
        throw std::runtime_error(message);
    }
    int64_t live = 0;
    uint64_t allocations = 0, throw_at = 0;
    cudaError_t failed = cudaSuccess;
};

// `pass` (returning a cudaError_t) once with a workspace that never throws,
// then with one whose k-th allocation throws, for each k it made: the
// throw reaches the caller and every allocation before it is released.
template <class Pass>
void throwing(const std::string& what, Pass pass) {
    CountingWorkspace once;
    expect(pass(once) == 0, what);
    checked(cudaDeviceSynchronize(), what.c_str());
    expect(once.live == 0 && once.allocations > 0, what + ": allocations not balanced");
    for (uint64_t k = 1; k <= once.allocations; ++k) {
        CountingWorkspace ws;
        ws.throw_at = k;
        bool threw = false;
        try {
            pass(ws);
        } catch (const Injected&) {
            threw = true;
        }
        checked(cudaDeviceSynchronize(), what.c_str());
        expect(threw, what + ": allocation " + std::to_string(k) + " threw nothing");
        expect(ws.live == 0, what + " keeps workspace memory when allocation " +
                                 std::to_string(k) + " throws");
    }
    std::printf("%s: %llu allocations, each thrown\n", what.c_str(),
                (unsigned long long)once.allocations);
}

// One line of as many long runs as its points allow (kSerialRunPoints - 1
// vertices after each one's first node), alone, so that they reach the
// bound of long runs that count_runs and write_runs take from the points.
Curves dense() {
    const uint64_t t = detail::kSerialRunPoints;
    Curves c;
    c.add_dense("dense long runs", circle(512 * t, 3), t - 1);
    return c;
}

// One line of runs of exactly kSerialRunPoints span points (one thread
// each), packed past the bound of long runs a threshold one lower would
// need, and a long run beside it.
Curves packed() {
    const uint64_t t = detail::kSerialRunPoints;
    Curves c;
    c.add_dense("packed threshold runs", circle(512 * t, 4), t - 2);
    c.add("long run", circle(t + 36, 5), 0, false);
    return c;
}

template <class T>
uint64_t differ(const std::vector<T>& a, const std::vector<T>& b, const std::string& what) {
    expect(a.size() == b.size(), what + ": sizes differ");
    uint64_t bad = 0;
    for (uint64_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0 && bad++ < 5)
            std::cerr << what << " differs at " << i << "\n";
    return bad;
}

// count_runs (over the nodes, and over a bound past a device count) and
// write_runs against the host model.
uint64_t runs(const Curves& c, bool mixed, bool failures) {
    CountingWorkspace ws;
    const uint64_t count = c.nodes.size(), bound = count + 37;
    const ModelRuns want = model_runs(c.xy, c.line_of, c.nodes);
    std::vector<uint64_t> want_bound = want.counts;
    want_bound.resize(bound + 1, 0);
    std::vector<Node> padded = c.nodes;
    padded.resize(bound, Node{0, 0.0, 0.0, 0u, 0u});
    DeviceArray<Point> xy(c.xy);
    DeviceArray<uint64_t> line_points(c.line_points), row_lines(c.row_lines), line_of(c.line_of);
    DeviceArray<Node> nodes(padded);
    DeviceArray<uint64_t> device_count(std::vector<uint64_t>{count});
    const Lines curves{xy.data, line_points.data, row_lines.data, line_of.data,
                       c.names.size(), c.names.size(), c.xy.size()};
    DeviceArray<uint64_t> got(count + 1), got_bound(bound + 1);
    expect(detail::count_runs(curves, nodes.data, count, nullptr, got.data, ws) == 0,
           "count runs");
    expect(detail::count_runs(curves, nodes.data, bound, device_count.data, got_bound.data,
                              ws) == 0,
           "count runs past a device count");
    checked(cudaDeviceSynchronize(), "count");
    uint64_t bad = differ(got.host(), want.counts, "run count") +
                   differ(got_bound.host(), want_bound, "run count past a device count");
    std::vector<uint64_t> offsets(count + 1, 0);
    uint64_t long_runs = 0, short_runs = 0;
    for (uint64_t k = 0; k < count; ++k) {
        offsets[k + 1] = offsets[k] + want.counts[k];
        if (!want.counts[k]) continue;
        // The run's candidates before the removal, the length kSerialRunPoints
        // is compared with.
        const uint64_t span = c.nodes[k + 1].vertex - c.nodes[k].vertex + 2;
        ++(span > detail::kSerialRunPoints ? long_runs : short_runs);
    }
    const uint64_t points = offsets[count];
    DeviceArray<uint64_t> offs(offsets), got_curve(count);
    DeviceArray<Point> got_xy(std::vector<Point>(points, Point{-7.0, 7.0}));
    expect(detail::write_runs(curves, nodes.data, count, offs.data, got_xy.data, got_curve.data,
                              ws) == 0,
           "write runs");
    checked(cudaDeviceSynchronize(), "write");
    bad += differ(got_xy.host(), want.points, "run points") +
           differ(got_curve.host(), want.curve, "run curve");
    expect(ws.live == 0, "count_runs or write_runs keeps workspace memory");
    expect(long_runs != 0 && (short_runs != 0 || !mixed), "no run took one of the two paths");
    if (failures) {
        throwing("count_runs", [&](CountingWorkspace& w) {
            return detail::count_runs(curves, nodes.data, count, nullptr, got.data, w);
        });
        throwing("write_runs", [&](CountingWorkspace& w) {
            return detail::write_runs(curves, nodes.data, count, offs.data, got_xy.data,
                                      got_curve.data, w);
        });
    }
    std::printf("%llu runs (%llu long, %llu short), %llu points\n", (unsigned long long)count,
                (unsigned long long)long_runs, (unsigned long long)short_runs,
                (unsigned long long)points);
    return bad;
}

// write_ring_points against the serial pass: rings of three edges each (an
// edge of every size with two of 2 points), each edge a run read forward or
// reversed, from either end of the ring's start edge.
uint64_t ring_points(std::mt19937_64& rng, bool large) {
    const uint64_t t = detail::kSerialEdgePoints;
    std::vector<uint64_t> sizes{2, 3, 4, 5, 33, t - 1, t, t + 1, t + 2, t + 3, t + 33,
                                4 * t + 17};
    if (large) sizes.push_back((uint64_t(1) << 20) + 1);
    std::vector<Point> xy;
    std::vector<uint64_t> line_points{0};
    std::vector<int8_t> direction;
    std::vector<uint64_t> edges, min_label, ring_of, starts, ring_offsets{0}, edge_offset;
    std::uniform_int_distribution<int> coin(0, 1);
    for (const uint64_t n : sizes) {
        const uint64_t ring = starts.size(), first = edges.size();
        uint64_t at = 0;
        for (const uint64_t m : {uint64_t(2), n, uint64_t(2)}) {
            // A run no edge takes, then the edge's run.
            for (const uint64_t points : {uint64_t(3), m}) {
                const auto p = circle(points, xy.size());
                xy.insert(xy.end(), p.begin(), p.end());
                line_points.push_back(xy.size());
                direction.push_back(coin(rng) ? 1 : -1);
            }
            edges.push_back(direction.size() - 1);
            min_label.push_back(first);
            edge_offset.push_back(at);
            at += m - 1;
        }
        ring_of.resize(edges.size(), kNone);
        ring_of[first] = ring;
        starts.push_back(first + ring % 3);
        ring_offsets.push_back(ring_offsets.back() + at + 1);
    }
    CountingWorkspace ws;
    DeviceArray<Point> d_xy(xy);
    DeviceArray<uint64_t> d_line_points(line_points), d_edges(edges), d_min(min_label),
        d_ring_of(ring_of), d_starts(starts), d_offsets(ring_offsets), d_edge_offset(edge_offset);
    DeviceArray<int8_t> d_direction(direction);
    Lines runs{};
    runs.xy = d_xy.data;
    runs.line_points = d_line_points.data;
    runs.lines = direction.size();
    runs.points = xy.size();
    uint64_t bad = 0;
    const std::vector<Point> fill(ring_offsets.back(), Point{-7.0, 7.0});
    for (const bool second : {false, true}) {
        DeviceArray<Point> got(fill), want(fill);
        expect(detail::write_ring_points(runs, d_edges.data, edges.size(), d_direction.data,
                                         d_min.data, d_ring_of.data, d_starts.data, second,
                                         d_offsets.data, d_edge_offset.data, got.data, ws) == 0,
               "write ring points");
        serial_ring_points<<<seg::grid(edges.size()), seg::kThreads>>>(
            runs, d_edges.data, edges.size(), d_direction.data, d_min.data, d_ring_of.data,
            d_starts.data, second, d_offsets.data, d_edge_offset.data, want.data);
        checked(cudaDeviceSynchronize(), "ring points");
        bad += differ(got.host(), want.host(),
                      std::string("ring points") + (second ? " from the second point" : ""));
    }
    expect(ws.live == 0, "write_ring_points keeps workspace memory");
    DeviceArray<Point> scratch(fill);
    throwing("write_ring_points", [&](CountingWorkspace& w) {
        return detail::write_ring_points(runs, d_edges.data, edges.size(), d_direction.data,
                                         d_min.data, d_ring_of.data, d_starts.data, false,
                                         d_offsets.data, d_edge_offset.data, scratch.data, w);
    });
    std::printf("%llu edges in %llu rings, %llu ring points\n", (unsigned long long)edges.size(),
                (unsigned long long)starts.size(), (unsigned long long)ring_offsets.back());
    return bad;
}

// Chunk lists at the packed counter's bounds: the bit widths of the chunk
// bound and the capacity summing to exactly 64 open (the allocation is
// reached and throws, so nothing large is allocated), one more and far past
// it are a capacity failure before any allocation.
void list_bounds() {
    const uint64_t points = uint64_t(1) << 63;  // chunk bound 2^58 + capacity: 59 bits
    {
        CountingWorkspace ws;
        ws.throw_at = 1;
        bool reached = false;
        try {
            seg::ScopedChunkList list(16, points, ws);  // 59 + 5 bits
        } catch (const Injected&) {
            reached = true;
        } catch (const std::runtime_error&) {
        }
        expect(reached && ws.failed == cudaSuccess,
               "a chunk list of 64 counter bits is refused");
    }
    for (const auto& [capacity, bounds] :
         {std::pair<uint64_t, uint64_t>{32, points},                         // 59 + 6 bits
          std::pair<uint64_t, uint64_t>{uint64_t(1) << 32, uint64_t(1) << 40}}) {
        CountingWorkspace ws;
        ws.throw_at = 1;
        std::string message;
        try {
            seg::ScopedChunkList list(capacity, bounds, ws);
        } catch (const std::runtime_error& e) {
            message = e.what();
        } catch (const Injected&) {
        }
        expect(ws.failed == cudaErrorMemoryAllocation,
               "an oversized chunk list is not refused as a capacity failure");
        expect(message.find("packed counter") != std::string::npos,
               "the refusal does not name the packed counter: " + message);
        expect(ws.allocations == 0, "an oversized chunk list allocates");
    }
    std::puts("chunk list bounds: 64 counter bits open, 65 refused");
}

// A workspace on a stream whose capture is invalidated, so the zeroing of a
// chunk list's counter cannot be queued, and whose allocations come from
// one buffer allocated before the capture.
class InvalidatedWorkspace : public CountingWorkspace {
  public:
    InvalidatedWorkspace() {
        checked(cudaMalloc(&buffer_, 4096), "buffer");
        checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "capture");
        // Querying a capturing stream is unsupported and invalidates the capture.
        expect(cudaStreamQuery(stream) != cudaSuccess, "a capturing stream can be queried");
    }
    ~InvalidatedWorkspace() override {
        cudaGraph_t graph = nullptr;
        (void)cudaStreamEndCapture(stream, &graph);
        if (graph) cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
        cudaFree(buffer_);
        (void)cudaGetLastError();
    }
    void* allocate(uint64_t bytes) override {
        expect(bytes <= 4096, "allocation larger than the buffer");
        ++allocations;
        ++live;
        return buffer_;
    }
    void release(void*) override { --live; }

  private:
    void* buffer_ = nullptr;
};

// A chunk list whose counter cannot be zeroed fails with the zeroing's own
// status and releases what it allocated.
void failed_zeroing() {
    InvalidatedWorkspace ws;
    std::string message;
    try {
        seg::ScopedChunkList list(4, 1000, ws);
    } catch (const std::runtime_error& e) {
        message = e.what();
    }
    expect(ws.failed == cudaErrorStreamCaptureInvalidated,
           std::string("a failed counter zeroing reports ") + cudaGetErrorName(ws.failed));
    expect(ws.allocations == 1 && ws.live == 0,
           "a chunk list whose counter zeroing fails keeps workspace memory");
    std::puts("chunk list counter zeroing failure: released");
}

}  // namespace

// usage: cugeo_geometry_cuda_region_union_copy_differential [small]
// "small" leaves out the 2^20-point runs and edges, for compute-sanitizer,
// and the failed counter zeroing, whose invalidated capture memcheck
// reports as API errors.
int main(int argc, char** argv) {
    try {
        const bool small = argc > 1 && std::string(argv[1]) == "small";
        const uint64_t seed = 927;
        std::printf("seed %llu\n", (unsigned long long)seed);
        std::mt19937_64 rng(seed);
        const Curves c = corpus(rng, !small);
        uint64_t bad = runs(c, true, false) + runs(dense(), false, true) +
                       runs(packed(), true, false);
        bad += ring_points(rng, !small);
        list_bounds();
        if (!small) failed_zeroing();
        expect(bad == 0, std::to_string(bad) + " values differ from the models");
        std::puts("region union copy differential: ok");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}

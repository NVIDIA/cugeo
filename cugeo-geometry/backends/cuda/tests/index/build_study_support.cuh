// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Inputs, timers, host oracles and build drivers of build_study.cu.

#include "build_study_kernels.cuh"

#include "index/candidate_index.h"
#include "index/quadtree.h"
#include "cugeo/geometry/cuda/api.h"

#include <cuda.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace study {

using namespace cugeo_geometry_cuda::index;
using U64 = std::uint64_t;
using Pairs = std::vector<std::pair<U64, U64>>;

#define REQUIRE(value)                                                       \
    do {                                                                     \
        if (!(value)) {                                                      \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #value); \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)
#define CUDA(value) REQUIRE((value) == cudaSuccess)

inline int runs = 5;
inline bool smoke = false;
inline std::vector<std::string> only;
inline cudaStream_t stream = nullptr;

template <class T>
struct Device {
    T* data = nullptr;
    U64 count = 0;
    Device() = default;
    explicit Device(U64 n) : count(n) {
        if (n) CUDA(cudaMalloc(&data, sizeof(T) * n));
    }
    Device(Device&& o) noexcept
        : data(std::exchange(o.data, nullptr)),
          count(std::exchange(o.count, 0)) {}
    Device& operator=(Device&& o) noexcept {
        std::swap(data, o.data);
        std::swap(count, o.count);
        return *this;
    }
    ~Device() {
        if (data) cudaFree(data);
    }
    // Copies run on `stream` and complete before returning, so they are
    // ordered with every kernel of the non-blocking stream.
    void upload(const std::vector<T>& host) {
        REQUIRE(host.size() == count);
        CUDA(cudaMemcpyAsync(data, host.data(), sizeof(T) * count,
                             cudaMemcpyHostToDevice, stream));
        CUDA(cudaStreamSynchronize(stream));
    }
    // All bytes 0xFF: a step that writes nothing leaves an invalid result.
    void poison() {
        CUDA(cudaMemsetAsync(data, 0xFF, sizeof(T) * count, stream));
    }
    std::vector<T> download(U64 n) const { return view(data, n); }
    static std::vector<T> view(const T* device, U64 n) {
        std::vector<T> host(n);
        if (n) {
            CUDA(cudaMemcpyAsync(host.data(), device, sizeof(T) * n,
                                 cudaMemcpyDeviceToHost, stream));
            CUDA(cudaStreamSynchronize(stream));
        }
        return host;
    }
};

inline cugeo_geometry_cuda_primitive_context primitive_context() {
    int device = -1;
    CUDA(cudaGetDevice(&device));
    CUcontext context = nullptr;
    REQUIRE(cuCtxGetCurrent(&context) == CUDA_SUCCESS && context);
    return {sizeof(cugeo_geometry_cuda_primitive_context), CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER, device, 0, context, stream};
}

// Stream-event phase timer plus host wall clock.
struct Phases {
    std::vector<cudaEvent_t> events;
    std::chrono::steady_clock::time_point start;
    double wall_ms = 0;
    void begin() {
        CUDA(cudaStreamSynchronize(stream));
        start = std::chrono::steady_clock::now();
        mark();
    }
    void mark() {
        cudaEvent_t e;
        CUDA(cudaEventCreate(&e));
        CUDA(cudaEventRecord(e, stream));
        events.push_back(e);
    }
    void end() {
        CUDA(cudaStreamSynchronize(stream));
        wall_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - start)
                      .count();
    }
    // Milliseconds between consecutive marks, then the wall time.
    std::vector<double> take() {
        std::vector<double> ms;
        for (std::size_t i = 1; i < events.size(); ++i) {
            float t = 0;
            CUDA(cudaEventElapsedTime(&t, events[i - 1], events[i]));
            ms.push_back(t);
        }
        for (auto e : events) cudaEventDestroy(e);
        events.clear();
        ms.push_back(wall_ms);
        return ms;
    }
};

inline std::string stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    char text[96];
    std::snprintf(text, sizeof(text), "%.3f [%.3f..%.3f]", v[v.size() / 2],
                  v.front(), v.back());
    return text;
}

// One row: label, then per phase "name=median [min..max]".
inline void report(const std::string& row, const std::vector<std::string>& names,
            const std::vector<std::vector<double>>& samples,
            const std::string& extra = "") {
    std::printf("%-58s", row.c_str());
    if (samples.empty()) {
        std::printf(" checked, not timed %s\n", extra.c_str());
        return;
    }
    for (std::size_t i = 0; i < names.size(); ++i) {
        std::vector<double> column;
        for (const auto& s : samples) column.push_back(s[i]);
        std::printf(" %s=%s", names[i].c_str(), stats(column).c_str());
    }
    std::printf(" %s\n", extra.c_str());
    std::fflush(stdout);
}

// ---------------------------------------------------------------- inputs

struct Points {
    std::string name;
    std::vector<double> xy;
    qt::Bounds root;
    U64 size() const { return xy.size() / 2; }
};

inline qt::Bounds bounds_of(const std::vector<double>& xy) {
    qt::Bounds b{INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (std::size_t i = 0; i < xy.size(); i += 2)
        b = {std::min(b.xmin, xy[i]), std::min(b.ymin, xy[i + 1]),
             std::max(b.xmax, xy[i]), std::max(b.ymax, xy[i + 1])};
    return b;
}

// Seeded generators; the seed is printed with every fixture.
inline Points generate(const std::string& kind, U64 n, U64 seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unit(0, 1);
    std::vector<double> xy;
    xy.reserve(2 * n);
    const double e = 1000;
    if (kind == "uniform") {
        for (U64 i = 0; i < 2 * n; ++i) xy.push_back(-e + 2 * e * unit(rng));
    } else if (kind == "clustered") {
        // Random walk with rare restarts: dense far-apart clusters.
        double x = 0, y = 0;
        for (U64 i = 0; i < n; ++i) {
            if (unit(rng) < 1e-4 || i == 0) {
                x = -e + 2 * e * unit(rng);
                y = -e + 2 * e * unit(rng);
            }
            x = std::clamp(x + (unit(rng) - 0.5) * 1e-3, -e, e);
            y = std::clamp(y + (unit(rng) - 0.5) * 1e-3, -e, e);
            xy.push_back(x);
            xy.push_back(y);
        }
    } else if (kind == "thin") {
        for (U64 i = 0; i < n; ++i) {
            xy.push_back(-e + 2 * e * unit(rng));
            xy.push_back(1e-3 * unit(rng));
        }
    } else if (kind == "coincident") {
        // Half the rows share one point; a quarter are 1-ulp neighbours.
        for (U64 i = 0; i < n; ++i) {
            double x = 1.0, y = 1.0;
            if (i % 4 == 1) x = std::nextafter(1.0, 2.0);
            if (i % 4 == 3) {
                x = -e + 2 * e * unit(rng);
                y = -e + 2 * e * unit(rng);
            }
            xy.push_back(x);
            xy.push_back(y);
        }
    } else if (kind == "boundary") {
        // Every pair of: the root edges, -0.0 and the midpoints of levels 1
        // to 16 along one path (0.0 first), each with its two neighbours.
        std::vector<double> v{-e, e, -0.0};
        double lo = -e, hi = e;
        for (int level = 1; level <= 16; ++level) {
            const double mid = lo * 0.5 + hi * 0.5;
            for (double m : {mid, std::nextafter(mid, -e), std::nextafter(mid, e)})
                v.push_back(m);
            (level % 2 ? lo : hi) = mid;
        }
        for (double x : v)
            for (double y : v) xy.push_back(x), xy.push_back(y);
    } else {
        REQUIRE(kind == "tiny-root");
        // A root a few ulps wide: midpoints exhaust long before depth 31.
        for (U64 i = 0; i < n; ++i) {
            xy.push_back(1.0 + std::ldexp(double(rng() % 64), -52));
            xy.push_back(1.0 + std::ldexp(double(rng() % 8), -52));
        }
    }
    auto root = bounds_of(xy);
    if (kind == "uniform" || kind == "clustered" || kind == "coincident" ||
        kind == "boundary")
        root = {-e, -e, e, e};
    const U64 rows = xy.size() / 2;
    return {kind + " " + std::to_string(rows) + " seed " + std::to_string(seed),
            std::move(xy), root};
}

// Boxes centred on data points (in distribution) or uniform over the root
// (out of distribution), sized for about `expected` points at uniform density.
inline std::vector<Box> queries(const Points& p, U64 count, double expected,
                         bool in_distribution, U64 seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unit(0, 1);
    const double w = p.root.xmax - p.root.xmin, h = p.root.ymax - p.root.ymin;
    const double scale = std::sqrt(expected / double(p.size()));
    std::vector<Box> out;
    for (U64 i = 0; i < count; ++i) {
        double x, y;
        if (in_distribution) {
            const U64 r = rng() % p.size();
            x = p.xy[2 * r];
            y = p.xy[2 * r + 1];
        } else {
            x = p.root.xmin + w * unit(rng);
            y = p.root.ymin + h * unit(rng);
        }
        out.push_back({x - 0.5 * scale * w, y - 0.5 * scale * h,
                       x + 0.5 * scale * w, y + 0.5 * scale * h});
    }
    return out;
}

// ------------------------------------------------------- host oracles

// The quadtree quantization: repeated closed-midpoint decisions inside the
// root (contract: quadtree-candidate-index.md), modelled independently.
inline U64 host_cell(double v, double lo, double hi, std::uint32_t depth) {
    U64 c = 0;
    for (std::uint32_t l = 0; l < depth; ++l) {
        const double mid = lo * 0.5 + hi * 0.5;
        const bool high = v >= mid;
        c = (c << 1) | U64(high);
        (high ? lo : hi) = mid;
    }
    return c;
}

inline U64 host_key(const Points& p, U64 row, std::uint32_t depth) {
    const U64 x = host_cell(p.xy[2 * row], p.root.xmin, p.root.xmax, depth);
    const U64 y =
        host_cell(p.xy[2 * row + 1], p.root.ymin, p.root.ymax, depth);
    U64 key = 0;
    for (int b = int(depth) - 1; b >= 0; --b)
        key = (key << 2) | (((y >> b) & 1) << 1) | ((x >> b) & 1);
    return key;
}

// Sorted arrays of a build: rows are exactly the rows of [0, n) not marked
// in `removed` (none when null), each once; each key is the model key of its
// row; and (key, row) strictly increases.
inline bool check_structure(const Points& p, std::uint32_t depth,
                            const std::vector<U64>& keys,
                            const std::vector<U64>& rows, std::string* why,
                            const std::vector<std::uint8_t>* removed = nullptr) {
    const U64 n = p.size();
    const U64 kept =
        n - (removed ? std::count(removed->begin(), removed->end(), 1) : 0);
    if (!kept || keys.size() != kept || rows.size() != kept)
        return *why = "nothing to compare or sizes differ", false;
    std::vector<char> seen(n, 0);
    for (U64 i = 0; i < kept; ++i) {
        if (rows[i] >= n || seen[rows[i]]++ || (removed && (*removed)[rows[i]]))
            return *why = "rows are not the expected row set", false;
        if (keys[i] != host_key(p, rows[i], depth))
            return *why = "key differs from the model at " +
                          std::to_string(i), false;
        if (i && !(keys[i - 1] < keys[i] ||
                   (keys[i - 1] == keys[i] && rows[i - 1] < rows[i])))
            return *why = "(key, row) order broken at " + std::to_string(i),
                   false;
    }
    return true;
}

// Exact pairs of all the closed boxes, counted from the points sorted by x.
inline U64 host_count(const Points& p, const std::vector<Box>& q) {
    std::vector<std::pair<double, double>> s(p.size());
    for (U64 i = 0; i < p.size(); ++i) s[i] = {p.xy[2 * i], p.xy[2 * i + 1]};
    std::sort(s.begin(), s.end());
    U64 total = 0;
    for (const auto& b : q)
        for (auto it = std::lower_bound(
                 s.begin(), s.end(), std::pair<double, double>{b.xmin, -INFINITY});
             it != s.end() && it->first <= b.xmax; ++it)
            total += it->second >= b.ymin && it->second <= b.ymax;
    return total;
}

// (query, row) pairs of the first `prefix` queries against the brute force:
// every pair names a compared query and an input row, every exact pair is
// present (no false negative), no row twice per query, and with `exact`,
// nothing else. Fails when no query was compared.
inline bool check_pairs(const Points& p, const std::vector<Box>& q, U64 prefix,
                 Pairs pairs, bool exact, std::string* why) {
    const U64 queries = std::min<U64>(prefix, q.size());
    for (const auto& [query, row] : pairs)
        if (query >= queries || row >= p.size())
            return *why = "pair (" + std::to_string(query) + ", " +
                          std::to_string(row) + ") outside the compared domain",
                   false;
    std::sort(pairs.begin(), pairs.end());
    U64 compared = 0, i = 0;
    for (U64 query = 0; query < queries; ++query) {
        std::vector<U64> got;
        for (; i < pairs.size() && pairs[i].first == query; ++i)
            got.push_back(pairs[i].second);
        if (std::adjacent_find(got.begin(), got.end()) != got.end())
            return *why = "row repeated for query " + std::to_string(query),
                   false;
        const Box b = q[query];
        U64 hits = 0;
        for (U64 r = 0; r < p.size(); ++r) {
            const double x = p.xy[2 * r], y = p.xy[2 * r + 1];
            if (!(x >= b.xmin && x <= b.xmax && y >= b.ymin && y <= b.ymax))
                continue;
            ++hits;
            if (!std::binary_search(got.begin(), got.end(), r))
                return *why = "false negative: query " +
                              std::to_string(query) + " row " +
                              std::to_string(r), false;
        }
        if (exact && hits != got.size())
            return *why = "non-exact pair for query " + std::to_string(query),
                   false;
        ++compared;
    }
    if (!compared) return *why = "no query compared", false;
    return true;
}

inline void require(bool ok, const std::string& what, const std::string& why) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s: %s\n", what.c_str(), why.c_str());
        std::exit(1);
    }
}

// ------------------------------------------------------------- builds

// A published build: the payload points into storage its producer keeps.
struct Built {
    qt::Payload payload{};
    U64 active = 0;
    Device<std::uint8_t> directory;
};

inline bool validate_payload(void* state, const qt::Payload* payload, U64,
                      void*) noexcept {
    return payload == &static_cast<Built*>(state)->payload;
}
inline bool retain_nothing(void*) noexcept { return true; }
inline void release_nothing(void*) noexcept {}

inline CandidateIndexView view_of(Built& b, U64 rows) {
    b.payload.owner = {&b, retain_nothing, release_nothing, validate_payload};
    return qt::make_candidate_view(&b.payload, {1, 2, 3, 4}, 1, rows,
                                   b.active);
}

// Product build: storage for one build_async, reused across reps.
struct Baseline {
    qt::BuildInput input{};
    qt::BuildRequirements req{};
    Device<U64> keys[2], rows[2], active;
    Device<std::uint8_t> scratch;
    Device<std::uint32_t> error;
    Baseline(const double* xy, const std::uint8_t* states, U64 n,
             qt::Bounds root, qt::Config config)
        : active(1), error(1) {
        input = {xy, states, n, 2, root, config, nullptr};
        REQUIRE(qt::build_requirements(primitive_context(), input, &req) ==
                CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
        for (auto* a : {keys, rows}) a[0] = Device<U64>(n), a[1] = Device<U64>(n);
        scratch = Device<std::uint8_t>(req.scratch_bytes);
    }
    void poison() {
        for (auto* a : {keys, rows}) a[0].poison(), a[1].poison();
        active.poison(), scratch.poison(), error.poison();
    }
    // Submits the build; the caller marks phases and synchronizes.
    qt::BuildResult submit() {
        qt::BuildStorage s{{keys[0].data, keys[1].data},
                           {rows[0].data, rows[1].data},
                           req.item_bytes,
                           scratch.data,
                           scratch.count,
                           error.data,
                           active.data};
        qt::BuildResult r{};
        REQUIRE(qt::build_async(primitive_context(), input, s, &r) ==
                CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
        return r;
    }
    // Waits for the build; points `out` at its sorted arrays.
    void take(Built* out, const qt::BuildResult& r) {
        CUDA(cudaStreamSynchronize(stream));
        REQUIRE(error.download(1)[0] == 0);
        out->active = active.download(1)[0];
        out->payload = r.payload;
        out->payload.retained_bytes = r.payload.logical_persistent_bytes;
        out->payload.build_peak_bytes = req.build_peak_bytes;
    }
};

enum class Keys { fp64, ordered };

// The product's work in this harness, with a choice of key form: keys |
// radix pairs over every key bit.
struct KeyBuild {
    const double* xy;
    U64 n;
    qt::Bounds root;
    qt::Config config;
    Device<U64> keys[2], rows[2];
    Device<std::uint8_t> scratch;
    KeyBuild(const double* points, U64 rows_, qt::Bounds r, qt::Config c)
        : xy(points), n(rows_), root(r), config(c),
          scratch(scratch_bytes(rows_, 0).radix) {
        for (auto* a : {keys, rows}) a[0] = Device<U64>(n), a[1] = Device<U64>(n);
    }
    // Keys and identity rows into keys[0], rows[0].
    void make_keys(Keys form) {
        if (form == Keys::fp64) {
            fp64_keys<<<grid_for(n), 256, 0, stream>>>(
                xy, n, root, config.max_depth, 0, keys[0].data, rows[0].data);
            return;
        }
        ordered_keys<<<grid_for(n), 256, 0, stream>>>(
            xy, n, root, config.max_depth, keys[0].data, rows[0].data);
    }
    void poison() {
        for (auto* a : {keys, rows}) a[0].poison(), a[1].poison();
        scratch.poison();
    }
    // Phases: keys | sort. Returns the buffer index holding the result.
    int build(Phases& t, Keys form) {
        make_keys(form);
        t.mark();
        return sort(t);
    }
    int sort(Phases& t) {
        cub::DoubleBuffer<U64> k(keys[0].data, keys[1].data),
            v(rows[0].data, rows[1].data);
        std::size_t bytes = scratch.count;
        CUDA(cub::DeviceRadixSort::SortPairs(scratch.data, bytes, k, v, n, 0,
                                             int(2 * config.max_depth + 1),
                                             stream));
        t.mark();
        return k.selector;
    }
};

// ------------------------------------------------------------- queries

// All pages of one batch cursor; returns pairs (or only counts them).
inline U64 run_batch(const CandidateIndexView& view, const Device<Box>& q,
              CandidateBatchResult result, U64 capacity, Pairs* out) {
    CandidateCursorRequirements need{};
    REQUIRE(candidate_batch_requirements(view, q.count,
                                         CandidateBatchPaging::Continuation,
                                         &need) == CandidateStatus::Success &&
            need.bytes);
    static Device<std::uint8_t> storage;
    static Device<U64> qout, rout;
    if (storage.count < need.bytes) storage = Device<std::uint8_t>(need.bytes);
    if (qout.count < capacity) qout = Device<U64>(capacity), rout = Device<U64>(capacity);
    CandidateBatchQueries batch{reinterpret_cast<const CandidateBox*>(q.data),
                                q.count};
    batch.result = result;
    CandidateBatchCursor cursor{};
    REQUIRE(create_candidate_batch_cursor(view, view.owner, view.generation,
                                          batch, storage.data, storage.count,
                                          stream, &cursor) ==
            CandidateStatus::Success);
    U64 total = 0;
    for (;;) {
        U64 count = 0;
        const auto status = candidate_batch_cursor_next(
            &cursor, qout.data, rout.data, capacity, &count, stream);
        REQUIRE(status == CandidateStatus::Success ||
                status == CandidateStatus::Done ||
                status == CandidateStatus::Progress);
        total += count;
        if (out && count) {
            const auto a = qout.download(count), b = rout.download(count);
            for (U64 i = 0; i < count; ++i) out->push_back({a[i], b[i]});
        }
        if (status == CandidateStatus::Done) break;
    }
    destroy_candidate_batch_cursor(&cursor, stream);
    return total;
}

inline void attach_directory(Built& b, const double* xy,
                             Device<std::uint32_t>& error) {
    qt::DirectoryRequirements req{};
    REQUIRE(qt::directory_requirements(b.payload, b.active, 0, &req) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    if (b.directory.count < req.bytes)
        b.directory = Device<std::uint8_t>(req.bytes);
    qt::Directory d{};
    REQUIRE(qt::build_directory_async(primitive_context(), b.payload,
                                      b.active, xy, 2, req, b.directory.data,
                                      b.directory.count, error.data,
                                      &d) == CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    CUDA(cudaStreamSynchronize(stream));
    REQUIRE(error.download(1)[0] == qt::directory_error_none);
    b.payload.directory = d;
}

}  // namespace study

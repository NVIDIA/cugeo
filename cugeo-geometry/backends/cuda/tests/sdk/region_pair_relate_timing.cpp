// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Answers hold by fixture construction; --wkb has no expected answers.
// Timing covers cursor creation and page drain after one discarded warmup.
// CTEST_FULL_OUTPUT prevents truncation; JSON reports median/min/max wall time.
// Usage: cugeo_geometry_cuda_sdk_region_pair_relate_timing [--smoke] [--repetitions N]
//        [--fixture NAME] [--size N] [--wkb FILE]
// --smoke uses the smallest cases and one timed run. --wkb excludes
// --fixture/--size; FILE is a little-endian uint64 row count, then each
// row's uint32 byte length and WKB.

#include "region_pair_cursor_fixture.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <tuple>
#include <utility>

namespace {

using namespace region_pair_fixture;

constexpr uint32_t kOperations[] = {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_CONTAINS,
                                    CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_TOUCHES};
constexpr const char* kNames[] = {"", "intersects", "contains", "within",
                                  "covers", "covered_by", "", "touches"};
constexpr uint64_t kPage = uint64_t{1} << 16;

// Expected pair counts by operation; empty: not checked.
using Expected = std::map<uint32_t, uint64_t>;

Expected expected(uint64_t intersects, uint64_t touches, uint64_t covers, uint64_t covered_by) {
    return {{CUGEO_GEOMETRY_CUDA_INTERSECTS, intersects}, {CUGEO_GEOMETRY_CUDA_TOUCHES, touches},
            {CUGEO_GEOMETRY_CUDA_COVERS, covers},         {CUGEO_GEOMETRY_CUDA_CONTAINS, covers},
            {CUGEO_GEOMETRY_CUDA_COVERED_BY, covered_by}, {CUGEO_GEOMETRY_CUDA_WITHIN, covered_by}};
}

// count x count squares of `size` every 4 units from (x0, y0).
std::vector<Ring> squares(double x0, double y0, double size, int count) {
    std::vector<Ring> out;
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < count; ++j)
            out.push_back(rectangle(x0 + 4 * i, y0 + 4 * j, x0 + 4 * i + size,
                                    y0 + 4 * j + size));
    return out;
}

// A grid of k x k unit tiles. Every edge between grid points is a polyline
// of `s` segments wobbled across the edge by a function of the edge alone.
// Each edge is generated once and shared by both tiles beside it, so that
// they hold the same vertices bit for bit: a recomputation may round
// differently (FMA contraction differs between inlined copies).
std::vector<Row> tiles(int k, int s) {
    std::map<std::tuple<int, int, bool>, Ring> edges;
    auto edge = [&](int x, int y, bool vertical) -> const Ring& {
        auto [it, fresh] = edges.try_emplace({x, y, vertical});
        if (!fresh) return it->second;
        const double phase = std::fmod(x * 0.731 + y * 1.913 + (vertical ? 0.37 : 0.0), 1.0);
        for (int i = 0; i <= s; ++i) {
            const double t = double(i) / s;
            const double off = i == 0 || i == s
                                   ? 0.0
                                   : 0.1 * std::sin(M_PI * t) * std::sin(7 * M_PI * (t + phase));
            it->second.push_back(vertical ? Point{x + off, y + t} : Point{x + t, y + off});
        }
        return it->second;
    };
    std::vector<Row> out;
    for (int y = 0; y < k; ++y)
        for (int x = 0; x < k; ++x) {
            Ring ring;
            auto append = [&ring](Ring part, bool reverse) {
                if (reverse) std::reverse(part.begin(), part.end());
                ring.insert(ring.end(), part.begin(), part.end() - 1);
            };
            append(edge(x, y, false), false);
            append(edge(x + 1, y, true), false);
            append(edge(x, y + 1, false), true);
            append(edge(x, y, true), true);
            ring.push_back(ring.front());
            out.push_back(polygon(std::move(ring)));
        }
    return out;
}

struct Fixture {
    std::string name;
    uint64_t size;
    std::vector<Row> left, right;  // right empty: a self-join of left
    Expected pairs;
    std::vector<uint32_t> operations;  // empty: every operation
};

// `f` with each input followed by a copy of its rows moved by +1 in x and y
// and scaled by 2^410: every copied coordinate's magnitude exceeds 2^400,
// the copies' boxes miss the originals', and the power-of-two scale keeps
// every orientation's sign, so each answer is the original's twice. The
// copies' binary32 boxes all clamp to the same corner, so every pair of
// copied rows is a candidate. Only CUGEO_GEOMETRY_CUDA_INTERSECTS runs.
Fixture beyond_band(Fixture f) {
    const auto copy = [](std::vector<Row>& rows) {
        const auto count = rows.size();
        for (size_t i = 0; i < count; ++i) {
            Row row = rows[i];
            for (auto& part : row.parts)
                for (auto& ring : part)
                    for (auto& [x, y] : ring) x = (x + 1) * 0x1p410, y = (y + 1) * 0x1p410;
            rows.push_back(std::move(row));
        }
    };
    copy(f.left);
    copy(f.right);
    f.name += "_beyond_band";
    f.pairs = {{CUGEO_GEOMETRY_CUDA_INTERSECTS, 2 * f.pairs.at(CUGEO_GEOMETRY_CUDA_INTERSECTS)}};
    f.operations = {CUGEO_GEOMETRY_CUDA_INTERSECTS};
    return f;
}

// Left: the comb S; right: S, S cut at y = 5 (covered), the comb filling
// S's gaps from y = 2 (touches along every tooth) and a strip over S's base.
Fixture combs(int n) {
    return {"comb", uint64_t(n), {polygon(square_wave_comb(n, 10))},
            {polygon(square_wave_comb(n, 10)), polygon(square_wave_comb(n, 5)), polygon(square_wave_comb(n, 10, true, 2)),
             polygon(rectangle(0, -2, 2.0 * n - 1, 0.5))},
            expected(4, 1, 2, 1)};
}

// Left: 1024 Points, the i-th inside tooth k = i * n / 1024 at (2k + 0.5, 5);
// right: the comb of n teeth. Every Point meets the comb.
Fixture comb_points(int n) {
    std::vector<Row> points;
    for (uint64_t i = 0; i < 1024; ++i) points.push_back(point(2.0 * (i * n / 1024) + 0.5, 5));
    return {"comb_points", uint64_t(n), std::move(points), {polygon(square_wave_comb(n, 10))},
            {{CUGEO_GEOMETRY_CUDA_INTERSECTS, 1024}}, {CUGEO_GEOMETRY_CUDA_INTERSECTS}};
}

// Left: c x c unit squares; right: the same squares, the squares between
// them (disjoint, inside the left box), and the squares beside them
// (sharing an edge each).
Fixture multiparts(int c) {
    return {"multipart", uint64_t(c) * c, {multipolygon(squares(0, 0, 1, c))},
            {multipolygon(squares(0, 0, 1, c)), multipolygon(squares(2, 2, 1, c - 1)),
             multipolygon(squares(1, 0, 1, c))},
            expected(2, 1, 1, 1)};
}

// A regular polygon of n vertices and radius r about (x, y), turned by t.
Ring ngon(double x, double y, double r, int n, double t) {
    Ring ring;
    for (int k = 0; k < n; ++k)
        ring.emplace_back(x + r * std::cos(t + 2 * M_PI * k / n),
                          y + r * std::sin(t + 2 * M_PI * k / n));
    ring.push_back(ring.front());
    return ring;
}

// Left: one part in each 4-unit cell of a c x c grid, a polygon of 3 to
// `vertices` vertices and radius 0.3 to 0.85 about a point within 0.5 of
// the cell's center, so inside [0.65, 3.35] of the cell; right: the same,
// a polygon of radius at most 0.3 about a point within 0.3 below and left
// of each cell's corner (disjoint from the left row, whose box its box
// meets), and a frame around each cell whose hole
// [0.5, 3.5] holds the cell's left part. Sizes, vertex counts and places
// come from a fixed seed; `shuffled` puts each row's parts in a seeded
// random order instead of the cells' order.
Fixture scattered(std::string name, int c, int vertices, bool shuffled) {
    std::mt19937 random(uint32_t(c) * 7919u + uint32_t(vertices));
    const auto uniform = [&](double low, double high) {
        return std::uniform_real_distribution<double>(low, high)(random);
    };
    const auto count = [&] { return std::uniform_int_distribution<int>(3, vertices)(random); };
    std::vector<Ring> parts, corners, frames;
    for (int i = 0; i < c; ++i)
        for (int j = 0; j < c; ++j) {
            parts.push_back(ngon(4 * i + 2 + uniform(-0.5, 0.5), 4 * j + 2 + uniform(-0.5, 0.5),
                                 uniform(0.3, 0.85), count(), uniform(0, M_PI)));
            corners.push_back(ngon(4 * i + uniform(-0.3, 0), 4 * j + uniform(-0.3, 0),
                                   uniform(0.05, 0.3), count(), uniform(0, M_PI)));
        }
    Row framed{CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, {}};
    for (int i = 0; i < c; ++i)
        for (int j = 0; j < c; ++j) {
            Ring hole = rectangle(4 * i + 0.5, 4 * j + 0.5, 4 * i + 3.5, 4 * j + 3.5);
            std::reverse(hole.begin(), hole.end());
            framed.parts.push_back(
                {rectangle(4 * i + 0.2, 4 * j + 0.2, 4 * i + 3.8, 4 * j + 3.8), std::move(hole)});
        }
    if (shuffled) {
        std::shuffle(parts.begin(), parts.end(), random);
        std::shuffle(corners.begin(), corners.end(), random);
        std::shuffle(framed.parts.begin(), framed.parts.end(), random);
    }
    return {std::move(name), uint64_t(c) * c,
            {multipolygon(parts)},
            {multipolygon(parts), multipolygon(corners), framed},
            expected(1, 0, 1, 1)};
}

// Left: a square with c x c square holes; right: the same, the hole
// fillings, and a square inside the left box over the holes.
Fixture holes(int c) {
    auto inner = squares(1, 1, 2, c);
    for (auto& ring : inner) std::reverse(ring.begin(), ring.end());
    const double side = 4.0 * c;
    return {"holes", uint64_t(c) * c, {polygon(rectangle(0, 0, side, side), inner)},
            {polygon(rectangle(0, 0, side, side), inner), multipolygon(squares(1, 1, 2, c)),
             polygon(rectangle(0.5, 0.5, side - 0.5, side - 0.5))},
            expected(3, 1, 1, 1)};
}

// A self-join of k x k tiles: each meets itself and its (up to eight)
// neighbors, and covers only itself.
Fixture tile_grid(int k) {
    const uint64_t meets = uint64_t(3 * k - 2) * (3 * k - 2), self = uint64_t(k) * k;
    return {"tiles", self, tiles(k, 64), {}, expected(meets, meets - self, self, self)};
}

cugeo_geometry_cuda_context* timing_context() {
    cugeo_geometry_cuda_context* context = nullptr;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.owned_device_bytes = UINT64_MAX;

    options.host_output_bytes = 1ull << 30;
    options.output_rows = kPage;
    options.point_tile = 1024;
    options.work_per_launch = 256;
    call(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &diagnostic), diagnostic, "context create");
    return context;
}

// Uploads `regions` into `handles.context`, keyed by row ordinal.
void upload(Handles& handles, const HostRegions& regions) {
    upload_and_prepare(handles, regions);
}

void prepare_index(Handles& handles) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(row_ordinal_index::prepare(handles.context, handles.geometry, &handles.index, nullptr,
                                    &diagnostic),
         diagnostic, "index prepare");
}

// Pair count of one cursor over (left, right) under `operation`.
uint64_t count_pairs(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
                     uint32_t operation) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto left_info = descriptor<cugeo_geometry_cuda_index_info>(), right_info = descriptor<cugeo_geometry_cuda_index_info>();
    call(cugeo_geometry_cuda_index_get_info(left, &left_info, &diagnostic), diagnostic, "left info");
    call(cugeo_geometry_cuda_index_get_info(right, &right_info, &diagnostic), diagnostic, "right info");
    auto request = descriptor<cugeo_geometry_cuda_region_pair_request>();
    request.operation = operation;
    request.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
    request.left_count = left_info.rows;
    request.expected_left_identity = left_info.region_identity;
    request.expected_right_identity = right_info.region_identity;
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(context, left, right, &request, &cursor, nullptr,
                                         &diagnostic),
         diagnostic, "cursor create");
    uint64_t pairs = 0;
    for (;;) {
        cugeo_geometry_cuda_result* page = nullptr;
        call(cugeo_geometry_cuda_region_pair_cursor_next(cursor, kPage, &page, nullptr, &diagnostic),
             diagnostic, "cursor next");
        auto info = descriptor<cugeo_geometry_cuda_result_info>();
        call(cugeo_geometry_cuda_result_get_info(page, &info, &diagnostic), diagnostic, "page info");
        cugeo_geometry_cuda_result_release(page);
        auto state = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor, &state, &diagnostic), diagnostic,
             "cursor info");
        pairs += info.length;
        if (state.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
    }
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    return pairs;
}

void time_pairs(const std::string& name, uint64_t size, cugeo_geometry_cuda_context* context,
                cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right, const Expected& pairs,
                int repetitions, std::vector<uint32_t> operations = {}) {
    if (operations.empty()) operations.assign(std::begin(kOperations), std::end(kOperations));
    for (const auto operation : operations) {
        std::vector<double> ms;
        uint64_t found = 0;
        for (int run = 0; run <= repetitions; ++run) {
            const auto start = std::chrono::steady_clock::now();
            found = count_pairs(context, left, right, operation);
            const std::chrono::duration<double, std::milli> took =
                std::chrono::steady_clock::now() - start;
            if (run) ms.push_back(took.count());
        }
        std::sort(ms.begin(), ms.end());
        std::printf("{\"fixture\":\"%s\",\"size\":%llu,\"operation\":\"%s\",\"pairs\":%llu,"
                    "\"runs\":%zu,\"median_ms\":%.3f,\"min_ms\":%.3f,\"max_ms\":%.3f}\n",
                    name.c_str(), static_cast<unsigned long long>(size), kNames[operation],
                    static_cast<unsigned long long>(found), ms.size(), ms[ms.size() / 2],
                    ms.front(), ms.back());
        std::fflush(stdout);
        const auto want = pairs.find(operation);
        expect(want == pairs.end() || want->second == found,
               name + " " + kNames[operation] + ": " + std::to_string(found) +
                   " pairs, expected " + (want == pairs.end() ? "" : std::to_string(want->second)));
    }
}

void run_fixture(const Fixture& f, int repetitions) {
    Handles left, right;
    left.context = timing_context();
    upload(left, HostRegions(f.left, 4326, 71));
    if (!f.right.empty()) {
        cugeo_geometry_cuda_context_retain(left.context);
        right.context = left.context;
        upload(right, HostRegions(f.right, 4326, 72));
    }
    time_pairs(f.name, f.size, left.context, left.index, right.index ? right.index : left.index,
               f.pairs, repetitions, f.operations);
}

void run_wkb(const char* path, int repetitions) {
    std::ifstream in(path, std::ios::binary);
    expect(bool(in), std::string("cannot open WKB file ") + path);
    uint64_t rows = 0;
    expect(bool(in.read(reinterpret_cast<char*>(&rows), 8)), "WKB file has no row count");
    std::vector<uint8_t> payload;
    std::vector<int64_t> offsets{0};
    for (uint64_t i = 0; i < rows; ++i) {
        uint32_t length = 0;
        expect(bool(in.read(reinterpret_cast<char*>(&length), 4)), "WKB file is truncated");
        const auto at = payload.size();
        payload.resize(at + length);
        expect(bool(in.read(reinterpret_cast<char*>(payload.data() + at), length)),
               "WKB file is truncated");
        offsets.push_back(int64_t(payload.size()));
    }
    Handles handles;
    handles.context = timing_context();
    auto column = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
    column.kind = CUGEO_GEOMETRY_CUDA_REGION;
    column.rows = rows;
    column.payload = payload.data();
    column.payload_bytes = payload.size();
    // int64 offsets under CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64 (cugeo/geometry/cuda/cuda_interop/common.h).
    column.offsets = reinterpret_cast<const int32_t*>(offsets.data());
    column.offsets_bytes = offsets.size() * sizeof(int64_t);
    column.flags = CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64;
    column.identity = {73, 29, 73, 29, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 0};
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_geometry_decode_wkb_host(handles.context, &column, &handles.geometry, nullptr,
                                        &diagnostic),
         diagnostic, "WKB decode");
    prepare_index(handles);
    time_pairs("wkb", rows, handles.context, handles.index, handles.index, {}, repetitions);
}

}  // namespace

int main(int argc, char** argv) {
    bool smoke = false;
    int repetitions = 5;
    const char* wkb = nullptr;
    const char* only = nullptr;
    uint64_t size = 0;
    bool sized = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--smoke")) smoke = true;
        else if (!std::strcmp(argv[i], "--repetitions") && i + 1 < argc)
            repetitions = std::max(1, std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--wkb") && i + 1 < argc) wkb = argv[++i];
        else if (!std::strcmp(argv[i], "--fixture") && i + 1 < argc) only = argv[++i];
        else if (!std::strcmp(argv[i], "--size") && i + 1 < argc) {
            const char* text = argv[++i];
            char* end = nullptr;
            sized = true;
            size = *text >= '0' && *text <= '9' ? std::strtoull(text, &end, 10) : 0;
            if (!size || *end) {
                std::fprintf(stderr, "%s: --size needs a positive integer, not '%s'\n", argv[0],
                             text);
                return 2;
            }
        } else {
            std::fprintf(stderr,
                         "usage: %s [--smoke] [--repetitions N] [--fixture NAME] [--size N] "
                         "[--wkb FILE]\n",
                         argv[0]);
            return 2;
        }
    }
    if (only && !*only) {
        std::fprintf(stderr, "%s: --fixture needs a fixture name\n", argv[0]);
        return 2;
    }
    if (wkb && (only || sized)) {
        std::fprintf(stderr, "%s: --fixture and --size do not apply to --wkb\n", argv[0]);
        return 2;
    }
    if (smoke) repetitions = 1;
    std::printf("CTEST_FULL_OUTPUT\n");
    try {
        if (wkb) {
            run_wkb(wkb, repetitions);
            return 0;
        }
        // Each selected fixture is built just before its run and freed after it;
        // a fixture --fixture or --size excludes is never built.
        struct Listed {
            std::string name;
            uint64_t size;
            std::function<Fixture()> build;
        };
        std::vector<Listed> fixtures;
        const std::vector<int> teeth =
            smoke ? std::vector<int>{256} : std::vector<int>{16384, 65536, 262144, 1048576};
        for (const int n : teeth) fixtures.push_back({"comb", uint64_t(n), [n] { return combs(n); }});
        for (const int c : smoke ? std::vector<int>{8} : std::vector<int>{32, 64, 128}) {
            const uint64_t parts = uint64_t(c) * c;
            fixtures.push_back({"multipart", parts, [c] { return multiparts(c); }});
            fixtures.push_back({"holes", parts, [c] { return holes(c); }});
        }
        for (const int c : smoke ? std::vector<int>{8} : std::vector<int>{32, 64, 128}) {
            const uint64_t parts = uint64_t(c) * c;
            fixtures.push_back(
                {"scattered", parts, [c] { return scattered("scattered", c, 64, false); }});
            fixtures.push_back({"scattered_shuffled", parts, [c] {
                                    return scattered("scattered_shuffled", c, 64, true);
                                }});
        }
        for (auto const& [c, vertices] : smoke ? std::vector<std::pair<int, int>>{{2, 1024}}
                                               : std::vector<std::pair<int, int>>{
                                                     {2, 65536}, {4, 16384}, {8, 4096}})
            fixtures.push_back({"large_parts", uint64_t(c) * c, [c = c, vertices = vertices] {
                                    return scattered("large_parts", c, vertices, false);
                                }});
        const std::vector<int> pointed =
            smoke ? std::vector<int>{256} : std::vector<int>{4096, 65536, 262144};
        for (const int n : pointed)
            fixtures.push_back({"comb_points", uint64_t(n), [n] { return comb_points(n); }});
        const int k = smoke ? 6 : 64;
        fixtures.push_back({"tiles", uint64_t(k) * k, [k] { return tile_grid(k); }});
        for (const int c : smoke ? std::vector<int>{8} : std::vector<int>{8, 16, 32})
            fixtures.push_back({"multipart_beyond_band", uint64_t(c) * c,
                                [c] { return beyond_band(multiparts(c)); }});
        for (const int t : smoke ? std::vector<int>{6} : std::vector<int>{8, 16})
            fixtures.push_back({"tiles_beyond_band", uint64_t(t) * t,
                                [t] { return beyond_band(tile_grid(t)); }});
        for (const int n : pointed)
            fixtures.push_back({"comb_points_beyond_band", uint64_t(n),
                                [n] { return beyond_band(comb_points(n)); }});
        int ran = 0;
        for (const auto& listed : fixtures)
            if ((!only || listed.name == only) && (!sized || listed.size == size)) {
                const Fixture f = listed.build();
                expect(f.name == listed.name && f.size == listed.size,
                       "fixture " + f.name + " of size " + std::to_string(f.size) + " listed as " +
                           listed.name + " of size " + std::to_string(listed.size));
                run_fixture(f, repetitions);
                ++ran;
            }
        if (only || sized) expect(ran > 0, "no fixture of that name and size");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "region_pair_relate_timing: %s\n", error.what());
        return 1;
    }
    return 0;
}

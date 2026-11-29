// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The sequential classifier is the oracle outside the prunable coordinate band.
// Usage: cugeo_geometry_cuda_sdk_region_pair_cursor_out_of_band
//        [--designed | --designed-pairs | --designed-first-match]
// --designed limits rows; --designed-pairs limits pairs for racecheck;
// --designed-first-match covers all designed rows for the nightly sanitizer.

#include "region_pair_cursor_fixture.hpp"
#include "src/geometry/region_region.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <random>

namespace {

using namespace region_pair_fixture;

// A product of two coordinate differences of this magnitude overflows, so
// `orient` refuses wherever the determinant needs one.
constexpr double kBig = 0x1p700;
// Rows scaled by this lie outside the band (2^400), while every product the
// predicates form between two of them stays inside the expansion's window.
constexpr double kScale = 0x1p410;

Ring scaled(Ring ring) {
    for (auto& [x, y] : ring) x *= kScale, y *= kScale;
    return ring;
}
Row scaled(Row row) {
    for (auto& part : row.parts)
        for (auto& ring : part) ring = scaled(std::move(ring));
    return row;
}
Row with_parts(uint8_t family, std::vector<Ring> rings) {
    Row row{CUGEO_GEOMETRY_CUDA_NONEMPTY, family, {}};
    for (auto& ring : rings) row.parts.push_back(Part{std::move(ring)});
    return row;
}
// A closed ring of n vertices (n - 1 distinct) on a circle, vertex `start`
// at angle 0.
Ring circle(double cx, double cy, double radius, int n, double start = 0) {
    Ring ring;
    for (int i = 0; i + 1 < n; ++i) {
        const double angle = 2 * M_PI * (i - start) / (n - 1);
        ring.emplace_back(cx + radius * std::cos(angle), cy + radius * std::sin(angle));
    }
    ring.push_back(ring.front());
    return ring;
}
// A zigzag line of n segments across [0, 4] x [0, 4].
Ring zigzag(int n) {
    Ring line;
    for (int i = 0; i <= n; ++i) line.emplace_back(4.0 * i / n, i % 2 ? 3.5 : 0.5);
    return line;
}

// Designed pairs and the classifier's answer each is built for.
enum Outcome : uint8_t { kNone = 0, kHit = 1, kRefused = 2 };
struct Designed {
    uint64_t left, right;
    Outcome outcome;
    const char* what;
};

struct Corpus {
    std::vector<Row> left, right;
    std::vector<Designed> designed;
};

Corpus designed_corpus() {
    Corpus c;
    c.right = {
        polygon(rectangle(0, 0, 4, 4)),                              // 0: in band
        scaled(polygon(rectangle(0, 0, 4, 4))),                      // 1
        polygon({{0, 0}, {4, 0}, {kBig, kBig}, {0, 4}, {0, 0}}),     // 2
        linestring(zigzag(40)),                                      // 3: in band
        with_parts(6, {rectangle(10, 10, 12, 12), scaled(rectangle(100, 100, 101, 101))}),  // 4
        point(3 * kScale, 3 * kScale),                               // 5
        point(2 * kScale, 2 * kScale),                               // 6
        scaled(polygon(retraced(2))),                                // 7: winding 2 inside
        // 8: two holes, the second's top edge inside the first.
        scaled(polygon(rectangle(0, 0, 8, 8), {rectangle(2, 2, 6, 6), rectangle(3, 1, 5, 3)})),
        // 9: 39 edges, of which only edge 32, (31, 32), crosses the eastward
        // ray from the centre or from any point within 0.08 of its height.
        scaled(polygon(circle(4, 4, 2, 40, 31.25))),
        // 10 - 14, in band: a polygon with a hole; three parts, the middle
        // one empty; a comb of 40001 vertices (more than 32 superblocks); a
        // shell wound twice; a Point.
        polygon(rectangle(0, 0, 8, 8), {rectangle(2, 2, 6, 6)}),
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, {Part{rectangle(10, 10, 12, 12)}, Part{},
                                Part{rectangle(20, 20, 22, 22)}}},
        polygon(square_wave_comb(10000, 10)),
        polygon(retraced(2)),
        point(1, 1),
    };
    c.left = {
        // 0: a contact on its first segment, then segments out to kBig.
        linestring({{-1, 1}, {1, 1}, {kBig, kBig}, {1, 3}, {-1, 3}, {kBig, kBig}, {2, 5}}),
        // 1: segments out to kBig first, then contacts.
        linestring({{kBig, kBig}, {1, 1}, {-1, 1}, {-1, 3}, {kBig, kBig}, {1, 3}, {-1, 3}}),
        // 2: an L around the scaled square, near but apart from it.
        scaled(linestring({{5, -1}, {5, 5}, {-1, 5}})),
        // 3: inside the scaled square (a located vertex).
        scaled(polygon(rectangle(1, 1, 2, 2))),
        // 4, 5: inside the square and in band, and a Point inside it.
        polygon(rectangle(1, 1, 2, 2)),
        point(2 * kScale, 2 * kScale),
        // 6, 7: a part inside right 4's first part, then one outside right 4,
        // and the other way round; fewer than 32 probes. (A ring is closed,
        // so a probe's orientation is a segment pair's, which the classifier
        // tests first: probes find hits, never refusals.)
        with_parts(6, {rectangle(10.5, 10.5, 11, 11), rectangle(20, 20, 21, 21)}),
        with_parts(6, {rectangle(20, 20, 21, 21), rectangle(10.5, 10.5, 11, 11)}),
        // 8, 9: the same alternating over 10 parts (50 probes, one per lane).
        with_parts(6, {rectangle(10.5, 10.5, 11, 11), rectangle(20, 20, 21, 21),
                       rectangle(11, 11, 11.5, 11.5), rectangle(22, 22, 23, 23),
                       rectangle(10.2, 11, 10.4, 11.2), rectangle(24, 24, 25, 25),
                       rectangle(11, 10.2, 11.2, 10.4), rectangle(26, 26, 27, 27),
                       rectangle(10.6, 11.4, 10.8, 11.6), rectangle(28, 28, 29, 29)}),
        with_parts(6, {rectangle(20, 20, 21, 21), rectangle(10.5, 10.5, 11, 11),
                       rectangle(22, 22, 23, 23), rectangle(11, 11, 11.5, 11.5),
                       rectangle(24, 24, 25, 25), rectangle(10.2, 11, 10.4, 11.2),
                       rectangle(26, 26, 27, 27), rectangle(11, 10.2, 11.2, 10.4),
                       rectangle(28, 28, 29, 29), rectangle(10.6, 11.4, 10.8, 11.6)}),
        // 10: a 60-vertex ring inside right 4's first part and in band.
        polygon(circle(11, 11, 0.5, 60)),
        // 11: a Point inside right 2's ring with no orientation needed.
        point(2, 2),
        // 12, 13: a Point apart from right 6, before a row whose first vertex
        // is right 6.
        point(5 * kScale, 5 * kScale),
        scaled(polygon(rectangle(2, 2, 3, 3))),
        // 14, 15: rings beside right 4's first part, at its height, of 40
        // and 12 vertices.
        polygon(circle(30, 11, 0.5, 40)),
        polygon(circle(30, 11, 0.5, 12)),
        // 16 - 19: inside right 8's first hole: rows of 5 and 40 vertices, a
        // Point, and a Point on the second hole's top edge.
        scaled(polygon(rectangle(3.25, 3.5, 4, 4.5))),
        scaled(polygon(circle(4, 4.5, 0.5, 40))),
        point(3 * kScale, 4 * kScale),
        point(4 * kScale, 3 * kScale),
        // 20, 21: a Point and 5 vertices inside right 9, by its edge 32 alone.
        point(4 * kScale, 4 * kScale),
        scaled(polygon(rectangle(3.9, 3.95, 4.1, 4.05))),
        // 22 - 34: in-band Points; 35: an in-band polygon around right 14;
        // 36: an in-band Point on the first edge of right 10's hole.
        point(1, 1),
        point(4, 4),
        point(2, 4),
        point(8, 8),
        point(21, 21),
        point(15, 15),
        point(14000.5, 5),
        point(14001.5, 5),
        point(14000, 5),
        point(14001, 10),
        point(2, 2),
        point(1, 2),
        point(0, 0.5),
        polygon(rectangle(0.5, 0.5, 1.5, 1.5)),
        point(4, 2),
    };
    c.designed = {
        {0, 0, kHit, "a contact before segments that refuse"},
        {1, 0, kRefused, "a refusal before contacts"},
        {0, 3, kHit, "a contact before refusals, against 40 segments"},
        {1, 3, kRefused, "a refusal before contacts, against 40 segments"},
        {2, 1, kNone, "out-of-band rows that do not meet"},
        {3, 1, kHit, "a vertex inside an out-of-band polygon"},
        {4, 2, kHit, "an in-band polygon located in a ring out to kBig"},
        {5, 1, kHit, "an out-of-band Point inside a polygon"},
        {5, 2, kRefused, "a Point whose location refuses"},
        {6, 4, kHit, "a located vertex first"},
        {7, 4, kHit, "vertices outside before a located one"},
        {8, 4, kHit, "located vertices first, one per lane"},
        {9, 4, kHit, "vertices outside first, one per lane"},
        {10, 4, kHit, "60 located vertices"},
        {11, 2, kHit, "an in-band Point inside a ring out to kBig"},
        {3, 5, kNone, "an out-of-band Point outside an out-of-band polygon"},
        {5, 6, kHit, "equal out-of-band Points"},
        {12, 6, kNone, "out-of-band Points apart, before a row that meets the right one"},
        {14, 4, kNone, "40 vertices outside, one probe per lane"},
        {15, 4, kNone, "12 vertices outside"},
        {5, 7, kHit, "a Point inside a shell wound twice, by the nonzero rule"},
        {3, 7, kNone, "vertices inside a shell wound twice, by the even-odd rule"},
        {16, 8, kNone, "5 vertices inside a hole"},
        {17, 8, kNone, "40 vertices inside a hole, one probe per lane"},
        {18, 8, kNone, "a Point inside a hole"},
        {19, 8, kNone, "a Point inside a hole, on a later hole's edge"},
        {20, 9, kHit, "a Point inside a ring by its edge 32 alone"},
        {21, 9, kHit, "5 vertices inside a ring by its edge 32 alone"},
        {22, 10, kHit, "an in-band Point inside a shell"},
        {23, 10, kNone, "an in-band Point inside a hole"},
        {24, 10, kHit, "an in-band Point on a hole's edge"},
        {25, 10, kHit, "an in-band Point on a shell's vertex"},
        {26, 11, kHit, "an in-band Point inside the part after an empty part"},
        {27, 11, kNone, "an in-band Point between parts, beside an empty part"},
        {28, 12, kHit, "an in-band Point inside a tooth of a comb"},
        {29, 12, kNone, "an in-band Point between teeth of a comb"},
        {30, 12, kHit, "an in-band Point on a comb's edge"},
        {31, 12, kHit, "an in-band Point on a comb's vertex"},
        {32, 13, kHit, "an in-band Point inside a shell wound twice, by the nonzero rule"},
        {22, 14, kHit, "equal in-band Points"},
        {33, 14, kNone, "in-band Points apart"},
        {34, 3, kHit, "an in-band Point on a line's vertex"},
        {35, 14, kHit, "an in-band Point inside a polygon, the Point on the right"},
        {36, 10, kHit, "an in-band Point on a hole's first edge"},
    };
    return c;
}

// Random rows on a grid of [0, 8] whose coordinates are, by draw, in band,
// tiny, scaled, or kBig; with lines, polygons, Points and multipolygons, and
// squares with a square hole.
std::vector<Row> random_rows(std::mt19937_64& rng, int count) {
    std::uniform_int_distribution<int> grid(0, 32), pick(0, 63);
    const auto coordinate = [&] {
        const double value = grid(rng) / 4.0;
        switch (pick(rng)) {
            case 0: return kBig;
            case 1:
            case 2:
            case 3: return value * kScale;
            case 4: return 0x1p-420;
            default: return value;
        }
    };
    const auto ring = [&](int n, bool closed) {
        Ring out;
        for (int i = 0; i < n; ++i) out.emplace_back(coordinate(), coordinate());
        if (closed) out.push_back(out.front());
        return out;
    };
    // A square with a square hole, the pair at a random place and scale.
    const auto holed = [&] {
        const double x = grid(rng) / 8.0, y = grid(rng) / 8.0, side = 1 + grid(rng) / 8.0;
        const double scale = pick(rng) < 16 ? kScale : 1;
        const auto square = [&](double inset) {
            Ring out = rectangle(x + inset, y + inset, x + side - inset, y + side - inset);
            for (auto& [px, py] : out) px *= scale, py *= scale;
            return out;
        };
        return polygon(square(0), {square(side / 4)});
    };
    std::vector<Row> rows;
    for (int i = 0; i < count; ++i) {
        const int n = 2 + int(rng() % 45);
        switch (rng() % 5) {
            case 0: rows.push_back(linestring(ring(n, false))); break;
            case 1: rows.push_back(polygon(ring(std::max(n, 3), true))); break;
            case 2: rows.push_back(point(coordinate(), coordinate())); break;
            case 3: rows.push_back(holed()); break;
            default: rows.push_back(with_parts(6, {ring(3 + n / 4, true), ring(3 + n / 3, true)}));
        }
    }
    return rows;
}

// The sequential classifier, one thread per pair (left row * rights + right
// row): bit 0 its answer, bit 1 its refusal.
__global__ void classify(cugeo_geometry_cuda::geometry::RegionView left, cugeo_geometry_cuda::geometry::RegionView right,
                         uint8_t* out) {
    const uint64_t pair = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair >= left.rows * right.rows) return;
    auto support = cugeo_geometry_cuda::geometry::region_region::OrientationSupport::supported;
    const bool hit = cugeo_geometry_cuda::geometry::region_region::intersects(
        left, pair / right.rows, right, pair % right.rows, support);
    out[pair] = uint8_t(hit) |
                uint8_t(support != cugeo_geometry_cuda::geometry::region_region::OrientationSupport::supported)
                    << 1;
}

template <class T>
T* device_copy(const std::vector<T>& values, std::vector<void*>& owned) {
    void* data = nullptr;
    expect(cudaMalloc(&data, std::max<size_t>(1, values.size()) * sizeof(T)) == cudaSuccess,
           "cudaMalloc");
    owned.push_back(data);
    expect(cudaMemcpy(data, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice) ==
               cudaSuccess,
           "cudaMemcpy");
    return static_cast<T*>(data);
}

cugeo_geometry_cuda::geometry::RegionView view_of(const HostRegions& h, std::vector<void*>& owned) {
    cugeo_geometry_cuda::geometry::GeometryColumn column{
        device_copy(h.coordinates, owned), device_copy(h.row_parts, owned),
        device_copy(h.part_rings, owned), device_copy(h.ring_coordinates, owned),
        device_copy(h.states, owned),      device_copy(h.families, owned),
        device_copy(h.dimensions, owned),  h.rows.size(),
        h.part_rings.size() - 1,           h.ring_coordinates.size() - 1,
        h.coordinates.size() / 4};
    return cugeo_geometry_cuda::geometry::RegionView(column);
}

std::vector<uint8_t> oracle(const HostRegions& left, const HostRegions& right) {
    std::vector<void*> owned;
    const auto pairs = left.rows.size() * right.rows.size();
    uint8_t* out = device_copy(std::vector<uint8_t>(pairs), owned);
    classify<<<unsigned((pairs + 127) / 128), 128>>>(view_of(left, owned), view_of(right, owned),
                                                     out);
    std::vector<uint8_t> host(pairs);
    expect(cudaMemcpy(host.data(), out, pairs, cudaMemcpyDeviceToHost) == cudaSuccess,
           "oracle copy");
    for (void* data : owned) cudaFree(data);
    return host;
}

bool shells_meet(const Row& left, const Row& right) {
    const auto a = shell_box(left), b = shell_box(right);
    return !(a[0] > b[2] || b[0] > a[2] || a[1] > b[3] || b[1] > a[3]);
}

// Runs every (left, right) pair as one cursor: left row l alone, against an
// index holding right row r after r NULL rows, so that both source rows are
// the pair's own; with `designed_pairs`, only the corpus's designed pairs.
// `expected` is the corpus's oracle. Returns the counts of hits, refusals and
// neither.
std::array<uint64_t, 3> run(const Corpus& corpus, const std::vector<uint8_t>& expected,
                            bool designed_pairs = false) {
    const auto designed = [&](uint64_t l, uint64_t r) {
        return std::any_of(corpus.designed.begin(), corpus.designed.end(),
                           [&](const Designed& d) { return d.left == l && d.right == r; });
    };
    const HostRegions left(corpus.left, 4326, 81);
    for (const auto& d : corpus.designed)
        expect(expected[d.left * corpus.right.size() + d.right] == d.outcome,
               std::string("the classifier's answer is not the designed one: ") + d.what);
    Handles left_handles = prepare(left);
    std::array<uint64_t, 3> counts{};
    for (uint64_t r = 0; r < corpus.right.size(); ++r) {
        std::vector<Row> padded(r, null_polygon());
        padded.push_back(corpus.right[r]);
        Handles right_handles;
        cugeo_geometry_cuda_context_retain(left_handles.context);
        right_handles.context = left_handles.context;
        upload_and_prepare(right_handles, HostRegions(padded, 4326, 83 + r));
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto left_info = descriptor<cugeo_geometry_cuda_index_info>(), right_info = descriptor<cugeo_geometry_cuda_index_info>();
        call(cugeo_geometry_cuda_index_get_info(left_handles.index, &left_info, &diagnostic), diagnostic,
             "left info");
        call(cugeo_geometry_cuda_index_get_info(right_handles.index, &right_info, &diagnostic), diagnostic,
             "right info");
        for (uint64_t l = 0; l < corpus.left.size(); ++l) {
            if (designed_pairs && !designed(l, r)) continue;
            const auto answer = expected[l * corpus.right.size() + r];
            const bool candidate = shells_meet(corpus.left[l], corpus.right[r]);
            const auto name = "pair (" + std::to_string(l) + ", " + std::to_string(r) + ")";
            auto request = descriptor<cugeo_geometry_cuda_region_pair_request>();
            request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
            request.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
            request.left_offset = l;
            request.left_count = 1;
            request.expected_left_identity = left_info.region_identity;
            request.expected_right_identity = right_info.region_identity;
            cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
            call(cugeo_geometry_cuda_region_pair_cursor_create(left_handles.context, left_handles.index,
                                                 right_handles.index, &request, &cursor,
                                                 nullptr, &diagnostic),
                 diagnostic, "cursor create");
            if (candidate && (answer & kRefused)) {
                cugeo_geometry_cuda_result* page = nullptr;
                diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
                const auto status =
                    cugeo_geometry_cuda_region_pair_cursor_next(cursor, 4, &page, nullptr, &diagnostic);
                const auto pair = "ST_Intersects source pair (" + std::to_string(l) + ", " +
                                  std::to_string(r) + ")";
                expect(status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !page &&
                           std::string(diagnostic.message).find(pair) != std::string::npos,
                       name + ": the classifier's numeric refusal was not reported for it");
                ++counts[2];
            } else {
                const bool hit = candidate && (answer & kHit);
                expect(drain(cursor, 4, false) == (hit ? PairBag{{l, r}} : PairBag{}),
                       name + ": the cursor's answer differs from the classifier's");
                ++counts[hit ? 1 : 0];
            }
            cugeo_geometry_cuda_region_pair_cursor_release(cursor);
        }
    }
    return counts;
}

// CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH (api.h, cugeo_geometry_cuda_region_pair_request): left row
// l alone against an index of every right row emits one pair with a right
// row the classifier hits among l's candidates, whatever its refused
// candidates. Without a hit and with a refused candidate, l emits nothing and
// is counted in refused_left_rows, and with refused id arrays the cursor
// writes one of its refused pairs there. `expected` is the corpus's oracle; `rows` lists the left
// rows checked (every one when empty). Returns the rows matched beside a refused candidate and the rows
// refused.
std::array<uint64_t, 2> first_match(const Corpus& corpus, const std::vector<uint8_t>& expected,
                                    std::vector<uint64_t> rows = {}) {
    const HostRegions left(corpus.left, 4326, 81);
    const HostRegions right(corpus.right, 4326, 82);
    Handles left_handles = prepare(left);
    Handles right_handles;
    cugeo_geometry_cuda_context_retain(left_handles.context);
    right_handles.context = left_handles.context;
    upload_and_prepare(right_handles, right);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto left_info = descriptor<cugeo_geometry_cuda_index_info>(), right_info = descriptor<cugeo_geometry_cuda_index_info>();
    call(cugeo_geometry_cuda_index_get_info(left_handles.index, &left_info, &diagnostic), diagnostic,
         "left info");
    call(cugeo_geometry_cuda_index_get_info(right_handles.index, &right_info, &diagnostic), diagnostic,
         "right info");
    if (rows.empty())
        for (uint64_t l = 0; l < corpus.left.size(); ++l) rows.push_back(l);
    std::vector<void*> owned;
    uint64_t* const ids = device_copy(std::vector<uint64_t>{UINT64_MAX, UINT64_MAX}, owned);
    cudaStream_t stream{};
    expect(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
           "refused id stream");
    struct Release {
        std::vector<void*>& owned;
        cudaStream_t stream;
        ~Release() {
            for (void* data : owned) cudaFree(data);
            cudaStreamDestroy(stream);
        }
    } const release{owned, stream};
    const auto drained = [&](uint64_t l, bool write_ids, uint64_t* refused) {
        auto request = descriptor<cugeo_geometry_cuda_region_pair_request>();
        request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
        request.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
        request.flags = CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH;
        if (write_ids) {
            request.refused_left_ids = ids;
            request.refused_right_ids = ids + 1;
            request.refused_ids_stream = stream;
            request.refused_capacity = 1;
        }
        request.left_offset = l;
        request.left_count = 1;
        request.expected_left_identity = left_info.region_identity;
        request.expected_right_identity = right_info.region_identity;
        cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
        call(cugeo_geometry_cuda_region_pair_cursor_create(left_handles.context, left_handles.index,
                                             right_handles.index, &request, &cursor, nullptr,
                                             &diagnostic),
             diagnostic, "first-match cursor create");
        const auto bag = drain(cursor, 4, false);
        auto telemetry = descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &telemetry, &diagnostic), diagnostic,
             "first-match telemetry");
        cugeo_geometry_cuda_region_pair_cursor_release(cursor);
        *refused = telemetry.refused_left_rows;
        return bag;
    };
    const auto one_of = [](const PairBag& bag, uint64_t l, const std::set<uint64_t>& rights) {
        return bag.size() == 1 && bag.begin()->first == l &&
               rights.count(bag.begin()->second) != 0;
    };
    std::array<uint64_t, 2> counts{};
    for (const auto l : rows) {
        std::set<uint64_t> hits, refused;
        for (uint64_t r = 0; r < corpus.right.size(); ++r) {
            if (!shells_meet(corpus.left[l], corpus.right[r])) continue;
            const auto answer = expected[l * corpus.right.size() + r];
            if (answer & kRefused) refused.insert(r);
            else if (answer & kHit) hits.insert(r);
        }
        const auto name = "first match of left row " + std::to_string(l);
        const bool refused_row = hits.empty() && !refused.empty();
        for (const bool write_ids : {false, true}) {
            uint64_t counted = 0;
            const auto bag = drained(l, write_ids, &counted);
            expect(hits.empty() ? bag.empty() : one_of(bag, l, hits),
                   name + ": its pair differs from the classifier's hits");
            expect(counted == uint64_t(refused_row),
                   name + ": refused_left_rows differs from the classifier's refusals");
        }
        if (refused_row) {
            uint64_t pair[2]{};
            expect(cudaMemcpy(pair, ids, sizeof(pair), cudaMemcpyDeviceToHost) == cudaSuccess,
                   "refused id copy");
            expect(one_of(PairBag{{pair[0], pair[1]}}, l, refused),
                   name + ": its refused pair differs from the classifier's refusals");
        }
        counts[0] += !hits.empty() && !refused.empty();
        counts[1] += refused_row;
    }
    return counts;
}

// refused_capacity 1 over every left row of `corpus` against its every right
// row: each next writes at most one refused pair, and together the nexts
// write one pair, of the classifier's refusals, for exactly the left rows
// with a refused candidate and no hit (api.h, cugeo_geometry_cuda_region_pair_request).
// Returns the rows written.
uint64_t refusal_pages(const Corpus& corpus, const std::vector<uint8_t>& expected) {
    const HostRegions left(corpus.left, 4326, 81);
    const HostRegions right(corpus.right, 4326, 82);
    Handles left_handles = prepare(left);
    Handles right_handles;
    cugeo_geometry_cuda_context_retain(left_handles.context);
    right_handles.context = left_handles.context;
    upload_and_prepare(right_handles, right);
    std::map<uint64_t, std::set<uint64_t>> refusable;
    for (uint64_t l = 0; l < corpus.left.size(); ++l) {
        std::set<uint64_t> hits, refused;
        for (uint64_t r = 0; r < corpus.right.size(); ++r) {
            if (!shells_meet(corpus.left[l], corpus.right[r])) continue;
            const auto answer = expected[l * corpus.right.size() + r];
            if (answer & kRefused) refused.insert(r);
            else if (answer & kHit) hits.insert(r);
        }
        if (hits.empty() && !refused.empty()) refusable[l] = refused;
    }
    std::vector<void*> owned;
    uint64_t* const ids = device_copy(std::vector<uint64_t>{UINT64_MAX, UINT64_MAX}, owned);
    cudaStream_t stream{};
    expect(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
           "refused id stream");
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto left_info = descriptor<cugeo_geometry_cuda_index_info>(), right_info = descriptor<cugeo_geometry_cuda_index_info>();
    call(cugeo_geometry_cuda_index_get_info(left_handles.index, &left_info, &diagnostic), diagnostic,
         "left info");
    call(cugeo_geometry_cuda_index_get_info(right_handles.index, &right_info, &diagnostic), diagnostic,
         "right info");
    auto request = descriptor<cugeo_geometry_cuda_region_pair_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    request.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
    request.flags = CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH;
    request.left_count = corpus.left.size();
    request.expected_left_identity = left_info.region_identity;
    request.expected_right_identity = right_info.region_identity;
    request.refused_left_ids = ids;
    request.refused_right_ids = ids + 1;
    request.refused_ids_stream = stream;
    request.refused_capacity = 1;
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(left_handles.context, left_handles.index,
                                         right_handles.index, &request, &cursor, nullptr,
                                         &diagnostic),
         diagnostic, "refusal-page cursor create");
    std::map<uint64_t, uint64_t> written;
    uint64_t seen = 0;
    for (;;) {
        auto info = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor, &info, &diagnostic), diagnostic,
             "refusal-page cursor info");
        if (info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
        cugeo_geometry_cuda_result* page = nullptr;
        call(cugeo_geometry_cuda_region_pair_cursor_next(cursor, 64, &page, nullptr, &diagnostic), diagnostic,
             "refusal-page cursor next");
        cugeo_geometry_cuda_result_release(page);
        auto telemetry = descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &telemetry, &diagnostic), diagnostic,
             "refusal-page telemetry");
        const auto count = telemetry.refused_left_rows - seen;
        seen = telemetry.refused_left_rows;
        expect(count <= 1, "a next wrote more refused pairs than the capacity");
        if (!count) continue;
        uint64_t pair[2]{};
        expect(cudaMemcpy(pair, ids, sizeof(pair), cudaMemcpyDeviceToHost) == cudaSuccess,
               "refused id copy");
        const auto row = refusable.find(pair[0]);
        expect(row != refusable.end() && row->second.count(pair[1]) != 0 &&
                   written.emplace(pair[0], pair[1]).second,
               "a refused pair is not one of the classifier's refusals");
    }
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    cudaStreamDestroy(stream);
    for (void* data : owned) cudaFree(data);
    expect(written.size() == refusable.size(), "a refused left row was not written");
    return written.size();
}

}  // namespace

int main(int argc, char** argv) {
    const bool designed_pairs = argc > 1 && !std::strcmp(argv[1], "--designed-pairs");
    const bool first_match_sweep = argc > 1 && !std::strcmp(argv[1], "--designed-first-match");
    const bool designed_only = designed_pairs || first_match_sweep ||
                               (argc > 1 && !std::strcmp(argv[1], "--designed"));
    try {
        // The classifier's answer for every pair of each corpus, computed
        // once: it dominates the sanitizer entries' time.
        const auto expected_of = [](const Corpus& corpus) {
            return oracle(HostRegions(corpus.left, 4326, 81), HostRegions(corpus.right, 4326, 82));
        };
        const auto designed = designed_corpus();
        const auto designed_expected = expected_of(designed);
        if (!first_match_sweep) {
            const auto counts = run(designed, designed_expected, designed_pairs);
            expect(counts[0] && counts[1] && counts[2],
                   "the designed corpus lacks a pair with no event, a hit or a refusal");
        }
        // Left row 5 hits right rows 1 and 6 beside refused right row 2; left
        // row 1 refuses against right rows 0 and 3 and hits neither. The
        // sanitizer entries check these rows; the others every designed row.
        const std::vector<uint64_t> kept{0, 3};
        auto refusing = designed;
        refusing.right.clear();
        std::vector<uint8_t> refusing_expected;
        for (const auto r : kept) refusing.right.push_back(designed.right[r]);
        for (uint64_t l = 0; l < designed.left.size(); ++l)
            for (const auto r : kept)
                refusing_expected.push_back(designed_expected[l * designed.right.size() + r]);
        const auto every = !designed_only || first_match_sweep;
        expect(first_match(designed, designed_expected,
                           every ? std::vector<uint64_t>{} : std::vector<uint64_t>{5})[0] &&
                   first_match(refusing, refusing_expected,
                               every ? std::vector<uint64_t>{} : std::vector<uint64_t>{1})[1],
               "the designed corpora lack a first match beside a refusal or a refused row");
        // Left row 1 three times: three refused rows, one per next.
        auto thrice = refusing;
        thrice.left = {refusing.left[1], refusing.left[1], refusing.left[1]};
        std::vector<uint8_t> thrice_expected;
        for (int copy = 0; copy < 3; ++copy)
            for (uint64_t r = 0; r < refusing.right.size(); ++r)
                thrice_expected.push_back(refusing_expected[refusing.right.size() + r]);
        expect(refusal_pages(thrice, thrice_expected) == 3,
               "three refused rows did not take one capacity-1 page each");
        if (!designed_only) {
            std::mt19937_64 rng(892);
            Corpus random;
            random.left = random_rows(rng, 24);
            random.right = random_rows(rng, 24);
            const auto random_expected = expected_of(random);
            const auto counts = run(random, random_expected);
            expect(counts[0] && counts[1] && counts[2],
                   "the random corpus lacks a pair with no event, a hit or a refusal");
            std::cout << "random corpus: " << counts[0] << " none, " << counts[1] << " hits, "
                      << counts[2] << " refusals\n";
            const auto random_matched = first_match(random, random_expected);
            std::cout << "random corpus first match: " << random_matched[0]
                      << " matched beside a refusal, " << random_matched[1] << " refused\n";
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

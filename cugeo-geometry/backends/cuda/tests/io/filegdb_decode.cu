// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/io/filegdb_decode.h"
#include "../../src/device/filegdb_polygons.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <limits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

using namespace cugeo_geometry_cuda::filegdb;
using cugeo::geometry::cuda::test_support::Device;
namespace {
void check(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error(what);
}
void cuda(int code) { check(code == cudaSuccess, cudaGetErrorString(cudaError_t(code))); }
std::vector<uint8_t> unhex(const std::string& value) {
    if (value == "-") return {};
    check(value.size() % 2 == 0, "odd hex");
    std::vector<uint8_t> result;
    for (size_t k = 0; k < value.size(); k += 2) {
        const auto pair = value.substr(k, 2);
        check(pair.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos, "invalid hex");
        result.push_back(uint8_t(std::stoul(pair, nullptr, 16)));
    }
    return result;
}
struct Expected {
    uint8_t state = CUGEO_GEOMETRY_CUDA_NULL, dimension = 0, family = 0;
    std::vector<double> coordinates;
    std::vector<uint64_t> part_rings{0}, ring_coordinates{0};
};
struct Wkb {
    std::vector<uint8_t> bytes;
    size_t at = 0;
    template<class T> T read() {
        check(at <= bytes.size() && sizeof(T) <= bytes.size() - at, "expected WKB truncated");
        T v; std::memcpy(&v, bytes.data() + at, sizeof(T)); at += sizeof(T); return v;
    }
    void geometry(Expected& e, bool child = false) {
        check(read<uint8_t>() == 1, "expected little endian WKB");
        uint32_t type = read<uint32_t>();
        uint8_t dimension = uint8_t((type >> 31) | ((type >> 29) & 2));
        type &= 0xffff;
        if (type >= 1000) { dimension = uint8_t(type / 1000); type %= 1000; }
        check(type >= 1 && type <= 6, "expected WKB family");
        if (!child) { e.family = uint8_t(type); e.dimension = dimension; e.state = CUGEO_GEOMETRY_CUDA_EMPTY; }
        if (type >= 4) {
            const auto n = read<uint32_t>();
            for (uint32_t k = 0; k < n; ++k) geometry(e, true);
            return;
        }
        const auto ring_count = type == 3 ? read<uint32_t>() : 1;
        for (uint32_t ring = 0; ring < ring_count; ++ring) {
            const auto n = type == 1 ? 1 : read<uint32_t>();
            uint64_t added = 0;
            for (uint32_t k = 0; k < n; ++k) {
                double p[4]{read<double>(), read<double>(), 0, 0};
                if (dimension & 1) p[2] = read<double>();
                if (dimension & 2) p[3] = read<double>();
                if (type == 1 && std::isnan(p[0]) && std::isnan(p[1])) continue;
                e.coordinates.insert(e.coordinates.end(), p, p + 4); ++added;
            }
            if (added) e.ring_coordinates.push_back(e.coordinates.size() / 4);
        }
        // WKB encodes internal EMPTY members explicitly; a top-level EMPTY
        // has no members under contracts/filegdb-decoding.md.
        if (child || !e.coordinates.empty()) e.part_rings.push_back(e.ring_coordinates.size() - 1);
        if (!e.coordinates.empty()) e.state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
    }
};
template<class T> std::vector<T> download(const Device& device, size_t n) {
    std::vector<T> result(n);
    if (n) cuda(cudaMemcpy(result.data(), device.pointer, n * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
}
struct Workspace final : cugeo_geometry_cuda::segments::Workspace {
    uint64_t live = 0;
    explicit Workspace(cudaStream_t value) { stream = value; }
    void* allocate(uint64_t bytes) override {
        void* p = nullptr; cuda(cudaMallocAsync(&p, bytes ? bytes : 1, stream)); ++live; return p;
    }
    void release(void* p) override { cuda(cudaFreeAsync(p, stream)); --live; }
    void download(void* host, const void* device, uint64_t bytes) override {
        cuda(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream));
        cuda(cudaStreamSynchronize(stream));
    }
};
struct Grid {
    double origin[4]{-1000, -1000, -1000, -1000};
    double scale[4]{1000, 1000, 1000, 1000};
};
struct Result {
    Expected layout;
    RowStatus status;
    uint64_t encoded_parts = 0;
    bool exhausted = false;
};
constexpr RefineLimits production{CUGEO_GEOMETRY_CUDA_SHAPEFILE_HOLE_WORK_LIMIT, CUGEO_GEOMETRY_CUDA_SHAPEFILE_RECORD_WORK_LIMIT};
Result decode(const std::vector<uint8_t>& bytes, uint32_t family, uint32_t axes, bool present,
              cudaStream_t stream, Grid grid = {}, uint64_t index_rings = (uint64_t{1} << 31) - 1, bool batch = false,
              uint64_t batch_rows = 3, RefineLimits limits = production) {
    const uint64_t rows = batch ? batch_rows : 1;
    Device data(bytes.size()), spans(rows * sizeof(Span)), counts((rows + 1) * sizeof(Counts)),
        sources(rows * sizeof(Source)), statuses(rows * sizeof(RowStatus));
    const Span span{0, bytes.size(), uint32_t(present), 0};
    std::vector<Span> input_spans(rows, span);
    if (batch) input_spans[1].present = 0;
    if (!bytes.empty()) cuda(cudaMemcpyAsync(data.pointer, bytes.data(), bytes.size(), cudaMemcpyHostToDevice, stream));
    cuda(cudaMemcpyAsync(spans.pointer, input_spans.data(), rows * sizeof(Span), cudaMemcpyHostToDevice, stream));
    Column c{static_cast<const uint8_t*>(data.pointer), bytes.size(), static_cast<const Span*>(spans.pointer),
             rows, {-1000, -1000, -1000, -1000}, {1000, 1000, 1000, 1000}, family, axes};
    std::copy(grid.origin, grid.origin + 4, c.origin);
    std::copy(grid.scale, grid.scale + 4, c.scale);
    uint64_t scratch_bytes = 0;
    cuda(scan_scratch(rows + 1, &scratch_bytes, stream));
    Device scratch(scratch_bytes);
    cuda(scan_rows(c, static_cast<Counts*>(counts.pointer), static_cast<Source*>(sources.pointer),
                   static_cast<RowStatus*>(statuses.pointer), stream));
    cuda(cudaStreamSynchronize(stream));
    cugeo::geometry::cuda::test_support::StreamGate gate(stream);
    cuda(scan_rows(c, static_cast<Counts*>(counts.pointer), static_cast<Source*>(sources.pointer),
                   static_cast<RowStatus*>(statuses.pointer), stream));
    gate.open();
    cuda(exclusive_scan(static_cast<Counts*>(counts.pointer), rows + 1, scratch.pointer, scratch_bytes, stream));
    cuda(cudaStreamSynchronize(stream)); check(!gate.expired(), "private launchers synchronized caller stream");
    Result out;
    out.status = download<RowStatus>(statuses, 1)[0];
    if (out.status != RowStatus::ok) return out;
    out.encoded_parts = download<Source>(sources, 1)[0].parts;
    auto total = download<Counts>(counts, rows + 1)[rows];
    check(!total.overflow, "count scan overflow");
    Device coordinates(total.vertices * 32), states(rows), dimensions(rows), families(rows),
        row_parts((rows + 1) * 8), part_rings((total.parts + 1) * 8), ring_coordinates((total.rings + 1) * 8);
    Output output{static_cast<double*>(coordinates.pointer), static_cast<uint8_t*>(states.pointer),
        static_cast<uint8_t*>(dimensions.pointer), static_cast<uint8_t*>(families.pointer),
        static_cast<uint64_t*>(row_parts.pointer), static_cast<uint64_t*>(part_rings.pointer),
        static_cast<uint64_t*>(ring_coordinates.pointer)};
    cuda(emit(c, static_cast<const Counts*>(counts.pointer), static_cast<const Source*>(sources.pointer),
              static_cast<const RowStatus*>(statuses.pointer), output, stream));
    Device assembled_coordinates(total.vertices * 32), assembled_states(rows), assembled_dimensions(rows),
        assembled_families(rows), assembled_rows((rows + 1) * 8), assembled_parts((total.parts + 1) * 8),
        assembled_rings((total.rings + 1) * 8);
    if (family == 3 || family == 6) {
        Output assembled{static_cast<double*>(assembled_coordinates.pointer),
            static_cast<uint8_t*>(assembled_states.pointer), static_cast<uint8_t*>(assembled_dimensions.pointer),
            static_cast<uint8_t*>(assembled_families.pointer), static_cast<uint64_t*>(assembled_rows.pointer),
            static_cast<uint64_t*>(assembled_parts.pointer), static_cast<uint64_t*>(assembled_rings.pointer)};
        Workspace workspace(stream);
        cuda(assemble_polygons(c, static_cast<const Counts*>(counts.pointer), output, total,
                               assembled, workspace, total.parts, limits, out.exhausted, index_rings));
        check(workspace.live == 0, "polygon scratch lifetime");
        if (out.exhausted) return out;
        std::swap(coordinates.pointer, assembled_coordinates.pointer);
        std::swap(states.pointer, assembled_states.pointer);
        std::swap(dimensions.pointer, assembled_dimensions.pointer);
        std::swap(families.pointer, assembled_families.pointer);
        std::swap(row_parts.pointer, assembled_rows.pointer);
        std::swap(part_rings.pointer, assembled_parts.pointer);
        std::swap(ring_coordinates.pointer, assembled_rings.pointer);
    }
    cuda(cudaStreamSynchronize(stream));
    auto& e = out.layout;
    e.state = download<uint8_t>(states, 1)[0]; e.dimension = download<uint8_t>(dimensions, 1)[0];
    e.family = download<uint8_t>(families, 1)[0];
    const auto rp = download<uint64_t>(row_parts, rows + 1);
    const auto pr = download<uint64_t>(part_rings, total.parts + 1);
    const auto rc = download<uint64_t>(ring_coordinates, total.rings + 1);
    const auto xy = download<double>(coordinates, total.vertices * 4);
    const uint64_t first_parts = rp[1], first_rings = pr[first_parts], first_vertices = rc[first_rings];
    e.coordinates.assign(xy.begin(), xy.begin() + 4 * first_vertices);
    e.part_rings.assign(pr.begin(), pr.begin() + first_parts + 1);
    e.ring_coordinates.assign(rc.begin(), rc.begin() + first_rings + 1);
    if (batch) {
        const auto st = download<uint8_t>(states, rows), dim = download<uint8_t>(dimensions, rows),
                   fam = download<uint8_t>(families, rows);
        check(st[1] == CUGEO_GEOMETRY_CUDA_NULL && dim[1] == 0 && fam[1] == family, "batch NULL metadata");
        for (uint64_t row = 0; row <= rows; ++row) {
            const auto copies = row - (row > 1 ? 1 : 0);
            check(rp[row] == copies * first_parts, "batch row identity/NULL members");
            if (row == rows || row == 1) continue;
            check(st[row] == st[0] && dim[row] == dim[0] && fam[row] == fam[0], "batch row metadata");
            for (uint64_t i = 0; i <= first_parts; ++i)
                check(pr[copies * first_parts + i] == copies * first_rings + pr[i], "batch ring ownership");
            for (uint64_t i = 0; i <= first_rings; ++i)
                check(rc[copies * first_rings + i] == copies * first_vertices + rc[i], "batch coordinate ordering");
            for (uint64_t i = 0; i < 4 * first_vertices; ++i)
                check(std::memcmp(&xy[i], &xy[4 * copies * first_vertices + i], sizeof(double)) == 0,
                      "batch full coordinates");
        }
        check(total.rings == (rows - 1) * first_rings && total.vertices == (rows - 1) * first_vertices,
              "batch multiplicity");
    } else check(rp == std::vector<uint64_t>({0, total.parts}), "row offsets");
    return out;
}
void compare(const Expected& got, const Expected& want, const std::string& name, double tolerance = 0, const double* origin = nullptr) {
    check(got.state == want.state, name + " state");
    check(got.dimension == want.dimension, name + " dimension");
    check(got.family == want.family, name + " family");
    check(got.part_rings == want.part_rings, name + " members/ring ownership");
    check(got.ring_coordinates == want.ring_coordinates, name + " sequence offsets");
    check(got.coordinates.size() == want.coordinates.size(), name + " vertex count");
    for (size_t k = 0; k < got.coordinates.size(); ++k) {
        const double a = got.coordinates[k], b = want.coordinates[k];
        const bool equal = tolerance == 0 ? std::memcmp(&a, &b, sizeof(double)) == 0
                                          : a == b || std::abs(a - b) <= tolerance *
                                              std::max({std::abs(a), std::abs(b),
                                                        origin ? std::abs(origin[k % 4]) : 0.0,
                                                        std::numeric_limits<double>::min()});
        check((std::isnan(a) && std::isnan(b)) || equal, name + " coordinate " + std::to_string(k));
    }
}
void controls(cudaStream_t stream) {
    struct Case { const char* bytes; RowStatus code; uint32_t family = 1, axes = 3; };
    const Case cases[] = {
        {"01", RowStatus::truncated}, {"01800000", RowStatus::overlong},
        {"018080808080808080800200", RowStatus::varint_overflow},
        {"010001", RowStatus::point_empty}, {"7f", RowStatus::type},
        {"09010101", RowStatus::axes, 1, 0},
        {"36", RowStatus::unsupported_type},
        {"0180", RowStatus::truncated}, {"01010100", RowStatus::trailing},
        {"080100000000c080808080808080800400", RowStatus::varint_overflow, 4},
        {"080200000000bfffffffffffffffff01000100", RowStatus::coordinate_overflow, 4},
        {"030200", RowStatus::counts, 5},
        {"038080808010", RowStatus::varint_overflow, 5},
        {"0302020000000003", RowStatus::counts, 5},
        {"0302020000000001", RowStatus::cardinality, 5},
        {"0302010000000000", RowStatus::truncated, 5},
        {"05030100000000", RowStatus::cardinality, 6},
        {"050400", RowStatus::counts, 6},
        {"0504020000000005", RowStatus::counts, 6},
        {"050401000000000000000000000001", RowStatus::closure, 6},
        {"0504010000000000000000000000", RowStatus::truncated, 6},
        {"33040100000000000000000000000001", RowStatus::trailing, 6},
        {"1f", RowStatus::unsupported_type, 6},
        {"8580808002", RowStatus::unsupported_type, 6},
        {"8180808001", RowStatus::unsupported_encoding},
        {"3500", RowStatus::unsupported_type, 4},
        {"05040200000000000000000000000000", RowStatus::cardinality, 6},
        {"05040200000000040000000000000000", RowStatus::cardinality, 6},
        {"05080300000000040000000000000000000000000000000000", RowStatus::cardinality, 6},
        {"1c01000000000000", RowStatus::truncated, 4},
        {"1c02000000000000000001", RowStatus::truncated, 4},
        {"1c02000000000000000080", RowStatus::truncated, 4},

    };
    uint64_t failures = 0, tested = 0;
    const auto verify = [&](const Result& result, RowStatus want, const std::string& name) {
        ++tested;
        if (result.status != want) {
            ++failures;
            std::cerr << "control " << name << " got " << uint32_t(result.status)
                      << " want " << uint32_t(want) << '\n';
        }
    };
    for (const auto& c : cases)
        verify(decode(unhex(c.bytes), c.family, c.axes, true, stream), c.code, c.bytes);
    Grid tiny;
    tiny.origin[0] = 0;
    tiny.scale[0] = 0x1p-1074;
    verify(decode(unhex("010301"), 1, 0, true, stream, tiny), RowStatus::nonfinite, "Point nonfinite XY");
    verify(decode(unhex("0801000000000200"), 4, 0, true, stream, tiny), RowStatus::nonfinite, "MultiPoint nonfinite XY");
    const auto missing = decode(unhex("1c02000000000000000042"), 4, 2, true, stream);
    verify(missing, RowStatus::ok, "multi-ordinate absent M marker");
    if (missing.status == RowStatus::ok) {
        check(missing.layout.dimension == 0 && missing.layout.family == 4 &&
              missing.layout.coordinates == std::vector<double>{-1000,-1000,0,0,-1000,-1000,0,0},
              "absent M marker axis/coordinate contract");
    }
    check(!failures, "control failures " + std::to_string(failures));
    std::cout << "PASS controls " << tested << '\n';
}
void varint(std::vector<uint8_t>& b, uint64_t v) {
    for (; v >= 128; v >>= 7) b.push_back(uint8_t(v | 128));
    b.push_back(uint8_t(v));
}
void delta(std::vector<uint8_t>& b, int64_t v) {
    uint64_t m = v < 0 ? uint64_t(-v) : uint64_t(v);
    uint8_t first = uint8_t((m & 63) | (v < 0 ? 64 : 0));
    m >>= 6;
    b.push_back(uint8_t(first | (m ? 128 : 0)));
    for (; m; m >>= 7) b.push_back(uint8_t((m & 127) | (m > 127 ? 128 : 0)));
}
// The refinement work bound, injected small. One polygon row of three nested
// squares, each probed ring's first vertex strictly inside its candidates
// (one probe of four edges). With one ring per index chunk each chunk's index
// is one leaf, whose box test costs one (contracts/filegdb-decoding.md). The
// innermost ring costs 5 + 5 + 1 = 11 across three chunks and at most 5 in any
// one, the middle ring 5 + 1 + 1 = 7 and the outer ring 3: 21 for the row.
std::vector<uint8_t> nested_squares() {
    std::vector<uint8_t> blob;
    const int64_t corners[] = {0, 10, 20};
    varint(blob, 5); varint(blob, 15); varint(blob, 3);
    for (int k = 0; k < 4; ++k) varint(blob, 0);
    varint(blob, 5); varint(blob, 5);
    int64_t x = 0, y = 0;
    for (const auto lo : corners) {
        const int64_t hi = 100 - lo, ring[5][2] = {{lo, lo}, {lo, hi}, {hi, hi}, {hi, lo}, {lo, lo}};
        for (const auto& p : ring) { delta(blob, p[0] - x); delta(blob, p[1] - y); x = p[0]; y = p[1]; }
    }
    return blob;
}
void refinement_budget(cudaStream_t stream) {
    const auto blob = nested_squares();
    Grid grid;
    for (unsigned axis = 0; axis < 4; ++axis) { grid.origin[axis] = 0; grid.scale[axis] = 1; }
    const auto want = decode(blob, 3, 0, true, stream, grid);
    check(want.status == RowStatus::ok && !want.exhausted && want.layout.family == 6 &&
          want.layout.part_rings == std::vector<uint64_t>({0, 2, 3}), "nested squares under the production bound");
    const uint64_t unbounded = UINT64_MAX;
    const auto run = [&](RefineLimits limits) { return decode(blob, 3, 0, true, stream, grid, 1, false, 3, limits); };
    for (const auto limits : {RefineLimits{11, unbounded}, RefineLimits{unbounded, 21}}) {
        const auto got = run(limits);
        check(!got.exhausted, "refinement within its bound across index chunks");
        compare(got.layout, want.layout, "refinement at its bound");
    }
    check(run({10, unbounded}).exhausted, "ring bound applies across index chunks");
    check(run({unbounded, 20}).exhausted, "row bound applies across index chunks");
    check(run({4, unbounded}).exhausted && decode(blob, 3, 0, true, stream, grid, 3, false, 3, {4, unbounded}).exhausted,
          "ring bound within one index chunk");
    std::cout << "PASS refinement work bound across index chunks\n";
}
// One polygon row of `squares` disjoint 2x2 squares and `slivers` lattice
// triangles of area 1/2 whose boxes all hold every square and pairwise do not
// nest. A square's index candidates are exactly the slivers, all rejected by
// area before any probe; a sliver has no candidate. With one ring per index
// chunk every ring tests one leaf box per ring of the row and probes nothing,
// so each ring's work is squares + slivers and the row's is its square.
std::vector<uint8_t> sliver_row(int64_t squares, int64_t slivers) {
    const int64_t reach = 3 * squares + slivers + 4, shift = slivers;
    std::vector<std::vector<std::array<int64_t, 2>>> rings;
    for (int64_t i = 0; i < squares; ++i) {
        const int64_t x = shift + 3 * i, y = slivers;
        rings.push_back({{x, y}, {x, y + 2}, {x + 2, y + 2}, {x + 2, y}, {x, y}});
    }
    for (int64_t j = 0; j < slivers; ++j) {
        const int64_t x = shift - j, y = j;
        rings.push_back({{x, y}, {x + reach, y + reach - 1}, {x + reach + 1, y + reach}, {x, y}});
    }
    uint64_t points = 0;
    for (const auto& ring : rings) points += ring.size();
    std::vector<uint8_t> blob;
    varint(blob, 5); varint(blob, points); varint(blob, rings.size());
    for (int k = 0; k < 4; ++k) varint(blob, 0);
    for (size_t k = 0; k + 1 < rings.size(); ++k) varint(blob, rings[k].size());
    int64_t x = 0, y = 0;
    for (const auto& ring : rings)
        for (const auto& p : ring) { delta(blob, p[0] - x); delta(blob, p[1] - y); x = p[0]; y = p[1]; }
    return blob;
}
// Index candidates rejected before any probe are charged and bounded: the
// work of a hostile row grows with its candidates and is refused at the
// injected bound at every size.
void candidate_budget(cudaStream_t stream) {
    Grid grid;
    for (unsigned axis = 0; axis < 4; ++axis) { grid.origin[axis] = 0; grid.scale[axis] = 1; }
    const uint64_t unbounded = UINT64_MAX;
    const auto run = [&](const std::vector<uint8_t>& blob, RefineLimits limits) {
        const auto got = decode(blob, 3, 0, true, stream, grid, 1, false, 3, limits);
        check(got.status == RowStatus::ok, "sliver row status");
        return got.exhausted;
    };
    const auto one = sliver_row(1, 3);
    check(!run(one, production) && !run(one, {4, unbounded}), "one square and three slivers within ring bound 4");
    check(run(one, {3, unbounded}), "candidates rejected by area meet the ring bound");
    for (const int64_t n : {2, 16, 256}) {
        const auto blob = sliver_row(n, n);
        const auto name = " at " + std::to_string(n) + " squares and slivers";
        const uint64_t rings = uint64_t(2 * n);
        check(!run(blob, {rings, unbounded}) && run(blob, {rings - 1, unbounded}),
              "hostile row ring bound" + name);
        check(!run(blob, {unbounded, rings * rings}) && run(blob, {unbounded, rings * rings - 1}),
              "hostile row row bound" + name);
    }
    std::cout << "PASS refinement work bound on candidates without probes\n";
}
// One polygon row of `squares` disjoint 2x2 squares in a line and `pairs`
// pairs of crossed 2-wide strips. The strips of a pair share a box centre and
// their joint box holds every square, while no strip's box holds another
// ring's box; so every index node above both strips of a pair passes a
// square's box test, and a square's traversal tests at least one node per
// pair without finding a candidate.
std::vector<uint8_t> crossed_row(int64_t squares, int64_t pairs) {
    const int64_t reach = 8 * (squares + pairs) + 20;
    std::vector<std::vector<std::array<int64_t, 2>>> rings;
    for (int64_t j = 0; j < squares; ++j) {
        const int64_t x = 3 * j;
        rings.push_back({{x, 0}, {x, 2}, {x + 2, 2}, {x + 2, 0}, {x, 0}});
    }
    for (int64_t i = 0; i < pairs; ++i) {
        const int64_t c = 3 * squares + 4 + 2 * i;
        rings.push_back({{c - reach, c - 1}, {c - reach, c + 1}, {c + reach, c + 1}, {c + reach, c - 1}, {c - reach, c - 1}});
        rings.push_back({{c - 1, c - reach}, {c - 1, c + reach}, {c + 1, c + reach}, {c + 1, c - reach}, {c - 1, c - reach}});
    }
    uint64_t points = 0;
    for (const auto& ring : rings) points += ring.size();
    std::vector<uint8_t> blob;
    varint(blob, 5); varint(blob, points); varint(blob, rings.size());
    for (int k = 0; k < 4; ++k) varint(blob, 0);
    for (size_t k = 0; k + 1 < rings.size(); ++k) varint(blob, rings[k].size());
    int64_t x = 0, y = 0;
    for (const auto& ring : rings)
        for (const auto& p : ring) { delta(blob, p[0] - x); delta(blob, p[1] - y); x = p[0]; y = p[1]; }
    return blob;
}
// Exhaustion at the public decode (CUGEO_GEOMETRY_CUDA_TEST_FILEGDB_RING_WORK_LIMIT). The
// nested squares fail with CUGEO_GEOMETRY_CUDA_CAPACITY under a ring bound of 1 and decode
// under the production bound and under the largest count. Index node tests
// are charged: with 256 strip pairs, a square's traversal costs more than 128,
// while in a row of as many disjoint squares a square tests at most the two
// children of each node on its leaf's path, at most 65 boxes for 32-bit
// Morton codes. Spellings that are not a count below 2^64 are unsupported.
void public_capacity(cudaStream_t stream) {
    auto options = cugeo::geometry::cuda::test_support::options();
    cugeo_geometry_cuda_context* context = nullptr;
    auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &context, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS, "context");
    CUcontext cu{}; int32_t ordinal = 0;
    check(cugeo_geometry_cuda_context_cuda_identity(context, &cu, &ordinal, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS, "context identity");
    const auto nested = nested_squares();
    const auto run = [&](const std::vector<uint8_t>& blob, const char* ring_limit) {
        if (ring_limit) setenv("CUGEO_GEOMETRY_CUDA_TEST_FILEGDB_RING_WORK_LIMIT", ring_limit, 1);
        else unsetenv("CUGEO_GEOMETRY_CUDA_TEST_FILEGDB_RING_WORK_LIMIT");
        const uint64_t offset = 0, length = blob.size();
        Device data(blob.size()), offsets(8), lengths(8);
        cuda(cudaMemcpy(data.pointer, blob.data(), blob.size(), cudaMemcpyHostToDevice));
        cuda(cudaMemcpy(offsets.pointer, &offset, 8, cudaMemcpyHostToDevice));
        cuda(cudaMemcpy(lengths.pointer, &length, 8, cudaMemcpyHostToDevice));
        auto in = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_filegdb_desc>();
        in.kind = CUGEO_GEOMETRY_CUDA_REGION; in.geometry_type = 3; in.allowed_axes = CUGEO_GEOMETRY_CUDA_XY;
        in.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID; in.rows = 1;
        in.data = static_cast<const uint8_t*>(data.pointer); in.data_bytes = blob.size();
        in.offsets = static_cast<const uint64_t*>(offsets.pointer);
        in.lengths = static_cast<const uint64_t*>(lengths.pointer); in.span_bytes = 8;
        for (int a = 0; a < 4; ++a) { in.origin[a] = 0; in.scale[a] = 1; }
        in.identity.hi = in.identity.assurance_hi = 7; in.identity.lo = in.identity.assurance_lo = 9;
        in.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
        in.cuda_context = cu; in.device_ordinal = ordinal; in.producer_stream = stream;
        cugeo_geometry_cuda_geometry* geometry = nullptr;
        auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
        const auto status = cugeo_geometry_cuda_geometry_decode_filegdb_device(context, &in, &geometry, &stats, &d);
        check(status != CUGEO_GEOMETRY_CUDA_SUCCESS || geometry, "decoded geometry");
        cugeo_geometry_cuda_geometry_release(geometry);
        return status;
    };
    const int64_t pairs = 256;
    const auto crossed = run(crossed_row(pairs, pairs), "128"),
               lined = run(crossed_row(3 * pairs, 0), "128");
    const auto over = run(nested, "1"), within = run(nested, nullptr),
               largest = run(nested, "18446744073709551615");
    std::vector<std::pair<const char*, cugeo_geometry_cuda_status>> malformed;
    for (const char* spelling : {"1x", "-1", "", "18446744073709551616"})
        malformed.emplace_back(spelling, run(nested, spelling));
    unsetenv("CUGEO_GEOMETRY_CUDA_TEST_FILEGDB_RING_WORK_LIMIT");
    cugeo_geometry_cuda_context_release(context);
    check(crossed == CUGEO_GEOMETRY_CUDA_CAPACITY, "index node tests meet the ring bound: status " + std::to_string(crossed));
    check(lined == CUGEO_GEOMETRY_CUDA_SUCCESS, "disjoint squares within the ring bound: status " + std::to_string(lined));
    check(over == CUGEO_GEOMETRY_CUDA_CAPACITY, "ring bound at the public decode: status " + std::to_string(over));
    check(within == CUGEO_GEOMETRY_CUDA_SUCCESS, "production bound at the public decode: status " + std::to_string(within));
    check(largest == CUGEO_GEOMETRY_CUDA_SUCCESS, "largest ring bound at the public decode: status " + std::to_string(largest));
    for (const auto& [spelling, status] : malformed)
        check(status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
              std::string("malformed ring bound \"") + spelling + "\": status " + std::to_string(status));
    std::cout << "PASS refinement work bound at the public decode\n";
}
}
int main(int argc, char** argv) {
    cudaStream_t stream{};
    try {
        check(argc == 2, "expected independent case-list argument");
        std::ifstream input(argv[1]); check(bool(input), "missing independent cases");
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        size_t cases = 0;
        bool saw_polygon = false, repeated_rows = false;
        std::string line;
        while (std::getline(input, line)) {
            std::istringstream row(line);
            std::string name, raw, wkb; uint32_t family, axes, present;
            check(bool(row >> name >> family >> axes >> present >> raw >> wkb), "malformed case list");
            Grid grid;
            double tolerance = 0;
            if (row >> grid.origin[0]) {
                for (unsigned axis = 1; axis < 4; ++axis) check(bool(row >> grid.origin[axis]), "origin grid");
                for (double& scale : grid.scale) check(bool(row >> scale), "scale grid");
                check(bool(row >> tolerance), "comparison tolerance");
            }
            const auto got = decode(unhex(raw), family, axes, present != 0, stream, grid);
            check(got.status == RowStatus::ok, name + " row status " + std::to_string(uint32_t(got.status)));
            Expected want; want.family = uint8_t(family);
            if (wkb != "-") {
                Wkb reference{unhex(wkb)}; reference.geometry(want);
                check(reference.at == reference.bytes.size(), name + " expected WKB trailing");
            }
            if (want.state == CUGEO_GEOMETRY_CUDA_EMPTY && want.part_rings.size() > 1) {
                check(got.encoded_parts == 0, name + " whole EMPTY has encoded members");
                check(want.coordinates.empty() && want.ring_coordinates == std::vector<uint64_t>{0},
                      name + " whole EMPTY wrapper contents");
                std::cout << "observed " << name << " EMPTY wrapper members " << want.part_rings.size() - 1
                          << "; encoded members 0, contract members 0\n";
                want.part_rings = {0};
            }
            compare(got.layout, want, name, tolerance, grid.origin);
            if (family == 3 || family == 6) {
                saw_polygon = true;
                const auto chunked = decode(unhex(raw), family, axes, present != 0, stream, grid, 2);
                check(chunked.status == RowStatus::ok, name + " chunked status");
                compare(chunked.layout, want, name + " chunked", tolerance, grid.origin);
                const auto batched = decode(unhex(raw), family, axes, present != 0, stream, grid, 2, true);
                check(batched.status == RowStatus::ok, name + " batch status");
                compare(batched.layout, want, name + " batch", tolerance, grid.origin);
                if (!repeated_rows && want.state == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
                    const auto repeated = decode(unhex(raw), family, axes, present != 0, stream, grid, 2, true, 35);
                    check(repeated.status == RowStatus::ok, name + " repeated row status");
                    compare(repeated.layout, want, name + " repeated rows", tolerance, grid.origin);
                    repeated_rows = true;
                    std::cout << "PASS independently graded duplicate polygon rows and NULL across index chunks\n";
                }
            }
            ++cases;
        }
        check(cases != 0, "empty independent selection");
        check(!saw_polygon || repeated_rows, "missing independent repeated polygon input");
        if (saw_polygon) { refinement_budget(stream); candidate_budget(stream); public_capacity(stream); }
        controls(stream);
        cuda(cudaStreamDestroy(stream)); stream = nullptr;
        std::cout << "PASS independent full geometry " << cases << '\n';
        return 0;
    } catch (const std::exception& e) {
        if (stream) { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); }
        std::cerr << "FAIL " << e.what() << '\n'; return 1;
    }
}

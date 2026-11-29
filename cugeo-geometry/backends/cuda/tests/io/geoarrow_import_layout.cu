// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/io/geoarrow_import.h"
#include "../../src/io/geoarrow_schema.hpp"
#include "../sdk/region_members_fixture.hpp"
#include "geoarrow_fixture.hpp"
#include <array>
#include <cstdio>
#include <iostream>
#include <random>

using namespace geoarrow_fixture;
namespace {
struct Device {
    void* p = nullptr;
    explicit Device(uint64_t bytes) { if (bytes) cuda(cudaMalloc(&p, bytes)); if (p) cuda(cudaMemset(p, 0xcd, bytes)); }
    ~Device() { if (p) cudaFree(p); }
    template<class T> T* as() const { return static_cast<T*>(p); }
};
template<class T> std::vector<T> read(const Device& d, uint64_t count) {
    std::vector<T> out(count);
    if (count) cuda(cudaMemcpy(out.data(), d.p, count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}
struct Run { Normalized out; uint64_t error = 0; };

Run run(const Column& col) {
    auto recognized = cugeo_geometry_cuda::geoarrow::recognize(*col.schema, col.device_array.array);
    const auto& c = recognized.column;
    const uint64_t rows = c.rows;
    Run r; uint64_t launches = 0;
    col.wait(nullptr); // the kernels below run on the default stream
    Device error(8); cuda(cudaMemset(error.p, 0, 8));
    if (c.family == 1) {
        Device coords(rows * 32), states(rows), dims(rows);
        cuda(cudaError_t(cugeo_geometry_cuda_cpp_geoarrow_points(&c, coords.as<double>(), states.as<uint8_t>(), dims.as<uint8_t>(),
                                                   error.as<uint64_t>(), nullptr, &launches)));
        r.error = read<uint64_t>(error, 1)[0];
        if (r.error) return r;
        r.out.coordinates = read<double>(coords, rows * 4);
        r.out.states = read<uint8_t>(states, rows); r.out.dimensions = read<uint8_t>(dims, rows);
        r.out.row_parts.clear(); r.out.part_rings.clear(); r.out.ring_coordinates.clear();
        return r;
    }
    Device counts((rows + 1) * sizeof(cugeo_geometry_cuda_cpp_geoarrow_counts)), sources(rows * 8);
    cuda(cudaError_t(cugeo_geometry_cuda_cpp_geoarrow_scan_rows(&c, counts.as<cugeo_geometry_cuda_cpp_geoarrow_counts>(), sources.as<uint64_t>(),
                                                  error.as<uint64_t>(), nullptr, &launches)));
    uint64_t scratch_bytes = 0;
    cuda(cudaError_t(cugeo_geometry_cuda_cpp_geoarrow_scan_scratch(rows + 1, &scratch_bytes, nullptr)));
    Device scratch(scratch_bytes);
    cuda(cudaError_t(cugeo_geometry_cuda_cpp_geoarrow_exclusive_scan(counts.as<cugeo_geometry_cuda_cpp_geoarrow_counts>(), rows + 1, scratch.p,
                                                       scratch_bytes, nullptr, &launches)));
    r.error = read<uint64_t>(error, 1)[0];
    if (r.error) return r;
    const auto totals = read<cugeo_geometry_cuda_cpp_geoarrow_counts>(counts, rows + 1)[rows];
    Device coords(totals.vertices * 32), states(rows), dims(rows), families(rows);
    Device row_parts((rows + 1) * 8), part_rings((totals.parts + 1) * 8), ring_coordinates((totals.rings + 1) * 8);
    cuda(cudaError_t(cugeo_geometry_cuda_cpp_geoarrow_emit_regions(
        &c, counts.as<cugeo_geometry_cuda_cpp_geoarrow_counts>(), sources.as<uint64_t>(), coords.as<double>(), states.as<uint8_t>(),
        dims.as<uint8_t>(), families.as<uint8_t>(), row_parts.as<uint64_t>(), part_rings.as<uint64_t>(),
        ring_coordinates.as<uint64_t>(), c.family == 4 ? totals.parts : totals.vertices, nullptr,
        error.as<uint64_t>(), nullptr, &launches)));
    r.error = read<uint64_t>(error, 1)[0];
    if (r.error) return r;
    r.out.coordinates = read<double>(coords, totals.vertices * 4);
    r.out.states = read<uint8_t>(states, rows); r.out.dimensions = read<uint8_t>(dims, rows);
    r.out.families = read<uint8_t>(families, rows);
    r.out.row_parts = read<uint64_t>(row_parts, rows + 1);
    r.out.part_rings = read<uint64_t>(part_rings, totals.parts + 1);
    r.out.ring_coordinates = read<uint64_t>(ring_coordinates, totals.rings + 1);
    return r;
}

bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * 8) == 0);
}

// Real rows of each family: NULL (with and without content), EMPTY forms and
// nonempty rows, including holes and empty members.
std::vector<Row> rows_of(uint32_t family) {
    switch (family) {
    case 1: { auto null_with_content = point(9, 9); null_with_content.valid = false;
        return {point(1, 2), null_row(), empty_point(), point(-3.5, 4), null_with_content, point(0, 0)}; }
    case 2: { auto n = seq_row(line({{0, 0}, {1, 1}})); n.valid = false;
        return {seq_row(line({{0, 0}, {1, 1}, {2, 0}})), seq_row({}), null_row(), seq_row(line({{5, 5}, {6, 7}})), n,
                Row{true, {}}}; }
    case 3: { auto n = seqs_row({square(0, 0, 1)}); n.valid = false;
        return {seqs_row({square(0, 0, 4), square(1, 1, 1)}), seqs_row({}), null_row(), seqs_row({square(10, 10, 2)}), n}; }
    case 4: { auto n = seq_row(line({{7, 7}})); n.valid = false;
        return {seq_row(line({{0, 0}, {1, 1}, {2, 0}})), seq_row({}), null_row(), seq_row(line({{5, 5}})), n,
                seq_row({empty_member(), xy(1, 1), empty_member(), xy(2, 0), empty_member()}),
                seq_row({empty_member()})}; }
    case 5: { auto n = seqs_row({line({{0, 0}, {1, 1}})}); n.valid = false;
        return {seqs_row({line({{0, 0}, {1, 1}}), {}, line({{2, 2}, {3, 3}, {4, 2}})}), seqs_row({}), null_row(),
                seqs_row({{}, line({{5, 5}, {6, 7}})}), n, seqs_row({{}})}; }
    default: { auto n = polys_row({{square(0, 0, 1)}}); n.valid = false;
        return {polys_row({{square(0, 0, 4), square(1, 1, 1)}, {}, {square(10, 10, 2)}}), polys_row({}), null_row(),
                polys_row({{}, {square(20, 20, 1)}}), n, polys_row({{}})}; }
    }
}
// A valid-bit row whose content fails validation if the slice ever reads it.
Row poison(uint32_t family) {
    switch (family) {
    case 1: return point(kNaN, 3);
    case 2: return seq_row(line({{1, 1}}));
    case 3: return seqs_row({line({{0, 0}, {1, 0}, {1, 1}, {0, 2}})});
    case 4: return seq_row(line({{kNaN, 1}}));
    case 5: return seqs_row({line({{1, 1}})});
    default: return polys_row({{line({{0, 0}, {1, 0}, {1, 1}, {0, 2}})}});
    }
}

std::string describe(const Options& o) {
    char text[160];
    std::snprintf(text, sizeof(text), "family=%u dim=%u %s widths=%u/%u/%u pad=%llu child_pad=%llu", o.family,
                  o.dimension, o.interleaved ? "interleaved" : "separated", o.widths[0], o.widths[1], o.widths[2],
                  static_cast<unsigned long long>(o.pad), static_cast<unsigned long long>(o.child_pad));
    return text;
}

uint64_t matrix() {
    uint64_t cases = 0;
    const uint32_t widths[][3] = {{4, 4, 4}, {8, 8, 8}, {4, 8, 4}, {8, 4, 8}};
    for (uint32_t family = 1; family <= 6; ++family)
    for (uint32_t dimension = CUGEO_GEOMETRY_CUDA_XY; dimension <= CUGEO_GEOMETRY_CUDA_XYZM; ++dimension)
    for (bool interleaved : {false, true})
    for (const auto& w : widths)
    for (uint64_t pad : {0u, 2u})
    for (uint64_t child_pad : {0u, 3u}) {
        if (family == 1 && (w[0] != 4)) continue; // no offsets
        Options o; o.family = family; o.dimension = dimension; o.interleaved = interleaved;
        o.widths[0] = w[0]; o.widths[1] = w[1]; o.widths[2] = w[2]; o.pad = pad; o.child_pad = child_pad;
        const auto real = rows_of(family);
        std::vector<Row> all(pad, poison(family));
        all.insert(all.end(), real.begin(), real.end());
        all.insert(all.end(), pad, poison(family));
        auto col = build(all, o);
        const auto result = run(*col);
        expect(!result.error, "unexpected import failure: " + describe(o));
        auto expected = reference(real, family, dimension);
        if (family == 1) { expected.families.clear(); expected.row_parts.clear(); expected.part_rings.clear(); expected.ring_coordinates.clear(); }
        const auto& got = result.out;
        expect(got.states == expected.states, "states: " + describe(o));
        expect(got.dimensions == expected.dimensions, "dimensions: " + describe(o));
        expect(got.families == expected.families, "families: " + describe(o));
        expect(got.row_parts == expected.row_parts, "row_parts: " + describe(o));
        expect(got.part_rings == expected.part_rings, "part_rings: " + describe(o));
        expect(got.ring_coordinates == expected.ring_coordinates, "ring_coordinates: " + describe(o));
        expect(same_bits(got.coordinates, expected.coordinates), "coordinates: " + describe(o));
        ++cases;
    }
    return cases;
}

void expect_error(const std::vector<Row>& rows, Options o, uint64_t row, unsigned code, const char* what) {
    auto col = build(rows, o);
    const auto result = run(*col);
    const auto packed = ~result.error;
    expect(result.error && (packed >> 8) == row && (packed & 0xff) == code,
           std::string("expected data failure: ") + what);
}

void data_errors() {
    Options o;
    o.family = 1;
    {
        const std::vector<std::array<double, 2>> xy = {{1, 1}, {kNaN, 1}, {1, kNaN}, {1, INFINITY}, {-INFINITY, 2}};
        std::vector<Row> rows;
        for (const auto& p : xy) rows.push_back(point(p[0], p[1]));
        auto col = build(rows, o);
        const auto result = run(*col);
        expect(!result.error && result.out.states == std::vector<uint8_t>(xy.size(), CUGEO_GEOMETRY_CUDA_NONEMPTY),
               "non-finite Points are NONEMPTY");
        std::vector<double> want;
        for (const auto& p : xy) want.insert(want.end(), {p[0], p[1], 0.0, 0.0});
        expect(same_bits(result.out.coordinates, want), "non-finite Points keep their bits");
    }
    o.dimension = CUGEO_GEOMETRY_CUDA_XYZ;
    expect_error({Row{true, {{{Coord{kNaN, kNaN, 3, 0}}}}}}, o, 0, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_EMPTY_POINT, "ambiguous empty Point");
    o = Options{}; o.family = 2;
    expect_error({seq_row(line({{0, 0}, {1, 1}})), seq_row(line({{1, 1}}))}, o, 1, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_SHORT, "one-vertex LineString");
    expect_error({seq_row(line({{0, 0}, {kNaN, 1}}))}, o, 0, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_COORDINATE, "NaN LineString vertex");
    o.family = 3;
    expect_error({seqs_row({square(0, 0, 1)}), seqs_row({line({{0, 0}, {1, 0}, {1, 1}, {0, 1}})})}, o, 1,
                 CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_RING, "unclosed ring");
    expect_error({seqs_row({line({{0, 0}, {1, 0}, {0, 0}})})}, o, 0, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_SHORT, "three-vertex ring");
    expect_error({seqs_row({square(0, 0, 1), {}})}, o, 0, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_SHORT, "empty Polygon ring");
    o.family = 5;
    expect_error({seqs_row({line({{0, 0}, {1, 1}}), line({{3, 3}})})}, o, 0, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_SHORT, "one-vertex member");
    o.family = 6;
    auto bad = square(0, 0, 1); bad[4][0] = 0.5;
    expect_error({polys_row({{square(0, 0, 1)}}), polys_row({{square(5, 5, 1)}, {bad}})}, o, 1,
                 CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_RING, "unclosed MultiPolygon ring");
    bad = square(0, 0, 1); bad[1][1] = INFINITY;
    expect_error({polys_row({{bad}})}, o, 0, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_COORDINATE, "nonfinite MultiPolygon vertex");
    o.family = 4;
    expect_error({seq_row(line({{0, 0}})), seq_row({xy(1, 1), Coord{kNaN, 2, kNaN, kNaN}})}, o, 1,
                 CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_COORDINATE, "MultiPoint member with NaN X");
    expect_error({seq_row({empty_member(), xy(1, 1), Coord{1, kNaN, kNaN, kNaN}})}, o, 0,
                 CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_COORDINATE, "MultiPoint member with NaN Y");
    expect_error({seq_row({empty_member(), xy(1, INFINITY)})}, o, 0, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_COORDINATE,
                 "infinite MultiPoint member after an EMPTY one");
    o.dimension = CUGEO_GEOMETRY_CUDA_XYZ;
    expect_error({seq_row(line({{0, 0}})), seq_row({xy(1, 1), Coord{kNaN, kNaN, 3, kNaN}})}, o, 1,
                 CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_EMPTY_POINT, "MultiPoint member with NaN XY and a Z");
    o.dimension = CUGEO_GEOMETRY_CUDA_XYM;
    expect_error({seq_row({empty_member(), Coord{kNaN, kNaN, kNaN, 4}})}, o, 0, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_EMPTY_POINT,
                 "MultiPoint member with NaN XY and an M");

    // Offsets that leave their child or decrease, including under a NULL row.
    for (uint32_t width : {4u, 8u}) {
        Options l; l.family = 2; l.widths[0] = width;
        auto patch = [&](const std::vector<Row>& rows, uint64_t index, int64_t value, uint64_t row, const char* what) {
            auto col = build(rows, l);
            col->wait_host();
            auto* offsets = const_cast<void*>(col->device_array.array.buffers[1]);
            if (width == 8) cuda(cudaMemcpy(static_cast<int64_t*>(offsets) + index, &value, 8, cudaMemcpyHostToDevice));
            else { const auto narrow = int32_t(value); cuda(cudaMemcpy(static_cast<int32_t*>(offsets) + index, &narrow, 4, cudaMemcpyHostToDevice)); }
            const auto result = run(*col); const auto packed = ~result.error;
            expect(result.error && (packed >> 8) == row && (packed & 0xff) == CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_OFFSET, what);
        };
        const std::vector<Row> rows{seq_row(line({{0, 0}, {1, 1}})), null_row(), seq_row(line({{2, 2}, {3, 3}}))};
        patch(rows, 3, 100, 2, "offset beyond the coordinate child");
        patch(rows, 1, -1, 0, "negative offset");
        patch(rows, 2, 1, 1, "decreasing offset under a NULL row");
    }
    // Nested offsets: a ring offset beyond the coordinates.
    {
        Options p; p.family = 3; p.widths[1] = 8;
        auto col = build({seqs_row({square(0, 0, 1)}), seqs_row({square(2, 2, 1)})}, p);
        const auto& list = *col->device_array.array.children[0];
        const int64_t value = 1000;
        col->wait_host();
        cuda(cudaMemcpy(const_cast<int64_t*>(static_cast<const int64_t*>(list.buffers[1])) + 2, &value, 8, cudaMemcpyHostToDevice));
        const auto result = run(*col); const auto packed = ~result.error;
        expect(result.error && (packed >> 8) == 1 && (packed & 0xff) == CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_OFFSET, "nested offset beyond coordinates");
    }
    // A ring offset under a NULL row decreases: Arrow keeps every level's
    // offsets monotone, NULL rows included.
    for (uint32_t family : {3u, 6u}) {
        Options p; p.family = family; p.widths[1] = 8; p.widths[2] = 8;
        auto shape = [&](double x) { return family == 3 ? seqs_row({square(x, x, 1)}) : polys_row({{square(x, x, 1)}}); };
        auto hidden = shape(2); hidden.valid = false;
        auto col = build({shape(0), hidden, shape(4)}, p);
        const auto* rings = col->device_array.array.children[0];
        if (family == 6) rings = rings->children[0];
        const int64_t value = 0;
        col->wait_host();
        cuda(cudaMemcpy(const_cast<int64_t*>(static_cast<const int64_t*>(rings->buffers[1])) + 2, &value, 8, cudaMemcpyHostToDevice));
        const auto result = run(*col); const auto packed = ~result.error;
        expect(result.error && (packed >> 8) == 1 && (packed & 0xff) == CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_OFFSET,
               "decreasing ring offset under a NULL row");
    }
}

Coord lifted(double x, double y) { return {x, y, x + 100.5, y - 200.25}; }
Row geoarrow_row(const region_members::Row& r) {
    if (r.state == CUGEO_GEOMETRY_CUDA_NULL) return null_row();
    Row out{true, {}};
    if (r.family == 4) {
        Seq points;
        for (const auto& m : r.members) points.push_back(m.empty() ? empty_member() : lifted(m[0][0].x, m[0][0].y));
        out.v = {{points}};
    } else if (r.family == 5) {
        Poly lines;
        for (const auto& m : r.members) {
            lines.emplace_back();
            if (!m.empty()) for (const auto& v : m[0]) lines.back().push_back(lifted(v.x, v.y));
        }
        out.v = {lines};
    } else {
        for (const auto& m : r.members) {
            out.v.emplace_back();
            for (const auto& sequence : m) {
                out.v.back().emplace_back();
                for (const auto& v : sequence) out.v.back().back().push_back(lifted(v.x, v.y));
            }
        }
    }
    return out;
}
void expect_postgis(const Normalized& got, const std::vector<region_members::Row>& rows, uint32_t dimension,
                    const std::string& what) {
    const bool z = dimension == CUGEO_GEOMETRY_CUDA_XYZ || dimension == CUGEO_GEOMETRY_CUDA_XYZM, m = dimension == CUGEO_GEOMETRY_CUDA_XYM || dimension == CUGEO_GEOMETRY_CUDA_XYZM;
    expect(got.states.size() == rows.size(), what + ": rows");
    for (size_t r = 0; r < rows.size(); ++r) {
        const auto& want = rows[r];
        const auto at = what + ": row " + std::to_string(r);
        expect(got.states[r] == want.state, at + " state");
        const uint64_t first = got.row_parts[r], last = got.row_parts[r + 1];
        expect(last - first == want.members.size(), at + " holds the PostGIS member count");
        for (size_t k = 0; k < want.members.size(); ++k) {
            const auto& member = want.members[k];
            const uint64_t part = first + k;
            expect(got.part_rings[part + 1] - got.part_rings[part] == member.size(),
                   at + " member " + std::to_string(k) + (member.empty() ? " is a ringless part" : " sequences"));
            for (size_t j = 0; j < member.size(); ++j) {
                const uint64_t ring = got.part_rings[part] + j;
                expect(got.ring_coordinates[ring + 1] - got.ring_coordinates[ring] == member[j].size(),
                       at + " member " + std::to_string(k) + " sequence length");
                for (size_t i = 0; i < member[j].size(); ++i) {
                    const double x = member[j][i].x, y = member[j][i].y;
                    const Coord c = lifted(x, y);
                    const double want_slots[4] = {x, y, z ? c[2] : 0.0, m ? c[3] : 0.0};
                    expect(std::memcmp(&got.coordinates[4 * (got.ring_coordinates[ring] + i)], want_slots, 32) == 0,
                           at + " member " + std::to_string(k) + " coordinate");
                }
            }
        }
    }
}
uint64_t empty_members_oracle() {
    const auto cases = region_members::read(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                                            "/tests/geometry/fixtures/empty-members-oracle.tsv", 1);
    const uint32_t widths[][3] = {{4, 4, 4}, {8, 8, 8}, {8, 4, 8}};
    uint64_t checked = 0;
    for (uint32_t family = 4; family <= 6; ++family) {
        std::vector<region_members::Row> postgis{region_members::Row{}};
        uint64_t empty_members = 0;
        for (const auto& [name, row] : cases) {
            if (row.family != family) continue;
            postgis.push_back(row);
            for (const auto& member : row.members) empty_members += member.empty();
            if (postgis.size() == 3) postgis.push_back(region_members::Row{});
        }
        postgis.push_back(region_members::Row{});
        expect(postgis.size() >= 8 && empty_members >= 5, "the fixture lists the EMPTY-member cases of family " +
                                                              std::to_string(family));
        std::vector<Row> rows;
        for (const auto& r : postgis) rows.push_back(geoarrow_row(r));
        for (uint32_t dimension = CUGEO_GEOMETRY_CUDA_XY; dimension <= CUGEO_GEOMETRY_CUDA_XYZM; ++dimension)
        for (bool interleaved : {false, true})
        for (const auto& w : widths)
        for (uint64_t pad : {0u, 2u}) {
            Options o; o.family = family; o.dimension = dimension; o.interleaved = interleaved;
            o.widths[0] = w[0]; o.widths[1] = w[1]; o.widths[2] = w[2]; o.pad = pad; o.child_pad = pad ? 3 : 0;
            std::vector<Row> all(pad, poison(family));
            all.insert(all.end(), rows.begin(), rows.end());
            all.insert(all.end(), pad, poison(family));
            auto col = build(all, o);
            const auto result = run(*col);
            const auto what = "EMPTY members " + describe(o);
            expect(!result.error, "unexpected import failure: " + what);
            expect_postgis(result.out, postgis, dimension, what);
            const auto expected = reference(rows, family, dimension);
            expect(result.out.row_parts == expected.row_parts && result.out.part_rings == expected.part_rings &&
                   result.out.ring_coordinates == expected.ring_coordinates && result.out.states == expected.states &&
                   result.out.families == expected.families && result.out.dimensions == expected.dimensions &&
                   same_bits(result.out.coordinates, expected.coordinates), what + ": reference layout");
            ++checked;
        }
    }
    return checked;
}

// Columns of several thousand Multi rows with EMPTY members at random places,
// so every pass spans many blocks and rows of no part, of only ringless parts
// and NULL rows fall at block edges.
uint64_t randomized() {
    std::mt19937_64 random(859);
    uint64_t checked = 0;
    for (uint32_t family = 4; family <= 6; ++family) {
        std::vector<Row> rows;
        for (int i = 0; i < 5000; ++i) {
            const auto roll = random() % 20;
            if (roll == 0) { rows.push_back(null_row()); continue; }
            const double x = double(random() % 100000) / 7.0, y = -double(random() % 100000) / 3.0;
            const uint64_t members = random() % 5;
            const auto empty = [&] { return random() % 3 == 0; };
            if (family == 4) {
                Seq points;
                for (uint64_t k = 0; k < members; ++k) points.push_back(empty() ? empty_member() : xy(x + double(k), y));
                rows.push_back(seq_row(points));
            } else if (family == 5) {
                Poly lines;
                for (uint64_t k = 0; k < members; ++k) {
                    lines.emplace_back();
                    if (!empty())
                        for (uint64_t j = 0, n = 2 + random() % 30; j < n; ++j) lines.back().push_back(xy(x + double(j), y + double(k)));
                }
                rows.push_back(seqs_row(lines));
            } else {
                std::vector<Poly> polys;
                for (uint64_t k = 0; k < members; ++k) {
                    polys.emplace_back();
                    if (!empty()) polys.back() = {square(x + 10.0 * double(k), y, 3), square(x + 10.0 * double(k) + 1, y + 1, 0.5)};
                }
                rows.push_back(polys_row(polys));
            }
        }
        for (uint32_t dimension : {uint32_t(CUGEO_GEOMETRY_CUDA_XY), uint32_t(CUGEO_GEOMETRY_CUDA_XYZM)})
        for (bool interleaved : {false, true}) {
            Options o; o.family = family; o.dimension = dimension; o.interleaved = interleaved;
            o.widths[0] = o.widths[1] = o.widths[2] = interleaved ? 8 : 4;
            auto col = build(rows, o);
            const auto result = run(*col);
            const auto what = "randomized EMPTY members " + describe(o);
            expect(!result.error, "unexpected import failure: " + what);
            const auto expected = reference(rows, family, dimension);
            expect(result.out.row_parts == expected.row_parts && result.out.part_rings == expected.part_rings &&
                   result.out.ring_coordinates == expected.ring_coordinates && result.out.states == expected.states &&
                   same_bits(result.out.coordinates, expected.coordinates), what + ": reference layout");
            ++checked;
        }
    }
    return checked;
}

void recognition_rejections() {
    auto rejected = [](const Column& col, cugeo_geometry_cuda_status status, const char* what) {
        try { cugeo_geometry_cuda::geoarrow::recognize(*col.schema, col.device_array.array); }
        catch (const cugeo_geometry_cuda::geoarrow::Reject& reject) {
            expect(reject.status == status, std::string("rejection status: ") + what + ": " + reject.message); return;
        }
        throw std::runtime_error(std::string("expected recognition rejection: ") + what);
    };
    Options o; o.family = 3;
    const std::vector<Row> rows{seqs_row({square(0, 0, 1)})};
    { auto col = build(rows, o); col->schema->format = "+vl"; rejected(*col, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "list view"); }
    { auto col = build(rows, o); col->schema->format = "+s"; rejected(*col, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "wrong storage"); }
    { auto col = build(rows, o); col->set_metadata(col->schema, {}); rejected(*col, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "no extension"); }
    { auto col = build(rows, o); col->set_metadata(col->schema, {{"ARROW:extension:name", "geoarrow.box"}});
      rejected(*col, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "geoarrow.box"); }
    { auto col = build(rows, o); col->set_metadata(col->schema, {{"ARROW:extension:name", "geoarrow.polygon"}, {"ARROW:extension:name", "geoarrow.polygon"}});
      rejected(*col, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "duplicate extension name"); }
    for (const char* json : {"{", "{\"edges\":}", "[]", "{\"crs\":\"a\",}", "{\"edges\":\"planar\"} x", "{\"crs\":\"\\q\"}"}) {
        auto col = build(rows, o);
        col->set_metadata(col->schema, {{"ARROW:extension:name", "geoarrow.polygon"}, {"ARROW:extension:metadata", json}});
        rejected(*col, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, json);
    }
    for (const char* json : {"{\"edges\":\"spherical\"}", "{\"other\":1}"}) {
        auto col = build(rows, o);
        col->set_metadata(col->schema, {{"ARROW:extension:name", "geoarrow.polygon"}, {"ARROW:extension:metadata", json}});
        rejected(*col, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, json);
    }
    { auto col = build(rows, o);
      col->set_metadata(col->schema, {{"ARROW:extension:name", "geoarrow.polygon"},
          {"ARROW:extension:metadata", " {\"crs\": {\"type\": \"GeographicCRS\", \"id\": [4326, -1.5e3, true, null]}, \"crs_type\": \"projjson\", \"edges\": \"planar\"} "}});
      cugeo_geometry_cuda::geoarrow::recognize(*col->schema, col->device_array.array); }
    { auto col = build(rows, o);
      col->set_metadata(col->schema, {{"ARROW:extension:name", "geoarrow.polygon"}, {"ARROW:extension:metadata", ""}});
      cugeo_geometry_cuda::geoarrow::recognize(*col->schema, col->device_array.array); }
    // Nested nulls, dictionaries and wrong child types.
    { auto col = build(rows, o); col->device_array.array.children[0]->null_count = 1;
      col->device_array.array.children[0]->buffers[0] = col->device_array.array.buffers[0];
      rejected(*col, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "nested nulls"); }
    { auto col = build(rows, o); ArrowSchema dictionary{}; col->schema->dictionary = &dictionary;
      rejected(*col, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "dictionary"); }
    { auto col = build(rows, o); col->schema->children[0]->children[0]->children[1]->format = "f";
      rejected(*col, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "float32 ordinate"); }
    { auto col = build(rows, o); col->schema->children[0]->children[0]->children[1]->name = "q";
      rejected(*col, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "coordinate names"); }
    { Options i = o; i.interleaved = true; i.dimension = CUGEO_GEOMETRY_CUDA_XYZ; auto col = build(rows, i);
      col->schema->children[0]->children[0]->children[0]->name = "abc";
      rejected(*col, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "ambiguous 3-wide interleaved"); }
    { auto col = build(rows, o); col->device_array.array.children[0]->children[0]->children[0]->length = 1;
      rejected(*col, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "short coordinate struct children"); }
    { Options w; w.family = 1; auto col = build({point(1, 1)}, w);
      col->set_metadata(col->schema, {{"ARROW:extension:name", "geoarrow.wkb"}});
      rejected(*col, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "geoarrow.wkb on struct storage"); }
}
} // namespace

int main() {
    try {
        cuda(cudaSetDevice(0));
        const auto cases = matrix();
        const auto members = empty_members_oracle();
        const auto random_cases = randomized();
        data_errors();
        recognition_rejections();
        std::cout << "GeoArrow import layout: " << cases << " layout cases, " << members
                  << " PostGIS EMPTY-member cases, " << random_cases
                  << " randomized cases, data errors and rejections PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Private FlatGeobuf decode kernels vs a host reference of the normalized
// layout, byte for byte: every family x dimension x header (typed and
// Unknown), NULL/EMPTY rows, skewed (unaligned) features, a reordered subset
// of features (an index search result), MultiPolygon parts with holes,
// per-row data errors, non-finite Points, layout parity with the WKB decoder
// on the same geometries (each family, and a Point+region mix), MultiPolygon
// parts[] slots sharing a Polygon table at the decode budget, and a
// byte-mutation
// fuzz that must only ever produce typed statuses. Run under compute-sanitizer with --small.
#include "../../src/geometry/region_layout.h"
#include "../../src/io/flatgeobuf_decode.h"
#include "../../src/io/wkb_decode.h"
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "flatgeobuf_fixture.hpp"
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <random>

using namespace fgb_fixture;
namespace {
struct Device {
    void* p = nullptr;
    explicit Device(uint64_t bytes) { if (bytes) cuda(cudaMalloc(&p, bytes)); if (p) cuda(cudaMemset(p, 0xcd, bytes)); }
    Device(const void* host, uint64_t bytes) : Device(bytes) { if (bytes) cuda(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice)); }
    Device(const Device&) = delete;
    ~Device() { if (p) cudaFree(p); }
    template<class T> T* as() const { return static_cast<T*>(p); }
};
template<class T> std::vector<T> read(const Device& d, uint64_t count, uint64_t byte_offset = 0) {
    std::vector<T> out(count);
    if (count) cuda(cudaMemcpy(out.data(), static_cast<const uint8_t*>(d.p) + byte_offset, count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

struct Run {
    Normalized out;
    std::vector<uint32_t> status;
    uint64_t error = 0; // packed complement
    uint32_t family_mask = 0, axes_mask = 0;
    bool region = false;
    uint64_t failing_row() const { return (~error) >> 8; }
    unsigned failing_code() const { return unsigned((~error) & 0xff); }
};

// The provider's pipeline: scan, exclusive scan, then the layout's emit.
Run run(const Buffer& buffer, unsigned header_type, unsigned dimension, unsigned kind,
        const std::vector<uint64_t>* selection = nullptr) {
    const auto& offsets = selection ? *selection : buffer.offsets;
    const uint64_t rows = offsets.size();
    Device data(buffer.data.data(), buffer.data.size()), device_offsets(offsets.data(), rows * 8);
    const cugeo_geometry_cuda_cpp_fgb_column column{data.as<uint8_t>(), buffer.data.size(), device_offsets.as<uint64_t>(), rows,
                                      header_type, dimension, kind, 0};
    Run r; uint64_t launches = 0;
    const uint64_t counts_bytes = (rows + 1) * sizeof(cugeo_geometry_cuda_cpp_fgb_counts);
    Device counts(counts_bytes + sizeof(cugeo_geometry_cuda_cpp_fgb_evidence)), status(rows * 4);
    auto* evidence = reinterpret_cast<cugeo_geometry_cuda_cpp_fgb_evidence*>(counts.as<uint8_t>() + counts_bytes);
    cuda(cudaMemset(evidence, 0, sizeof(cugeo_geometry_cuda_cpp_fgb_evidence)));
    cuda(cudaError_t(cugeo_geometry_cuda_cpp_fgb_scan_rows(&column, counts.as<cugeo_geometry_cuda_cpp_fgb_counts>(), status.as<uint32_t>(), evidence,
                                             nullptr, &launches)));
    uint64_t scratch_bytes = 0;
    cuda(cudaError_t(cugeo_geometry_cuda_cpp_fgb_scan_scratch(rows + 1, &scratch_bytes, nullptr)));
    Device scratch(scratch_bytes);
    cuda(cudaError_t(cugeo_geometry_cuda_cpp_fgb_exclusive_scan(counts.as<cugeo_geometry_cuda_cpp_fgb_counts>(), rows + 1, scratch.p, scratch_bytes,
                                                  nullptr, &launches)));
    cuda(cudaDeviceSynchronize());
    const auto ev = read<cugeo_geometry_cuda_cpp_fgb_evidence>(counts, 1, counts_bytes)[0];
    r.error = ev.error; r.family_mask = ev.family_mask; r.axes_mask = ev.axes_mask;
    r.status = read<uint32_t>(status, rows);
    if (r.error) return r;
    bool points = header_type == 1;
    if (!header_type) points = kind == CUGEO_GEOMETRY_CUDA_POINT || (kind == CUGEO_GEOMETRY_CUDA_ANY && !(r.family_mask & ~1u));
    if (points) {
        Device coords(rows * 32), states(rows), dims(rows);
        cuda(cudaError_t(cugeo_geometry_cuda_cpp_fgb_emit_points(&column, coords.as<double>(), states.as<uint8_t>(), dims.as<uint8_t>(),
                                                   nullptr, &launches)));
        cuda(cudaDeviceSynchronize());
        r.out.coordinates = read<double>(coords, rows * 4);
        r.out.states = read<uint8_t>(states, rows); r.out.dimensions = read<uint8_t>(dims, rows);
        r.out.row_parts.clear(); r.out.part_rings.clear(); r.out.ring_coordinates.clear();
        return r;
    }
    r.region = true;
    const auto totals = read<cugeo_geometry_cuda_cpp_fgb_counts>(counts, 1, rows * sizeof(cugeo_geometry_cuda_cpp_fgb_counts))[0];
    Device coords(totals.vertices * 32), states(rows), dims(rows), families(rows);
    Device row_parts((rows + 1) * 8), part_rings((totals.parts + 1) * 8), ring_coordinates((totals.rings + 1) * 8);
    Device sources(totals.rings * sizeof(cugeo_geometry_cuda_cpp_fgb_source));
    cuda(cudaError_t(cugeo_geometry_cuda_cpp_fgb_emit_regions(
        &column, counts.as<cugeo_geometry_cuda_cpp_fgb_counts>(), coords.as<double>(), states.as<uint8_t>(), dims.as<uint8_t>(),
        families.as<uint8_t>(), row_parts.as<uint64_t>(), part_rings.as<uint64_t>(), totals.parts,
        ring_coordinates.as<uint64_t>(), totals.rings, totals.vertices, sources.as<cugeo_geometry_cuda_cpp_fgb_source>(),
        status.as<uint32_t>(), evidence,
        cugeo_geometry_cuda::geometry::null_family(r.family_mask, uint8_t(header_type ? header_type : 3u)), nullptr, &launches)));
    cuda(cudaDeviceSynchronize());
    r.error = read<cugeo_geometry_cuda_cpp_fgb_evidence>(counts, 1, counts_bytes)[0].error;
    r.status = read<uint32_t>(status, rows);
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
template<class T> std::string show(const std::vector<T>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(uint64_t(v[i]));
    return s + "]";
}
void compare(const Normalized& got, const Normalized& want, const std::string& what) {
    expect(got.states == want.states, what + ": states " + show(got.states) + " want " + show(want.states));
    expect(got.dimensions == want.dimensions, what + ": dimensions");
    expect(got.families == want.families, what + ": families " + show(got.families) + " want " + show(want.families));
    expect(got.row_parts == want.row_parts, what + ": row_parts " + show(got.row_parts) + " want " + show(want.row_parts));
    expect(got.part_rings == want.part_rings, what + ": part_rings " + show(got.part_rings) + " want " + show(want.part_rings));
    expect(got.ring_coordinates == want.ring_coordinates,
           what + ": ring_coordinates " + show(got.ring_coordinates) + " want " + show(want.ring_coordinates));
    expect(same_bits(got.coordinates, want.coordinates), what + ": coordinates");
}

std::vector<Feature> family_rows(unsigned family, unsigned dimension, bool typed) {
    const int t = typed ? int(family) : -1;
    std::vector<Feature> rows;
    auto add = [&](Geom g) { Feature f; f.g = std::move(g); f.g.type = t; rows.push_back(std::move(f)); };
    Feature null_row; null_row.geometry = false;
    Geom empty; empty.type = t;
    switch (family) {
    case 1:
        add(point(1, 2, dimension)); rows.push_back(null_row); add(empty); add(point(-3.5, 7.25, dimension));
        { Geom nan_point; nan_point.xy = {NAN, NAN};
          if (dimension & 1) nan_point.z = {NAN};
          if (dimension & 2) nan_point.m = {NAN};
          add(nan_point); }
        break;
    case 2:
        add(line(0, 0, 2, dimension)); rows.push_back(null_row); add(empty); add(line(5, 5, 7, dimension));
        { Geom g = line(1, 1, 3, dimension); g.ends = {3}; add(g); }
        break;
    case 3:
        add(polygon(0, 0, 10, 0, dimension)); add(polygon(1, 0, 10, 0, dimension)); rows.push_back(null_row);
        add(empty); add(polygon(20, 20, 10, 2, dimension)); add(polygon(40, 0, 12, 3, dimension));
        break;
    case 4:
        { Coords c; c.add(1, 1); c.add(2, 3); c.add(4, 5); Geom g; apply(g, c, dimension); add(g); }
        rows.push_back(null_row); add(empty); add(point(9, 9, dimension));
        break;
    case 5:
        { Coords c; for (int i = 0; i < 9; ++i) c.add(i, i * i); Geom g; apply(g, c, dimension); g.ends = {2, 2, 5, 9}; add(g); }
        add(line(3, 3, 4, dimension)); rows.push_back(null_row); add(empty);
        { Coords c; for (int i = 0; i < 4; ++i) c.add(-i, i); Geom g; apply(g, c, dimension); g.ends = {0, 4}; add(g); }
        break;
    default: {
        // Parts with holes: one-ring-per-part offsets
        // (part_offsets = arange(parts+1)) misdecode them.
        Geom a; a.parts = {polygon(0, 0, 10, 2, dimension, 3), polygon(20, 0, 10, 1, dimension)}; add(a);
        rows.push_back(null_row); add(empty);
        Geom b; b.parts = {polygon(0, 30, 5, 0, dimension)}; add(b);
        Geom c; Geom hollow; hollow.type = 3;
        c.parts = {polygon(50, 50, 8, 0, dimension), hollow, polygon(70, 50, 9, 3, dimension)}; add(c);
        Geom d; d.parts = {hollow}; add(d); // only an empty part: EMPTY
        break;
    }
    }
    return rows;
}

Buffer build(const std::vector<Feature>& features, unsigned skew_seed) {
    Buffer b;
    for (size_t i = 0; i < features.size(); ++i) b.add(features[i], unsigned((i * 3 + skew_seed) % 8));
    return b;
}

unsigned matrix() {
    unsigned cases = 0;
    for (unsigned family = 1; family <= 6; ++family)
        for (unsigned dimension = 0; dimension < 4; ++dimension)
            for (int typed = 0; typed < 2; ++typed)
                for (unsigned header : {family, 0u}) {
                    if (header == 0 && !typed) continue; // Unknown headers need typed features
                    const auto features = family_rows(family, dimension, typed);
                    const auto buffer = build(features, family + dimension);
                    const std::string what = "family " + std::to_string(family) + " dim " + std::to_string(dimension) +
                                             " header " + std::to_string(header) + (typed ? " typed" : "");
                    for (unsigned kind : {unsigned(CUGEO_GEOMETRY_CUDA_ANY), family == 1 ? unsigned(CUGEO_GEOMETRY_CUDA_POINT) : unsigned(CUGEO_GEOMETRY_CUDA_REGION)}) {
                        const auto r = run(buffer, header, dimension, kind);
                        expect(!r.error, what + ": unexpected failure code " + std::to_string(r.failing_code()) + " at row " +
                                             std::to_string(r.failing_row()));
                        expect(r.family_mask == (1u << (family - 1)), what + ": family mask");
                        const auto want = family == 1 ? points(features, dimension) : regions(features, header, dimension);
                        compare(r.out, want, what);
                        for (size_t i = 0; i < features.size(); ++i)
                            expect(r.status[i] == (features[i].geometry ? CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED : CUGEO_GEOMETRY_CUDA_FGB_ROW_NULL), what + ": status");
                        ++cases;
                    }
                    // The other kind rejects every present row as not requested.
                    const auto other = run(buffer, header, dimension, family == 1 ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT);
                    expect(other.error && other.failing_code() == CUGEO_GEOMETRY_CUDA_FGB_ROW_FAMILY_NOT_REQUESTED, what + ": other kind");
                }
    return cases;
}

// The regression, pinned literally: two parts, three and two rings.
void multipolygon_holes() {
    Feature f; f.g.parts = {polygon(0, 0, 10, 2, 0), polygon(20, 0, 10, 1, 0)};
    const auto r = run(build({f}, 1), 6, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_REGION);
    expect(!r.error, "hole regression decodes");
    expect(r.out.row_parts == std::vector<uint64_t>({0, 2}), "hole regression: two parts");
    expect(r.out.part_rings == std::vector<uint64_t>({0, 3, 5}), "hole regression: 3 + 2 rings, not one per part");
    expect(r.out.ring_coordinates == std::vector<uint64_t>({0, 5, 10, 15, 20, 25}), "hole regression: ring vertices");
}

// A reordered subset of the features (what an index search passes).
void selection() {
    std::vector<Feature> features;
    for (int i = 0; i < 40; ++i) { Feature f; f.g = polygon(i * 3, i, 2, unsigned(i % 3), CUGEO_GEOMETRY_CUDA_XYZ); features.push_back(f); }
    const auto buffer = build(features, 5);
    std::vector<uint64_t> pick; std::vector<Feature> want;
    for (int i : {37, 2, 2, 11, 0, 39, 20}) { pick.push_back(buffer.offsets[size_t(i)]); want.push_back(features[size_t(i)]); }
    const auto r = run(buffer, 3, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_REGION, &pick);
    expect(!r.error, "selection decodes");
    compare(r.out, regions(want, 3, CUGEO_GEOMETRY_CUDA_XYZ), "selection");
    const std::vector<uint64_t> none;
    const auto empty = run(buffer, 3, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_ANY, &none);
    expect(!empty.error && empty.out.row_parts == std::vector<uint64_t>({0}), "empty selection");
}

// One corrupted row among valid ones: its status and the first failure.
struct Case {
    const char* name;
    unsigned header, dimension, kind, want;
    Feature feature;
    void (*mutate)(Buffer&, size_t row);
};
void mutate_none(Buffer&, size_t) {}
template<class T> void poke(Buffer& b, uint64_t at, T value) { std::memcpy(b.data.data() + at, &value, sizeof(T)); }

void data_errors() {
    auto typed = [](Geom g, int type) { g.type = type; Feature f; f.g = std::move(g); return f; };
    auto plain = [](Geom g) { Feature f; f.g = std::move(g); return f; };
    Geom open_ring = polygon(0, 0, 10, 0, 0); open_ring.xy[open_ring.xy.size() - 1] = 3;
    Geom short_ring; { Coords c; c.add(0, 0); c.add(1, 0); c.add(0, 0); short_ring.xy = c.xy; }
    Geom bad_ends = polygon(0, 0, 10, 1, 0); std::swap(bad_ends.ends[0], bad_ends.ends[1]);
    Geom long_ends = polygon(0, 0, 10, 1, 0); long_ends.ends.back() += 1;
    Geom short_ends = polygon(0, 0, 10, 1, 0); short_ends.ends.pop_back();
    Geom odd_xy = line(0, 0, 3, 0); odd_xy.xy.pop_back();
    Geom nan_line = line(0, 0, 3, 0); nan_line.xy[3] = NAN;
    Geom inf_point = point(INFINITY, 1, 0);
    Geom half_nan_point = point(NAN, NAN, CUGEO_GEOMETRY_CUDA_XYZ); half_nan_point.z = {1.0};
    Geom with_z = line(0, 0, 3, CUGEO_GEOMETRY_CUDA_XYZ);
    Geom with_t = line(0, 0, 3, 0); with_t.t = {1, 2, 3};
    Geom z_short = line(0, 0, 3, CUGEO_GEOMETRY_CUDA_XYZ); z_short.z.pop_back();
    Geom nested; { Geom inner = polygon(0, 0, 4, 0, 0); inner.parts = {polygon(0, 0, 4, 0, 0)}; nested.parts = {inner}; }
    Geom point_part; point_part.parts = {point(1, 1, 0, 1)};
    Geom line_with_parts = line(0, 0, 3, 0); line_with_parts.parts = {line(0, 0, 2, 0)};
    Geom mp_with_xy = polygon(0, 0, 4, 0, 0); mp_with_xy.parts = {polygon(0, 0, 4, 0, 0)};
    Geom one_point_line = line(0, 0, 1, 0);
    Geom multi_point_ends = line(0, 0, 3, 0); multi_point_ends.ends = {3};
    Geom two_coordinate_point = line(0, 0, 2, 0);
    Geom line_ends = line(0, 0, 4, 0); line_ends.ends = {2, 4};
    Geom mls_single = line(0, 0, 4, 0); mls_single.ends = {1, 4};

    const std::vector<Case> cases = {
        {"open ring", 3, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_RING_NOT_CLOSED, plain(open_ring), mutate_none},
        {"short ring", 3, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_TOO_FEW_POINTS, plain(short_ring), mutate_none},
        {"decreasing ends", 3, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS, plain(bad_ends), mutate_none},
        {"ends past count", 3, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS, plain(long_ends), mutate_none},
        {"ends short of count", 3, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS, plain(short_ends), mutate_none},
        {"odd xy", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_ORDINATES, plain(odd_xy), mutate_none},
        {"nan vertex", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_NONFINITE, plain(nan_line), mutate_none},
        {"infinite point among regions", 0, 0, CUGEO_GEOMETRY_CUDA_ANY, CUGEO_GEOMETRY_CUDA_FGB_ROW_NONFINITE, typed(inf_point, 1), mutate_none},
        {"partly nan point", 1, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_FGB_ROW_NONFINITE, plain(half_nan_point), mutate_none},
        {"z without header z", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_ORDINATES, plain(with_z), mutate_none},
        {"missing z", 2, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_ORDINATES, plain(line(0, 0, 3, 0)), mutate_none},
        {"short z", 2, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_ORDINATES, plain(z_short), mutate_none},
        {"t ordinate", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_ORDINATE, plain(with_t), mutate_none},
        {"nested parts", 6, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_PARTS, plain(nested), mutate_none},
        {"point part", 6, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_PARTS, plain(point_part), mutate_none},
        {"parts outside multipolygon", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_PARTS, plain(line_with_parts), mutate_none},
        {"multipolygon with xy", 6, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_PARTS, plain(mp_with_xy), mutate_none},
        {"one point line", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_TOO_FEW_POINTS, plain(one_point_line), mutate_none},
        {"line ends", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS, plain(line_ends), mutate_none},
        {"multilinestring one point member", 5, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_TOO_FEW_POINTS, plain(mls_single), mutate_none},
        {"multipoint ends", 4, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS, plain(multi_point_ends), mutate_none},
        {"two coordinate point", 1, 0, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_FGB_ROW_ORDINATES, plain(two_coordinate_point), mutate_none},
        {"type disagrees with header", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_GEOMETRY_TYPE, typed(line(0, 0, 3, 0), 3), mutate_none},
        {"untyped under unknown", 0, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_GEOMETRY_TYPE, plain(line(0, 0, 3, 0)), mutate_none},
        {"geometry collection", 0, 0, CUGEO_GEOMETRY_CUDA_ANY, CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_TYPE, typed(line(0, 0, 3, 0), 7), mutate_none},
        {"curve", 0, 0, CUGEO_GEOMETRY_CUDA_ANY, CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_TYPE, typed(line(0, 0, 3, 0), 8), mutate_none},
        {"point under region", 0, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_FAMILY_NOT_REQUESTED, typed(point(0, 0, 0), 1), mutate_none},
        {"size prefix past end", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_FEATURE_BOUNDS, plain(line(0, 0, 3, 0)),
         [](Buffer& b, size_t row) { poke<uint32_t>(b, b.offsets[row], 0x7fffffffu); }},
        {"offset past end", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_FEATURE_BOUNDS, plain(line(0, 0, 3, 0)),
         [](Buffer& b, size_t row) { b.offsets[row] = b.data.size() - 2; }},
        {"tiny feature", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER, plain(line(0, 0, 3, 0)),
         [](Buffer& b, size_t row) { poke<uint32_t>(b, b.offsets[row], 2u); }},
        {"root past end", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER, plain(line(0, 0, 3, 0)),
         [](Buffer& b, size_t row) { poke<uint32_t>(b, b.offsets[row] + 4, 0xfffffff0u); }},
        {"vtable outside", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER, plain(line(0, 0, 3, 0)),
         [](Buffer& b, size_t row) { poke<int32_t>(b, b.offsets[row] + b.written[row].root, int32_t(-100000)); }},
        {"negative vtable", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER, plain(line(0, 0, 3, 0)),
         [](Buffer& b, size_t row) { poke<int32_t>(b, b.offsets[row] + b.written[row].root, int32_t(100000)); }},
        {"odd vtable size", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER, plain(line(0, 0, 3, 0)),
         [](Buffer& b, size_t row) {
             const uint64_t table = b.offsets[row] + b.written[row].root;
             int32_t soffset; std::memcpy(&soffset, b.data.data() + table, 4);
             poke<uint16_t>(b, table - uint64_t(soffset), 5);
         }},
        {"field beyond table", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER, plain(line(0, 0, 3, 0)),
         [](Buffer& b, size_t row) {
             const uint64_t table = b.offsets[row] + b.written[row].geometry;
             int32_t soffset; std::memcpy(&soffset, b.data.data() + table, 4);
             poke<uint16_t>(b, table - uint64_t(soffset) + 4 + 2 * 1, 0x7ff0); // xy field offset
         }},
        {"xy length huge", 2, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER, plain(line(0, 0, 3, 0)),
         [](Buffer& b, size_t row) { poke<uint32_t>(b, b.offsets[row] + b.written[row].xy_length, 0x7fffffffu); }},
        {"ends length huge", 3, 0, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER, plain(polygon(0, 0, 10, 1, 0)),
         [](Buffer& b, size_t row) { poke<uint32_t>(b, b.offsets[row] + b.written[row].ends_length, 0x40000000u); }},
    };
    for (const auto& c : cases) {
        std::vector<Feature> features;
        const unsigned family = c.header ? c.header : 2;
        for (int i = 0; i < 5; ++i) {
            Feature ok;
            ok.g = family == 1 ? point(i, i, c.dimension) : family == 2 || family == 5 ? line(i, i, 3, c.dimension)
                 : family == 4 ? point(i, i, c.dimension) : polygon(i * 20, 0, 10, 0, c.dimension);
            if (family == 6) { Geom mp; mp.parts = {ok.g}; ok.g = mp; }
            if (!c.header) ok.g.type = 2;
            features.push_back(ok);
        }
        features.insert(features.begin() + 3, c.feature);
        auto buffer = build(features, 3);
        c.mutate(buffer, 3);
        const auto r = run(buffer, c.header, c.dimension, c.kind);
        expect(r.error != 0, std::string(c.name) + ": decode must fail");
        expect(r.failing_row() == 3 && r.failing_code() == c.want,
               std::string(c.name) + ": failing row " + std::to_string(r.failing_row()) + " code " +
               std::to_string(r.failing_code()) + ", want row 3 code " + std::to_string(c.want));
        for (size_t i = 0; i < features.size(); ++i)
            if (i != 3) expect(r.status[i] == CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED,
                               std::string(c.name) + ": healthy rows stay decoded");
        expect(r.status[3] == c.want, std::string(c.name) + ": row status");
    }
}

// ---- FlatGeobuf vs WKB parity ----------------------------------------------
// The same features encoded as ISO WKB (features without a geometry as NULL
// rows) must decode through the WKB bridge (CUGEO_GEOMETRY_CUDA_ANY) into the identical
// normalized layout, family mask and axes mask: MultiPoint one part per
// member, MultiLineString one part per nonempty member, MultiPolygon parts
// with their holes, Z/M, EMPTY and NULL rows. The WKB decoder keeps an EMPTY
// MultiLineString or MultiPolygon member as a ringless part, which the
// FlatGeobuf decoder omits, so the parity drops those parts from the WKB
// layout (without_ringless).
// `n` without its ringless parts (a Point layout has no part); ringless_parts
// counts what it drops.
uint64_t ringless_parts = 0;
Normalized without_ringless(const Normalized& n) {
    if (n.row_parts.empty()) return n;
    Normalized out = n;
    out.row_parts.assign(1, 0); out.part_rings.assign(1, 0);
    for (size_t row = 0; row + 1 < n.row_parts.size(); ++row) {
        for (uint64_t p = n.row_parts[row]; p < n.row_parts[row + 1]; ++p) {
            if (n.part_rings[p] == n.part_rings[p + 1]) { ++ringless_parts; continue; }
            out.part_rings.push_back(n.part_rings[p + 1]);
        }
        out.row_parts.push_back(out.part_rings.size() - 1);
    }
    return out;
}

// Mirrors providers/cuda_cpp.cpp geometry_decode_wkb (CUGEO_GEOMETRY_CUDA_ANY, no PROJECT_XY).
// Family 0 encodes each feature as its own type (an Unknown-header column).
Run wkb_run(const std::vector<Feature>& features, unsigned family, unsigned dimension) {
    const uint64_t rows = features.size();
    std::vector<uint8_t> payload, bitmap((rows + 7) / 8 + 1, 0);
    std::vector<int64_t> offsets(rows + 1);
    for (uint64_t i = 0; i < rows; ++i) {
        offsets[i] = int64_t(payload.size());
        if (!features[i].geometry) continue;
        bitmap[i / 8] |= uint8_t(1u << (i % 8));
        const auto w = wkb_of(features[i].g, family ? family : unsigned(features[i].g.type), dimension);
        payload.insert(payload.end(), w.begin(), w.end());
    }
    offsets[rows] = int64_t(payload.size());
    Device d_payload(payload.data(), payload.size()), d_offsets(offsets.data(), offsets.size() * 8),
        d_bitmap(bitmap.data(), bitmap.size());
    Device scratch((rows + 1) * sizeof(cugeo_geometry_cuda_cpp_wkb_counts) + sizeof(cugeo_geometry_cuda_cpp_wkb_status)), row_status(rows);
    auto* counts = scratch.as<cugeo_geometry_cuda_cpp_wkb_counts>();
    auto* status = reinterpret_cast<cugeo_geometry_cuda_cpp_wkb_status*>(counts + rows + 1);
    cuda(cudaError_t(cugeo_geometry_cuda_cpp_wkb_status_init(status, nullptr, nullptr)));
    cuda(cudaError_t(cugeo_geometry_cuda_cpp_wkb_scan_rows(d_payload.as<uint8_t>(), payload.size(), d_offsets.p, 8, d_bitmap.as<uint8_t>(),
                                             0, rows, CUGEO_GEOMETRY_CUDA_ANY, 0, 0, counts, status, row_status.as<uint8_t>(), nullptr,
                                             nullptr, nullptr)));
    uint64_t scan_bytes = 0;
    cuda(cudaError_t(cugeo_geometry_cuda_cpp_wkb_scan_scratch(rows + 1, &scan_bytes, nullptr)));
    Device scan(scan_bytes);
    cuda(cudaError_t(cugeo_geometry_cuda_cpp_wkb_exclusive_scan(counts, rows + 1, scan.p, scan_bytes, nullptr, nullptr)));
    cuda(cudaDeviceSynchronize());
    const auto totals = read<cugeo_geometry_cuda_cpp_wkb_counts>(scratch, 1, rows * sizeof(cugeo_geometry_cuda_cpp_wkb_counts))[0];
    const auto facts = read<cugeo_geometry_cuda_cpp_wkb_status>(scratch, 1, (rows + 1) * sizeof(cugeo_geometry_cuda_cpp_wkb_counts))[0];
    Run r;
    r.family_mask = facts.family_mask; r.axes_mask = facts.axes_mask();
    r.region = (facts.family_mask & ~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT)) != 0;
    const uint64_t vertices = r.region ? totals.vertices : rows;
    Device coords(vertices * 32), states(rows), dims(rows), fams(rows), rp((rows + 1) * 8), pr((totals.parts + 1) * 8),
        rc((totals.rings + 1) * 8), sources(totals.rings * 8);
    if (r.region)
        cuda(cudaError_t(cugeo_geometry_cuda_cpp_wkb_decode_regions(
            d_payload.as<uint8_t>(), payload.size(), d_offsets.p, 8, rows, counts, coords.as<double>(), states.as<uint8_t>(),
            dims.as<uint8_t>(), fams.as<uint8_t>(), rp.as<uint64_t>(), pr.as<uint64_t>(), totals.parts, rc.as<uint64_t>(),
            totals.rings, vertices, sources.as<uint64_t>(), row_status.as<uint8_t>(), 0,
            cugeo_geometry_cuda::geometry::null_family(facts.family_mask, 3), nullptr, nullptr)));
    else
        cuda(cudaError_t(cugeo_geometry_cuda_cpp_wkb_decode_points(d_payload.as<uint8_t>(), payload.size(), d_offsets.p, 8, rows,
                                                     coords.as<double>(), states.as<uint8_t>(), dims.as<uint8_t>(),
                                                     row_status.as<uint8_t>(), 0, nullptr, nullptr)));
    cuda(cudaDeviceSynchronize());
    for (auto code : read<uint8_t>(row_status, rows))
        expect(code < CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE, "parity WKB row rejected: status " + std::to_string(code));
    r.out.coordinates = read<double>(coords, vertices * 4);
    r.out.states = read<uint8_t>(states, rows); r.out.dimensions = read<uint8_t>(dims, rows);
    if (r.region) {
        r.out.families = read<uint8_t>(fams, rows);
        r.out.row_parts = read<uint64_t>(rp, rows + 1); r.out.part_rings = read<uint64_t>(pr, totals.parts + 1);
        r.out.ring_coordinates = read<uint64_t>(rc, totals.rings + 1);
    } else {
        r.out.row_parts.clear(); r.out.part_rings.clear(); r.out.ring_coordinates.clear();
    }
    return r;
}

unsigned nonfinite_points() {
    unsigned cases = 0;
    for (unsigned dimension : {0u, unsigned(CUGEO_GEOMETRY_CUDA_XYZ), unsigned(CUGEO_GEOMETRY_CUDA_XYZM)}) {
        std::vector<Feature> features;
        for (const auto& [x, y] : std::vector<std::pair<double, double>>{
                 {1, 2}, {INFINITY, 1}, {-INFINITY, 1}, {NAN, 1}, {1, NAN}, {1, -INFINITY}}) {
            Feature f;
            f.g = point(x, y, dimension, 1);
            features.push_back(std::move(f));
        }
        const auto want = points(features, dimension);
        const auto wkb = wkb_run(features, 1, dimension);
        for (unsigned header : {1u, 0u})
            for (unsigned kind : {unsigned(CUGEO_GEOMETRY_CUDA_POINT), unsigned(CUGEO_GEOMETRY_CUDA_ANY)}) {
                const std::string what = "non-finite Points dim " + std::to_string(dimension) + " header " +
                                         std::to_string(header) + " kind " + std::to_string(kind);
                const auto r = run(build(features, dimension + header), header, dimension, kind);
                expect(!r.error, what + ": failed at row " + std::to_string(r.failing_row()));
                expect(!r.region && !wkb.region, what + ": Point layout");
                compare(r.out, want, what);
                compare(r.out, wkb.out, what + " against WKB");
                ++cases;
            }
    }
    return cases;
}

unsigned wkb_parity(size_t random_rows) {
    std::mt19937_64 random(20260930);
    unsigned cases = 0;
    for (unsigned family = 1; family <= 6; ++family)
        for (unsigned dimension = 0; dimension < 4; ++dimension) {
            auto features = family_rows(family, dimension, true);
            for (auto& f : random_features(family, dimension, random_rows, random)) features.push_back(f);
            const std::string what = "WKB parity family " + std::to_string(family) + " dim " + std::to_string(dimension);
            const auto fgb = run(build(features, family * 5 + dimension), family, dimension, CUGEO_GEOMETRY_CUDA_ANY);
            expect(!fgb.error, what + ": FlatGeobuf decode failed at row " + std::to_string(fgb.failing_row()));
            const auto wkb = wkb_run(features, family, dimension);
            expect(fgb.region == wkb.region, what + ": layout kind");
            expect(fgb.family_mask == wkb.family_mask, what + ": family mask " + std::to_string(fgb.family_mask) +
                                                           " want " + std::to_string(wkb.family_mask));
            expect(fgb.axes_mask == wkb.axes_mask, what + ": axes mask " + std::to_string(fgb.axes_mask) + " want " +
                                                       std::to_string(wkb.axes_mask));
            compare(fgb.out, without_ringless(wkb.out), what);
            ++cases;
        }
    // An Unknown-header column mixing Points with every region family: the
    // region layout, each Point row one part of one single-vertex sequence,
    // exactly as the WKB decoder lays out the same mix.
    for (unsigned dimension = 0; dimension < 4; ++dimension) {
        std::vector<Feature> features;
        for (unsigned family = 1; family <= 6; ++family) {
            for (auto& f : family_rows(family, dimension, true)) features.push_back(f);
            for (auto& f : random_features(family, dimension, random_rows / 4 + 1, random)) features.push_back(f);
        }
        std::shuffle(features.begin(), features.end(), random);
        const std::string what = "WKB parity Point+region mix dim " + std::to_string(dimension);
        const auto fgb = run(build(features, 3 + dimension), 0, dimension, CUGEO_GEOMETRY_CUDA_ANY);
        expect(!fgb.error, what + ": FlatGeobuf decode failed at row " + std::to_string(fgb.failing_row()));
        const auto wkb = wkb_run(features, 0, dimension);
        expect(fgb.region && wkb.region, what + ": region layout");
        expect(fgb.family_mask == 0x3fu && wkb.family_mask == 0x3fu, what + ": family mask " +
                                                                       std::to_string(fgb.family_mask));
        expect(fgb.axes_mask == wkb.axes_mask, what + ": axes mask");
        compare(fgb.out, without_ringless(wkb.out), what);
        ++cases;
    }
    expect(ringless_parts > 0, "WKB parity: no feature holds an EMPTY member");
    return cases;
}

// MultiPolygon parts[] slots sharing Polygon tables decode one part per slot,
// in slot order, while the feature's budget admits them: its size in bytes
// against 4 per slot, 4 per ends entry and 16 per coordinate, 8 more for each
// of z and m (file_decode.h). Properties pad the feature to exactly the
// charge, which decodes against the host reference and WKB; one byte less
// fails the row with CAPACITY.
unsigned shared_parts() {
    unsigned cases = 0;
    for (unsigned dimension = 0; dimension < 4; ++dimension) {
        const std::string what = "shared parts dim " + std::to_string(dimension);
        Geom hollow; hollow.type = 3;
        Feature shared;
        shared.g.type = 6;
        shared.g.parts = {polygon(0, 0, 10, 2, dimension), polygon(20, 0, 10, 0, dimension, 3), hollow};
        shared.g.slots = {0, 1, 0, 2, 0, 1};
        uint64_t charge = 0;
        for (const auto* part : members(shared.g))
            charge += 4 + 4 * part->ends.size() + (16 + 8 * uint64_t(__builtin_popcount(dimension))) * (part->xy.size() / 2);
        const auto size = [&] { return uint64_t(write_feature(shared).bytes.size() - 4); };
        shared.properties.assign(1, 0x5a);
        expect(size() <= charge, what + ": the feature without padding is within its charge");
        shared.properties.resize(shared.properties.size() + (charge - size()), 0x5a);
        expect(size() == charge, what + ": padded to the charge");
        Feature null_row; null_row.geometry = false;
        Feature apart; apart.g.type = 6; apart.g.parts = {polygon(40, 0, 6, 1, dimension)};
        const std::vector<Feature> features{apart, shared, null_row, shared};
        const auto fgb = run(build(features, dimension), 6, dimension, CUGEO_GEOMETRY_CUDA_REGION);
        expect(!fgb.error, what + ": failed with code " + std::to_string(fgb.failing_code()) + " at row " +
                               std::to_string(fgb.failing_row()));
        compare(fgb.out, regions(features, 6, dimension), what);
        compare(fgb.out, without_ringless(wkb_run(features, 6, dimension).out), what + " against WKB");
        ++cases;
        shared.properties.pop_back();
        const auto over = run(build({apart, shared}, dimension), 6, dimension, CUGEO_GEOMETRY_CUDA_REGION);
        expect(over.error && over.failing_row() == 1 && over.failing_code() == CUGEO_GEOMETRY_CUDA_FGB_ROW_CAPACITY &&
                   over.status == std::vector<uint32_t>({CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED, CUGEO_GEOMETRY_CUDA_FGB_ROW_CAPACITY}),
               what + ": one byte under the charge fails with CAPACITY, code " + std::to_string(over.failing_code()));
        ++cases;
    }
    return cases;
}

// Random byte mutations of a valid multi-family buffer: every run finishes
// with typed statuses (the sanitizer checks that no read leaves the buffer).
unsigned fuzz(unsigned iterations) {
    std::vector<Feature> features;
    for (unsigned family = 2; family <= 6; ++family)
        for (auto& f : family_rows(family, CUGEO_GEOMETRY_CUDA_XYZM, true)) features.push_back(f);
    const auto clean = build(features, 7);
    std::mt19937_64 random(20260930);
    unsigned failures = 0;
    for (unsigned i = 0; i < iterations; ++i) {
        Buffer b = clean;
        const unsigned flips = 1 + unsigned(random() % 4);
        for (unsigned k = 0; k < flips; ++k) b.data[random() % b.data.size()] ^= uint8_t(1u << (random() % 8));
        const auto r = run(b, 0, CUGEO_GEOMETRY_CUDA_XYZM, CUGEO_GEOMETRY_CUDA_ANY);
        for (auto s : r.status) expect(s <= CUGEO_GEOMETRY_CUDA_FGB_ROW_CAPACITY, "fuzz: status in range");
        failures += r.error != 0;
    }
    return failures;
}
// Random byte mutations of one feature decoded alone, from an allocation of
// exactly its size: the feature ends at the allocation end, so the sanitizer
// reports any read past it (a multi-feature buffer would hide reads that
// spill into the next feature).
unsigned fuzz_single(unsigned iterations) {
    std::vector<Feature> features;
    for (unsigned family = 1; family <= 6; ++family)
        for (auto& f : family_rows(family, CUGEO_GEOMETRY_CUDA_XYZM, true)) features.push_back(f);
    std::mt19937_64 random(20261001);
    unsigned failures = 0;
    for (unsigned i = 0; i < iterations; ++i) {
        Buffer b;
        b.add(features[random() % features.size()]);
        expect(b.offsets.size() == 1 && b.offsets[0] == 0, "fuzz single: one feature at 0");
        const unsigned flips = 1 + unsigned(random() % 4);
        for (unsigned k = 0; k < flips; ++k) b.data[random() % b.data.size()] ^= uint8_t(1u << (random() % 8));
        const auto r = run(b, 0, CUGEO_GEOMETRY_CUDA_XYZM, CUGEO_GEOMETRY_CUDA_ANY);
        for (auto s : r.status) expect(s <= CUGEO_GEOMETRY_CUDA_FGB_ROW_CAPACITY, "fuzz single: status in range");
        failures += r.error != 0;
    }
    return failures;
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool small = argc > 1 && std::string(argv[1]) == "--small";
        cuda(cudaSetDevice(0));
        const auto cases = matrix();
        multipolygon_holes();
        selection();
        data_errors();
        const auto nonfinite_cases = nonfinite_points();
        const auto parity_cases = wkb_parity(small ? 16 : 400);
        const auto shared_cases = shared_parts();
        // Sanitizer runs (--small) keep the multi-feature fuzz short; the
        // single-feature fuzz is the one that places features at an
        // allocation end.
        const unsigned iterations = small ? 100 : 1500;
        const unsigned singles = small ? 400 : 2000;
        const auto failed = fuzz(iterations);
        const auto single_failed = fuzz_single(singles);
        std::cout << "FlatGeobuf decode layout: " << cases << " layout cases, hole regression, selection, data errors, "
                  << nonfinite_cases << " non-finite Point cases, " << parity_cases << " WKB parity cases, " << shared_cases << " shared-part cases, "
                  << iterations << " fuzz runs (" << failed << " typed failures), " << singles
                  << " single-feature fuzz runs (" << single_failed << " typed failures) PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}

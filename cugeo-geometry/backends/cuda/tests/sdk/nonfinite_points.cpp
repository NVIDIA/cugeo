// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The public entries that take a Point column, over Points whose X or Y is
// NaN or infinite, graded against the pinned reference's answers in
// tests/preparation/fixtures/nonfinite-points/nonfinite_points_postgis.tsv
// (sealed by its manifest). cugeo_geometry_cuda_geometry_upload
// admits such a Point as the reference does; every operand it then reaches
// answers as the reference: point/region predicates
// (contracts/point-region-semantics.md) through cugeo_geometry_cuda_evaluate_pairs,
// cugeo_geometry_cuda_evaluate_point_region, the prepared pair cursor, the prepared
// classification and reduction and the scalar-region count and booleans;
// ST_DWithin (contracts/proximity-semantics.md) through
// cugeo_geometry_cuda_evaluate_dwithin_pairs, the scalar-region DWithin, the prepared
// reduction and the pair cursor on its Point-group and per-Point branches;
// ST_Distance through cugeo_geometry_cuda_measure_distance_pairs_device; and the fixed-k
// nearest cursor (contracts/point-region-nearest.md). The ST_Distance
// accumulator is graded against the reference by contracts/distance-pairs.md
// (`owed_proximity`); every ST_DWithin path then answers `radius >=` it, and
// the nearest cursor ranks its non-NULL values by distance then region row.
// A topology answer listed in the second file,
// tests/preparation/fixtures/point-region-exact/divergences.tsv, is graded
// against its exact answer instead: a finite Point against a ring whose
// binary64 orientation products overflow, which the reference answers by that
// overflowed arithmetic. Every case runs with one work unit per launch and
// with a wide quantum.
#include "../geometry/exact_distance_reference.hpp"
#include "centroid_tolerance.hpp"
#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "row_ordinal_index.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cugeo::geometry::cuda;

namespace {

using index = cugeo::geometry::cuda::index;
using Pairs = std::vector<std::pair<uint64_t, uint64_t>>;

constexpr uint32_t kTopology[] = {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS,   CUGEO_GEOMETRY_CUDA_WITHIN,
                                  CUGEO_GEOMETRY_CUDA_COVERS,     CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_TOUCHES};
constexpr uint32_t kOrders[] = {CUGEO_GEOMETRY_CUDA_POINT_REGION, CUGEO_GEOMETRY_CUDA_REGION_POINT};
// The ST_DWithin radii of the stored answers, in order.
constexpr double kRadii[] = {0., 0.25, 1., 1e300};

void expect(bool value, const std::string& why) {
    if (!value) throw std::runtime_error(why);
}
void check_cuda(cudaError_t status, const char* what) {
    expect(status == cudaSuccess, std::string(what) + ": " + cudaGetErrorString(status));
}

// -1 NULL, 0 false, 1 true.
int8_t answer(const std::string& text) {
    if (text == "NULL") return -1;
    expect(text == "t" || text == "f", "bad answer " + text);
    return text == "t";
}
double from_bits(const std::string& hex) {
    const uint64_t bits = std::stoull(hex, nullptr, 16);
    double value;
    std::memcpy(&value, &bits, 8);
    return value;
}
uint64_t bits_of(double value) {
    uint64_t bits;
    std::memcpy(&bits, &value, 8);
    return bits;
}
// A NaN matches any NaN: the SQL oracle does not define the sign or payload of a NaN
// it computes, and its NaN sign bits differ between hosts. Every other binary64,
// infinities included, matches bit for bit.
bool same_bits(uint64_t a, uint64_t b) {
    double x, y;
    std::memcpy(&x, &a, 8);
    std::memcpy(&y, &b, 8);
    return std::isnan(x) ? std::isnan(y) : a == b;
}
uint8_t state_of(const std::string& text) {
    if (text == "NULL") return CUGEO_GEOMETRY_CUDA_NULL;
    if (text == "EMPTY") return CUGEO_GEOMETRY_CUDA_EMPTY;
    expect(text == "NONEMPTY", "bad state " + text);
    return CUGEO_GEOMETRY_CUDA_NONEMPTY;
}

struct Fixture {
    std::vector<uint8_t> point_states;
    std::vector<double> point_xy;  // two per Point
    std::vector<uint8_t> region_states, region_families;
    std::map<uint64_t, std::vector<std::vector<std::vector<std::pair<double, double>>>>> rings;
    // The ring of the Polygon whose centroid derived Point i is.
    std::map<uint64_t, std::vector<std::pair<double, double>>> sources;
    std::map<std::pair<uint64_t, uint64_t>, std::array<int8_t, 12>> topology;
    std::map<std::pair<uint64_t, uint64_t>, std::array<int8_t, 8>> within;
    // ST_Distance(point, region) and ST_Distance(region, point) bits.
    std::map<std::pair<uint64_t, uint64_t>, std::array<std::optional<uint64_t>, 2>> distance;
    // Per Point: ST_NPoints, then ST_Area, ST_Length, ST_XMin, ST_YMin,
    // ST_XMax and ST_YMax bits; nullopt for NULL.
    std::vector<std::optional<int64_t>> npoints;
    std::vector<std::array<std::optional<uint64_t>, 6>> measures;
    // ST_Centroid of each Point: state and XY.
    std::vector<uint8_t> centroid_states;
    std::vector<double> centroid_xy;
    uint64_t points() const { return point_states.size(); }
    uint64_t regions() const { return region_states.size(); }
    bool finite(uint64_t i) const {
        return point_states[i] == CUGEO_GEOMETRY_CUDA_NONEMPTY && std::isfinite(point_xy[2 * i]) &&
               std::isfinite(point_xy[2 * i + 1]);
    }
};

Fixture load(const std::string& path) {
    std::ifstream in(path);
    expect(bool(in), "cannot open " + path);
    Fixture f;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream fields(line);
        std::string kind;
        fields >> kind;
        std::vector<std::string> v;
        for (std::string field; fields >> field;) v.push_back(field);
        if (kind == "point") {
            expect(std::stoull(v[0]) == f.points(), "points out of order");
            f.point_states.push_back(state_of(v[1]));
            const bool present = f.point_states.back() == CUGEO_GEOMETRY_CUDA_NONEMPTY;
            f.point_xy.push_back(present ? from_bits(v[2]) : 0.);
            f.point_xy.push_back(present ? from_bits(v[3]) : 0.);
        } else if (kind == "source") {
            f.sources[std::stoull(v[0])].emplace_back(from_bits(v[1]), from_bits(v[2]));
        } else if (kind == "region") {
            expect(std::stoull(v[0]) == f.regions(), "regions out of order");
            f.region_states.push_back(state_of(v[1]));
            f.region_families.push_back(uint8_t(std::stoul(v[2])));
        } else if (kind == "vertex") {
            auto& parts = f.rings[std::stoull(v[0])];
            const auto part = std::stoull(v[1]), ring = std::stoull(v[2]);
            if (parts.size() <= part) parts.resize(part + 1);
            if (parts[part].size() <= ring) parts[part].resize(ring + 1);
            parts[part][ring].emplace_back(from_bits(v[3]), from_bits(v[4]));
        } else if (kind == "pair" || kind == "dwithin") {
            const std::pair<uint64_t, uint64_t> key{std::stoull(v[0]), std::stoull(v[1])};
            if (kind == "pair") {
                expect(v.size() == 14, "pair line");
                for (int k = 0; k < 12; ++k) f.topology[key][k] = answer(v[2 + k]);
            } else {
                expect(v.size() == 10, "dwithin line");
                for (int k = 0; k < 8; ++k) f.within[key][k] = answer(v[2 + k]);
            }
        } else if (kind == "measure") {
            expect(std::stoull(v[0]) == f.measures.size() && v.size() == 8, "measure line");
            f.npoints.push_back(v[1] == "NULL" ? std::nullopt : std::optional<int64_t>(std::stoll(v[1])));
            f.measures.emplace_back();
            for (int k = 0; k < 6; ++k)
                if (v[2 + k] != "NULL") f.measures.back()[k] = std::stoull(v[2 + k], nullptr, 16);
        } else if (kind == "centroid") {
            expect(std::stoull(v[0]) == f.centroid_states.size(), "centroid lines out of order");
            f.centroid_states.push_back(state_of(v[1]));
            const bool present = f.centroid_states.back() == CUGEO_GEOMETRY_CUDA_NONEMPTY;
            f.centroid_xy.push_back(present ? from_bits(v[2]) : 0.);
            f.centroid_xy.push_back(present ? from_bits(v[3]) : 0.);
        } else if (kind == "distance") {
            const std::pair<uint64_t, uint64_t> key{std::stoull(v[0]), std::stoull(v[1])};
            for (int k = 0; k < 2; ++k)
                if (v[2 + k] != "NULL") f.distance[key][k] = std::stoull(v[2 + k], nullptr, 16);
        } else {
            expect(kind == "count" || kind == "defect", "unknown line " + kind);
        }
    }
    expect(f.points() && f.regions() && !f.sources.empty(), "empty fixture");
    expect(f.measures.size() == f.points() && f.centroid_states.size() == f.points(),
           "fixture does not cover every Point's measures and centroid");
    expect(f.topology.size() == f.points() * f.regions() &&
               f.within.size() == f.points() * f.regions() &&
               f.distance.size() <= f.points() * f.regions(),
           "fixture does not cover every pair");
    return f;
}

// Replaces each stored topology answer of `path` (corpus, Point,region,
// column, reference answer, exact answer) listed for the nonfinite corpus by
// its exact answer; every listed row must match a stored answer.
void apply_divergences(Fixture& f, const std::string& path) {
    std::ifstream in(path);
    expect(bool(in), "cannot open " + path);
    uint64_t applied = 0;
    for (std::string line; std::getline(in, line);) {
        std::istringstream fields(line);
        std::string corpus, pair;
        int column = -1, reference = -1, exact = -1;
        expect(bool(fields >> corpus), "malformed divergence " + line);
        if (corpus.find("nonfinite_points_postgis.tsv") == std::string::npos) continue;
        expect(bool(fields >> pair >> column >> reference >> exact), "malformed divergence " + line);
        const auto comma = pair.find(',');
        const std::pair<uint64_t, uint64_t> key{std::stoull(pair.substr(0, comma)),
                                                std::stoull(pair.substr(comma + 1))};
        expect(f.topology.count(key) && column >= 0 && column < 12 && f.topology[key][column] == reference,
               "divergence does not match the stored answer: " + line);
        f.topology[key][column] = int8_t(exact);
        ++applied;
    }
    expect(applied != 0, "no divergence of the nonfinite corpus in " + path);
}

struct Owned {
    std::vector<double> coordinates;
    std::vector<uint8_t> states, families, dimensions;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
};

cugeo_geometry_cuda_geometry_desc point_desc(Owned& o, const Fixture& f, const std::vector<uint64_t>& rows,
                               uint64_t identity) {
    for (const auto i : rows) {
        o.coordinates.insert(o.coordinates.end(), {f.point_xy[2 * i], f.point_xy[2 * i + 1], 0, 0});
        o.states.push_back(f.point_states[i]);
        o.dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    }
    auto d = descriptor<cugeo_geometry_cuda_geometry_desc>();
    d.kind = CUGEO_GEOMETRY_CUDA_POINT;
    d.rows = d.vertices = rows.size();
    d.coordinate_stride_bytes = 32;
    d.coordinates = o.coordinates.data();
    d.coordinates_bytes = o.coordinates.size() * 8;
    d.states = o.states.data();
    d.dimensions = o.dimensions.data();
    d.states_bytes = d.dimensions_bytes = rows.size();
    d.identity.hi = d.identity.assurance_hi = identity;
    d.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    return d;
}

cugeo_geometry_cuda_geometry_desc region_desc(Owned& o, const Fixture& f, const std::vector<uint64_t>& rows,
                                uint64_t identity) {
    for (const auto j : rows) {
        if (f.rings.count(j))
            for (const auto& part : f.rings.at(j)) {
                for (const auto& ring : part) {
                    for (const auto& [x, y] : ring) o.coordinates.insert(o.coordinates.end(), {x, y, 0, 0});
                    o.ring_coordinates.push_back(o.coordinates.size() / 4);
                }
                o.part_rings.push_back(o.ring_coordinates.size() - 1);
            }
        o.row_parts.push_back(o.part_rings.size() - 1);
        o.states.push_back(f.region_states[j]);
        o.families.push_back(f.region_families[j]);
        o.dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    }
    auto d = descriptor<cugeo_geometry_cuda_geometry_desc>();
    d.kind = CUGEO_GEOMETRY_CUDA_REGION;
    d.rows = rows.size();
    d.parts = o.part_rings.size() - 1;
    d.rings = o.ring_coordinates.size() - 1;
    d.vertices = o.coordinates.size() / 4;
    d.coordinate_stride_bytes = 32;
    d.coordinates = o.coordinates.data();
    d.coordinates_bytes = o.coordinates.size() * 8;
    d.states = o.states.data();
    d.families = o.families.data();
    d.dimensions = o.dimensions.data();
    d.states_bytes = d.families_bytes = d.dimensions_bytes = rows.size();
    d.row_parts = o.row_parts.data();
    d.part_rings = o.part_rings.data();
    d.ring_coordinates = o.ring_coordinates.data();
    d.row_parts_bytes = o.row_parts.size() * 8;
    d.part_rings_bytes = o.part_rings.size() * 8;
    d.ring_coordinates_bytes = o.ring_coordinates.size() * 8;
    d.identity.hi = d.identity.assurance_hi = identity;
    d.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    return d;
}

// The source Polygons of the derived Points `rows`, one row each.
cugeo_geometry_cuda_geometry_desc source_desc(Owned& o, const Fixture& f, const std::vector<uint64_t>& rows,
                                uint64_t identity) {
    Fixture shells;
    for (const auto i : rows) {
        shells.rings[shells.regions()] = {{f.sources.at(i)}};
        shells.region_states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
        shells.region_families.push_back(3);
    }
    std::vector<uint64_t> all(rows.size());
    for (uint64_t k = 0; k < all.size(); ++k) all[k] = k;
    return region_desc(o, shells, all, identity);
}

std::vector<uint64_t> iota(uint64_t n) {
    std::vector<uint64_t> out(n);
    for (uint64_t k = 0; k < n; ++k) out[k] = k;
    return out;
}

// Collects every disagreement with the reference, so one run reports them all.
struct Grader {
    std::vector<std::string> failures;
    uint64_t checks = 0;
    std::string scene;  // prefixes each failure
    void fail(const std::string& what) { failures.push_back(scene + what); }
    void value(int8_t expected, uint8_t valid, uint8_t got, const std::string& what) {
        ++checks;
        const int8_t actual = valid ? int8_t(got != 0) : int8_t(-1);
        if (actual != expected)
            fail(what + ": got " + std::to_string(actual) + ", reference " + std::to_string(expected));
    }
    template <class T>
    void equal(const T& actual, const T& expected, const std::string& what) {
        ++checks;
        if (!(actual == expected)) fail(what);
    }
};

std::string name(uint64_t i, uint64_t j) {
    return "Point " + std::to_string(i) + " region " + std::to_string(j);
}

struct Scene {
    const Fixture& f;
    context owner;
    Owned point_storage, region_storage, pair_storage, source_storage;
    geometry points, regions, pair_points;
    index prepared;
    std::vector<uint64_t> ids;           // fixture Point of each `points` row
    std::vector<uint64_t> pair_targets;  // region row of each pair_points row
    CUcontext native{};
    int32_t ordinal = 0;
    cudaStream_t stream{};

    static cugeo_geometry_cuda_context_options options(uint64_t work) {
        auto value = descriptor<cugeo_geometry_cuda_context_options>();
        value.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        value.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        value.owned_device_bytes = 1ull << 30;
        value.host_output_bytes = 64ull << 20;
        value.output_rows = 1ull << 20;
        value.point_tile = 4096;
        value.work_per_launch = work;
        return value;
    }
    // Uploaded: every fixture Point from its reference bits, and one row per
    // (Point, region) pair for the per-pair target entries. Derived: the
    // derived Points only, as cugeo_geometry_cuda_geometry_derive_device CENTROID of their
    // source Polygons.
    Scene(const Fixture& fixture, uint64_t work, bool derived, Grader& g)
        : f(fixture), owner(create_context(options(work))) {
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_context_cuda_identity(owner.get(), &native, &ordinal, &d), d);
        check_cuda(cudaSetDevice(ordinal), "cudaSetDevice");
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        regions = upload(owner, region_desc(region_storage, f, iota(f.regions()), 0x2002));
        prepared = row_ordinal_index::prepare(owner, regions);
        if (derived) {
            for (const auto& source : f.sources) ids.push_back(source.first);
            derive(g);
            return;
        }
        ids = iota(f.points());
        points = upload(owner, point_desc(point_storage, f, ids, 0x1001));
        std::vector<uint64_t> rows;
        for (uint64_t i = 0; i < f.points(); ++i)
            for (uint64_t j = 0; j < f.regions(); ++j) {
                rows.push_back(i);
                pair_targets.push_back(j);
            }
        pair_points = upload(owner, point_desc(pair_storage, f, rows, 0x3003));
    }
    // CENTROID as the engine derives it, graded within its tolerance
    // (centroid_tolerance.hpp) of the exact centroid the fixture holds, finite
    // where the reference's overflows (its `defect` lines). The scene's
    // answers are the reference's at those exact Points, some on a region's
    // boundary, where a centroid within the tolerance can lie on either side,
    // so the later stages read the fixture's Points for the same rows.
    void derive(Grader& g) {
        auto source = upload(owner, source_desc(source_storage, f, ids, 0x5005));
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
        request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID;
        request.identity.hi = request.identity.assurance_hi = 0x1001;
        request.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
        request.cuda_context = native;
        request.device_ordinal = ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(stream);
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_geometry* raw = nullptr;
        check(cugeo_geometry_cuda_geometry_derive_device(owner.get(), source.get(), &request, &raw, nullptr, &d), d);
        const geometry derived(raw);
        auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
        cugeo_geometry_cuda_device_lease* lease = nullptr;
        check(cugeo_geometry_cuda_geometry_borrow_storage_device(derived.get(), reinterpret_cast<CUstream>(stream), &view,
                                                   &lease, &d),
              d);
        const auto& out = view.geometry;
        expect(out.kind == CUGEO_GEOMETRY_CUDA_POINT && out.rows == ids.size(), "centroid layout");
        std::vector<double> xy(out.coordinates_bytes / 8);
        std::vector<uint8_t> states(out.rows);
        check_cuda(cudaMemcpyAsync(xy.data(), out.coordinates, out.coordinates_bytes, cudaMemcpyDeviceToHost,
                                   stream),
                   "centroid copy");
        check_cuda(cudaMemcpyAsync(states.data(), out.states, out.rows, cudaMemcpyDeviceToHost, stream),
                   "centroid copy");
        check_cuda(cudaStreamSynchronize(stream), "centroid sync");
        check(cugeo_geometry_cuda_device_lease_release(lease, &d), d);
        const auto stride = out.coordinate_stride_bytes / 8;
        for (uint64_t row = 0; row < ids.size(); ++row) {
            const auto i = ids[row];
            const auto name = "centroid of Point " + std::to_string(i);
            g.equal(states[row], f.point_states[i], name + ": state");
            const double x = xy[stride * row], y = xy[stride * row + 1];
            const auto scale = centroid_tolerance::scale({{f.sources.at(i)}}, true);
            g.equal(centroid_tolerance::deviation(x, y, f.point_xy[2 * i], f.point_xy[2 * i + 1], scale) <=
                        centroid_tolerance::kCentroidRelative,
                    true, name + ": not within CENTROID's tolerance of the exact centroid");
        }
        points = upload(owner, point_desc(point_storage, f, ids, 0x1001));
    }
    ~Scene() { cudaStreamDestroy(stream); }
    cugeo_geometry_cuda_geometry_identity identity(const geometry& g) const { return info(owner, g).identity; }
};

std::vector<uint8_t> booleans(const result& r, uint64_t n, std::vector<uint8_t>& validity) {
    std::vector<uint8_t> values(n);
    validity.assign(n, 0);
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_result_copy_booleans_host(r.get(), values.data(), validity.data(), n, &d), d);
    return values;
}

// cugeo_geometry_cuda_evaluate_pairs (ST_Intersects) and cugeo_geometry_cuda_evaluate_point_region (every
// topology operation, both orders), one row per (Point, region) pair.
void pair_entries(Scene& s, Grader& g) {
    const auto n = s.pair_targets.size();
    auto request = descriptor<cugeo_geometry_cuda_pairs_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    request.targets = s.pair_targets.data();
    request.target_count = n;
    std::vector<uint8_t> validity;
    auto values = booleans(evaluate_pairs(s.owner, s.pair_points, s.regions, request), n, validity);
    for (uint64_t k = 0; k < n; ++k) {
        const auto i = k / s.f.regions(), j = s.pair_targets[k];
        g.value(s.f.topology.at({i, j})[0], validity[k], values[k],
                "evaluate_pairs Intersects " + name(i, j));
    }
    for (int op = 0; op < 6; ++op)
        for (int order = 0; order < 2; ++order) {
            auto pr = descriptor<cugeo_geometry_cuda_point_region_request>();
            pr.operation = kTopology[op];
            pr.operand_order = kOrders[order];
            pr.targets = s.pair_targets.data();
            pr.target_count = n;
            values = booleans(evaluate_point_region(s.owner, s.pair_points, s.regions, pr), n,
                              validity);
            for (uint64_t k = 0; k < n; ++k) {
                const auto i = k / s.f.regions(), j = s.pair_targets[k];
                g.value(s.f.topology.at({i, j})[2 * op + order], validity[k], values[k],
                        "evaluate_point_region op " + std::to_string(op) + " order " +
                            std::to_string(order) + " " + name(i, j));
            }
        }
}

cugeo_geometry_cuda_radius_desc scalar_radius(double value) {
    auto radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    radius.scalar_validity = 1;
    radius.scalar_value = value;
    radius.count = 1;
    return radius;
}

cugeo_geometry_cuda_prepared_request prepared_request(const Scene& s, const index& prepared, uint32_t operation,
                                        uint32_t order) {
    auto metadata = info(prepared);
    auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = operation;
    request.operand_order = order;
    request.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    request.left_offset = 0;
    request.left_count = order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? s.ids.size() : metadata.rows;
    request.expected_region_identity = metadata.region_identity;
    request.expected_key_version_hi = metadata.key_version_hi;
    request.expected_key_version_lo = metadata.key_version_lo;
    return request;
}

Pairs cursor_pairs(const Scene& s, const index& prepared, cugeo_geometry_cuda_prepared_request request,
                   cugeo_geometry_cuda_point_region_branch* branch) {
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    auto cursor = create_cursor(s.owner, s.points, prepared, request);
    *branch = telemetry(cursor).branch;
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    Pairs pairs;
    do {
        auto batch = next(cursor, 1 << 12);
        const auto length = info(batch).length;
        std::vector<uint64_t> left(length), right(length);
        check(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(), left.data(), right.data(), length, &d), d);
        // Pairs are (SQL left, SQL right): (region, Point) under REGION_POINT.
        for (uint64_t k = 0; k < length; ++k)
            pairs.emplace_back(request.operand_order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? std::make_pair(left[k], right[k])
                                                                           : std::make_pair(right[k], left[k]));
    } while (info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

// The (Point row, region row) pairs whose answer `k` is TRUE; `ids` maps a
// Point row and `regions` an index row to the fixture.
Pairs expected_pairs(const Fixture& f, const std::vector<uint64_t>& ids, const std::vector<uint64_t>& regions,
                     bool topology, int k) {
    Pairs out;
    for (uint64_t p = 0; p < ids.size(); ++p)
        for (uint64_t row = 0; row < regions.size(); ++row) {
            const auto i = ids[p], j = regions[row];
            const auto a = topology ? f.topology.at({i, j})[k] : f.within.at({i, j})[k];
            if (a == 1) out.emplace_back(p, row);
        }
    return out;
}

void compare_pairs(Grader& g, const Pairs& got, const Pairs& expected, const std::string& what) {
    ++g.checks;
    if (got == expected) return;
    std::string detail;
    for (const auto& p : got)
        if (!std::binary_search(expected.begin(), expected.end(), p))
            detail += " extra(" + std::to_string(p.first) + "," + std::to_string(p.second) + ")";
    for (const auto& p : expected)
        if (!std::binary_search(got.begin(), got.end(), p))
            detail += " missing(" + std::to_string(p.first) + "," + std::to_string(p.second) + ")";
    g.fail(what + ":" + detail);
}

// The prepared pair cursor for every topology operation in both orders.
void prepared_topology(Scene& s, Grader& g) {
    const auto all = iota(s.f.regions());
    for (int op = 0; op < 6; ++op)
        for (int order = 0; order < 2; ++order) {
            const auto expected = expected_pairs(s.f, s.ids, all, true, 2 * op + order);
            cugeo_geometry_cuda_point_region_branch branch{};
            const auto got = cursor_pairs(
                s, s.prepared, prepared_request(s, s.prepared, kTopology[op], kOrders[order]), &branch);
            compare_pairs(g, got, expected,
                          "prepared cursor op " + std::to_string(op) + " order " +
                              std::to_string(order) + " branch " + std::to_string(branch));
        }
}

// The prepared classification (Point-group walk) of every topology operation.
void classification(Scene& s, Grader& g) {
    const auto all = iota(s.f.regions());
    for (int op = 0; op < 6; ++op) {
        auto request = descriptor<cugeo_geometry_cuda_cuda_point_region_classification_desc>();
        request.spatial = prepared_request(s, s.prepared, kTopology[op], CUGEO_GEOMETRY_CUDA_POINT_REGION);
        request.expected_point_identity = s.identity(s.points);
        auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_result* raw = nullptr;
        check(cugeo_geometry_cuda_classify_prepared_point_regions_device(s.owner.get(), s.points.get(),
                                                           s.prepared.get(), &request, &raw,
                                                           &telemetry, nullptr, &d),
              d);
        result owned(raw);
        auto view = descriptor<cugeo_geometry_cuda_cuda_point_region_classification_result_view>();
        cugeo_geometry_cuda_device_lease* lease = nullptr;
        check(cugeo_geometry_cuda_result_borrow_point_region_classifications_device(
                  owned.get(), reinterpret_cast<CUstream>(s.stream), &view, &lease, &d),
              d);
        std::vector<uint32_t> counts(view.point_count);
        std::vector<uint64_t> first(view.point_count), multi_points(view.multi_point_count),
            multi_offsets(view.multi_point_count ? view.multi_point_count + 1 : 0),
            multi_regions(view.multi_match_count);
        const auto copy = [&](void* host, const void* device, size_t bytes) {
            if (bytes)
                check_cuda(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, s.stream),
                           "classification copy");
        };
        copy(counts.data(), view.match_counts, counts.size() * 4);
        copy(first.data(), view.first_regions, first.size() * 8);
        copy(multi_points.data(), view.multi_points, multi_points.size() * 8);
        copy(multi_offsets.data(), view.multi_offsets, multi_offsets.size() * 8);
        copy(multi_regions.data(), view.multi_regions, multi_regions.size() * 8);
        check_cuda(cudaStreamSynchronize(s.stream), "classification sync");
        check(cugeo_geometry_cuda_device_lease_release(lease, &d), d);
        Pairs got;
        for (uint64_t i = 0; i < counts.size(); ++i) {
            if (!counts[i]) continue;
            const auto entry = std::lower_bound(multi_points.begin(), multi_points.end(), i);
            if (entry != multi_points.end() && *entry == i) {
                const auto m = uint64_t(entry - multi_points.begin());
                for (auto k = multi_offsets[m]; k < multi_offsets[m + 1]; ++k)
                    got.emplace_back(i, multi_regions[k]);
                if (std::find(got.begin(), got.end(), std::make_pair(i, first[i])) == got.end())
                    got.emplace_back(i, first[i]);
            } else {
                got.emplace_back(i, first[i]);
            }
            g.equal(uint64_t(std::count_if(got.begin(), got.end(),
                                           [&](const auto& p) { return p.first == i; })),
                    uint64_t(counts[i]), "classification count of Point " + std::to_string(s.ids[i]));
        }
        std::sort(got.begin(), got.end());
        compare_pairs(g, got, expected_pairs(s.f, s.ids, all, true, 2 * op),
                      "classification op " + std::to_string(op));
    }
}

// Per region row, the prepared reduction's valid-row count: every topology
// operation, and ST_DWithin at the finite radii.
void reduction(Scene& s, Grader& g) {
    const auto rows = s.f.regions();
    const auto run = [&](cugeo_geometry_cuda_prepared_request spatial, const std::string& what,
                         const std::function<int8_t(uint64_t, uint64_t)>& answer) {
        auto count = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
        count.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
        count.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
        auto request = descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
        request.spatial = spatial;
        request.expected_point_identity = s.identity(s.points);
        request.accumulators = &count;
        request.accumulator_count = 1;
        request.accumulators_bytes = sizeof(count);
        request.producer_stream = reinterpret_cast<CUstream>(s.stream);
        request.cuda_context = s.native;
        request.device_ordinal = s.ordinal;
        auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_result* raw = nullptr;
        check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(s.owner.get(), s.points.get(),
                                                         s.prepared.get(), &request, &raw,
                                                         &telemetry, nullptr, &d),
              d);
        result output(raw);
        std::vector<uint64_t> region_rows(rows), valid(rows);
        std::vector<int64_t> values(rows);
        std::vector<uint8_t> validity(rows);
        check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(output.get(), region_rows.data(),
                                                              values.data(), valid.data(),
                                                              validity.data(), 1, rows, &d),
              d);
        for (uint64_t row = 0; row < rows; ++row) {
            const auto j = region_rows[row];
            uint64_t expected = 0;
            for (const auto i : s.ids) expected += answer(i, j) == 1;
            g.equal(valid[row], expected,
                        what + " branch " + std::to_string(telemetry.branch) + " region " +
                            std::to_string(j) + " count " + std::to_string(valid[row]) +
                            ", reference " + std::to_string(expected));
        }
    };
    for (int op = 0; op < 6; ++op)
        run(prepared_request(s, s.prepared, kTopology[op], CUGEO_GEOMETRY_CUDA_POINT_REGION),
            "reduction op " + std::to_string(op),
            [&](uint64_t i, uint64_t j) { return s.f.topology.at({i, j})[2 * op]; });
    for (int r = 0; r < 3; ++r) {
        auto spatial = prepared_request(s, s.prepared, CUGEO_GEOMETRY_CUDA_DWITHIN, CUGEO_GEOMETRY_CUDA_POINT_REGION);
        spatial.radius = scalar_radius(kRadii[r]);
        run(spatial, "reduction DWithin " + std::to_string(kRadii[r]),
            [&](uint64_t i, uint64_t j) { return s.f.within.at({i, j})[2 * r]; });
    }
}

// The scalar-region count and booleans: every region row, every topology
// operation and ST_DWithin radius, both orders.
void scalar_region(Scene& s, Grader& g) {
    const auto n = s.ids.size();
    for (uint64_t j = 0; j < s.f.regions(); ++j)
        for (int op = 0; op < 6 + 4; ++op)
            for (int order = 0; order < 2; ++order) {
                const bool dwithin = op >= 6;
                auto request = descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
                request.operation = dwithin ? CUGEO_GEOMETRY_CUDA_DWITHIN : kTopology[op];
                request.operand_order = kOrders[order];
                request.region_row = j;
                request.first_point = 0;
                request.point_count = n;
                if (dwithin) {
                    request.flags = CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS;
                    request.reserved[0] = bits_of(kRadii[op - 6]);
                }
                const auto expected = [&](uint64_t i) {
                    return dwithin ? s.f.within.at({i, j})[2 * (op - 6) + order]
                                   : s.f.topology.at({i, j})[2 * op + order];
                };
                const auto what = std::string("scalar region ") + (dwithin ? "DWithin " : "op ") +
                                  std::to_string(dwithin ? kRadii[op - 6] : op) + " order " +
                                  std::to_string(order) + " region " + std::to_string(j);
                auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
                uint64_t count = 0;
                check(cugeo_geometry_cuda_count_scalar_region_points(s.owner.get(), s.points.get(),
                                                       s.regions.get(), &request, &count, nullptr, &d),
                      d);
                cugeo_geometry_cuda_result* raw = nullptr;
                check(cugeo_geometry_cuda_evaluate_scalar_region_points(s.owner.get(), s.points.get(),
                                                          s.regions.get(), &request, &raw, nullptr, &d),
                      d);
                std::vector<uint8_t> validity;
                const auto values = booleans(result(raw), n, validity);
                uint64_t want = 0;
                for (uint64_t p = 0; p < n; ++p) {
                    const auto a = expected(s.ids[p]);
                    want += a == 1;
                    g.value(a, validity[p], values[p], what + " Point " + std::to_string(s.ids[p]));
                }
                g.equal(count, want, what + " count");
            }
}

// cugeo_geometry_cuda_evaluate_dwithin_pairs over every (Point, region) pair, both orders.
void dwithin_pairs(Scene& s, Grader& g) {
    std::vector<uint64_t> point_rows, region_rows;
    for (uint64_t p = 0; p < s.ids.size(); ++p)
        for (uint64_t j = 0; j < s.f.regions(); ++j) {
            point_rows.push_back(p);
            region_rows.push_back(j);
        }
    const auto n = point_rows.size();
    for (int r = 0; r < 4; ++r)
        for (int order = 0; order < 2; ++order) {
            auto request = descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();
            request.mode = CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
            request.pair_count = n;
            request.left_indices = order ? region_rows.data() : point_rows.data();
            request.right_indices = order ? point_rows.data() : region_rows.data();
            request.left_indices_bytes = request.right_indices_bytes = n * 8;
            request.radius = scalar_radius(kRadii[r]);
            const auto r_out = order ? evaluate_dwithin_pairs(s.owner, s.regions, s.points, request)
                                     : evaluate_dwithin_pairs(s.owner, s.points, s.regions, request);
            std::vector<uint8_t> validity;
            const auto values = booleans(r_out, n, validity);
            for (uint64_t k = 0; k < n; ++k)
                g.value(s.f.within.at({s.ids[point_rows[k]], region_rows[k]})[2 * r + order], validity[k],
                        values[k],
                        "dwithin_pairs " + std::to_string(kRadii[r]) + " order " +
                            std::to_string(order) + " " + name(s.ids[point_rows[k]], region_rows[k]));
        }
}

// The DWithin pair cursor over the index of every region (the Point-group
// branch at every radius) and over the
// index of each region alone (per-Point at every radius).
void dwithin_cursor(Scene& s, Grader& g) {
    const auto all = iota(s.f.regions());
    for (int r = 0; r < 4; ++r)
        for (int order = 0; order < 2; ++order) {
            auto request = prepared_request(s, s.prepared, CUGEO_GEOMETRY_CUDA_DWITHIN, kOrders[order]);
            request.radius = scalar_radius(kRadii[r]);
            cugeo_geometry_cuda_point_region_branch branch{};
            const auto got = cursor_pairs(s, s.prepared, request, &branch);
            g.equal(uint32_t(branch), uint32_t(CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS),
                    "DWithin cursor " + std::to_string(kRadii[r]) + " branch " + std::to_string(branch));
            compare_pairs(g, got, expected_pairs(s.f, s.ids, all, false, 2 * r + order),
                          "DWithin cursor " + std::to_string(kRadii[r]) + " order " +
                              std::to_string(order) + " branch " + std::to_string(branch));
        }
    for (uint64_t j = 0; j < s.f.regions(); ++j) {
        Owned storage;
        auto one = upload(s.owner, region_desc(storage, s.f, {j}, 0x4000 + j));
        auto prepared = row_ordinal_index::prepare(s.owner, one);
        for (int r = 0; r < 4; ++r) {
            auto request = prepared_request(s, prepared, CUGEO_GEOMETRY_CUDA_DWITHIN, CUGEO_GEOMETRY_CUDA_POINT_REGION);
            request.radius = scalar_radius(kRadii[r]);
            cugeo_geometry_cuda_point_region_branch branch{};
            const auto got = cursor_pairs(s, prepared, request, &branch);
            if (s.f.region_states[j] == CUGEO_GEOMETRY_CUDA_NONEMPTY)
                g.equal(uint32_t(branch), uint32_t(CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_DYNAMIC),
                        "DWithin cursor of region " + std::to_string(j) + " branch " +
                            std::to_string(branch));
            compare_pairs(g, got, expected_pairs(s.f, s.ids, {j}, false, 2 * r),
                          "DWithin cursor of region " + std::to_string(j) + " radius " +
                              std::to_string(kRadii[r]) + " branch " + std::to_string(branch));
        }
    }
}

std::string shown(const std::optional<uint64_t>& bits) {
    if (!bits) return "NULL";
    double value;
    const uint64_t b = *bits;
    std::memcpy(&value, &b, 8);
    std::ostringstream out;
    out.precision(17);
    out << value;
    return out.str();
}

struct DeviceBuffer {
    void* pointer = nullptr;
    explicit DeviceBuffer(size_t bytes) { check_cuda(cudaMalloc(&pointer, bytes ? bytes : 1), "cudaMalloc"); }
    ~DeviceBuffer() { cudaFree(pointer); }
};

using Distances = std::map<std::pair<uint64_t, uint64_t>, std::array<std::optional<uint64_t>, 2>>;

// cugeo_geometry_cuda_measure_distance_pairs_device over every (fixture Point, region) pair
// of `s`, both orders: the accumulator bits, nullopt where it is NULL.
Distances measure(Scene& s) {
    std::vector<uint64_t> point_rows, region_rows;
    for (uint64_t p = 0; p < s.ids.size(); ++p)
        for (uint64_t j = 0; j < s.f.regions(); ++j) {
            point_rows.push_back(p);
            region_rows.push_back(j);
        }
    const auto n = point_rows.size();
    DeviceBuffer d_points(n * 8), d_regions(n * 8), values(n * 8), valid(n);
    // Copies run on the producer stream: a pageable cudaMemcpy runs on the
    // legacy stream, which does not order the non-blocking producer stream.
    check_cuda(cudaMemcpyAsync(d_points.pointer, point_rows.data(), n * 8, cudaMemcpyHostToDevice, s.stream),
               "copy");
    check_cuda(cudaMemcpyAsync(d_regions.pointer, region_rows.data(), n * 8, cudaMemcpyHostToDevice, s.stream),
               "copy");
    Distances out;
    for (int order = 0; order < 2; ++order) {
        auto request = descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
        request.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR;
        request.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;
        request.count = n;
        request.left_rows = static_cast<const uint64_t*>(order ? d_regions.pointer : d_points.pointer);
        request.right_rows = static_cast<const uint64_t*>(order ? d_points.pointer : d_regions.pointer);
        request.left_rows_bytes = request.right_rows_bytes = n * 8;
        request.values = values.pointer;
        request.values_bytes = n * 8;
        request.valid = static_cast<uint8_t*>(valid.pointer);
        request.valid_bytes = n;
        request.cuda_context = s.native;
        request.producer_stream = reinterpret_cast<CUstream>(s.stream);
        request.device_ordinal = s.ordinal;
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_measure_distance_pairs_device(s.owner.get(),
                                                  order ? s.regions.get() : s.points.get(),
                                                  order ? s.points.get() : s.regions.get(),
                                                  &request, nullptr, &d),
              d);
        std::vector<double> got(n);
        std::vector<uint8_t> defined(n);
        check_cuda(cudaMemcpyAsync(got.data(), values.pointer, n * 8, cudaMemcpyDeviceToHost, s.stream), "copy");
        check_cuda(cudaMemcpyAsync(defined.data(), valid.pointer, n, cudaMemcpyDeviceToHost, s.stream), "copy");
        check_cuda(cudaStreamSynchronize(s.stream), "sync");
        for (uint64_t k = 0; k < n; ++k)
            out[{s.ids[point_rows[k]], region_rows[k]}][order] =
                defined[k] ? std::optional<uint64_t>(bits_of(got[k])) : std::nullopt;
    }
    return out;
}

// The measured ST_Distance of every pair, both orders, against the owed one:
// cross-path identity, bit for bit.
void distances(Scene& s, Grader& g) {
    for (const auto& [key, got] : measure(s))
        for (int order = 0; order < 2; ++order) {
            const auto want = s.f.distance.count(key) ? s.f.distance.at(key)[order] : std::nullopt;
            const auto actual = got[order];
            g.equal(actual.has_value() == want.has_value() && (!actual || same_bits(*actual, *want)), true,
                    "distance order " + std::to_string(order) + " " + name(key.first, key.second) +
                        " got " + shown(actual) + " owed " + shown(want));
        }
}

// The answers contracts/distance-pairs.md owes on the fixture, from one
// measurement of the ST_Distance accumulator graded against the reference:
// - a NULL or EMPTY operand: the reference's NULL, exactly;
// - a Point with a NaN coordinate: NULL; with an infinite one and no NaN:
//   +0 when IEEE-equal to a vertex of the region, else NULL;
// - a finite Point: within `2^-45 S + 2^-510` of the reference's value (S
//   the pair's largest coordinate magnitude, NULL counting as FLT_MAX), NULL
//   exactly where the reference's is while that band is below FLT_MAX, and +0
//   exactly when the exact oracle has the Point and the region meet. Beyond
//   it (S above about 2^173) a candidate's rounding can cross the sentinel.
// Returns `reference` with ST_Distance the measured bits and every ST_DWithin
// answer of a pair of nonempty operands `radius >=` the accumulator (FLT_MAX
// where NULL). Region coordinates must be finite: proximity providers refuse
// a non-finite ring coordinate before evaluation.
Fixture owed_proximity(const Fixture& reference, Grader& g) {
    Scene s(reference, uint64_t(1) << 20, false, g);
    const auto measured = measure(s);
    Fixture owed = reference;
    uint64_t moved_values = 0, moved_nonfinite = 0, moved_answers = 0;
    for (const auto& [key, got] : measured) {
        const auto [i, j] = key;
        const double px = reference.point_xy[2 * i], py = reference.point_xy[2 * i + 1];
        const bool nonempty = reference.point_states[i] == CUGEO_GEOMETRY_CUDA_NONEMPTY &&
                              reference.region_states[j] == CUGEO_GEOMETRY_CUDA_NONEMPTY;
        std::vector<exact_distance::Part> region;
        bool on_vertex = false;
        double scale = std::fmax(std::isfinite(px) ? std::fabs(px) : 0.,
                                 std::isfinite(py) ? std::fabs(py) : 0.);
        if (reference.rings.count(j))
            for (const auto& part : reference.rings.at(j)) {
                exact_distance::Part exact{exact_distance::Part::polygon, {}};
                for (const auto& ring : part) {
                    exact.rings.emplace_back();
                    for (const auto& [x, y] : ring) {
                        expect(std::isfinite(x) && std::isfinite(y), "non-finite region vertex");
                        scale = std::fmax(scale, std::fmax(std::fabs(x), std::fabs(y)));
                        on_vertex = on_vertex || (x == px && y == py);
                        exact.rings.back().push_back({x, y});
                    }
                }
                if (!exact.rings.empty() && !exact.rings[0].empty()) region.push_back(std::move(exact));
            }
        for (int order = 0; order < 2; ++order) {
            const auto want = reference.distance.count(key) ? reference.distance.at(key)[order] : std::nullopt;
            const auto actual = got[order];
            const auto at = "measured distance order " + std::to_string(order) + " " + name(i, j) +
                            " got " + shown(actual) + " reference " + shown(want);
            const auto same = [](std::optional<uint64_t> a, std::optional<uint64_t> b) {
                return a.has_value() == b.has_value() && (!a || same_bits(*a, *b));
            };
            if (!nonempty) {
                g.equal(same(actual, want), true, at);
            } else if (!std::isfinite(px) || !std::isfinite(py)) {
                const bool zero = on_vertex && !std::isnan(px) && !std::isnan(py);
                g.equal(same(actual, zero ? std::optional<uint64_t>(0) : std::nullopt), true, at);
                moved_nonfinite += !same(actual, want);
            } else {
                double value = double(FLT_MAX), wanted = double(FLT_MAX);
                if (actual) std::memcpy(&value, &*actual, 8);
                if (want) std::memcpy(&wanted, &*want, 8);
                const bool meet = exact_distance::rows_meet(
                    {exact_distance::Part{exact_distance::Part::point, {{{px, py}}}}}, region);
                const double band = exact_distance::reference_band(scale);
                g.equal((band >= double(FLT_MAX) || actual.has_value() == want.has_value()) &&
                            std::fabs(value - wanted) <= band &&
                            (actual && value == 0. && !std::signbit(value)) == meet,
                        true, at);
                moved_values += !same(actual, want);
            }
            owed.distance[key][order] = actual;
            if (!nonempty) continue;
            double accumulator = double(FLT_MAX);
            if (actual) std::memcpy(&accumulator, &*actual, 8);
            for (size_t r = 0; r < std::size(kRadii); ++r) {
                auto& answer = owed.within.at(key)[2 * r + order];
                if (answer < 0) continue;
                const int8_t contract = kRadii[r] >= accumulator;
                moved_answers += answer != contract;
                answer = contract;
            }
        }
    }
    std::cout << "owed proximity answers differing from the reference: " << moved_values
              << " ST_Distance values of finite Points (within the band), " << moved_nonfinite
              << " of non-finite Points, " << moved_answers << " ST_DWithin answers\n";
    return owed;
}

// The fixed-k nearest cursor over the index of every region: per Point, the
// owed non-NULL ST_Distance(point, region) ranked by distance then region row
// (contracts/point-region-nearest.md), its first k.
void nearest(Scene& s, Grader& g) {
    for (const uint64_t k : {uint64_t(1), uint64_t(3), s.f.regions()}) {
        auto request = descriptor<cugeo_geometry_cuda_point_region_nearest_request>();
        request.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
        request.first_query = 0;
        request.query_count = s.ids.size();
        request.k = k;
        request.expected_query_identity = s.identity(s.points);
        request.expected_region_identity = info(s.prepared).region_identity;
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_point_region_nearest_cursor* raw_cursor = nullptr;
        check(cugeo_geometry_cuda_point_region_nearest_cursor_create(s.owner.get(), s.points.get(),
                                                       s.prepared.get(), &request, &raw_cursor,
                                                       nullptr, &d),
              d);
        std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> got;
        for (;;) {
            cugeo_geometry_cuda_result* raw = nullptr;
            check(cugeo_geometry_cuda_point_region_nearest_cursor_next(raw_cursor, 1 << 12, &raw, nullptr, &d), d);
            result page(raw);
            const auto length = info(page).length;
            std::vector<uint64_t> q(length), t(length);
            std::vector<double> dist(length);
            check(cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(page.get(), q.data(), t.data(),
                                                                    dist.data(), length, &d),
                  d);
            for (uint64_t r = 0; r < length; ++r) got.emplace_back(q[r], t[r], bits_of(dist[r]));
            auto cursor_info = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
            check(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(raw_cursor, &cursor_info, &d), d);
            if (cursor_info.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) break;
        }
        cugeo_geometry_cuda_point_region_nearest_cursor_release(raw_cursor);
        std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> want;
        for (uint64_t p = 0; p < s.ids.size(); ++p) {
            const auto i = s.ids[p];
            if (s.f.point_states[i] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
            std::vector<std::tuple<double, uint64_t, uint64_t>> ranked;
            for (uint64_t j = 0; j < s.f.regions(); ++j) {
                const auto key = std::make_pair(i, j);
                if (!s.f.distance.count(key) || !s.f.distance.at(key)[0]) continue;
                const uint64_t b = *s.f.distance.at(key)[0];
                double v;
                std::memcpy(&v, &b, 8);
                ranked.emplace_back(v, j, b);
            }
            std::sort(ranked.begin(), ranked.end());
            for (uint64_t r = 0; r < ranked.size() && r < k; ++r)
                want.emplace_back(p, std::get<1>(ranked[r]), std::get<2>(ranked[r]));
        }
        ++g.checks;
        if (got != want) {
            std::string detail;
            for (const auto& [q, t, b] : got)
                if (std::find(want.begin(), want.end(), std::make_tuple(q, t, b)) == want.end())
                    detail += " extra(" + std::to_string(q) + "," + std::to_string(t) + ")";
            for (const auto& [q, t, b] : want)
                if (std::find(got.begin(), got.end(), std::make_tuple(q, t, b)) == got.end())
                    detail += " missing(" + std::to_string(q) + "," + std::to_string(t) + ")";
            g.fail("nearest k " + std::to_string(k) + ":" + detail);
        }
    }
}

std::string shown_bits(uint8_t defined, uint64_t bits) {
    char text[24];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(bits));
    return defined ? text : "NULL";
}

// cugeo_geometry_cuda_geometry_derive_device over `input`: BUFFER at distance 1 with eight
// segments per quadrant, CENTROID, ENVELOPE or CONVEX_HULL; `selected` is a
// device mask or null.
cugeo_geometry_cuda_status derive(Scene& s, const geometry& input, uint32_t operation, const uint8_t* selected,
                    uint64_t rows, geometry& out, cugeo_geometry_cuda_diagnostic& d) {
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
    request.operation = operation;
    if (operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER) {
        request.distance = 1;
        request.quadrant_segments = 8;
    }
    request.identity = s.identity(input);
    request.cuda_context = s.native;
    request.device_ordinal = s.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(s.stream);
    request.selected = selected;
    request.selected_bytes = selected ? rows : 0;
    cugeo_geometry_cuda_geometry* raw = nullptr;
    const auto status = cugeo_geometry_cuda_geometry_derive_device(s.owner.get(), input.get(), &request, &raw, nullptr, &d);
    out = geometry(raw);
    return status;
}

// cugeo_geometry_cuda_geometry_measure_device (ST_NPoints, ST_Area, ST_Length and the box
// ordinates) and cugeo_geometry_cuda_geometry_derive_device CENTROID of every Point: the
// reference's values (cuda_interop/geometry_operations.h).
void point_functions(Scene& s, Grader& g) {
    const auto n = s.ids.size();
    DeviceBuffer values(n * 8), valid(n);
    std::vector<uint8_t> defined(n);
    const auto measure = [&](uint32_t kind, uint64_t width) {
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
        request.measure = kind;
        request.values = values.pointer;
        request.values_bytes = n * width;
        request.valid = static_cast<uint8_t*>(valid.pointer);
        request.valid_bytes = n;
        request.cuda_context = s.native;
        request.producer_stream = reinterpret_cast<CUstream>(s.stream);
        request.device_ordinal = s.ordinal;
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_geometry_measure_device(s.owner.get(), s.points.get(), &request, nullptr, &d), d);
        std::vector<uint8_t> bytes(n * width);
        check_cuda(cudaMemcpy(bytes.data(), values.pointer, n * width, cudaMemcpyDeviceToHost), "copy");
        check_cuda(cudaMemcpy(defined.data(), valid.pointer, n, cudaMemcpyDeviceToHost), "copy");
        return bytes;
    };
    auto bytes = measure(CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, 4);
    for (uint64_t p = 0; p < n; ++p) {
        int32_t got;
        std::memcpy(&got, bytes.data() + 4 * p, 4);
        const auto i = s.ids[p];
        g.equal(defined[p] ? std::optional<int64_t>(got) : std::nullopt, s.f.npoints[i],
                "NPoints of Point " + std::to_string(i));
    }
    constexpr uint32_t kMeasures[] = {CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_LENGTH,
                                      CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMIN, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_YMIN,
                                      CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMAX, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_YMAX};
    for (int k = 0; k < 6; ++k) {
        bytes = measure(kMeasures[k], 8);
        for (uint64_t p = 0; p < n; ++p) {
            uint64_t got;
            std::memcpy(&got, bytes.data() + 8 * p, 8);
            const auto i = s.ids[p];
            const auto& want = s.f.measures[i][k];
            g.equal(defined[p] ? want && same_bits(got, *want) : !want, true,
                    "measure " + std::to_string(kMeasures[k]) + " of Point " + std::to_string(i) + " got " +
                        shown_bits(defined[p], got) + " reference " + shown_bits(bool(want), want.value_or(0)));
        }
    }
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    geometry centroid;
    check(derive(s, s.points, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID, nullptr, n, centroid, d), d);
    auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo_geometry_cuda_device_lease* lease = nullptr;
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(centroid.get(), reinterpret_cast<CUstream>(s.stream), &view, &lease,
                                               &d),
          d);
    const auto& out = view.geometry;
    expect(out.kind == CUGEO_GEOMETRY_CUDA_POINT && out.rows == n, "centroid of Points layout");
    std::vector<double> xy(out.coordinates_bytes / 8);
    std::vector<uint8_t> states(n);
    check_cuda(cudaMemcpyAsync(xy.data(), out.coordinates, out.coordinates_bytes, cudaMemcpyDeviceToHost, s.stream),
               "centroid copy");
    check_cuda(cudaMemcpyAsync(states.data(), out.states, n, cudaMemcpyDeviceToHost, s.stream), "centroid copy");
    check_cuda(cudaStreamSynchronize(s.stream), "centroid sync");
    check(cugeo_geometry_cuda_device_lease_release(lease, &d), d);
    const auto stride = out.coordinate_stride_bytes / 8;
    for (uint64_t p = 0; p < n; ++p) {
        const auto i = s.ids[p];
        g.equal(states[p], s.f.centroid_states[i], "ST_Centroid state of Point " + std::to_string(i));
        if (states[p] != CUGEO_GEOMETRY_CUDA_NONEMPTY || s.f.centroid_states[i] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
        g.equal(same_bits(bits_of(xy[stride * p]), bits_of(s.f.centroid_xy[2 * i])) &&
                    same_bits(bits_of(xy[stride * p + 1]), bits_of(s.f.centroid_xy[2 * i + 1])),
                true, "ST_Centroid of Point " + std::to_string(i) + " is not the reference's");
    }
}

// Region XY must be finite. SQL spatial extension 3.6.4 reads all-NaN XY
// as EMPTY; other present non-finite Points have no region representation.
void region_row_refusals(Scene& s, Grader& g) {
    std::vector<uint64_t> finite;
    for (uint64_t i = 0; i < s.f.points() && finite.size() < 4; ++i)
        if (s.f.finite(i)) finite.push_back(i);
    // Inputs are written on s.stream, which every call waits for; each lives
    // in its own allocation until the call has returned.
    const auto device = [&](const void* host, size_t bytes) {
        auto out = std::make_unique<DeviceBuffer>(bytes);
        check_cuda(cudaMemcpyAsync(out->pointer, host, bytes, cudaMemcpyHostToDevice, s.stream), "input copy");
        return out;
    };
    for (uint64_t i = 0; i <= s.f.points(); ++i) {
        const bool control = i == s.f.points();
        if (!control && (s.f.point_states[i] != CUGEO_GEOMETRY_CUDA_NONEMPTY || s.f.finite(i))) continue;
        auto rows = finite;
        if (!control) rows.push_back(i);
        const uint64_t n = rows.size(), last = n - 1;
        Owned storage;
        const auto column = upload(s.owner, point_desc(storage, s.f, rows, 0x6006));
        const auto label = control ? std::string("finite Points") : "Point " + std::to_string(i);
        const auto graded = [&](bool refused, cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& d,
                                const std::string& what, const std::string& names) {
            ++g.checks;
            const auto context = what + " over " + label + ": status " + std::to_string(status) + " " + d.message;
            if (!refused) {
                if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) g.fail(context);
            } else if (status != CUGEO_GEOMETRY_CUDA_UNSUPPORTED) {
                g.fail(context + " (expected CUGEO_GEOMETRY_CUDA_UNSUPPORTED)");
            } else if (std::string(d.message).find(names) == std::string::npos) {
                g.fail(context + " (does not name " + names + ")");
            }
        };
        const auto row = "row " + std::to_string(last);
        {
            auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
            cugeo_geometry_cuda_index* raw = nullptr;
            const auto status = row_ordinal_index::prepare(s.owner.get(), column.get(), &raw, nullptr, &d);
            if (raw) cugeo_geometry_cuda_index_release(raw);
            graded(!control, status, d, "cugeo_geometry_cuda_index_prepare", "Point " + row);
        }
        for (const bool all : {true, false}) {
            std::vector<uint64_t> chosen(all ? n : n - 1);
            for (uint64_t k = 0; k < chosen.size(); ++k) chosen[k] = k;
            const auto device_rows = device(chosen.data(), chosen.size() * 8);
            auto selection = descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
            selection.count = chosen.size();
            selection.rows = static_cast<const uint64_t*>(device_rows->pointer);
            selection.rows_bytes = chosen.size() * 8;
            selection.cuda_context = s.native;
            selection.producer_stream = reinterpret_cast<CUstream>(s.stream);
            selection.device_ordinal = s.ordinal;
            auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
            cugeo_geometry_cuda_result* raw_mask = nullptr;
            check(cugeo_geometry_cuda_region_selection_create_device(s.owner.get(), column.get(), &selection, &raw_mask, nullptr,
                                                       &d),
                  d);
            const result selected(raw_mask);
            cugeo_geometry_cuda_index* raw = nullptr;
            const auto status = row_ordinal_index::prepare_selected(s.owner.get(), column.get(), selected.get(), &raw,
                                                                    nullptr, nullptr, &d);
            if (raw) cugeo_geometry_cuda_index_release(raw);
            graded(!control && all, status, d,
                   std::string("cugeo_geometry_cuda_index_prepare_selected of ") + (all ? "every row" : "the finite rows"),
                   "Point " + row);
        }
        {
            auto request = descriptor<cugeo_geometry_cuda_point_region_request>();
            request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
            request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
            std::vector<uint64_t> targets(n);
            for (uint64_t k = 0; k < n; ++k) targets[k] = k;
            request.targets = targets.data();
            request.target_count = n;
            auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
            cugeo_geometry_cuda_result* raw = nullptr;
            const auto status =
                cugeo_geometry_cuda_evaluate_point_region(s.owner.get(), column.get(), column.get(), &request, &raw, nullptr, &d);
            const result answered(raw);
            graded(!control, status, d, "cugeo_geometry_cuda_evaluate_point_region with Point regions", "Point " + row);
        }
        {
            std::vector<uint64_t> chosen(n);
            for (uint64_t k = 0; k < n; ++k) chosen[k] = k;
            const auto device_rows = device(chosen.data(), n * 8);
            auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
            request.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
            request.count = n;
            request.rows = static_cast<const uint64_t*>(device_rows->pointer);
            request.rows_bytes = n * 8;
            request.identity = s.identity(column);
            request.cuda_context = s.native;
            request.producer_stream = reinterpret_cast<CUstream>(s.stream);
            request.device_ordinal = s.ordinal;
            cugeo_geometry_cuda_geometry* source = column.get();
            cugeo_geometry_cuda_geometry* raw = nullptr;
            auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
            const auto status = cugeo_geometry_cuda_geometry_gather_device(s.owner.get(), &source, 1, &request, &raw, nullptr, &d);
            const geometry gathered(raw);
            const bool empty = !control && std::isnan(s.f.point_xy[2 * i]) && std::isnan(s.f.point_xy[2 * i + 1]);
            graded(!control && !empty, status, d, "region-layout gather", "position " + std::to_string(last));
            if (empty && status == CUGEO_GEOMETRY_CUDA_SUCCESS) {
                auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
                cugeo_geometry_cuda_device_lease* lease = nullptr;
                check(cugeo_geometry_cuda_geometry_borrow_storage_device(gathered.get(), reinterpret_cast<CUstream>(s.stream),
                                                           &view, &lease, &d),
                      d);
                const auto& out = view.geometry;
                uint8_t state = 0, family = 0;
                check_cuda(cudaMemcpyAsync(&state, out.states + last, 1, cudaMemcpyDeviceToHost, s.stream),
                           "gathered state copy");
                check_cuda(cudaMemcpyAsync(&family, out.families + last, 1, cudaMemcpyDeviceToHost, s.stream),
                           "gathered family copy");
                check_cuda(cudaStreamSynchronize(s.stream), "gathered sync");
                check(cugeo_geometry_cuda_device_lease_release(lease, &d), d);
                g.equal(out.kind, uint32_t(CUGEO_GEOMETRY_CUDA_REGION), "region-layout gather kind over " + label);
                g.equal(state, uint8_t(CUGEO_GEOMETRY_CUDA_EMPTY), "region-layout gather state over " + label);
                g.equal(family, uint8_t(1), "region-layout gather family over " + label);
            }
        }
        for (const auto operation : {CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_ENVELOPE, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER,
                                     CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL}) {
            const auto what = std::string(operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_ENVELOPE ? "ENVELOPE"
                                          : operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER ? "BUFFER"
                                                                                      : "CONVEX_HULL");
            for (const bool all : {true, false}) {
                std::vector<uint8_t> selected(n, 1);
                selected[last] = all;
                const auto mask = device(selected.data(), n);
                auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
                geometry derived;
                const auto status = derive(s, column, operation, static_cast<const uint8_t*>(mask->pointer), n,
                                           derived, d);
                graded(!control && all, status, d, what + (all ? " of every row" : " of the finite rows"), row);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        expect(argc == 3, "usage: nonfinite_points <nonfinite_points_postgis.tsv> <divergences.tsv>");
        auto reference = load(argv[1]);
        apply_divergences(reference, argv[2]);
        Grader g;
        g.scene = "measured: ";
        const auto f = owed_proximity(reference, g);
        for (const uint64_t work : {uint64_t(1), uint64_t(1) << 20})
            for (const bool derived : {false, true}) {
                g.scene = std::string(derived ? "derived" : "uploaded") + " work " + std::to_string(work) + ": ";
                Scene s(f, work, derived, g);
                const auto stage = [&](const char* name, void (*run)(Scene&, Grader&)) {
                    try {
                        run(s, g);
                    } catch (const std::exception& error) {
                        throw std::runtime_error(g.scene + name + ": " + error.what());
                    }
                };
                if (!derived) stage("pair entries", pair_entries);
                stage("prepared topology", prepared_topology);
                stage("classification", classification);
                stage("reduction", reduction);
                stage("scalar region", scalar_region);
                stage("DWithin pairs", dwithin_pairs);
                stage("DWithin cursor", dwithin_cursor);
                stage("distances", distances);
                stage("nearest", nearest);
                stage("Point functions", point_functions);
                if (!derived) stage("region row refusals", region_row_refusals);
            }
        for (const auto& failure : g.failures) std::cerr << "FAIL " << failure << "\n";
        expect(g.failures.empty(), std::to_string(g.failures.size()) + " of " +
                                       std::to_string(g.checks) + " checks differ from the reference");
        std::cout << "sdk nonfinite_points: " << g.checks << " checks over " << f.points()
                  << " Points (" << f.sources.size() << " derived) and " << f.regions() << " regions\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "sdk nonfinite_points: " << error.what() << "\n";
        return 1;
    }
}

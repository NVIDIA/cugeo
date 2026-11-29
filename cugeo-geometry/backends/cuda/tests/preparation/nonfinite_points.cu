// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Captured non-finite Point answers: fixtures/nonfinite-points/nonfinite_points_postgis.tsv,
// with the exact answer of fixtures/point-region-exact/divergences.tsv where it
// differs: a finite Point against a region whose orientation products overflow,
// which the reference answers by that overflowed arithmetic.
#include "runtime/query_internal.h"
#include "device/point_region.h"
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
uint64_t checks = 0;
void expect(bool value, const std::string& why) {
    ++checks;
    if (!value) throw std::runtime_error(why);
}
void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void runtime(int status, const char* what) {
    if (status) throw std::runtime_error(std::string(what) + " (" + std::to_string(status) + "): " + cugeo_geometry_cuda_rt_query_error());
}

enum Answer : uint8_t { False, True, Null };
constexpr unsigned kAnswers = 12;
constexpr uint32_t kOperations[6] = {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN,
                                     CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_TOUCHES};
constexpr cugeo_geometry_cuda_rt_identity kIdentity{7, 0, 7, 0, 0, 4326};

double bits(const std::string& hex) {
    const uint64_t value = std::stoull(hex, nullptr, 16);
    double out;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}
uint8_t state(const std::string& text) {
    if (text == "NULL") return CUGEO_GEOMETRY_CUDA_NULL;
    if (text == "EMPTY") return CUGEO_GEOMETRY_CUDA_EMPTY;
    expect(text == "NONEMPTY", "unknown fixture state " + text);
    return CUGEO_GEOMETRY_CUDA_NONEMPTY;
}
Answer answer(const std::string& text) {
    expect(text == "t" || text == "f" || text == "NULL", "unknown fixture answer " + text);
    return text == "t" ? True : text == "f" ? False : Null;
}
// A group key as the runtime reports it: (validity, key).
using Key = std::pair<uint8_t, int64_t>;
Key key(const std::string& text) { return text == "NULL" ? Key{0, 0} : Key{1, std::stoll(text)}; }

struct Fixture {
    std::vector<double> point_xy;
    std::vector<uint8_t> point_states, point_dimensions;
    std::vector<bool> finite;
    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    std::vector<uint8_t> states, families, dimensions, key_valid;
    std::vector<int64_t> keys;
    std::vector<std::array<Answer, kAnswers>> answers;  // [point * regions + region]
    std::map<Key, int64_t> counts[2];                     // point_region, region_point

    uint64_t points() const { return point_states.size(); }
    uint64_t regions() const { return states.size(); }
    cugeo_geometry_cuda_rt_zones zones() const {
        return {coordinates.data(), row_parts.data(), part_rings.data(), ring_coordinates.data(),
                states.data(), families.data(), dimensions.data(), keys.data(), key_valid.data(),
                regions(), part_rings.size() - 1, ring_coordinates.size() - 1, coordinates.size() / 4,
                kIdentity};
    }
};

Fixture load(const char* path) {
    std::ifstream in(path);
    expect(bool(in), std::string("cannot open ") + path);
    Fixture f;
    // vertices[region][part][ring] lists the ring's XY.
    std::vector<std::vector<std::vector<std::vector<double>>>> vertices;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> field;
        std::stringstream split(line);
        for (std::string item; std::getline(split, item, '\t');) field.push_back(item);
        const auto& kind = field.at(0);
        if (kind == "point") {
            expect(std::stoull(field.at(1)) == f.points(), "point lines out of order");
            const auto s = state(field.at(2));
            const double x = s == CUGEO_GEOMETRY_CUDA_NONEMPTY ? bits(field.at(3)) : NAN;
            const double y = s == CUGEO_GEOMETRY_CUDA_NONEMPTY ? bits(field.at(4)) : NAN;
            f.point_xy.insert(f.point_xy.end(), {x, y, 0, 0});
            f.point_states.push_back(s);
            f.point_dimensions.push_back(0);
            f.finite.push_back(s == CUGEO_GEOMETRY_CUDA_NONEMPTY && std::isfinite(x) && std::isfinite(y));
        } else if (kind == "region") {
            expect(std::stoull(field.at(1)) == f.regions(), "region lines out of order");
            f.states.push_back(state(field.at(2)));
            f.families.push_back(uint8_t(std::stoul(field.at(3))));
            f.dimensions.push_back(0);
            const auto k = key(field.at(4));
            f.key_valid.push_back(k.first);
            f.keys.push_back(k.second);
            vertices.emplace_back();
        } else if (kind == "vertex") {
            auto& region = vertices.at(std::stoull(field.at(1)));
            const auto part = std::stoull(field.at(2)), ring = std::stoull(field.at(3));
            if (region.size() <= part) region.resize(part + 1);
            if (region[part].size() <= ring) region[part].resize(ring + 1);
            region[part][ring].push_back(bits(field.at(4)));
            region[part][ring].push_back(bits(field.at(5)));
        } else if (kind == "pair") {
            const auto i = std::stoull(field.at(1)), j = std::stoull(field.at(2));
            expect(i * f.regions() + j == f.answers.size() && field.size() == 3 + kAnswers,
                   "pair lines out of order or short");
            std::array<Answer, kAnswers> row{};
            for (unsigned a = 0; a < kAnswers; ++a) row[a] = answer(field[3 + a]);
            f.answers.push_back(row);
        } else if (kind == "count") {
            const unsigned order = field.at(1) == "region_point";
            expect(order || field.at(1) == "point_region", "unknown count order");
            f.counts[order][key(field.at(2))] = std::stoll(field.at(3));
        } else if (kind != "dwithin" && kind != "distance" && kind != "source" && kind != "defect" && kind != "measure" &&
                   kind != "centroid") {
            expect(false, "unknown fixture line " + kind);
        }
    }
    for (const auto& region : vertices) {
        for (const auto& part : region) {
            for (const auto& ring : part) {
                for (size_t v = 0; v < ring.size(); v += 2)
                    f.coordinates.insert(f.coordinates.end(), {ring[v], ring[v + 1], 0, 0});
                f.ring_coordinates.push_back(f.coordinates.size() / 4);
            }
            f.part_rings.push_back(f.ring_coordinates.size() - 1);
        }
        f.row_parts.push_back(f.part_rings.size() - 1);
    }
    expect(f.points() && f.regions() && f.answers.size() == f.points() * f.regions(),
           "fixture lacks Points, regions or a pair");
    bool nonfinite = false;
    for (uint64_t i = 0; i < f.points(); ++i)
        nonfinite |= f.point_states[i] == CUGEO_GEOMETRY_CUDA_NONEMPTY && !f.finite[i];
    expect(nonfinite && !f.counts[0].empty(), "fixture lacks a non-finite Point or a count");
    return f;
}

// The grouped counts of f's Intersects answers: per region key, the pairs
// answered true; groups without one are absent.
std::map<Key, int64_t> intersects_counts(const Fixture& f, unsigned order) {
    std::map<Key, int64_t> out;
    for (uint64_t k = 0; k < f.answers.size(); ++k) {
        const auto j = k % f.regions();
        if (f.answers[k][order] == True) ++out[{f.key_valid[j], f.key_valid[j] ? f.keys[j] : 0}];
    }
    return out;
}

// Replaces each stored answer that `path` lists for the nonfinite corpus
// (corpus, Point,region, answer column, reference answer, exact answer) by its
// exact answer, and the grouped counts by those of the replaced Intersects
// answers, which the stored counts must equal before.
void apply_divergences(Fixture& f, const char* path) {
    for (const unsigned order : {0u, 1u})
        expect(intersects_counts(f, order) == f.counts[order], "stored counts are not the stored Intersects groups");
    std::ifstream in(path);
    expect(bool(in), std::string("cannot open ") + path);
    uint64_t applied = 0;
    for (std::string line; std::getline(in, line);) {
        std::istringstream fields(line);
        std::string corpus, pair;
        int column = -1, reference = -1, exact = -1;
        expect(bool(fields >> corpus), "malformed divergence " + line);
        if (corpus.find("nonfinite_points_postgis.tsv") == std::string::npos) continue;
        expect(bool(fields >> pair >> column >> reference >> exact), "malformed divergence " + line);
        const auto comma = pair.find(',');
        const uint64_t i = std::stoull(pair.substr(0, comma)), j = std::stoull(pair.substr(comma + 1));
        auto& answer = f.answers.at(i * f.regions() + j).at(unsigned(column));
        expect(answer == Answer(reference), "divergence does not match the stored answer: " + line);
        answer = Answer(exact);
        ++applied;
    }
    expect(applied != 0, std::string("no divergence of the nonfinite corpus in ") + path);
    for (const unsigned order : {0u, 1u}) f.counts[order] = intersects_counts(f, order);
}

// Every (Point, region) pair as one row: row k pairs Point k / regions with
// region k % regions.
struct Pairs {
    std::vector<double> xy;
    std::vector<uint8_t> states, dimensions;
    std::vector<uint64_t> targets;
    explicit Pairs(const Fixture& f) {
        for (uint64_t i = 0; i < f.points(); ++i)
            for (uint64_t j = 0; j < f.regions(); ++j) {
                xy.insert(xy.end(), f.point_xy.begin() + 4 * i, f.point_xy.begin() + 4 * i + 4);
                states.push_back(f.point_states[i]);
                dimensions.push_back(f.point_dimensions[i]);
                targets.push_back(j);
            }
    }
    uint64_t rows() const { return targets.size(); }
    cugeo_geometry_cuda_rt_points points() const { return {xy.data(), states.data(), dimensions.data(), rows(), kIdentity}; }
};

template <class T>
struct Device {
    T* data = nullptr;
    Device(const std::vector<T>& host, cudaStream_t stream) : Device(host.size()) {
        if (!host.empty())
            check_cuda(cudaMemcpyAsync(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream),
                 "upload fixture");
    }
    explicit Device(size_t n) { check_cuda(cudaMalloc(&data, std::max<size_t>(n, 1) * sizeof(T)), "allocate"); }
    ~Device() { cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    std::vector<T> host(size_t n, cudaStream_t stream) const {
        std::vector<T> out(n);
        if (n) check_cuda(cudaMemcpyAsync(out.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost, stream), "download");
        check_cuda(cudaStreamSynchronize(stream), "download");
        return out;
    }
};

struct DeviceZones {
    Device<double> coordinates;
    Device<uint64_t> row_parts, part_rings, ring_coordinates;
    Device<uint8_t> states, families, dimensions, key_valid;
    Device<int64_t> keys;
    cugeo_geometry_cuda_rt_zones view;
    DeviceZones(const Fixture& f, cudaStream_t s)
        : coordinates(f.coordinates, s), row_parts(f.row_parts, s), part_rings(f.part_rings, s),
          ring_coordinates(f.ring_coordinates, s), states(f.states, s), families(f.families, s),
          dimensions(f.dimensions, s), key_valid(f.key_valid, s), keys(f.keys, s), view(f.zones()) {
        view.coordinates = coordinates.data; view.row_parts = row_parts.data;
        view.part_rings = part_rings.data; view.ring_coordinates = ring_coordinates.data;
        view.states = states.data; view.families = families.data; view.dimensions = dimensions.data;
        view.ids = keys.data; view.id_valid = key_valid.data;
    }
};
struct DevicePoints {
    Device<double> xy;
    Device<uint8_t> states, dimensions;
    cugeo_geometry_cuda_rt_points view;
    DevicePoints(const std::vector<double>& c, const std::vector<uint8_t>& s, const std::vector<uint8_t>& d,
                 cudaStream_t stream)
        : xy(c, stream), states(s, stream), dimensions(d, stream),
          view{xy.data, states.data, dimensions.data, s.size(), kIdentity} {}
};

std::string where(const Fixture& f, uint64_t row, const cugeo_geometry_cuda_rt_options& options, const char* mode) {
    const auto i = row / f.regions(), j = row % f.regions();
    return std::string(mode) + " Point " + std::to_string(i) + " region " + std::to_string(j) +
           " tile " + std::to_string(options.point_tile) + " work " + std::to_string(options.work_per_launch);
}

// cugeo_geometry_cuda_evaluate_pairs: SQL NULL where either operand is NULL, else the
// reference's ST_Intersects, which is the same in both operand orders.
void pairs_match(const Fixture& f, const std::vector<uint8_t>& values, const std::vector<uint8_t>& validity,
                 const cugeo_geometry_cuda_rt_options& options, const char* mode) {
    for (uint64_t k = 0; k < f.answers.size(); ++k) {
        const auto& row = f.answers[k];
        expect(row[0] == row[1], "reference Intersects differs by operand order at " + where(f, k, options, mode));
        const bool valid = row[0] != Null;
        expect(validity[k] == valid && (!valid || values[k] == (row[0] == True)),
               "pair Intersects differs from the reference at " + where(f, k, options, mode));
    }
}

// Grouped Intersects counts: the nonzero groups, as (validity, key) -> count.
void counts_match(const Fixture& f, const int64_t* ids, const uint8_t* valid, const int64_t* counts, uint64_t n,
                  const cugeo_geometry_cuda_rt_options& options, const char* mode) {
    std::map<Key, int64_t> actual;
    for (uint64_t g = 0; g < n; ++g) {
        const Key k{valid[g], valid[g] ? ids[g] : 0};
        expect(!actual.count(k), std::string(mode) + ": a group key repeats");
        actual[k] = counts[g];
    }
    const auto context = std::string(mode) + " tile " + std::to_string(options.point_tile) + " work " +
                         std::to_string(options.work_per_launch);
    expect(actual == f.counts[0], "grouped Intersects counts differ from the reference (point left), " + context);
    expect(actual == f.counts[1], "grouped Intersects counts differ from the reference (region left), " + context);
}

void host_pairs(const Fixture& f, const Pairs& pairs, const cugeo_geometry_cuda_rt_options& options) {
    const auto zones = f.zones();
    const auto points = pairs.points();
    std::vector<uint8_t> values(pairs.rows(), 2), validity(pairs.rows(), 2);
    cugeo_geometry_cuda_rt_query_stats stats{};
    runtime(cugeo_geometry_cuda_rt_intersects_pairs(&points, &zones, pairs.targets.data(), &options, values.data(),
                                      validity.data(), pairs.rows(), &stats),
            "host pair Intersects");
    pairs_match(f, values, validity, options, "host pairs");
}

void stream_pairs(const Fixture& f, const Pairs& pairs, const cugeo_geometry_cuda_rt_options& options, cudaStream_t stream) {
    DeviceZones zones(f, stream);
    DevicePoints points(pairs.xy, pairs.states, pairs.dimensions, stream);
    Device<uint64_t> targets(pairs.targets, stream);
    Device<uint8_t> values(pairs.rows()), validity(pairs.rows());
    cugeo_geometry_cuda_rt_query_stats stats{};
    uint64_t d2d = 0;
    runtime(cugeo_geometry_cuda_cpp_intersects_pairs_stream(&points.view, &zones.view, targets.data, &options, stream, nullptr,
                                              values.data, validity.data, pairs.rows(), &stats, &d2d),
            "stream pair Intersects");
    pairs_match(f, values.host(pairs.rows(), stream), validity.host(pairs.rows(), stream), options,
                "stream pairs");
}

using Session = std::unique_ptr<cugeo_geometry_cuda_rt_query_session, decltype(&cugeo_geometry_cuda_rt_release_zones)>;

void host_counts(const Fixture& f, const cugeo_geometry_cuda_rt_options& options) {
    const auto zones = f.zones();
    cugeo_geometry_cuda_rt_query_session* raw = nullptr;
    cugeo_geometry_cuda_rt_query_stats stats{};
    runtime(cugeo_geometry_cuda_rt_prepare_zones(&zones, &options, &raw, &stats), "host prepare");
    Session session(raw, cugeo_geometry_cuda_rt_release_zones);
    const cugeo_geometry_cuda_rt_points points{f.point_xy.data(), f.point_states.data(), f.point_dimensions.data(), f.points(),
                                 kIdentity};
    const auto capacity = f.regions() + 1;
    std::vector<int64_t> ids(capacity), counts(capacity);
    std::vector<uint8_t> valid(capacity);
    runtime(cugeo_geometry_cuda_rt_execute_counts(session.get(), &points, &zones.identity, &options, ids.data(), valid.data(),
                                    counts.data(), capacity, &stats),
            "host grouped counts");
    counts_match(f, ids.data(), valid.data(), counts.data(), stats.output_count, options, "host counts");
}

void stream_counts(const Fixture& f, const cugeo_geometry_cuda_rt_options& options, cudaStream_t stream) {
    DeviceZones zones(f, stream);
    DevicePoints points(f.point_xy, f.point_states, f.point_dimensions, stream);
    cugeo_geometry_cuda_rt_query_session* raw = nullptr;
    cugeo_geometry_cuda_rt_query_stats stats{};
    uint64_t d2d = 0;
    runtime(cugeo_geometry_cuda_rt_prepare_zones_stream(&zones.view, &options, stream, nullptr, &raw, &stats, &d2d),
            "stream prepare");
    Session session(raw, cugeo_geometry_cuda_rt_release_zones);
    const auto capacity = f.regions() + 1;
    Device<int64_t> ids(capacity), counts(capacity);
    Device<uint8_t> valid(capacity);
    Device<uint64_t> count(1);
    runtime(cugeo_geometry_cuda_cpp_execute_counts_dense_stream(session.get(), &points.view, &zones.view.identity, &options,
                                                  stream, nullptr, ids.data, valid.data, counts.data, count.data,
                                                  capacity, &stats, &d2d),
            "stream grouped counts");
    const auto n = count.host(1, stream)[0];
    expect(n <= capacity, "stream grouped count exceeds its capacity");
    const auto host_ids = ids.host(n, stream), host_counts = counts.host(n, stream);
    const auto host_valid = valid.host(n, stream);
    counts_match(f, host_ids.data(), host_valid.data(), host_counts.data(), n, options, "stream counts");
}

// Invalid descriptors, apart from the reference answers: a Point state past
// NONEMPTY or a dimension past XYZM fails the pair and grouped runtime with
// status 1 (runtime.h), whatever the Point's XY.
void invalid_points(const Fixture& f) {
    const cugeo_geometry_cuda_rt_options options{1ull << 30, 3, 32768};
    const auto zones = f.zones();
    cugeo_geometry_cuda_rt_query_session* raw = nullptr;
    cugeo_geometry_cuda_rt_query_stats stats{};
    runtime(cugeo_geometry_cuda_rt_prepare_zones(&zones, &options, &raw, &stats), "host prepare");
    Session session(raw, cugeo_geometry_cuda_rt_release_zones);
    const auto capacity = f.regions() + 1;
    std::vector<int64_t> ids(capacity), counts(capacity);
    std::vector<uint8_t> valid(capacity), values(f.points()), validity(f.points());
    const std::vector<uint64_t> targets(f.points(), 0);
    for (const bool dimension : {false, true}) {
        for (uint64_t i = 0; i < f.points(); i += f.points() - 1) {
            auto states = f.point_states;
            auto dimensions = f.point_dimensions;
            (dimension ? dimensions[i] : states[i]) = dimension ? CUGEO_GEOMETRY_CUDA_XYZM + 1 : CUGEO_GEOMETRY_CUDA_NONEMPTY + 1;
            const cugeo_geometry_cuda_rt_points points{f.point_xy.data(), states.data(), dimensions.data(), f.points(), kIdentity};
            const auto what = std::string(dimension ? "dimension" : "state") + " out of range at Point " +
                              std::to_string(i);
            expect(cugeo_geometry_cuda_rt_intersects_pairs(&points, &zones, targets.data(), &options, values.data(),
                                             validity.data(), f.points(), &stats) == 1,
                   "pair runtime accepts a " + what);
            expect(cugeo_geometry_cuda_rt_execute_counts(session.get(), &points, &zones.identity, &options, ids.data(),
                                           valid.data(), counts.data(), capacity, &stats) == 1,
                   "grouped runtime accepts a " + what);
        }
    }
}

// cugeo_geometry_cuda_evaluate_point_region's kernels for every operation and order.
void classification(const Fixture& f, const Pairs& pairs, uint64_t work, cudaStream_t stream) {
    DeviceZones zones(f, stream);
    DevicePoints points(pairs.xy, pairs.states, pairs.dimensions, stream);
    Device<uint64_t> regions(pairs.targets, stream);
    Device<uint8_t> state_bytes(pairs.rows() * cugeo_geometry_cuda_cpp_classification_state_bytes());
    Device<uint8_t> values(pairs.rows()), valid(pairs.rows());
    Device<cugeo_geometry_cuda_classification_control> control(1);
    const cugeo_geometry_cuda_pair_domain domain{0, 0, nullptr, regions.data};
    for (unsigned o = 0; o < 6; ++o) {
        for (uint32_t order : {uint32_t(CUGEO_GEOMETRY_CUDA_POINT_REGION), uint32_t(CUGEO_GEOMETRY_CUDA_REGION_POINT)}) {
            check_cuda(cudaError_t(cugeo_geometry_cuda_cpp_classification_start(&points.view, &zones.view, &domain, 0, pairs.rows(),
                                                            kOperations[o], order, state_bytes.data, values.data,
                                                            valid.data, control.data, stream)),
                 "classification start");
            for (;;) {
                check_cuda(cudaError_t(cugeo_geometry_cuda_cpp_classification_step(&points.view, &zones.view, 0, pairs.rows(), work,
                                                               kOperations[o], order, state_bytes.data,
                                                               values.data, control.data, stream)),
                     "classification step");
                if (!control.host(1, stream)[0].pending) break;
            }
            const auto host_values = values.host(pairs.rows(), stream), host_valid = valid.host(pairs.rows(), stream);
            expect(control.host(1, stream)[0].error_row == UINT64_MAX, "classification reported a CRS error");
            for (uint64_t k = 0; k < pairs.rows(); ++k) {
                const auto i = k / f.regions();
                const auto expected = f.answers[k][2 * o + order];
                const bool present = expected != Null;
                expect(host_valid[k] == present && (!present || host_values[k] == (expected == True)),
                       "classification operation " + std::to_string(kOperations[o]) + " order " +
                           std::to_string(order) + " work " + std::to_string(work) +
                           " differs from the reference at Point " + std::to_string(i) + " region " +
                           std::to_string(k % f.regions()));
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        expect(argc == 3, "usage: nonfinite_points <nonfinite_points_postgis.tsv> <divergences.tsv>");
        auto f = load(argv[1]);
        apply_divergences(f, argv[2]);
        const Pairs pairs(f);
        check_cuda(cudaSetDevice(0), "select device");
        check_cuda(cudaFree(nullptr), "create primary context");
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        for (const uint64_t tile : {uint64_t(1), uint64_t(3), pairs.rows()}) {
            for (const uint64_t work : {uint64_t(1), uint64_t(32768)}) {
                const cugeo_geometry_cuda_rt_options options{1ull << 30, tile, work};
                host_pairs(f, pairs, options);
                stream_pairs(f, pairs, options, stream);
                host_counts(f, options);
                stream_counts(f, options, stream);
            }
        }
        for (const uint64_t work : {uint64_t(1), uint64_t(32768)}) classification(f, pairs, work, stream);
        invalid_points(f);
        check_cuda(cudaStreamDestroy(stream), "destroy stream");
        std::cout << "nonfinite_points: " << checks << " checks over " << f.points() << " Points and "
                  << f.regions() << " regions\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "nonfinite_points: " << e.what() << "\n";
        return 1;
    }
}

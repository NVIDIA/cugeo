// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Host-side scalar-union observations and complete retained/supplement inventory.
// A caller supplies its own
// geometry snapshot and column SRID; no SDK runtime or unary entry point is used.

#include "tests/geometry/overlay_tolerance.hpp"
#include "tests/geometry/fixtures/unary-union-cases.hpp"
#include "cugeo/geometry/cuda/api.h"

#include <algorithm>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <array>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace unary_union_fixture {

using Point = std::array<double, 4>;
using Ring = std::vector<Point>;
using Polygon = std::vector<Ring>;

struct Geometry {
    int family = 0, srid = 0, zm = 0;
    bool null = false, empty = true;
    int members = 0;
    std::vector<Polygon> polygons;
    std::vector<Geometry> children;
    std::string sequence = "-";
};

inline uint64_t bits(double value) {
    uint64_t result;
    std::memcpy(&result, &value, sizeof result);
    return result;
}

inline std::string hex_bits(double value) {
    std::ostringstream out;
    out << std::hex << std::setw(16) << std::setfill('0') << bits(value);
    return out.str();
}

class Reader {
public:
    explicit Reader(const std::string& hex) {
        if (hex == "NULL") { null_ = true; return; }
        if (hex.empty() || hex.size() % 2) throw std::runtime_error("malformed EWKB hex");
        for (size_t i = 0; i < hex.size(); i += 2) {
            auto nibble = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                throw std::runtime_error("malformed EWKB hex");
            };
            bytes_.push_back(uint8_t((nibble(hex[i]) << 4) | nibble(hex[i + 1])));
        }
    }
    Geometry read() {
        if (null_) { Geometry value; value.null = true; value.sequence.clear(); return value; }
        Geometry value = geometry(0, 0, false);
        if (at_ != bytes_.size()) throw std::runtime_error("trailing EWKB bytes");
        return value;
    }

private:
    void need(size_t count) const {
        if (count > bytes_.size() - at_) throw std::runtime_error("truncated EWKB");
    }
    uint8_t byte() { need(1); return bytes_[at_++]; }
    uint64_t word(unsigned width, bool little) {
        need(width);
        uint64_t result = 0;
        for (unsigned k = 0; k < width; ++k) {
            unsigned index = little ? k : width - 1 - k;
            result |= uint64_t(bytes_[at_ + index]) << (8 * k);
        }
        at_ += width;
        return result;
    }
    Geometry geometry(int parent, int parent_zm, bool has_parent) {
        const auto endian = byte();
        if (endian > 1) throw std::runtime_error("malformed EWKB byte order");
        const bool little = endian == 1;
        const uint32_t kind = uint32_t(word(4, little));
        Geometry g;
        g.family = kind & 255;
        g.zm = ((kind & 0x80000000u) ? 2 : 0) | ((kind & 0x40000000u) ? 1 : 0);
        if ((kind & ~0xe00000ffu) || (g.family != 3 && g.family != 6 && g.family != 7) ||
            (has_parent && (g.zm != parent_zm || (parent == 6 && g.family != 3))))
            throw std::runtime_error("unexpected EWKB type or child axes");
        if (kind & 0x20000000u) g.srid = int(word(4, little));
        const auto count = word(4, little);
        if (g.family == 3) {
            if (count > (bytes_.size() - at_) / 4) throw std::runtime_error("truncated EWKB rings");
            Polygon polygon;
            std::string sequence;
            bool has_point = false;
            for (uint64_t r = 0; r < count; ++r) {
                const auto size = word(4, little);
                const unsigned dimensions = 2 + bool(g.zm & 2) + bool(g.zm & 1);
                if (size > (bytes_.size() - at_) / (dimensions * 8))
                    throw std::runtime_error("truncated EWKB coordinates");
                Ring ring;
                std::string ring_sequence;
                for (uint64_t p = 0; p < size; ++p) {
                    Point point{};
                    std::string point_sequence;
                    for (int slot : {0, 1, 2, 3}) {
                        if (slot == 2 && !(g.zm & 2)) continue;
                        if (slot == 3 && !(g.zm & 1)) continue;
                        uint64_t raw = word(8, little);
                        std::memcpy(&point[slot], &raw, 8);
                        if (!point_sequence.empty()) point_sequence += " ";
                        point_sequence += hex_bits(point[slot]);
                    }
                    if (!ring_sequence.empty()) ring_sequence += ",";
                    ring_sequence += point_sequence;
                    has_point = true;
                    ring.push_back(point);
                }
                if (r) sequence += ";";
                sequence += ring_sequence;
                polygon.push_back(std::move(ring));
            }
            g.empty = !has_point;
            g.members = g.empty ? 0 : 1;
            g.sequence = g.empty ? "-" : sequence;
            g.polygons.push_back(std::move(polygon));
        } else {
            if (count > (bytes_.size() - at_) / 9) throw std::runtime_error("truncated EWKB members");
            std::string sequence;
            g.empty = true;
            for (uint64_t i = 0; i < count; ++i) {
                auto child = geometry(g.family, g.zm, true);
                g.empty &= child.empty;
                if (i) sequence += "|";
                sequence += child.empty ? "EMPTY" : child.sequence;
                g.children.push_back(std::move(child));
            }
            g.members = g.family == 6 || !g.empty ? int(count) : 0;
            g.sequence = g.members ? sequence : "-";
        }
        return g;
    }
    std::vector<uint8_t> bytes_;
    size_t at_ = 0;
    bool null_ = false;
};

inline Geometry parse(const std::string& hex) { return Reader(hex).read(); }

inline std::string compare_model(const Geometry& g, const unary_union_cases::Model& model) {
    if (g.family != model.family || g.srid != model.srid || g.zm != model.zm ||
        g.empty != model.empty || g.members != model.members || g.sequence != model.sequence)
        return "EWKB differs from independently emitted typed/member/coordinate model";
    return "";
}

inline std::vector<buffer_fixture::Polygon> xy_polygons(const Geometry& g) {
    std::vector<buffer_fixture::Polygon> result;
    if (g.family == 3 && !g.empty) {
        buffer_fixture::Polygon polygon;
        for (const auto& ring : g.polygons.front()) {
            buffer_fixture::Ring xy;
            for (const auto& p : ring) xy.push_back({p[0], p[1]});
            polygon.push_back(std::move(xy));
        }
        result.push_back(std::move(polygon));
    }
    for (const auto& child : g.children) {
        auto polygons = xy_polygons(child);
        result.insert(result.end(), polygons.begin(), polygons.end());
    }
    return result;
}

enum class Expectation { bypass, success, unsupported };

inline Expectation bounded_expectation(const Geometry& input, bool selected) {
    if (!selected || input.null) return Expectation::bypass;
    return input.zm ? Expectation::unsupported : Expectation::success;
}

inline bool status_matches(Expectation expectation, cugeo_geometry_cuda_status status) {
    if (expectation == Expectation::bypass) return true;
    return status == (expectation == Expectation::unsupported ? CUGEO_GEOMETRY_CUDA_UNSUPPORTED : CUGEO_GEOMETRY_CUDA_SUCCESS);
}

inline bool same_sequence(const Geometry& a, const Geometry& b) {
    if (a.family != b.family || a.zm != b.zm || a.polygons.size() != b.polygons.size() ||
        a.children.size() != b.children.size()) return false;
    for (size_t p = 0; p < a.polygons.size(); ++p) {
        if (a.polygons[p].size() != b.polygons[p].size()) return false;
        for (size_t r = 0; r < a.polygons[p].size(); ++r) {
            if (a.polygons[p][r].size() != b.polygons[p][r].size()) return false;
            for (size_t v = 0; v < a.polygons[p][r].size(); ++v)
                for (int axis = 0; axis < 4; ++axis) {
                    if ((axis == 2 && !(a.zm & 2)) || (axis == 3 && !(a.zm & 1))) continue;
                    if (bits(a.polygons[p][r][v][axis]) != bits(b.polygons[p][r][v][axis]))
                        return false;
                }
        }
    }
    for (size_t i = 0; i < a.children.size(); ++i)
        if (!same_sequence(a.children[i], b.children[i])) return false;
    return true;
}

inline bool copied_xy_result(const Geometry& input, const Geometry& expected) {
    if (expected.zm) return false;
    return input.zm || (xy_polygons(input).size() == 1 &&
                        overlay_tolerance::identical(xy_polygons(input), xy_polygons(expected)));
}

// `snap_order`: the input's near-coincident vertices may be represented by
// other copies than the reference's (contracts/region-union.md, "Tolerance
// noder"), so every vertex compares as a computed one, within the paired
// retry's first tolerance S / 1e12 ("Operand-side union").
inline std::string compare_reference(const Geometry& expected, const Geometry& actual,
                                     int declared_srid, const Geometry& input,
                                     bool snap_order = false) {
    if (expected.null != actual.null) return "NULL state differs";
    if (expected.null) return "";
    if (expected.family != actual.family || expected.zm != actual.zm ||
        expected.empty != actual.empty || expected.members != actual.members)
        return "family, axes, EMPTY state or member count differs";
    if (expected.srid != declared_srid) return "declared SRID differs";
    if (expected.zm || copied_xy_result(input, expected)) {
        if (!same_sequence(expected, actual)) return "copied sequence or coordinate bits differ";
        return "";
    }
    overlay_tolerance::Operands operands;
    if (snap_order) {
        operands.add_scale(xy_polygons(input));
        operands.widen(operands.scale() / 1e12);
    } else
        operands.add(xy_polygons(input));
    return overlay_tolerance::compare_unordered(xy_polygons(expected), xy_polygons(actual), operands);
}

inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

inline std::vector<std::string> split(const std::string& text, char separator) {
    std::vector<std::string> parts;
    size_t start = 0;
    do {
        const auto end = text.find(separator, start);
        parts.push_back(text.substr(start, end - start));
        if (end == std::string::npos) break;
        start = end + 1;
    } while (true);
    return parts;
}

using Outcome = unary_union_cases::Outcome;

struct Observation {
    Geometry input, output;
    std::string name, sqlstate;
    Outcome outcome = Outcome::answer;
    bool snap_order = false;
};

// Supplement records answered by a tolerance retry whose clusters of
// near-coincident vertices cuGeo represents by other copies than the
// reference: same rings, each vertex within S / 1e12 of the reference's.
inline const std::set<std::string> snap_order_divergences{
    "floating-near-parallel-triangles",
    "floating-near-parallel-triangles-axis-exchanged",
    "floating-near-parallel-triangles-swapped",
    "floating-vertex-chain-2",
    "floating-vertex-chain-4",
    "floating-vertex-chain-5",
};

inline std::string compare_observation(const Observation& expected, Outcome outcome,
                                       const std::string& sqlstate, const Geometry* published,
                                       int declared_srid) {
    if (expected.outcome != outcome || expected.sqlstate != sqlstate)
        return "answer/error outcome or SQLSTATE differs";
    if (outcome == Outcome::reference_error)
        return published ? "reference error published geometry" : "";
    if (!published) return "answer has no geometry observation";
    return compare_reference(expected.output, *published, declared_srid, expected.input,
                             expected.snap_order);
}

template <size_t N>
std::vector<Observation> read_cases(const std::string& path,
                  const std::array<unary_union_cases::Record, N>& expected, bool scalar,
                  const std::function<void(std::vector<std::string>&)>& mutate = {}) {
    std::ifstream stream(path, std::ios::binary);
    require(bool(stream), "required retained fixture is missing: " + path);
    const std::string raw(std::istreambuf_iterator<char>{stream}, {});
    require(!raw.empty() && raw.back() == '\n', "empty or truncated fixture");
    auto lines = split(raw.substr(0, raw.size() - 1), '\n');
    if (mutate) mutate(lines);
    const std::string header = scalar
        ? "name\tinput_wkt\tinput_srid\tinput_wkb\tdisposition\tsqlstate\terror_message_hex\toutput_wkb\toutput_type\toutput_null\toutput_empty\toutput_srid\toutput_zm\toutput_members\toutput_member_sequences\tinput_sha256\trecord_sha256"
        : "name\tinput_wkb\tunion_wkb\tunion_area\tbuffer0_wkb\tinput_wkt";
    require(!lines.empty() && lines.front() == header, "fixture header differs");
    require(expected.size() && lines.size() > 1, "empty comparison domain");
    std::map<std::string, const unary_union_cases::Record*> inventory;
    for (const auto& record : expected) {
        auto name = split(record.line, '\t').front();
        require(inventory.emplace(name, &record).second, "duplicate generated case");
    }
    std::set<std::string> seen;
    std::vector<Observation> result;
    for (size_t i = 1; i < lines.size(); ++i) {
        auto fields = split(lines[i], '\t');
        require(fields.size() == (scalar ? 17u : 6u) &&
                    std::all_of(fields.begin(), fields.end(), [](const auto& s) { return !s.empty(); }),
                "malformed or truncated fixture record");
        auto found = inventory.find(fields[0]);
        require(found != inventory.end(), "extra case");
        require(seen.insert(fields[0]).second, "duplicate case");
        require(lines[i] == found->second->line, "retained record or identity differs");
        auto input = parse(fields[scalar ? 3 : 1]);
        auto output = parse(fields[scalar ? 7 : 2]);
        require(compare_model(input, found->second->input).empty(), "input model mismatch");
        require(compare_model(output, found->second->output).empty(), "output model mismatch");
        if (!scalar) {
            overlay_tolerance::Operands operands;
            operands.add(xy_polygons(input));
            require(overlay_tolerance::area_within(buffer_fixture::polygons_area(xy_polygons(output)),
                        std::stod(fields[3]), operands, nullptr), "retained union area differs");
        }
        const auto outcome = scalar && fields[4] == "error" ? Outcome::reference_error : Outcome::answer;
        const auto sqlstate = scalar ? fields[5] : "00000";
        require(!scalar || fields[4] == "ok" || fields[4] == "error", "unknown fixture disposition");
        require(outcome == found->second->outcome && sqlstate == std::string(found->second->sqlstate),
                "generated answer/error outcome or SQLSTATE differs");
        require((outcome == Outcome::answer) == (sqlstate == "00000"), "answer/error status differs");
        require(outcome != Outcome::reference_error || output.null, "reference error has geometry");
        result.push_back({std::move(input), std::move(output), fields[0], sqlstate, outcome});
    }
    require(seen.size() == inventory.size(), "missing retained case");
    return result;
}

// The expected observations: the reference's, except for the supplement
// records `divergent` names, whose outcome depends on the order of equal STR
// keys (contracts/region-union.md, STR ties); for those, the observation of
// scalar-unary-union-divergences.tsv, captured from the same input merged in
// cuGeo's order, replaces the reference's.
struct Corpus {
    std::vector<Observation> original, scalar, supplement;
    std::set<std::string> divergent;
};

inline Corpus read_corpus(const std::string& directory) {
    Corpus result{
        read_cases(directory + "/region-union-oracle.tsv", unary_union_cases::original, false),
        read_cases(directory + "/scalar-unary-union-oracle.tsv", unary_union_cases::scalar, true),
        read_cases(directory + "/scalar-unary-union-supplement.tsv", unary_union_cases::supplement, true),
        {}};
    std::set<std::string> names;
    for (const auto* rows : {&result.original, &result.scalar, &result.supplement})
        for (const auto& row : *rows)
            require(names.insert(row.name).second, "cross-corpus case collision");
    for (auto& divergence : read_cases(directory + "/scalar-unary-union-divergences.tsv",
                                       unary_union_cases::divergences, true)) {
        const auto found = std::find_if(result.supplement.begin(), result.supplement.end(),
                                        [&](const Observation& o) { return o.name == divergence.name; });
        require(found != result.supplement.end(), "divergence names no supplement record");
        const auto record = std::find_if(
            unary_union_cases::supplement.begin(), unary_union_cases::supplement.end(),
            [&](const auto& r) { return split(r.line, '\t').front() == divergence.name; });
        require(compare_model(divergence.input, record->input).empty(), "divergence input differs");
        result.divergent.insert(divergence.name);
        *found = std::move(divergence);
    }
    for (const auto& name : snap_order_divergences) {
        const auto found = std::find_if(result.supplement.begin(), result.supplement.end(),
                                        [&](const Observation& o) { return o.name == name; });
        require(found != result.supplement.end() && found->outcome == Outcome::answer,
                "snap-order divergence names no supplement answer");
        found->snap_order = true;
    }
    return result;
}

}  // namespace unary_union_fixture

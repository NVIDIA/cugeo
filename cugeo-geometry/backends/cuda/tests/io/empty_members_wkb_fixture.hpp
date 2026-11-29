// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Captured WKB/member oracle: tools/geometry_empty_members_oracle.py.
// EMPTY Multi members are ringless parts. NULL rows have XY dimension and
// the column's lowest family (Polygon for an empty column).

#include "cugeo/geometry/cuda/api.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace empty_members_wkb {

using Coord = std::array<double, 4>;  // x, y, z, m; z and m 0 where absent
using Sequence = std::vector<Coord>;
using Member = std::vector<Sequence>;  // no sequence: an EMPTY member

struct Case {
    std::string name;  // the case name and its dimension
    std::uint32_t family = 0, dimension = 0;
    bool empty = false;
    std::vector<Member> members;  // ST_GeometryN 1 to the member count
    // ST_AsBinary, ST_AsEWKB and the SRID-4326 ST_AsEWKB in NDR, then
    // ST_AsBinary and ST_AsEWKB in XDR.
    std::vector<std::uint8_t> iso, ewkb, ewkb_srid, iso_xdr, ewkb_xdr;
};

inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

inline std::vector<std::string> split(const std::string& text, char separator) {
    std::vector<std::string> out;
    std::stringstream stream(text);
    for (std::string field; std::getline(stream, field, separator);) out.push_back(field);
    return out;
}

inline std::vector<std::uint8_t> unhex(const std::string& text) {
    require(text.size() % 2 == 0, "fixture hex " + text);
    std::vector<std::uint8_t> out;
    for (std::size_t i = 0; i < text.size(); i += 2)
        out.push_back(std::uint8_t(std::stoul(text.substr(i, 2), nullptr, 16)));
    return out;
}

inline double number(const std::string& text) {
    std::size_t used = 0;
    const double value = std::stod(text, &used);
    require(used == text.size(), "fixture number " + text);
    return value;
}

inline std::vector<Case> read(const std::string& path) {
    const std::map<std::string, std::uint32_t> families{
        {"ST_Point", 1},      {"ST_LineString", 2},      {"ST_Polygon", 3},
        {"ST_MultiPoint", 4}, {"ST_MultiLineString", 5}, {"ST_MultiPolygon", 6}};
    const std::map<std::string, std::uint32_t> dimensions{
        {"XY", CUGEO_GEOMETRY_CUDA_XY}, {"XYZ", CUGEO_GEOMETRY_CUDA_XYZ}, {"XYM", CUGEO_GEOMETRY_CUDA_XYM}, {"XYZM", CUGEO_GEOMETRY_CUDA_XYZM}};
    std::ifstream file(path);
    require(bool(file), "cannot read " + path);
    std::vector<Case> out;
    std::string line;
    std::getline(file, line);
    while (std::getline(file, line)) {
        const auto f = split(line, '\t');
        require(f.size() == 12 && families.count(f[3]) && dimensions.count(f[1]) &&
                    (f[4] == "t" || f[4] == "f"),
                "fixture line: " + line);
        Case c;
        c.name = f[0] + " " + f[1];
        c.family = families.at(f[3]);
        c.dimension = dimensions.at(f[1]);
        c.empty = f[4] == "t";
        const bool z = c.dimension == CUGEO_GEOMETRY_CUDA_XYZ || c.dimension == CUGEO_GEOMETRY_CUDA_XYZM;
        const bool m = c.dimension == CUGEO_GEOMETRY_CUDA_XYM || c.dimension == CUGEO_GEOMETRY_CUDA_XYZM;
        if (f[6] != "-")
            for (const auto& member : split(f[6], '|')) {
                c.members.emplace_back();
                if (member == "EMPTY") continue;
                for (const auto& sequence : split(member, ';')) {
                    c.members.back().emplace_back();
                    for (const auto& point : split(sequence, ',')) {
                        const auto o = split(point, ' ');
                        require(o.size() == 2u + z + m, "fixture point " + point);
                        Coord xyzm{number(o[0]), number(o[1]), 0, 0};
                        if (z) xyzm[2] = number(o[2]);
                        if (m) xyzm[3] = number(o[2 + z]);
                        c.members.back().back().push_back(xyzm);
                    }
                }
            }
        require(std::to_string(c.members.size()) == f[5], "fixture member count: " + line);
        c.iso = unhex(f[7]);
        c.ewkb = unhex(f[8]);
        c.ewkb_srid = unhex(f[9]);
        c.iso_xdr = unhex(f[10]);
        c.ewkb_xdr = unhex(f[11]);
        out.push_back(std::move(c));
    }
    require(!out.empty(), path + " lists no case");
    return out;
}

// The members `c`'s ST_AsBinary holds: ST_AsBinary writes an EMPTY Multi row
// with no member, so its members are none, and its NDR and XDR records'
// member counts are 0.
inline Case iso_members(Case c) {
    if (c.empty && c.family >= 4) {
        const auto no_member = [](const std::vector<std::uint8_t>& r) {
            return r.size() == 9 && r[5] == 0 && r[6] == 0 && r[7] == 0 && r[8] == 0;
        };
        require(no_member(c.iso) && no_member(c.iso_xdr), c.name + ": ST_AsBinary of an EMPTY Multi row");
        c.members.clear();
    }
    return c;
}

// A row of a column: a case, or nullopt for a NULL row.
using Rows = std::vector<std::optional<Case>>;

struct Layout {
    std::vector<double> coordinates;
    std::vector<std::uint8_t> states, dimensions, families;
    std::vector<std::uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};

    explicit Layout(const Rows& rows) {
        std::uint8_t null_family = 7;
        for (const auto& row : rows)
            if (row && row->family < null_family) null_family = std::uint8_t(row->family);
        if (null_family == 7) null_family = 3;
        for (const auto& row : rows) {
            states.push_back(!row ? CUGEO_GEOMETRY_CUDA_NULL : row->empty ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY);
            dimensions.push_back(row ? std::uint8_t(row->dimension) : std::uint8_t(CUGEO_GEOMETRY_CUDA_XY));
            families.push_back(row ? std::uint8_t(row->family) : null_family);
            if (row)
                for (const auto& member : row->members) {
                    for (const auto& sequence : member) {
                        for (const auto& c : sequence) coordinates.insert(coordinates.end(), c.begin(), c.end());
                        ring_coordinates.push_back(coordinates.size() / 4);
                    }
                    part_rings.push_back(ring_coordinates.size() - 1);
                }
            row_parts.push_back(part_rings.size() - 1);
        }
    }
    std::uint64_t parts() const { return part_rings.size() - 1; }
    std::uint64_t rings() const { return ring_coordinates.size() - 1; }
    std::uint64_t vertices() const { return coordinates.size() / 4; }
    std::uint64_t empty_parts() const {
        std::uint64_t count = 0;
        for (std::size_t p = 0; p + 1 < part_rings.size(); ++p) count += part_rings[p] == part_rings[p + 1];
        return count;
    }
};

}  // namespace empty_members_wkb

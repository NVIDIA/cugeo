// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Stored validity shapes, probes and ST_Distance answers: backends/cuda/tests/validity.
// EMPTY members are ringless parts; empty distance text denotes NULL.

#include <cstdint>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace validity {

using Point = std::pair<double, double>;
using Ring = std::vector<Point>;
using Part = std::vector<Ring>;

inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

// Every field of `text` between separators, empty ones included: "a|" is
// {"a", ""} and "" is {""}.
inline std::vector<std::string> fields(const std::string& text, char separator) {
    std::vector<std::string> out(1);
    for (const char c : text) {
        if (c == separator)
            out.emplace_back();
        else
            out.back() += c;
    }
    return out;
}

// The rows of a tab-separated file, its header line left out.
inline std::vector<std::vector<std::string>> table(const std::string& path) {
    std::ifstream in(path);
    require(bool(in), "cannot open " + path);
    std::vector<std::vector<std::string>> rows;
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) rows.push_back(fields(line, '\t'));
    require(!rows.empty(), path + " has no rows");
    return rows;
}

struct Shape {
    int id = 0;
    std::vector<Part> parts;
    // A row with no vertex is EMPTY, whatever members it holds.
    bool empty() const {
        for (const auto& part : parts)
            if (!part.empty()) return false;
        return true;
    }
    // Polygon for one part, MultiPolygon otherwise (the fixture's WKT).
    uint8_t family() const { return parts.size() == 1 ? 3 : 6; }
};

// The `rings` column: parts joined by '|', rings by ';', vertices by ','; an
// EMPTY part is empty text.
inline std::vector<Part> parse_parts(const std::string& rings) {
    std::vector<Part> parts;
    for (const auto& part_text : fields(rings, '|')) {
        Part part;
        if (!part_text.empty())
            for (const auto& ring_text : fields(part_text, ';')) {
                Ring ring;
                for (const auto& vertex : fields(ring_text, ',')) {
                    std::stringstream stream(vertex);
                    double x = 0, y = 0;
                    stream >> x >> y;
                    require(bool(stream), "bad vertex '" + vertex + "'");
                    ring.emplace_back(x, y);
                }
                part.push_back(ring);
            }
        parts.push_back(part);
    }
    return parts;
}

// shapes.tsv or probes.tsv, in file order.
inline std::vector<Shape> shapes(const std::string& path) {
    std::vector<Shape> out;
    for (const auto& row : table(path)) out.push_back({std::stoi(row[0]), parse_parts(row[3])});
    return out;
}

// points.tsv's set `name` ("grid" or "distance"), in id order.
inline std::vector<Point> points(const std::string& directory, const std::string& name) {
    std::vector<Point> out;
    for (const auto& row : table(directory + "/points.tsv")) {
        if (row[0] != name) continue;
        require(std::stoul(row[1]) == out.size(), "points.tsv ids are not dense");
        out.emplace_back(std::stod(row[2]), std::stod(row[3]));
    }
    require(!out.empty(), "points.tsv has no " + name + " Points");
    return out;
}

inline std::map<std::pair<int, uint64_t>, std::optional<double>> distances(
    const std::string& directory) {
    std::map<std::pair<int, uint64_t>, std::optional<double>> out;
    for (const auto& row : table(directory + "/distance.tsv"))
        out[{std::stoi(row[0]), std::stoull(row[1])}] =
            row[2].empty() ? std::nullopt : std::optional<double>(std::stod(row[2]));
    return out;
}

}  // namespace validity

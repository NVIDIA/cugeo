// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace wkb_result_fixture {
using Point = std::vector<uint64_t>;
using Line = std::vector<Point>;
struct Tree {
    uint32_t family = 0, axes = 0, srid = 0;
    std::vector<Line> rings;
    std::vector<Tree> members;
    uint64_t header_offset = 0;
};
struct Record {
    const char *name, *scope, *sqlstate, *input, *output;
    std::array<const char*, 5> controls;
};
using Row = std::optional<Tree>;
inline void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}
struct Reader {
    std::vector<uint8_t> data;
    size_t pos = 0;
    uint64_t read(unsigned bytes, bool little) {
        require(bytes <= data.size() - pos, "truncated WKB");
        uint64_t word = 0;
        for (unsigned i = 0; i < bytes; ++i)
            word |= uint64_t(data[pos++]) << (8 * (little ? i : bytes - 1 - i));
        return word;
    }
    Tree geometry(uint32_t inherited = 0) {
        const auto header = pos;
        const auto order = read(1, true);
        require(order <= 1, "invalid byte order");
        const uint32_t code = read(4, order), base = code & 0x1fffffffU;
        Tree t{base % 1000, 0, inherited, {}, {}};
        t.header_offset = header;
        const auto iso = base / 1000;
        require(t.family >= 1 && t.family <= 7 && iso <= 3, "invalid WKB type");
        t.axes = ((code & 0x80000000U) || iso == 1 || iso == 3 ? 1U : 0U) |
                 ((code & 0x40000000U) || iso == 2 || iso == 3 ? 2U : 0U);
        if (code & 0x20000000U) t.srid = read(4, order);
        const unsigned width = 2 + (t.axes & 1) + (t.axes >> 1);
        auto line = [&](uint64_t count) {
            require(count <= (data.size() - pos) / (8 * width), "truncated coordinates");
            Line out;
            while (count--) {
                Point p;
                for (unsigned a = 0; a < width; ++a) p.push_back(read(8, order));
                out.push_back(std::move(p));
            }
            return out;
        };
        if (t.family <= 2) t.rings.push_back(line(t.family == 1 ? 1 : read(4, order)));
        else {
            uint64_t count = read(4, order);
            require(count <= (data.size() - pos) / 4, "truncated members");
            while (count--) {
                if (t.family == 3) t.rings.push_back(line(read(4, order)));
                else {
                    auto child = geometry(t.srid);
                    require(t.family == 7 || child.family == t.family - 3, "invalid member family");
                    t.members.push_back(std::move(child));
                }
            }
        }
        return t;
    }
};
template<class Visitor>
inline void visit(const Tree& tree,const Visitor& visitor,const std::vector<unsigned>& path={}) {
    visitor(path,tree);
    for (size_t i=0;i<tree.members.size();++i) {
        auto child=path;
        child.push_back(unsigned(i+1));
        visit(tree.members[i],visitor,child);
    }
}
inline Row decode(const char* hex) {
    if (!hex) return std::nullopt;
    Reader r;
    const std::string text(hex);
    require(!text.empty() && text.size() % 2 == 0, "empty/odd WKB");
    auto nibble = [](char c) {
        const auto at = std::string("0123456789abcdef").find(c);
        require(at != std::string::npos, "invalid hex");
        return at;
    };
    for (size_t i = 0; i < text.size(); i += 2)
        r.data.push_back(uint8_t(16 * nibble(text[i]) + nibble(text[i + 1])));
    auto t = r.geometry();
    require(r.pos == r.data.size(), "trailing WKB");
    return t;
}
inline std::string key(Tree t, bool repair) {
    std::string out = std::to_string(t.family) + "/" + std::to_string(t.axes) + "/" + std::to_string(t.srid);
    if (repair && t.family == 3) for (auto& ring : t.rings) {
        require(ring.empty() || ring.front() == ring.back(), "unclosed ring");
        if (ring.empty()) continue;
        ring.pop_back();
        auto best = ring;
        for (size_t i = 0; i < ring.size(); ++i) {
            std::rotate(ring.begin(), ring.begin() + 1, ring.end());
            best = std::min(best, ring);
        }
        ring = std::move(best);
    }
    std::vector<std::string> sequences, children;
    for (const auto& ring : t.rings) {
        std::string s = "[";
        for (const auto& p : ring) {
            s += "(";
            for (auto bits : p) s += std::to_string(bits) + ",";
            s += ")";
        }
        sequences.push_back(s + "]");
    }
    if (repair && t.family == 3 && sequences.size() > 1) std::sort(sequences.begin() + 1, sequences.end());
    for (const auto& child : t.members) children.push_back(key(child, repair));
    if (repair) std::sort(children.begin(), children.end());
    for (const auto& s : sequences) out += s;
    for (const auto& s : children) out += "{" + s + "}";
    return out;
}
inline bool equal(const Row& a, const Row& b, bool repair = false) {
    return a.has_value() == b.has_value() && (!a || key(*a, repair) == key(*b, repair));
}
// Drops the members of every Multi or GeometryCollection of `t`, root or
// nested, with no nonempty leaf, as ISO WKB (ST_AsBinary) writes it. A Point
// with NaN X and Y is EMPTY unless claimed(its header_offset). Returns whether
// `t` has a nonempty leaf.
template<class Claimed>
inline bool drop_empty_members(Tree& t, const Claimed& claimed) {
    auto nan = [](uint64_t bits) { return (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL &&
                                          (bits & 0x000fffffffffffffULL); };
    if (t.family == 1) {
        const auto& p = t.rings.front().front();
        return claimed(t.header_offset) || !(nan(p[0]) && nan(p[1]));
    }
    if (t.family == 2) return !t.rings.front().empty();
    if (t.family == 3) return !t.rings.empty();
    bool nonempty = false;
    for (auto& member : t.members) nonempty = drop_empty_members(member, claimed) || nonempty;
    if (!nonempty) t.members.clear();
    return nonempty;
}
inline std::string encode(const Tree& t, bool little, bool iso, bool with_srid=true, bool root_only=false) {
    std::string out;
    auto write = [&](uint64_t word, unsigned bytes) {
        for (unsigned i = 0; i < bytes; ++i) {
            const auto byte = (word >> (8 * (little ? i : bytes - 1 - i))) & 255;
            out += "0123456789abcdef"[byte >> 4]; out += "0123456789abcdef"[byte & 15];
        }
    };
    write(little, 1);
    write((iso ? t.family + 1000 * t.axes : t.family | ((t.axes & 1) ? 0x80000000U : 0) |
           ((t.axes & 2) ? 0x40000000U : 0)) | (with_srid ? 0x20000000U : 0), 4);
    if (with_srid) write(t.srid, 4);
    if (t.family >= 4) {
        write(t.members.size(), 4);
        for (const auto& child : t.members) out += encode(child, little, iso, with_srid && !root_only, root_only);
    } else {
        if (t.family == 3) write(t.rings.size(), 4);
        for (const auto& ring : t.rings) {
            if (t.family != 1) write(ring.size(), 4);
            for (const auto& p : ring) for (auto bits : p) write(bits, 8);
        }
    }
    return out;
}
}

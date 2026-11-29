// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Test-only FlatGeobuf Feature writer and host reference of the normalized
// layout. The writer lays FlatBuffers out front to back (vtable, table, then
// the referenced vectors and tables), with vectors aligned to their element
// size, and records the positions tests corrupt. The reference follows the
// cugeo_geometry_cuda_geometry_decode_flatgeobuf_device contract from the geometry
// description, never from FlatBuffer bytes.
#include "shapefile_fixture.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fgb_fixture {

inline void cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
}
inline void expect(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("expectation failed: " + what);
}

// One Geometry table. A vector is written only when nonempty (or forced), and
// type only when >= 0.
struct Geom {
    int type = -1;
    std::vector<double> xy, z, m, t;
    std::vector<uint32_t> ends;
    std::vector<Geom> parts;
    // parts[] slots: each names a part table, written once however many slots
    // share it. Empty: one slot per part.
    std::vector<uint32_t> slots;
    bool force_ends = false; // write ends even when empty
};

// The parts a MultiPolygon decodes, one per parts[] slot.
inline std::vector<const Geom*> members(const Geom& g) {
    std::vector<const Geom*> out;
    if (g.slots.empty()) for (const auto& p : g.parts) out.push_back(&p);
    else for (auto k : g.slots) out.push_back(&g.parts.at(k));
    return out;
}

// A feature: no geometry when geometry is false.
struct Feature {
    bool geometry = true;
    Geom g;
    std::vector<uint8_t> properties;
};

// Byte positions (relative to the feature's size prefix) of one written
// feature, for corruption.
struct Written {
    std::vector<uint8_t> bytes;
    size_t root = 0;        // Feature table
    size_t geometry = 0;    // Geometry table (0 when absent)
    size_t xy_length = 0;   // length prefix of the top-level xy vector (0 when absent)
    size_t ends_length = 0; // length prefix of the top-level ends vector
};

class Writer {
public:
    std::vector<uint8_t> b;
    size_t pad(size_t alignment, size_t remainder = 0) {
        // Alignment is relative to the FlatBuffer start, which follows the
        // 4-byte size prefix.
        while ((b.size() + 4) % alignment != remainder) b.push_back(0);
        return b.size();
    }
    size_t put(const void* p, size_t n) {
        const size_t at = b.size();
        b.insert(b.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
        return at;
    }
    template<class T> size_t value(T v) { return put(&v, sizeof(v)); }
    template<class T> void poke(size_t at, T v) { std::memcpy(b.data() + at, &v, sizeof(v)); }
    void link(size_t field, size_t target) { poke<uint32_t>(field, uint32_t(target - field)); }

    struct Field { unsigned index; unsigned width; }; // width 4: uoffset, 1: ubyte
    // Writes the vtable and the inline table; returns the table position and
    // each field's position (same order as fields).
    size_t table(const std::vector<Field>& fields, std::vector<size_t>& at, const std::vector<uint8_t>& bytes = {}) {
        unsigned slots = 0;
        for (auto& f : fields) slots = std::max(slots, f.index + 1);
        // Inline layout: soffset, then the 4-byte fields, then the 1-byte fields.
        std::vector<uint16_t> offsets(slots, 0);
        uint16_t size = 4;
        for (auto& f : fields) if (f.width == 4) { offsets[f.index] = size; size += 4; }
        for (auto& f : fields) if (f.width == 1) { offsets[f.index] = size; size += 1; }
        while (size % 4) ++size;
        pad(2);
        const size_t vt = value<uint16_t>(uint16_t(4 + 2 * slots));
        value<uint16_t>(size);
        for (auto o : offsets) value<uint16_t>(o);
        pad(4);
        const size_t pos = value<int32_t>(int32_t(b.size() - vt));
        poke<int32_t>(pos, int32_t(pos - vt));
        b.resize(pos + size, 0);
        at.clear();
        size_t byte_index = 0;
        for (auto& f : fields) {
            at.push_back(pos + offsets[f.index]);
            if (f.width == 1) b[pos + offsets[f.index]] = bytes.at(byte_index++);
        }
        return pos;
    }
    template<class T> size_t vector(size_t field, const std::vector<T>& values) {
        pad(sizeof(T) < 4 ? 4 : sizeof(T), sizeof(T) == 8 ? 4 : 0);
        const size_t length = value<uint32_t>(uint32_t(values.size()));
        if (!values.empty()) put(values.data(), values.size() * sizeof(T));
        link(field, length);
        return length;
    }
    size_t geometry(const Geom& g, size_t* xy_length = nullptr, size_t* ends_length = nullptr) {
        std::vector<Field> fields; std::vector<uint8_t> bytes;
        const bool ends = !g.ends.empty() || g.force_ends;
        if (ends) fields.push_back({0, 4});
        if (!g.xy.empty()) fields.push_back({1, 4});
        if (!g.z.empty()) fields.push_back({2, 4});
        if (!g.m.empty()) fields.push_back({3, 4});
        if (!g.t.empty()) fields.push_back({4, 4});
        if (!g.parts.empty()) fields.push_back({7, 4});
        if (g.type >= 0) { fields.push_back({6, 1}); bytes.push_back(uint8_t(g.type)); }
        std::vector<size_t> at;
        const size_t pos = table(fields, at, bytes);
        size_t k = 0;
        if (ends) { const auto l = vector(at[k++], g.ends); if (ends_length) *ends_length = l; }
        if (!g.xy.empty()) { const auto l = vector(at[k++], g.xy); if (xy_length) *xy_length = l; }
        if (!g.z.empty()) vector(at[k++], g.z);
        if (!g.m.empty()) vector(at[k++], g.m);
        if (!g.t.empty()) vector(at[k++], g.t);
        if (!g.parts.empty()) {
            const size_t field = at[k++];
            pad(4);
            const size_t count = g.slots.empty() ? g.parts.size() : g.slots.size();
            const size_t length = value<uint32_t>(uint32_t(count));
            link(field, length);
            std::vector<size_t> slots, tables;
            for (size_t i = 0; i < count; ++i) slots.push_back(value<uint32_t>(0));
            for (const auto& part : g.parts) tables.push_back(geometry(part));
            for (size_t i = 0; i < count; ++i) link(slots[i], tables[g.slots.empty() ? i : g.slots[i]]);
        }
        return pos;
    }
};

// Size-prefixed Feature FlatBuffer.
inline Written write_feature(const Feature& f) {
    Writer w;
    w.value<uint32_t>(0); // root uoffset
    std::vector<Writer::Field> fields;
    if (f.geometry) fields.push_back({0, 4});
    if (!f.properties.empty()) fields.push_back({1, 4});
    std::vector<size_t> at;
    const size_t root = w.table(fields, at);
    w.link(0, root);
    Written out;
    size_t k = 0;
    if (f.geometry) {
        const size_t field = at[k++];
        const size_t g = w.geometry(f.g, &out.xy_length, &out.ends_length);
        w.link(field, g);
        out.geometry = g + 4;
        if (out.xy_length) out.xy_length += 4;
        if (out.ends_length) out.ends_length += 4;
    }
    if (!f.properties.empty()) w.vector(at[k++], f.properties);
    out.root = root + 4;
    out.bytes.resize(4);
    const uint32_t size = uint32_t(w.b.size());
    std::memcpy(out.bytes.data(), &size, 4);
    out.bytes.insert(out.bytes.end(), w.b.begin(), w.b.end());
    return out;
}

// A features buffer: features concatenated with `skew` filler bytes before
// each, so size prefixes and vectors land at arbitrary alignments.
struct Buffer {
    std::vector<uint8_t> data;
    std::vector<uint64_t> offsets;
    std::vector<Written> written;
    void add(const Feature& f, unsigned skew = 0) {
        for (unsigned i = 0; i < skew; ++i) data.push_back(0xa5);
        written.push_back(write_feature(f));
        offsets.push_back(data.size());
        data.insert(data.end(), written.back().bytes.begin(), written.back().bytes.end());
    }
};

// Host reference of the normalized layout.
struct Normalized {
    std::vector<double> coordinates;
    std::vector<uint8_t> states, dimensions, families;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
};

inline void push_vertex(Normalized& n, const Geom& g, uint64_t k, unsigned dimension) {
    n.coordinates.push_back(g.xy[2 * k]); n.coordinates.push_back(g.xy[2 * k + 1]);
    n.coordinates.push_back((dimension & 1) ? g.z[k] : 0.0);
    n.coordinates.push_back((dimension & 2) ? g.m[k] : 0.0);
}
inline void push_ring(Normalized& n, const Geom& g, uint64_t first, uint64_t count, unsigned dimension) {
    for (uint64_t k = first; k < first + count; ++k) push_vertex(n, g, k, dimension);
    n.ring_coordinates.push_back(n.coordinates.size() / 4);
}
inline void push_part(Normalized& n) { n.part_rings.push_back(n.part_rings.back()); }
inline void polygon_rings(Normalized& n, const Geom& g, unsigned dimension) {
    const uint64_t count = g.xy.size() / 2;
    if (!count) return;
    n.part_rings.push_back(n.ring_coordinates.size() - 1);
    uint64_t previous = 0;
    const auto ends = g.ends.empty() ? std::vector<uint32_t>{uint32_t(count)} : g.ends;
    for (auto end : ends) { push_ring(n, g, previous, end - previous, dimension); previous = end; }
}

// Region layout of valid features (header_type 0: each feature names its type).
inline Normalized regions(const std::vector<Feature>& features, unsigned header_type, unsigned dimension) {
    Normalized n;
    // part_rings holds part starts then the final ring total; build starts
    // and append the total at the end.
    n.part_rings.clear();
    for (const auto& f : features) {
        n.row_parts.back() = n.part_rings.size(); // start of this row's parts
        const unsigned family = header_type ? header_type : unsigned(f.geometry ? f.g.type : 0);
        n.dimensions.push_back(uint8_t(f.geometry ? dimension : 0u));
        const size_t parts_before = n.part_rings.size();
        if (f.geometry) {
            const Geom& g = f.g;
            const uint64_t count = g.xy.size() / 2;
            switch (family) {
            case 2:
                if (count) { n.part_rings.push_back(n.ring_coordinates.size() - 1); push_ring(n, g, 0, count, dimension); }
                break;
            case 3: polygon_rings(n, g, dimension); break;
            case 4:
                for (uint64_t k = 0; k < count; ++k) { n.part_rings.push_back(n.ring_coordinates.size() - 1); push_ring(n, g, k, 1, dimension); }
                break;
            case 5: {
                uint64_t previous = 0;
                const auto ends = g.ends.empty() ? std::vector<uint32_t>{uint32_t(count)} : g.ends;
                for (auto end : ends) {
                    if (end != previous) { n.part_rings.push_back(n.ring_coordinates.size() - 1); push_ring(n, g, previous, end - previous, dimension); }
                    previous = end;
                }
                break;
            }
            case 6: for (const auto* p : members(g)) polygon_rings(n, *p, dimension); break;
            default: throw std::runtime_error("reference: bad family");
            }
            n.families.push_back(uint8_t(family));
            n.states.push_back(n.part_rings.size() == parts_before ? 1 : 2);
        } else {
            n.families.push_back(0);
            n.states.push_back(0);
        }
        n.row_parts.push_back(n.part_rings.size());
    }
    n.part_rings.push_back(n.ring_coordinates.size() - 1);
    // A NULL row is XY and holds the lowest present family, else the header
    // family, else Polygon: the family_mask the decode publishes.
    uint8_t null_family = 0;
    for (size_t row = 0; row < features.size(); ++row)
        if (features[row].geometry && (!null_family || n.families[row] < null_family)) null_family = n.families[row];
    if (!null_family) null_family = uint8_t(header_type ? header_type : 3u);
    for (size_t row = 0; row < features.size(); ++row)
        if (!features[row].geometry) n.families[row] = null_family;
    return n;
}

// Point layout of valid Point features.
inline Normalized points(const std::vector<Feature>& features, unsigned dimension) {
    Normalized n;
    n.row_parts.clear(); n.part_rings.clear(); n.ring_coordinates.clear();
    for (const auto& f : features) {
        const bool nonempty = f.geometry && !f.g.xy.empty() && !(std::isnan(f.g.xy[0]) && std::isnan(f.g.xy[1]));
        if (nonempty) push_vertex(n, f.g, 0, dimension);
        else for (int i = 0; i < 4; ++i) n.coordinates.push_back(0.0);
        n.states.push_back(!f.geometry ? 0 : nonempty ? 2 : 1);
        n.dimensions.push_back(uint8_t(f.geometry ? dimension : 0u));
    }
    return n;
}

// Geometry builders. c(x, y) yields ordinates for every dimension: z = 10x+y,
// m = 1000+x.
struct Coords {
    std::vector<double> xy, z, m;
    void add(double x, double y) { xy.push_back(x); xy.push_back(y); z.push_back(10 * x + y); m.push_back(1000 + x); }
};
inline void apply(Geom& g, const Coords& c, unsigned dimension) {
    g.xy = c.xy;
    if (dimension & 1) g.z = c.z;
    if (dimension & 2) g.m = c.m;
}
inline void square(Coords& c, double x, double y, double s, bool clockwise = false) {
    if (clockwise) { c.add(x, y); c.add(x, y + s); c.add(x + s, y + s); c.add(x + s, y); c.add(x, y); }
    else { c.add(x, y); c.add(x + s, y); c.add(x + s, y + s); c.add(x, y + s); c.add(x, y); }
}
// A polygon of an exterior square with `holes` small holes inside it.
inline Geom polygon(double x, double y, double s, unsigned holes, unsigned dimension, int type = -1) {
    Coords c; square(c, x, y, s);
    Geom g; g.type = type;
    g.ends.push_back(uint32_t(c.xy.size() / 2));
    for (unsigned h = 0; h < holes; ++h) {
        square(c, x + 1 + 2 * h, y + 1, 0.5, true);
        g.ends.push_back(uint32_t(c.xy.size() / 2));
    }
    apply(g, c, dimension);
    if (holes == 0 && (int(x) % 2)) g.ends.clear(); // ends are optional for one ring
    return g;
}
inline Geom line(double x, double y, unsigned n, unsigned dimension, int type = -1) {
    Coords c; for (unsigned i = 0; i < n; ++i) c.add(x + i, y + 0.5 * i);
    Geom g; g.type = type; apply(g, c, dimension); return g;
}
inline Geom point(double x, double y, unsigned dimension, int type = -1) {
    Coords c; c.add(x, y); Geom g; g.type = type; apply(g, c, dimension); return g;
}

// ISO WKB of a feature geometry of one family and dimension, member for
// member (a zero-length MultiLineString member or an empty MultiPolygon part
// is written as an empty member).
namespace wkb_encode = shapefile_fixture::wkb_encode;

inline shapefile_fixture::Coord vertex_of(const Geom& g, uint64_t k, unsigned dimension) {
    return {g.xy[2 * k], g.xy[2 * k + 1], (dimension & 1) ? g.z[k] : 0.0, (dimension & 2) ? g.m[k] : 0.0};
}
inline void wkb_sequence(std::vector<uint8_t>& o, const Geom& g, uint64_t first, uint64_t count, unsigned dimension) {
    wkb_encode::u32(o, uint32_t(count));
    for (uint64_t k = first; k < first + count; ++k) wkb_encode::vertex(o, vertex_of(g, k, dimension), dimension);
}
inline std::vector<uint32_t> ends_of(const Geom& g) {
    const auto count = uint32_t(g.xy.size() / 2);
    if (!g.ends.empty()) return g.ends;
    return count ? std::vector<uint32_t>{count} : std::vector<uint32_t>{};
}
inline void wkb_polygon(std::vector<uint8_t>& o, const Geom& g, unsigned dimension) {
    wkb_encode::head(o, 3, dimension);
    const auto ends = ends_of(g);
    wkb_encode::u32(o, uint32_t(ends.size()));
    uint32_t previous = 0;
    for (auto end : ends) { wkb_sequence(o, g, previous, end - previous, dimension); previous = end; }
}
inline std::vector<uint8_t> wkb_of(const Geom& g, unsigned family, unsigned dimension) {
    std::vector<uint8_t> o;
    const uint64_t count = g.xy.size() / 2;
    switch (family) {
    case 1:
        wkb_encode::head(o, 1, dimension);
        if (count) wkb_encode::vertex(o, vertex_of(g, 0, dimension), dimension);
        else wkb_encode::vertex(o, {NAN, NAN, NAN, NAN}, dimension); // POINT EMPTY
        break;
    case 2: wkb_encode::head(o, 2, dimension); wkb_sequence(o, g, 0, count, dimension); break;
    case 3: wkb_polygon(o, g, dimension); break;
    case 4:
        wkb_encode::head(o, 4, dimension); wkb_encode::u32(o, uint32_t(count));
        for (uint64_t k = 0; k < count; ++k) { wkb_encode::head(o, 1, dimension); wkb_encode::vertex(o, vertex_of(g, k, dimension), dimension); }
        break;
    case 5: {
        const auto ends = ends_of(g);
        wkb_encode::head(o, 5, dimension); wkb_encode::u32(o, uint32_t(ends.size()));
        uint32_t previous = 0;
        for (auto end : ends) { wkb_encode::head(o, 2, dimension); wkb_sequence(o, g, previous, end - previous, dimension); previous = end; }
        break;
    }
    default:
        wkb_encode::head(o, 6, dimension); wkb_encode::u32(o, uint32_t(members(g).size()));
        for (const auto* part : members(g)) wkb_polygon(o, *part, dimension);
        break;
    }
    return o;
}

// Random valid features of one family (a quarter of them without geometry).
inline std::vector<Feature> random_features(unsigned family, unsigned dimension, size_t rows, std::mt19937_64& random) {
    std::vector<Feature> out;
    auto pick = [&](uint64_t n) { return random() % n; };
    for (size_t i = 0; i < rows; ++i) {
        Feature f; f.g.type = int(family);
        if (pick(4) == 0) { f.geometry = false; out.push_back(f); continue; }
        const double x = double(pick(1000)) - 500, y = double(pick(1000)) - 500;
        switch (family) {
        case 1: f.g = point(x, y, dimension, 1); break;
        case 2: f.g = line(x, y, 2 + unsigned(pick(6)), dimension, 2); break;
        case 3: f.g = polygon(x, y, 20, unsigned(pick(4)), dimension, 3); break;
        case 4: { Coords c; for (uint64_t k = 0, n = pick(5); k < n; ++k) c.add(x + k, y - k); apply(f.g, c, dimension); break; }
        case 5: {
            Coords c; std::vector<uint32_t> ends;
            for (uint64_t member = 0, n = 1 + pick(4); member < n; ++member) {
                for (uint64_t k = 0, len = 2 + pick(4); k < len; ++k) c.add(x + member, y + k);
                ends.push_back(uint32_t(c.xy.size() / 2));
            }
            apply(f.g, c, dimension); if (ends.size() > 1 || pick(2)) f.g.ends = ends; break;
        }
        default:
            for (uint64_t part = 0, n = 1 + pick(3); part < n; ++part)
                f.g.parts.push_back(polygon(x + 30 * double(part), y, 20, unsigned(pick(3)), dimension, pick(2) ? 3 : -1));
            break;
        }
        f.g.type = int(family);
        out.push_back(f);
    }
    return out;
}

} // namespace fgb_fixture

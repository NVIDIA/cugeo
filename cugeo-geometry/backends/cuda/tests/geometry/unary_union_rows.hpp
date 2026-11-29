// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: what a per-row areal unary-union test needs from the SDK's public
// surface, whatever runs the operation: rows of EWKB hex as a decoded region
// or Point geometry, an output geometry read back through a storage lease on
// a consumer stream as fixture geometries, the same rows as CUGEO_GEOMETRY_CUDA_WKB
// storage, the check of one output row against its retained observation, the
// retained records with their input EWKB and mixed columns of them.
// Does not own: the retained corpus and its comparison
// (unary_union_fixture.hpp) or the operation's call.

#include "unary_union_fixture.hpp"
#include "tests/sdk/geometry_spans.hpp"

#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace unary_union_rows {
namespace uf = unary_union_fixture;

inline void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic, const char* what) {
    if (status)
        throw std::runtime_error(std::string(what) + ": status " + std::to_string(status) + " " +
                                 diagnostic.message);
}

inline void driver(CUresult status, const char* what) {
    if (status) throw std::runtime_error(std::string(what) + ": CUDA driver " + std::to_string(status));
}

inline std::vector<uint8_t> bytes(const std::string& hex) {
    std::vector<uint8_t> out;
    for (size_t i = 0; i + 1 < hex.size(); i += 2) out.push_back(uint8_t(std::stoul(hex.substr(i, 2), nullptr, 16)));
    return out;
}

// Rows of EWKB hex, "NULL" for a NULL row, decoded as `kind` (CUGEO_GEOMETRY_CUDA_REGION or
// CUGEO_GEOMETRY_CUDA_POINT) with SRID `srid`, identity words and validity assurance.
inline cugeo::geometry::cuda::geometry decode(const cugeo::geometry::cuda::context& context,
                                     const std::vector<std::string>& rows, int32_t srid,
                                     cugeo_geometry_cuda_geometry_kind kind = CUGEO_GEOMETRY_CUDA_REGION, uint64_t id = 1184,
                                     cugeo_geometry_cuda_assurance assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID) {
    std::vector<uint8_t> payload, validity((rows.size() + 7) / 8, 0);
    bool nulls = false;
    std::vector<int32_t> offsets{0};
    for (size_t r = 0; r < rows.size(); ++r) {
        nulls |= rows[r] == "NULL";
        if (rows[r] != "NULL") {
            const auto record = bytes(rows[r]);
            payload.insert(payload.end(), record.begin(), record.end());
            validity[r / 8] |= uint8_t(1u << (r % 8));
        }
        offsets.push_back(int32_t(payload.size()));
    }
    auto desc = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
    desc.kind = kind;
    desc.rows = rows.size();
    desc.payload = payload.empty() ? nullptr : payload.data();
    desc.payload_bytes = payload.size();
    desc.offsets = offsets.data();
    desc.offsets_bytes = offsets.size() * sizeof(int32_t);
    desc.validity = nulls ? validity.data() : nullptr;
    desc.validity_bytes = nulls ? validity.size() : 0;
    desc.validity_encoding = nulls ? CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP : CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID;
    desc.identity = {id, 1, id, 1, assurance, srid};
    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry* out = nullptr;
    const auto status = cugeo_geometry_cuda_geometry_decode_wkb_host(context.get(), &desc, &out, &stats, &diagnostic);
    cugeo::geometry::cuda::geometry result(out);
    check(status, diagnostic, "decode unary-union rows");
    return result;
}

// Rows of areal EWKB hex ("NULL" for a NULL row) as CUGEO_GEOMETRY_CUDA_WKB storage holding
// the records as they are, with SRID `srid`, filled on `stream` of `cuda`.
inline cugeo::geometry::cuda::geometry wkb_storage(const cugeo::geometry::cuda::context& context,
                                          const std::vector<std::string>& rows, int32_t srid,
                                          CUcontext cuda, CUstream stream, uint64_t id = 1184) {
    std::vector<uint8_t> payload, states, dimensions, families;
    std::vector<int64_t> offsets{0};
    auto s = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
    uint32_t family_mask = 0, axes_mask = 0;
    for (const auto& hex : rows) {
        const auto g = uf::parse(hex);
        const uint8_t dimension = uint8_t((g.zm & 2 ? 1 : 0) + (g.zm & 1 ? 2 : 0));
        states.push_back(g.null ? CUGEO_GEOMETRY_CUDA_NULL : g.empty ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY);
        dimensions.push_back(dimension);
        families.push_back(uint8_t(g.null ? 0 : g.family));
        axes_mask |= 1u << dimension;
        if (!g.null) {
            family_mask |= 1u << (g.family - 1);
            const auto record = bytes(hex);
            payload.insert(payload.end(), record.begin(), record.end());
            const auto count = [&](const uf::Polygon& polygon) {
                s.rings += polygon.size();
                for (const auto& ring : polygon) s.vertices += ring.size();
            };
            if (g.family == 3) {
                ++s.parts;
                count(g.polygons.front());
            }
            for (const auto& child : g.children) {
                ++s.parts;
                count(child.polygons.front());
            }
        }
        offsets.push_back(int64_t(payload.size()));
    }
    s.kind = CUGEO_GEOMETRY_CUDA_WKB;
    s.rows = rows.size();
    s.states = states.empty() ? nullptr : states.data();
    s.dimensions = dimensions.empty() ? nullptr : dimensions.data();
    s.families = families.empty() ? nullptr : families.data();
    s.states_bytes = s.dimensions_bytes = s.families_bytes = states.size();
    s.wkb_offsets = offsets.data();
    s.wkb_offsets_bytes = offsets.size() * 8;
    s.wkb_payload = payload.empty() ? nullptr : payload.data();
    s.wkb_payload_bytes = payload.size();
    s.identity = {id, 1, id, 1, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, srid};
    auto shape = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    shape.geometry = s;
    cugeo::geometry::cuda::sdk_test::each_span(shape.geometry, [](const void*& pointer, uint64_t, const char*) {
        pointer = nullptr;
    });
    shape.family_mask = family_mask;
    shape.axes_mask = axes_mask;
    shape.cuda_context = cuda;
    shape.producer_stream = stream;
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry* out = nullptr;
    const auto status = cugeo_geometry_cuda_geometry_fill_device(context.get(), &shape,
                                                   cugeo::geometry::cuda::sdk_test::fill_from_spans, &s, &out,
                                                   nullptr, &diagnostic);
    cugeo::geometry::cuda::geometry result(out);
    check(status, diagnostic, "fill unary-union WKB storage");
    return result;
}

template <class T>
std::vector<T> span(const void* device, uint64_t bytes, CUstream stream) {
    std::vector<T> out(bytes / sizeof(T));
    if (bytes)
        driver(cuMemcpyDtoHAsync(out.data(), reinterpret_cast<CUdeviceptr>(device), bytes, stream),
               "read output span");
    return out;
}

// The rows of region geometry `geometry` as fixture geometries with SRID
// `srid`, read through a storage lease on `stream`; the lease is released
// before return. `retain` keeps the lease's view alive while it runs, for a
// caller that releases the geometry's other owners first.
inline std::vector<uf::Geometry> read(cugeo_geometry_cuda_geometry* geometry, CUstream stream, int32_t srid,
                                      const std::function<void()>& retain = {}) {
    auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_device_lease* lease = nullptr;
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry, stream, &view, &lease, &diagnostic),
          diagnostic, "borrow unary-union output storage");
    if (retain) retain();
    const auto& g = view.geometry;
    const auto states = span<uint8_t>(g.states, g.states_bytes, stream);
    const auto families = span<uint8_t>(g.families, g.families_bytes, stream);
    const auto dimensions = span<uint8_t>(g.dimensions, g.dimensions_bytes, stream);
    const auto row_parts = span<uint64_t>(g.row_parts, g.row_parts_bytes, stream);
    const auto part_rings = span<uint64_t>(g.part_rings, g.part_rings_bytes, stream);
    const auto ring_coordinates = span<uint64_t>(g.ring_coordinates, g.ring_coordinates_bytes, stream);
    const auto coordinates = span<double>(g.coordinates, g.coordinates_bytes, stream);
    driver(cuStreamSynchronize(stream), "output read");
    check(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic, "release output lease");
    uf::require(g.kind == CUGEO_GEOMETRY_CUDA_REGION && states.size() == g.rows, "region output layout");
    const auto polygon = [&](uint64_t part) {
        uf::Polygon rings;
        for (uint64_t r = part_rings[part]; r < part_rings[part + 1]; ++r) {
            uf::Ring ring;
            for (uint64_t v = ring_coordinates[r]; v < ring_coordinates[r + 1]; ++v)
                ring.push_back({coordinates[4 * v], coordinates[4 * v + 1], coordinates[4 * v + 2],
                                coordinates[4 * v + 3]});
            rings.push_back(std::move(ring));
        }
        return rings;
    };
    std::vector<uf::Geometry> rows(g.rows);
    for (uint64_t row = 0; row < g.rows; ++row) {
        auto& out = rows[row];
        out.srid = srid;
        if (states[row] == CUGEO_GEOMETRY_CUDA_NULL) {
            out.null = true;
            continue;
        }
        const auto d = dimensions[row];
        out.zm = (d == CUGEO_GEOMETRY_CUDA_XYZ || d == CUGEO_GEOMETRY_CUDA_XYZM ? 2 : 0) | (d == CUGEO_GEOMETRY_CUDA_XYM || d == CUGEO_GEOMETRY_CUDA_XYZM ? 1 : 0);
        out.family = families[row];
        out.empty = states[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY;
        const uint64_t first = row_parts[row], end = row_parts[row + 1];
        if (out.family == 3) {
            uf::require(end - first <= 1, "Polygon output part count");
            out.polygons.push_back(end > first ? polygon(first) : uf::Polygon{});
            out.members = out.empty ? 0 : 1;
            continue;
        }
        uf::require(out.family == 6, "areal output family");
        for (uint64_t p = first; p < end; ++p) {
            uf::Geometry child;
            child.family = 3;
            child.zm = out.zm;
            child.polygons.push_back(polygon(p));
            child.empty = child.polygons.front().empty();
            child.members = child.empty ? 0 : 1;
            out.children.push_back(std::move(child));
        }
        out.members = int(end - first);
    }
    return rows;
}

// Output row `actual` answers `observation`'s input in a column of SRID
// `srid`; `where` names the row in a failure.
inline void expect_answer(const uf::Observation& observation, const uf::Geometry& actual, int32_t srid,
                          const std::string& where) {
    const auto difference =
        uf::compare_observation(observation, uf::Outcome::answer, "00000", &actual, srid);
    if (!difference.empty()) throw std::runtime_error(where + " " + observation.name + ": " + difference);
}

// The retained records and the input EWKB hex of each.
struct Corpus {
    uf::Corpus records;
    std::map<std::string, std::string> hex;  // input EWKB of each record
    std::vector<const uf::Observation*> all;

    explicit Corpus(const std::string& directory) : records(uf::read_corpus(directory)) {
        const auto add = [&](const auto& inventory, size_t field) {
            for (const auto& record : inventory) {
                const auto fields = uf::split(record.line, '\t');
                hex[fields[0]] = fields[field];
            }
        };
        add(unary_union_cases::original, 1);
        add(unary_union_cases::scalar, 3);
        add(unary_union_cases::supplement, 3);
        for (const auto* rows : {&records.original, &records.scalar, &records.supplement})
            for (const auto& o : *rows) all.push_back(&o);
    }
    static int32_t srid(const uf::Observation& o) { return o.input.null ? 0 : o.input.srid; }
    // Whether the operation answers `o` (XY, its expected observation an answer).
    static bool answered(const uf::Observation& o) {
        return !o.input.zm && o.outcome == uf::Outcome::answer;
    }
};

// A row of a mixed column: its record, or none for a NULL row of the column.
struct Column {
    std::vector<const uf::Observation*> rows;
    std::vector<std::string> hex(const Corpus& corpus) const {
        std::vector<std::string> out;
        for (const auto* o : rows) out.push_back(o ? corpus.hex.at(o->name) : "NULL");
        return out;
    }
};

// Each output row against its own record; unselected rows NULL.
inline void expect_rows(const Column& column, const std::vector<uint8_t>& mask,
                 const std::vector<uf::Geometry>& actual, const std::string& what) {
    uf::require(actual.size() == column.rows.size(), what + ": output row count");
    for (size_t r = 0; r < actual.size(); ++r) {
        const auto where = what + " row " + std::to_string(r);
        if ((!mask.empty() && !mask[r]) || !column.rows[r]) {
            uf::require(actual[r].null, where + ": NULL");
            continue;
        }
        expect_answer(*column.rows[r], actual[r], 0, where);
    }
}

// The answered records of SRID 0 in corpus order, a NULL row between the
// halves, and the same records again in reverse order: every record twice,
// at positions whose partners differ.
inline Column answered_column(const Corpus& corpus) {
    Column column;
    for (const auto* o : corpus.all)
        if (Corpus::answered(*o) && Corpus::srid(*o) == 0 && !o->input.null) column.rows.push_back(o);
    const auto half = column.rows;
    column.rows.push_back(nullptr);
    column.rows.insert(column.rows.end(), half.rbegin(), half.rend());
    return column;
}

}  // namespace unary_union_rows

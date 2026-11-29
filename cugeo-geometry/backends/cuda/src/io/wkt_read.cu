// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The GPU WKT reader: the WKT/EWKT grammar on the shared plan-then-emit
// text geometry reader (text/geometry_reader.cuh).
#include "wkt_read.h"
#include "text/geometry_reader.cuh"

namespace {
using namespace cugeo_geometry_cuda::text;
using namespace cugeo_geometry_cuda::text::reader;

struct WktGrammar {
    // The row prefix: [SRID=<digits>;] keyword [Z|M|ZM] (EMPTY | '(').
    // Binding SRID mismatches are recorded here; planning decides them only
    // after the row's family and structure are admitted.
    template <bool Validate>
    __device__ static Header header(const uint8_t* s, uint64_t p, uint64_t end, int32_t srid, bool explicit_srid = false) {
        Header h{ROW_MALFORMED, 0, -1, false, false, end};
        p = skip_space(s, p, end);
        if (match_ci(s, p, end, "srid=")) {
            p += 5;
            const uint64_t digits = p;
            int64_t value = 0;
            while (p < end && is_digit(s[p])) {
                if (value <= INT32_MAX) value = value * 10 + (s[p] - '0');
                ++p;
            }
            if (p == digits || p >= end || s[p] != ';') return h;
            if (Validate) h.srid_mismatch = !explicit_srid && (value > INT32_MAX || value != srid);
            p = skip_space(s, p + 1, end);
        }
        uint64_t length;
        if (match_ci(s, p, end, "geometrycollection")) { h.family = COLLECTION; length = 18; }
        else if (match_ci(s, p, end, "multipolygon")) { h.family = MULTIPOLYGON; length = 12; }
        else if (match_ci(s, p, end, "multilinestring")) { h.family = MULTILINESTRING; length = 15; }
        else if (match_ci(s, p, end, "multipoint")) { h.family = MULTIPOINT; length = 10; }
        else if (match_ci(s, p, end, "polygon")) { h.family = POLYGON; length = 7; }
        else if (match_ci(s, p, end, "linestring")) { h.family = LINESTRING; length = 10; }
        else if (match_ci(s, p, end, "point")) { h.family = POINT; length = 5; }
        else return h;
        p += length;
        // A dimension is Z, M or ZM, attached to the keyword or after whitespace,
        // and must itself end at whitespace, '(' or the end of the row.
        auto dimension = [&](uint64_t& q) -> int {
            const uint8_t c = ascii_lower(s[q]);
            if (c == 'm') { ++q; return CUGEO_GEOMETRY_CUDA_XYM; }
            ++q;
            if (q < end && ascii_lower(s[q]) == 'm') { ++q; return CUGEO_GEOMETRY_CUDA_XYZM; }
            return CUGEO_GEOMETRY_CUDA_XYZ;
        };
        auto dimension_start = [&](uint64_t q) {
            return q < end && (ascii_lower(s[q]) == 'z' || ascii_lower(s[q]) == 'm');
        };
        auto delimited = [&](uint64_t q) { return q >= end || is_space(s[q]) || s[q] == '('; };
        if (dimension_start(p)) {
            h.dims = dimension(p);
            if (!delimited(p)) return h;
        } else if (p >= end || !(is_space(s[p]) || s[p] == '(')) {
            return h;
        }
        p = skip_space(s, p, end);
        if (h.dims < 0 && dimension_start(p)) {
            h.dims = dimension(p);
            if (!delimited(p)) return h;
            p = skip_space(s, p, end);
        }
        if (match_ci(s, p, end, "empty")) {
            if (skip_space(s, p + 5, end) != end) return h;
            h.empty = true;
        } else if (p < end && s[p] == '(') {
            h.body = p;
        } else {
            return h;
        }
        h.status = h.family == COLLECTION ? ROW_GEOMETRY_COLLECTION : ROW_VALID;
        return h;
    }

    template <bool Validate, class Visitor>
    __device__ static uint8_t walk(const uint8_t* s, uint64_t p, uint64_t end, uint8_t family, int& dims, Visitor& v) {
        enum Previous : uint8_t { START, OPEN, CLOSE, COMMA, NUMBER };
        // Depth at which coordinates appear; a bare MultiPoint member's is 1.
        const int coordinate_depth = family == POINT || family == LINESTRING ? 1 : family == MULTIPOLYGON ? 3 : 2;
        const bool ring_family = family == POLYGON || family == MULTIPOLYGON;
        const bool multi = family >= MULTIPOINT;
        const bool declared = dims >= 0;
        int depth = 0;
        Previous previous = START;
        unsigned ordinates = 0;
        Tokens token;
        uint64_t first_x = 0, first_y = 0, last_x = 0, last_y = 0, sequence = 0;

        auto finish_vertex = [&]() -> uint8_t {
            if (dims < 0) {
                if (ordinates < 2) return ROW_DIMENSION;
                dims = ordinates == 2 ? CUGEO_GEOMETRY_CUDA_XY : ordinates == 3 ? CUGEO_GEOMETRY_CUDA_XYZ : CUGEO_GEOMETRY_CUDA_XYZM;
            } else if (ordinates != ordinate_count(dims)) {
                return ROW_DIMENSION;
            }
            if (Validate && ring_family) {
                if (!sequence) { first_x = token.t0; first_y = token.t1; }
                last_x = token.t0; last_y = token.t1;
            }
            if (family == MULTIPOINT && depth == 1) { v.part(); v.ring(); }
            v.vertex(token, dims);
            ++sequence;
            return 0;
        };
        auto finish_sequence = [&]() -> uint8_t {
            switch (family) {
            case POINT: return sequence == 1 ? 0 : ROW_CARDINALITY;
            case LINESTRING:
            case MULTILINESTRING: return sequence >= 2 ? 0 : ROW_CARDINALITY;
            case MULTIPOINT: return sequence == 1 ? 0 : ROW_CARDINALITY;
            default:
                if (sequence < 4) return ROW_CARDINALITY;
                // XY closure on the converted values (see same_bits).
                return Validate ? v.close_ring(s, end, first_x, first_y, last_x, last_y) : uint8_t(0);
            }
        };

        for (;;) {
            p = skip_space(s, p, end);
            if (p >= end) return ROW_MALFORMED;  // the body never closed
            const uint8_t c = s[p];
            if (c == '(') {
                if (previous != START && previous != OPEN && previous != COMMA) return ROW_MALFORMED;
                ++depth;
                if (depth > coordinate_depth) return ROW_MALFORMED;
                switch (family) {
                // A Point is one part of one single-vertex sequence in the
                // region layout (a CUGEO_GEOMETRY_CUDA_ANY column mixing Points with
                // regions, as the WKB decoder lays it out); the Point layout
                // ignores parts and rings.
                case POINT:
                case LINESTRING: v.part(); v.ring(); break;
                case POLYGON: if (depth == 1) v.part(); else v.ring(); break;
                case MULTILINESTRING: if (depth == 2) { v.part(); v.ring(); } break;
                case MULTIPOLYGON: if (depth == 2) v.part(); else if (depth == 3) v.ring(); break;
                case MULTIPOINT: if (depth == 2) { v.part(); v.ring(); } break;
                default: break;
                }
                if (depth == coordinate_depth) sequence = 0;
                previous = OPEN;
                ++p;
            } else if (c == ')') {
                if (previous == NUMBER) {
                    if (const uint8_t e = finish_vertex()) return e;
                } else if (previous != CLOSE) {
                    return ROW_MALFORMED;  // "()", "(,)" or a trailing comma
                }
                if (depth == coordinate_depth)
                    if (const uint8_t e = finish_sequence()) return e;
                --depth;
                previous = CLOSE;
                ++p;
                if (!depth) return skip_space(s, p, end) == end ? 0 : ROW_MALFORMED;
            } else if (c == ',') {
                if (previous == NUMBER) {
                    if (const uint8_t e = finish_vertex()) return e;
                } else if (previous != CLOSE) {
                    return ROW_MALFORMED;
                }
                previous = COMMA;
                ++p;
            } else if (is_number_start(c)) {
                if (depth != coordinate_depth && !(family == MULTIPOINT && depth == 1)) return ROW_MALFORMED;
                if (previous == NUMBER) {
                    if (ordinates == 4) return ROW_DIMENSION;
                } else if (previous == OPEN || previous == COMMA) {
                    ordinates = 0;
                } else {
                    return ROW_MALFORMED;
                }
                const DecimalToken t = scan_decimal(s, p, end);
                if (!t.valid) return ROW_INVALID_NUMBER;
                if (t.end < end && !(is_space(s[t.end]) || s[t.end] == ',' || s[t.end] == ')'))
                    return ROW_MALFORMED;
                if (Validate)
                    if (const uint8_t e = v.ordinate(s, p, t)) return e;
                token.set(ordinates++, p);
                p = t.end;
                previous = NUMBER;
            } else if (multi && depth == 1 && (previous == OPEN || previous == COMMA) && match_ci(s, p, end, "empty")) {
                p = skip_space(s, p + 5, end);
                if (p >= end || (s[p] != ',' && s[p] != ')')) return ROW_MALFORMED;
                if (!declared) {
                    if (dims >= 0 && dims != CUGEO_GEOMETRY_CUDA_XY) return ROW_DIMENSION;
                    dims = CUGEO_GEOMETRY_CUDA_XY;
                }
                v.part();
                previous = CLOSE;
            } else {
                return ROW_MALFORMED;
            }
        }
    }

};

std::atomic<int> ready_cache[128];
}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_wkt_ready() {
    // Every reader kernel is budgeted at zero local memory: the exact
    // converter's big integers live in shared memory.
    const ReaderKernels<WktGrammar> kernels;
    return kernels_ready(ready_cache, kernels.list, kernels.count);
}
extern "C" int cugeo_geometry_cuda_cpp_wkt_plan_rows(const uint8_t* chars, uint64_t chars_bytes, const void* offsets,
                                       uint32_t offset_width, const uint8_t* validity, uint64_t validity_bit_offset,
                                       uint64_t rows, int32_t srid, uint32_t kind, uint8_t* row_status,
                                       uint32_t* row_info, cugeo_geometry_cuda_cpp_text_counts* counts, cugeo_geometry_cuda_cpp_text_status* status,
                                       void* scratch, uint64_t scratch_bytes, void* stream, uint64_t* launches, uint32_t flags) {
    if ((offset_width != 4 && offset_width != 8) || !counts || !status || (rows && (!row_status || !row_info || !scratch)) ||
        (kind != CUGEO_GEOMETRY_CUDA_POINT && kind != CUGEO_GEOMETRY_CUDA_REGION && kind != CUGEO_GEOMETRY_CUDA_ANY))
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    return with_rows(offset_width, offsets, validity, validity_bit_offset, [&](auto source) {
        return plan<WktGrammar>(chars, chars_bytes, source, rows, srid, kind, row_status, row_info, counts, status,
                                static_cast<uint8_t*>(scratch), scratch_bytes, s, launches, (flags & CUGEO_GEOMETRY_CUDA_WKT_EXPLICIT_SRID) != 0);
    });
}
extern "C" int cugeo_geometry_cuda_cpp_wkt_emit(const uint8_t* chars, uint64_t chars_bytes, const void* offsets,
                                  uint32_t offset_width, uint64_t rows, const uint32_t* row_info,
                                  const cugeo_geometry_cuda_cpp_text_counts* counts, uint32_t kind, double* coordinates,
                                  uint64_t vertices, uint8_t* states, uint8_t* dimensions, uint8_t* families,
                                  uint8_t null_family, uint64_t* row_parts, uint64_t* part_rings, uint64_t parts,
                                  uint64_t* ring_coordinates, uint64_t rings, uint64_t exact_slots, void* scratch,
                                  uint64_t scratch_bytes, void* stream, uint64_t* launches) {
    const bool region = kind == CUGEO_GEOMETRY_CUDA_REGION;
    if ((offset_width != 4 && offset_width != 8) || (!region && kind != CUGEO_GEOMETRY_CUDA_POINT) || (!region && vertices != rows) ||
        (region && ((rows && !families) || !row_parts || !part_rings || !ring_coordinates)) ||
        vertices > UINT64_MAX / 8 || exact_slots > vertices * 4)
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    return with_rows(offset_width, offsets, nullptr, 0, [&](auto source) {
        return emit<WktGrammar>(chars, chars_bytes, source, rows, row_info, counts, region, coordinates, vertices,
                                states, dimensions, families, null_family, row_parts, part_rings, parts,
                                ring_coordinates, rings, exact_slots, scratch, scratch_bytes, s, launches);
    });
}

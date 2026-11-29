// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The GPU GeoJSON geometry reader: RFC 7946 Geometry objects on the shared
// plan-then-emit text geometry reader (text/geometry_reader.cuh), with the
// exact binary64 parser shared with WKT.
#include "geojson_read.h"
#include "text/geometry_reader.cuh"
#include "text/json.cuh"

namespace {
using namespace cugeo_geometry_cuda::text;
using namespace cugeo_geometry_cuda::text::reader;

// GeoJSON-only row statuses (public CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_*). The shared codes
// keep their WKT numbering; SRID_MISMATCH is the GeoJSON CRS status.
constexpr uint8_t ROW_TYPE = 27, ROW_NESTING = 28, ROW_DUPLICATE_MEMBER = 29;
static_assert(unsigned(CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_TYPE) == ROW_TYPE && unsigned(CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NESTING) == ROW_NESTING &&
                  unsigned(CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DUPLICATE_MEMBER) == ROW_DUPLICATE_MEMBER &&
                  unsigned(CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS) == unsigned(ROW_SRID_MISMATCH) &&
                  unsigned(CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_BAD_OFFSETS) == unsigned(ROW_BAD_OFFSETS),
              "GeoJSON row status numbering");

// The value of a "type" member: a geometry family (COLLECTION for
// GeometryCollection), or 0 for any other string.
__device__ __forceinline__ uint8_t classify_type(const uint8_t* s, uint64_t p, uint64_t q) {
    if (json::string_equals(s, p, q, "Point")) return POINT;
    if (json::string_equals(s, p, q, "LineString")) return LINESTRING;
    if (json::string_equals(s, p, q, "Polygon")) return POLYGON;
    if (json::string_equals(s, p, q, "MultiPoint")) return MULTIPOINT;
    if (json::string_equals(s, p, q, "MultiLineString")) return MULTILINESTRING;
    if (json::string_equals(s, p, q, "MultiPolygon")) return MULTIPOLYGON;
    if (json::string_equals(s, p, q, "GeometryCollection")) return COLLECTION;
    return 0;
}
// Array depth at which a family's positions appear inside "coordinates".
__device__ __forceinline__ int position_depth(uint8_t family) {
    return family == POINT ? 1 : family == LINESTRING || family == MULTIPOINT ? 2
         : family == POLYGON || family == MULTILINESTRING ? 3 : 4;
}

struct GeoJsonGrammar {
    // The Geometry object (or null) of one row. Every member is validated as
    // JSON (Validate or not: emission needs the same member walk to find
    // "coordinates"). Precedence: JSON syntax and nesting, then a duplicate
    // "type"/"coordinates"/"crs", then "type" (missing, not a string or not
    // a geometry type), GeometryCollection, then "coordinates" (missing or
    // not an array: MALFORMED). A non-null "crs" other than OGC CRS84 is
    // recorded as an SRID mismatch (decided after the coordinates' structure,
    // as for EWKT). The column SRID is always 4326 (the provider rejects any
    // other binding), so CRS84 always meets it.
    template <bool Validate>
    __device__ static Header header(const uint8_t* s, uint64_t begin, uint64_t end, int32_t /*srid*/, bool /*explicit_srid*/ = false) {
        Header h{ROW_MALFORMED, 0, -1, false, false, end};
        uint64_t p = json::skip_ws(s, begin, end);
        if (match_exact(s, p, end, "null")) {
            if (json::skip_ws(s, p + 4, end) == end) h.status = ROW_NULL;
            return h;
        }
        if (p >= end || s[p] != '{') return h;
        p = json::skip_ws(s, p + 1, end);
        uint64_t coordinates = json::npos;
        unsigned types = 0, coordinate_members = 0, crs_members = 0;
        uint8_t family = 0, crs = json::CRS_NULL;
        bool type_string = false;
        if (p < end && s[p] == '}') {
            ++p;
        } else {
            for (;;) {
                if (p >= end || s[p] != '"') return h;
                const uint64_t key_end = json::scan_string(s, p, end);
                if (key_end == json::npos) return h;
                const bool type_key = json::string_equals(s, p, key_end, "type");
                const bool coordinates_key = !type_key && json::string_equals(s, p, key_end, "coordinates");
                const bool crs_key = !type_key && !coordinates_key && json::string_equals(s, p, key_end, "crs");
                p = json::skip_ws(s, key_end, end);
                if (p >= end || s[p] != ':') return h;
                p = json::skip_ws(s, p + 1, end);
                const json::Skip value = json::skip_value(s, p, end, json::max_nesting - 1);
                if (value.error) {
                    h.status = value.error == json::NESTING ? ROW_NESTING : ROW_MALFORMED;
                    return h;
                }
                if (type_key) {
                    ++types;
                    type_string = s[p] == '"';
                    family = type_string ? classify_type(s, p, value.end) : 0;
                } else if (coordinates_key) {
                    ++coordinate_members;
                    coordinates = p;
                } else if (crs_key) {
                    ++crs_members;
                    if (Validate) crs = json::classify_crs(s, p, value.end);
                }
                p = json::skip_ws(s, value.end, end);
                if (p >= end) return h;
                if (s[p] == '}') { ++p; break; }
                if (s[p] != ',') return h;
                p = json::skip_ws(s, p + 1, end);
            }
        }
        if (json::skip_ws(s, p, end) != end) return h;  // trailing text
        if (types > 1 || coordinate_members > 1 || crs_members > 1) { h.status = ROW_DUPLICATE_MEMBER; return h; }
        if (!types || !family) { h.status = ROW_TYPE; return h; }
        h.family = family;
        if (family == COLLECTION) { h.status = ROW_GEOMETRY_COLLECTION; return h; }
        if (!coordinate_members || s[coordinates] != '[') return h;
        // "coordinates": [] is EMPTY (POINT EMPTY and so on).
        const uint64_t first = json::skip_ws(s, coordinates + 1, end);
        h.empty = first < end && s[first] == ']';
        h.body = coordinates;
        if (Validate) h.srid_mismatch = crs == json::CRS_OTHER;
        h.status = ROW_VALID;
        return h;
    }

    template <bool Validate, class Visitor>
    __device__ static uint8_t walk(const uint8_t* s, uint64_t p, uint64_t end, uint8_t family, int& dims, Visitor& v) {
        enum Previous : uint8_t { START, OPEN, CLOSE, COMMA, NUMBER };
        const int positions = position_depth(family);
        const bool ring_family = family == POLYGON || family == MULTIPOLYGON;
        const bool multi = family >= MULTIPOINT;
        uint64_t pending = 0;  // empty members before the first member with positions
        bool occupied = false;
        auto member = [&]() {
            for (; pending; --pending) v.part();
            occupied = true;
            v.part();
        };
        int depth = 0;
        Previous previous = START;
        unsigned ordinates = 0;
        Tokens token;
        uint64_t first_x = 0, first_y = 0, last_x = 0, last_y = 0, sequence = 0;

        auto finish_vertex = [&]() -> uint8_t {
            if (ordinates < 2) return ROW_DIMENSION;
            if (dims < 0) dims = ordinates == 2 ? CUGEO_GEOMETRY_CUDA_XY : CUGEO_GEOMETRY_CUDA_XYZ;
            else if (ordinates != ordinate_count(dims)) return ROW_DIMENSION;
            if (Validate && ring_family) {
                if (!sequence) { first_x = token.t0; first_y = token.t1; }
                last_x = token.t0; last_y = token.t1;
            }
            v.vertex(token, dims);
            ++sequence;
            return 0;
        };
        auto finish_sequence = [&]() -> uint8_t {
            switch (family) {
            case LINESTRING:
            case MULTILINESTRING: return sequence >= 2 ? 0 : ROW_CARDINALITY;
            case POLYGON:
            case MULTIPOLYGON:
                if (sequence < 4) return ROW_CARDINALITY;
                return Validate ? v.close_ring(s, end, first_x, first_y, last_x, last_y) : uint8_t(0);
            default: return 0;
            }
        };

        for (;;) {
            p = json::skip_ws(s, p, end);
            if (p >= end) return ROW_MALFORMED;
            const uint8_t c = s[p];
            if (c == '[') {
                if (previous == NUMBER || previous == CLOSE) return ROW_MALFORMED;
                if (previous == COMMA && depth == positions) return ROW_MALFORMED;
                ++depth;
                if (depth > positions) return ROW_MALFORMED;
                const uint64_t q = json::skip_ws(s, p + 1, end);
                if (q < end && s[q] == ']') {
                    // An empty array below the top level (header decides an
                    // empty "coordinates").
                    if (depth == 1) return ROW_MALFORMED;
                    if (multi && depth == 2) {
                        if (occupied) v.part();
                        else ++pending;
                        --depth;
                        previous = CLOSE;
                        p = q + 1;
                        continue;
                    }
                    if (depth == positions) return ROW_DIMENSION;
                    return ROW_CARDINALITY;  // an empty ring
                }
                switch (family) {
                // A Point is one part of one single-vertex sequence in the
                // region layout (see the WKT grammar).
                case POINT:
                case LINESTRING: if (depth == 1) { v.part(); v.ring(); } break;
                case POLYGON: if (depth == 1) v.part(); else if (depth == 2) v.ring(); break;
                case MULTIPOINT:
                case MULTILINESTRING: if (depth == 2) { member(); v.ring(); } break;
                case MULTIPOLYGON: if (depth == 2) member(); else if (depth == 3) v.ring(); break;
                default: break;
                }
                if (depth == positions - 1) sequence = 0;
                if (depth == positions) ordinates = 0;
                previous = OPEN;
                ++p;
            } else if (c == ']') {
                if (previous == NUMBER) {
                    if (const uint8_t e = finish_vertex()) return e;
                } else if (previous != CLOSE) {
                    return ROW_MALFORMED;
                }
                if (depth == positions - 1)
                    if (const uint8_t e = finish_sequence()) return e;
                --depth;
                previous = CLOSE;
                ++p;
                if (!depth) return 0;
            } else if (c == ',') {
                if (previous != NUMBER && previous != CLOSE) return ROW_MALFORMED;
                previous = COMMA;
                ++p;
            } else if (c == '-' || is_digit(c)) {
                if (depth != positions || (previous != OPEN && previous != COMMA)) return ROW_MALFORMED;
                if (ordinates == 3) return ROW_DIMENSION;
                const uint64_t q = json::scan_number(s, p, end);
                if (q == json::npos) return ROW_INVALID_NUMBER;
                const DecimalToken t = scan_decimal(s, p, end);
                if (!t.valid || t.end != q) return ROW_INVALID_NUMBER;
                if (q < end && !(is_space(s[q]) || s[q] == ',' || s[q] == ']')) return ROW_MALFORMED;
                if (Validate)
                    if (const uint8_t e = v.ordinate(s, p, t)) return e;
                token.set(ordinates++, p);
                p = q;
                previous = NUMBER;
            } else {
                return ROW_MALFORMED;
            }
        }
    }
};

std::atomic<int> ready_cache[128];
}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_geojson_ready() {
    // Every reader kernel is budgeted at zero local memory: the exact
    // converter's big integers live in shared memory.
    const ReaderKernels<GeoJsonGrammar> kernels;
    return kernels_ready(ready_cache, kernels.list, kernels.count);
}
extern "C" int cugeo_geometry_cuda_cpp_geojson_plan_rows(const uint8_t* chars, uint64_t chars_bytes, const void* rows_addressing,
                                           uint32_t row_width, const uint8_t* validity, uint64_t validity_bit_offset,
                                           uint64_t rows, int32_t srid, uint32_t kind, uint8_t* row_status,
                                           uint32_t* row_info, cugeo_geometry_cuda_cpp_text_counts* counts,
                                           cugeo_geometry_cuda_cpp_text_status* status, void* scratch, uint64_t scratch_bytes,
                                           void* stream, uint64_t* launches, uint32_t /*flags*/) {
    if ((row_width != 4 && row_width != 8 && row_width != 16) || !counts || !status ||
        (rows && (!row_status || !row_info || !scratch || !rows_addressing)) ||
        (kind != CUGEO_GEOMETRY_CUDA_POINT && kind != CUGEO_GEOMETRY_CUDA_REGION && kind != CUGEO_GEOMETRY_CUDA_ANY))
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    return with_rows(row_width, rows_addressing, validity, validity_bit_offset, [&](auto source) {
        return plan<GeoJsonGrammar>(chars, chars_bytes, source, rows, srid, kind, row_status, row_info, counts, status,
                                    static_cast<uint8_t*>(scratch), scratch_bytes, s, launches, false);
    });
}
extern "C" int cugeo_geometry_cuda_cpp_geojson_emit(const uint8_t* chars, uint64_t chars_bytes, const void* rows_addressing,
                                      uint32_t row_width, uint64_t rows, const uint32_t* row_info,
                                      const cugeo_geometry_cuda_cpp_text_counts* counts, uint32_t kind, double* coordinates,
                                      uint64_t vertices, uint8_t* states, uint8_t* dimensions, uint8_t* families,
                                      uint8_t null_family, uint64_t* row_parts, uint64_t* part_rings, uint64_t parts,
                                      uint64_t* ring_coordinates, uint64_t rings, uint64_t exact_slots, void* scratch,
                                      uint64_t scratch_bytes, void* stream, uint64_t* launches) {
    const bool region = kind == CUGEO_GEOMETRY_CUDA_REGION;
    if ((row_width != 4 && row_width != 8 && row_width != 16) || (!region && kind != CUGEO_GEOMETRY_CUDA_POINT) ||
        (!region && vertices != rows) ||
        (region && ((rows && !families) || !row_parts || !part_rings || !ring_coordinates)) ||
        vertices > UINT64_MAX / 8 || exact_slots > vertices * 4)
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    return with_rows(row_width, rows_addressing, nullptr, 0, [&](auto source) {
        return emit<GeoJsonGrammar>(chars, chars_bytes, source, rows, row_info, counts, region, coordinates, vertices,
                                    states, dimensions, families, null_family, row_parts, part_rings, parts,
                                    ring_coordinates, rings, exact_slots, scratch, scratch_bytes, s, launches);
    });
}

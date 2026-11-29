// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The GeoJSON document framer (geojson_frame.h): byte-parallel structure
// from the shared text-scan primitives, then serial RFC 8259 validation of
// the root and of each Feature, one thread each.
#include "geojson_frame.h"
#include "text/json.cuh"
#include "text/scan_primitives.cuh"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <cuda_runtime.h>
#include <atomic>

namespace {
using namespace cugeo_geometry_cuda::text;
using json::npos;

constexpr uint64_t no_error = UINT64_MAX;
// Bracket depth is resident for at most this many bytes at a time
// (4 bytes each).
constexpr uint64_t depth_chunk = uint64_t(64) << 20;
constexpr uint8_t RS = 0x1E;  // RFC 8142 record separator

// Private root_members bits.
constexpr uint32_t root_type_count = 1u << 0;   // two bits: 0, 1 or "2+"
constexpr uint32_t root_type_ok = 1u << 4;
constexpr uint32_t root_crs_count = 1u << 8;    // two bits

__device__ __forceinline__ void record(uint64_t* slot, uint64_t offset, unsigned status) {
    atomicMin(reinterpret_cast<unsigned long long*>(slot), static_cast<unsigned long long>((offset << 8) | status));
}
__device__ __forceinline__ void record_feature(cugeo_geometry_cuda_cpp_geojson_frame_state* state, uint64_t feature,
                                               uint64_t offset, unsigned status) {
    record(&state->feature_error, offset, status);
    atomicMin(reinterpret_cast<unsigned long long*>(&state->feature_index), static_cast<unsigned long long>(feature));
}
__device__ __forceinline__ unsigned json_error(uint8_t error) {
    return error == json::NESTING ? CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NESTING : CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED;
}
// A byte a separator may not contain: NOT_FEATURE when it begins some other
// JSON value (an array, string, number or literal element), else MALFORMED.
__device__ __forceinline__ unsigned separator_error(uint8_t c) {
    return c == '[' || c == '"' || c == '-' || is_digit(c) || c == 't' || c == 'f' || c == 'n'
               ? CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NOT_FEATURE
               : CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED;
}

__global__ void init_state(cugeo_geometry_cuda_cpp_geojson_frame_state* state, const uint8_t* chars, uint64_t chars_bytes) {
    const bool bom = chars_bytes >= 3 && chars[0] == 0xEF && chars[1] == 0xBB && chars[2] == 0xBF;
    *state = {0, npos, npos, no_error, no_error, no_error, bom ? 3u : 0u,
              bom ? uint32_t(CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_BOM) : 0u, 0u, 0};
}

// Root members of a FeatureCollection, from p (just after '{' before the
// array, or just after the array's ']'), until the "features" array opens or
// the root closes. The root is at depth 1, so member values may nest 127
// levels.
__device__ void root_members(const uint8_t* s, uint64_t p, uint64_t end, cugeo_geometry_cuda_cpp_geojson_frame_state* state,
                             bool before_features) {
    uint32_t members = state->root_members;
    auto fail = [&](uint64_t offset, unsigned status) {
        record(&state->root_error, offset, status);
        state->root_members = members;
    };
    p = json::skip_ws(s, p, end);
    if (p >= end) return fail(end, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
    bool close = s[p] == '}';
    if (!before_features && !close) {
        if (s[p] != ',') return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
        p = json::skip_ws(s, p + 1, end);
    }
    while (!close) {
        if (p >= end || s[p] != '"') return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
        const uint64_t key = p, key_end = json::scan_string(s, p, end);
        if (key_end == npos) return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
        const bool features = json::string_equals(s, p, key_end, "features");
        const bool type = !features && json::string_equals(s, p, key_end, "type");
        const bool crs = !features && !type && json::string_equals(s, p, key_end, "crs");
        p = json::skip_ws(s, key_end, end);
        if (p >= end || s[p] != ':') return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
        p = json::skip_ws(s, p + 1, end);
        if (features) {
            if (!before_features) return fail(key, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_DUPLICATE_MEMBER);
            if (p >= end || s[p] != '[') {
                const json::Skip v = json::skip_value(s, p, end, json::max_nesting - 1);
                return fail(v.error ? v.end : p, v.error ? json_error(v.error) : CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_FEATURES);
            }
            state->array_open = p;
            state->root_members = members;
            return;
        }
        const json::Skip v = json::skip_value(s, p, end, json::max_nesting - 1);
        if (v.error) return fail(v.end, json_error(v.error));
        if (type) {
            if (members & (root_type_count * 3)) return fail(key, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_DUPLICATE_MEMBER);
            members += root_type_count;
            if (s[p] != '"' || !json::string_equals(s, p, v.end, "FeatureCollection"))
                return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NOT_FEATURE_COLLECTION);
            members |= root_type_ok;
        } else if (crs) {
            if (members & (root_crs_count * 3)) return fail(key, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_DUPLICATE_MEMBER);
            members += root_crs_count;
            const uint8_t kind = json::classify_crs(s, p, v.end);
            if (kind == json::CRS_OTHER) return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_CRS);
            if (kind == json::CRS_CRS84) atomicOr(&state->flags, uint32_t(CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_CRS84));
        }
        p = json::skip_ws(s, v.end, end);
        if (p >= end) return fail(end, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
        if (s[p] == '}') break;
        if (s[p] != ',') return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
        p = json::skip_ws(s, p + 1, end);
    }
    // p is the root's closing brace.
    if (!(members & root_type_ok)) fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NOT_FEATURE_COLLECTION);
    if (before_features) return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_FEATURES);
    const uint64_t after = json::skip_ws(s, p + 1, end);
    if (after != end) return fail(after, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
    state->root_members = members;
}

// Pass 2: the root up to the "features" array.
template <int = 0>
__global__ void root_prefix(const uint8_t* s, uint64_t end, cugeo_geometry_cuda_cpp_geojson_frame_state* state) {
    const uint64_t p = json::skip_ws(s, state->body_begin, end);
    if (p >= end) return record(&state->root_error, end, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
    if (s[p] != '{') {
        const json::Skip v = json::skip_value(s, p, end);
        return record(&state->root_error, v.error ? v.end : p,
                      v.error ? json_error(v.error) : CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NOT_FEATURE_COLLECTION);
    }
    root_members(s, p + 1, end, state, true);
}

// Pass 3, per depth chunk: replaces the chunk's quote-state bytes by
// Feature-start flags and finds the "features" array's closing bracket.
template <int = 0>
__global__ void flag_chunk(const uint8_t* chars, uint8_t* quote_flags, const int32_t* depth, uint64_t begin,
                           uint64_t count, uint32_t mode, cugeo_geometry_cuda_cpp_geojson_frame_state* state) {
    const bool collection = mode == CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION;
    const uint64_t open = state->array_open;
    const bool active = !collection || open != npos;
    const int32_t target = collection ? 3 : 1;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t g = begin + i;
        const uint8_t c = chars[g];
        const bool outside = !in_string(quote_flags[g]);
        const bool after = !collection || (active && g > open);
        if (collection && after && outside && c == ']' && depth[i] == 1)
            atomicMin(reinterpret_cast<unsigned long long*>(&state->array_close), static_cast<unsigned long long>(g));
        quote_flags[g] = uint8_t(active && after && outside && c == '{' && depth[i] == target);
    }
}

struct Candidate {
    const uint8_t* flags;
    const uint64_t* close;  // the array's ']' (FEATURE_COLLECTION) or null
    __host__ __device__ bool operator()(uint64_t i) const { return flags[i] && (!close || i < *close); }
};

// The value of a Feature member must start with one of these.
__device__ __forceinline__ bool object_or_null(const uint8_t* s, uint64_t p, uint64_t q) {
    return s[p] == '{' || (q - p == 4 && match_exact(s, p, q, "null"));
}

// Pass 5: one Feature and the separator after it.
struct Spans {
    uint64_t* feature;
    uint64_t* geometry;
    uint64_t* properties;
    uint64_t* id;
    uint64_t* members;  // private: each validated properties object, for the duplicate-name pass
};
__device__ __forceinline__ void put(uint64_t* spans, uint64_t k, uint64_t begin, uint64_t end) {
    if (spans) {
        spans[2 * k] = begin;
        spans[2 * k + 1] = end;
    }
}
// One Feature [start, ...) and the separator up to next (the following
// Feature's start, or the array's end): validation, spans and the first
// defect. Early returns rather than a goto keep the control flow structured,
// so the kernel needs no stack.
__device__ __forceinline__ void walk_feature(const uint8_t* s, uint64_t end, bool collection, uint64_t k, uint64_t n,
                                             uint64_t start, uint64_t next, uint64_t first, const Spans& spans,
                                             cugeo_geometry_cuda_cpp_geojson_frame_state* state) {
    uint64_t geometry_begin = 0, geometry_end = 0, properties_begin = npos, properties_end = npos,
             id_begin = npos, id_end = npos;
    unsigned types = 0, geometries = 0, properties = 0, ids = 0, crss = 0;
    bool feature_type = false;
    uint64_t p = json::skip_ws(s, start + 1, end), feature_end = npos;
    auto fail = [&](uint64_t offset, unsigned status) { record_feature(state, k, offset, status); };
    // The separator before the first Feature.
    if (k == 0)
        for (uint64_t q = first; q < start; ++q)
            if (!is_space(s[q]) && !(!collection && s[q] == RS))
                return fail(q, separator_error(s[q]));
    if (p < end && s[p] == '}') {
        feature_end = p + 1;
    } else {
        for (;;) {
            if (p >= end || s[p] != '"') return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
            const uint64_t key = p, key_end = json::scan_string(s, p, end);
            if (key_end == npos) return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
            const bool type_key = json::string_equals(s, p, key_end, "type");
            const bool geometry_key = !type_key && json::string_equals(s, p, key_end, "geometry");
            const bool properties_key = !type_key && !geometry_key && json::string_equals(s, p, key_end, "properties");
            const bool id_key = !type_key && !geometry_key && !properties_key && json::string_equals(s, p, key_end, "id");
            const bool crs_key = !type_key && !geometry_key && !properties_key && !id_key &&
                                 json::string_equals(s, p, key_end, "crs");
            p = json::skip_ws(s, key_end, end);
            if (p >= end || s[p] != ':') return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
            p = json::skip_ws(s, p + 1, end);
            const json::Skip v = json::skip_value(s, p, end, json::max_nesting - 1);
            if (v.error) return fail(v.end, json_error(v.error));
            if ((type_key && types) || (geometry_key && geometries) || (properties_key && properties) ||
                (id_key && ids) || (crs_key && crss))
                return fail(key, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_DUPLICATE_MEMBER);
            if (type_key) {
                ++types;
                feature_type = s[p] == '"' && json::string_equals(s, p, v.end, "Feature");
                if (!feature_type) return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NOT_FEATURE);
            } else if (geometry_key) {
                ++geometries;
                if (!object_or_null(s, p, v.end)) return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_FEATURE_MEMBER);
                geometry_begin = p;
                geometry_end = v.end;
            } else if (properties_key) {
                ++properties;
                if (!object_or_null(s, p, v.end)) return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_FEATURE_MEMBER);
                // Property names become column names, each once: the object
                // goes to the parallel duplicate-name pass (a repeated name
                // is reported at its second key, and errors combine by
                // lowest offset, as if this walk stopped there).
                if (s[p] == '{') put(spans.members, k, p, v.end);
                properties_begin = p;
                properties_end = v.end;
            } else if (id_key) {
                ++ids;
                if (!(s[p] == '"' || s[p] == '-' || is_digit(s[p])))
                    return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_FEATURE_MEMBER);
                id_begin = p;
                id_end = v.end;
            } else if (crs_key) {
                ++crss;
                const uint8_t crs = json::classify_crs(s, p, v.end);
                if (crs == json::CRS_OTHER) return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_CRS);
                if (crs == json::CRS_CRS84) atomicOr(&state->flags, uint32_t(CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_CRS84));
            }
            p = json::skip_ws(s, v.end, end);
            if (p >= end) return fail(end, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
            if (s[p] == '}') { feature_end = p + 1; break; }
            if (s[p] != ',') return fail(p, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
            p = json::skip_ws(s, p + 1, end);
        }
    }
    if (!types) return fail(feature_end - 1, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NOT_FEATURE);
    if (!geometries) return fail(feature_end - 1, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_FEATURE_MEMBER);
    if (properties_begin == npos) properties_begin = properties_end = feature_end;
    if (id_begin == npos) id_begin = id_end = feature_end;
    put(spans.feature, k, start, feature_end);
    put(spans.geometry, k, geometry_begin, geometry_end);
    put(spans.properties, k, properties_begin, properties_end);
    put(spans.id, k, id_begin, id_end);
    // The separator after this Feature: a comma between collection
    // members; whitespace and RS with a line break (LF or RS) between
    // sequence records; only whitespace (and RS) after the last one.
    if (feature_end > next) {
        fail(next, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
    } else {
        // A comma after the last Feature is reported where it stands only
        // when nothing but whitespace follows it (else the element after it
        // is the defect).
        bool record_break = false;
        uint64_t comma = npos;
        for (uint64_t q = feature_end; q < next; ++q) {
            const uint8_t c = s[q];
            if (collection && c == ',' && comma == npos) { comma = q; continue; }
            if (is_space(c) || (!collection && c == RS)) {
                record_break = record_break || c == '\n' || c == RS;
                continue;
            }
            return fail(q, c == ',' ? CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED : separator_error(c));
        }
        if (k + 1 < n && (collection ? comma == npos : !record_break)) fail(next, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
        if (k + 1 >= n && comma != npos) fail(comma, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
    }
}
template <int = 0>
// No __launch_bounds__: with one, ptxas spills the walker to local memory.
__global__ void walk_features(const uint8_t* s, uint64_t end, uint32_t mode, const uint64_t* starts,
                              uint64_t capacity, Spans spans, cugeo_geometry_cuda_cpp_geojson_frame_state* state) {
    const bool collection = mode == CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION;
    const uint64_t found = state->features, n = found < capacity ? found : capacity;
    // The array's interior ends at its ']' (a missing one is reported by the
    // root suffix); a sequence ends with the document.
    const uint64_t close = collection ? (state->array_close < end ? state->array_close : end) : end;
    const uint64_t first = collection ? state->array_open + 1 : state->body_begin;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (collection && state->array_open == npos) return;
    // An empty sequence: nothing but separators.
    if (!collection && n == 0 && tid == 0) {
        for (uint64_t p = first; p < end; ++p)
            if (!is_space(s[p]) && s[p] != RS) return record(&state->root_error, p, separator_error(s[p]));
        return;
    }
    for (uint64_t k = tid; k < n; k += uint64_t(blockDim.x) * gridDim.x)
        walk_feature(s, end, collection, k, n, starts[k], k + 1 < n ? starts[k + 1] : close, first, spans, state);
}

// Pass 6: the root after the array (and an empty array's interior).
template <int = 0>
__global__ void root_suffix(const uint8_t* s, uint64_t end, cugeo_geometry_cuda_cpp_geojson_frame_state* state) {
    const uint64_t open = state->array_open;
    if (open == npos) return;
    const uint64_t close = state->array_close;
    if (close == npos) return record(&state->root_error, end, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED);
    if (!state->features)
        for (uint64_t p = open + 1; p < close; ++p)
            if (!is_space(s[p])) return record(&state->root_error, p, separator_error(s[p]));
    root_members(s, close + 1, end, state, false);
}

// Duplicate property names. Pass 7 (one thread per Feature, linear in its
// properties object): count the members; CUB scans the counts. The
// duplicate pass (cugeo_geometry_cuda_cpp_geojson_duplicates) then emits every member's
// key, hashes the decoded names in parallel, sorts the hashes within each
// Feature (CUB segmented stable sort) and compares equal-hash neighbours
// with strings_equal.
template <bool Emit>
__device__ __forceinline__ uint64_t object_members(const uint8_t* s, uint64_t p, uint64_t q, uint64_t* keys) {
    uint64_t r = json::skip_ws(s, p + 1, q), count = 0;
    if (r >= q || s[r] != '"') return 0;
    for (;;) {
        if (Emit) keys[count] = r;
        ++count;
        r = json::skip_ws(s, json::scan_string(s, r, q), q);  // at ':'
        r = json::skip_ws(s, json::skip_value(s, json::skip_ws(s, r + 1, q), q).end, q);
        if (r >= q || s[r] != ',') return count;
        r = json::skip_ws(s, r + 1, q);
    }
}
template <int = 0>
__global__ void count_members(const uint8_t* s, const uint64_t* objects, uint64_t capacity,
                              const cugeo_geometry_cuda_cpp_geojson_frame_state* state, uint64_t* counts) {
    const uint64_t n = state->features < capacity ? state->features : capacity;
    for (uint64_t k = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; k <= capacity;
         k += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t p = k < n ? objects[2 * k] : 0, q = k < n ? objects[2 * k + 1] : 0;
        counts[k] = q > p ? object_members<false>(s, p, q, nullptr) : 0;
    }
}
template <int = 0>
__global__ void emit_members(const uint8_t* s, const uint64_t* objects, uint64_t capacity,
                             const cugeo_geometry_cuda_cpp_geojson_frame_state* state, const uint64_t* offsets, uint64_t* keys) {
    const uint64_t n = state->features < capacity ? state->features : capacity;
    for (uint64_t k = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < n;
         k += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t p = objects[2 * k], q = objects[2 * k + 1];
        if (q > p) object_members<true>(s, p, q, keys + offsets[k]);
    }
}
// FNV-1a over the decoded code points of the key token at p.
template <int = 0>
__global__ void hash_members(const uint8_t* s, uint64_t end, const uint64_t* keys, uint64_t members,
                             uint64_t* hashes, uint32_t* order) {
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < members;
         e += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t p = keys[e], close = json::scan_string(s, p, end) - 1;
        uint64_t h = 0xcbf29ce484222325ull;
        for (uint64_t i = p + 1; i < close;) {
            h ^= json::next_code_point(s, i, close);
            h *= 0x100000001b3ull;
        }
        hashes[e] = h;
        order[e] = uint32_t(e);
    }
}
// Each sorted member whose hash equals its predecessor's (same Feature)
// looks back through the equal-hash run for an equal name; the later key of
// a match is a repeat (stable order keeps document order within a run, so
// a run of one repeated name costs one comparison per member).
template <int = 0>
__global__ void find_duplicates(const uint8_t* s, uint64_t end, const uint64_t* keys, const uint64_t* hashes,
                                const uint32_t* order, uint64_t members, const uint64_t* offsets, uint64_t capacity,
                                cugeo_geometry_cuda_cpp_geojson_frame_state* state) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x + 1; i < members;
         i += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t h = hashes[i];
        if (hashes[i - 1] != h) continue;
        // The Feature of sorted position i: the last offset <= i.
        uint64_t lo = 0, hi = capacity;
        while (lo < hi) {
            const uint64_t mid = lo + (hi - lo + 1) / 2;
            if (offsets[mid] <= i) lo = mid; else hi = mid - 1;
        }
        const uint64_t a = keys[order[i]], a_end = json::scan_string(s, a, end);
        for (uint64_t j = i; j > offsets[lo] && hashes[j - 1] == h; --j) {
            const uint64_t b = keys[order[j - 1]], b_end = json::scan_string(s, b, end);
            if (json::strings_equal(s, a, a_end, b, b_end)) {
                record_feature(state, lo, a > b ? a : b, CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_DUPLICATE_MEMBER);
                break;
            }
        }
    }
}

inline unsigned grid(uint64_t n, unsigned block = 256, uint64_t cap = 65535) {
    const uint64_t b = (n + block - 1) / block;
    return static_cast<unsigned>(b > cap ? cap : b ? b : 1);
}
constexpr uint64_t align256(uint64_t n) { return (n + 255) & ~uint64_t(255); }

// Scratch: [quote/flags N | depth chunk | carries | CUB temp | starts list
// | properties objects (capacity pairs) | member offsets (capacity + 1)].
struct Layout {
    uint64_t chunk, depth_offset, carry_offset, temp_offset, temp_bytes, list_offset, objects_offset,
        member_offsets_offset, bytes;
};
cudaError_t layout(uint64_t chars_bytes, uint64_t capacity, Layout& out, cudaStream_t s) {
    out.chunk = chars_bytes < depth_chunk ? (chars_bytes ? chars_bytes : 1) : depth_chunk;
    size_t quote_bytes = 0, depth_bytes = 0, select_bytes = 0, count_bytes = 0;
    const uint64_t quote_count = chars_bytes < scan_chunk_limit ? chars_bytes : scan_chunk_limit;
    if (auto e = quote_state(nullptr, quote_bytes, nullptr, quote_count, nullptr, nullptr, s)) return e;
    if (auto e = bracket_depth<JsonBrackets, int32_t>(nullptr, depth_bytes, nullptr, nullptr, out.chunk, nullptr,
                                                      nullptr, s))
        return e;
    if (auto e = select_positions_bounded(nullptr, select_bytes, Candidate{nullptr, nullptr}, chars_bytes, nullptr,
                                          capacity, nullptr, s))
        return e;
    if (auto e = count_positions(nullptr, count_bytes, Candidate{nullptr, nullptr}, chars_bytes, nullptr, s)) return e;
    size_t members_bytes = 0;
    if (auto e = cub::DeviceScan::ExclusiveSum(nullptr, members_bytes, static_cast<uint64_t*>(nullptr),
                                               static_cast<uint64_t*>(nullptr), int64_t(capacity + 1), s))
        return e;
    size_t temp = quote_bytes;
    for (size_t b : {depth_bytes, select_bytes, count_bytes, members_bytes}) temp = b > temp ? b : temp;
    out.depth_offset = align256(chars_bytes);
    out.carry_offset = out.depth_offset + align256(out.chunk * 4);
    out.temp_offset = out.carry_offset + 256;
    out.temp_bytes = temp;
    out.list_offset = out.temp_offset + align256(temp);
    out.objects_offset = out.list_offset + align256(capacity * 8);
    out.member_offsets_offset = out.objects_offset + align256(capacity * 16);
    out.bytes = out.member_offsets_offset + align256((capacity + 1) * 8);
    return cudaSuccess;
}

std::atomic<int> ready_cache[128];
}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_geojson_frame_ready() {
    int device = 0;
    if (const auto e = cudaGetDevice(&device)) return e;
    const bool cacheable = device >= 0 && device < 128;
    if (cacheable && ready_cache[device].load(std::memory_order_acquire)) return 0;
    const void* kernels[] = {reinterpret_cast<const void*>(init_state), reinterpret_cast<const void*>(root_prefix<>),
                             reinterpret_cast<const void*>(flag_chunk<>),
                             reinterpret_cast<const void*>(walk_features<>),
                             reinterpret_cast<const void*>(root_suffix<>),
                             reinterpret_cast<const void*>(count_members<>),
                             reinterpret_cast<const void*>(emit_members<>),
                             reinterpret_cast<const void*>(hash_members<>),
                             reinterpret_cast<const void*>(find_duplicates<>)};
    for (const void* kernel : kernels) {
        cudaFuncAttributes attributes{};
        if (const auto e = cudaFuncGetAttributes(&attributes, kernel)) return e;
        if (attributes.localSizeBytes) return cudaErrorInvalidConfiguration;
    }
    if (cacheable) ready_cache[device].store(1, std::memory_order_release);
    return 0;
}
extern "C" int cugeo_geometry_cuda_cpp_geojson_frame_scratch(uint64_t chars_bytes, uint64_t capacity, uint64_t* bytes, void* stream) {
    if (!bytes || chars_bytes >= (uint64_t(1) << 56) || capacity > UINT64_MAX / 32) return cudaErrorInvalidValue;
    Layout l;
    if (const auto e = layout(chars_bytes, capacity, l, static_cast<cudaStream_t>(stream))) return e;
    *bytes = l.bytes;
    return 0;
}
extern "C" int cugeo_geometry_cuda_cpp_geojson_frame(const uint8_t* chars, uint64_t chars_bytes, uint32_t mode, uint64_t capacity,
                                       uint64_t* feature_spans, uint64_t* geometry_spans, uint64_t* properties_spans,
                                       uint64_t* id_spans, cugeo_geometry_cuda_cpp_geojson_frame_state* state, void* scratch,
                                       uint64_t scratch_bytes, void* stream, uint64_t* launches) {
    if ((mode != CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION && mode != CUGEO_GEOMETRY_CUDA_GEOJSON_SEQUENCE) || !state || !scratch ||
        (chars_bytes && !chars) || chars_bytes >= (uint64_t(1) << 56))
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    const bool collection = mode == CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION;
    Layout l;
    if (const auto e = layout(chars_bytes, capacity, l, s)) return e;
    if (scratch_bytes < l.bytes) return cudaErrorInvalidValue;
    auto* base = static_cast<uint8_t*>(scratch);
    auto* quote = base;
    auto* depth = reinterpret_cast<int32_t*>(base + l.depth_offset);
    auto* depth_carry = reinterpret_cast<int32_t*>(base + l.carry_offset);
    auto* quote_carry = base + l.carry_offset + 64;
    void* temp = base + l.temp_offset;
    auto* starts = reinterpret_cast<uint64_t*>(base + l.list_offset);
    auto count = [&](cudaError_t e) {
        if (launches && e == cudaSuccess) ++*launches;
        return e;
    };

    init_state<<<1, 1, 0, s>>>(state, chars, chars_bytes);
    if (const auto e = count(cudaGetLastError())) return e;
    // 1. String-literal state, chained across scan-sized chunks.
    if (const auto e = cudaMemsetAsync(quote_carry, 0, 1, s)) return e;
    for (uint64_t begin = 0; begin < chars_bytes; begin += scan_chunk_limit) {
        const uint64_t n = chars_bytes - begin < scan_chunk_limit ? chars_bytes - begin : scan_chunk_limit;
        size_t bytes = l.temp_bytes;
        if (const auto e = quote_state(temp, bytes, chars + begin, n, quote_carry, quote + begin, s)) return e;
    }
    // 2. The root prefix.
    if (collection) {
        root_prefix<><<<1, 1, 0, s>>>(chars, chars_bytes, state);
        if (const auto e = count(cudaGetLastError())) return e;
    }
    // 3. Depth in chunks; each chunk's quote bytes become start flags.
    if (chars_bytes) {
        const auto e = bracket_depth_chunked<JsonBrackets, int32_t>(
            temp, l.temp_bytes, chars, quote, chars_bytes, l.chunk, depth_carry, depth, s,
            [&](uint64_t begin, uint64_t n) -> cudaError_t {
                flag_chunk<><<<grid(n), 256, 0, s>>>(chars, quote, depth, begin, n, mode, state);
                return count(cudaGetLastError());
            });
        if (e) return e;
    }
    const Candidate candidate{quote, collection ? &state->array_close : nullptr};
    if (!capacity) {
        // A size query: count the candidates only.
        size_t bytes = l.temp_bytes;
        return count_positions(temp, bytes, candidate, chars_bytes, &state->features, s);
    }
    // 4. Compaction, bounded by the capacity.
    size_t bytes = l.temp_bytes;
    if (const auto e = select_positions_bounded(temp, bytes, candidate, chars_bytes, starts, capacity,
                                                &state->features, s))
        return e;
    // 5. The Features (the count is read on the device).
    auto* objects = reinterpret_cast<uint64_t*>(base + l.objects_offset);
    auto* member_offsets = reinterpret_cast<uint64_t*>(base + l.member_offsets_offset);
    if (const auto e = cudaMemsetAsync(objects, 0, capacity * 16, s)) return e;
    walk_features<><<<grid(capacity, 128, 16384), 128, 0, s>>>(
        chars, chars_bytes, mode, starts, capacity,
        Spans{feature_spans, geometry_spans, properties_spans, id_spans, objects}, state);
    if (const auto e = count(cudaGetLastError())) return e;
    // 6. The root suffix.
    if (collection) {
        root_suffix<><<<1, 1, 0, s>>>(chars, chars_bytes, state);
        if (const auto e = count(cudaGetLastError())) return e;
    }
    // 7. Property member counts, scanned; the total goes to state->members.
    count_members<><<<grid(capacity + 1, 128, 16384), 128, 0, s>>>(chars, objects, capacity, state, member_offsets);
    if (const auto e = count(cudaGetLastError())) return e;
    bytes = l.temp_bytes;
    if (const auto e = cub::DeviceScan::ExclusiveSum(temp, bytes, member_offsets, member_offsets,
                                                     int64_t(capacity + 1), s))
        return e;
    return cudaMemcpyAsync(&state->members, member_offsets + capacity, 8, cudaMemcpyDeviceToDevice, s);
}

namespace {
// Duplicate-pass scratch: [keys | hashes in | hashes out | order in | order
// out | CUB segmented-sort temp].
struct DuplicateLayout {
    uint64_t hashes_in, hashes_out, order_in, order_out, temp, temp_bytes, bytes;
};
cudaError_t duplicate_layout(uint64_t members, uint64_t capacity, DuplicateLayout& out, cudaStream_t s) {
    size_t sort_bytes = 0;
    if (auto e = cub::DeviceSegmentedSort::StableSortPairs(
            nullptr, sort_bytes, static_cast<const uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
            static_cast<const uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr), int64_t(members),
            int64_t(capacity), static_cast<const uint64_t*>(nullptr), static_cast<const uint64_t*>(nullptr), s))
        return e;
    out.hashes_in = align256(members * 8);
    out.hashes_out = out.hashes_in + align256(members * 8);
    out.order_in = out.hashes_out + align256(members * 8);
    out.order_out = out.order_in + align256(members * 4);
    out.temp = out.order_out + align256(members * 4);
    out.temp_bytes = sort_bytes;
    out.bytes = out.temp + align256(sort_bytes);
    return cudaSuccess;
}
}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_geojson_duplicates_scratch(uint64_t members, uint64_t capacity, uint64_t* bytes,
                                                    void* stream) {
    if (!bytes || members > UINT32_MAX || capacity > UINT64_MAX / 32) return cudaErrorInvalidValue;
    DuplicateLayout l;
    if (const auto e = duplicate_layout(members, capacity, l, static_cast<cudaStream_t>(stream))) return e;
    *bytes = l.bytes;
    return 0;
}
extern "C" int cugeo_geometry_cuda_cpp_geojson_duplicates(const uint8_t* chars, uint64_t chars_bytes, uint64_t capacity,
                                            const void* frame_scratch, uint64_t frame_scratch_bytes,
                                            cugeo_geometry_cuda_cpp_geojson_frame_state* state, uint64_t members, void* scratch,
                                            uint64_t scratch_bytes, void* stream, uint64_t* launches) {
    if (!chars || !frame_scratch || !state || !scratch || !capacity || members > UINT32_MAX)
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    Layout frame;
    if (const auto e = layout(chars_bytes, capacity, frame, s)) return e;
    DuplicateLayout l;
    if (const auto e = duplicate_layout(members, capacity, l, s)) return e;
    if (frame_scratch_bytes < frame.bytes || scratch_bytes < l.bytes) return cudaErrorInvalidValue;
    if (members < 2) return 0;
    const auto* frame_base = static_cast<const uint8_t*>(frame_scratch);
    const auto* objects = reinterpret_cast<const uint64_t*>(frame_base + frame.objects_offset);
    const auto* offsets = reinterpret_cast<const uint64_t*>(frame_base + frame.member_offsets_offset);
    auto* base = static_cast<uint8_t*>(scratch);
    auto* keys = reinterpret_cast<uint64_t*>(base);
    auto* hashes_in = reinterpret_cast<uint64_t*>(base + l.hashes_in);
    auto* hashes_out = reinterpret_cast<uint64_t*>(base + l.hashes_out);
    auto* order_in = reinterpret_cast<uint32_t*>(base + l.order_in);
    auto* order_out = reinterpret_cast<uint32_t*>(base + l.order_out);
    auto count = [&](cudaError_t e) {
        if (launches && e == cudaSuccess) ++*launches;
        return e;
    };
    emit_members<><<<grid(capacity, 128, 16384), 128, 0, s>>>(chars, objects, capacity, state, offsets, keys);
    if (const auto e = count(cudaGetLastError())) return e;
    hash_members<><<<grid(members), 256, 0, s>>>(chars, chars_bytes, keys, members, hashes_in, order_in);
    if (const auto e = count(cudaGetLastError())) return e;
    size_t bytes = l.temp_bytes;
    if (const auto e = cub::DeviceSegmentedSort::StableSortPairs(base + l.temp, bytes, hashes_in, hashes_out,
                                                                 order_in, order_out, int64_t(members),
                                                                 int64_t(capacity), offsets, offsets + 1, s))
        return e;
    find_duplicates<><<<grid(members), 256, 0, s>>>(chars, chars_bytes, keys, hashes_out, order_out, members, offsets,
                                                      capacity, state);
    return count(cudaGetLastError());
}

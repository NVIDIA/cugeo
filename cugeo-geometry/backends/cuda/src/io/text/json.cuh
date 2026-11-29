// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Serial JSON (RFC 8259) lexing and validation for one thread: strings with
// escape and UTF-8 validation, numbers, literals, escape-aware key
// comparison, and an iterative value validator with a bounded container
// stack. Everything is allocation-free, uses no thread stack (the container
// stack is two 64-bit registers) and never reads at or past end.
#include "decimal.cuh"
#include "scan.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::text::json {

inline constexpr uint64_t npos = UINT64_MAX;
// Deepest container nesting a validator accepts, counted from the value it
// starts at.
inline constexpr int max_nesting = 128;

// JSON whitespace is exactly space, tab, LF and CR (scan.cuh's is_space).
__host__ __device__ __forceinline__ uint64_t skip_ws(const uint8_t* s, uint64_t p, uint64_t end) {
    return skip_space(s, p, end);
}
__host__ __device__ __forceinline__ bool is_hex(uint8_t c) {
    return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
__host__ __device__ __forceinline__ unsigned hex_value(uint8_t c) {
    return is_digit(c) ? c - '0' : (c | 0x20) - 'a' + 10;
}
__host__ __device__ __forceinline__ bool is_continuation(uint8_t c) { return (c & 0xC0) == 0x80; }

// The string token starting at s[p] == '"': one past its closing quote, or
// npos when it is unterminated, contains a raw control character (< 0x20),
// an invalid escape, or malformed UTF-8 (overlong forms, surrogates and code
// points above U+10FFFF included). Escaped surrogates (\uD800) are
// syntactically valid JSON and accepted.
__host__ __device__ inline uint64_t scan_string(const uint8_t* s, uint64_t p, uint64_t end) {
    if (p >= end || s[p] != '"') return npos;
    ++p;
    while (p < end) {
        const uint8_t c = s[p];
        if (c == '"') return p + 1;
        if (c < 0x20) return npos;
        if (c == '\\') {
            if (p + 1 >= end) return npos;
            const uint8_t e = s[p + 1];
            if (e == 'u') {
                if (end - p < 6) return npos;
                for (int i = 2; i < 6; ++i)
                    if (!is_hex(s[p + i])) return npos;
                p += 6;
            } else if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') {
                p += 2;
            } else {
                return npos;
            }
            continue;
        }
        if (c < 0x80) { ++p; continue; }
        // UTF-8: the lead byte fixes the length and the range of the second byte.
        unsigned length;
        uint8_t low = 0x80, high = 0xBF;
        if (c >= 0xC2 && c <= 0xDF) length = 2;
        else if (c == 0xE0) { length = 3; low = 0xA0; }
        else if (c == 0xED) { length = 3; high = 0x9F; }
        else if (c >= 0xE1 && c <= 0xEF) length = 3;
        else if (c == 0xF0) { length = 4; low = 0x90; }
        else if (c == 0xF4) { length = 4; high = 0x8F; }
        else if (c >= 0xF1 && c <= 0xF3) length = 4;
        else return npos;
        if (end - p < length) return npos;
        if (s[p + 1] < low || s[p + 1] > high) return npos;
        for (unsigned i = 2; i < length; ++i)
            if (!is_continuation(s[p + i])) return npos;
        p += length;
    }
    return npos;
}

// The number token at p: one past its end, or npos when it does not match
// -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?. The byte after the token is
// the caller's to check.
__host__ __device__ inline uint64_t scan_number(const uint8_t* s, uint64_t p, uint64_t end) {
    if (p < end && s[p] == '-') ++p;
    if (p >= end) return npos;
    if (s[p] == '0') {
        ++p;
    } else if (s[p] >= '1' && s[p] <= '9') {
        while (p < end && is_digit(s[p])) ++p;
    } else {
        return npos;
    }
    if (p < end && s[p] == '.') {
        ++p;
        if (p >= end || !is_digit(s[p])) return npos;
        while (p < end && is_digit(s[p])) ++p;
    }
    if (p < end && (s[p] == 'e' || s[p] == 'E')) {
        ++p;
        if (p < end && (s[p] == '+' || s[p] == '-')) ++p;
        if (p >= end || !is_digit(s[p])) return npos;
        while (p < end && is_digit(s[p])) ++p;
    }
    return p;
}

// true, false or null at p: one past it, or npos.
__host__ __device__ inline uint64_t scan_literal(const uint8_t* s, uint64_t p, uint64_t end) {
    if (match_exact(s, p, end, "true") || match_exact(s, p, end, "null")) return p + 4;
    if (match_exact(s, p, end, "false")) return p + 5;
    return npos;
}

// Whether the valid string token [p, q) (quotes included) decodes to the
// ASCII literal, resolving escapes (so "type" equals "type").
template <uint64_t N>
__host__ __device__ inline bool string_equals(const uint8_t* s, uint64_t p, uint64_t q, const char (&literal)[N]) {
    uint64_t i = p + 1, k = 0;
    const uint64_t close = q - 1;
    while (i < close) {
        unsigned c = s[i];
        if (c == '\\') {
            const uint8_t e = s[i + 1];
            if (e == 'u') {
                c = (hex_value(s[i + 2]) << 12) | (hex_value(s[i + 3]) << 8) | (hex_value(s[i + 4]) << 4) |
                    hex_value(s[i + 5]);
                i += 6;
            } else {
                c = e == 'b' ? '\b' : e == 'f' ? '\f' : e == 'n' ? '\n' : e == 'r' ? '\r' : e == 't' ? '\t' : e;
                i += 2;
            }
        } else {
            ++i;
        }
        if (c >= 0x80 || k + 1 >= N || uint8_t(literal[k]) != c) return false;
        ++k;
    }
    return k + 1 == N;
}

// The next code point of a valid string token's content at s[i] (an escape,
// a surrogate pair of escapes, or a UTF-8 sequence), advancing i; close is
// the token's closing quote.
__host__ __device__ inline uint32_t hex4(const uint8_t* s, uint64_t i) {
    return (hex_value(s[i]) << 12) | (hex_value(s[i + 1]) << 8) | (hex_value(s[i + 2]) << 4) | hex_value(s[i + 3]);
}
__host__ __device__ inline uint32_t next_code_point(const uint8_t* s, uint64_t& i, uint64_t close) {
    const uint8_t c = s[i];
    if (c == '\\') {
        const uint8_t e = s[i + 1];
        if (e != 'u') {
            i += 2;
            return e == 'b' ? '\b' : e == 'f' ? '\f' : e == 'n' ? '\n' : e == 'r' ? '\r' : e == 't' ? '\t' : e;
        }
        const uint32_t unit = hex4(s, i + 2);
        i += 6;
        if (unit >= 0xD800 && unit <= 0xDBFF && i + 6 <= close && s[i] == '\\' && s[i + 1] == 'u') {
            const uint32_t low = hex4(s, i + 2);
            if (low >= 0xDC00 && low <= 0xDFFF) {
                i += 6;
                return 0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00);
            }
        }
        return unit;
    }
    if (c < 0x80) {
        ++i;
        return c;
    }
    const unsigned length = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
    uint32_t value = c & (0x7Fu >> length);
    for (unsigned k = 1; k < length; ++k) value = (value << 6) | (s[i + k] & 0x3F);
    i += length;
    return value;
}
// Whether two valid string tokens [p1, q1) and [p2, q2) decode to the same
// text ("\u0061" equals "a"; "\u00e9" equals the UTF-8 bytes of U+00E9).
__host__ __device__ inline bool strings_equal(const uint8_t* s, uint64_t p1, uint64_t q1, uint64_t p2, uint64_t q2) {
    uint64_t i = p1 + 1, j = p2 + 1;
    const uint64_t e1 = q1 - 1, e2 = q2 - 1;
    while (i < e1 && j < e2)
        if (next_code_point(s, i, e1) != next_code_point(s, j, e2)) return false;
    return i == e1 && j == e2;
}

// Validator outcome: end is one past the value (valid only when !error).
enum Error : uint8_t { OK = 0, MALFORMED = 1, NESTING = 2 };
struct Skip {
    uint64_t end;
    uint8_t error;
};

// Validates exactly one JSON value starting at p (whitespace before it
// allowed) and returns one past its last byte. Containers may nest at most
// max_depth levels (at most max_nesting). Iterative: the container kinds
// live in two 64-bit registers.
__host__ __device__ inline Skip skip_value(const uint8_t* s, uint64_t p, uint64_t end, int max_depth = max_nesting) {
    if (max_depth > max_nesting) max_depth = max_nesting;
    uint64_t kinds_low = 0, kinds_high = 0;  // bit set: array; clear: object
    int depth = 0;
    auto is_array = [&](int level) {
        return ((level < 64 ? kinds_low >> level : kinds_high >> (level - 64)) & 1u) != 0;
    };
    auto member_key = [&](uint64_t q) -> uint64_t {  // q at a key's opening quote; returns after ':'
        q = scan_string(s, q, end);
        if (q == npos) return npos;
        q = skip_ws(s, q, end);
        if (q >= end || s[q] != ':') return npos;
        return q + 1;
    };
    for (;;) {
        // A value.
        p = skip_ws(s, p, end);
        if (p >= end) return {p, MALFORMED};
        const uint8_t c = s[p];
        if (c == '{' || c == '[') {
            if (depth >= max_depth) return {p, NESTING};
            const bool array = c == '[';
            if (depth < 64) kinds_low = (kinds_low & ~(uint64_t(1) << depth)) | (uint64_t(array) << depth);
            else kinds_high = (kinds_high & ~(uint64_t(1) << (depth - 64))) | (uint64_t(array) << (depth - 64));
            ++depth;
            p = skip_ws(s, p + 1, end);
            if (p >= end) return {p, MALFORMED};
            if (s[p] == (array ? ']' : '}')) {
                --depth;
                ++p;
            } else if (array) {
                continue;  // the first element
            } else {
                if (s[p] != '"') return {p, MALFORMED};
                p = member_key(p);
                if (p == npos) return {end, MALFORMED};
                continue;  // the first member's value
            }
        } else if (c == '"') {
            const uint64_t q = scan_string(s, p, end);
            if (q == npos) return {p, MALFORMED};
            p = q;
        } else if (c == '-' || is_digit(c)) {
            const uint64_t q = scan_number(s, p, end);
            if (q == npos) return {p, MALFORMED};
            p = q;
        } else {
            const uint64_t q = scan_literal(s, p, end);
            if (q == npos) return {p, MALFORMED};
            p = q;
        }
        // After a complete value: close containers or move to the next element.
        for (;;) {
            if (!depth) return {p, OK};
            p = skip_ws(s, p, end);
            if (p >= end) return {p, MALFORMED};
            const bool array = is_array(depth - 1);
            const uint8_t d = s[p];
            if (d == (array ? ']' : '}')) {
                --depth;
                ++p;
                continue;
            }
            if (d != ',') return {p, MALFORMED};
            p = skip_ws(s, p + 1, end);
            if (!array) {
                if (p >= end || s[p] != '"') return {p, MALFORMED};
                p = member_key(p);
                if (p == npos) return {end, MALFORMED};
            }
            break;  // the next value
        }
    }
}

// A legacy (GeoJSON 2008) "crs" member value. NULL is null; CRS84 is a named
// CRS {"type": "name", "properties": {"name": <OGC CRS84 URN>}} (with either
// URN spelling); anything else (including EPSG:4326, whose axis order is
// latitude first) is OTHER. [p, q) is a valid JSON value.
enum Crs : uint8_t { CRS_NULL = 0, CRS_CRS84 = 1, CRS_OTHER = 2 };
__host__ __device__ inline uint8_t classify_crs(const uint8_t* s, uint64_t p, uint64_t q) {
    p = skip_ws(s, p, q);
    if (match_exact(s, p, q, "null")) return CRS_NULL;
    if (p >= q || s[p] != '{') return CRS_OTHER;
    bool named = false, crs84 = false;
    int type_seen = 0, properties_seen = 0;
    p = skip_ws(s, p + 1, q);
    if (p < q && s[p] == '}') return CRS_OTHER;
    for (;;) {
        const uint64_t key_end = scan_string(s, p, q);
        const bool type_key = string_equals(s, p, key_end, "type");
        const bool properties_key = string_equals(s, p, key_end, "properties");
        p = skip_ws(s, key_end, q) + 1;  // past ':'
        p = skip_ws(s, p, q);
        const Skip v = skip_value(s, p, q);
        if (type_key) {
            ++type_seen;
            const uint64_t e = s[p] == '"' ? scan_string(s, p, q) : npos;
            named = e != npos && string_equals(s, p, e, "name");
        } else if (properties_key) {
            ++properties_seen;
            // {"name": "<urn>"} and nothing else.
            uint64_t r = skip_ws(s, p, q);
            crs84 = false;
            if (r < q && s[r] == '{') {
                r = skip_ws(s, r + 1, q);
                const uint64_t k = scan_string(s, r, q);
                if (k != npos && string_equals(s, r, k, "name")) {
                    r = skip_ws(s, skip_ws(s, k, q) + 1, q);
                    const uint64_t e = r < q && s[r] == '"' ? scan_string(s, r, q) : npos;
                    if (e != npos && (string_equals(s, r, e, "urn:ogc:def:crs:OGC:1.3:CRS84") ||
                                      string_equals(s, r, e, "urn:ogc:def:crs:OGC::CRS84"))) {
                        r = skip_ws(s, e, q);
                        crs84 = r < q && s[r] == '}';
                    }
                }
            }
        }
        p = skip_ws(s, v.end, q);
        if (p >= q || s[p] == '}') break;
        p = skip_ws(s, p + 1, q);  // past ','
    }
    return named && crs84 && type_seen == 1 && properties_seen == 1 ? CRS_CRS84 : CRS_OTHER;
}

}  // namespace cugeo_geometry_cuda::text::json

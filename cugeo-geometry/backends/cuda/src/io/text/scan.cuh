// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Device-side text-scan building blocks shared by cugeo-geometry-cuda's text readers:
// character classes, case-insensitive keyword matching, bracket sets and the
// string-literal (quote/escape) state machine. Everything is inline and
// allocation-free; the byte-parallel CUB launchers built from these live in
// scan_primitives.cuh.
#include <cstdint>

namespace cugeo_geometry_cuda::text {

// Whitespace shared by WKT, GeoJSON, CSV and KML.
__host__ __device__ __forceinline__ bool is_space(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}
__host__ __device__ __forceinline__ bool is_alpha(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
__host__ __device__ __forceinline__ uint8_t ascii_lower(uint8_t c) {
    return c >= 'A' && c <= 'Z' ? uint8_t(c | 0x20) : c;
}
__host__ __device__ __forceinline__ uint64_t skip_space(const uint8_t* s, uint64_t pos, uint64_t end) {
    while (pos < end && is_space(s[pos])) ++pos;
    return pos;
}

// Case-insensitive match of an ASCII literal (lowercase letters, digits and
// punctuation) at [pos, end). The literal is a string constant; N includes
// its terminator.
template <uint64_t N>
__host__ __device__ __forceinline__ bool match_ci(const uint8_t* s, uint64_t pos, uint64_t end,
                                                  const char (&literal)[N]) {
    if (end < pos || end - pos < N - 1) return false;
    for (uint64_t i = 0; i + 1 < N; ++i)
        if (ascii_lower(s[pos + i]) != uint8_t(literal[i])) return false;
    return true;
}
template <uint64_t N>
__host__ __device__ __forceinline__ bool match_exact(const uint8_t* s, uint64_t pos, uint64_t end,
                                                     const char (&literal)[N]) {
    if (end < pos || end - pos < N - 1) return false;
    for (uint64_t i = 0; i + 1 < N; ++i)
        if (s[pos + i] != uint8_t(literal[i])) return false;
    return true;
}

// Bracket sets for the templated depth scan. A set is any type with static
// open(c) and close(c) predicates.
struct Parentheses {
    __host__ __device__ static bool open(uint8_t c) { return c == '('; }
    __host__ __device__ static bool close(uint8_t c) { return c == ')'; }
};
struct SquareBrackets {
    __host__ __device__ static bool open(uint8_t c) { return c == '['; }
    __host__ __device__ static bool close(uint8_t c) { return c == ']'; }
};
// JSON containers: objects and arrays share one depth.
struct JsonBrackets {
    __host__ __device__ static bool open(uint8_t c) { return c == '[' || c == '{'; }
    __host__ __device__ static bool close(uint8_t c) { return c == ']' || c == '}'; }
};
template <class Brackets>
__host__ __device__ __forceinline__ int bracket_delta(uint8_t c) {
    return Brackets::open(c) ? 1 : Brackets::close(c) ? -1 : 0;
}

// String-literal state after a byte. Double quotes delimit strings and a
// backslash escapes the next byte inside a string. CLOSING marks the closing
// quote itself, so "in a string, delimiters included" is state != OUTSIDE.
enum QuoteState : uint8_t { QUOTE_OUTSIDE = 0, QUOTE_INSIDE = 1, QUOTE_ESCAPED = 2, QUOTE_CLOSING = 3 };

// A byte's effect is a function on the four states, packed two bits per input
// state. Composition is associative, so the state after every byte is one
// inclusive scan of these transitions (the parallel finite-state-transducer
// formulation); the result of a prefix applied to QUOTE_OUTSIDE is the state.
struct QuoteTransition {
    uint8_t code;
    __host__ __device__ uint8_t operator()(uint8_t state) const { return (code >> (2 * state)) & 3u; }
};
__host__ __device__ __forceinline__ QuoteTransition quote_transition(uint8_t c) {
    // Entries are listed for states OUTSIDE, INSIDE, ESCAPED, CLOSING.
    auto pack = [](unsigned a, unsigned b, unsigned d, unsigned e) {
        return QuoteTransition{uint8_t(a | (b << 2) | (d << 4) | (e << 6))};
    };
    if (c == '"') return pack(QUOTE_INSIDE, QUOTE_CLOSING, QUOTE_INSIDE, QUOTE_INSIDE);
    if (c == '\\') return pack(QUOTE_OUTSIDE, QUOTE_ESCAPED, QUOTE_INSIDE, QUOTE_OUTSIDE);
    return pack(QUOTE_OUTSIDE, QUOTE_INSIDE, QUOTE_INSIDE, QUOTE_OUTSIDE);
}
// The constant transition to a known state: the carry between chunks.
__host__ __device__ __forceinline__ QuoteTransition quote_constant(uint8_t state) {
    const unsigned s = state & 3u;
    return QuoteTransition{uint8_t(s | (s << 2) | (s << 4) | (s << 6))};
}
// first, then second.
struct QuoteCompose {
    __host__ __device__ QuoteTransition operator()(QuoteTransition first, QuoteTransition second) const {
        uint8_t code = 0;
        for (unsigned s = 0; s < 4; ++s) code |= uint8_t(second(first(uint8_t(s))) << (2 * s));
        return QuoteTransition{code};
    }
};
__host__ __device__ __forceinline__ bool in_string(uint8_t quote_state) { return quote_state != QUOTE_OUTSIDE; }

// A quote machine maps a byte to its QuoteTransition; quote_state scans any
// four-state machine. StringLiterals is the JSON/WKT string literal above.
struct StringLiterals {
    __host__ __device__ QuoteTransition operator()(uint8_t c) const { return quote_transition(c); }
};

// CSV fields under libcudf's quote rule: a quote opens a quoted field only as
// a field's first byte (after the delimiter, a line feed or the input start);
// elsewhere it is literal data. Inside a quoted field a quote is PENDING: a
// second quote makes it a doubled (literal) quote, anything else has closed
// the field. So a delimiter or line feed ends a field unless the state before
// it is QUOTED. Bytes after a closing quote other than the delimiter, a line
// end or a quote are malformed (the caller flags them from the state before).
enum CsvFieldState : uint8_t {
    CSV_FIELD_START = 0,  // at a field's first byte; the input starts here
    CSV_UNQUOTED = 1,
    CSV_QUOTED = 2,
    CSV_QUOTE_PENDING = 3
};
struct CsvFields {
    uint8_t delimiter, quote;
    __host__ __device__ QuoteTransition operator()(uint8_t c) const {
        // Entries are listed for states FIELD_START, UNQUOTED, QUOTED, PENDING.
        auto pack = [](unsigned a, unsigned b, unsigned d, unsigned e) {
            return QuoteTransition{uint8_t(a | (b << 2) | (d << 4) | (e << 6))};
        };
        if (c == quote) return pack(CSV_QUOTED, CSV_UNQUOTED, CSV_QUOTE_PENDING, CSV_QUOTED);
        if (c == delimiter || c == '\n')
            return pack(CSV_FIELD_START, CSV_FIELD_START, CSV_QUOTED, CSV_FIELD_START);
        return pack(CSV_UNQUOTED, CSV_UNQUOTED, CSV_QUOTED, CSV_UNQUOTED);
    }
};

}  // namespace cugeo_geometry_cuda::text

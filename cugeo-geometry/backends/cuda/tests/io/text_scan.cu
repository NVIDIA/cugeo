// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Byte-parallel text-scan primitives (src/io/text/scan_primitives.cuh)
// against sequential CPU references on adversarial generated text: quoted
// strings with escapes and backslash runs, bracket depth for two bracket sets
// and two depth widths (whole and chunked with device carries), decimal token
// starts and spans, literal matching, span matching, flag compaction, and
// predicate compaction bounded by a capacity and predicate counting.
#include "../../src/io/text/scan_primitives.cuh"

#include <cuda_runtime.h>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cugeo_geometry_cuda::text;

namespace {
void cuda_ok(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void expect(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
template <class T>
struct Device {
    T* data = nullptr;
    uint64_t count = 0;
    explicit Device(uint64_t n) : count(n) {
        if (n) cuda_ok(cudaMalloc(&data, n * sizeof(T)));
    }
    Device(const std::vector<T>& host) : Device(host.size()) {
        // A pageable cudaMemcpy may return before its DMA lands, and the tests
        // run on a non-blocking stream: complete the upload first.
        if (count) cuda_ok(cudaMemcpy(data, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
        cuda_ok(cudaDeviceSynchronize());
    }
    ~Device() {
        if (data) cudaFree(data);
    }
    // Only the first n elements (the written prefix) are read back.
    std::vector<T> get(uint64_t n = UINT64_MAX) const {
        std::vector<T> out(n < count ? n : count);
        if (!out.empty()) cuda_ok(cudaMemcpy(out.data(), data, out.size() * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
struct Scratch {
    void* data = nullptr;
    size_t bytes = 0;
    void reserve(size_t n) {
        if (n <= bytes) return;
        if (data) cuda_ok(cudaFree(data));
        cuda_ok(cudaMalloc(&data, n));
        bytes = n;
    }
    ~Scratch() {
        if (data) cudaFree(data);
    }
};

std::string generate(uint64_t size, uint64_t seed) {
    std::mt19937_64 rng(seed);
    static const char* pieces[] = {"(", ")", "[", "]", "{", "}", ",", " ", "\n", "\"", "\\", "\\\\", "\\\"",
                                   "\"a(b]c\"", "\"\\\\\"", "\"x\\\\\\\"y\"", "true", "TRUE", "null", "-12.5e-3",
                                   "+.5", "7", "1e", "..", "e5", "3.25", "POINT", "point", "empty", "EMPTY"};
    std::string out;
    while (out.size() < size) out += pieces[rng() % (sizeof pieces / sizeof *pieces)];
    out.resize(size);
    return out;
}
std::vector<uint8_t> cpu_quote(const std::string& s) {
    std::vector<uint8_t> out(s.size());
    uint8_t state = QUOTE_OUTSIDE;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        switch (state) {
        case QUOTE_OUTSIDE:
        case QUOTE_CLOSING: state = c == '"' ? QUOTE_INSIDE : QUOTE_OUTSIDE; break;
        case QUOTE_INSIDE: state = c == '"' ? QUOTE_CLOSING : c == '\\' ? QUOTE_ESCAPED : QUOTE_INSIDE; break;
        default: state = QUOTE_INSIDE; break;
        }
        out[i] = state;
    }
    return out;
}
template <class Brackets, class Depth>
std::vector<Depth> cpu_depth(const std::string& s, const std::vector<uint8_t>* quote) {
    std::vector<Depth> out(s.size());
    Depth depth = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (!quote || !in_string((*quote)[i])) depth = Depth(depth + bracket_delta<Brackets>(uint8_t(s[i])));
        out[i] = depth;
    }
    return out;
}

void test_quote(const std::string& text, cudaStream_t stream) {
    const std::vector<uint8_t> bytes(text.begin(), text.end()), expected = cpu_quote(text);
    Device<uint8_t> chars(bytes), state(bytes.size()), carry(std::vector<uint8_t>{QUOTE_OUTSIDE});
    Scratch scratch;
    size_t need = 0;
    cuda_ok(quote_state(nullptr, need, chars.data, bytes.size(), carry.data, state.data, stream));
    scratch.reserve(need);
    cuda_ok(quote_state(scratch.data, need, chars.data, bytes.size(), carry.data, state.data, stream));
    cuda_ok(cudaStreamSynchronize(stream));
    expect(state.get() == expected, "quote state (whole)");
    expect(carry.get()[0] == (expected.empty() ? QUOTE_OUTSIDE : expected.back()), "quote carry (whole)");
    // Chunked, with chunk boundaries landing inside strings and escapes.
    for (uint64_t chunk : {uint64_t(1), uint64_t(2), uint64_t(7), uint64_t(4099), uint64_t(1000003)}) {
        if (chunk < 8 && bytes.size() > 4096) continue;
        Device<uint8_t> chunked(bytes.size());
        cuda_ok(cudaMemsetAsync(carry.data, QUOTE_OUTSIDE, 1, stream));
        need = 0;
        cuda_ok(quote_state(nullptr, need, chars.data, chunk, carry.data, chunked.data, stream));
        scratch.reserve(need);
        for (uint64_t begin = 0; begin < bytes.size(); begin += chunk) {
            const uint64_t count = std::min<uint64_t>(chunk, bytes.size() - begin);
            size_t b = scratch.bytes;
            cuda_ok(quote_state(scratch.data, b, chars.data + begin, count, carry.data, chunked.data + begin, stream));
        }
        cuda_ok(cudaStreamSynchronize(stream));
        expect(chunked.get() == expected, "quote state (chunk " + std::to_string(chunk) + ")");
    }
}

template <class Brackets, class Depth>
void test_depth(const std::string& text, bool quoted, cudaStream_t stream) {
    const std::vector<uint8_t> bytes(text.begin(), text.end()), quote_host = cpu_quote(text);
    const auto expected = cpu_depth<Brackets, Depth>(text, quoted ? &quote_host : nullptr);
    Device<uint8_t> chars(bytes), quote(quote_host);
    Device<Depth> depth(bytes.size()), carry(std::vector<Depth>{0});
    const uint8_t* q = quoted ? quote.data : nullptr;
    Scratch scratch;
    size_t need = 0;
    cuda_ok(bracket_depth<Brackets, Depth>(nullptr, need, chars.data, q, bytes.size(), carry.data, depth.data, stream));
    scratch.reserve(need);
    cuda_ok(bracket_depth<Brackets, Depth>(scratch.data, need, chars.data, q, bytes.size(), carry.data, depth.data, stream));
    cuda_ok(cudaStreamSynchronize(stream));
    expect(depth.get() == expected, "bracket depth (whole)");
    for (uint64_t chunk : {uint64_t(3), uint64_t(4097), uint64_t(999983)}) {
        if (chunk < 8 && bytes.size() > 4096) continue;
        Device<Depth> window(chunk), full(bytes.size());
        need = 0;
        cuda_ok(bracket_depth<Brackets, Depth>(nullptr, need, chars.data, q, chunk, carry.data, window.data, stream));
        scratch.reserve(need);
        uint64_t chunks = 0;
        cuda_ok(bracket_depth_chunked<Brackets, Depth>(
            scratch.data, scratch.bytes, chars.data, q, bytes.size(), chunk, carry.data, window.data, stream,
            [&](uint64_t begin, uint64_t count) {
                ++chunks;
                return cudaMemcpyAsync(full.data + begin, window.data, count * sizeof(Depth),
                                       cudaMemcpyDeviceToDevice, stream);
            }));
        cuda_ok(cudaStreamSynchronize(stream));
        expect(chunks == (bytes.size() + chunk - 1) / chunk, "chunk count");
        expect(full.get() == expected, "bracket depth (chunk " + std::to_string(chunk) + ")");
        expect(carry.get()[0] == (expected.empty() ? 0 : expected.back()), "bracket carry");
    }
}

void test_numbers_and_literals(const std::string& text, cudaStream_t stream) {
    const std::vector<uint8_t> bytes(text.begin(), text.end()), quote_host = cpu_quote(text);
    const uint64_t n = bytes.size();
    Device<uint8_t> chars(bytes), quote(quote_host), flags(std::vector<uint8_t>(n, 0xf0));
    cuda_ok(number_starts(chars.data, quote.data, n, flags.data, 1, stream));
    cuda_ok(find_literal(chars.data, n, "empty", 5, true, flags.data, 2, stream));
    cuda_ok(find_literal(chars.data, n, "true", 4, false, flags.data, 4, stream));
    // Positions of number starts, compacted.
    Device<uint64_t> positions(n ? n : 1), selected(1);
    Scratch scratch;
    size_t need = 0;
    cuda_ok(select_positions(nullptr, need, flags.data, n, 1, positions.data, selected.data, stream));
    scratch.reserve(need);
    cuda_ok(select_positions(scratch.data, need, flags.data, n, 1, positions.data, selected.data, stream));
    cuda_ok(cudaStreamSynchronize(stream));
    const auto f = flags.get();
    std::vector<uint64_t> starts;
    for (uint64_t i = 0; i < n; ++i) {
        const uint8_t c = bytes[i];
        const bool start = is_number_start(c) && !in_string(quote_host[i]) && (i == 0 || !is_number_char(bytes[i - 1]));
        auto matches = [&](const char* literal, bool fold) {
            const uint64_t length = std::char_traits<char>::length(literal);
            if (n - i < length) return false;
            for (uint64_t k = 0; k < length; ++k)
                if ((fold ? ascii_lower(bytes[i + k]) : bytes[i + k]) != uint8_t(literal[k])) return false;
            return true;
        };
        const uint8_t want = uint8_t(0xf0 | (start ? 1 : 0) | (matches("empty", true) ? 2 : 0) |
                                     (matches("true", false) ? 4 : 0));
        expect(f[i] == want, "flags at " + std::to_string(i));
        if (start) starts.push_back(i);
    }
    const uint64_t count = selected.get()[0];
    expect(count == starts.size(), "selected count");
    const auto got = positions.get(count);
    expect(got == starts, "selected positions");
    // Spans of every selected start.
    Device<uint64_t> ends(count ? count : 1);
    Device<uint8_t> valid(count ? count : 1);
    cuda_ok(decimal_spans(chars.data, n, positions.data, count, ends.data, valid.data, stream));
    cuda_ok(cudaStreamSynchronize(stream));
    const auto e = ends.get(count);
    const auto v = valid.get(count);
    for (uint64_t k = 0; k < count; ++k) {
        const DecimalToken t = scan_decimal(bytes.data(), starts[k], n);
        expect(e[k] == t.end && bool(v[k]) == t.valid, "decimal span " + std::to_string(k));
    }
}

// A device predicate over positions: '{' outside strings.
struct OpenOutside {
    const uint8_t* chars;
    const uint8_t* quote;
    __host__ __device__ bool operator()(uint64_t i) const { return chars[i] == '{' && !in_string(quote[i]); }
};
// select_positions_bounded stores at most capacity positions (never past the
// destination: the guard word after it must survive) and always reports the
// full count; count_positions agrees with it.
void test_bounded_select(const std::string& text, cudaStream_t stream) {
    const std::vector<uint8_t> bytes(text.begin(), text.end()), quote_host = cpu_quote(text);
    const uint64_t n = bytes.size();
    std::vector<uint64_t> want;
    for (uint64_t i = 0; i < n; ++i)
        if (bytes[i] == '{' && !in_string(quote_host[i])) want.push_back(i);
    Device<uint8_t> chars(bytes), quote(quote_host);
    const OpenOutside keep{chars.data, quote.data};
    const uint64_t total = want.size();
    for (uint64_t capacity : {uint64_t(0), uint64_t(1), total / 2, total, total + 3}) {
        const uint64_t guard = 0x5a5a5a5a5a5a5a5aull;
        Device<uint64_t> positions(std::vector<uint64_t>(capacity + 1, guard)), selected(1), counted(1);
        Scratch scratch;
        size_t need = 0, count_need = 0;
        cuda_ok(select_positions_bounded(nullptr, need, keep, n, positions.data, capacity, selected.data, stream));
        cuda_ok(count_positions(nullptr, count_need, keep, n, counted.data, stream));
        scratch.reserve(std::max<size_t>(std::max(need, count_need), 1));
        cuda_ok(select_positions_bounded(scratch.data, need, keep, n, positions.data, capacity, selected.data, stream));
        cuda_ok(count_positions(scratch.data, count_need, keep, n, counted.data, stream));
        cuda_ok(cudaStreamSynchronize(stream));
        const std::string what = "bounded select capacity " + std::to_string(capacity);
        expect(selected.get()[0] == total && counted.get()[0] == total, what + ": counts");
        const auto got = positions.get();
        const uint64_t stored = std::min(capacity, total);
        for (uint64_t k = 0; k < stored; ++k) expect(got[k] == want[k], what + ": position " + std::to_string(k));
        for (uint64_t k = stored; k <= capacity; ++k) expect(got[k] == guard, what + ": write past the selection");
    }
}

// CPU reference for bracket_spans over bytes [begin, end) of text, given the
// depth before begin (bracket bytes inside strings excluded when quoted).
template <class Brackets>
void cpu_spans(const std::string& text, const std::vector<uint8_t>* quote, uint64_t begin, uint64_t end, bool final_chunk,
               std::vector<uint64_t>& positions, std::vector<uint64_t>& ends) {
    positions.clear();
    ends.clear();
    std::vector<size_t> open;  // indices into positions of spans open inside this range
    for (uint64_t p = begin; p < end; ++p) {
        const uint8_t c = uint8_t(text[p]);
        if (quote && in_string((*quote)[p])) continue;
        if (Brackets::open(c)) {
            open.push_back(positions.size());
            positions.push_back(p - begin);
            ends.push_back(final_chunk ? span_unterminated : span_continues);
        } else if (Brackets::close(c)) {
            if (!open.empty()) {
                ends[open.back()] = p - begin + 1;
                open.pop_back();
            }
            positions.push_back(p - begin);
            ends.push_back(span_not_open);
        }
    }
}
template <class Brackets, class Depth>
void test_spans(const std::string& text, bool quoted, cudaStream_t stream) {
    const std::vector<uint8_t> bytes(text.begin(), text.end()), quote_host = cpu_quote(text);
    const uint64_t n = bytes.size();
    const auto depth_host = cpu_depth<Brackets, Depth>(text, quoted ? &quote_host : nullptr);
    Device<uint8_t> chars(bytes), quote(quote_host);
    Device<Depth> depth(depth_host);
    for (uint64_t chunk : {n ? n : uint64_t(1), uint64_t(5), uint64_t(4099)}) {
        if (chunk < 8 && n > 4096) continue;
        Device<uint64_t> positions(chunk), ends(chunk), found(1);
        Scratch scratch;
        for (uint64_t begin = 0; begin < n || (!n && begin == 0); begin += chunk) {
            const uint64_t count = std::min<uint64_t>(chunk, n - begin);
            const bool final_chunk = begin + count >= n;
            size_t need = 0;
            cuda_ok(bracket_spans<Brackets, Depth>(nullptr, need, chars.data + begin, quoted ? quote.data + begin : nullptr,
                                                   depth.data + begin, count, final_chunk, positions.data, ends.data,
                                                   found.data, stream));
            scratch.reserve(need ? need : 1);
            cuda_ok(bracket_spans<Brackets, Depth>(scratch.data, need, chars.data + begin,
                                                   quoted ? quote.data + begin : nullptr, depth.data + begin, count,
                                                   final_chunk, positions.data, ends.data, found.data, stream));
            cuda_ok(cudaStreamSynchronize(stream));
            std::vector<uint64_t> want_positions, want_ends;
            cpu_spans<Brackets>(text, quoted ? &quote_host : nullptr, begin, begin + count, final_chunk, want_positions,
                                want_ends);
            const uint64_t got = found.get()[0];
            expect(got == want_positions.size(), "bracket count at chunk " + std::to_string(begin));
            expect(positions.get(got) == want_positions, "bracket positions at chunk " + std::to_string(begin));
            expect(ends.get(got) == want_ends, "bracket span ends at chunk " + std::to_string(begin));
            if (!n) break;
        }
    }
}
}  // namespace

// Usage: cugeo_geometry_cuda_text_scan [large_bytes]   (default 3000000; the
// sanitizer lanes pass a smaller size)
int main(int argc, char** argv) {
    try {
        const uint64_t large = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 3000000;
        cuda_ok(cudaSetDevice(0));
        cudaStream_t stream = nullptr;
        cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        for (const auto& text : {std::string(), std::string("\""), std::string("\\\"\"\\\\\"(\\\")"),
                                 generate(3000, 1), generate(large, 2)}) {
            test_quote(text, stream);
            test_depth<Parentheses, int32_t>(text, true, stream);
            test_depth<JsonBrackets, int32_t>(text, true, stream);
            test_depth<JsonBrackets, int16_t>(text, false, stream);
            test_depth<SquareBrackets, int64_t>(text, true, stream);
            test_numbers_and_literals(text, stream);
            test_bounded_select(text, stream);
            test_spans<Parentheses, int32_t>(text, true, stream);
            test_spans<JsonBrackets, int16_t>(text, false, stream);
        }
        const std::string wkt = "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), ((2 2, 3 2, 3 3, 2 2)), ((5 5, 6 5, 6 6, 5 5";
        test_spans<Parentheses, int32_t>(wkt, false, stream);
        // Oversized single calls are refused rather than truncated.
        size_t bytes = 0;
        expect(quote_state(nullptr, bytes, nullptr, scan_chunk_limit + 1, nullptr, nullptr, stream) ==
                   cudaErrorInvalidValue, "quote chunk limit");
        expect(find_literal(nullptr, 1, "x", 0, false, nullptr, 1, stream) == cudaErrorInvalidValue, "literal length");
        cuda_ok(cudaStreamDestroy(stream));
        std::puts("text_scan: ok");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "text_scan: %s\n", e.what());
        return 1;
    }
}

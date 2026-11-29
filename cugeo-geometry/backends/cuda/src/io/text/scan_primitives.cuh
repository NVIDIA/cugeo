// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Byte-parallel text-scan primitives built on CUB. These are the structural
// building blocks for cugeo-geometry-cuda's delimited text readers (GeoJSON, CSV,
// KML): string-literal state, bracket depth over a bracket set, decimal token
// boundaries, literal pattern matching, bracket span matching and flag
// compaction.
//
// Conventions: every function follows CUB's two-phase temporary-storage
// idiom where it needs scratch (pass scratch == nullptr to size it), runs
// asynchronously on the given stream, and returns a cudaError_t. Inputs and
// outputs are device pointers. Byte counts, positions and selected counts are
// 64-bit.
//
// Memory: quote state is one byte per input byte; bracket depth is
// sizeof(Depth) per input byte (int32_t by default, 4 bytes/byte), so large
// inputs are scanned in chunks through bracket_depth_chunked with a device
// carry between chunks. Scans are split below CUB's int tile-count domain by
// the same chunking. bracket_spans needs about 48 bytes per input byte
// (outputs and scratch) and reports spans that cross a chunk boundary
// distinctly from unterminated ones.
#include "decimal.cuh"
#include "scan.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>
#include <cuda/iterator>

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace cugeo_geometry_cuda::text {

// Largest byte count one scan call accepts. DeviceScan keeps its tile count
// in int; at >= 512 items per tile this is far inside that domain and keeps
// scratch small. Chunk larger inputs.
inline constexpr uint64_t scan_chunk_limit = uint64_t(1) << 32;

namespace detail {
inline unsigned grid_for(uint64_t n, unsigned block = 256) {
    const uint64_t blocks = (n + block - 1) / block;
    return unsigned(blocks > 65535 ? 65535 : blocks ? blocks : 1);
}

template <class Machine>
struct QuoteInput {
    const uint8_t* chars;
    const uint8_t* carry;
    Machine machine;
    __host__ __device__ QuoteTransition operator()(uint64_t i) const {
        const QuoteTransition t = machine(chars[i]);
        return i ? t : QuoteCompose{}(quote_constant(*carry), t);
    }
};
struct QuoteApply {
    __host__ __device__ uint8_t operator()(QuoteTransition t) const { return t(QUOTE_OUTSIDE); }
};
template <class Brackets, class Depth>
struct DepthInput {
    const uint8_t* chars;
    const uint8_t* quote;
    const Depth* carry;
    __host__ __device__ Depth operator()(uint64_t i) const {
        const Depth delta = (quote && in_string(quote[i])) ? Depth(0) : Depth(bracket_delta<Brackets>(chars[i]));
        return i ? delta : Depth(delta + *carry);
    }
};
struct FlagMask {
    const uint8_t* flags;
    uint8_t mask;
    __host__ __device__ bool operator()(uint64_t i) const { return (flags[i] & mask) != 0; }
};
// Output functor for a compaction whose destination holds capacity entries:
// selections past the capacity are counted but not stored.
struct BoundedStore {
    uint64_t* out;
    uint64_t capacity;
    __host__ __device__ void operator()(int64_t index, uint64_t value) const {
        if (uint64_t(index) < capacity) out[index] = value;
    }
};
template <class Keep>
struct KeepCount {
    Keep keep;
    __host__ __device__ uint64_t operator()(uint64_t i) const { return keep(i) ? 1u : 0u; }
};

template <class Brackets>
struct BracketByte {
    const uint8_t* chars;
    const uint8_t* quote;
    __host__ __device__ bool operator()(uint64_t i) const {
        const uint8_t c = chars[i];
        return (!quote || !in_string(quote[i])) && (Brackets::open(c) || Brackets::close(c));
    }
};
// Sort keys: a bracket's level is the depth inside the span it opens or
// closes (an opening bracket's depth, a closing bracket's depth plus one).
// Entries past the selected count sort last.
template <class Brackets, class Depth>
__global__ void bracket_levels_kernel(const uint8_t* chars, const Depth* depth, const uint64_t* positions,
                                      const uint64_t* found, uint64_t capacity, int64_t* levels, uint64_t* order) {
    const uint64_t n = *found;
    for (uint64_t k = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < capacity;
         k += uint64_t(blockDim.x) * gridDim.x) {
        int64_t level = INT64_MAX;
        if (k < n) {
            const uint64_t p = positions[k];
            level = int64_t(depth[p]) + (Brackets::open(chars[p]) ? 0 : 1);
        }
        levels[k] = level;
        order[k] = k;
    }
}
// Sorted by (level, position), each opening bracket is immediately followed
// by its matching closing bracket when the span closes inside these bytes.
template <class Brackets>
__global__ void bracket_match_kernel(const uint8_t* chars, const uint64_t* positions, const uint64_t* found,
                                     const int64_t* levels, const uint64_t* order, bool final_chunk,
                                     uint64_t* ends);
}  // namespace detail

// bracket_spans sentinels, all above any byte position.
inline constexpr uint64_t span_not_open = UINT64_MAX;          // a closing bracket
inline constexpr uint64_t span_continues = UINT64_MAX - 1;     // open at the end of a non-final chunk
inline constexpr uint64_t span_unterminated = UINT64_MAX - 2;  // open at the end of the input

namespace detail {
template <class Brackets>
__global__ void bracket_match_kernel(const uint8_t* chars, const uint64_t* positions, const uint64_t* found,
                                     const int64_t* levels, const uint64_t* order, bool final_chunk,
                                     uint64_t* ends) {
    const uint64_t n = *found;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t k = order[i], p = positions[k];
        if (!Brackets::open(chars[p])) {
            ends[k] = span_not_open;
            continue;
        }
        uint64_t end = final_chunk ? span_unterminated : span_continues;
        if (i + 1 < n && levels[i + 1] == levels[i]) {
            const uint64_t q = positions[order[i + 1]];
            if (Brackets::close(chars[q])) end = q + 1;
        }
        ends[k] = end;
    }
}
template <class Before>
__global__ void number_starts_kernel(const uint8_t* chars, const uint8_t* quote, uint64_t count,
                                     uint8_t* flags, uint8_t bit) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(blockDim.x) * gridDim.x) {
        const uint8_t c = chars[i];
        const bool start = is_number_start(c) && (!quote || !in_string(quote[i])) &&
                           (i == 0 || (!is_number_char(chars[i - 1]) && Before{}(chars[i - 1])));
        flags[i] = start ? uint8_t(flags[i] | bit) : uint8_t(flags[i] & ~bit);
    }
}
template <int = 0>
__global__ void decimal_spans_kernel(const uint8_t* chars, uint64_t count, const uint64_t* starts,
                                            uint64_t tokens, uint64_t* ends, uint8_t* valid) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < tokens;
         i += uint64_t(blockDim.x) * gridDim.x) {
        const DecimalToken t = scan_decimal(chars, starts[i], count);
        ends[i] = t.end;
        if (valid) valid[i] = t.valid;
    }
}
struct Pattern {
    uint8_t bytes[32];
    uint32_t length;
    bool case_insensitive;
};
template <int = 0>
__global__ void pattern_kernel(const uint8_t* chars, uint64_t count, Pattern pattern, uint8_t* flags,
                                      uint8_t bit) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(blockDim.x) * gridDim.x) {
        bool match = count - i >= pattern.length;
        for (uint32_t k = 0; match && k < pattern.length; ++k) {
            const uint8_t c = pattern.case_insensitive ? ascii_lower(chars[i + k]) : chars[i + k];
            match = c == pattern.bytes[k];
        }
        flags[i] = match ? uint8_t(flags[i] | bit) : uint8_t(flags[i] & ~bit);
    }
}
}  // namespace detail

// String-literal state after each byte of chars[0, count) (QuoteState), given
// the state before the first byte in *carry. On completion *carry holds the
// state after the last byte, so consecutive chunks chain. count must not
// exceed scan_chunk_limit. Machine selects the four-state machine
// (StringLiterals by default, CsvFields for CSV).
template <class Machine = StringLiterals>
cudaError_t quote_state(void* scratch, size_t& scratch_bytes, const uint8_t* chars, uint64_t count,
                        uint8_t* carry, uint8_t* state, cudaStream_t stream, Machine machine = {}) {
    if (count > scan_chunk_limit) return cudaErrorInvalidValue;
    auto input = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0),
                                                 detail::QuoteInput<Machine>{chars, carry, machine});
    auto output = thrust::make_transform_output_iterator(state, detail::QuoteApply{});
    if (!scratch) return cub::DeviceScan::InclusiveScan(nullptr, scratch_bytes, input, output, QuoteCompose{},
                                                        int64_t(count), stream);
    if (!count) return cudaSuccess;
    if (auto e = cub::DeviceScan::InclusiveScan(scratch, scratch_bytes, input, output, QuoteCompose{},
                                                int64_t(count), stream))
        return e;
    return cudaMemcpyAsync(carry, state + count - 1, 1, cudaMemcpyDeviceToDevice, stream);
}

// Bracket depth after each byte: *carry plus the running sum of +1 per
// opening and -1 per closing bracket of the set, ignoring bytes inside string
// literals when quote (a quote_state output for the same bytes) is non-null.
// An opening bracket therefore carries its inner depth and a closing bracket
// its outer depth. *carry is advanced to the depth after the last byte.
template <class Brackets, class Depth = int32_t>
cudaError_t bracket_depth(void* scratch, size_t& scratch_bytes, const uint8_t* chars, const uint8_t* quote,
                          uint64_t count, Depth* carry, Depth* depth, cudaStream_t stream) {
    if (count > scan_chunk_limit) return cudaErrorInvalidValue;
    auto input = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0),
                                                 detail::DepthInput<Brackets, Depth>{chars, quote, carry});
    if (!scratch) return cub::DeviceScan::InclusiveSum(nullptr, scratch_bytes, input, depth, int64_t(count), stream);
    if (!count) return cudaSuccess;
    if (auto e = cub::DeviceScan::InclusiveSum(scratch, scratch_bytes, input, depth, int64_t(count), stream))
        return e;
    return cudaMemcpyAsync(carry, depth + count - 1, sizeof(Depth), cudaMemcpyDeviceToDevice, stream);
}

// Bracket depth over [0, total) in chunks of at most chunk bytes, so only
// chunk*sizeof(Depth) bytes of depth are ever resident. For each chunk,
// consume(begin, count) is called on the host after the chunk's depths are
// enqueued into chunk_depth; it must enqueue its own work on the same stream
// (stream order keeps chunk_depth stable until the next chunk). scratch must
// be sized by bracket_depth for count = chunk. *carry starts at zero.
template <class Brackets, class Depth, class Consume>
cudaError_t bracket_depth_chunked(void* scratch, size_t scratch_bytes, const uint8_t* chars, const uint8_t* quote,
                                  uint64_t total, uint64_t chunk, Depth* carry, Depth* chunk_depth,
                                  cudaStream_t stream, Consume&& consume) {
    if (!chunk || chunk > scan_chunk_limit) return cudaErrorInvalidValue;
    if (auto e = cudaMemsetAsync(carry, 0, sizeof(Depth), stream)) return e;
    for (uint64_t begin = 0; begin < total; begin += chunk) {
        const uint64_t count = total - begin < chunk ? total - begin : chunk;
        size_t bytes = scratch_bytes;
        if (auto e = bracket_depth<Brackets, Depth>(scratch, bytes, chars + begin, quote ? quote + begin : nullptr,
                                                    count, carry, chunk_depth, stream))
            return e;
        if (auto e = consume(begin, count)) return e;
    }
    return cudaSuccess;
}

// Decimal token starts: bit is set in flags[i] (and cleared elsewhere) where
// chars[i] can begin a decimal token, is outside string literals (when quote
// is non-null) and follows a byte that is neither a number character nor
// rejected by Before (a functor on the preceding byte; any non-number byte by
// default). Pair with decimal_spans to find each token's end and grammar.
struct AnyDelimiter {
    __host__ __device__ bool operator()(uint8_t) const { return true; }
};
template <class Before = AnyDelimiter>
cudaError_t number_starts(const uint8_t* chars, const uint8_t* quote, uint64_t count, uint8_t* flags, uint8_t bit,
                          cudaStream_t stream) {
    if (!count) return cudaSuccess;
    detail::number_starts_kernel<Before><<<detail::grid_for(count), 256, 0, stream>>>(chars, quote, count, flags, bit);
    return cudaGetLastError();
}
// For each token start, the end of its maximal number-character run and (if
// valid is non-null) whether that run matches the decimal grammar.
inline cudaError_t decimal_spans(const uint8_t* chars, uint64_t count, const uint64_t* starts, uint64_t tokens,
                                 uint64_t* ends, uint8_t* valid, cudaStream_t stream) {
    if (!tokens) return cudaSuccess;
    detail::decimal_spans_kernel<><<<detail::grid_for(tokens), 256, 0, stream>>>(chars, count, starts, tokens, ends, valid);
    return cudaGetLastError();
}

// Literal occurrences: bit is set in flags[i] (and cleared elsewhere) where
// chars[i, i + length) equals the literal (ASCII case-insensitively when
// requested; the literal must then be lowercase). length is 1..32.
inline cudaError_t find_literal(const uint8_t* chars, uint64_t count, const char* literal, uint32_t length,
                                bool case_insensitive, uint8_t* flags, uint8_t bit, cudaStream_t stream) {
    if (!length || length > 32) return cudaErrorInvalidValue;
    if (!count) return cudaSuccess;
    detail::Pattern pattern{};
    for (uint32_t i = 0; i < length; ++i) pattern.bytes[i] = uint8_t(literal[i]);
    pattern.length = length;
    pattern.case_insensitive = case_insensitive;
    detail::pattern_kernel<><<<detail::grid_for(count), 256, 0, stream>>>(chars, count, pattern, flags, bit);
    return cudaGetLastError();
}

// Bracket span matching, fully parallel: one compaction of the bracket bytes
// (outside string literals when quote is non-null), one stable radix sort by
// level, one matching pass. depth is the bracket_depth output for the same
// bytes (carry included, so levels agree across chunks). On completion
// *found is the number of bracket bytes and, for k < *found, positions[k] is
// the k-th bracket byte (ascending, relative to chars) and ends[k] is one
// past its matching closing bracket for an opening bracket closed inside
// these bytes, span_continues for one still open at the end of a non-final
// chunk, span_unterminated for one still open at the end of the final chunk,
// and span_not_open for a closing bracket. positions and ends hold count
// entries and the scratch about 32 bytes per input byte, so chunk large
// inputs. count must not exceed scan_chunk_limit.
template <class Brackets, class Depth = int32_t>
cudaError_t bracket_spans(void* scratch, size_t& scratch_bytes, const uint8_t* chars, const uint8_t* quote,
                          const Depth* depth, uint64_t count, bool final_chunk, uint64_t* positions, uint64_t* ends,
                          uint64_t* found, cudaStream_t stream) {
    if (count > scan_chunk_limit) return cudaErrorInvalidValue;
    const uint64_t capacity = count;  // every byte may be a bracket
    auto flags = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0),
                                                 detail::BracketByte<Brackets>{chars, quote});
    size_t select_bytes = 0, sort_bytes = 0;
    if (auto e = cub::DeviceSelect::Flagged(nullptr, select_bytes, thrust::counting_iterator<uint64_t>(0), flags,
                                            positions, found, int64_t(count), stream))
        return e;
    if (auto e = cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, static_cast<const int64_t*>(nullptr),
                                                 static_cast<int64_t*>(nullptr), static_cast<const uint64_t*>(nullptr),
                                                 static_cast<uint64_t*>(nullptr), int64_t(capacity), 0, 64, stream))
        return e;
    // Layout: levels, sorted levels, order, sorted order, CUB temp.
    const size_t array = ((capacity * 8) + 255) & ~size_t(255);
    const size_t temp = select_bytes > sort_bytes ? select_bytes : sort_bytes;
    const size_t needed = 4 * array + temp;
    if (!scratch) {
        scratch_bytes = needed;
        return cudaSuccess;
    }
    if (scratch_bytes < needed) return cudaErrorInvalidValue;
    if (!count) return cudaMemsetAsync(found, 0, sizeof(uint64_t), stream);
    auto* base = static_cast<uint8_t*>(scratch);
    auto* levels = reinterpret_cast<int64_t*>(base);
    auto* sorted_levels = reinterpret_cast<int64_t*>(base + array);
    auto* order = reinterpret_cast<uint64_t*>(base + 2 * array);
    auto* sorted_order = reinterpret_cast<uint64_t*>(base + 3 * array);
    void* cub_temp = base + 4 * array;
    size_t bytes = select_bytes;
    if (auto e = cub::DeviceSelect::Flagged(cub_temp, bytes, thrust::counting_iterator<uint64_t>(0), flags, positions,
                                            found, int64_t(count), stream))
        return e;
    if (!capacity) return cudaSuccess;
    detail::bracket_levels_kernel<Brackets, Depth><<<detail::grid_for(capacity), 256, 0, stream>>>(
        chars, depth, positions, found, capacity, levels, order);
    if (auto e = cudaGetLastError()) return e;
    bytes = sort_bytes;
    if (auto e = cub::DeviceRadixSort::SortPairs(cub_temp, bytes, levels, sorted_levels, order, sorted_order,
                                                 int64_t(capacity), 0, 64, stream))
        return e;
    detail::bracket_match_kernel<Brackets><<<detail::grid_for(capacity), 256, 0, stream>>>(
        chars, positions, found, sorted_levels, sorted_order, final_chunk, ends);
    return cudaGetLastError();
}

// Compacts the positions i in [0, count) with (flags[i] & mask) != 0, in
// order, into positions, and writes their number to *selected (device).
inline cudaError_t select_positions(void* scratch, size_t& scratch_bytes, const uint8_t* flags, uint64_t count,
                                    uint8_t mask, uint64_t* positions, uint64_t* selected, cudaStream_t stream) {
    if (count > scan_chunk_limit) return cudaErrorInvalidValue;
    auto input = thrust::counting_iterator<uint64_t>(0);
    auto keep = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0), detail::FlagMask{flags, mask});
    return cub::DeviceSelect::Flagged(scratch, scratch_bytes, input, keep, positions, selected, int64_t(count), stream);
}

// Compacts the positions i in [0, count) with keep(i) (a device predicate on
// the position), in order, into positions[0, capacity), and writes the full
// selected count to *selected (device). Selections past the capacity are
// dropped, so a destination sized from an earlier count can never be
// overrun; compare *selected with the capacity to detect truncation.
template <class Keep>
cudaError_t select_positions_bounded(void* scratch, size_t& scratch_bytes, Keep keep, uint64_t count,
                                     uint64_t* positions, uint64_t capacity, uint64_t* selected,
                                     cudaStream_t stream) {
    auto input = thrust::counting_iterator<uint64_t>(0);
    auto flags = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0), keep);
    auto output = cuda::make_tabulate_output_iterator(detail::BoundedStore{positions, capacity});
    return cub::DeviceSelect::Flagged(scratch, scratch_bytes, input, flags, output, selected, int64_t(count), stream);
}
// Writes the number of positions i in [0, count) with keep(i) to *counted
// (device).
template <class Keep>
cudaError_t count_positions(void* scratch, size_t& scratch_bytes, Keep keep, uint64_t count, uint64_t* counted,
                            cudaStream_t stream) {
    auto input = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0), detail::KeepCount<Keep>{keep});
    return cub::DeviceReduce::Sum(scratch, scratch_bytes, input, counted, int64_t(count), stream);
}

}  // namespace cugeo_geometry_cuda::text

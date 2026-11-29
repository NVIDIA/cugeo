// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geoarrow_import.h"
#include "wkb_record.cuh"
#include "../geometry/region_layout.h"
#include "cugeo/geometry/cuda/api.h"
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <climits>

namespace {
using Column = cugeo_geometry_cuda_cpp_geoarrow_column;
using Counts = cugeo_geometry_cuda_cpp_geoarrow_counts;

// Complemented packed failure with atomicMax: see geoarrow_import.h.
__device__ __forceinline__ void fail(uint64_t* slot, uint64_t row, unsigned code) {
    atomicMax(reinterpret_cast<unsigned long long*>(slot),
              static_cast<unsigned long long>(~((row << 8) | code)));
}
__device__ __forceinline__ bool valid(const Column& c, uint64_t row) {
    if (!c.validity) return true;
    const uint64_t bit = c.validity_bit_offset + row;
    return (c.validity[bit >> 3] >> (bit & 7)) & 1u;
}
__device__ __forceinline__ int64_t offset_at(const Column& c, unsigned level, uint64_t index) {
    return c.widths[level] == 8
        ? static_cast<const int64_t*>(c.offsets[level])[index]
        : int64_t(static_cast<const int32_t*>(c.offsets[level])[index]);
}
// Element j of a list level spans [begin,end) of its child. Offsets must be
// nonnegative, nondecreasing and within the child's logical length.
__device__ __forceinline__ bool range(const Column& c, unsigned level, uint64_t j,
                                      uint64_t& begin, uint64_t& end) {
    const int64_t a = offset_at(c, level, j), b = offset_at(c, level, j + 1);
    if (a < 0 || b < a || uint64_t(b) > c.lengths[level]) return false;
    begin = uint64_t(a); end = uint64_t(b);
    return true;
}
__device__ __forceinline__ double ordinate(const Column& c, uint64_t coordinate, unsigned k) {
    const auto* base = c.interleaved ? c.values : c.ordinate[k];
    const auto index = c.interleaved ? coordinate * c.ordinates + k : coordinate;
    const auto* bytes = reinterpret_cast<const uint8_t*>(base) + index * sizeof(double);
    if (!(reinterpret_cast<uintptr_t>(bytes) & 7)) return *reinterpret_cast<const double*>(bytes);
    return f64(bytes, 1);
}
__device__ __forceinline__ void store(double* coordinates, uint64_t vertex, const double (&v)[4]) {
    auto* out = reinterpret_cast<double2*>(coordinates + 4 * vertex);
    out[0] = make_double2(v[0], v[1]);
    out[1] = make_double2(v[2], v[3]);
}
__device__ __forceinline__ void gather(const Column& c, uint64_t coordinate, double (&v)[4]) {
    v[0] = v[1] = v[2] = v[3] = 0.0;
    for (unsigned k = 0; k < c.ordinates; ++k) v[c.slot[k]] = ordinate(c, coordinate, k);
}
// GeoArrow spells an EMPTY Point, and an EMPTY MultiPoint member, as all-NaN
// ordinates. A coordinate with NaN XY and another ordinate that is not NaN is
// ambiguous.
enum Spelling : unsigned { kVertex, kEmpty, kAmbiguous };
__device__ __forceinline__ Spelling spelling(const Column& c, uint64_t coordinate) {
    if (!isnan(ordinate(c, coordinate, 0)) || !isnan(ordinate(c, coordinate, 1))) return kVertex;
    for (unsigned k = 2; k < c.ordinates; ++k)
        if (!isnan(ordinate(c, coordinate, k))) return kAmbiguous;
    return kEmpty;
}

__global__ void points_kernel(const Column c, double* coordinates, uint8_t* states,
                              uint8_t* dimensions, uint64_t* error) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < c.rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        dimensions[row] = uint8_t(c.dimension);
        double out[4] = {0.0, 0.0, 0.0, 0.0};
        uint8_t state = CUGEO_GEOMETRY_CUDA_NULL;
        if (valid(c, row)) {
            const Spelling s = spelling(c, row);
            if (s != kVertex) {
                if (s == kAmbiguous) fail(error, row, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_EMPTY_POINT);
                state = CUGEO_GEOMETRY_CUDA_EMPTY;
            } else {
                state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
                gather(c, row, out);
            }
        }
        store(coordinates, row, out);
        states[row] = state;
    }
}

// The nested offsets a NULL row's elements [a,b) reach are valid ranges.
__device__ bool nested_ranges(const Column& c, uint64_t a, uint64_t b) {
    if (c.family == 2 || c.family == 4) return true;
    for (uint64_t j = a; j < b; ++j) {
        uint64_t s, e;
        if (!range(c, 1, j, s, e)) return false;
        if (c.family == 6)
            for (uint64_t k = s; k < e; ++k) {
                uint64_t u, v;
                if (!range(c, 2, k, u, v)) return false;
            }
    }
    return true;
}

// One thread per row. Validates every offset the row reaches, a NULL row's
// included, and produces the row's {parts,rings,vertices} contribution and
// first logical coordinate. Member coordinates of one row are contiguous in
// the coordinate child (offsets are nondecreasing), so a row needs one source.
__global__ void scan_kernel(const Column c, Counts* counts, uint64_t* sources, uint64_t* error) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < c.rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        Counts result{0, 0, 0};
        uint64_t source = 0;
        do {
            uint64_t a, b;
            // Arrow requires monotone offsets at every level, under NULL rows
            // too; the stream-ordered import's child-length bounds rely on it.
            if (!range(c, 0, row, a, b)) { fail(error, row, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_OFFSET); break; }
            if (!valid(c, row)) {
                if (!nested_ranges(c, a, b)) fail(error, row, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_OFFSET);
                break;
            }
            if (c.family == 2 || c.family == 4) {
                const uint64_t n = b - a;
                source = a;
                if (c.family == 4) {
                    // One part per member; an EMPTY member is a ringless part.
                    uint64_t points = 0;
                    bool ok = true;
                    for (uint64_t j = a; j < b && ok; ++j) {
                        const Spelling s = spelling(c, j);
                        if (s == kAmbiguous) { fail(error, row, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_EMPTY_POINT); ok = false; }
                        points += s == kVertex;
                    }
                    if (ok) result = {n, points, points};
                    break;
                }
                if (n == 1) { fail(error, row, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_SHORT); break; }
                if (n) result = {1, 1, n};
                break;
            }
            bool ok = true, first = true;
            uint64_t parts = 0, rings = 0, vertices = 0;
            if (c.family == 3 || c.family == 5) {
                for (uint64_t j = a; j < b; ++j) {
                    uint64_t s, e;
                    if (!range(c, 1, j, s, e)) { fail(error, row, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_OFFSET); ok = false; break; }
                    if (first) { source = s; first = false; }
                    const uint64_t n = e - s;
                    if (c.family == 3 ? n < 4 : n == 1) { fail(error, row, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_SHORT); ok = false; break; }
                    if (c.family == 5) ++parts;
                    if (c.family == 5 && !n) continue; // an EMPTY member is a ringless part
                    ++rings; vertices += n;
                }
                if (ok && c.family == 3 && rings) parts = 1;
            } else {
                for (uint64_t p = a; p < b && ok; ++p) {
                    uint64_t s, e;
                    if (!range(c, 1, p, s, e)) { fail(error, row, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_OFFSET); ok = false; break; }
                    ++parts; // an EMPTY member has no ring
                    for (uint64_t k = s; k < e; ++k) {
                        uint64_t u, v;
                        if (!range(c, 2, k, u, v)) { fail(error, row, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_OFFSET); ok = false; break; }
                        if (first) { source = u; first = false; }
                        if (v - u < 4) { fail(error, row, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_SHORT); ok = false; break; }
                        ++rings; vertices += v - u;
                    }
                }
            }
            if (ok) result = {parts, rings, vertices};
        } while (false);
        counts[row] = result;
        sources[row] = source;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) counts[c.rows] = {0, 0, 0};
}

__device__ __forceinline__ void closure(const Column& c, uint64_t first, uint64_t last,
                                        uint64_t row, uint64_t* error) {
    // Closure compares XY as doubles, as the host and WKB validators do.
    if (ordinate(c, first, 0) != ordinate(c, last, 0) || ordinate(c, first, 1) != ordinate(c, last, 1))
        fail(error, row, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_RING);
}

// Row pass: per-row metadata and part/ring offsets. Cost is proportional to
// rings, not vertices. After a scan failure (*gate nonzero) the counts may
// exceed the outputs, so every row but a NULL one is written EMPTY, with zero
// offsets, and nothing is recorded.
__global__ void emit_kernel(const Column c, const Counts* counts, const uint64_t* sources,
                            uint8_t* states, uint8_t* dimensions, uint8_t* families,
                            uint64_t* row_parts, uint64_t* part_rings, uint64_t* ring_coordinates,
                            const uint64_t* gate, uint64_t* error) {
    const bool failed = gate && *gate;
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < c.rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        const Counts base = failed ? Counts{0, 0, 0} : counts[row], next = failed ? base : counts[row + 1];
        dimensions[row] = uint8_t(c.dimension);
        families[row] = uint8_t(c.family);
        row_parts[row] = base.parts;
        if (!valid(c, row)) { states[row] = CUGEO_GEOMETRY_CUDA_NULL; continue; }
        states[row] = cugeo_geometry_cuda::geometry::occupancy_state(next.vertices - base.vertices);
        if (base.parts == next.parts) continue;
        uint64_t part = base.parts, ring = base.rings;
        const uint64_t vbase = base.vertices, source = sources[row];
        const uint64_t a = uint64_t(offset_at(c, 0, row)), b = uint64_t(offset_at(c, 0, row + 1));
        switch (c.family) {
        case 2:
            part_rings[part] = ring; ring_coordinates[ring] = vbase;
            break;
        case 4:
            for (uint64_t k = 0; k < b - a; ++k) {
                part_rings[part + k] = ring;
                if (spelling(c, a + k) == kVertex) { ring_coordinates[ring] = vbase + (ring - base.rings); ++ring; }
            }
            break;
        case 3:
            part_rings[part] = ring;
            for (uint64_t j = a; j < b; ++j) {
                const uint64_t s = uint64_t(offset_at(c, 1, j)), e = uint64_t(offset_at(c, 1, j + 1));
                ring_coordinates[ring++] = vbase + (s - source);
                closure(c, s, e - 1, row, error);
            }
            break;
        case 5:
            for (uint64_t j = a; j < b; ++j) {
                const uint64_t s = uint64_t(offset_at(c, 1, j)), e = uint64_t(offset_at(c, 1, j + 1));
                part_rings[part++] = ring;
                if (s != e) ring_coordinates[ring++] = vbase + (s - source);
            }
            break;
        default:
            for (uint64_t p = a; p < b; ++p) {
                const uint64_t s = uint64_t(offset_at(c, 1, p)), e = uint64_t(offset_at(c, 1, p + 1));
                part_rings[part++] = ring;
                for (uint64_t k = s; k < e; ++k) {
                    const uint64_t u = uint64_t(offset_at(c, 2, k)), v = uint64_t(offset_at(c, 2, k + 1));
                    ring_coordinates[ring++] = vbase + (u - source);
                    closure(c, u, v - 1, row, error);
                }
            }
            break;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const Counts total = failed ? Counts{0, 0, 0} : counts[c.rows];
        row_parts[c.rows] = total.parts; part_rings[total.parts] = total.rings;
        ring_coordinates[total.rings] = total.vertices;
    }
}

// Vertex pass, one item per vertex or, for MultiPoint, per part: each item
// finds its row as the largest row whose scanned base of that count does not
// exceed it (rows without one share the next row's base and precede it),
// then gathers from that row's contiguous source. A row's vertices are its
// source's coordinates in order, except that a MultiPoint row's ringless
// parts skip their coordinate, so a MultiPoint part reads its vertex from
// the offsets the row pass wrote.
__global__ void gather_kernel(const Column c, const Counts* counts, const uint64_t* sources,
                              const uint64_t* part_rings, const uint64_t* ring_coordinates,
                              double* coordinates, const uint64_t* gate, uint64_t* error) {
    if (gate && *gate) return;
    const bool points = c.family == 4;
    const uint64_t items = points ? counts[c.rows].parts : counts[c.rows].vertices;
    for (uint64_t item = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; item < items;
         item += uint64_t(blockDim.x) * gridDim.x) {
        if (points && cugeo_geometry_cuda::geometry::ringless_part(part_rings, item)) continue;
        uint64_t lo = 0, hi = c.rows;
        while (hi - lo > 1) {
            const uint64_t mid = lo + (hi - lo) / 2;
            if ((points ? counts[mid].parts : counts[mid].vertices) <= item) lo = mid; else hi = mid;
        }
        const uint64_t vertex = points ? ring_coordinates[part_rings[item]] : item;
        double v[4];
        gather(c, sources[lo] + (item - (points ? counts[lo].parts : counts[lo].vertices)), v);
        if (!isfinite(v[0]) || !isfinite(v[1])) fail(error, lo, CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_COORDINATE);
        store(coordinates, vertex, v);
    }
}

struct CountsSum {
    __host__ __device__ Counts operator()(const Counts& a, const Counts& b) const {
        return {a.parts + b.parts, a.rings + b.rings, a.vertices + b.vertices};
    }
};
inline unsigned blocks(uint64_t n) {
    return static_cast<unsigned>((n + 255) / 256 > 65535 ? 65535 : (n + 255) / 256);
}
static_assert(CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_SCAN_COUNT_LIMIT == uint64_t{INT_MAX} * 32, "struct-scan tile floor");
} // namespace

namespace {
// One thread per bitmap byte in range; partial edge bytes are masked. The
// nested-null failure is the largest slot value, so a plain store suffices.
__global__ void all_valid_kernel(const uint8_t* bits, uint64_t first_bit, uint64_t end_bit, uint64_t* error) {
    const uint64_t first_byte = first_bit >> 3, bytes = ((end_bit + 7) >> 3) - first_byte;
    for (uint64_t i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; i < bytes; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t byte = first_byte + i, lo = byte << 3;
        unsigned mask = 0xffu;
        if (lo < first_bit) mask &= 0xffu << (first_bit - lo);
        if (lo + 8 > end_bit) mask &= 0xffu >> (lo + 8 - end_bit);
        if ((bits[byte] & mask) != mask) *error = ~uint64_t(CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_NESTED_NULL);
    }
}
}

extern "C" int cugeo_geometry_cuda_cpp_geoarrow_check_all_valid(const uint8_t* bits, uint64_t bit_offset, uint64_t length,
                                                  uint64_t* error, void* stream, uint64_t* launches) {
    if (!length) return 0;
    const uint64_t bytes = ((bit_offset + length + 7) >> 3) - (bit_offset >> 3);
    const unsigned blocks = unsigned(bytes / 256 + 1 < 4096 ? bytes / 256 + 1 : 4096);
    all_valid_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(bits, bit_offset, bit_offset + length, error);
    ++*launches;
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_geoarrow_points(const cugeo_geometry_cuda_cpp_geoarrow_column* column, double* coordinates,
                                         uint8_t* states, uint8_t* dimensions, uint64_t* error,
                                         void* stream, uint64_t* launches) {
    if (!column || column->family != 1) return cudaErrorInvalidValue;
    if (!column->rows) return cudaSuccess;
    points_kernel<<<blocks(column->rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        *column, coordinates, states, dimensions, error);
    if (launches) ++*launches;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_geoarrow_scan_rows(const cugeo_geometry_cuda_cpp_geoarrow_column* column,
                                            cugeo_geometry_cuda_cpp_geoarrow_counts* counts, uint64_t* sources,
                                            uint64_t* error, void* stream, uint64_t* launches) {
    if (!column || column->family < 2 || column->family > 6 || !counts) return cudaErrorInvalidValue;
    // Always launched (grid of one for an empty column): it writes the endpoint.
    scan_kernel<<<column->rows ? blocks(column->rows) : 1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        *column, counts, sources, error);
    if (launches) ++*launches;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_geoarrow_scan_scratch(uint64_t count, uint64_t* bytes, void* stream) {
    if (!bytes || count > CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_SCAN_COUNT_LIMIT) return cudaErrorInvalidValue;
    size_t value = 0;
    // int64_t(count) fixes CUB's offset type; the real scan uses the same cast.
    const auto status = cub::DeviceScan::ExclusiveScan(
        nullptr, value, static_cast<Counts*>(nullptr), static_cast<Counts*>(nullptr), CountsSum{},
        Counts{0, 0, 0}, int64_t(count), static_cast<cudaStream_t>(stream));
    *bytes = value;
    return status;
}
extern "C" int cugeo_geometry_cuda_cpp_geoarrow_exclusive_scan(cugeo_geometry_cuda_cpp_geoarrow_counts* values, uint64_t count,
                                                 void* scratch, uint64_t scratch_bytes, void* stream,
                                                 uint64_t* primitive_calls) {
    if (count > CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_SCAN_COUNT_LIMIT) return cudaErrorInvalidValue;
    size_t bytes = scratch_bytes;
    const auto status = cub::DeviceScan::ExclusiveScan(scratch, bytes, values, values, CountsSum{},
                                                       Counts{0, 0, 0}, int64_t(count),
                                                       static_cast<cudaStream_t>(stream));
    if (status == cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}
extern "C" int cugeo_geometry_cuda_cpp_geoarrow_emit_regions(
    const cugeo_geometry_cuda_cpp_geoarrow_column* column, const cugeo_geometry_cuda_cpp_geoarrow_counts* counts,
    const uint64_t* sources, double* coordinates, uint8_t* states, uint8_t* dimensions,
    uint8_t* families, uint64_t* row_parts, uint64_t* part_rings, uint64_t* ring_coordinates,
    uint64_t gather_bound, const uint64_t* gate, uint64_t* error, void* stream, uint64_t* launches) {
    if (!column || column->family < 2 || column->family > 6) return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    emit_kernel<<<column->rows ? blocks(column->rows) : 1, 256, 0, s>>>(
        *column, counts, sources, states, dimensions, families, row_parts, part_rings,
        ring_coordinates, gate, error);
    if (launches) ++*launches;
    if (const auto launch = cudaGetLastError()) return launch;
    if (gather_bound) {
        gather_kernel<<<blocks(gather_bound), 256, 0, s>>>(*column, counts, sources, part_rings, ring_coordinates,
                                                            coordinates, gate, error);
        if (launches) ++*launches;
    }
    return cudaGetLastError();
}

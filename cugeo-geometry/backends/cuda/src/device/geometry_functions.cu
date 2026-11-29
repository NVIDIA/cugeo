// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "function_rows.cuh"

#include "../geometry/planar_numerics.cuh"
#include "../geometry/region_row_measure.cuh"
#include "../geometry/zones_view.h"
#include "segments/primitives.cuh"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

namespace {

using cugeo_geometry_cuda::geometry::RegionView;

constexpr int kThreads = 256;
constexpr unsigned kFull = 0xffffffffu;
using cugeo_geometry_cuda::segments::grid;

// IEEE binary64 round-to-nearest without contraction, as the C++ reference
// computes on a host without fused multiply-add.
__device__ __forceinline__ double add(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ double sub(double a, double b) { return __dsub_rn(a, b); }
__device__ __forceinline__ double mul(double a, double b) { return __dmul_rn(a, b); }

using cugeo_geometry_cuda::functions::report_present_row;
using cugeo_geometry_cuda::functions::report_row;
using cugeo_geometry_cuda::functions::Rows;
using cugeo_geometry_cuda::functions::rows_of;

__global__ void control_init(cugeo_geometry_cuda_cpp_function_control* control) {
    control->family_mask = 0;
    control->axes_mask = 0;
    control->present_families = 0;
    control->present_axes = 0;
    control->present_point_axes = 0;
    control->reserved = 0;
    control->empty_parts = 0;
    control->nonfinite_row = UINT64_MAX;
    control->refused_row = UINT64_MAX;
}


__device__ uint64_t region_vertices(const cugeo_geometry_cuda_rt_zones& zones, uint64_t row) {
    return zones.ring_coordinates[zones.part_rings[zones.row_parts[zones.operand_rows.offset(row, true)]]] -
           zones.ring_coordinates[zones.part_rings[zones.row_parts[zones.operand_rows.offset(row, false)]]];
}

__device__ uint64_t region_rings(const cugeo_geometry_cuda_rt_zones& zones, uint64_t row) {
    return zones.part_rings[zones.row_parts[zones.operand_rows.offset(row, true)]] -
           zones.part_rings[zones.row_parts[zones.operand_rows.offset(row, false)]];
}

__host__ __device__ bool box_measure(uint32_t measure) {
    return (measure >= CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMIN && measure <= CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_YMAX) ||
           measure == CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_BOX;
}

// Row `row`'s box measure: one ordinate, or all four planes for BOX.
__device__ void write_box(uint32_t measure, double* values, uint64_t rows, uint64_t row,
                          double min_x, double min_y, double max_x, double max_y) {
    switch (measure) {
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMIN: values[row] = min_x; break;
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_YMIN: values[row] = min_y; break;
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMAX: values[row] = max_x; break;
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_YMAX: values[row] = max_y; break;
        default:
            values[row] = min_x;
            values[rows + row] = min_y;
            values[2 * rows + row] = max_x;
            values[3 * rows + row] = max_y;
    }
}

// Every measure of a Point-layout row, and the O(1) measures of a region row.
// `omit_closures`: NPOINTS counts no ring's closing vertex.
__global__ void measure_thread_rows(Rows rows, uint32_t measure, bool omit_closures, void* values,
                                    uint8_t* valid) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows.s.rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        const auto state = rows.state(row);
        bool defined = state != CUGEO_GEOMETRY_CUDA_NULL;
        switch (measure) {
            case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS: {
                uint64_t count = 0;
                if (state == CUGEO_GEOMETRY_CUDA_NONEMPTY && rows.s.region) {
                    count = region_vertices(rows.s.zones, row);
                    // Every ring of a Polygon or MultiPolygon row is closed.
                    const auto family = rows.family(row);
                    if (omit_closures && (family == 3 || family == 6))
                        count -= region_rings(rows.s.zones, row);
                } else if (state == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
                    count = 1;
                }
                static_cast<int32_t*>(values)[row] = defined ? static_cast<int32_t>(count) : 0;
                break;
            }
            case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE:
                static_cast<uint8_t*>(values)[row] =
                    defined ? static_cast<uint8_t>(rows.family(row) | (rows.dimension(row) << 3))
                            : 0;
                break;
            case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA:
            case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_LENGTH:
            case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER:
                static_cast<double*>(values)[row] = 0.0;
                break;
            default: {
                defined = state == CUGEO_GEOMETRY_CUDA_NONEMPTY;
                const double x = defined ? rows.x(row) : 0.0;
                const double y = defined ? rows.y(row) : 0.0;
                write_box(measure, static_cast<double*>(values), rows.s.rows, row, x, y, x, y);
                break;
            }
        }
        valid[row] = defined ? 1 : 0;
    }
}

// Region box ordinates: one warp per row.
__global__ void __launch_bounds__(kThreads, 4) measure_warp_rows(Rows rows, uint32_t measure, double* values, uint8_t* valid) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    for (uint64_t row = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         row < rows.s.rows; row += warps) {
        const auto state = rows.state(row);
        const bool defined = state == CUGEO_GEOMETRY_CUDA_NONEMPTY;
        cugeo_geometry_cuda::geometry::RowBounds box{};
        if (defined) box = cugeo_geometry_cuda::geometry::warp_row_bounds<true>(rows.zones, row, lane);
        if (lane == 0) {
            write_box(measure, values, rows.s.rows, row, box.min_x, box.min_y, box.max_x,
                      box.max_y);
            valid[row] = defined ? 1 : 0;
        }
    }
}

// --- region areas ----------------------------------------------------------
//
// A region row's area: starts[row] places the rings of each NONEMPTY row
// (area_rings) in a scan over the rows, a warp measures each ring, then a
// thread per row folds its rings in ring order. A row of many rings spreads
// over the device, and its bits are those of its rings wherever measured.

using cugeo_geometry_cuda::geometry::RingArea;

// [starts: rows + 1 | scan temp | ring areas: one per ring of the storage],
// each 256-byte aligned.
struct AreaScratch {
    uint64_t* starts = nullptr;
    void* scan = nullptr;
    size_t scan_bytes = 0;
    RingArea* ring_area = nullptr;
    uint64_t bytes = 0;
};

uint64_t aligned(uint64_t bytes) { return (bytes + 255) / 256 * 256; }

int area_scratch(const cugeo_geometry_cuda_cpp_function_source& source, void* base, cudaStream_t s,
                 AreaScratch& out) {
    const auto status = cub::DeviceScan::ExclusiveSum(nullptr, out.scan_bytes,
                                                      static_cast<uint64_t*>(nullptr),
                                                      static_cast<uint64_t*>(nullptr),
                                                      int64_t(source.rows + 1), s);
    const uint64_t scan_at = aligned((source.rows + 1) * sizeof(uint64_t));
    const uint64_t rings_at = scan_at + aligned(out.scan_bytes);
    out.bytes = rings_at + (source.zones.rings ? source.zones.rings : 1) * sizeof(RingArea);
    auto* bytes = static_cast<uint8_t*>(base);
    if (bytes) {
        out.starts = reinterpret_cast<uint64_t*>(bytes);
        out.scan = bytes + scan_at;
        out.ring_area = reinterpret_cast<RingArea*>(bytes + rings_at);
    }
    return int(status);
}

bool area_measure(const cugeo_geometry_cuda_cpp_function_source& source, uint32_t measure) {
    return source.region && measure == CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA;
}

// starts[row] = the row's ring count (0 unless NONEMPTY), starts[rows] = 0.
__global__ void area_ring_counts(Rows rows, uint64_t* starts) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row <= rows.s.rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        uint64_t count = 0;
        if (row < rows.s.rows && rows.state(row) == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            const auto rings = cugeo_geometry_cuda::geometry::area_rings(rows.zones, row);
            count = rings.end - rings.begin;
        }
        starts[row] = count;
    }
}

__global__ void __launch_bounds__(kThreads, 6) area_ring_areas(Rows rows, const uint64_t* starts, RingArea* ring_area) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t total = starts[rows.s.rows];
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    for (uint64_t i = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; i < total;
         i += warps) {
        const uint64_t row = cugeo_geometry_cuda::segments::last_at_most(starts, rows.s.rows, i);
        const uint64_t ring =
            cugeo_geometry_cuda::geometry::area_rings(rows.zones, row).begin + (i - starts[row]);
        const RingArea area = cugeo_geometry_cuda::geometry::warp_region_ring_area(rows.zones, ring, lane);
        if (lane == 0) ring_area[i] = area;
    }
}

__global__ void area_rows(Rows rows, const uint64_t* starts, const RingArea* ring_area,
                          double* values, uint8_t* valid) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows.s.rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        const auto state = rows.state(row);
        values[row] = state == CUGEO_GEOMETRY_CUDA_NONEMPTY
                          ? cugeo_geometry_cuda::geometry::row_area(rows.zones, row, ring_area + starts[row])
                          : 0.0;
        valid[row] = state != CUGEO_GEOMETRY_CUDA_NULL ? 1 : 0;
    }
}

// Adds every lane's term to `sum` in lane order (lanes [0, count)).
__device__ double ordered(double sum, double term, unsigned count) {
    for (unsigned source = 0; source < count; ++source)
        sum = add(sum, __shfl_sync(kFull, term, source));
    return sum;
}

// Summation order depends only on vertex count, preserving each row's bits
// across batch positions.
// With u = 2^-53 and L the row's length: a thread row adds at most 31 terms,
// error at most 31 u L. A lane of a warp or block row may add many terms, so
// it keeps its running sum as an unevaluated sum hi + lo, two_sum keeping
// every addition's rounding error in lo: its m terms sum within
// u + O((m u)^2) of exact, relative. The lanes and warps then join in at most
// 12 more roundings (5 butterfly levels, 7 warp partials), so the result is
// within 13 u L + O((n u)^2) L of the sum of the n segment lengths.

constexpr uint64_t kThreadVertices = 32;
constexpr uint64_t kWarpVertices = 8192;
constexpr unsigned kWarps = kThreads / 32;

// The vertices [first, end) and sequences [ring, rings) of a measured row.
struct LengthSpan {
    uint64_t first, end, ring, rings;
};

__device__ bool length_span(const Rows& rows, uint64_t row, uint8_t state, bool perimeter,
                            LengthSpan& span) {
    if (state != CUGEO_GEOMETRY_CUDA_NONEMPTY) return false;
    const auto family = rows.family(row);
    if (perimeter ? family != 3 && family != 6 : family != 2 && family != 5) return false;
    const auto& z = rows.zones;
    span.ring = z.part_rings[z.row_parts[z.operand_rows.offset(row, false)]];
    span.rings = z.part_rings[z.row_parts[z.operand_rows.offset(row, true)]];
    span.first = z.ring_coordinates[span.ring];
    span.end = z.ring_coordinates[span.rings];
    return true;
}

// x * x + y * y overflowed: x and y are scaled by an exact power of two. An
// exact length above DBL_MAX, or x or y infinite (their difference
// overflowed), gives +Inf.
__device__ __noinline__ double long_segment(double x, double y) {
    const double a = x * 0x1p-600, b = y * 0x1p-600;
    return sqrt(fma(a, a, b * b)) * 0x1p600;
}

// The length of the pair (vertex, vertex + 1): +0 for coincident vertices,
// exact where the squares, their sum and the root are.
__device__ __forceinline__ double segment(const RegionView& z, uint64_t vertex) {
    const double x = sub(xy(z, vertex + 1, 0), xy(z, vertex, 0));
    const double y = sub(xy(z, vertex + 1, 1), xy(z, vertex, 1));
    const double squared = fma(x, x, mul(y, y));
    return squared <= DBL_MAX ? sqrt(squared) : long_segment(x, y);
}

using cugeo_geometry_cuda::geometry::planar::Dd;
using cugeo_geometry_cuda::geometry::planar::two_sum;

__device__ __forceinline__ void accumulate(Dd& sum, double term) {
    const Dd next = two_sum(sum.hi, term);
    sum = {next.hi, add(sum.lo, next.lo)};
}

// An infinite hi makes lo NaN (inf - inf); the sum is then hi.
__device__ __forceinline__ double total(Dd sum) {
    return isinf(sum.hi) ? sum.hi : add(sum.hi, sum.lo);
}

__device__ double thread_length(const RegionView& z, const LengthSpan& span) {
    double sum = 0.0;
    uint64_t ring = span.ring, ring_end = z.ring_coordinates[ring + 1];
    for (uint64_t vertex = span.first; vertex + 1 < span.end; ++vertex) {
        if (vertex + 1 == ring_end) {
            ring_end = z.ring_coordinates[++ring + 1];
            continue;
        }
        sum = add(sum, segment(z, vertex));
    }
    return sum;
}

// This lane's sum over the pairs (i, i + 1), i in [first, last) and
// i - first = lane (mod 32), of a row whose vertices end at `end`. `ring` is
// the sequence holding vertex `first`. A 32-vertex window holds at most 16
// sequence ends (a sequence holds two vertices or more), so one load of 32
// ends covers it. The segment loads do not wait for the window's ends, so
// unrolled windows overlap their memory latency. Warp-uniform arguments;
// all 32 lanes call this.
__device__ double lane_length(const RegionView& z, uint64_t first, uint64_t last, uint64_t end,
                              uint64_t ring, uint64_t rings, unsigned lane) {
    Dd sum{0.0, 0.0};
#pragma unroll 4
    for (uint64_t base = first; base < last; base += 32) {
        const uint64_t vertex = base + lane;
        const double length = vertex < last && vertex + 1 < end ? segment(z, vertex) : 0.0;
        const uint64_t mine = ring + lane;
        const uint64_t ends = mine < rings ? z.ring_coordinates[mine + 1] : UINT64_MAX;
        const bool inside = ends <= base + 32;
        const unsigned cut = __reduce_or_sync(kFull, inside ? 1u << (ends - 1 - base) : 0u);
        ring += __popc(__ballot_sync(kFull, inside));
        if (!(cut >> lane & 1u)) accumulate(sum, length);
    }
    return total(sum);
}

__device__ double warp_sum(double value) {
    for (unsigned offset = 16; offset; offset >>= 1)
        value = add(value, __shfl_xor_sync(kFull, value, offset));
    return value;
}

__global__ void __launch_bounds__(kThreads)
    length_rows(Rows rows, bool perimeter, double* values, uint8_t* valid) {
    __shared__ uint64_t long_rows[kThreads];
    __shared__ unsigned long_count;
    __shared__ double partial[kWarps];
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const auto& z = rows.zones;
    for (uint64_t first = uint64_t(blockIdx.x) * kThreads; first < rows.s.rows;
         first += uint64_t(gridDim.x) * kThreads) {
        if (threadIdx.x == 0) long_count = 0;
        const uint64_t row = first + threadIdx.x;
        LengthSpan span{};
        bool measured = false;
        if (row < rows.s.rows) {
            const auto state = rows.state(row);
            measured = length_span(rows, row, state, perimeter, span);
            if (!measured || span.end - span.first <= kThreadVertices) {
                values[row] = measured ? thread_length(z, span) : 0.0;
                valid[row] = state != CUGEO_GEOMETRY_CUDA_NULL;
                measured = false;
            }
        }
        __syncthreads();
        const bool long_row = measured && span.end - span.first > kWarpVertices;
        if (long_row) long_rows[atomicAdd(&long_count, 1u)] = row;
        for (unsigned pending = __ballot_sync(kFull, measured && !long_row); pending;
             pending &= pending - 1) {
            const int source = __ffs(pending) - 1;
            const uint64_t at = __shfl_sync(kFull, span.first, source);
            const uint64_t end = __shfl_sync(kFull, span.end, source);
            const double sum = warp_sum(lane_length(z, at, end, end,
                                                    __shfl_sync(kFull, span.ring, source),
                                                    __shfl_sync(kFull, span.rings, source), lane));
            if (lane == unsigned(source)) {
                values[row] = sum;
                valid[row] = 1;
            }
        }
        __syncthreads();
        for (unsigned k = 0; k < long_count; ++k) {
            const uint64_t long_row = long_rows[k];
            LengthSpan whole;
            length_span(rows, long_row, CUGEO_GEOMETRY_CUDA_NONEMPTY, perimeter, whole);
            const uint64_t slab = (whole.end - whole.first + 32 * kWarps - 1) / (32 * kWarps) * 32;
            const uint64_t begin = whole.first + warp * slab;
            double sum = 0.0;
            if (begin < whole.end) {
                const uint64_t ring = whole.ring + cugeo_geometry_cuda::segments::last_at_most(
                    z.ring_coordinates + whole.ring, whole.rings - whole.ring + 1, begin);
                const uint64_t last = whole.end - begin < slab ? whole.end : begin + slab;
                sum = lane_length(z, begin, last, whole.end, ring, whole.rings, lane);
            }
            sum = warp_sum(sum);
            if (lane == 0) partial[warp] = sum;
            __syncthreads();
            if (threadIdx.x == 0) {
                double joined = partial[0];
                for (unsigned w = 1; w < kWarps; ++w) joined = add(joined, partial[w]);
                values[long_row] = joined;
                valid[long_row] = 1;
            }
            __syncthreads();
        }
        __syncthreads();
    }
}

// --- centroids -------------------------------------------------------------

using cugeo_geometry_cuda::geometry::planar::detail::dd_add;
using cugeo_geometry_cuda::geometry::planar::detail::dd_add_unnormalized;
using cugeo_geometry_cuda::geometry::planar::detail::dd_mul;
using cugeo_geometry_cuda::geometry::planar::detail::dd_mul_unnormalized;

// A compensated sum: hi is the rounded running sum and lo the sum of every
// addition's exact rounding error and of each double-double term's low
// part, so a sum of n terms lies within about u |sum| + n u^2 sum |term| of
// the exact one.
struct Sum {
    double hi = 0.0, lo = 0.0;
    __device__ void add(double v) {
        const Dd s = two_sum(hi, v);
        hi = s.hi;
        lo += s.lo;
    }
    __device__ void add(Dd v) {
        const Dd s = two_sum(hi, v.hi);
        hi = s.hi;
        lo += s.lo + v.lo;
    }
    __device__ void scale(int e) {
        hi = ldexp(hi, e);
        lo = ldexp(lo, e);
    }
    __device__ double value() const { return hi + lo; }
};

// Butterfly sum, each level compensated, so lanes whose sums cancel (the
// fan of a thin ring) keep the total's bits. two_sum's error is exact and
// IEEE addition commutes, so every lane holds the same bits and the tree
// shape is fixed by the lane numbering alone.
__device__ __forceinline__ Sum warp_total(Sum s) {
    for (unsigned offset = 16; offset; offset >>= 1) {
        const Dd t = two_sum(s.hi, __shfl_xor_sync(kFull, s.hi, offset));
        s.lo = (s.lo + __shfl_xor_sync(kFull, s.lo, offset)) + t.lo;
        s.hi = t.hi;
    }
    return s;
}

__device__ __forceinline__ int warp_max(int v) {
    for (unsigned offset = 16; offset; offset >>= 1) v = max(v, __shfl_xor_sync(kFull, v, offset));
    return v;
}

// (ax, ay) x (bx, by) of double-double differences, within about
// 3u^2 (|ax by| + |ay bx|) of the exact value: two exact products (fma)
// and one two_sum. Exact differences with equal products give exactly 0.
__device__ __forceinline__ Dd cross(Dd ax, Dd ay, Dd bx, Dd by) {
    const double p = ax.hi * by.hi, q = ay.hi * bx.hi;
    const Dd s = two_sum(p, -q);
    const double e = fma(ax.hi, by.hi, -p) - fma(ay.hi, bx.hi, -q);
    return {s.hi, s.lo + fma(ax.hi, by.lo, fma(ax.lo, by.hi, fma(-ay.hi, bx.lo, fma(-ay.lo, bx.hi, e))))};
}

// A row's centroid is origin + (x, y) / w: w is the area, length or count
// weight and (x, y) the matching first moments about the origin.
struct Moments {
    Sum w, x, y;
};

__device__ __forceinline__ Moments warp_total(const Moments& m) {
    return {warp_total(m.w), warp_total(m.x), warp_total(m.y)};
}

struct RowSpan {
    uint64_t first_part, last_part, first_ring, last_ring;
};

// A lane's shares of a ring's fan from its first vertex r, x(k) and y(k) its
// k-th vertex: twice the signed area of (r, p[k], p[k+1]) is
// c = (p[k] - r) x (p[k+1] - r), and (x, y) the moments c (p[k] + p[k+1] -
// 2r), three times the triangles'. Differences are exact (two_sum), c and
// each moment term double-doubles, so the fan of a thin ring, whose terms
// cancel, keeps its leading bits, and an exactly collinear ring with exact
// differences sums to exactly 0. A product below 2^-969 loses bits, at most
// 2^-1074 each, far below the tolerance beside a weight of at least
// 2^-900, which row_centroid requires.
// Each vertex difference is taken once: lane k's p[k + 1] - r is lane
// k + 1's p[k + 1] - r, and lane 31's is lane 0's of the next 32 vertices.
struct Fan {
    Sum t, x, y;
};

struct Offset {
    Dd x, y;
};

__device__ __forceinline__ Dd shuffle(Dd v, unsigned from) {
    return {__shfl_sync(kFull, v.hi, from), __shfl_sync(kFull, v.lo, from)};
}

template <class X, class Y>
__device__ Fan fan(X x, Y y, uint64_t n, unsigned lane) {
    Fan f;
    const double rx = x(0), ry = y(0);
    const auto offset = [&](uint64_t k) {
        return k < n ? Offset{two_sum(x(k), -rx), two_sum(y(k), -ry)} : Offset{};
    };
    Offset a = offset(lane);
    for (uint64_t base = 0; base + 1 < n; base += 32) {
        const Offset next = offset(base + 32 + lane);
        const Offset given = lane == 0 ? next : a;
        const Offset b{shuffle(given.x, (lane + 1) & 31), shuffle(given.y, (lane + 1) & 31)};
        if (base + lane + 1 < n) {
            const Dd c = cross(a.x, a.y, b.x, b.y);
            f.t.add(c);
            f.x.add(dd_mul_unnormalized(c, dd_add_unnormalized(a.x, b.x)));
            f.y.add(dd_mul_unnormalized(c, dd_add_unnormalized(a.y, b.y)));
        }
        a = next;
    }
    return f;
}

// The sign that makes a shell add and a hole subtract its absolute area,
// from the ring's total; 0 for a ring of zero area.
__device__ __forceinline__ double fold(const RegionView& z, double total, uint64_t part, uint64_t ring) {
    if (total == 0.0) return 0.0;
    return (total > 0.0) == (ring == z.part_rings[part]) ? 1.0 : -1.0;
}

// Calls f(v) for each segment (v, v + 1) of every sequence of the row. Lanes
// take consecutive vertices; each lane's ring cursor only moves forward.
template <class F>
__device__ void for_each_segment(const RegionView& z, const RowSpan& span, unsigned lane, F f) {
    const uint64_t last = z.ring_coordinates[span.last_ring];
    uint64_t ring = span.first_ring;
    for (uint64_t v = z.ring_coordinates[span.first_ring] + lane; v + 1 < last; v += 32) {
        while (z.ring_coordinates[ring + 1] <= v) ++ring;
        if (v + 1 != z.ring_coordinates[ring + 1]) f(v);
    }
}

__device__ __forceinline__ double X(const RegionView& z, uint64_t v) { return cugeo_geometry_cuda::geometry::xy(z, v, 0); }
__device__ __forceinline__ double Y(const RegionView& z, uint64_t v) { return cugeo_geometry_cuda::geometry::xy(z, v, 1); }

// Area moments over every ring, each a fan from its own first vertex r,
// folded in with the sign fold gives; w is three times the area so that
// x / w is the centroid. A ring's term 3 A (r - origin) is lane 0's, from
// the ring's total, so lanes whose shares of A cancel do not round it.
__device__ Moments area_moments(const RegionView& z, const RowSpan& span, double ox, double oy,
                                unsigned lane) {
    Moments sum;
    for (uint64_t part = span.first_part; part < span.last_part; ++part) {
        for (uint64_t ring = z.part_rings[part]; ring < z.part_rings[part + 1]; ++ring) {
            const uint64_t begin = z.ring_coordinates[ring];
            const auto f = fan([&](uint64_t k) { return X(z, begin + k); },
                               [&](uint64_t k) { return Y(z, begin + k); },
                               z.ring_coordinates[ring + 1] - begin, lane);
            const double area = warp_total(f.t).value();
            const double sign = fold(z, area, part, ring);
            if (sign == 0.0) continue;
            sum.w.add({sign * f.t.hi, sign * f.t.lo});
            sum.x.add({sign * f.x.hi, sign * f.x.lo});
            sum.y.add({sign * f.y.hi, sign * f.y.lo});
            if (lane == 0) {
                sum.x.add(3.0 * sign * area * (X(z, begin) - ox));
                sum.y.add(3.0 * sign * area * (Y(z, begin) - oy));
            }
        }
    }
    auto m = warp_total(sum);
    m.w = {3.0 * m.w.hi, 3.0 * m.w.lo};
    return m;
}

// Length moments over every segment of every sequence: weight the segment
// length, position its midpoint.
__device__ Moments length_moments(const RegionView& z, const RowSpan& span, double ox, double oy,
                                  unsigned lane) {
    Moments sum;
    for_each_segment(z, span, lane, [&](uint64_t v) {
        const double x0 = X(z, v), y0 = Y(z, v);
        const double ex = X(z, v + 1) - x0, ey = Y(z, v + 1) - y0;
        const double length = hypot(ex, ey);
        sum.w.add(length);
        sum.x.add(length * ((x0 - ox) + 0.5 * ex));
        sum.y.add(length * ((y0 - oy) + 0.5 * ey));
    });
    return warp_total(sum);
}

// Mean of each sequence's first vertex (every member of a Point or
// MultiPoint row, one point per ring or line otherwise).
__device__ Moments point_moments(const RegionView& z, const RowSpan& span, double ox, double oy,
                                 unsigned lane) {
    Moments sum;
    for (uint64_t ring = span.first_ring + lane; ring < span.last_ring; ring += 32) {
        const uint64_t v = z.ring_coordinates[ring];
        sum.x.add(X(z, v) - ox);
        sum.y.add(Y(z, v) - oy);
    }
    sum = warp_total(sum);
    sum.w = {double(span.last_ring - span.first_ring), 0.0};
    return sum;
}

struct Centroid {
    double x, y;
    bool present;
};

// The definition's precedence: area-weighted when the computed area is
// nonzero, else length-weighted when the length is, else the point mean.
// Every lane returns the same bits. A weight below 2^-900 or not finite
// gives a NaN ordinate for centroid_wide_rows to compute again: below it,
// the absolute errors of products and moment terms that underflow may pass
// the tolerance relative to the weight.
__device__ Centroid row_centroid(const RegionView& z, const RowSpan& span, uint8_t family,
                                 unsigned lane) {
    if (span.first_ring == span.last_ring) return {0.0, 0.0, false};
    const uint64_t origin = z.ring_coordinates[span.first_ring];
    const double ox = X(z, origin), oy = Y(z, origin);
    Moments m;
    if (family == 3 || family == 6) m = area_moments(z, span, ox, oy, lane);
    if (m.w.value() == 0.0 && family != 1 && family != 4) m = length_moments(z, span, ox, oy, lane);
    if (m.w.value() == 0.0) m = point_moments(z, span, ox, oy, lane);
    const double w = m.w.value();
    if (!(fabs(w) >= 0x1p-900 && fabs(w) <= DBL_MAX)) return {NAN, NAN, true};
    return {ox + m.x.value() / w, oy + m.y.value() / w, true};
}

// v 2^e, v a double-double, for the rows centroid_region_rows leaves to
// centroid_wide_rows; normalised, v.hi lies in [1, 2) or v is 0. Products
// and sums of normalised values carry each operand's exponent, so no fan
// quantity overflows or underflows, whatever the ring's magnitudes.
struct Ex {
    Dd v;
    int e;
};

__device__ __forceinline__ Dd scaled(Dd v, int k) { return {ldexp(v.hi, k), ldexp(v.lo, k)}; }

__device__ __forceinline__ Ex ex(Dd v, int e = 0) {
    if (v.hi == 0.0) {
        if (v.lo == 0.0) return {{0.0, 0.0}, 0};
        v = {v.lo, 0.0};
    }
    const int k = ilogb(v.hi);
    return {scaled(v, -k), e + k};
}

__device__ __forceinline__ Ex ex(double v, int e = 0) { return ex(Dd{v, 0.0}, e); }

__device__ __forceinline__ Ex operator*(Ex a, Ex b) { return ex(dd_mul(a.v, b.v), a.e + b.e); }

// The smaller operand's bits below 2^-1074 of the larger's are dropped.
__device__ __forceinline__ Ex operator+(Ex a, Ex b) {
    if (b.v.hi == 0.0) return a;
    if (a.v.hi == 0.0) return b;
    if (a.e < b.e) {
        const Ex t = a;
        a = b;
        b = t;
    }
    return ex(dd_add(a.v, scaled(b.v, b.e - a.e)), a.e);
}

__device__ __forceinline__ Ex operator-(Ex a) { return {{-a.v.hi, -a.v.lo}, a.e}; }

// x - r, exact: where it passes the binary64 range, |x| and |r| are both at
// least 2^970, so their halves are exact.
__device__ __forceinline__ Ex difference(double x, double r) {
    const Dd d = two_sum(x, -r);
    if (isfinite(d.hi)) return ex(d);
    return ex(two_sum(ldexp(x, -1), -ldexp(r, -1)), 1);
}

// A sum carried as s 2^e. Each term enters at its own exponent; the sum
// moves to the larger exponent of the two. Normalised terms are below 8, so
// a sum of at most 2^40 of them stays below 2^43 whatever their range, and
// only a term below 2^-1074 of the largest so far underflows.
struct Wide {
    Sum s;
    int e = INT_MIN / 2;
    __device__ void add(Ex t) {
        if (t.v.hi == 0.0 && t.v.lo == 0.0) return;
        if (t.e > e) {
            s.scale(e - t.e);
            e = t.e;
        }
        s.add(scaled(t.v, t.e - e));
    }
    __device__ void add(const Wide& w, double sign) { add(Ex{{sign * w.s.hi, sign * w.s.lo}, w.e}); }
};

__device__ __forceinline__ Wide warp_total(Wide w) {
    const int e = warp_max(w.e);
    w.s.scale(w.e - e);
    return {warp_total(w.s), e};
}

// a / (f b), b nonzero.
__device__ __forceinline__ double ratio(const Wide& a, const Wide& b, double f) {
    return ldexp(a.s.value() / (f * b.s.value()), a.e - b.e);
}

// The first moments (x, y) and weight w about the coordinate origin.
struct WideMoments {
    Wide w, x, y;
};

__device__ __forceinline__ WideMoments warp_total(const WideMoments& m) {
    return {warp_total(m.w), warp_total(m.x), warp_total(m.y)};
}

// fan's moments with every quantity an Ex: w the area twice, (x, y) the
// moments about the coordinate origin three times the area's.
__device__ WideMoments wide_area_moments(const RegionView& z, const RowSpan& span, unsigned lane) {
    WideMoments sum;
    for (uint64_t part = span.first_part; part < span.last_part; ++part) {
        for (uint64_t ring = z.part_rings[part]; ring < z.part_rings[part + 1]; ++ring) {
            const uint64_t begin = z.ring_coordinates[ring];
            const uint64_t n = z.ring_coordinates[ring + 1] - begin;
            const double rx = X(z, begin), ry = Y(z, begin);
            WideMoments f;
            for (uint64_t k = lane; k + 1 < n; k += 32) {
                const Ex ax = difference(X(z, begin + k), rx), ay = difference(Y(z, begin + k), ry);
                const Ex bx = difference(X(z, begin + k + 1), rx);
                const Ex by = difference(Y(z, begin + k + 1), ry);
                const Ex c = ax * by + -(ay * bx);
                f.w.add(c);
                f.x.add(c * (ax + bx));
                f.y.add(c * (ay + by));
            }
            const Wide area = warp_total(f.w);
            const double sign = fold(z, area.s.value(), part, ring);
            if (sign == 0.0) continue;
            sum.w.add(f.w, sign);
            sum.x.add(f.x, sign);
            sum.y.add(f.y, sign);
            if (lane == 0) {
                const Ex head = ex({3.0 * sign * area.s.hi, 3.0 * sign * area.s.lo}, area.e);
                sum.x.add(head * ex(rx));
                sum.y.add(head * ex(ry));
            }
        }
    }
    return warp_total(sum);
}

// A segment's length as value 2^unit: unit 2 only where the length passes
// the binary64 range, its value then from the quartered coordinates.
struct Length {
    double value;
    int unit;
};

__device__ __forceinline__ Length segment_length(const RegionView& z, uint64_t v) {
    const double length = hypot(X(z, v + 1) - X(z, v), Y(z, v + 1) - Y(z, v));
    if (isfinite(length)) return {length, 0};
    return {hypot(ldexp(X(z, v + 1), -2) - ldexp(X(z, v), -2),
                  ldexp(Y(z, v + 1), -2) - ldexp(Y(z, v), -2)),
            2};
}

// Length moments: each segment weighs its length, at its midpoint, whose
// halves are taken first since x0 + x1 may pass the range.
__device__ WideMoments wide_length_moments(const RegionView& z, const RowSpan& span, unsigned lane) {
    WideMoments sum;
    for_each_segment(z, span, lane, [&](uint64_t v) {
        const Length d = segment_length(z, v);
        const Ex length = ex(d.value, d.unit);
        sum.w.add(length);
        sum.x.add(length * ex(0.5 * X(z, v) + 0.5 * X(z, v + 1)));
        sum.y.add(length * ex(0.5 * Y(z, v) + 0.5 * Y(z, v + 1)));
    });
    return warp_total(sum);
}

// Mean of each sequence's first vertex.
__device__ WideMoments wide_point_moments(const RegionView& z, const RowSpan& span, unsigned lane) {
    WideMoments sum;
    for (uint64_t ring = span.first_ring + lane; ring < span.last_ring; ring += 32) {
        const uint64_t v = z.ring_coordinates[ring];
        sum.w.add(ex(1.0));
        sum.x.add(ex(X(z, v)));
        sum.y.add(ex(Y(z, v)));
    }
    return warp_total(sum);
}

// row_centroid's definition again, every weight and moment a Wide sum, so
// no intermediate leaves the binary64 range. A mean of ordinates at the
// largest double may still round one unit past it; clamping to the range
// moves no ordinate away from an exact centroid inside it, and gives an
// area-weighted one beyond it (a hole outside its shell, a ring that is not
// simple) the largest finite value of its sign.
__device__ Centroid wide_centroid(const RegionView& z, const RowSpan& span, uint8_t family,
                                  unsigned lane) {
    WideMoments m;
    double f = 1.0;
    if (family == 3 || family == 6) {
        m = wide_area_moments(z, span, lane);
        f = 3.0;
    }
    if (m.w.s.value() == 0.0 && family != 1 && family != 4) {
        m = wide_length_moments(z, span, lane);
        f = 1.0;
    }
    if (m.w.s.value() == 0.0) m = wide_point_moments(z, span, lane);
    const double x = ratio(m.x, m.w, f), y = ratio(m.y, m.w, f);
    return {fmin(fmax(x, -DBL_MAX), DBL_MAX), fmin(fmax(y, -DBL_MAX), DBL_MAX), true};
}

// `empty_as_null`: an EMPTY row's centroid is a NULL row, not POINT EMPTY.
// The state a centroid row of input state `state` takes.
__device__ uint8_t centroid_state(uint8_t state, bool empty_as_null) {
    return empty_as_null && state == CUGEO_GEOMETRY_CUDA_EMPTY ? uint8_t(CUGEO_GEOMETRY_CUDA_NULL) : state;
}

__device__ void write_centroid(double* coordinates, uint8_t* states, uint8_t* dimensions,
                               uint64_t row, uint8_t state, bool empty_as_null, double x,
                               double y) {
    state = centroid_state(state, empty_as_null);
    coordinates[4 * row] = x;
    coordinates[4 * row + 1] = y;
    coordinates[4 * row + 2] = 0.0;
    coordinates[4 * row + 3] = 0.0;
    states[row] = state;
    dimensions[row] = CUGEO_GEOMETRY_CUDA_XY;
}

__device__ RowSpan row_span(const RegionView& z, uint64_t row) {
    RowSpan span;
    span.first_part = z.row_parts[z.operand_rows.offset(row, false)];
    span.last_part = z.row_parts[z.operand_rows.offset(row, true)];
    span.first_ring = z.part_rings[span.first_part];
    span.last_ring = z.part_rings[span.last_part];
    return span;
}

// Region rows: one warp per row. A row whose sums overflow, or whose weight
// is below 2^-900, leaves a non-finite ordinate, which finite region input
// never otherwise gives, for centroid_wide_rows to compute again.
__global__ void centroid_region_rows(Rows rows, bool empty_as_null, double* coordinates,
                                     uint8_t* states, uint8_t* dimensions,
                                     cugeo_geometry_cuda_cpp_function_control* control) {
    if (blockIdx.x == 0 && threadIdx.x == 0) report_row(control, 1, CUGEO_GEOMETRY_CUDA_XY);
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const auto& z = rows.zones;
    bool present = false;
    for (uint64_t row = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         row < rows.s.rows; row += warps) {
        uint8_t state = rows.state(row);
        Centroid c{0.0, 0.0, false};
        if (state == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            c = row_centroid(z, row_span(z, row), rows.family(row), lane);
            if (!c.present) state = CUGEO_GEOMETRY_CUDA_EMPTY;
        }
        present |= centroid_state(state, empty_as_null) != CUGEO_GEOMETRY_CUDA_NULL;
        if (lane == 0)
            write_centroid(coordinates, states, dimensions, row, state, empty_as_null,
                           c.present ? c.x : 0.0, c.present ? c.y : 0.0);
    }
    if (lane == 0 && present) report_present_row(control, 1, CUGEO_GEOMETRY_CUDA_XY);
}

// The rows centroid_region_rows left non-finite, again in Wide sums. Each
// lane tests one row; the warp then reruns its flagged rows together, so a
// batch with none costs one read per row. Kept out of the first pass so its
// registers do not limit that pass's occupancy.
__global__ void centroid_wide_rows(Rows rows, double* coordinates) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const auto& z = rows.zones;
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u);
         base < rows.s.rows; base += stride) {
        const uint64_t row = base + lane;
        const bool flagged = row < rows.s.rows && rows.state(row) == CUGEO_GEOMETRY_CUDA_NONEMPTY &&
                             !(isfinite(coordinates[4 * row]) && isfinite(coordinates[4 * row + 1]));
        for (unsigned pending = __ballot_sync(kFull, flagged); pending; pending &= pending - 1) {
            const uint64_t r = base + __ffs(pending) - 1;
            const auto c = wide_centroid(z, row_span(z, r), rows.family(r), lane);
            if (lane == 0) {
                coordinates[4 * r] = c.x;
                coordinates[4 * r + 1] = c.y;
            }
        }
    }
}

// Point-layout rows: one thread per row; a NONEMPTY row is its own XY bits.
__global__ void centroid_point_rows(Rows rows, bool empty_as_null, double* coordinates,
                                    uint8_t* states, uint8_t* dimensions,
                                    cugeo_geometry_cuda_cpp_function_control* control) {
    if (blockIdx.x == 0 && threadIdx.x == 0) report_row(control, 1, CUGEO_GEOMETRY_CUDA_XY);
    bool any_present = false;
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows.s.rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        const auto state = rows.state(row);
        any_present |= centroid_state(state, empty_as_null) != CUGEO_GEOMETRY_CUDA_NULL;
        const bool present = state == CUGEO_GEOMETRY_CUDA_NONEMPTY;
        write_centroid(coordinates, states, dimensions, row, state, empty_as_null,
                       present ? rows.x(row) : 0.0, present ? rows.y(row) : 0.0);
    }
    if (__any_sync(kFull, any_present) && (threadIdx.x & 31) == 0)
        report_present_row(control, 1, CUGEO_GEOMETRY_CUDA_XY);
}

struct Write {
    double* coordinates;
    __device__ void operator()(uint64_t k, double x, double y) const {
        coordinates[4 * k] = x;
        coordinates[4 * k + 1] = y;
        coordinates[4 * k + 2] = 0.0;
        coordinates[4 * k + 3] = 0.0;
    }
};

// Envelope shape of a box: 1 Point, 2 LineString, 5 Polygon vertices.
__device__ uint64_t envelope_vertices(const double* box) {
    const bool flat_x = box[0] == box[2], flat_y = box[1] == box[3];
    return flat_x && flat_y ? 1 : (flat_x || flat_y ? 2 : 5);
}

// ST_Envelope preserves EMPTY rows, including ringless members.
template <bool Members>
__global__ void envelope_count_rows(Rows rows, cugeo_geometry_cuda_cpp_gather_counts* counts, double* boxes,
                                    cugeo_geometry_cuda_cpp_function_control* control) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    for (uint64_t row = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         row <= rows.s.rows; row += warps) {
        if (row == rows.s.rows) {
            if (lane == 0) counts[row] = {0, 0, 0};
            continue;
        }
        const auto state = rows.state(row);
        uint64_t vertices = 0;
        uint32_t family = rows.family(row);
        uint32_t dimension = rows.dimension(row);
        if (state == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            double box[4];
            if (rows.s.region) {
                const auto measured = cugeo_geometry_cuda::geometry::warp_row_bounds<true>(rows.zones, row, lane);
                box[0] = measured.min_x;
                box[1] = measured.min_y;
                box[2] = measured.max_x;
                box[3] = measured.max_y;
            } else {
                box[0] = box[2] = rows.x(row);
                box[1] = box[3] = rows.y(row);
                if (lane == 0 && !(isfinite(box[0]) && isfinite(box[1])))
                    atomicMin(reinterpret_cast<unsigned long long*>(&control->nonfinite_row),
                              static_cast<unsigned long long>(row));
            }
            vertices = envelope_vertices(box);
            family = vertices == 1 ? 1 : (vertices == 2 ? 2 : 3);
            dimension = CUGEO_GEOMETRY_CUDA_XY;
            if (lane == 0)
                for (int k = 0; k < 4; ++k) boxes[4 * row + k] = box[k];
        }
        uint64_t members = 0;
        if (Members && state == CUGEO_GEOMETRY_CUDA_EMPTY && rows.s.region) {
            const auto& z = rows.s.zones;
            members = cugeo_geometry_cuda::geometry::ringless_parts(z.part_rings, z.row_parts[z.operand_rows.offset(row, false)],
                                                      z.row_parts[z.operand_rows.offset(row, true)]);
        }
        if (lane == 0) {
            counts[row] = vertices ? cugeo_geometry_cuda_cpp_gather_counts{1, 1, vertices}
                                   : cugeo_geometry_cuda_cpp_gather_counts{members, 0, 0};
            if (members)
                atomicAdd(reinterpret_cast<unsigned long long*>(&control->empty_parts),
                          static_cast<unsigned long long>(members));
            report_row(control, family, dimension);
            if (state != CUGEO_GEOMETRY_CUDA_NULL) report_present_row(control, family, dimension);
        }
    }
}

struct CountsSum {
    __device__ cugeo_geometry_cuda_cpp_gather_counts operator()(const cugeo_geometry_cuda_cpp_gather_counts& a,
                                                  const cugeo_geometry_cuda_cpp_gather_counts& b) const {
        return {a.parts + b.parts, a.rings + b.rings, a.vertices + b.vertices};
    }
};

__global__ void envelope_fill_rows(Rows rows, const cugeo_geometry_cuda_cpp_gather_counts* bases,
                                   const double* boxes, cugeo_geometry_cuda_cpp_gather_rows out,
                                   uint64_t* row_parts, uint64_t* part_rings,
                                   uint64_t* ring_coordinates, double* coordinates) {
    const uint64_t count = rows.s.rows;
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row <= count;
         row += uint64_t(gridDim.x) * blockDim.x) {
        const auto base = bases[row];
        if (row == count) {
            row_parts[count] = base.parts;
            part_rings[base.parts] = base.rings;
            ring_coordinates[base.rings] = base.vertices;
            continue;
        }
        row_parts[row] = base.parts;
        const auto vertices = bases[row + 1].vertices - base.vertices;
        const auto state = rows.state(row);
        out.states[row] = vertices ? CUGEO_GEOMETRY_CUDA_NONEMPTY : (state == CUGEO_GEOMETRY_CUDA_NULL ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_EMPTY);
        out.families[row] = rows.family(row);
        out.dimensions[row] = vertices ? CUGEO_GEOMETRY_CUDA_XY : rows.dimension(row);
        for (auto part = base.parts; part < bases[row + 1].parts; ++part)
            part_rings[part] = base.rings;
        if (!vertices) continue;
        ring_coordinates[base.rings] = base.vertices;
        const Write write{coordinates + 4 * base.vertices};
        const double* box = boxes + 4 * row;
        if (vertices == 1) {
            out.families[row] = 1;
            write(0, box[0], box[1]);
        } else if (vertices == 2) {
            out.families[row] = 2;
            write(0, box[0], box[1]);
            write(1, box[2], box[3]);
        } else {
            out.families[row] = 3;
            write(0, box[0], box[1]);
            write(1, box[0], box[3]);
            write(2, box[2], box[3]);
            write(3, box[2], box[1]);
            write(4, box[0], box[1]);
        }
    }
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_function_control_init(cugeo_geometry_cuda_cpp_function_control* control, void* stream,
                                               uint64_t* launches) {
    control_init<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(control);
    ++*launches;
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_measure_scratch(cugeo_geometry_cuda_cpp_function_source source, uint32_t measure,
                                         uint64_t* bytes, void* stream) {
    *bytes = 0;
    if (!source.rows || !area_measure(source, measure)) return 0;
    AreaScratch scratch;
    const int status = area_scratch(source, nullptr, static_cast<cudaStream_t>(stream), scratch);
    *bytes = scratch.bytes;
    return status;
}

extern "C" int cugeo_geometry_cuda_cpp_measure_rows(cugeo_geometry_cuda_cpp_function_source source, uint32_t measure,
                                      uint32_t flags, void* values, uint8_t* valid, void* scratch,
                                      void* stream,
                                      uint64_t* launches) {
    if (!source.rows) return 0;
    const auto rows = rows_of(source);
    const auto s = static_cast<cudaStream_t>(stream);
    if (area_measure(source, measure)) {
        AreaScratch area;
        if (const int status = area_scratch(source, scratch, s, area)) return status;
        area_ring_counts<<<grid(source.rows + 1), kThreads, 0, s>>>(rows, area.starts);
        auto status = cub::DeviceScan::ExclusiveSum(area.scan, area.scan_bytes, area.starts,
                                                    area.starts, int64_t(source.rows + 1), s);
        if (status == cudaSuccess) {
            area_ring_areas<<<grid(32 * source.zones.rings, kThreads), kThreads, 0, s>>>(
                rows, area.starts, area.ring_area);
            area_rows<<<grid(source.rows), kThreads, 0, s>>>(
                rows, area.starts, area.ring_area, static_cast<double*>(values), valid);
            status = cudaGetLastError();
        }
        *launches += 3;
        return int(status);
    }
    if (source.region && (measure == CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_LENGTH ||
                          measure == CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER)) {
        length_rows<<<grid(source.rows), kThreads, 0, s>>>(
            rows, measure == CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER, static_cast<double*>(values), valid);
    } else if (source.region && box_measure(measure)) {
        measure_warp_rows<<<grid(source.rows, kThreads / 32), kThreads, 0, s>>>(
            rows, measure, static_cast<double*>(values), valid);
    } else {
        measure_thread_rows<<<grid(source.rows, kThreads), kThreads, 0, s>>>(
            rows, measure, flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_OMIT_RING_CLOSURES, values, valid);
    }
    ++*launches;
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_centroid_rows(cugeo_geometry_cuda_cpp_function_source source, uint32_t flags,
                                       double* coordinates, uint8_t* states, uint8_t* dimensions,
                                       cugeo_geometry_cuda_cpp_function_control* control, void* stream,
                                       uint64_t* launches) {
    if (!source.rows) return 0;
    const auto s = static_cast<cudaStream_t>(stream);
    const bool empty_as_null = flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_EMPTY_AS_NULL;
    if (source.region) {
        centroid_region_rows<<<grid(source.rows, kThreads / 32), kThreads, 0, s>>>(
            rows_of(source), empty_as_null, coordinates, states, dimensions, control);
        centroid_wide_rows<<<grid(source.rows, kThreads), kThreads, 0, s>>>(
            rows_of(source), coordinates);
        ++*launches;
    } else {
        centroid_point_rows<<<grid(source.rows, kThreads), kThreads, 0, s>>>(
            rows_of(source), empty_as_null, coordinates, states, dimensions, control);
    }
    ++*launches;
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_envelope_counts(cugeo_geometry_cuda_cpp_function_source source,
                                         bool members, cugeo_geometry_cuda_cpp_gather_counts* counts,
                                         double* boxes, cugeo_geometry_cuda_cpp_function_control* control,
                                         void* stream, uint64_t* launches) {
    const auto blocks = grid(source.rows + 1, kThreads / 32);
    const auto s = static_cast<cudaStream_t>(stream);
    if (members) {
        envelope_count_rows<true>
            <<<blocks, kThreads, 0, s>>>(rows_of(source), counts, boxes, control);
    } else {
        envelope_count_rows<false>
            <<<blocks, kThreads, 0, s>>>(rows_of(source), counts, boxes, control);
    }
    ++*launches;
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_envelope_scan_scratch(uint64_t rows, uint64_t* bytes,
                                                    void* stream) {
    size_t scan = 0;
    const auto status = cub::DeviceScan::ExclusiveScan(
        nullptr, scan, static_cast<cugeo_geometry_cuda_cpp_gather_counts*>(nullptr),
        static_cast<cugeo_geometry_cuda_cpp_gather_counts*>(nullptr), CountsSum{},
        cugeo_geometry_cuda_cpp_gather_counts{0, 0, 0}, int64_t(rows + 1), static_cast<cudaStream_t>(stream));
    *bytes = scan;
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_envelope_scan(cugeo_geometry_cuda_cpp_gather_counts* counts, uint64_t rows,
                                            void* scratch, uint64_t scratch_bytes, void* stream,
                                            uint64_t* primitive_calls) {
    size_t bytes = scratch_bytes;
    const auto status = cub::DeviceScan::ExclusiveScan(
        scratch, bytes, counts, counts, CountsSum{}, cugeo_geometry_cuda_cpp_gather_counts{0, 0, 0},
        int64_t(rows + 1), static_cast<cudaStream_t>(stream));
    if (status == cudaSuccess) ++*primitive_calls;
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_envelope_fill(cugeo_geometry_cuda_cpp_function_source source,
                                       const cugeo_geometry_cuda_cpp_gather_counts* bases, const double* boxes,
                                       cugeo_geometry_cuda_cpp_gather_rows rows, uint64_t* row_parts,
                                       uint64_t* part_rings, uint64_t* ring_coordinates,
                                       double* coordinates, void* stream, uint64_t* launches) {
    envelope_fill_rows<<<grid(source.rows + 1, kThreads), kThreads, 0,
                         static_cast<cudaStream_t>(stream)>>>(rows_of(source), bases, boxes, rows,
                                                              row_parts, part_rings,
                                                              ring_coordinates, coordinates);
    ++*launches;
    return int(cudaGetLastError());
}

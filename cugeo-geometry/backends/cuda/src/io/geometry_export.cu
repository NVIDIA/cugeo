// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry_export.h"
#include "geometry_order_key.cuh"
#include "geometry_wkt.cuh"
#include "geometry_wkb_row.cuh"
#include "../geometry/region_layout.h"
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/iterator>
#include <cuda/std/limits>
#include <climits>

namespace {
using Geometry = cugeo_geometry_cuda_cpp_export_geometry;
using Plan = cugeo_geometry_cuda_cpp_export_plan;
using Box = cugeo_geometry_cuda_cpp_export_box;
constexpr unsigned kBlock = 256;
constexpr uint64_t kU32 = 0xffffffffull;

inline unsigned blocks(uint64_t n) {
    return static_cast<unsigned>((n + kBlock - 1) / kBlock > 65535 ? 65535 : (n + kBlock - 1) / kBlock);
}
__device__ __forceinline__ uint64_t global_thread() { return uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; }
__device__ __forceinline__ uint64_t grid_stride() { return uint64_t(blockDim.x) * gridDim.x; }
using namespace cugeo_geometry_cuda_export_wkb;

struct Or {
    __device__ __forceinline__ uint32_t operator()(uint32_t a, uint32_t b) const { return a | b; }
};

// The WKT text of a present row without its vertex text, recording the
// dimension of each of its region sequences.
__device__ uint64_t wkt_structure(const Geometry& g, uint64_t row, unsigned state, const cugeo_geometry_cuda_cpp_export_wkt& wkt,
                                  uint64_t rings_begin, uint8_t* ring_dimensions) {
    auto row_wkt=wkt;
    if (g.row_srid) row_wkt.srid=g.row_srid[row];
    cugeo_geometry_cuda_export_wkt::Text t{nullptr, 0, 0};
    if (g.kind == CUGEO_GEOMETRY_CUDA_POINT) {
        cugeo_geometry_cuda_export_wkt::point_row(t, g, row, state, row_wkt, [](cugeo_geometry_cuda_export_wkt::Text& text) { text.skip(0); });
        return t.pos;
    }
    const uint8_t dimension = g.dimensions[row];
    cugeo_geometry_cuda_export_wkt::region_row(t, g, row, row_wkt, [&](cugeo_geometry_cuda_export_wkt::Text& text, uint64_t r) {
        ring_dimensions[r - rings_begin] = dimension;
        text.skip(0);
    });
    return t.pos;
}

template <bool Ringless>
__global__ void plan_kernel(const Geometry g, uint64_t first, uint64_t count, uint32_t encoding,
                            cugeo_geometry_cuda_cpp_export_wkb wkb, cugeo_geometry_cuda_cpp_export_wkt wkt, uint64_t* sizes,
                            uint8_t* ring_dimensions, Plan* plan) {
    uint64_t nulls = 0, empties = 0; uint32_t mask = 0;
    const uint64_t rings_begin =
        encoding == CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKT && g.kind != CUGEO_GEOMETRY_CUDA_POINT ? g.part_rings[g.row_parts[first]] : 0;
    for (uint64_t i = global_thread(); i < count; i += grid_stride()) {
        const uint64_t row = first + i;
        const unsigned state = g.states[row];
        uint64_t size = 0;
        if (state == CUGEO_GEOMETRY_CUDA_NULL) {
            ++nulls;
        } else {
            if (state == CUGEO_GEOMETRY_CUDA_EMPTY) ++empties;
            const unsigned family = g.kind == CUGEO_GEOMETRY_CUDA_POINT ? 1u : g.families[row];
            const unsigned dimension = g.dimensions[row];
            if (family >= 1 && family <= 6 && dimension <= CUGEO_GEOMETRY_CUDA_XYZM)
                mask |= 1u << ((family - 1) * 4 + dimension);
            else row_failure(&plan->failure, row, CUGEO_GEOMETRY_CUDA_CPP_EXPORT_FAMILY);
            if (encoding == CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB && dimension <= CUGEO_GEOMETRY_CUDA_XYZM) {
                if (wkb.effective_srids) wkb.srid = wkb.effective_srids[i];
                size = wkb_size<Ringless>(g, row, state, wkb, &plan->failure);
            }
            if (encoding == CUGEO_GEOMETRY_CUDA_CPP_EXPORT_ORDER_KEY && dimension <= CUGEO_GEOMETRY_CUDA_XYZM && family >= 1 && family <= 6)
                size = cugeo_geometry_cuda_order_key::kPrefixBytes + cugeo_geometry_cuda_order_key::body_size(g, row, &plan->failure);
            if (encoding == CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKT && dimension <= CUGEO_GEOMETRY_CUDA_XYZM)
                size = wkt_structure(g, row, state, wkt, rings_begin, ring_dimensions);
        }
        if (sizes) sizes[i] = size;
    }
    using Counts = cub::BlockReduce<unsigned long long, kBlock>;
    using Masks = cub::BlockReduce<uint32_t, kBlock>;
    __shared__ union { typename Counts::TempStorage counts; typename Masks::TempStorage masks; } temp;
    const auto block_nulls = Counts(temp.counts).Sum(nulls);
    __syncthreads();
    const auto block_empties = Counts(temp.counts).Sum(empties);
    __syncthreads();
    const auto block_mask = Masks(temp.masks).Reduce(mask, Or{});
    if (threadIdx.x == 0) {
        if (block_nulls) atomicAdd(reinterpret_cast<unsigned long long*>(&plan->null_count), block_nulls);
        if (block_empties) atomicAdd(reinterpret_cast<unsigned long long*>(&plan->empty_count), block_empties);
        if (block_mask) atomicOr(&plan->type_mask, block_mask);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (sizes) sizes[count] = 0;
        if (g.kind == CUGEO_GEOMETRY_CUDA_POINT) {
            plan->parts_begin = plan->parts_end = plan->rings_begin = plan->rings_end = 0;
            plan->vertices_begin = first; plan->vertices_end = first + count;
        } else {
            plan->parts_begin = g.row_parts[first]; plan->parts_end = g.row_parts[first + count];
            plan->rings_begin = g.part_rings[plan->parts_begin]; plan->rings_end = g.part_rings[plan->parts_end];
            plan->vertices_begin = g.ring_coordinates[plan->rings_begin];
            plan->vertices_end = g.ring_coordinates[plan->rings_end];
        }
    }
}

__global__ void validity_kernel(const Geometry g, uint64_t first, uint64_t count, uint64_t words,
                                uint32_t nonempty_only, uint32_t* bitmap) {
    for (uint64_t w = global_thread(); w < words; w += grid_stride()) {
        uint32_t bits = 0;
        const uint64_t base = w * 32, end = base >= count ? 0 : count - base < 32 ? count - base : 32;
        for (uint64_t b = 0; b < end; ++b)
            if (nonempty_only ? g.states[first + base + b] == CUGEO_GEOMETRY_CUDA_NONEMPTY : g.states[first + base + b] != CUGEO_GEOMETRY_CUDA_NULL)
                bits |= 1u << b;
        bitmap[w] = bits;
    }
}

// Moves an export failure slot's code past the GeoArrow import's codes.
__device__ __forceinline__ uint64_t stream_failure(uint64_t slot) {
    return slot ? ~(~slot + CUGEO_GEOMETRY_CUDA_CPP_EXPORT_FAILURE_BASE) : 0;
}
// The failure word of a stream-ordered write (cugeo_geometry_cuda_cpp_export_publication),
// the same in every thread, since the scan has completed sizes and the plan.
__device__ uint64_t published_failure(const cugeo_geometry_cuda_cpp_export_publication& publication, const Plan* plan,
                                      uint64_t total, uint32_t offset_width) {
    uint64_t word = publication.gate ? *publication.gate : 0;
    if (!word) word = stream_failure(plan->failure);
    if (!word && total > publication.capacity) word = stream_failure(~uint64_t(CUGEO_GEOMETRY_CUDA_CPP_EXPORT_PAYLOAD_BOUND));
    if (!word && offset_width == 4 && total > CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_PAYLOAD_LIMIT)
        word = stream_failure(~uint64_t(CUGEO_GEOMETRY_CUDA_CPP_EXPORT_INT32_PAYLOAD));
    return word;
}

// Row pass: offsets, headers, member counts and one packed destination per
// ring ((byte position << 2) | dimension) for the vertex pass. Point rows
// write their coordinate here, and with Ringless so do ringless MultiPoint
// parts (quiet NaN). A stream-ordered write's first thread publishes its
// outcome. Cost is proportional to rings.
template <bool Ringless>
__global__ void wkb_rows_kernel(const Geometry g, uint64_t first, uint64_t count, cugeo_geometry_cuda_cpp_export_wkb wkb,
                                const Plan* plan, const uint64_t* sizes, void* offsets, uint8_t* out,
                                uint64_t* ring_bytes, cugeo_geometry_cuda_cpp_export_publication publication) {
    if (publication.failure) {
        const uint64_t total = sizes[count];
        const uint64_t word = published_failure(publication, plan, total, wkb.offset_width);
        if (global_thread() == 0) {
            *publication.failure = word;
            publication.outcome[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE] = word;
            publication.outcome[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT] = plan->null_count;
            publication.outcome[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES] = total;
        }
        if (word) return;
    }
    const uint64_t rings_begin = plan->rings_begin;
    for (uint64_t i = global_thread(); i < count; i += grid_stride()) {
        const uint64_t row = first + i;
        uint64_t pos = sizes[i];
        if (wkb.offset_width == 8) static_cast<int64_t*>(offsets)[i] = int64_t(pos);
        else static_cast<int32_t*>(offsets)[i] = int32_t(pos);
        const unsigned state = g.states[row];
        if (state == CUGEO_GEOMETRY_CUDA_NULL) continue;
        if (wkb.effective_srids) wkb.srid = wkb.effective_srids[i];
        write_row<Ringless>(g, row, state, wkb, pos, out, ring_bytes, rings_begin);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (wkb.offset_width == 8) static_cast<int64_t*>(offsets)[count] = int64_t(sizes[count]);
        else static_cast<int32_t*>(offsets)[count] = int32_t(sizes[count]);
    }
}

__global__ void wkb_vertices_kernel(const Geometry g, const Plan* plan, const uint64_t* ring_bytes, uint8_t* out,
                                    const uint64_t* abort, bool big_endian) {
    if (abort && *abort) return;
    const uint64_t rings_begin = plan->rings_begin, rings_end = plan->rings_end;
    const uint64_t vertices_begin = plan->vertices_begin, vertices_end = plan->vertices_end;
    for (uint64_t v = vertices_begin + global_thread(); v < vertices_end; v += grid_stride()) {
        write_vertex(g, rings_begin, rings_end, v, ring_bytes, out, big_endian);
    }
}

// The payload offset of each NONEMPTY Point of a row whose XY are both NaN, in
// record order, at its position in the row pass's layout from pos: a Point
// row, a region row of family 1, or a MultiPoint member with a vertex.
template <class Visit>
__device__ void nan_points(const Geometry& g, uint64_t row, uint64_t pos, const cugeo_geometry_cuda_cpp_export_wkb& wkb,
                           Visit visit) {
    if (g.states[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY) return;
    const auto nan_xy = [&](uint64_t v) { return isnan(g.coordinates[4 * v]) && isnan(g.coordinates[4 * v + 1]); };
    if (g.kind == CUGEO_GEOMETRY_CUDA_POINT) {
        if (nan_xy(row)) visit(pos);
        return;
    }
    const unsigned family = g.families[row];
    const auto e = extent(g, row);
    if (family == 1 && e.r0 != e.r1 && nan_xy(g.ring_coordinates[e.r0])) visit(pos);
    if (family != 4) return;
    const uint64_t member = header_bytes(wkb, false) + 8ull * ordinates_of(g.dimensions[row]);
    pos += header_bytes(wkb, true) + 4;
    for (uint64_t p = e.p0; p < e.p1; ++p, pos += member)
        if (!cugeo_geometry_cuda::geometry::ringless_part(g.part_rings, p) && nan_xy(g.ring_coordinates[g.part_rings[p]]))
            visit(pos);
}
__global__ void nan_points_kernel(const Geometry g, uint64_t first, uint64_t count, cugeo_geometry_cuda_cpp_export_wkb wkb,
                                  const uint64_t* sizes, uint64_t* counts, uint64_t* claims) {
    if (!claims && global_thread() == 0) counts[count] = 0;
    for (uint64_t i = global_thread(); i < count; i += grid_stride()) {
        if (!claims) {
            uint64_t n = 0;
            nan_points(g, first + i, 0, wkb, [&](uint64_t) { ++n; });
            counts[i] = n;
        } else {
            uint64_t k = counts[i];
            nan_points(g, first + i, sizes[i], wkb, [&](uint64_t at) { claims[k++] = at; });
        }
    }
}

struct Chain { const uint64_t* arrays[3]; };
__global__ void offsets_kernel(Chain chain, uint32_t length, uint64_t start, uint64_t n, uint64_t base,
                               void* out, uint32_t width) {
    for (uint64_t i = global_thread(); i <= n; i += grid_stride()) {
        uint64_t value = start + i;
        for (uint32_t k = 0; k < length; ++k) value = chain.arrays[k][value];
        value -= base;
        if (width == 8) static_cast<int64_t*>(out)[i] = int64_t(value);
        else static_cast<int32_t*>(out)[i] = int32_t(value);
    }
}

struct Ordinates { double* out[4]; uint32_t slots[4]; };
__global__ void coordinates_kernel(const Geometry g, uint64_t begin, uint64_t end, uint32_t ordinates,
                                   Ordinates o) {
    for (uint64_t v = begin + global_thread(); v < end; v += grid_stride()) {
        const double* c = g.coordinates + 4 * v;
        for (uint32_t k = 0; k < ordinates; ++k) o.out[k][v - begin] = c[o.slots[k]];
    }
}
__global__ void part_points_kernel(const Geometry g, uint64_t begin, uint64_t end, uint32_t ordinates,
                                   Ordinates o) {
    for (uint64_t p = begin + global_thread(); p < end; p += grid_stride()) {
        const bool ringless = cugeo_geometry_cuda::geometry::ringless_part(g.part_rings, p);
        const double* c = ringless ? nullptr : g.coordinates + 4 * g.ring_coordinates[g.part_rings[p]];
        for (uint32_t k = 0; k < ordinates; ++k) o.out[k][p - begin] = ringless ? quiet_nan() : c[o.slots[k]];
    }
}
__global__ void point_rows_kernel(const Geometry g, uint64_t first, uint64_t count, uint32_t ordinates,
                                  Ordinates o) {
    for (uint64_t i = global_thread(); i < count; i += grid_stride()) {
        const uint64_t row = first + i;
        const unsigned state = g.states[row];
        uint64_t vertex = row;
        bool empty = state == CUGEO_GEOMETRY_CUDA_EMPTY;
        if (g.kind != CUGEO_GEOMETRY_CUDA_POINT && state != CUGEO_GEOMETRY_CUDA_NULL) {
            const auto e = extent(g, row);
            empty = empty || e.r0 == e.r1;
            vertex = e.v0;
        }
        const double* c = g.coordinates + 4 * vertex;
        for (uint32_t k = 0; k < ordinates; ++k)
            o.out[k][i] = state == CUGEO_GEOMETRY_CUDA_NULL ? 0.0 : empty ? quiet_nan() : c[o.slots[k]];
    }
}

struct BoxUnion {
    __host__ __device__ __forceinline__ Box operator()(const Box& a, const Box& b) const {
        return {a.xmin < b.xmin ? a.xmin : b.xmin, a.ymin < b.ymin ? a.ymin : b.ymin,
                a.xmax > b.xmax ? a.xmax : b.xmax, a.ymax > b.ymax ? a.ymax : b.ymax};
    }
};
__host__ __device__ __forceinline__ Box identity_box() {
    const double inf = cuda::std::numeric_limits<double>::infinity();
    return {inf, inf, -inf, -inf};
}
struct VertexBox {
    const double* coordinates;
    __host__ __device__ __forceinline__ Box operator()(uint64_t v) const {
        const double x = coordinates[4 * v], y = coordinates[4 * v + 1];
        return {x, y, x, y};
    }
};
struct RowVertexStart {
    const uint64_t* row_parts; const uint64_t* part_rings; const uint64_t* ring_coordinates;
    __host__ __device__ __forceinline__ uint64_t operator()(uint64_t row) const {
        return ring_coordinates[part_rings[row_parts[row]]];
    }
};
using VertexBoxes = cuda::transform_iterator<VertexBox, cuda::counting_iterator<uint64_t>>;
using RowStarts = cuda::transform_iterator<RowVertexStart, cuda::counting_iterator<uint64_t>>;

__global__ void point_boxes_kernel(const Geometry g, uint64_t first, uint64_t count, Box* boxes) {
    for (uint64_t i = global_thread(); i < count; i += grid_stride()) {
        const uint64_t row = first + i;
        if (g.states[row] == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            const double x = g.coordinates[4 * row], y = g.coordinates[4 * row + 1];
            boxes[i] = {x, y, x, y};
        } else boxes[i] = identity_box();
    }
}
__global__ void box_children_kernel(const Geometry g, uint64_t first, uint64_t count, const Box* boxes,
                                    double* xmin, double* ymin, double* xmax, double* ymax) {
    for (uint64_t i = global_thread(); i < count; i += grid_stride()) {
        const bool valid = g.states[first + i] == CUGEO_GEOMETRY_CUDA_NONEMPTY;
        const Box b = boxes[i];
        xmin[i] = valid ? b.xmin : 0.0; ymin[i] = valid ? b.ymin : 0.0;
        xmax[i] = valid ? b.xmax : 0.0; ymax[i] = valid ? b.ymax : 0.0;
    }
}
static_assert(sizeof(Box) == 32, "export box is four binary64 values");
} // namespace

extern "C" int cugeo_geometry_cuda_cpp_export_plan_rows(const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
                                     uint32_t encoding, const cugeo_geometry_cuda_cpp_export_wkb* wkb,
                                     const cugeo_geometry_cuda_cpp_export_wkt* wkt, uint64_t* sizes, uint8_t* ring_dimensions,
                                     cugeo_geometry_cuda_cpp_export_plan* plan, void* stream, uint64_t* launches) {
    const bool sized = encoding == CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB || encoding == CUGEO_GEOMETRY_CUDA_CPP_EXPORT_ORDER_KEY ||
                       encoding == CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKT;
    const bool text = encoding == CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKT;
    if (!geometry || !plan || sized != (sizes != nullptr) || (encoding == CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB && !wkb) ||
        text != (wkt != nullptr) || (!text && ring_dimensions) ||
        (text && geometry->kind != CUGEO_GEOMETRY_CUDA_POINT && geometry->rows && !ring_dimensions))
        return cudaErrorInvalidValue;
    const cugeo_geometry_cuda_cpp_export_wkb options = wkb ? *wkb : cugeo_geometry_cuda_cpp_export_wkb{};
    const cugeo_geometry_cuda_cpp_export_wkt text_options = wkt ? *wkt : cugeo_geometry_cuda_cpp_export_wkt{};
    // Always launched (a grid of one for an empty range): it writes the extent.
    const auto launch = geometry->empty_parts ? plan_kernel<true> : plan_kernel<false>;
    launch<<<count ? blocks(count) : 1, kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        *geometry, first, count, encoding, options, text_options, sizes, ring_dimensions, plan);
    if (launches) ++*launches;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_export_scan_scratch(uint64_t count, uint64_t* bytes, void* stream) {
    if (!bytes) return cudaErrorInvalidValue;
    size_t value = 0;
    const auto status = cub::DeviceScan::ExclusiveSum(nullptr, value, static_cast<uint64_t*>(nullptr),
                                                      static_cast<uint64_t*>(nullptr), int64_t(count),
                                                      static_cast<cudaStream_t>(stream));
    *bytes = value;
    return status;
}
extern "C" int cugeo_geometry_cuda_cpp_export_scan(uint64_t* values, uint64_t count, void* scratch, uint64_t scratch_bytes,
                                     void* stream, uint64_t* primitive_calls) {
    size_t bytes = scratch_bytes;
    const auto status = cub::DeviceScan::ExclusiveSum(scratch, bytes, values, values, int64_t(count),
                                                      static_cast<cudaStream_t>(stream));
    if (status == cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}
extern "C" int cugeo_geometry_cuda_cpp_export_validity(const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
                                         uint32_t nonempty_only, uint32_t* bitmap, void* stream,
                                         uint64_t* launches) {
    if (!geometry) return cudaErrorInvalidValue;
    const uint64_t words = cugeo_geometry_cuda_cpp_export_validity_bytes(count) / 4;
    if (!words) return cudaSuccess;
    validity_kernel<<<blocks(words), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(*geometry, first, count, words,
                                                                                 nonempty_only, bitmap);
    if (launches) ++*launches;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_export_wkb_write(const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
                                          const cugeo_geometry_cuda_cpp_export_wkb* wkb, const cugeo_geometry_cuda_cpp_export_plan* plan,
                                          uint64_t vertex_bound, const uint64_t* sizes, void* offsets,
                                          uint8_t* payload, uint64_t* ring_bytes,
                                          const cugeo_geometry_cuda_cpp_export_publication* publication, void* stream,
                                          uint64_t* launches) {
    if (!geometry || !wkb || !plan || (wkb->offset_width != 4 && wkb->offset_width != 8)) return cudaErrorInvalidValue;
    if (publication && (!sizes || !publication->failure || !publication->outcome)) return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto rows = geometry->empty_parts ? wkb_rows_kernel<true> : wkb_rows_kernel<false>;
    rows<<<count ? blocks(count) : 1, kBlock, 0, s>>>(*geometry, first, count, *wkb, plan, sizes, offsets, payload,
                                                       ring_bytes, publication ? *publication
                                                                               : cugeo_geometry_cuda_cpp_export_publication{});
    if (launches) ++*launches;
    if (const auto launch = cudaGetLastError()) return launch;
    return cugeo_geometry_cuda_cpp_export_ring_vertices(geometry, plan, vertex_bound, ring_bytes, payload,
                                          publication ? publication->failure : nullptr, wkb->big_endian, stream,
                                          launches);
}
extern "C" int cugeo_geometry_cuda_cpp_export_ring_vertices(const cugeo_geometry_cuda_cpp_export_geometry* geometry,
                                              const cugeo_geometry_cuda_cpp_export_plan* plan, uint64_t vertex_bound,
                                              const uint64_t* ring_bytes, uint8_t* payload, const uint64_t* abort,
                                              uint32_t big_endian, void* stream, uint64_t* launches) {
    if (!geometry || !plan) return cudaErrorInvalidValue;
    if (geometry->kind != CUGEO_GEOMETRY_CUDA_POINT && vertex_bound) {
        wkb_vertices_kernel<<<blocks(vertex_bound), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
            *geometry, plan, ring_bytes, payload, abort, big_endian != 0);
        if (launches) ++*launches;
    }
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_export_nan_points(const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first,
                                           uint64_t count, const cugeo_geometry_cuda_cpp_export_wkb* wkb, const uint64_t* sizes,
                                           uint64_t* counts, uint64_t* claims, void* stream, uint64_t* launches) {
    if (!geometry || !wkb || !counts || (claims && !sizes)) return cudaErrorInvalidValue;
    nan_points_kernel<<<count ? blocks(count) : 1, kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        *geometry, first, count, *wkb, sizes, counts, claims);
    if (launches) ++*launches;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_export_offsets(const uint64_t* const* arrays, uint32_t chain_length, uint64_t start,
                                        uint64_t n, uint64_t base, void* out, uint32_t width, void* stream,
                                        uint64_t* launches) {
    if (chain_length > 3 || (width != 4 && width != 8) || !out) return cudaErrorInvalidValue;
    Chain chain{};
    for (uint32_t k = 0; k < chain_length; ++k) chain.arrays[k] = arrays[k];
    offsets_kernel<<<blocks(n + 1), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(chain, chain_length, start, n,
                                                                                    base, out, width);
    if (launches) ++*launches;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_export_coordinates(const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t begin, uint64_t end,
                                            uint32_t ordinates, const uint32_t* slots, double* const* out,
                                            void* stream, uint64_t* launches) {
    if (!geometry || ordinates < 2 || ordinates > 4) return cudaErrorInvalidValue;
    if (end <= begin) return cudaSuccess;
    Ordinates o{};
    for (uint32_t k = 0; k < ordinates; ++k) { o.out[k] = out[k]; o.slots[k] = slots[k]; }
    coordinates_kernel<<<blocks(end - begin), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(*geometry, begin, end,
                                                                                            ordinates, o);
    if (launches) ++*launches;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_export_part_points(const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t begin, uint64_t end,
                                             uint32_t ordinates, const uint32_t* slots, double* const* out,
                                             void* stream, uint64_t* launches) {
    if (!geometry || ordinates < 2 || ordinates > 4) return cudaErrorInvalidValue;
    if (end <= begin) return cudaSuccess;
    Ordinates o{};
    for (uint32_t k = 0; k < ordinates; ++k) { o.out[k] = out[k]; o.slots[k] = slots[k]; }
    part_points_kernel<<<blocks(end - begin), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(*geometry, begin, end,
                                                                                            ordinates, o);
    if (launches) ++*launches;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_export_point_rows(const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
                                           uint32_t ordinates, const uint32_t* slots, double* const* out, void* stream,
                                           uint64_t* launches) {
    if (!geometry || ordinates < 2 || ordinates > 4) return cudaErrorInvalidValue;
    if (!count) return cudaSuccess;
    Ordinates o{};
    for (uint32_t k = 0; k < ordinates; ++k) { o.out[k] = out[k]; o.slots[k] = slots[k]; }
    point_rows_kernel<<<blocks(count), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(*geometry, first, count,
                                                                                     ordinates, o);
    if (launches) ++*launches;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_export_bbox_scratch(uint64_t count, uint64_t* segmented_bytes, uint64_t* reduce_bytes,
                                             void* stream) {
    if (!segmented_bytes || !reduce_bytes) return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    size_t segmented = 0, reduce = 0;
    const VertexBoxes in(cuda::counting_iterator<uint64_t>(0), VertexBox{nullptr});
    const RowStarts starts(cuda::counting_iterator<uint64_t>(0), RowVertexStart{nullptr, nullptr, nullptr});
    auto status = cub::DeviceSegmentedReduce::Reduce(nullptr, segmented, in, static_cast<Box*>(nullptr),
                                                     int64_t(count), starts, starts + 1, BoxUnion{},
                                                     identity_box(), s);
    if (status == cudaSuccess)
        status = cub::DeviceReduce::Reduce(nullptr, reduce, static_cast<Box*>(nullptr), static_cast<Box*>(nullptr),
                                           int64_t(count), BoxUnion{}, identity_box(), s);
    *segmented_bytes = segmented; *reduce_bytes = reduce;
    return status;
}
extern "C" int cugeo_geometry_cuda_cpp_export_bbox(const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
                                     cugeo_geometry_cuda_cpp_export_box* boxes, double* xmin, double* ymin, double* xmax,
                                     double* ymax, cugeo_geometry_cuda_cpp_export_box* total, void* segmented_scratch,
                                     uint64_t segmented_bytes, void* reduce_scratch, uint64_t reduce_bytes,
                                     void* stream, uint64_t* launches, uint64_t* primitive_calls) {
    if (!geometry || !total) return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto& g = *geometry;
    if (count) {
        if (g.kind == CUGEO_GEOMETRY_CUDA_POINT) {
            point_boxes_kernel<<<blocks(count), kBlock, 0, s>>>(g, first, count, boxes);
            if (launches) ++*launches;
            if (const auto launch = cudaGetLastError()) return launch;
        } else {
            size_t bytes = segmented_bytes;
            const VertexBoxes in(cuda::counting_iterator<uint64_t>(0), VertexBox{g.coordinates});
            const RowStarts starts(cuda::counting_iterator<uint64_t>(first),
                                   RowVertexStart{g.row_parts, g.part_rings, g.ring_coordinates});
            const auto status = cub::DeviceSegmentedReduce::Reduce(segmented_scratch, bytes, in, boxes, int64_t(count),
                                                                   starts, starts + 1, BoxUnion{}, identity_box(), s);
            if (status != cudaSuccess) return status;
            if (primitive_calls) ++*primitive_calls;
        }
        box_children_kernel<<<blocks(count), kBlock, 0, s>>>(g, first, count, boxes, xmin, ymin, xmax, ymax);
        if (launches) ++*launches;
        if (const auto launch = cudaGetLastError()) return launch;
    }
    size_t bytes = reduce_bytes;
    const auto status = cub::DeviceReduce::Reduce(reduce_scratch, bytes, boxes, total, int64_t(count), BoxUnion{},
                                                  identity_box(), s);
    if (status == cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// WKT export passes (geometry_export.h): the vertex text sizes and their
// scan, the row totals, and the write. The work item of the ordinate text,
// the costly part, is one vertex; a row pass writes the rest of each row in
// time proportional to its parts and sequences, as the WKB row pass does.
#include "geometry_export.h"
#include "wkt_number.cuh"
#include "wkb_walk.cuh"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

namespace {
using Geometry = cugeo_geometry_cuda_cpp_export_geometry;
using Plan = cugeo_geometry_cuda_cpp_export_plan;
using cugeo_geometry_cuda_export_wkt::Text;
constexpr unsigned kBlock = 256;

inline unsigned blocks(uint64_t n) {
    return static_cast<unsigned>((n + kBlock - 1) / kBlock > 65535 ? 65535 : (n + kBlock - 1) / kBlock);
}
__device__ __forceinline__ uint64_t global_thread() { return uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; }
__device__ __forceinline__ uint64_t grid_stride() { return uint64_t(blockDim.x) * gridDim.x; }

__device__ __forceinline__ void put_offset(void* offsets, uint32_t width, uint64_t i, uint64_t value) {
    if (width == 8) static_cast<int64_t*>(offsets)[i] = int64_t(value);
    else static_cast<int32_t*>(offsets)[i] = int32_t(value);
}

using Records = cugeo_geometry_cuda_cpp_export_wkt_records;

struct RecordInventory : PrivatePolicy {
    uint64_t spans = 0;
    __device__ void coordinates(uint64_t, uint64_t bytes, uint8_t) {
        fields += bytes != 0;
        spans += bytes != 0;
    }
};

// Storage is immutable and structurally validated. The common walker still
// bounds every read; a failed walk prevents publication of the whole export.
template <class Policy>
__device__ bool record(const Geometry& g, uint64_t row, Walk<Policy>& walk) {
    const auto& v = g.wkb;
    const uint64_t a = v.offsets[row], b = v.offsets[row + 1];
    const auto order = v.payload[a];
    const auto type = wkb_type(u32(v.payload + a + 1, order));
    walk.exceptions = v.nan_points;
    walk.next = cugeo_geometry_cuda_cpp_wkb_claim_begin(v, a);
    walk.last = cugeo_geometry_cuda_cpp_wkb_claim_begin(v, b);
    walk.payload = v.payload; walk.cursor = a + 5 + type.srid_bytes; walk.end = b;
    walk.dimension = type.dimension; walk.stride = uint64_t(ordinates(type.dimension)) * 8;
    walk.header(a, type.family, type.dimension, type.srid_bytes, true, order);
    bool mixed = false;
    if (walk.body(type.family, order, a))
        while ((walk.leaves || walk.pending) && walk.member(order, mixed)) {}
    if (type.family <= 3) walk.component(a, walk.cursor, type.family, walk.nonempty);
    return !walk.state && walk.cursor == b && walk.claims_valid && walk.next == walk.last;
}

__device__ void record_failure(Plan* plan, uint64_t row) {
    atomicMax(reinterpret_cast<unsigned long long*>(&plan->failure),
              static_cast<unsigned long long>(~((row << 8) | CUGEO_GEOMETRY_CUDA_CPP_EXPORT_FAMILY)));
}

__global__ void record_inventory_kernel(Geometry g, uint64_t first, uint64_t count,
                                         Records records, uint64_t* sizes, Plan* plan) {
    for (uint64_t i = global_thread(); i < count; i += grid_stride()) {
        const uint64_t row = first + i;
        sizes[i] = records.row_fields[i] = records.row_spans[i] = 0;
        if (g.states[row] == CUGEO_GEOMETRY_CUDA_NULL) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&plan->null_count), 1ULL);
            continue;
        }
        if (g.states[row] == CUGEO_GEOMETRY_CUDA_EMPTY)
            atomicAdd(reinterpret_cast<unsigned long long*>(&plan->empty_count), 1ULL);
        atomicOr(&plan->type_mask, 1u << ((g.families[row] - 1) * 4 + g.dimensions[row]));
        Walk<RecordInventory> walk{};
        if (!record(g, row, walk)) { record_failure(plan, row); continue; }
        records.row_fields[i] = walk.fields;
        records.row_spans[i] = walk.spans;
    }
    if (!global_thread()) sizes[count] = records.row_fields[count] = records.row_spans[count] = 0;
}

// Headers and sequence boundaries use the WKT grammar shared with normalized
// storage. Only coordinate spans are deferred to the parallel vertex pass.
struct RecordText : PrivatePolicy {
    Text text;
    const uint8_t* record_payload;
    cugeo_geometry_cuda_cpp_export_wkt wkt;
    Records records;
    const uint64_t* vertex_text;
    uint64_t field_base, field_limit, span, span_limit, depth = 0;
    uint64_t header_offset = 0;
    uint32_t family = 0, dimension = 0, parent = 0, numbers = 0, rings_left = 0;
    bool writing = false, bounded = true;

    __device__ void finish() {
        if (family == 3 && numbers > 1) text.put(')');
        while (depth && !records.frames[field_base + depth - 1].remaining) {
            text.put(')');
            --depth;
        }
    }
    __device__ void header(uint64_t offset, uint32_t f, unsigned dim, uint32_t, bool root, uint8_t) {
        parent = 0;
        if (depth) {
            auto& frame = records.frames[field_base + depth - 1];
            parent = frame.family;
            if (!frame.first) text.put(',');
            frame.first = 0;
            --frame.remaining;
        }
        header_offset = offset; family = f; dimension = dim; numbers = rings_left = 0;
        if (root || parent == 7) cugeo_geometry_cuda_export_wkt::head(text, f, dim, wkt, root);
    }
    __device__ void number(uint64_t, uint32_t n, uint8_t) {
        ++numbers;
        if (family >= 4) {
            if (!n) { cugeo_geometry_cuda_export_wkt::empty(text); finish(); }
            else if (field_base + depth < field_limit) {
                text.put('(');
                records.frames[field_base + depth++] = {n, family, 1};
            } else bounded = false;
        } else if (family == 3) {
            if (numbers == 1) {
                rings_left = n;
                if (n) text.put('('); else cugeo_geometry_cuda_export_wkt::empty(text);
            } else if (rings_left--) {
                if (numbers > 2) text.put(',');
            }
        }
    }
    __device__ void coordinates(uint64_t source, uint64_t bytes, uint8_t order) {
        if (!bytes) {
            if (family == 2) cugeo_geometry_cuda_export_wkt::empty(text);
            return;
        }
        if (span >= span_limit) { bounded = false; return; }
        uint64_t n = bytes / (8 * ordinates(dimension));
        if (family == 1) {
            const bool named = next < last && exceptions[next] == header_offset;
            if (!named && isnan(f64(record_payload + source, order)) && isnan(f64(record_payload + source + 8, order))) n = 0;
        }
        if (!writing) {
            records.spans[span] = {source, dimension, order};
            records.vertices[span] = n;
        }
        cugeo_geometry_cuda_export_wkt::sequence(text, n != 0, !(family == 1 && parent == 4 && wkt.extended),
            [&](Text& t) {
                if (writing) {
                    records.positions[span] = t.pos;
                    t.skip(vertex_text[records.vertices[span + 1]] - vertex_text[records.vertices[span]]);
                } else t.skip(0);
            });
        ++span;
    }
    __device__ void component(uint64_t, uint64_t, uint32_t, bool) { finish(); }
};

__global__ void record_text_kernel(Geometry g, uint64_t first, uint64_t count,
                                    cugeo_geometry_cuda_cpp_export_wkt wkt, Records records, Plan* plan,
                                    uint64_t* sizes, const uint64_t* vertex_text,
                                    void* offsets, uint8_t* payload) {
    if (plan->failure) return;
    for (uint64_t i = global_thread(); i < count; i += grid_stride()) {
        const uint64_t row = first + i;
        const bool writing = offsets != nullptr;
        if (writing) put_offset(offsets, wkt.offset_width, i, sizes[i]);
        if (g.states[row] == CUGEO_GEOMETRY_CUDA_NULL) continue;
        Walk<RecordText> walk{};
        walk.text = {payload, writing ? sizes[i] : 0, 0};
        walk.record_payload = g.wkb.payload; walk.wkt = wkt;
        if (g.row_srid) walk.wkt.srid=g.row_srid[row]; walk.records = records; walk.vertex_text = vertex_text; walk.writing = writing;
        walk.field_base = records.row_fields[i]; walk.field_limit = records.row_fields[i + 1];
        walk.span = records.row_spans[i]; walk.span_limit = records.row_spans[i + 1];
        if (walk.field_limit > records.capacity || walk.span_limit > records.capacity ||
            !record(g, row, walk) || !walk.bounded || walk.depth || walk.span != walk.span_limit) {
            record_failure(plan, row); continue;
        }
        if (!writing) sizes[i] = walk.text.pos;
    }
    if (!global_thread() && offsets) put_offset(offsets, wkt.offset_width, count, sizes[count]);
}

__device__ uint64_t record_span(Records records, uint64_t vertex) {
    uint64_t lo = 0, hi = records.capacity + 1;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (records.vertices[mid] <= vertex) lo = mid + 1; else hi = mid;
    }
    return lo - 1;
}

__device__ void record_coordinate(Text& text, Geometry g, Records records, uint64_t span,
                                  uint64_t vertex, uint32_t places) {
    const auto s = records.spans[span];
    const auto n = ordinates(s.dimension);
    const auto source = s.source + (vertex - records.vertices[span]) * n * 8;
    double c[4]{};
    for (unsigned k = 0; k < n; ++k) c[s.dimension == CUGEO_GEOMETRY_CUDA_XYM && k == 2 ? 3 : k] = f64(g.wkb.payload + source + k * 8, s.order);
    cugeo_geometry_cuda_export_wkt::coordinate(text, c, s.dimension, places);
    if (vertex + 1 < records.vertices[span + 1]) text.put(',');
}

// The sequence of a region vertex: the last sequence of the range whose
// first vertex does not exceed it (every normalized sequence holds a vertex).
__device__ __forceinline__ uint64_t ring_of(const Geometry& g, const Plan& plan, uint64_t v) {
    uint64_t lo = plan.rings_begin, hi = plan.rings_end;
    while (hi - lo > 1) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (g.ring_coordinates[mid] <= v) lo = mid; else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ unsigned dimension_of(uint8_t code) { return code <= CUGEO_GEOMETRY_CUDA_XYZM ? code : CUGEO_GEOMETRY_CUDA_XY; }

// vertex_text[i]: the text bytes of the range's i-th vertex and the comma
// after it within its sequence; zero for i past the range's vertices.
__global__ void vertex_sizes_kernel(const Geometry g, uint64_t first, uint64_t count, cugeo_geometry_cuda_cpp_export_wkt wkt,
                                    const Plan* plan, uint64_t bound, const uint8_t* ring_dimensions,
                                    uint64_t* vertex_text, Records records) {
    const Plan p = *plan;
    const uint64_t vertices = g.kind == CUGEO_GEOMETRY_CUDA_WKB ? records.vertices[records.capacity] :
                              g.kind == CUGEO_GEOMETRY_CUDA_POINT ? count : p.vertices_end - p.vertices_begin;
    for (uint64_t i = global_thread(); i <= bound; i += grid_stride()) {
        uint64_t bytes = 0;
        if (i < vertices && g.kind == CUGEO_GEOMETRY_CUDA_WKB) {
            Text t{nullptr, 0, 0};
            record_coordinate(t, g, records, record_span(records, i), i, wkt.places);
            bytes = t.pos;
        } else if (i < vertices && g.kind == CUGEO_GEOMETRY_CUDA_POINT) {
            const uint64_t row = first + i;
            if (g.states[row] == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
                Text t{nullptr, 0, 0};
                cugeo_geometry_cuda_export_wkt::coordinate(t, g.coordinates + 4 * row, dimension_of(g.dimensions[row]), wkt.places);
                bytes = t.pos;
            }
        } else if (i < vertices) {
            const uint64_t v = p.vertices_begin + i, r = ring_of(g, p, v);
            Text t{nullptr, 0, 0};
            cugeo_geometry_cuda_export_wkt::coordinate(t, g.coordinates + 4 * v, dimension_of(ring_dimensions[r - p.rings_begin]),
                                         wkt.places);
            bytes = t.pos + (v + 1 < g.ring_coordinates[r + 1] ? 1 : 0);
        }
        vertex_text[i] = bytes;
    }
}

// sizes[i] += the vertex text of present row first + i, from the scanned
// vertex_text (a row's vertices are contiguous).
__global__ void row_totals_kernel(const Geometry g, uint64_t first, uint64_t count, const Plan* plan,
                                  const uint64_t* vertex_text, uint64_t* sizes, Records records, uint64_t bound) {
    if (plan->failure) return;
    if (g.kind == CUGEO_GEOMETRY_CUDA_WKB && records.vertices[records.capacity] > bound) {
        if (!global_thread()) record_failure(const_cast<Plan*>(plan), first);
        return;
    }
    const uint64_t vertices_begin = plan->vertices_begin;
    for (uint64_t i = global_thread(); i < count; i += grid_stride()) {
        const uint64_t row = first + i;
        if (g.states[row] == CUGEO_GEOMETRY_CUDA_NULL) continue;
        uint64_t v0 = i, v1 = i + 1;
        if (g.kind == CUGEO_GEOMETRY_CUDA_WKB) {
            v0 = records.vertices[records.row_spans[i]];
            v1 = records.vertices[records.row_spans[i + 1]];
        } else if (g.kind != CUGEO_GEOMETRY_CUDA_POINT) {
            v0 = g.ring_coordinates[g.part_rings[g.row_parts[row]]] - vertices_begin;
            v1 = g.ring_coordinates[g.part_rings[g.row_parts[row + 1]]] - vertices_begin;
        }
        sizes[i] += vertex_text[v1] - vertex_text[v0];
    }
}

// Row pass: offsets and each present row's text. A Point layout's coordinate
// is written here; a region sequence's position is recorded for the vertex
// pass and its vertex text skipped.
__global__ void wkt_rows_kernel(const Geometry g, uint64_t first, uint64_t count, cugeo_geometry_cuda_cpp_export_wkt wkt,
                                const Plan* plan, const uint64_t* sizes, const uint64_t* vertex_text,
                                void* offsets, uint8_t* out, uint64_t* ring_positions) {
    const uint64_t rings_begin = plan->rings_begin, vertices_begin = plan->vertices_begin;
    for (uint64_t i = global_thread(); i < count; i += grid_stride()) {
        const uint64_t row = first + i;
        put_offset(offsets, wkt.offset_width, i, sizes[i]);
        const unsigned state = g.states[row];
        if (state == CUGEO_GEOMETRY_CUDA_NULL) continue;
        if (g.row_srid) wkt.srid=g.row_srid[row];
        Text t{out, sizes[i], 0};
        if (g.kind == CUGEO_GEOMETRY_CUDA_POINT) {
            cugeo_geometry_cuda_export_wkt::point_row(t, g, row, state, wkt, [&](Text& text) {
                cugeo_geometry_cuda_export_wkt::coordinate(text, g.coordinates + 4 * row, dimension_of(g.dimensions[row]),
                                             wkt.places);
            });
            continue;
        }
        cugeo_geometry_cuda_export_wkt::region_row(t, g, row, wkt, [&](Text& text, uint64_t r) {
            ring_positions[r - rings_begin] = text.pos;
            const uint64_t a = g.ring_coordinates[r] - vertices_begin, b = g.ring_coordinates[r + 1] - vertices_begin;
            text.skip(vertex_text[b] - vertex_text[a]);
        });
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) put_offset(offsets, wkt.offset_width, count, sizes[count]);
}

// Vertex pass: each region vertex's text, and the comma before the next
// vertex of its sequence, at its sequence's recorded position.
__global__ void wkt_vertices_kernel(const Geometry g, cugeo_geometry_cuda_cpp_export_wkt wkt, const Plan* plan,
                                    const uint64_t* vertex_text, const uint8_t* ring_dimensions,
                                    const uint64_t* ring_positions, uint8_t* out, Records records) {
    const Plan p = *plan;
    if (g.kind == CUGEO_GEOMETRY_CUDA_WKB) {
        for (uint64_t v = global_thread(); v < records.vertices[records.capacity]; v += grid_stride()) {
            const uint64_t span = record_span(records, v);
            Text t{out, records.positions[span] + vertex_text[v] - vertex_text[records.vertices[span]], 0};
            record_coordinate(t, g, records, span, v, wkt.places);
        }
        return;
    }
    for (uint64_t v = p.vertices_begin + global_thread(); v < p.vertices_end; v += grid_stride()) {
        const uint64_t r = ring_of(g, p, v), first_vertex = g.ring_coordinates[r];
        Text t{out, ring_positions[r - p.rings_begin] + vertex_text[v - p.vertices_begin] -
                        vertex_text[first_vertex - p.vertices_begin], 0};
        cugeo_geometry_cuda_export_wkt::coordinate(t, g.coordinates + 4 * v, dimension_of(ring_dimensions[r - p.rings_begin]),
                                     wkt.places);
        if (v + 1 < g.ring_coordinates[r + 1]) t.put(',');
    }
}
} // namespace

extern "C" int cugeo_geometry_cuda_cpp_export_wkt_size(const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
                                         const cugeo_geometry_cuda_cpp_export_wkt* wkt, cugeo_geometry_cuda_cpp_export_plan* plan,
                                         uint64_t vertex_bound, const uint8_t* ring_dimensions, uint64_t* vertex_text,
                                         uint64_t* sizes, const cugeo_geometry_cuda_cpp_export_wkt_records* records,
                                         void* scan_scratch, uint64_t scan_bytes, void* stream,
                                         uint64_t* launches, uint64_t* primitive_calls) {
    if (!geometry || !wkt || !plan || !vertex_text || !sizes ||
        (geometry->kind == CUGEO_GEOMETRY_CUDA_REGION && geometry->rows && !ring_dimensions) ||
        (geometry->kind == CUGEO_GEOMETRY_CUDA_POINT && vertex_bound < count))
        return cudaErrorInvalidValue;
    auto* s = static_cast<cudaStream_t>(stream);
    if (geometry->kind == CUGEO_GEOMETRY_CUDA_WKB) {
        if (!records) return cudaErrorInvalidValue;
        record_inventory_kernel<<<count ? blocks(count) : 1, kBlock, 0, s>>>(*geometry, first, count, *records, sizes, plan);
        if (launches) ++*launches;
        if (const auto error = cudaGetLastError()) return error;
        for (auto* prefix : {records->row_fields, records->row_spans}) {
            if (const auto error = cugeo_geometry_cuda_cpp_export_scan(prefix, count + 1, scan_scratch, scan_bytes, stream, primitive_calls))
                return error;
        }
        if (const auto error = cudaMemsetAsync(records->vertices, 0, (records->capacity + 1) * 8, s)) return error;
        if (count) {
            record_text_kernel<<<blocks(count), kBlock, 0, s>>>(*geometry, first, count, *wkt, *records, plan,
                                                                sizes, nullptr, nullptr, nullptr);
            if (launches) ++*launches;
            if (const auto error = cudaGetLastError()) return error;
        }
        if (const auto error = cugeo_geometry_cuda_cpp_export_scan(records->vertices, records->capacity + 1, scan_scratch,
                                                     scan_bytes, stream, primitive_calls)) return error;
    }
    vertex_sizes_kernel<<<blocks(vertex_bound + 1), kBlock, 0, s>>>(*geometry, first, count, *wkt, plan, vertex_bound,
                                                                    ring_dimensions, vertex_text, records ? *records : Records{});
    if (launches) ++*launches;
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    size_t bytes = scan_bytes;
    status = cub::DeviceScan::ExclusiveSum(scan_scratch, bytes, vertex_text, vertex_text, int64_t(vertex_bound + 1), s);
    if (status != cudaSuccess) return status;
    if (primitive_calls) ++*primitive_calls;
    if (!count) return cudaSuccess;
    row_totals_kernel<<<blocks(count), kBlock, 0, s>>>(*geometry, first, count, plan, vertex_text, sizes, records ? *records : Records{}, vertex_bound);
    if (launches) ++*launches;
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_export_wkt_write(const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
                                          const cugeo_geometry_cuda_cpp_export_wkt* wkt, const cugeo_geometry_cuda_cpp_export_plan* plan,
                                          uint64_t vertex_bound, const uint64_t* sizes, const uint64_t* vertex_text,
                                          const uint8_t* ring_dimensions, void* offsets, uint8_t* payload,
                                          uint64_t* ring_positions, const cugeo_geometry_cuda_cpp_export_wkt_records* records,
                                          void* stream, uint64_t* launches) {
    if (!geometry || !wkt || !plan || !sizes || !vertex_text || !offsets ||
        (wkt->offset_width != 4 && wkt->offset_width != 8))
        return cudaErrorInvalidValue;
    auto* s = static_cast<cudaStream_t>(stream);
    if (geometry->kind == CUGEO_GEOMETRY_CUDA_WKB) {
        if (!records) return cudaErrorInvalidValue;
        record_text_kernel<<<count ? blocks(count) : 1, kBlock, 0, s>>>(*geometry, first, count, *wkt, *records,
            const_cast<Plan*>(plan), const_cast<uint64_t*>(sizes), vertex_text, offsets, payload);
    } else {
        wkt_rows_kernel<<<count ? blocks(count) : 1, kBlock, 0, s>>>(*geometry, first, count, *wkt, plan, sizes,
                                                                  vertex_text, offsets, payload, ring_positions);
    }
    if (launches) ++*launches;
    auto status = cudaGetLastError();
    if (status != cudaSuccess || geometry->kind == CUGEO_GEOMETRY_CUDA_POINT || !vertex_bound) return status;
    wkt_vertices_kernel<<<blocks(vertex_bound), kBlock, 0, s>>>(*geometry, *wkt, plan, vertex_text, ring_dimensions,
                                                               ring_positions, payload, records ? *records : Records{});
    if (launches) ++*launches;
    return cudaGetLastError();
}

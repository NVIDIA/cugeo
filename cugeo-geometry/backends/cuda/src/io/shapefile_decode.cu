// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Shapefile geometry decode kernels. See shapefile_decode.h for the bridge
// contract and cuda_interop.h (cugeo_geometry_cuda_geometry_decode_shapefile_device) for the
// public semantics. Gather kernels with polygon ring grouping (ESRI
// orientation + ring-in-ring), per-row LineString/MultiLineString choice, Z/M
// and per-row status.
#include "shapefile_decode.h"
#include "../geometry/region_layout.h"
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <cuda/iterator>
#include <cuda_runtime.h>
#include <climits>

namespace {
using Column = cugeo_geometry_cuda_cpp_shp_column;
using Counts = cugeo_geometry_cuda_cpp_shp_counts;
using Evidence = cugeo_geometry_cuda_cpp_shp_evidence;

using Source = cugeo_geometry_cuda_cpp_shp_source;

constexpr unsigned kWarp = 32;
constexpr unsigned kBlock = 256;

inline unsigned blocks(uint64_t n) {
    const uint64_t b = (n + kBlock - 1) / kBlock;
    return static_cast<unsigned>(b == 0 ? 1 : (b > 65535 ? 65535 : b));
}

__device__ __forceinline__ uint32_t be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}
__device__ __forceinline__ int32_t le32(const uint8_t* p) {
    if (!(reinterpret_cast<uintptr_t>(p) & 3)) return *reinterpret_cast<const int32_t*>(p);
    return int32_t(uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24));
}
// Records start on 16-bit word boundaries, so ordinates are often only 4- or
// 2-byte aligned. Use the widest load the address admits.
__device__ __forceinline__ double f64(const uint8_t* p) {
    const auto a = reinterpret_cast<uintptr_t>(p);
    if (!(a & 7)) return *reinterpret_cast<const double*>(p);
    if (!(a & 3)) {
        const auto* w = reinterpret_cast<const uint32_t*>(p);
        return __hiloint2double(int(w[1]), int(w[0]));
    }
    unsigned long long bits = 0;
    for (int i = 7; i >= 0; --i) bits = (bits << 8) | p[i];
    return __longlong_as_double(static_cast<long long>(bits));
}

__device__ __forceinline__ void fail(Evidence* evidence, uint32_t* status, uint64_t row, unsigned code) {
    atomicMax(reinterpret_cast<unsigned long long*>(&evidence->error),
              static_cast<unsigned long long>(~((row << 8) | code)));
    atomicMax(status + row, code);
}

__device__ __forceinline__ uint32_t default_dimension(const Column& c) {
    return c.z ? CUGEO_GEOMETRY_CUDA_XYZ : (c.m ? CUGEO_GEOMETRY_CUDA_XYM : CUGEO_GEOMETRY_CUDA_XY);
}

// Whether a record's 8-byte header and content lie in the record area.
__device__ __forceinline__ bool in_record_area(uint64_t shp_bytes, uint64_t offset, uint64_t content) {
    return offset >= 100 && offset <= shp_bytes && shp_bytes - offset >= 8 && content <= shp_bytes - offset - 8;
}
__device__ __forceinline__ bool spans_admitted(const Column& c, const Evidence* evidence) {
    return evidence->spans <= c.shp_bytes - 100;
}

struct Record {
    int32_t type = 0;
    int64_t parts = 0, points = 0;
    Source source{};
};

// Validates one record's framing and counts (not its parts[] array). Returns a
// CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_* code; on VALID fills r.
__device__ unsigned inspect(const Column& c, uint64_t row, Record& r) {
    if (c.null_rows && c.null_rows[row]) {
        r.type = 0;
        r.source = Source{};
        r.source.dimension = default_dimension(c);
        return CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID;
    }
    const uint64_t offset = c.records[3 * row], content = c.records[3 * row + 1], number = c.records[3 * row + 2];
    if (!in_record_area(c.shp_bytes, offset, content)) return CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_BOUNDS;
    const uint8_t* h = c.shp + offset;
    const int32_t words = int32_t(be32(h + 4));
    if (uint64_t(be32(h)) != number || words < 0 || uint64_t(words) * 2 != content)
        return CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_HEADER;
    if (content < 4) return CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_TRUNCATED;
    const uint64_t b = offset + 8; // content start
    r.type = le32(c.shp + b);
    r.source = Source{};
    r.source.dimension = default_dimension(c);
    if (r.type == 0) return CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID;
    if (r.type != c.shape_type) return CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_SHAPE_TYPE;
    r.source.present = 1;
    if (c.base == 1) {
        const uint64_t need = (c.z || c.m) ? 28 : 20;
        if (content < need) return CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_TRUNCATED;
        r.points = 1;
        r.source.xy = b + 4;
        if (c.z) {
            r.source.z = b + 20;
            if (content >= 36) r.source.m = b + 28;
        } else if (c.m) r.source.m = b + 20;
    } else {
        const uint64_t head = c.base == 8 ? 40 : 44;
        if (content < head) return CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_TRUNCATED;
        const int64_t points = le32(c.shp + b + (c.base == 8 ? 36 : 40));
        const int64_t parts = c.base == 8 ? points : int64_t(le32(c.shp + b + 36));
        if (parts < 0 || points < 0 || ((parts == 0) != (points == 0))) return CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_COUNTS;
        r.parts = parts; r.points = points;
        const uint64_t n = uint64_t(points);
        const uint64_t xy = head + (c.base == 8 ? 0 : 4 * uint64_t(parts));
        uint64_t need = xy + 16 * n;
        if (c.base != 8) r.source.parts = b + 44;
        r.source.xy = b + xy;
        if (n) {
            // Z shape types require the Z range and array; M is optional and
            // present when the content holds its range and array.
            if (c.z) { r.source.z = b + need + 16; need += 16 + 8 * n; }
            if ((c.z || c.m) && content >= need + 16 + 8 * n) r.source.m = b + need + 16;
        }
        if (content < need) return CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_TRUNCATED;
    }
    if (r.points) r.source.dimension = (r.source.z ? 1u : 0u) | (r.source.m ? 2u : 0u);
    return CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID;
}

__device__ __forceinline__ void ordinates(const Column& c, const Source& s, uint64_t k, double (&v)[4]) {
    v[0] = f64(c.shp + s.xy + 16 * k);
    v[1] = f64(c.shp + s.xy + 16 * k + 8);
    v[2] = s.z ? f64(c.shp + s.z + 8 * k) : 0.0;
    // ESRI "no data" M values are any value below -1e38; they decode as NaN.
    const double m = s.m ? f64(c.shp + s.m + 8 * k) : 0.0;
    v[3] = m < -1e38 ? __longlong_as_double(0x7ff8000000000000ll) : m;
}
__device__ __forceinline__ void store(double* coordinates, uint64_t vertex, const double (&v)[4]) {
    auto* out = reinterpret_cast<double2*>(coordinates + 4 * vertex);
    out[0] = make_double2(v[0], v[1]);
    out[1] = make_double2(v[2], v[3]);
}

// Block-aggregated OR of the family, axes and present axes masks: one global
// atomic per block and mask instead of one per row. A row adds a family
// exactly when it is not NULL, so its axes are present axes then.
struct MaskReducer {
    uint32_t* shared;
    __device__ void begin() {
        if (threadIdx.x == 0) { shared[0] = 0; shared[1] = 0; shared[2] = 0; }
        __syncthreads();
    }
    __device__ void add(uint32_t family, uint32_t axes) {
        if (family) { atomicOr(shared, family); atomicOr(shared + 2, axes); }
        if (axes) atomicOr(shared + 1, axes);
    }
    __device__ void end(Evidence* evidence) {
        __syncthreads();
        if (threadIdx.x == 0) {
            if (shared[0]) atomicOr(&evidence->family_mask, shared[0]);
            if (shared[1]) atomicOr(&evidence->axes_mask, shared[1]);
            if (shared[2]) atomicOr(&evidence->present_axes_mask, shared[2]);
        }
    }
};

__global__ void points_kernel(const Column c, double* coordinates, uint8_t* states, uint8_t* dimensions,
                              uint32_t* status, Evidence* evidence) {
    __shared__ uint32_t masks[3];
    MaskReducer reducer{masks};
    reducer.begin();
    // Grid-stride with a block-uniform trip count so the block barrier in
    // end() is reached by every thread.
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < c.rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        Record r;
        unsigned code = inspect(c, row, r);
        double v[4] = {0.0, 0.0, 0.0, 0.0};
        uint8_t state = CUGEO_GEOMETRY_CUDA_NULL;
        if (code == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID && r.source.present) {
            ordinates(c, r.source, 0, v);
            state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
            reducer.add(CUGEO_GEOMETRY_CUDA_FAMILY_POINT, 1u << r.source.dimension);
        } else if (code == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID) {
            reducer.add(0, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY);  // a Null record: an XY NULL row, as for WKB
        }
        status[row] = code;
        if (code != CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID) {
            fail(evidence, status, row, code);
            v[0] = v[1] = v[2] = v[3] = 0.0;
            state = CUGEO_GEOMETRY_CUDA_NULL;
        }
        store(coordinates, row, v);
        states[row] = state;
        // NULL rows are XY, as in the WKB and WKT layouts.
        dimensions[row] = uint8_t(state == CUGEO_GEOMETRY_CUDA_NULL ? uint32_t(CUGEO_GEOMETRY_CUDA_XY) : r.source.dimension);
    }
    reducer.end(evidence);
}

// One thread per row: framing, counts, and the parts[] array. Polygon parts
// are decided later, so polygon rows contribute rings and vertices only.
__global__ void scan_kernel(const Column c, Counts* counts, Source* sources, uint32_t* status, Evidence* evidence) {
    const bool admitted = spans_admitted(c, evidence);
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < c.rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        Record r;
        unsigned code = inspect(c, row, r);
        Counts result{0, 0, 0};
        if (code == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID && r.source.present && r.parts && admitted) {
            if (c.base == 3 || c.base == 5) {
                const int64_t minimum = c.base == 3 ? 2 : 4;
                int64_t previous = 0;
                for (int64_t i = 0; i < r.parts && code == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID; ++i) {
                    const int64_t start = le32(c.shp + r.source.parts + 4 * uint64_t(i));
                    if (i == 0 ? start != 0 : (start <= previous || start >= r.points)) code = CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_PART_INDEX;
                    else if (i > 0 && start - previous < minimum) code = CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_SHORT;
                    previous = start;
                }
                if (code == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID && r.points - previous < minimum) code = CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_SHORT;
            }
            const uint64_t parts = uint64_t(r.parts), points = uint64_t(r.points);
            if (c.base == 8) result = {points, points, points};
            else if (c.base == 3) result = {parts, parts, points};
            else result = {0, parts, points};
        }
        status[row] = code;
        if (code != CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID) {
            fail(evidence, status, row, code);
            result = {0, 0, 0};
            r.source = Source{};
            r.source.dimension = default_dimension(c);
        }
        counts[row] = result;
        sources[row] = r.source;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) counts[c.rows] = {0, 0, 0};
}

__device__ __forceinline__ uint64_t vertex_row(const Counts* counts, uint64_t rows, uint64_t vertex) {
    // The largest row whose scanned vertex base does not exceed vertex. Empty
    // rows share the next row's base and precede it.
    uint64_t lo = 0, hi = rows;
    while (hi - lo > 1) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (counts[mid].vertices <= vertex) lo = mid; else hi = mid;
    }
    return lo;
}

__global__ void lines_row_kernel(const Column c, const Counts* counts, const Source* sources, uint8_t* states,
                                 uint8_t* dimensions, uint8_t* families, uint64_t* row_parts, uint64_t* part_rings,
                                 uint64_t parts, uint64_t* ring_coordinates, uint64_t rings, uint64_t vertices,
                                 Evidence* evidence) {
    __shared__ uint32_t masks[3];
    MaskReducer reducer{masks};
    reducer.begin();
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < c.rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        const Counts base = counts[row], next = counts[row + 1];
        const Source s = sources[row];
        const uint64_t n = next.parts - base.parts;
        const uint8_t family = c.base == 8 ? 4 : (c.base == 3 ? (n > 1 ? 5 : 2) : 3);
        row_parts[row] = base.parts;
        if (!s.present) {
            // A NULL row is XY and adds XY but no family to the masks;
            // null_families_kernel writes its family.
            states[row] = CUGEO_GEOMETRY_CUDA_NULL; dimensions[row] = CUGEO_GEOMETRY_CUDA_XY;
            reducer.add(0, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY);
            continue;
        }
        dimensions[row] = uint8_t(s.dimension);
        families[row] = family;
        reducer.add(1u << (family - 1), 1u << s.dimension);
        states[row] = cugeo_geometry_cuda::geometry::occupancy_state(next.vertices - base.vertices);
        for (uint64_t k = 0; k < n; ++k) {
            part_rings[base.parts + k] = base.rings + k;
            ring_coordinates[base.rings + k] =
                base.vertices + (c.base == 8 ? k : uint64_t(le32(c.shp + s.parts + 4 * k)));
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        row_parts[c.rows] = parts; part_rings[parts] = rings; ring_coordinates[rings] = vertices;
    }
    reducer.end(evidence);
}

// After the row pass, which reduces the present rows' families on the
// device: each NULL row takes cugeo_geometry_cuda::geometry::null_family of them and
// default_family.
__global__ void null_families_kernel(const Column c, const Source* sources, uint8_t* families,
                                     const Evidence* evidence, uint8_t default_family) {
    const uint8_t family = cugeo_geometry_cuda::geometry::null_family(evidence->family_mask, default_family);
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < c.rows;
         row += uint64_t(blockDim.x) * gridDim.x)
        if (!sources[row].present) families[row] = family;
}

__global__ void lines_vertex_kernel(const Column c, const Counts* counts, const Source* sources, uint64_t vertices,
                                    double* coordinates, uint32_t* status, Evidence* evidence) {
    for (uint64_t vertex = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; vertex < vertices;
         vertex += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t row = vertex_row(counts, c.rows, vertex);
        double v[4];
        ordinates(c, sources[row], vertex - counts[row].vertices, v);
        if (!isfinite(v[0]) || !isfinite(v[1])) fail(evidence, status, row, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_NONFINITE);
        store(coordinates, vertex, v);
    }
}

// ---- Polygons ------------------------------------------------------------

struct PolygonScratch {
    uint64_t ring_row, ring_begin, ring_length, area, bounds, order_keys, order_keys_out, ordered, work, keys, keys_out,
        values, values_out, scan, temp;
    uint64_t temp_bytes, bytes;
};
inline uint64_t align256(uint64_t n) { return (n + 255) & ~uint64_t(255); }
struct CountsSum {
    __host__ __device__ Counts operator()(const Counts& a, const Counts& b) const {
        return {a.parts + b.parts, a.rings + b.rings, a.vertices + b.vertices};
    }
};
inline int key_bits(uint64_t rings) {
    // Keys are parent * 2 + hole, below 2 * rings.
    int bits = 1;
    while (bits < 64 && (uint64_t(1) << bits) < 2 * rings) ++bits;
    return bits;
}
// Segment r of the per-record exterior ordering is [counts[r].rings, counts[r + 1].rings).
struct RingsOf {
    __host__ __device__ uint64_t operator()(const Counts& value) const { return value.rings; }
};
using RingOffsets = cuda::transform_iterator<RingsOf, const Counts*>;
cudaError_t polygon_scratch(uint64_t rows, uint64_t rings, PolygonScratch& s, cudaStream_t stream) {
    size_t sort_bytes = 0, scan_bytes = 0, order_bytes = 0;
    const RingOffsets offsets(static_cast<const Counts*>(nullptr), RingsOf{});
    auto status_order = cub::DeviceSegmentedSort::StableSortPairs(
        nullptr, order_bytes, static_cast<const double*>(nullptr), static_cast<double*>(nullptr),
        static_cast<const uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr), int64_t(rings), int64_t(rows), offsets,
        offsets + 1, stream);
    if (status_order) return status_order;
    auto status = cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, static_cast<const uint64_t*>(nullptr),
                                                  static_cast<uint64_t*>(nullptr), static_cast<const uint64_t*>(nullptr),
                                                  static_cast<uint64_t*>(nullptr), int64_t(rings), 0, key_bits(rings), stream);
    if (status) return status;
    status = cub::DeviceScan::ExclusiveScan(nullptr, scan_bytes, static_cast<Counts*>(nullptr), static_cast<Counts*>(nullptr),
                                            CountsSum{}, Counts{0, 0, 0}, int64_t(rings + 1), stream);
    if (status) return status;
    uint64_t at = 0;
    auto slot = [&](uint64_t bytes) { const uint64_t offset = at; at = align256(at + bytes); return offset; };
    s.ring_row = slot(8 * rings); s.ring_begin = slot(8 * rings); s.ring_length = slot(8 * rings);
    s.area = slot(8 * rings); s.bounds = slot(32 * rings);
    s.order_keys = slot(8 * rings); s.order_keys_out = slot(8 * rings); s.ordered = slot(8 * rings); s.work = slot(8 * rings);
    s.keys = slot(8 * rings); s.keys_out = slot(8 * rings); s.values = slot(8 * rings); s.values_out = slot(8 * rings);
    s.scan = slot(sizeof(Counts) * (rings + 1));
    s.temp_bytes = sort_bytes > scan_bytes ? sort_bytes : scan_bytes;
    if (order_bytes > s.temp_bytes) s.temp_bytes = order_bytes;
    s.temp = slot(s.temp_bytes);
    s.bytes = at;
    return cudaSuccess;
}

// One thread per row: the ring table (row, first local vertex, length).
__global__ void ring_table_kernel(const Column c, const Counts* counts, const Source* sources, uint64_t* ring_row,
                                  uint64_t* ring_begin, uint64_t* ring_length) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < c.rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        const Counts base = counts[row], next = counts[row + 1];
        const uint64_t n = next.rings - base.rings, points = next.vertices - base.vertices;
        const Source s = sources[row];
        for (uint64_t j = 0; j < n; ++j) {
            const uint64_t start = uint64_t(le32(c.shp + s.parts + 4 * j));
            const uint64_t end = j + 1 < n ? uint64_t(le32(c.shp + s.parts + 4 * (j + 1))) : points;
            ring_row[base.rings + j] = row;
            ring_begin[base.rings + j] = start;
            ring_length[base.rings + j] = end - start;
        }
    }
}

__device__ __forceinline__ double warp_sum(double v) {
    for (unsigned o = kWarp / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ double warp_min(double v) {
    for (unsigned o = kWarp / 2; o; o >>= 1) v = fmin(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ double warp_max(double v) {
    for (unsigned o = kWarp / 2; o; o >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ void xy(const Column& c, const Source& s, uint64_t k, double& x, double& y) {
    x = f64(c.shp + s.xy + 16 * k);
    y = f64(c.shp + s.xy + 16 * k + 8);
}

// One warp per ring: shoelace area (relative to the first vertex), bounds,
// finiteness and closure. Warp-uniform control flow throughout.
__global__ void ring_metrics_kernel(const Column c, const Source* sources, uint64_t rings, const uint64_t* ring_row,
                                    const uint64_t* ring_begin, const uint64_t* ring_length, double* area,
                                    double* bounds, uint32_t* status, Evidence* evidence) {
    const unsigned lane = threadIdx.x % kWarp;
    const uint64_t warps = uint64_t(gridDim.x) * (blockDim.x / kWarp);
    for (uint64_t ring = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / kWarp; ring < rings; ring += warps) {
        const uint64_t row = ring_row[ring], begin = ring_begin[ring], length = ring_length[ring];
        const Source s = sources[row];
        double x0, y0;
        xy(c, s, begin, x0, y0);
        double sum = 0.0, xmin = INFINITY, ymin = INFINITY, xmax = -INFINITY, ymax = -INFINITY;
        bool bad = false;
        for (uint64_t i = lane; i < length; i += kWarp) {
            double x, y;
            xy(c, s, begin + i, x, y);
            bad |= !isfinite(x) || !isfinite(y);
            xmin = fmin(xmin, x); xmax = fmax(xmax, x); ymin = fmin(ymin, y); ymax = fmax(ymax, y);
            if (i + 1 < length) {
                double x1, y1;
                xy(c, s, begin + i + 1, x1, y1);
                sum += (x - x0) * (y1 - y0) - (x1 - x0) * (y - y0);
            }
        }
        sum = warp_sum(sum);
        xmin = warp_min(xmin); ymin = warp_min(ymin); xmax = warp_max(xmax); ymax = warp_max(ymax);
        bad = __any_sync(0xffffffffu, bad);
        if (lane == 0) {
            double xl, yl;
            xy(c, s, begin + length - 1, xl, yl);
            if (bad) fail(evidence, status, row, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_NONFINITE);
            else if (x0 != xl || y0 != yl) fail(evidence, status, row, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_UNCLOSED_RING);
            area[ring] = 0.5 * sum;
            bounds[4 * ring + 0] = xmin; bounds[4 * ring + 1] = ymin;
            bounds[4 * ring + 2] = xmax; bounds[4 * ring + 3] = ymax;
        }
    }
}

// Warp-cooperative point-in-ring: 1 inside, 0 outside, 2 on the boundary.
// Crossings of a +x ray with half-open edge spans; the ray test and the
// boundary test share one orientation value per edge.
__device__ int point_in_ring(const Column& c, const Source& s, uint64_t begin, uint64_t length, double px, double py,
                             unsigned lane) {
    bool boundary = false, odd = false;
    for (uint64_t i = lane; i + 1 < length; i += kWarp) {
        double ax, ay, bx, by;
        xy(c, s, begin + i, ax, ay);
        xy(c, s, begin + i + 1, bx, by);
        const double cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
        if (cross == 0.0 && px >= fmin(ax, bx) && px <= fmax(ax, bx) && py >= fmin(ay, by) && py <= fmax(ay, by))
            boundary = true;
        if ((ay > py) != (by > py) && ((by > ay) ? cross > 0.0 : cross < 0.0)) odd = !odd;
    }
    if (__any_sync(0xffffffffu, boundary)) return 2;
    return __popc(__ballot_sync(0xffffffffu, odd)) & 1;
}

// One thread per ring: the ordering key. Exteriors (clockwise, area <= 0)
// sort by |area| ascending, holes after every exterior of their record.
__global__ void order_keys_kernel(uint64_t rings, const double* area, double* keys, uint64_t* values) {
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < rings; r += uint64_t(blockDim.x) * gridDim.x) {
        const double a = area[r];
        keys[r] = a <= 0.0 ? (a < 0.0 ? -a : 0.0) : INFINITY;
        values[r] = r;
    }
}

// Whether the hole (bounds hb) lies in exterior e: the first hole vertex
// strictly inside or outside decides; a hole lying entirely on the exterior
// boundary is contained. Adds the edges tested to spent.
__device__ int hole_in_exterior(const Column& c, const Source& s, uint64_t hole_begin, uint64_t hole_length,
                                uint64_t exterior_begin, uint64_t exterior_length, unsigned lane, uint64_t& spent,
                                uint64_t hole_limit) {
    for (uint64_t t = 0; t + 1 < hole_length; ++t) {
        double px, py;
        xy(c, s, hole_begin + t, px, py);
        const int where = point_in_ring(c, s, exterior_begin, exterior_length, px, py, lane);
        spent += exterior_length - 1;
        if (where != 2) return where;
        if (spent > hole_limit) return 0;
    }
    return 1;
}

// One warp per ring. Exteriors key themselves; a hole keys the smallest-area
// exterior of its record containing it, or itself (promoted to an exterior)
// when none does. key = parent * 2 + hole.
//
// ordered lists each record's rings with its exteriors first by ascending
// |area| (source order among ties), so the lanes test 32 candidate bounding
// boxes at a time and the first candidate whose ring contains the hole is
// the smallest container: the search ends there.
//
// Work is bounded: edges tested (plus one per candidate box) count against
// hole_limit for one hole and, through work[first ring of the record],
// against record_limit for the record. A hole over its own bound fails the
// row here; polygon_row_kernel fails a record whose total exceeds its bound.
// Holes stop searching once either bound is exceeded, so a record fails
// exactly when some hole's complete search or the record's complete total
// would exceed its bound.
__global__ void assign_kernel(const Column c, const Counts* counts, const Source* sources, uint64_t rings,
                              const uint64_t* ring_row, const uint64_t* ring_begin, const uint64_t* ring_length,
                              const double* area, const double* bounds, const uint64_t* ordered,
                              unsigned long long* work, uint64_t record_limit, uint64_t hole_limit, uint64_t* keys,
                              uint64_t* values, uint32_t* status, Evidence* evidence) {
    const unsigned lane = threadIdx.x % kWarp;
    const uint64_t warps = uint64_t(gridDim.x) * (blockDim.x / kWarp);
    for (uint64_t ring = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / kWarp; ring < rings; ring += warps) {
        uint64_t key = 2 * ring;
        if (area[ring] > 0.0) {
            const uint64_t row = ring_row[ring];
            const Source s = sources[row];
            const uint64_t first = counts[row].rings, last = counts[row + 1].rings;
            const double* hb = bounds + 4 * ring;
            const uint64_t hole_begin = ring_begin[ring], hole_length = ring_length[ring];
            uint64_t best = ring, spent = 0, published = 0;
            bool over = false;
            // Publishes this hole's unreported work; true once the record is over its bound.
            auto publish = [&]() {
                unsigned long long total = 0;
                if (lane == 0) total = atomicAdd(work + first, (unsigned long long)(spent - published)) + (spent - published);
                published = spent;
                total = __shfl_sync(0xffffffffu, total, 0);
                return total > record_limit;
            };
            for (uint64_t base = first; base < last && best == ring && !over; base += kWarp) {
                const uint64_t index = base + lane;
                const uint64_t e = index < last ? ordered[index] : 0;
                const bool exterior = index < last && area[e] <= 0.0;
                bool candidate = false;
                if (exterior) {
                    const double* eb = bounds + 4 * e;
                    candidate = eb[0] <= hb[0] && eb[1] <= hb[1] && eb[2] >= hb[2] && eb[3] >= hb[3];
                }
                // Exteriors precede holes, so a chunk holding a non-exterior is the last.
                const bool more = __all_sync(0xffffffffu, exterior);
                unsigned ballot = __ballot_sync(0xffffffffu, candidate);
                spent += last - base < kWarp ? last - base : kWarp;
                while (ballot && best == ring && !over) {
                    const unsigned l = __ffs(ballot) - 1;
                    ballot &= ballot - 1;
                    const uint64_t candidate_ring = __shfl_sync(0xffffffffu, e, l);
                    const int inside = hole_in_exterior(c, s, hole_begin, hole_length, ring_begin[candidate_ring],
                                                        ring_length[candidate_ring], lane, spent, hole_limit);
                    if (spent > hole_limit) over = true;
                    else if (inside) best = candidate_ring;
                    if (publish()) over = true;
                }
                if (!over && publish()) over = true;
                if (!more) break;
            }
            if (spent > hole_limit && lane == 0) fail(evidence, status, row, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RING_WORK);
            key = best == ring ? 2 * ring : 2 * best + 1;
        }
        if (lane == 0) { keys[ring] = key; values[ring] = ring; }
    }
}

// One thread per sorted ring: {is exterior, length} for the part/vertex scan.
__global__ void sorted_counts_kernel(uint64_t rings, const uint64_t* keys_out, const uint64_t* values_out,
                                     const uint64_t* ring_length, Counts* scan) {
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < rings; r += uint64_t(blockDim.x) * gridDim.x)
        scan[r] = {(keys_out[r] & 1) ? 0u : 1u, 0, ring_length[values_out[r]]};
    if (blockIdx.x == 0 && threadIdx.x == 0) scan[rings] = {0, 0, 0};
}

__global__ void sorted_rings_kernel(uint64_t rings, uint64_t vertices, const uint64_t* keys_out, const Counts* scan,
                                    uint64_t* part_rings, uint64_t* ring_coordinates, Evidence* evidence) {
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < rings; r += uint64_t(blockDim.x) * gridDim.x) {
        ring_coordinates[r] = scan[r].vertices;
        if (!(keys_out[r] & 1)) part_rings[scan[r].parts] = r;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint64_t parts = scan[rings].parts;
        part_rings[parts] = rings;
        ring_coordinates[rings] = vertices;
        evidence->parts = parts;
    }
}

__global__ void polygon_row_kernel(const Column c, const Counts* counts, const Source* sources, const Counts* scan,
                                   uint8_t* states, uint8_t* dimensions, uint8_t* families, uint64_t* row_parts,
                                   uint64_t rings, const unsigned long long* work, uint64_t record_limit,
                                   uint32_t* status, Evidence* evidence) {
    __shared__ uint32_t masks[3];
    MaskReducer reducer{masks};
    reducer.begin();
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < c.rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t first = scan[counts[row].rings].parts, last = scan[counts[row + 1].rings].parts;
        const Source s = sources[row];
        if (counts[row + 1].rings > counts[row].rings && work[counts[row].rings] > record_limit)
            fail(evidence, status, row, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RING_WORK);
        const uint8_t family = last - first > 1 ? 6 : 3;
        row_parts[row] = first;
        if (!s.present) {
            // A NULL row is XY and adds XY but no family to the masks;
            // null_families_kernel writes its family.
            states[row] = CUGEO_GEOMETRY_CUDA_NULL; dimensions[row] = CUGEO_GEOMETRY_CUDA_XY;
            reducer.add(0, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY);
            continue;
        }
        dimensions[row] = uint8_t(s.dimension);
        families[row] = family;
        reducer.add(1u << (family - 1), 1u << s.dimension);
        states[row] = cugeo_geometry_cuda::geometry::occupancy_state(scan[counts[row + 1].rings].vertices -
                                                       scan[counts[row].rings].vertices);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) row_parts[c.rows] = scan[rings].parts;
    reducer.end(evidence);
}

__global__ void polygon_vertex_kernel(const Column c, const Source* sources, uint64_t rings, uint64_t vertices,
                                      const uint64_t* ring_coordinates, const uint64_t* values_out,
                                      const uint64_t* ring_row, const uint64_t* ring_begin, double* coordinates) {
    for (uint64_t vertex = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; vertex < vertices;
         vertex += uint64_t(blockDim.x) * gridDim.x) {
        uint64_t lo = 0, hi = rings;
        while (hi - lo > 1) {
            const uint64_t mid = lo + (hi - lo) / 2;
            if (ring_coordinates[mid] <= vertex) lo = mid; else hi = mid;
        }
        const uint64_t source = values_out[lo];
        double v[4];
        ordinates(c, sources[ring_row[source]], ring_begin[source] + (vertex - ring_coordinates[lo]), v);
        store(coordinates, vertex, v);
    }
}

// Per-block sums saturate at the record area plus one. The grid has at most
// 65535 blocks and shp_bytes is below 2^48, so the global sum of block sums
// cannot overflow.
struct SaturatingSum {
    uint64_t cap;
    __device__ uint64_t operator()(uint64_t a, uint64_t b) const { return a + b < cap ? a + b : cap; }
};

__global__ void select_records_kernel(const uint64_t* entries, uint64_t entry_count, const uint64_t* selection,
                                      uint64_t rows, uint64_t shp_bytes, uint64_t* records, Evidence* evidence) {
    using Reduce = cub::BlockReduce<uint64_t, kBlock>;
    __shared__ typename Reduce::TempStorage reduce;
    const SaturatingSum sum{shp_bytes - 99};
    uint64_t spans = 0;
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t record = selection ? selection[row] : row;
        const bool valid = record < entry_count && (!selection || row == 0 || selection[row - 1] < record);
        const uint64_t offset = valid ? entries[2 * record] : 0, content = valid ? entries[2 * record + 1] : 0;
        records[3 * row] = offset;
        records[3 * row + 1] = content;
        records[3 * row + 2] = valid ? record + 1 : 0;
        if (!valid) atomicOr(&evidence->selection, 1u);
        else if (in_record_area(shp_bytes, offset, content)) spans = sum(spans, 8 + content);
    }
    spans = Reduce(reduce).Reduce(spans, sum);
    if (threadIdx.x == 0 && spans)
        atomicAdd(reinterpret_cast<unsigned long long*>(&evidence->spans), (unsigned long long)spans);
}

__global__ void malformed_rows_kernel(const uint32_t* status, uint64_t rows, uint8_t* null_rows) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(blockDim.x) * gridDim.x)
        null_rows[row] = status[row] != CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID && status[row] < CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RING_WORK;
}

__global__ void export_status_kernel(const uint32_t* status, uint64_t rows, uint8_t* out) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(blockDim.x) * gridDim.x)
        out[row] = uint8_t(status[row]);
}

static_assert(CUGEO_GEOMETRY_CUDA_CPP_SHP_SCAN_COUNT_LIMIT == uint64_t{INT_MAX} * 32, "struct-scan tile floor");
} // namespace

extern "C" int cugeo_geometry_cuda_cpp_shp_select_records(const uint64_t* entries, uint64_t entry_count, const uint64_t* selection,
                                            uint64_t rows, uint64_t shp_bytes, uint64_t* records,
                                            cugeo_geometry_cuda_cpp_shp_evidence* evidence, void* stream, uint64_t* launches) {
    if (shp_bytes < 100 || shp_bytes >= (uint64_t{1} << 48)) return cudaErrorInvalidValue;
    if (!rows) return cudaSuccess;
    select_records_kernel<<<blocks(rows), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        entries, entry_count, selection, rows, shp_bytes, records, evidence);
    if (launches) ++*launches;
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_shp_points(const cugeo_geometry_cuda_cpp_shp_column* column, double* coordinates, uint8_t* states,
                                    uint8_t* dimensions, uint32_t* status, cugeo_geometry_cuda_cpp_shp_evidence* evidence,
                                    void* stream, uint64_t* launches) {
    if (!column || (column->base != 1 && column->base != 0)) return cudaErrorInvalidValue;
    if (!column->rows) return cudaSuccess;
    points_kernel<<<blocks(column->rows), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        *column, coordinates, states, dimensions, status, evidence);
    if (launches) ++*launches;
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_shp_scan_rows(const cugeo_geometry_cuda_cpp_shp_column* column, cugeo_geometry_cuda_cpp_shp_counts* counts,
                                       cugeo_geometry_cuda_cpp_shp_source* sources, uint32_t* status,
                                       cugeo_geometry_cuda_cpp_shp_evidence* evidence, void* stream, uint64_t* launches) {
    if (!column || column->base == 1 || !counts) return cudaErrorInvalidValue;
    scan_kernel<<<blocks(column->rows), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        *column, counts, sources, status, evidence);
    if (launches) ++*launches;
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_shp_scan_scratch(uint64_t count, uint64_t* bytes, void* stream) {
    if (!bytes || count > CUGEO_GEOMETRY_CUDA_CPP_SHP_SCAN_COUNT_LIMIT) return cudaErrorInvalidValue;
    size_t value = 0;
    const auto status = cub::DeviceScan::ExclusiveScan(nullptr, value, static_cast<Counts*>(nullptr),
                                                       static_cast<Counts*>(nullptr), CountsSum{}, Counts{0, 0, 0},
                                                       int64_t(count), static_cast<cudaStream_t>(stream));
    *bytes = value;
    return status;
}

extern "C" int cugeo_geometry_cuda_cpp_shp_exclusive_scan(cugeo_geometry_cuda_cpp_shp_counts* values, uint64_t count, void* scratch,
                                            uint64_t scratch_bytes, void* stream, uint64_t* primitive_calls) {
    if (count > CUGEO_GEOMETRY_CUDA_CPP_SHP_SCAN_COUNT_LIMIT) return cudaErrorInvalidValue;
    size_t bytes = scratch_bytes;
    const auto status = cub::DeviceScan::ExclusiveScan(scratch, bytes, values, values, CountsSum{}, Counts{0, 0, 0},
                                                       int64_t(count), static_cast<cudaStream_t>(stream));
    if (status == cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}

extern "C" int cugeo_geometry_cuda_cpp_shp_emit_lines(const cugeo_geometry_cuda_cpp_shp_column* column, const cugeo_geometry_cuda_cpp_shp_counts* counts,
                                        const cugeo_geometry_cuda_cpp_shp_source* sources, double* coordinates, uint8_t* states,
                                        uint8_t* dimensions, uint8_t* families, uint64_t* row_parts,
                                        uint64_t* part_rings, uint64_t parts, uint64_t* ring_coordinates,
                                        uint64_t rings, uint64_t vertices, uint32_t* status,
                                        cugeo_geometry_cuda_cpp_shp_evidence* evidence, void* stream, uint64_t* launches) {
    if (!column || (column->base != 3 && column->base != 8 && column->base != 0)) return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* src = sources;
    lines_row_kernel<<<blocks(column->rows), kBlock, 0, s>>>(*column, counts, src, states, dimensions, families,
                                                             row_parts, part_rings, parts, ring_coordinates, rings,
                                                             vertices, evidence);
    if (launches) ++*launches;
    if (const auto launch = cudaGetLastError()) return launch;
    null_families_kernel<<<blocks(column->rows), kBlock, 0, s>>>(
        *column, src, families, evidence, uint8_t(cugeo_geometry_cuda_cpp_shp_default_family(column->base)));
    if (launches) ++*launches;
    if (const auto launch = cudaGetLastError()) return launch;
    if (vertices) {
        lines_vertex_kernel<<<blocks(vertices), kBlock, 0, s>>>(*column, counts, src, vertices, coordinates, status,
                                                                evidence);
        if (launches) ++*launches;
    }
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_shp_polygon_scratch(uint64_t rows, uint64_t rings, uint64_t* bytes, void* stream) {
    if (!bytes || rings + 1 > CUGEO_GEOMETRY_CUDA_CPP_SHP_SCAN_COUNT_LIMIT) return cudaErrorInvalidValue;
    PolygonScratch layout{};
    const auto status = polygon_scratch(rows, rings, layout, static_cast<cudaStream_t>(stream));
    *bytes = layout.bytes;
    return status;
}

extern "C" int cugeo_geometry_cuda_cpp_shp_emit_polygons(const cugeo_geometry_cuda_cpp_shp_column* column, const cugeo_geometry_cuda_cpp_shp_counts* counts,
                                           const cugeo_geometry_cuda_cpp_shp_source* sources, double* coordinates, uint8_t* states,
                                           uint8_t* dimensions, uint8_t* families, uint64_t* row_parts,
                                           uint64_t* part_rings, uint64_t* ring_coordinates, uint64_t rings,
                                           uint64_t vertices, void* scratch, uint64_t scratch_bytes,
                                           uint64_t record_work_limit, uint64_t hole_work_limit, uint32_t* status,
                                           cugeo_geometry_cuda_cpp_shp_evidence* evidence, void* stream, uint64_t* launches,
                                           uint64_t* primitive_calls) {
    if (!column || column->base != 5 || rings + 1 > CUGEO_GEOMETRY_CUDA_CPP_SHP_SCAN_COUNT_LIMIT) return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    PolygonScratch layout{};
    if (const auto query = polygon_scratch(column->rows, rings, layout, s)) return query;
    if (layout.bytes > scratch_bytes) return cudaErrorInvalidValue;
    auto* base = static_cast<uint8_t*>(scratch);
    auto* ring_row = reinterpret_cast<uint64_t*>(base + layout.ring_row);
    auto* ring_begin = reinterpret_cast<uint64_t*>(base + layout.ring_begin);
    auto* ring_length = reinterpret_cast<uint64_t*>(base + layout.ring_length);
    auto* area = reinterpret_cast<double*>(base + layout.area);
    auto* bounds = reinterpret_cast<double*>(base + layout.bounds);
    auto* order_keys = reinterpret_cast<double*>(base + layout.order_keys);
    auto* order_keys_out = reinterpret_cast<double*>(base + layout.order_keys_out);
    auto* ordered = reinterpret_cast<uint64_t*>(base + layout.ordered);
    auto* work = reinterpret_cast<unsigned long long*>(base + layout.work);
    auto* keys = reinterpret_cast<uint64_t*>(base + layout.keys);
    auto* keys_out = reinterpret_cast<uint64_t*>(base + layout.keys_out);
    auto* values = reinterpret_cast<uint64_t*>(base + layout.values);
    auto* values_out = reinterpret_cast<uint64_t*>(base + layout.values_out);
    auto* scan = reinterpret_cast<Counts*>(base + layout.scan);
    const auto* src = sources;
    auto launched = [&]() { if (launches) ++*launches; return cudaGetLastError(); };
    const unsigned ring_warps = blocks(rings * kWarp);
    if (rings) {
        ring_table_kernel<<<blocks(column->rows), kBlock, 0, s>>>(*column, counts, src, ring_row, ring_begin, ring_length);
        if (const auto e = launched()) return e;
        ring_metrics_kernel<<<ring_warps, kBlock, 0, s>>>(*column, src, rings, ring_row, ring_begin, ring_length, area,
                                                          bounds, status, evidence);
        if (const auto e = launched()) return e;
        // Each record's exteriors by ascending |area|, then its holes.
        order_keys_kernel<<<blocks(rings), kBlock, 0, s>>>(rings, area, order_keys, values);
        if (const auto e = launched()) return e;
        size_t temp = layout.temp_bytes;
        const RingOffsets offsets(counts, RingsOf{});
        if (const auto e = cub::DeviceSegmentedSort::StableSortPairs(base + layout.temp, temp, order_keys, order_keys_out,
                                                                     values, ordered, int64_t(rings),
                                                                     int64_t(column->rows), offsets, offsets + 1, s))
            return e;
        if (primitive_calls) ++*primitive_calls;
        if (const auto e = cudaMemsetAsync(work, 0, 8 * rings, s)) return e;
        assign_kernel<<<ring_warps, kBlock, 0, s>>>(*column, counts, src, rings, ring_row, ring_begin, ring_length, area,
                                                    bounds, ordered, work, record_work_limit, hole_work_limit, keys,
                                                    values, status, evidence);
        if (const auto e = launched()) return e;
        temp = layout.temp_bytes;
        // Stable: holes of one exterior keep their source order.
        if (const auto e = cub::DeviceRadixSort::SortPairs(base + layout.temp, temp, keys, keys_out, values, values_out,
                                                           int64_t(rings), 0, key_bits(rings), s))
            return e;
        if (primitive_calls) ++*primitive_calls;
    }
    sorted_counts_kernel<<<blocks(rings), kBlock, 0, s>>>(rings, keys_out, values_out, ring_length, scan);
    if (const auto e = launched()) return e;
    size_t temp = layout.temp_bytes;
    if (const auto e = cub::DeviceScan::ExclusiveScan(base + layout.temp, temp, scan, scan, CountsSum{}, Counts{0, 0, 0},
                                                      int64_t(rings + 1), s))
        return e;
    if (primitive_calls) ++*primitive_calls;
    sorted_rings_kernel<<<blocks(rings), kBlock, 0, s>>>(rings, vertices, keys_out, scan, part_rings, ring_coordinates,
                                                         evidence);
    if (const auto e = launched()) return e;
    polygon_row_kernel<<<blocks(column->rows), kBlock, 0, s>>>(*column, counts, src, scan, states, dimensions, families,
                                                               row_parts, rings, work, record_work_limit, status,
                                                               evidence);
    if (const auto e = launched()) return e;
    null_families_kernel<<<blocks(column->rows), kBlock, 0, s>>>(
        *column, src, families, evidence, uint8_t(cugeo_geometry_cuda_cpp_shp_default_family(column->base)));
    if (const auto e = launched()) return e;
    if (vertices) {
        polygon_vertex_kernel<<<blocks(vertices), kBlock, 0, s>>>(*column, src, rings, vertices, ring_coordinates,
                                                                  values_out, ring_row, ring_begin, coordinates);
        if (const auto e = launched()) return e;
    }
    return cudaSuccess;
}

extern "C" int cugeo_geometry_cuda_cpp_shp_export_status(const uint32_t* status, uint64_t rows, uint8_t* out, void* stream,
                                           uint64_t* launches) {
    if (!rows) return cudaSuccess;
    export_status_kernel<<<blocks(rows), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(status, rows, out);
    if (launches) ++*launches;
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_shp_malformed_rows(const uint32_t* status, uint64_t rows, uint8_t* null_rows, void* stream,
                                            uint64_t* launches) {
    if (!rows) return cudaSuccess;
    malformed_rows_kernel<<<blocks(rows), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(status, rows, null_rows);
    if (launches) ++*launches;
    return cudaGetLastError();
}

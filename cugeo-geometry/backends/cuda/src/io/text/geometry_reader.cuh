// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// The plan-then-emit text geometry reader shared by the WKT and GeoJSON
// readers (see text_reader.h for the design and layout). A format supplies a
// Grammar with two device functions:
//
//   template <bool Validate>
//   static Header header(const uint8_t* s, uint64_t begin, uint64_t end, int32_t srid, bool explicit_srid);
//     Parses the row prefix: family, declared dimension (-1 if none), EMPTY,
//     an SRID/CRS mismatch (recorded only; planning decides it after the
//     row's structure), and the byte position of the coordinate body. A
//     status of ROW_NULL marks a row that is NULL by its text (GeoJSON null).
//     Validate is true during planning; emission and the exact pass re-read
//     rows planning already admitted.
//
//   template <bool Validate, class Visitor>
//   static uint8_t walk(const uint8_t* s, uint64_t body, uint64_t end, uint8_t family, int& dims, Visitor& v);
//     Walks the coordinate body, emitting part/ring/vertex events in the
//     normalized layout; with Validate it also has the visitor check each
//     ordinate token and decide ring closure. Returns 0 or a row status.
//
// Kernels are templates (CUDA 13 gives template kernel stubs internal
// linkage), so each reader translation unit instantiates its own.
#include "decimal.cuh"
#include "scan.cuh"
#include "../text_reader.h"
#include "../../device/warp_aggregate.cuh"
#include "../../geometry/region_layout.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cuda_runtime.h>
#include <atomic>
#include <climits>

namespace cugeo_geometry_cuda::text::reader {
namespace cg = cooperative_groups;

enum Family : uint8_t {
    POINT = 1, LINESTRING = 2, POLYGON = 3, MULTIPOINT = 4, MULTILINESTRING = 5, MULTIPOLYGON = 6, COLLECTION = 7
};
// Shared row status codes (the CUGEO_GEOMETRY_CUDA_WKT_ROW_* numbering).
enum RowStatus : uint8_t {
    ROW_NULL = 0, ROW_VALID = 1, ROW_EMPTY = 2, ROW_MALFORMED = 16, ROW_INVALID_NUMBER = 17, ROW_DIMENSION = 18,
    ROW_CARDINALITY = 19, ROW_UNCLOSED_RING = 20, ROW_NONFINITE = 21, ROW_SRID_MISMATCH = 22,
    ROW_GEOMETRY_COLLECTION = 23, ROW_BAD_OFFSETS = CUGEO_GEOMETRY_CUDA_CPP_TEXT_ROW_BAD_OFFSETS,
    ROW_UNSUPPORTED_FAMILY = 26
};
static_assert(unsigned(ROW_MALFORMED) == unsigned(CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED) &&
                  unsigned(ROW_UNSUPPORTED_FAMILY) == unsigned(CUGEO_GEOMETRY_CUDA_WKT_ROW_UNSUPPORTED_FAMILY) &&
                  unsigned(ROW_GEOMETRY_COLLECTION) == unsigned(CUGEO_GEOMETRY_CUDA_WKT_ROW_GEOMETRY_COLLECTION) &&
                  unsigned(ROW_BAD_OFFSETS) == unsigned(CUGEO_GEOMETRY_CUDA_WKT_ROW_BAD_OFFSETS) &&
                  unsigned(ROW_SRID_MISMATCH) == unsigned(CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH),
              "shared row status numbering");
// A coordinate slot holds an ordinate token's byte position between the
// structural and conversion passes; unused slots hold this sentinel.
constexpr uint64_t no_token = UINT64_MAX;

struct Header {
    uint8_t status, family;
    int dims;            // -1 until declared or implied by the first coordinate
    bool empty;
    bool srid_mismatch;  // the row's own SRID/CRS differs from the column's (Validate only)
    uint64_t body;
};

__device__ __forceinline__ void fail(uint64_t* slot, uint64_t row, unsigned code) {
    atomicMax(reinterpret_cast<unsigned long long*>(slot), static_cast<unsigned long long>(~((row << 8) | code)));
}
__device__ __forceinline__ bool bit_valid(const uint8_t* bitmap, uint64_t bit) {
    return !bitmap || ((bitmap[bit >> 3] >> (bit & 7)) & 1u);
}
// One atomic per new bit rather than one per row. (cuda::atomic_ref's
// CUDA 13.1 local-address workaround would give this kernel a stack frame.)
__device__ __forceinline__ void or_mask(uint32_t* mask, uint32_t bits) {
    if ((*static_cast<volatile uint32_t*>(mask) & bits) != bits) atomicOr(mask, bits);
}
__device__ __forceinline__ unsigned ordinate_count(int dims) { return dims == CUGEO_GEOMETRY_CUDA_XY ? 2u : dims == CUGEO_GEOMETRY_CUDA_XYZM ? 4u : 3u; }
__device__ __forceinline__ uint32_t pack_info(uint8_t status, uint8_t family, int dims) {
    return uint32_t(status) | (uint32_t(family) << 8) | (uint32_t(dims & 3) << 16);
}

// Row addressing (text_reader.h, row_width).
template <class Offset>
struct OffsetRows {
    const Offset* offsets;
    const uint8_t* validity;
    uint64_t bit_offset;
    __device__ bool present(uint64_t row) const { return bit_valid(validity, bit_offset + row); }
    __device__ bool bounded(uint64_t row, uint64_t chars_bytes) const {
        const int64_t b = int64_t(offsets[row]), e = int64_t(offsets[row + 1]);
        return b >= 0 && e >= b && uint64_t(e) <= chars_bytes;
    }
    __device__ uint64_t begin(uint64_t row) const { return uint64_t(offsets[row]); }
    __device__ uint64_t end(uint64_t row) const { return uint64_t(offsets[row + 1]); }
};
struct SpanRows {
    const uint64_t* spans;
    __device__ bool present(uint64_t) const { return true; }
    __device__ bool bounded(uint64_t row, uint64_t chars_bytes) const {
        return spans[2 * row] <= spans[2 * row + 1] && spans[2 * row + 1] <= chars_bytes;
    }
    __device__ uint64_t begin(uint64_t row) const { return spans[2 * row]; }
    __device__ uint64_t end(uint64_t row) const { return spans[2 * row + 1]; }
};

// Ordinate token positions of one coordinate, as scalars (a dynamically
// indexed array would live in local memory).
struct Tokens {
    uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    __device__ __forceinline__ void set(unsigned i, uint64_t p) {
        if (i == 0) t0 = p; else if (i == 1) t1 = p; else if (i == 2) t2 = p; else t3 = p;
    }
};
__device__ __forceinline__ void store_tokens(uint64_t* out, const Tokens& t, int dims) {
    out[0] = t.t0;
    out[1] = t.t1;
    out[2] = dims == CUGEO_GEOMETRY_CUDA_XYZ || dims == CUGEO_GEOMETRY_CUDA_XYZM ? t.t2 : no_token;
    out[3] = dims == CUGEO_GEOMETRY_CUDA_XYM ? t.t2 : dims == CUGEO_GEOMETRY_CUDA_XYZM ? t.t3 : no_token;
}
__device__ __forceinline__ bool fast_value(const uint8_t* s, uint64_t p, uint64_t end, double& out) {
    return parse_fast(s, p, scan_decimal(s, p, end).end, out);
}
// WKT/WKB ring closure distinguishes +0 from -0 and ignores Z/M.
__device__ __forceinline__ bool same_bits(double a, double b) {
    return __double_as_longlong(a) == __double_as_longlong(b);
}

// Planning: counts the normalized structure of one row and converts every
// ordinate with the workspace-free fast paths. A token they decline marks the
// row for the exact pass (which also decides its ring closures). With
// structure_only (an SRID mismatch, which as for WKB outranks ring closure
// and finiteness) ordinates are not converted and rings are not compared.
struct CountVisitor {
    uint64_t parts = 0, rings = 0, vertices = 0, exact = 0;
    bool structure_only = false;
    __device__ void part() { ++parts; }
    __device__ void ring() { ++rings; }
    __device__ void vertex(const Tokens&, int) { ++vertices; }
    __device__ uint8_t ordinate(const uint8_t* s, uint64_t p, const DecimalToken& t) {
        if (structure_only) return 0;
        double value;
        if (parse_fast(s, p, t.end, value)) return isinf(value) ? ROW_NONFINITE : 0;
        if (decimal_overflows(s, p, t)) return ROW_NONFINITE;
        ++exact;
        return 0;
    }
    __device__ uint8_t close_ring(const uint8_t* s, uint64_t end, uint64_t fx, uint64_t fy, uint64_t lx, uint64_t ly) {
        if (structure_only) return 0;
        double a, b, c, d;
        if (fast_value(s, fx, end, a) && fast_value(s, fy, end, b) && fast_value(s, lx, end, c) &&
            fast_value(s, ly, end, d))
            return same_bits(a, c) && same_bits(b, d) ? 0 : ROW_UNCLOSED_RING;
        return 0;  // an ordinate is exact-only: the exact pass decides
    }
};
// The exact pass: proves every declined token converges (fail closed) and
// decides ring closure on exactly converted values, on a shared-memory
// workspace.
struct ResolveVisitor {
    ExactWorkspace* workspace;
    __device__ void part() {}
    __device__ void ring() {}
    __device__ void vertex(const Tokens&, int) {}
    __device__ bool value(const uint8_t* s, uint64_t p, const DecimalToken& t, double& out) {
        return parse_binary64(s, p, t, *workspace, out);
    }
    __device__ uint8_t ordinate(const uint8_t* s, uint64_t p, const DecimalToken& t) {
        double out;
        if (!value(s, p, t, out)) return ROW_INVALID_NUMBER;
        return isinf(out) ? ROW_NONFINITE : 0;
    }
    __device__ uint8_t close_ring(const uint8_t* s, uint64_t end, uint64_t fx, uint64_t fy, uint64_t lx, uint64_t ly) {
        double a, b, c, d;
        if (!value(s, fx, scan_decimal(s, fx, end), a) || !value(s, fy, scan_decimal(s, fy, end), b) ||
            !value(s, lx, scan_decimal(s, lx, end), c) || !value(s, ly, scan_decimal(s, ly, end), d))
            return ROW_INVALID_NUMBER;
        return same_bits(a, c) && same_bits(b, d) ? 0 : ROW_UNCLOSED_RING;
    }
};
// Emission: writes one row's offsets and ordinate token positions.
struct EmitVisitor {
    uint64_t part_index, ring_index, vertex_index;
    uint64_t* part_rings;
    uint64_t* ring_coordinates;
    uint64_t* slots;
    __device__ void part() { part_rings[part_index++] = ring_index; }
    __device__ void ring() { ring_coordinates[ring_index++] = vertex_index; }
    __device__ void vertex(const Tokens& t, int dims) { store_tokens(slots + 4 * vertex_index++, t, dims); }
    __device__ uint8_t ordinate(const uint8_t*, uint64_t, const DecimalToken&) { return 0; }
    __device__ uint8_t close_ring(const uint8_t*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) { return 0; }
};
struct PointVisitor {
    uint64_t* slots;
    __device__ void part() {}
    __device__ void ring() {}
    __device__ void vertex(const Tokens& t, int dims) { store_tokens(slots, t, dims); }
    __device__ uint8_t ordinate(const uint8_t*, uint64_t, const DecimalToken&) { return 0; }
    __device__ uint8_t close_ring(const uint8_t*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) { return 0; }
};

// row_info bit marking a row that awaits the exact pass.
constexpr uint32_t pending_exact = 1u << 24;

__device__ __forceinline__ void admit(cugeo_geometry_cuda_cpp_text_status* status, uint8_t family, int dims) {
    or_mask(&status->family_mask, 1u << (family - 1));
    or_mask(&status->axes_mask, 1u << dims);
    or_mask(&status->present_axes_mask, 1u << dims);
    if (family == 1) or_mask(&status->present_point_axes_mask, 1u << dims);
}
// A rejected row is emitted as NULL, whose dimension is XY. The rejection
// count is aggregated by the caller; refusals are counted here, as they are rare.
__device__ __forceinline__ void reject(cugeo_geometry_cuda_cpp_text_status* status, uint64_t row, uint8_t state) {
    or_mask(&status->axes_mask, 1u << CUGEO_GEOMETRY_CUDA_XY);
    fail(&status->row_error, row, state);
    if (state == ROW_SRID_MISMATCH || state == ROW_GEOMETRY_COLLECTION || state == ROW_UNSUPPORTED_FAMILY) {
        fail(&status->refusal_error, row, state);
        atomicAdd(reinterpret_cast<unsigned long long*>(&status->refusal_rows), 1ull);
    }
}
// The WKB decoder's admission: CUGEO_GEOMETRY_CUDA_POINT admits Point, CUGEO_GEOMETRY_CUDA_REGION the five
// other families (MultiPoint/MultiLineString decode into the region layout and
// the handle marks them non-executable).
__device__ __forceinline__ bool family_admitted(uint32_t kind, uint8_t family) {
    if (kind == CUGEO_GEOMETRY_CUDA_POINT) return family == POINT;
    if (kind == CUGEO_GEOMETRY_CUDA_REGION) return family != POINT;
    return true;  // CUGEO_GEOMETRY_CUDA_ANY; a Point/region mix is a column-level decision
}
// As in the WKB scan: a NULL row (WKT NULL, a GeoJSON null geometry) is XY
// and has no family.
__device__ __forceinline__ void null_row(cugeo_geometry_cuda_cpp_text_status* status) {
    or_mask(&status->axes_mask, 1u << CUGEO_GEOMETRY_CUDA_XY);
}

template <class Grammar, class Rows>
__global__ void __launch_bounds__(256, 1) plan_rows(const uint8_t* chars, uint64_t chars_bytes, Rows source,
                                                 uint64_t rows, int32_t srid, uint32_t kind, uint8_t* row_status,
                                                 uint32_t* row_info, cugeo_geometry_cuda_cpp_text_counts* counts,
                                                 cugeo_geometry_cuda_cpp_text_status* status, bool explicit_srid) {
    // The row loop is warp-uniform (lanes past the end contribute nothing) so
    // the warp-aggregated counters below are reached by all 32 lanes however
    // each row's walk ended; the launch block size is a multiple of 32.
    const auto warp = cugeo_geometry_cuda::warp::full_warp();
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u); base < rows;
         base += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t row = base + warp.thread_rank();
        cugeo_geometry_cuda_cpp_text_counts result{0, 0, 0};
        uint8_t state = ROW_NULL, family = 0;
        int dims = CUGEO_GEOMETRY_CUDA_XY;
        uint64_t exact = 0;
        bool rejected = false;
        if (row < rows) {
            if (source.present(row)) {
                if (!source.bounded(row, chars_bytes)) {
                    state = ROW_BAD_OFFSETS;
                    fail(&status->offset_error, row, state);
                } else {
                    // The WKB decoder's precedence: a family the kind does not
                    // admit is decided from the keyword, then the body's
                    // structure, then an SRID mismatch, then ring closure and
                    // finiteness.
                    const uint64_t end = source.end(row);
                    const Header h = Grammar::template header<true>(chars, source.begin(row), end, srid, explicit_srid);
                    family = h.family;
                    dims = h.dims;
                    state = h.status;
                    if (state == ROW_VALID && !family_admitted(kind, family)) state = ROW_UNSUPPORTED_FAMILY;
                    if (state == ROW_VALID) {
                        if (h.empty) {
                            state = ROW_EMPTY;
                        } else {
                            CountVisitor v;
                            v.structure_only = h.srid_mismatch;
                            state = Grammar::template walk<true>(chars, h.body, end, family, dims, v);
                            if (!state) {
                                state = v.vertices ? ROW_VALID : ROW_EMPTY;
                                result = {v.parts, v.rings, v.vertices};
                                exact = v.exact;
                            }
                        }
                        if (h.srid_mismatch && (state == ROW_VALID || state == ROW_EMPTY)) {
                            state = ROW_SRID_MISMATCH;
                            result = {0, 0, 0};
                            exact = 0;
                        }
                    }
                    if (dims < 0) dims = CUGEO_GEOMETRY_CUDA_XY;
                }
                if (state == ROW_NULL) {
                    family = 0;
                    dims = CUGEO_GEOMETRY_CUDA_XY;
                    null_row(status);
                } else if (state == ROW_VALID || state == ROW_EMPTY) {
                    if (!exact) admit(status, family, dims);
                } else {
                    rejected = true;
                    if (state != ROW_BAD_OFFSETS) reject(status, row, state);
                }
            } else {
                null_row(status);
            }
            row_status[row] = state;
            row_info[row] = pack_info(state, family, dims) | (exact ? pending_exact : 0u);
            counts[row] = result;
        }
        cugeo_geometry_cuda::warp::add(warp, &status->rejected_rows, rejected);
        cugeo_geometry_cuda::warp::add(warp, &status->exact_rows, exact != 0);
        cugeo_geometry_cuda::warp::add(warp, &status->exact_slots, exact);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) counts[rows] = {0, 0, 0};
}

// The exact pass over the compacted rows planning marked, one row per thread,
// each with its own shared-memory workspace (so the kernel needs no stack).
// The row count is read on the device.
constexpr unsigned resolve_block = 32;
template <class Grammar, class Rows>
__global__ void __launch_bounds__(resolve_block) resolve_rows(const uint8_t* chars, Rows source, const uint64_t* list,
                                                              const uint64_t* listed, uint8_t* row_status,
                                                              uint32_t* row_info, cugeo_geometry_cuda_cpp_text_counts* counts,
                                                              cugeo_geometry_cuda_cpp_text_status* status) {
    __shared__ ExactWorkspace workspace[resolve_block];
    const uint64_t n = *listed;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t row = list[i];
        const uint32_t info = row_info[row];
        const uint8_t family = uint8_t(info >> 8);
        const int dims = int((info >> 16) & 3);
        const uint64_t end = source.end(row);
        const Header h = Grammar::template header<false>(chars, source.begin(row), end, 0);
        ResolveVisitor v{&workspace[threadIdx.x]};
        int walk_dims = h.dims;
        const uint8_t state = Grammar::template walk<true>(chars, h.body, end, family, walk_dims, v);
        if (state) {
            row_status[row] = state;
            row_info[row] = pack_info(state, family, CUGEO_GEOMETRY_CUDA_XY);
            counts[row] = {0, 0, 0};
            reject(status, row, state);
            atomicAdd(reinterpret_cast<unsigned long long*>(&status->rejected_rows), 1ull);
        } else {
            row_info[row] = info & ~pending_exact;
            admit(status, family, dims);
        }
    }
}

// The explicit one-block residency bound permits register allocation without
// spills on sm_103 (nvcc 13.2 otherwise caps these kernels at 32/40 registers
// and spills 4..48 bytes). Admission still checks every kernel for zero local
// memory; this is a register allocation contract, not a relaxation of that gate.
template <class Grammar, class Rows, bool Region>
__global__ void __launch_bounds__(256, 1) emit_rows(const uint8_t* chars, Rows source, uint64_t rows,
                                                 const uint32_t* row_info, const cugeo_geometry_cuda_cpp_text_counts* counts,
                                                 uint64_t* slots, uint8_t* states, uint8_t* dimensions,
                                                 uint8_t* families, uint8_t null_family, uint64_t* row_parts,
                                                 uint64_t* part_rings, uint64_t parts, uint64_t* ring_coordinates,
                                                 uint64_t rings, uint64_t vertices) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        const uint32_t info = row_info[row];
        const uint8_t state = uint8_t(info), family = uint8_t(info >> 8);
        const bool admitted = state == ROW_VALID || state == ROW_EMPTY;
        dimensions[row] = uint8_t(admitted ? (info >> 16) & 3 : CUGEO_GEOMETRY_CUDA_XY);
        states[row] = !admitted ? uint8_t(CUGEO_GEOMETRY_CUDA_NULL)
                      : Region  ? cugeo_geometry_cuda::geometry::occupancy_state(counts[row + 1].vertices - counts[row].vertices)
                      : uint8_t(state == ROW_VALID ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY);
        // An EMPTY region row is walked when its body holds ringless parts.
        const bool walk =
            state == ROW_VALID || (Region && state == ROW_EMPTY && counts[row + 1].parts != counts[row].parts);
        Header h{};
        uint64_t end = 0;
        if (walk) {
            end = source.end(row);
            h = Grammar::template header<false>(chars, source.begin(row), end, 0);
        }
        int walk_dims = h.dims;
        if (Region) {
            const cugeo_geometry_cuda_cpp_text_counts base = counts[row];
            row_parts[row] = base.parts;
            families[row] = admitted ? family : null_family;
            if (walk) {
                EmitVisitor v{base.parts, base.rings, base.vertices, part_rings, ring_coordinates, slots};
                Grammar::template walk<false>(chars, h.body, end, family, walk_dims, v);
            }
        } else if (walk) {
            PointVisitor v{slots + 4 * row};
            Grammar::template walk<false>(chars, h.body, end, family, walk_dims, v);
        } else {
            slots[4 * row] = slots[4 * row + 1] = slots[4 * row + 2] = slots[4 * row + 3] = no_token;
        }
    }
    if (Region && blockIdx.x == 0 && threadIdx.x == 0) {
        row_parts[rows] = parts;
        part_rings[parts] = rings;
        ring_coordinates[rings] = vertices;
    }
}

// Slot-parallel conversion in place: each slot's token position becomes its
// binary64 value (unused slots become 0.0). Tokens the fast paths decline
// keep their position and are marked in the declined bitmap. Emission
// guarantees every token is grammar-valid and delimited inside its row.
template <class Grammar>
__global__ void __launch_bounds__(256, 1) convert_fast(const uint8_t* chars, uint64_t chars_bytes, uint64_t* slots,
                                                    uint64_t count, uint32_t* declined) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t position = slots[i];
        double value = 0.0;
        if (position != no_token && !parse_fast(chars, position, scan_decimal(chars, position, chars_bytes).end, value)) {
            atomicOr(declined + (i >> 5), 1u << (i & 31));
            continue;
        }
        slots[i] = static_cast<uint64_t>(__double_as_longlong(value));
    }
}
// Exact conversion of the compacted declined slots, one slot per thread with
// its own shared-memory workspace; the slot count is read on the device and
// bounded by the capacity planning proved. Planning already converted every
// one of these tokens exactly (the exact pass) and rejected the row if one
// failed to settle, so the refinement here cannot fail.
template <class Grammar>
__global__ void __launch_bounds__(resolve_block) convert_exact(const uint8_t* chars, uint64_t chars_bytes,
                                                               uint64_t* slots, const uint64_t* list,
                                                               const uint64_t* listed, uint64_t capacity) {
    __shared__ ExactWorkspace workspace[resolve_block];
    const uint64_t listed_count = *listed, n = listed_count < capacity ? listed_count : capacity;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t slot = list[i], position = slots[slot];
        const DecimalToken t = scan_decimal(chars, position, chars_bytes);
        double value = __longlong_as_double(0x7ff8000000000000ll);
        parse_exact(chars, position, t.end, t, workspace[threadIdx.x], value);
        slots[slot] = static_cast<uint64_t>(__double_as_longlong(value));
    }
}

inline unsigned blocks(uint64_t n, unsigned block = 256, uint64_t cap = 65535) {
    const uint64_t b = (n + block - 1) / block;
    return static_cast<unsigned>(b > cap ? cap : b ? b : 1);
}
// The exact passes use at most this many 32-thread blocks and stride.
constexpr uint64_t exact_grid_cap = 4096;

// Compaction predicates for cub::DeviceSelect::Flagged.
struct RowPending {
    const uint32_t* row_info;
    __host__ __device__ bool operator()(uint64_t row) const { return (row_info[row] & pending_exact) != 0; }
};
struct SlotDeclined {
    const uint32_t* declined;
    __host__ __device__ bool operator()(uint64_t slot) const { return (declined[slot >> 5] >> (slot & 31)) & 1u; }
};
template <class Predicate>
inline cudaError_t select_flagged(void* scratch, size_t& bytes, Predicate predicate, uint64_t items, uint64_t* out,
                           uint64_t* selected, cudaStream_t s) {
    const auto flags = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0), predicate);
    return cub::DeviceSelect::Flagged(scratch, bytes, thrust::counting_iterator<uint64_t>(0), flags, out, selected,
                                      int64_t(items), s);
}
constexpr uint64_t align256(uint64_t n) { return (n + 255) & ~uint64_t(255); }
// Scratch layouts: [selected count | list | CUB temp], each 256-byte aligned.
struct ExactScratch {
    uint64_t list_offset, temp_offset, temp_bytes, bytes;
};
template <class Predicate>
inline cudaError_t exact_scratch(uint64_t items, uint64_t capacity, ExactScratch& out, cudaStream_t s) {
    size_t temp = 0;
    if (const auto e = select_flagged(nullptr, temp, Predicate{}, items, nullptr, nullptr, s)) return e;
    out.list_offset = 256;
    out.temp_offset = out.list_offset + align256(capacity * 8);
    out.temp_bytes = temp;
    out.bytes = out.temp_offset + align256(temp);
    return cudaSuccess;
}
// Emission scratch: [selected count | declined-slot list (capacity) | CUB
// temp | declined bitmap].
struct EmitScratch {
    ExactScratch exact;
    uint64_t bitmap_offset, bitmap_words, bytes;
};
inline cudaError_t emit_scratch(uint64_t vertices, uint64_t capacity, EmitScratch& out, cudaStream_t s) {
    if (vertices > UINT64_MAX / 4 / 2) return cudaErrorInvalidValue;
    if (const auto e = exact_scratch<SlotDeclined>(vertices * 4, capacity, out.exact, s)) return e;
    out.bitmap_words = (vertices * 4 + 31) / 32;
    out.bitmap_offset = out.exact.bytes;
    out.bytes = out.bitmap_offset + align256(out.bitmap_words * 4);
    return cudaSuccess;
}

template <class Grammar, class Rows>
inline int plan(const uint8_t* chars, uint64_t chars_bytes, Rows source, uint64_t rows, int32_t srid, uint32_t kind,
         uint8_t* row_status, uint32_t* row_info, cugeo_geometry_cuda_cpp_text_counts* counts, cugeo_geometry_cuda_cpp_text_status* status,
         uint8_t* scratch, uint64_t scratch_bytes, cudaStream_t s, uint64_t* launches, bool explicit_srid) {
    // Always launched (grid of one for an empty column): it writes the endpoint.
    plan_rows<Grammar, Rows><<<blocks(rows), 256, 0, s>>>(chars, chars_bytes, source, rows, srid, kind, row_status,
                                                          row_info, counts, status, explicit_srid);
    if (launches) ++*launches;
    if (const auto e = cudaGetLastError()) return e;
    if (!rows) return 0;
    ExactScratch layout;
    if (const auto e = exact_scratch<RowPending>(rows, rows, layout, s)) return e;
    if (scratch_bytes < layout.bytes) return cudaErrorInvalidValue;
    auto* listed = reinterpret_cast<uint64_t*>(scratch);
    auto* list = reinterpret_cast<uint64_t*>(scratch + layout.list_offset);
    size_t temp = layout.temp_bytes;
    if (const auto e = select_flagged(scratch + layout.temp_offset, temp, RowPending{row_info}, rows, list, listed, s))
        return e;
    resolve_rows<Grammar, Rows><<<blocks(rows, resolve_block, exact_grid_cap), resolve_block, 0, s>>>(
        chars, source, list, listed, row_status, row_info, counts, status);
    if (launches) ++*launches;
    return cudaGetLastError();
}

template <class Grammar, class Rows>
inline int emit(const uint8_t* chars, uint64_t chars_bytes, Rows source, uint64_t rows, const uint32_t* row_info,
         const cugeo_geometry_cuda_cpp_text_counts* counts, bool region, double* coordinates, uint64_t vertices, uint8_t* states,
         uint8_t* dimensions, uint8_t* families, uint8_t null_family, uint64_t* row_parts, uint64_t* part_rings,
         uint64_t parts, uint64_t* ring_coordinates, uint64_t rings, uint64_t exact_slots, void* scratch,
         uint64_t scratch_bytes, cudaStream_t s, uint64_t* launches) {
    auto* slots = reinterpret_cast<uint64_t*>(coordinates);
    // Region emission always runs (grid of one when empty): it writes the endpoints.
    if (region || rows) {
        if (region)
            emit_rows<Grammar, Rows, true><<<blocks(rows), 256, 0, s>>>(chars, source, rows, row_info, counts, slots,
                states, dimensions, families, null_family, row_parts, part_rings, parts, ring_coordinates, rings,
                vertices);
        else
            emit_rows<Grammar, Rows, false><<<blocks(rows), 256, 0, s>>>(chars, source, rows, row_info, counts, slots,
                states, dimensions, nullptr, 0, nullptr, nullptr, 0, nullptr, 0, vertices);
        if (launches) ++*launches;
        if (const auto e = cudaGetLastError()) return e;
    }
    if (!vertices) return 0;
    EmitScratch layout;
    if (const auto e = emit_scratch(vertices, exact_slots, layout, s)) return e;
    if (!scratch || scratch_bytes < layout.bytes) return cudaErrorInvalidValue;
    auto* base = static_cast<uint8_t*>(scratch);
    auto* declined = reinterpret_cast<uint32_t*>(base + layout.bitmap_offset);
    if (const auto e = cudaMemsetAsync(declined, 0, layout.bitmap_words * 4, s)) return e;
    convert_fast<Grammar><<<blocks(vertices * 4), 256, 0, s>>>(chars, chars_bytes, slots, vertices * 4, declined);
    if (launches) ++*launches;
    if (const auto e = cudaGetLastError()) return e;
    // Planning bounds the declined slots by exact_slots; none means no
    // compaction or exact launch at all (the common case).
    if (!exact_slots) return 0;
    auto* listed = reinterpret_cast<uint64_t*>(base);
    auto* list = reinterpret_cast<uint64_t*>(base + layout.exact.list_offset);
    size_t temp = layout.exact.temp_bytes;
    if (const auto e = select_flagged(base + layout.exact.temp_offset, temp, SlotDeclined{declined}, vertices * 4,
                                      list, listed, s))
        return e;
    convert_exact<Grammar><<<blocks(exact_slots, resolve_block, exact_grid_cap), resolve_block, 0, s>>>(
        chars, chars_bytes, slots, list, listed, exact_slots);
    if (launches) ++*launches;
    return cudaGetLastError();
}

// Dispatch on row_width (4, 8 or 16; see text_reader.h). allow_spans is
// false for formats that only read strings columns.
template <class F>
inline int with_rows(uint32_t row_width, const void* offsets, const uint8_t* validity, uint64_t bit_offset, F&& f) {
    switch (row_width) {
    case 4: return f(OffsetRows<int32_t>{static_cast<const int32_t*>(offsets), validity, bit_offset});
    case 8: return f(OffsetRows<int64_t>{static_cast<const int64_t*>(offsets), validity, bit_offset});
    case 16:
        if (validity) return cudaErrorInvalidValue;
        return f(SpanRows{static_cast<const uint64_t*>(offsets)});
    default: return cudaErrorInvalidValue;
    }
}

// Zero when every listed kernel uses no local memory; the answer depends only
// on the device's code image, so it is cached per device in *ready.
inline int kernels_ready(std::atomic<int> (&ready)[128], const void* const* kernels, unsigned count) {
    int device = 0;
    if (const auto e = cudaGetDevice(&device)) return e;
    const bool cacheable = device >= 0 && device < 128;
    if (cacheable && ready[device].load(std::memory_order_acquire)) return 0;
    for (unsigned i = 0; i < count; ++i) {
        cudaFuncAttributes attributes{};
        if (const auto e = cudaFuncGetAttributes(&attributes, kernels[i])) return e;
        if (attributes.localSizeBytes) return cudaErrorInvalidConfiguration;
    }
    if (cacheable) ready[device].store(1, std::memory_order_release);
    return 0;
}
// Every reader kernel of one grammar, for kernels_ready.
template <class Grammar>
struct ReaderKernels {
    static constexpr unsigned count = 14;
    const void* list[count] = {
        reinterpret_cast<const void*>(plan_rows<Grammar, OffsetRows<int32_t>>),
        reinterpret_cast<const void*>(plan_rows<Grammar, OffsetRows<int64_t>>),
        reinterpret_cast<const void*>(plan_rows<Grammar, SpanRows>),
        reinterpret_cast<const void*>(resolve_rows<Grammar, OffsetRows<int32_t>>),
        reinterpret_cast<const void*>(resolve_rows<Grammar, OffsetRows<int64_t>>),
        reinterpret_cast<const void*>(resolve_rows<Grammar, SpanRows>),
        reinterpret_cast<const void*>(emit_rows<Grammar, OffsetRows<int32_t>, true>),
        reinterpret_cast<const void*>(emit_rows<Grammar, OffsetRows<int32_t>, false>),
        reinterpret_cast<const void*>(emit_rows<Grammar, OffsetRows<int64_t>, true>),
        reinterpret_cast<const void*>(emit_rows<Grammar, OffsetRows<int64_t>, false>),
        reinterpret_cast<const void*>(emit_rows<Grammar, SpanRows, true>),
        reinterpret_cast<const void*>(emit_rows<Grammar, SpanRows, false>),
        reinterpret_cast<const void*>(convert_fast<Grammar>),
        reinterpret_cast<const void*>(convert_exact<Grammar>)};
};

}  // namespace cugeo_geometry_cuda::text::reader

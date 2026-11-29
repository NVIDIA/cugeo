// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "grouped_region_union.h"

#include "region_union_rows.cuh"
#include "../geometry/grid_predicates.cuh"
#include "warp_aggregate.cuh"
#include "segments/primitives.cuh"
#include "segments/ring_facts.cuh"
#include "segments/str_order.cuh"
#include "workspace_scope.h"

#include <cub/device/device_reduce.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cub/device/device_transform.cuh>
#include <cuda/iterator>

#include <algorithm>

namespace cugeo_geometry_cuda::grouped_region_union {
namespace {
using namespace segments;

struct GroupRing {
    geometry::GeometryColumn in;
    const uint64_t* offsets;
    __device__ uint64_t operator()(uint64_t g) const {
        return in.part_rings[in.row_parts[offsets[g]]];
    }
};
struct Wanted {
    geometry::GeometryColumn in;
    const uint64_t* offsets;
    uint64_t groups;
    const uint64_t* lone;
    __device__ uint8_t operator()(uint64_t r) const {
        const uint64_t p = last_at_most(in.part_rings, in.parts + 1, r);
        const uint64_t row = last_at_most(in.row_parts, in.rows + 1, p);
        if (in.states[row] != 2) return 0;
        return uint8_t(lone == nullptr || lone[last_at_most(offsets, groups, row)] == UINT64_MAX);
    }
};
struct Copy {
    const uint64_t* points;
    __device__ CopyItem operator()(uint64_t r) const {
        return {points[r + 1] > points[r] ? r : kNoRing, points[r], 0, 0};
    }
};

// out[i] = f(i) for i < n, in one CCCL transform; returns a cudaError_t.
template <class Out, class F>
int tabulate(uint64_t n, F f, Out out, Workspace& ws) {
    if (n == 0) return 0;
    ++ws.primitive_calls;
    return int(cub::DeviceTransform::Transform(cuda::counting_iterator<uint64_t>{0}, out,
                                               int64_t(n), f, cuda::stream_ref{ws.stream}));
}

// Member row r if it is neither NULL nor an XY Polygon or MultiPolygon,
// else UINT64_MAX.
struct BadMember {
    geometry::GeometryColumn in;
    __device__ uint64_t operator()(uint64_t r) const {
        const bool areal = in.families[r] == 3 || in.families[r] == 6;
        return in.states[r] != 0 && (!areal || in.dimensions[r] != 0) ? r : UINT64_MAX;
    }
};
struct Least {
    __device__ uint64_t operator()(uint64_t a, uint64_t b) const { return a < b ? a : b; }
};

// *out = the reduction of f(i) for i < n under op from init; returns a
// cudaError_t.
template <class T, class F, class Op>
int reduce(uint64_t n, F f, T* out, Op op, T init, Workspace& ws) {
    const auto items = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0}, f);
    return cub_call(ws, [&](void* temp, size_t& bytes) {
        return cub::DeviceReduce::Reduce(temp, bytes, items, out, int64_t(n), op, init,
                                         ws.stream);
    });
}

// A member's rank in its group's empty type: 0xff when nonempty (no empty
// type applies), its family when EMPTY, 0 when NULL.
struct EmptyRank {
    geometry::GeometryColumn in;
    __device__ uint8_t operator()(uint64_t r) const {
        return in.states[r] == 2 ? uint8_t(0xff) : in.states[r] == 1 ? in.families[r] : 0;
    }
};

// Group g's family retyped by its EMPTY members' rank, written over
// families[g] after its read.
struct Retyped {
    const uint8_t* ranks;
    const uint8_t* families;
    __device__ uint8_t operator()(uint64_t g) const {
        const uint8_t rank = ranks[g];
        return rank != 0 && rank != 0xff ? rank : families[g];
    }
};
// Group g's CUGEO_GEOMETRY_CUDA_FAMILY_* bit.
struct FamilyBit {
    const uint8_t* families;
    __device__ uint32_t operator()(uint64_t g) const { return 1u << (families[g] - 1); }
};
// Group g's CUGEO_GEOMETRY_CUDA_FAMILY_* bit when its row is not NULL, else 0.
struct PresentFamilyBit {
    const uint8_t* states;
    const uint8_t* families;
    __device__ uint32_t operator()(uint64_t g) const {
        return states[g] != 0 ? 1u << (families[g] - 1) : 0u;
    }
};
struct BitOr {
    __device__ uint32_t operator()(uint32_t a, uint32_t b) const { return a | b; }
};

// A part's count toward its group's lone polygon: (1, part) when its shell
// has points, (0, 0) otherwise; summed with the larger part kept.
struct Lone {
    uint64_t count, part;
};
struct PartLone {
    geometry::GeometryColumn in;
    __device__ Lone operator()(uint64_t p) const {
        const uint64_t ring = in.part_rings[p];
        const bool nonempty = in.part_rings[p + 1] > ring &&
                              in.ring_coordinates[ring + 1] > in.ring_coordinates[ring];
        return {nonempty ? 1u : 0u, nonempty ? p : 0u};
    }
};
struct LoneSum {
    __device__ Lone operator()(const Lone& a, const Lone& b) const {
        return {a.count + b.count, a.part > b.part ? a.part : b.part};
    }
};
struct GroupPart {
    geometry::GeometryColumn in;
    const uint64_t* offsets;
    __device__ uint64_t operator()(uint64_t g) const { return in.row_parts[offsets[g]]; }
};

// Group g's lone part, UINT64_MAX unless it has exactly one nonempty part;
// and whether it has one.
struct LoneOf {
    const Lone* sums;
    __device__ uint64_t operator()(uint64_t g) const {
        return sums[g].count == 1 ? sums[g].part : UINT64_MAX;
    }
};
struct IsLone {
    const Lone* sums;
    __device__ uint64_t operator()(uint64_t g) const { return sums[g].count == 1; }
};

// The block of parts, rings and vertices a group's output row copies: its
// lone part in members, else its row of united.
struct Block {
    const geometry::GeometryColumn* column;
    uint64_t part, parts, ring, rings, vertex, vertices;
};
__device__ Block block_of(const geometry::GeometryColumn& members,
                          const geometry::GeometryColumn& united, const uint64_t* lone,
                          uint64_t g) {
    const bool own = lone[g] != UINT64_MAX;
    const auto& c = own ? members : united;
    const uint64_t part = own ? lone[g] : united.row_parts[g];
    const uint64_t end = own ? part + 1 : united.row_parts[g + 1];
    const uint64_t ring = c.part_rings[part], ring_end = c.part_rings[end];
    const uint64_t vertex = c.ring_coordinates[ring];
    return {&c, part, end - part, ring, ring_end - ring, vertex,
            c.ring_coordinates[ring_end] - vertex};
}

// Group g's parts (level 0), rings (1) or vertices (2) in the final
// column (0 at g == groups, the end of the scan).
struct BlockSize {
    geometry::GeometryColumn members, united;
    const uint64_t* lone;
    uint64_t groups;
    int level;
    __device__ uint64_t operator()(uint64_t g) const {
        if (g == groups) return 0;
        const Block b = block_of(members, united, lone, g);
        return level == 0 ? b.parts : level == 1 ? b.rings : b.vertices;
    }
};

struct Plus {
    __device__ uint64_t operator()(uint64_t a, uint64_t b) const { return a + b; }
};

// A kernel: it writes each row's state, family and dimension and the
// column's closing offsets, at positions the scanned bases hold on device.
__global__ void place_rows_kernel(geometry::GeometryColumn members,
                                  geometry::GeometryColumn united, const uint64_t* lone,
                                  uint64_t groups, const uint64_t* bases, region_union::Output out) {
    const uint64_t width = groups + 1;
    for (uint64_t g = thread_index(); g <= groups; g += thread_count()) {
        out.row_parts[g] = bases[g];
        if (g == groups) {
            out.part_rings[bases[groups]] = bases[width + groups];
            out.ring_coordinates[bases[width + groups]] = bases[2 * width + groups];
            continue;
        }
        const bool own = lone[g] != UINT64_MAX;
        out.states[g] = own ? 2 : united.states[g];
        out.families[g] = own ? 3 : united.families[g];
        out.dimensions[g] = own ? 0 : united.dimensions[g];
    }
}

// Part k, ring r or vertex v of the final column, copied from the block of
// the group whose scanned base precedes it.
struct PlacedPart {
    geometry::GeometryColumn members, united;
    const uint64_t* lone;
    uint64_t groups;
    const uint64_t* bases;
    __device__ uint64_t operator()(uint64_t k) const {
        const uint64_t width = groups + 1;
        const uint64_t g = last_at_most(bases, groups, k);
        const Block b = block_of(members, united, lone, g);
        const uint64_t source = b.part + (k - bases[g]);
        return bases[width + g] + (b.column->part_rings[source] - b.ring);
    }
};
struct PlacedRing {
    geometry::GeometryColumn members, united;
    const uint64_t* lone;
    uint64_t groups;
    const uint64_t* bases;
    __device__ uint64_t operator()(uint64_t r) const {
        const uint64_t width = groups + 1;
        const uint64_t g = last_at_most(bases + width, groups, r);
        const Block b = block_of(members, united, lone, g);
        const uint64_t source = b.ring + (r - bases[width + g]);
        return bases[2 * width + g] + (b.column->ring_coordinates[source] - b.vertex);
    }
};
struct Vertex {
    double xyzm[4];
};
struct PlacedVertex {
    geometry::GeometryColumn members, united;
    const uint64_t* lone;
    uint64_t groups;
    const uint64_t* bases;
    __device__ Vertex operator()(uint64_t v) const {
        const uint64_t width = groups + 1;
        const uint64_t g = last_at_most(bases + 2 * width, groups, v);
        const Block b = block_of(members, united, lone, g);
        const double* from = b.column->coordinates + 4 * (b.vertex + (v - bases[2 * width + g]));
        return {{from[0], from[1], from[2], from[3]}};
    }
};

// Ring r's winding delta: +1 for a shell stored clockwise or a hole stored
// counter-clockwise, -1 otherwise.
struct RingWeight {
    geometry::GeometryColumn in;
    const uint8_t* ccw;
    __device__ int8_t operator()(uint64_t r) const {
        const uint64_t part = last_at_most(in.part_rings, in.parts + 1, r);
        const bool shell = in.part_rings[part] == r;
        return int8_t(shell != bool(ccw[r]) ? 1 : -1);
    }
};

// Every group's members united in one engine run; a run with a failing
// group writes its column to `failed_sink` when given (region_union::run).
region_union::Result flat(const geometry::GeometryColumn& in, const uint64_t* offsets,
                          uint64_t groups, Workspace& workspace, region_union::OutputSink& sink,
                          const region_union::Options& options, const uint64_t* lone,
                          region_union::OutputSink* failed_sink = nullptr) {
    region_union::ScopeWorkspace ws(workspace);
    region_union::Scope scope(ws);
    auto* states = scope.get<uint8_t>(groups);
    auto* rows = scope.get<uint64_t>(groups + 1);
    auto* points = scope.get<uint64_t>(in.rings + 1);
    auto* weights = scope.get<int8_t>(in.rings);
    region_union::Result result;
    auto step = [&](int status) { result.cuda_status = status; return status != 0; };
    RingFacts facts;
    const RingColumn column{in.coordinates, in.ring_coordinates, in.rings, 4};
    {
        region_union::Scope preparation(ws);
        auto* wanted = preparation.get<uint8_t>(in.rings);
        if (groups && step(cub_call(ws, [&](void* temp, size_t& bytes) {
                return cub::DeviceSegmentedReduce::Max(temp, bytes, in.states, states,
                                                         int64_t(groups), offsets, offsets + 1,
                                                         ws.stream);
            }))) return result;
        if (step(cub::DeviceTransform::Transform(cuda::counting_iterator<uint64_t>{0}, rows,
            int64_t(groups + 1), GroupRing{in, offsets}, cuda::stream_ref{ws.stream}))) return result;
        ++ws.primitive_calls;
        if (in.rings) {
            if (step(cub::DeviceTransform::Transform(cuda::counting_iterator<uint64_t>{0}, wanted,
                int64_t(in.rings), Wanted{in, offsets, groups, lone},
                cuda::stream_ref{ws.stream}))) return result;
            ++ws.primitive_calls;
        }
        if (step(ring_chunks(column, wanted, facts, ws, &ws.launches))) return result;
    }
    if (in.rings) {
        ws.download(&facts.chunks, facts.ring_chunks + in.rings, sizeof(uint64_t));
        if (step(ring_chunk_facts(column, empty_box(), facts, ws, &ws.launches))) return result;
    }
    if (step(cudaMemsetAsync(points + in.rings, 0, sizeof(uint64_t), ws.stream))) return result;
    if (step(cudaMemcpyAsync(points, facts.distinct, in.rings * sizeof(uint64_t),
                             cudaMemcpyDeviceToDevice, ws.stream)) ||
        step(tabulate(in.rings, RingWeight{in, facts.ccw}, weights, ws)))
        return result;
    uint64_t total = 0;
    if (step(exclusive_sum(points, in.rings + 1, ws, total))) return result;
    if (total > UINT64_MAX / (2 * sizeof(double))) {
        result.cuda_status = int(cudaErrorMemoryAllocation);
        return result;
    }
    auto* xy = scope.get<double>(2 * total);
    {
        region_union::Scope preparation(ws);
        auto* items = preparation.get<CopyItem>(in.rings);
        if (in.rings) {
            if (step(cub::DeviceTransform::Transform(cuda::counting_iterator<uint64_t>{0}, items,
                int64_t(in.rings), Copy{points}, cuda::stream_ref{ws.stream}))) return result;
            ++ws.primitive_calls;
            const ColumnPair columns{{column, {}}, {facts, {}}};
            if (step(copy_distinct(columns, items, in.rings, xy, ws, &ws.launches))) return result;
        }
    }
    segments::release(facts, ws);
    const region_union::Curves curves{xy, points, rows, weights, states, groups, in.rings, total};
    return region_union::run(curves, region_union::Selection{}, ws, sink, nullptr, options,
                             failed_sink);
}

// ceil(n / 2^shift).
__host__ __device__ inline uint64_t shifted(uint64_t n, uint32_t shift) {
    return (n >> shift) + ((n & ((uint64_t(1) << shift) - 1)) != 0);
}

// The groups over kFanIn members, which the reduction unites in levels:
// their count, the most members of one, their members' parts, rings and
// vertices, and rows[k], the sum of ceil(n / 2^k) over their member counts
// n: the rows they keep after merges of 2^k rows in all (rows[0] their
// members). Merge widths are powers of two.
constexpr uint32_t kShifts = 64;
struct Plan {
    uint64_t big, widest, parts, rings, vertices;
    uint64_t rows[kShifts];
};

// One thread per group; warps without a group over kFanIn add nothing. A
// kernel: one pass publishes all of Plan's 69 sums, one atomic per warp each.
__global__ void plan_kernel(geometry::GeometryColumn in, const uint64_t* offsets, uint64_t groups,
                            Plan* plan) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x; base < groups; base += stride) {
        const uint64_t g = base + threadIdx.x;
        const uint64_t n = g < groups ? offsets[g + 1] - offsets[g] : 0;
        const bool big = n > kFanIn;
        const auto tile = warp::full_warp();
        if (!tile.any(big)) continue;
        uint64_t parts = 0, rings = 0, vertices = 0;
        if (big) {
            const uint64_t p0 = in.row_parts[offsets[g]], p1 = in.row_parts[offsets[g + 1]];
            const uint64_t r0 = in.part_rings[p0], r1 = in.part_rings[p1];
            parts = p1 - p0;
            rings = r1 - r0;
            vertices = in.ring_coordinates[r1] - in.ring_coordinates[r0];
            atomicMax(reinterpret_cast<unsigned long long*>(&plan->widest),
                      static_cast<unsigned long long>(n));
        }
        warp::increment(tile, &plan->big, big);
        warp::add(tile, &plan->parts, parts);
        warp::add(tile, &plan->rings, rings);
        warp::add(tile, &plan->vertices, vertices);
        for (uint32_t k = 0; k < kShifts; ++k)
            warp::add(tile, plan->rows + k, big ? shifted(n, k) : 0);
    }
}

// 1 for a group over kFanIn, else 0 (0 at g == groups), scanned into each
// group's rank among them.
struct BigFlag {
    const uint64_t* offsets;
    uint64_t groups;
    __device__ uint64_t operator()(uint64_t g) const {
        return g < groups && offsets[g + 1] - offsets[g] > kFanIn;
    }
};
struct IsBig {
    const uint64_t* offsets;
    __device__ bool operator()(uint64_t g) const { return offsets[g + 1] - offsets[g] > kFanIn; }
};

// ceil(n / 2^shift) for big group b of n members (0 at b == count, the end
// of the scan).
struct BigRows {
    const uint64_t* offsets;
    const uint64_t* big;
    uint64_t count;
    uint32_t shift;
    __device__ uint64_t operator()(uint64_t b) const {
        return b == count ? 0 : shifted(offsets[big[b] + 1] - offsets[big[b]], shift);
    }
};

// The input row of member i of the big groups, whose group b holds members
// [members[b], members[b + 1]).
struct MemberRow {
    const uint64_t* offsets;
    const uint64_t* big;
    const uint64_t* members;
    uint64_t count;
    __device__ uint64_t operator()(uint64_t i) const {
        const uint64_t b = last_at_most(members, count, i);
        return offsets[big[b]] + (i - members[b]);
    }
};

// source[order[j]], written over order[j]: each element is read before its
// own write.
struct Compose {
    const uint64_t* source;
    const uint64_t* order;
    __device__ uint64_t operator()(uint64_t j) const { return source[order[j]]; }
};

// The box of member i's vertices, from a segmented fold over vertex boxes.
struct VertexBox {
    const double* coordinates;
    __device__ Box operator()(uint64_t v) const {
        const double x = coordinates[4 * v], y = coordinates[4 * v + 1];
        return {x, y, x, y};
    }
};
struct BoxUnion {
    __device__ Box operator()(const Box& a, const Box& b) const {
        return {fmin(a.min_x, b.min_x), fmin(a.min_y, b.min_y), fmax(a.max_x, b.max_x),
                fmax(a.max_y, b.max_y)};
    }
};
struct MemberVertex {
    geometry::GeometryColumn in;
    const uint64_t* source;
    uint64_t end;
    __device__ uint64_t operator()(uint64_t i) const {
        return in.ring_coordinates[in.part_rings[in.row_parts[source[i] + end]]];
    }
};

// A member's box-centre sum on one axis, zero for a member without vertices
// (any key orders it: it adds no curve).
struct Centre {
    const Box* boxes;
    bool y;
    __device__ double operator()(uint64_t r) const {
        const Box b = boxes[r];
        if (!(b.min_x <= b.max_x && b.min_y <= b.max_y)) return 0.0;
        return y ? b.min_y + b.max_y : b.min_x + b.max_x;
    }
};

// Per-group inputs of a run, read per chunk from the chunk's group.
struct GroupInputs {
    const uint64_t* lone;
    const double* tolerance;
    const double* decimal_scale;
    const int32_t* snap_unit;
};

// Chunk j of the scanned chunks: its first row, its group and that group's
// inputs; a kernel, as one group search serves up to six arrays. Big group b's rows are [members[b], members[b + 1]), its chunks
// from chunks[b], of `width` rows but the last.
__global__ void chunk_kernel(const uint64_t* members, const uint64_t* big, uint64_t count,
                             const uint64_t* chunks, uint64_t total, uint64_t width,
                             GroupInputs in, uint64_t* first, uint64_t* group, uint64_t* lone,
                             double* tolerance, double* decimal_scale, int32_t* snap_unit) {
    for (uint64_t j = thread_index(); j <= total; j += thread_count()) {
        if (j == total) {
            first[j] = members[count];
            continue;
        }
        const uint64_t b = last_at_most(chunks, count, j);
        const uint64_t g = big[b];
        first[j] = members[b] + (j - chunks[b]) * width;
        group[j] = g;
        if (in.lone) lone[j] = in.lone[g];
        if (in.tolerance) tolerance[j] = in.tolerance[g];
        if (in.decimal_scale) decimal_scale[j] = in.decimal_scale[g];
        if (in.snap_unit) snap_unit[j] = in.snap_unit[g];
    }
}

// Group g's rows in the last run: its members, or for a big group the
// ceil(n / 2^shift) rows the levels left (0 at g == groups).
struct FinalRows {
    const uint64_t* offsets;
    uint64_t groups;
    uint32_t shift;
    __device__ uint64_t operator()(uint64_t g) const {
        const uint64_t n = g < groups ? offsets[g + 1] - offsets[g] : 0;
        return n > kFanIn ? shifted(n, shift) : n;
    }
};

// Row j of the last run: a member of its group (column 0, the input) or,
// for a big group, a row the levels left (column 1).
struct FinalOperand {
    const uint64_t* offsets;
    uint64_t groups;
    const uint64_t* rank;
    const uint64_t* members;
    const uint64_t* firsts;
    __device__ region_union::detail::Operand operator()(uint64_t j) const {
        const uint64_t g = last_at_most(firsts, groups, j);
        const uint64_t k = j - firsts[g];
        return rank[g + 1] > rank[g] ? region_union::detail::Operand{members[rank[g]] + k, 1}
                                     : region_union::detail::Operand{offsets[g] + k, 0};
    }
};

// A failure key orders failures as Result names them: (stage, row, reason).
constexpr uint64_t kRowBits = (uint64_t(1) << 56) - 1;
__host__ __device__ inline uint64_t failure_key(uint32_t stage, uint64_t row, uint32_t reason) {
    return (uint64_t(stage) << 60) | (row << 4) | reason;
}

// A failed chunk fails its group: the group's status is the least of its
// chunks' failures, *least the least failure key of all. Atomic minima:
// only failed chunks, which are rare, write; a kernel, as CCCL has no
// scatter-minimum.
__global__ void fail_kernel(const uint32_t* merged, const uint64_t* group, uint64_t count,
                            uint32_t* status, unsigned long long* least) {
    for (uint64_t j = thread_index(); j < count; j += thread_count()) {
        const uint32_t s = merged[j];
        if (s == region_union::kRowOk) continue;
        atomicMin(status + group[j], s);
        atomicMin(least, failure_key(s >> 8, group[j], s & 15u));
    }
}

// A failed group's rows are NULL in the runs after its failure, so the
// group adds no curves and its output row is NULL; written over states[j]
// after its read.
struct Excluded {
    const uint64_t* group;
    const uint32_t* status;
    const uint8_t* states;
    __device__ uint8_t operator()(uint64_t j) const {
        return status[group[j]] != region_union::kRowOk ? 0 : states[j];
    }
};

// The lesser of two statuses, written over out[g] after its read.
struct LeastStatus {
    const uint32_t* status;
    const uint32_t* out;
    __device__ uint32_t operator()(uint64_t g) const {
        return status[g] < out[g] ? status[g] : out[g];
    }
};

geometry::GeometryColumn column_of(const region_union::detail::Piece& piece) {
    const auto& o = piece.out;
    return {o.coordinates, o.row_parts, o.part_rings, o.ring_coordinates, o.states, o.families,
            o.dimensions, piece.rows, piece.totals.parts, piece.totals.rings,
            piece.totals.vertices};
}

// Forwards to a sink and notes that its output was allocated.
class NotedSink final : public region_union::OutputSink {
  public:
    NotedSink(region_union::OutputSink& sink, bool& allocated)
        : sink_(sink), allocated_(allocated) {}
    region_union::Output allocate(const region_union::Totals& totals) override {
        auto out = sink_.allocate(totals);
        allocated_ = true;
        return out;
    }
    uint32_t* row_status(uint64_t rows) override { return sink_.row_status(rows); }
    double* row_areas(uint64_t rows) override { return sink_.row_areas(rows); }

  private:
    region_union::OutputSink& sink_;
    bool& allocated_;
};

// A group of more than kFanIn members, united in one run, holds every
// crossing of its members at once: as many as the square of its members
// when they overlap. Instead the members of every such group are put in STR
// order of their box centres and united `width` consecutive members at a
// time, all their chunks in one run, and the chunks' results in turn, until
// each has at most `width` rows. The last run unites those rows with the
// other groups' members into the sink, or into `failed_sink`, when given,
// once a group has failed in any run. Each run holds the crossings within
// its chunks, of spatially near members, so a level's memory grows with the
// members, not their square. The width starts at kFanIn; a run refused for
// device capacity halves it, down to 2, and is run again.
class Reduction {
  public:
    Reduction(const geometry::GeometryColumn& in, const uint64_t* offsets, uint64_t groups,
              const Plan& plan, Workspace& workspace, region_union::OutputSink& sink,
              const region_union::Options& options, const uint64_t* lone,
              region_union::OutputSink* failed_sink)
        : in_(in), offsets_(offsets), groups_(groups), plan_(plan), ws_(workspace), sink_(sink),
          failed_sink_(failed_sink), options_(options), lone_(lone) {}

    region_union::Result run() {
        region_union::Scope scope(ws_);
        status_ = scope.get<uint32_t>(groups_);
        least_ = scope.get<uint64_t>(1);
        rank_ = scope.get<uint64_t>(groups_ + 1);
        big_ = scope.get<uint64_t>(plan_.big);
        if (step(cudaMemsetAsync(status_, 0xff, groups_ * sizeof(uint32_t), ws_.stream)) ||
            step(cudaMemsetAsync(least_, 0xff, sizeof(uint64_t), ws_.stream)) || index())
            return result_;
        region_union::detail::Piece level;
        uint64_t* members = nullptr;
        if (order(level, members)) return result_;
        for (;;) {
            while (shifted(plan_.widest, shift_) > width_) {
                region_union::detail::Piece next;
                uint64_t* chunks = nullptr;
                try {
                    if (unite_chunks(column_of(level), members, chunks, next)) return result_;
                } catch (const std::exception& e) {
                    ws_.release(next.memory);
                    ws_.release(chunks);
                    if (width_ == 2 || !ws_.exhausted(e)) throw;
                    ws_.drain();
                    width_ /= 2;
                    continue;
                }
                ws_.release(level.memory);
                ws_.release(members);
                level = next;
                members = chunks;
                shift_ += uint32_t(__builtin_ctzll(width_));
            }
            if (unread_ && stopped()) return result_;
            bool published = false;
            try {
                return finish(level, members, published);
            } catch (const std::exception& e) {
                const uint64_t rows = shifted(plan_.widest, shift_);
                if (published || rows <= 2 || !ws_.exhausted(e)) throw;
                ws_.drain();
                while (width_ >= rows) width_ /= 2;
            }
        }
    }

  private:
    bool step(int status) {
        if (status && !result_.cuda_status) result_.cuda_status = status;
        return result_.cuda_status != 0;
    }

    bool launched() {
        ++ws_.launches;
        return step(cudaGetLastError());
    }

    // rank_[g] = the big groups before g; big_[b] = big group b.
    bool index() {
        region_union::Scope scope(ws_);
        auto* selected = scope.get<uint64_t>(1);
        return step(tabulate(groups_ + 1, BigFlag{offsets_, groups_}, rank_, ws_)) ||
               step(exclusive_sum(rank_, groups_ + 1, ws_)) ||
               step(select_if(cuda::counting_iterator<uint64_t>{0}, groups_, IsBig{offsets_},
                              big_, selected, ws_));
    }

    region_union::Output input() const {
        return {const_cast<uint8_t*>(in_.states),           const_cast<uint8_t*>(in_.families),
                const_cast<uint8_t*>(in_.dimensions),       const_cast<uint64_t*>(in_.row_parts),
                const_cast<uint64_t*>(in_.part_rings),
                const_cast<uint64_t*>(in_.ring_coordinates), const_cast<double*>(in_.coordinates)};
    }

    // The big groups' members gathered into `level`, each group's in STR
    // order; members = each big group's first row in it.
    bool order(region_union::detail::Piece& level, uint64_t*& members) {
        const uint64_t count = plan_.big, rows = plan_.rows[0];
        members = static_cast<uint64_t*>(ws_.allocate((count + 1) * sizeof(uint64_t)));
        if (step(tabulate(count + 1, BigRows{offsets_, big_, count, 0}, members, ws_)) ||
            step(exclusive_sum(members, count + 1, ws_)))
            return true;
        region_union::Scope scope(ws_);
        auto* source = scope.get<uint64_t>(rows);
        auto* boxes = scope.get<Box>(rows);
        auto* x = scope.get<double>(rows);
        auto* y = scope.get<double>(rows);
        auto* order = scope.get<uint64_t>(rows);
        if (step(tabulate(rows, MemberRow{offsets_, big_, members, count}, source, ws_)))
            return true;
        const auto vertices = cuda::make_transform_iterator(
            cuda::counting_iterator<uint64_t>{0}, VertexBox{in_.coordinates});
        const auto begins = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                          MemberVertex{in_, source, 0});
        const auto ends = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                        MemberVertex{in_, source, 1});
        if (step(cub_call(ws_, [&](void* temp, size_t& bytes) {
                return cub::DeviceSegmentedReduce::Reduce(temp, bytes, vertices, boxes,
                                                          int64_t(rows), begins, ends,
                                                          BoxUnion{}, empty_box(), ws_.stream);
            })))
            return true;
        if (step(tabulate(rows, Centre{boxes, false}, x, ws_)) ||
            step(tabulate(rows, Centre{boxes, true}, y, ws_)) ||
            step(segments::str_order(x, y, members, count, rows, order, ws_)) ||
            step(tabulate(rows, Compose{source, order}, order, ws_)))
            return true;
        level.rows = rows;
        const region_union::Totals totals{plan_.parts, plan_.rings, plan_.vertices};
        region_union::detail::PieceSink(ws_, level, nullptr, nullptr).allocate(totals);
        return step(region_union::detail::gather_rows(input(), order, rows, totals, level.out,
                                                      ws_));
    }

    // `next` = the union of each chunk of width_ rows of `column`, whose big
    // group b holds rows [members[b], members[b + 1]); chunks[b] = b's first
    // chunk.
    bool unite_chunks(const geometry::GeometryColumn& column, const uint64_t* members,
                      uint64_t*& chunks, region_union::detail::Piece& next) {
        const uint64_t count = plan_.big;
        const uint32_t shift = shift_ + uint32_t(__builtin_ctzll(width_));
        const uint64_t total = plan_.rows[shift];
        chunks = static_cast<uint64_t*>(ws_.allocate((count + 1) * sizeof(uint64_t)));
        region_union::Scope scope(ws_);
        if (step(tabulate(count + 1, BigRows{offsets_, big_, count, shift}, chunks, ws_)) ||
            step(exclusive_sum(chunks, count + 1, ws_)))
            return true;
        auto* first = scope.get<uint64_t>(total + 1);
        auto* group = scope.get<uint64_t>(total);
        auto* chunk_lone = lone_ ? scope.get<uint64_t>(total) : nullptr;
        auto* merged = scope.get<uint32_t>(total);
        // Every run but the last drops failing chunks and completes the
        // others; the groups' failures then follow options_.on_failure.
        region_union::Options options = options_;
        options.on_failure = region_union::OnFailure::kDropRows;
        auto* tolerance = options_.tolerance ? scope.get<double>(total) : nullptr;
        auto* decimal_scale = options_.decimal_scale ? scope.get<double>(total) : nullptr;
        options.tolerance = tolerance;
        options.decimal_scale = decimal_scale;
        auto* snap_unit = options_.snap_unit ? scope.get<int32_t>(total) : nullptr;
        options.snap_unit = snap_unit;
        chunk_kernel<<<grid(total + 1), kThreads, 0, ws_.stream>>>(
            members, big_, count, chunks, total, width_,
            GroupInputs{lone_, options_.tolerance, options_.decimal_scale, options_.snap_unit},
            first, group, chunk_lone, tolerance, decimal_scale, snap_unit);
        if (launched()) return true;
        next.rows = total;
        region_union::detail::PieceSink sink(ws_, next, merged, nullptr);
        const auto run = flat(column, first, total, ws_, sink, options, chunk_lone);
        if (step(run.cuda_status)) return true;
        if (run.exceeds_points) {
            result_ = run;
            if (run.exceeding_row < total)
                ws_.download(&result_.exceeding_row, group + run.exceeding_row, sizeof(uint64_t));
            return true;
        }
        if (run.failure == region_union::kNone) return false;
        fail_kernel<<<grid(total), kThreads, 0, ws_.stream>>>(
            merged, group, total, status_, reinterpret_cast<unsigned long long*>(least_));
        if (launched()) return true;
        unread_ = true;
        return step(tabulate(total, Excluded{group, status_, next.out.states}, next.out.states,
                             ws_));
    }

    // Reads the least failure of the levels. Under kStop the call stops
    // there and publishes no row; as in one run, the statuses are those of
    // the checks up to the one it stopped at.
    bool stopped() {
        unread_ = false;
        ws_.download(&least_seen_, least_, sizeof(uint64_t));
        if (options_.on_failure != region_union::OnFailure::kStop) return false;
        name(result_, least_seen_);
        uint32_t* status = sink_.row_status(groups_);
        if (status && !step(cudaMemcpyAsync(status, status_, groups_ * sizeof(uint32_t),
                                            cudaMemcpyDeviceToDevice, ws_.stream)))
            step(region_union::detail::stop_statuses(status, groups_, result_.failed_stage,
                                                     ws_.stream, &ws_.launches));
        return true;
    }

    // The last run: every group's members, a big group's rows of `level`
    // (its rows from members[b]) in place of its members, united into the
    // sink. `published` once the sink's output is allocated.
    region_union::Result finish(const region_union::detail::Piece& level,
                                const uint64_t* members, bool& published) {
        region_union::ScopeWorkspace local(static_cast<Workspace&>(ws_));
        region_union::Scope scope(local);
        const uint64_t rows = in_.rows - plan_.rows[0] + plan_.rows[shift_];
        auto* firsts = scope.get<uint64_t>(groups_ + 1);
        if (step(tabulate(groups_ + 1, FinalRows{offsets_, groups_, shift_}, firsts, local)) ||
            step(exclusive_sum(firsts, groups_ + 1, local)))
            return result_;
        const region_union::Totals totals{in_.parts - plan_.parts + level.totals.parts,
                                          in_.rings - plan_.rings + level.totals.rings,
                                          in_.vertices - plan_.vertices + level.totals.vertices};
        region_union::detail::Piece column;
        column.rows = rows;
        {
            region_union::Scope gathering(local);
            auto* from = gathering.get<region_union::detail::Operand>(rows);
            if (step(tabulate(rows, FinalOperand{offsets_, groups_, rank_, members, firsts}, from,
                              local)))
                return result_;
            const region_union::Output columns[2] = {input(), level.out};
            region_union::detail::ColumnGather gather;
            if (step(region_union::detail::plan_gather(columns, 2, from, rows, gathering, gather)))
                return result_;
            region_union::detail::PieceSink(local, column, nullptr, nullptr).allocate(totals);
            if (step(region_union::detail::write_gather(gather, totals, column.out, local)))
                return result_;
        }
        uint32_t* status = sink_.row_status(groups_);
        region_union::OutputSink& target =
            failed_sink_ && least_seen_ != UINT64_MAX ? *failed_sink_ : sink_;
        region_union::detail::StatusSink statuses(target, status);
        NotedSink sink(statuses, published);
        NotedSink failed(failed_sink_ ? *failed_sink_ : target, published);
        auto result = flat(column_of(column), firsts, groups_, local, sink, options_, lone_,
                           failed_sink_ ? &failed : nullptr);
        if (result.cuda_status || result.exceeds_points || least_seen_ == UINT64_MAX)
            return result;
        if (status) {
            if ((result.cuda_status = tabulate(groups_, LeastStatus{status_, status}, status, local)))
                return result;
        }
        const uint64_t own = result.failure == region_union::kNone
                                 ? UINT64_MAX
                                 : failure_key(result.failed_stage, result.failed_row,
                                               result.failure);
        if (least_seen_ < own) name(result, least_seen_);
        return result;
    }

    static void name(region_union::Result& result, uint64_t key) {
        result.failed_stage = uint32_t(key >> 60);
        result.failed_row = (key >> 4) & kRowBits;
        result.failure = uint32_t(key & 15u);
    }

    geometry::GeometryColumn in_;
    const uint64_t* offsets_;
    uint64_t groups_;
    const Plan& plan_;
    region_union::ScopeWorkspace ws_;
    region_union::OutputSink& sink_;
    region_union::OutputSink* failed_sink_;
    region_union::Options options_;
    const uint64_t* lone_;
    region_union::Result result_;
    // Each run merges width_ rows; the levels so far merged 2^shift_.
    uint64_t width_ = kFanIn;
    uint32_t shift_ = 0;
    // Per group: rank_ as index() writes it; the least status of its failed
    // chunks, kRowOk while none failed. big_: the groups over kFanIn. The
    // least failure key of all, on the device and as last read, and whether
    // a level failed since.
    uint64_t* rank_ = nullptr;
    uint64_t* big_ = nullptr;
    uint32_t* status_ = nullptr;
    uint64_t* least_ = nullptr;
    uint64_t least_seen_ = UINT64_MAX;
    bool unread_ = false;
};

// Every group's members united, floating or as `options` say; a group that
// fails in any run sends the column to `failed_sink` when given.
region_union::Result unite(const geometry::GeometryColumn& in, const uint64_t* offsets,
                           uint64_t groups, Workspace& workspace, region_union::OutputSink& sink,
                           const region_union::Options& options, const uint64_t* lone,
                           region_union::OutputSink* failed_sink = nullptr) {
    Plan plan{};
    if (groups && in.rows > kFanIn) {
        region_union::ScopeWorkspace ws(workspace);
        region_union::Scope scope(ws);
        auto* device = scope.get<Plan>(1);
        region_union::Result failed;
        if ((failed.cuda_status = int(cudaMemsetAsync(device, 0, sizeof(Plan), ws.stream))))
            return failed;
        plan_kernel<<<grid(groups), kThreads, 0, ws.stream>>>(in, offsets, groups, device);
        ++ws.launches;
        if ((failed.cuda_status = int(cudaGetLastError()))) return failed;
        ws.download(&plan, device, sizeof(Plan));
    }
    if (plan.big == 0)
        return flat(in, offsets, groups, workspace, sink, options, lone, failed_sink);
    return Reduction(in, offsets, groups, plan, workspace, sink, options, lone, failed_sink).run();
}

// The column of `sink` with the statuses at `status`, and no areas.
class ColumnSink final : public region_union::OutputSink {
  public:
    ColumnSink(region_union::OutputSink& sink, uint32_t* status) : sink_(sink), status_(status) {}
    region_union::Output allocate(const region_union::Totals& totals) override {
        return sink_.allocate(totals);
    }
    uint32_t* row_status(uint64_t) override { return status_; }

  private:
    region_union::OutputSink& sink_;
    uint32_t* status_;
};

struct Refused {
    const uint32_t* status;
    __device__ bool operator()(uint64_t g) const { return status[g] != region_union::kRowOk; }
};
// Refused group j's member count (0 at j == count, the end of the scan).
struct MemberCount {
    const uint64_t* offsets;
    const uint64_t* refused;
    uint64_t count;
    __device__ uint64_t operator()(uint64_t j) const {
        return j < count ? offsets[refused[j] + 1] - offsets[refused[j]] : 0;
    }
};
// Member i of the refused groups' column: its row in the input column.
struct RefusedMember {
    const uint64_t* offsets;
    const uint64_t* refused;
    const uint64_t* firsts;
    uint64_t count;
    __device__ region_union::detail::Operand operator()(uint64_t i) const {
        const uint64_t j = last_at_most(firsts, count, i);
        return {offsets[refused[j]] + (i - firsts[j]), 0};
    }
};
// Member r's first vertex (members' vertices are consecutive).
struct RowVertex {
    geometry::GeometryColumn in;
    __device__ uint64_t operator()(uint64_t r) const {
        return in.ring_coordinates[in.part_rings[in.row_parts[r]]];
    }
};
// The larger magnitude bits of a vertex's ordinates: they order as the
// magnitudes, and a NaN above infinity (no frame, as the snap rounder's
// own rows: region_union_snap.cu).
struct VertexMagnitude {
    const double* coordinates;
    __device__ uint64_t operator()(uint64_t v) const {
        constexpr uint64_t magnitude = ~(uint64_t(1) << 63);
        const uint64_t x = uint64_t(__double_as_longlong(coordinates[4 * v])) & magnitude;
        const uint64_t y = uint64_t(__double_as_longlong(coordinates[4 * v + 1])) & magnitude;
        return x > y ? x : y;
    }
};
// Member r's magnitude when it contributes to its group's union (a
// nonempty member), else 0: a NULL or EMPTY member's stored vertices do not.
struct Contributing {
    const uint64_t* bits;
    const uint8_t* states;
    __device__ uint64_t operator()(uint64_t r) const { return states[r] == 2 ? bits[r] : 0; }
};
struct Larger {
    __device__ uint64_t operator()(uint64_t a, uint64_t b) const { return a > b ? a : b; }
};
struct FrameUnit {
    const uint64_t* bits;
    __device__ int32_t operator()(uint64_t g) const { return geometry::grid::frame_unit(bits[g]); }
};

}  // namespace

// A group whose floating runs node cleanly keeps them. A group any of whose
// runs fails is united again from its members, every run of it snap-rounded
// on the one grid of its nonempty members' largest |ordinate|
// (Options::snap_unit).
region_union::Result run(const geometry::GeometryColumn& in, const uint64_t* offsets,
                         uint64_t groups, Workspace& workspace, region_union::OutputSink& sink,
                         const region_union::Options& options, const uint64_t* lone) {
    if (options.renode == region_union::Renode::kNone || groups == 0)
        return unite(in, offsets, groups, workspace, sink, options, lone);
    namespace rd = region_union::detail;
    region_union::ScopeWorkspace ws(workspace);
    region_union::Scope scope(ws);
    region_union::Result result;
    auto step = [&](int status) {
        if (status && !result.cuda_status) result.cuda_status = status;
        return result.cuda_status != 0;
    };
    uint32_t* status = sink.row_status(groups);
    if (!status) status = scope.get<uint32_t>(groups);
    rd::Piece floating_rows;
    floating_rows.rows = groups;
    region_union::Options floating = options;
    floating.renode = region_union::Renode::kNone;
    floating.on_failure = region_union::OnFailure::kDropRows;
    // A clean pass is the call: its column is the sink's. One with a
    // failing group is held for the merge.
    ColumnSink clean(sink, status);
    rd::PieceSink held(ws, floating_rows, status, nullptr);
    result = unite(in, offsets, groups, ws, clean, floating, lone, &held);
    if (result.cuda_status || result.exceeds_points || result.failure == region_union::kNone)
        return result;

    // The refused groups' members, gathered with offsets of their own.
    auto* refused = scope.get<uint64_t>(groups);
    auto* word = scope.get<uint64_t>(1);
    uint64_t count = 0, members = 0;
    if (step(select_indices(groups, Refused{status}, refused, word, ws, count))) return result;
    auto* firsts = scope.get<uint64_t>(count + 1);
    if (step(tabulate(count + 1, MemberCount{offsets, refused, count}, firsts, ws)) ||
        step(exclusive_sum(firsts, count + 1, ws, members)))
        return result;
    auto* from = scope.get<rd::Operand>(members);
    if (step(tabulate(members, RefusedMember{offsets, refused, firsts, count}, from, ws)))
        return result;
    const region_union::Output input = {
        const_cast<uint8_t*>(in.states),           const_cast<uint8_t*>(in.families),
        const_cast<uint8_t*>(in.dimensions),       const_cast<uint64_t*>(in.row_parts),
        const_cast<uint64_t*>(in.part_rings),      const_cast<uint64_t*>(in.ring_coordinates),
        const_cast<double*>(in.coordinates)};
    rd::ColumnGather gather;
    if (step(rd::plan_gather(&input, 1, from, members, scope, gather))) return result;
    const region_union::Totals member_totals = rd::gather_totals(gather, ws);
    rd::Piece member_rows;
    member_rows.rows = members;
    const auto member_out =
        rd::PieceSink(ws, member_rows, nullptr, nullptr).allocate(member_totals);
    if (step(rd::write_gather(gather, member_totals, member_out, ws))) return result;
    const geometry::GeometryColumn again = column_of(member_rows);

    // Each refused group's grid, from its contributing members' largest
    // |ordinate|: the largest over each member's vertices, then over the
    // group's nonempty members.
    auto* member_bits = scope.get<uint64_t>(members);
    auto* bits = scope.get<uint64_t>(count);
    auto* unit = scope.get<int32_t>(count);
    const auto magnitudes = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                          VertexMagnitude{again.coordinates});
    const auto vertices = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                        RowVertex{again});
    const auto contributing = cuda::make_transform_iterator(
        cuda::counting_iterator<uint64_t>{0}, Contributing{member_bits, again.states});
    if (step(cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceSegmentedReduce::Reduce(temp, bytes, magnitudes, member_bits,
                                                      int64_t(members), vertices, vertices + 1,
                                                      Larger{}, uint64_t{0}, ws.stream);
        })) ||
        step(cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceSegmentedReduce::Reduce(temp, bytes, contributing, bits,
                                                      int64_t(count), firsts, firsts + 1,
                                                      Larger{}, uint64_t{0}, ws.stream);
        })) ||
        step(tabulate(count, FrameUnit{bits}, unit, ws)))
        return result;

    region_union::Options snapped = options;
    snapped.renode = region_union::Renode::kNone;
    snapped.noder = region_union::Noder::kSnapRounding;
    snapped.snap_unit = unit;
    snapped.tolerance = nullptr;
    snapped.decimal_scale = nullptr;
    auto* again_status = scope.get<uint32_t>(count);
    rd::Piece snapped_rows;
    snapped_rows.rows = count;
    rd::PieceSink snapped_sink(ws, snapped_rows, again_status, nullptr);
    const region_union::Result r = unite(again, firsts, count, ws, snapped_sink, snapped, nullptr);
    result.renoded = count;
    result.ranges += r.ranges;
    result.depth.propagated += r.depth.propagated;
    result.depth.rays += r.depth.rays;
    result.depth.improper += r.depth.improper;
    result.depth.block_rows += r.depth.block_rows;
    const auto group_of = [&](uint64_t j) {
        uint64_t g = UINT64_MAX;
        ws.download(&g, refused + j, sizeof(g));
        return g;
    };
    if (step(r.cuda_status)) return result;
    if (r.exceeds_points) {
        result.failure = region_union::kNone;
        result.failed_row = UINT64_MAX;
        result.failed_stage = 0;
        result.exceeds_points = true;
        result.exceeding_row = r.exceeding_row < count ? group_of(r.exceeding_row) : UINT64_MAX;
        return result;
    }
    result.failure = r.failure;
    result.failed_stage = r.failed_stage;
    result.failed_row = r.failure == region_union::kNone ? UINT64_MAX : group_of(r.failed_row);
    if (step(rd::scatter_status(again_status, refused, count, status, ws.stream, &ws.launches)))
        return result;
    if (options.on_failure == region_union::OnFailure::kStop && r.failure != region_union::kNone) {
        result.family_mask = 0;
        return result;
    }
    result.family_mask |= r.family_mask;
    result.totals = {result.totals.parts + r.totals.parts, result.totals.rings + r.totals.rings,
                     result.totals.vertices + r.totals.vertices};
    step(rd::merge_columns(floating_rows.out, groups, snapped_rows.out, count, refused, nullptr,
                           result.totals, sink.allocate(result.totals), ws));
    return result;
}

int check(const geometry::GeometryColumn& in, const uint64_t* offsets, uint64_t groups,
          uint64_t* control, Workspace& workspace) {
    if (int status = reduce(groups + 1, BadGroupOffset{offsets, groups, in.rows}, control, Least{},
                            UINT64_MAX, workspace))
        return status;
    return reduce(in.rows, BadMember{in}, control + 1, Least{}, UINT64_MAX, workspace);
}

int type_empty(const geometry::GeometryColumn& in, const uint64_t* offsets, uint64_t groups,
               const uint8_t* states, uint8_t* families, uint32_t* family_mask,
               uint32_t* present_mask, Workspace& workspace) {
    if (groups == 0) return 0;
    region_union::ScopeWorkspace ws(workspace);
    region_union::Scope scope(ws);
    auto* ranks = scope.get<uint8_t>(groups);
    const auto members = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                       EmptyRank{in});
    int status = cub_call(ws, [&](void* temp, size_t& bytes) {
        return cub::DeviceSegmentedReduce::Max(temp, bytes, members, ranks, int64_t(groups),
                                               offsets, offsets + 1, ws.stream);
    });
    if (status != 0) return status;
    if ((status = tabulate(groups, Retyped{ranks, families}, families, ws))) return status;
    if ((status = reduce(groups, FamilyBit{families}, family_mask, BitOr{}, 0u, ws))) return status;
    return reduce(groups, PresentFamilyBit{states, families}, present_mask, BitOr{}, 0u, ws);
}

int lone_parts(const geometry::GeometryColumn& in, const uint64_t* offsets, uint64_t groups,
               uint64_t* lone, uint64_t* count, Workspace& workspace) {
    if (groups == 0) return 0;
    region_union::ScopeWorkspace ws(workspace);
    region_union::Scope scope(ws);
    auto* sums = scope.get<Lone>(groups);
    const auto parts = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                     PartLone{in});
    const auto begins = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                      GroupPart{in, offsets});
    int status = cub_call(ws, [&](void* temp, size_t& bytes) {
        return cub::DeviceSegmentedReduce::Reduce(temp, bytes, parts, sums, int64_t(groups),
                                                  begins, begins + 1, LoneSum{}, Lone{0, 0},
                                                  ws.stream);
    });
    if (status != 0) return status;
    if ((status = tabulate(groups, LoneOf{sums}, lone, ws))) return status;
    return reduce(groups, IsLone{sums}, count, Plus{}, uint64_t{0}, ws);
}

int size_lone(const geometry::GeometryColumn& members, const geometry::GeometryColumn& united,
              const uint64_t* lone, uint64_t groups, uint64_t* bases, Workspace& workspace) {
    int status = 0;
    for (int level = 0; level < 3 && status == 0; ++level) {
        uint64_t* sizes = bases + level * (groups + 1);
        status = tabulate(groups + 1, BlockSize{members, united, lone, groups, level}, sizes,
                          workspace);
        if (status == 0)
            status = exclusive_scan(sizes, groups + 1, Plus{}, uint64_t{0}, workspace);
    }
    return status;
}

int place_lone(const geometry::GeometryColumn& members, const geometry::GeometryColumn& united,
               const uint64_t* lone, uint64_t groups, const uint64_t* bases,
               const region_union::Totals& totals, const region_union::Output& out,
               Workspace& workspace) {
    place_rows_kernel<<<grid(groups + 1), kThreads, 0, workspace.stream>>>(members, united, lone,
                                                                            groups, bases, out);
    ++workspace.launches;
    if (int status = int(cudaGetLastError())) return status;
    if (int status = tabulate(totals.parts, PlacedPart{members, united, lone, groups, bases},
                              out.part_rings, workspace))
        return status;
    if (int status = tabulate(totals.rings, PlacedRing{members, united, lone, groups, bases},
                              out.ring_coordinates, workspace))
        return status;
    return tabulate(totals.vertices, PlacedVertex{members, united, lone, groups, bases},
                    reinterpret_cast<Vertex*>(out.coordinates), workspace);
}

}  // namespace cugeo_geometry_cuda::grouped_region_union

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the scalar cascade of grouped_region_union.h: each group's leaves
// (nonempty polygons) in STR order of their shell-box centre sums
// (segments/str_order.cuh), the binary merge tree over that order (a node
// per gap between consecutive leaves, found by descent from the root), and
// its levels run bottom-up through the paired engine, one run per level for
// every group. Pieces of levels h - 1 and h - 2 feed
// level h; two slots alternate, level h's piece replacing level h - 2's once
// level h is packed. Each level's finished roots are gathered into a
// piece of their own, and the output is assembled from those and the leaves
// once, in group order. A level reads its failure word, its roots' count and
// totals and the next level's node count and packed sizes in one download.
// Does not own: merging (region_union.h), the row plumbing that pairs and
// replaces rows (region_union_rows.cuh) or ring boxes (segments/ring_facts.cuh).

#include "grouped_region_union.h"

#include "region_union_rows.cuh"
#include "segments/primitives.cuh"
#include "segments/readback.h"
#include "segments/ring_facts.cuh"
#include "segments/str_order.cuh"
#include "workspace_scope.h"

#include "cugeo/geometry/cuda/api.h"

#include <cub/device/device_for.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cub/device/device_transform.cuh>
#include <cuda/std/algorithm>

namespace cugeo_geometry_cuda::grouped_region_union {
namespace {

using region_union::Output;
using region_union::Totals;
using region_union::Workspace;
using region_union::kRowOk;
using region_union::detail::kGatherColumns;
using region_union::detail::Operand;
using region_union::detail::PairSpan;
using region_union::detail::Piece;
using region_union::detail::PieceSink;
using segments::last_at_most;

// op(i) for every i < n, queued on ws's stream.
template <class Op>
int bulk(uint64_t n, Op op, Workspace& ws) {
    ++ws.primitive_calls;
    return int(cub::DeviceFor::Bulk(int64_t(n), op, ws.stream));
}

// (out[i]...) = op(i) for every i < n, queued on ws's stream.
template <class Op, class... Out>
int tabulate(uint64_t n, Op op, Workspace& ws, Out*... out) {
    ++ws.primitive_calls;
    return int(cub::DeviceTransform::Transform(
        cuda::std::make_tuple(cuda::counting_iterator<uint64_t>{0}), cuda::std::make_tuple(out...),
        int64_t(n), op, cuda::stream_ref{ws.stream}));
}

// A leaf is a nonempty polygon: a part of a nonempty member whose shell has
// a point.
struct IsLeaf {
    geometry::GeometryColumn in;
    __device__ bool operator()(uint64_t p) const {
        const uint64_t shell = in.part_rings[p];
        if (in.part_rings[p + 1] == shell ||
            in.ring_coordinates[shell + 1] == in.ring_coordinates[shell]) return false;
        return in.states[last_at_most(in.row_parts, in.rows + 1, p)] == CUGEO_GEOMETRY_CUDA_NONEMPTY;
    }
};

// Leaf k's group, and a mark on its shell ring.
struct LeafGroup {
    geometry::GeometryColumn in;
    const uint64_t* offsets;
    uint64_t groups;
    const uint64_t* part;
    uint64_t* group;
    uint8_t* wanted;
    __device__ void operator()(uint64_t k) const {
        const uint64_t row = last_at_most(in.row_parts, in.rows + 1, part[k]);
        group[k] = last_at_most(offsets, groups + 1, row);
        wanted[in.part_rings[part[k]]] = 1;
    }
};

// The first leaf of group g or a later group: g's lower bound in the
// ascending leaf groups.
struct FirstLeaf {
    const uint64_t* group;
    uint64_t leaves;
    __device__ uint64_t operator()(uint64_t g) const {
        return uint64_t(cuda::std::lower_bound(group, group + leaves, g) - group);
    }
};

// Leaf k's shell-box centre sums in x and y.
struct Centre {
    geometry::GeometryColumn in;
    const segments::Box* box;
    const uint64_t* part;
    __device__ cuda::std::tuple<double, double> operator()(uint64_t k) const {
        const segments::Box b = box[in.part_rings[part[k]]];
        return {b.min_x + b.max_x, b.min_y + b.max_y};
    }
};

// The binary merge tree of every group over its leaves in STR order: group g
// holds positions [first[g], first[g + 1]); the node over local leaves
// [s, e) (e - s >= 2) merges [s, m) and [m, e) for m = (s + e) / 2 and is
// identified by position first[g] + m. Its level is ceil(log2(e - s)), so its
// children are leaves or nodes of the two levels below it.
struct Tree {
    const uint64_t* first;
    const uint64_t* group;     // per position
    const uint64_t* part;      // per position: the input part of its leaf
    const uint8_t* level;      // per position: its node's level, 0 for a group's first
    const uint64_t* node_row;  // per position: its node's row in its level's piece

    struct Span {
        uint64_t base, n, begin, end;
    };
    __device__ Span node(uint64_t q) const {
        const uint64_t g = group[q], base = first[g], n = first[g + 1] - base, m = q - base;
        uint64_t s = 0, e = n;
        for (;;) {
            const uint64_t mid = s + (e - s) / 2;
            if (m == mid) return {base, n, s, e};
            if (m < mid) e = mid;
            else s = mid;
        }
    }
    __device__ Operand child(uint64_t base, uint64_t s, uint64_t e, unsigned level_of) const {
        if (e - s == 1) return {part[base + s], 0};
        const uint64_t c = base + s + (e - s) / 2;
        return {node_row[c], level[c] + 1u == level_of ? 1u : 2u};
    }
};

__device__ uint8_t ceil_log2(uint64_t n) { return uint8_t(64 - __clzll(n - 1)); }

struct LevelOf {
    Tree tree;
    __device__ uint8_t operator()(uint64_t q) const {
        if (q == tree.first[tree.group[q]]) return 0;
        const auto span = tree.node(q);
        return ceil_log2(span.end - span.begin);
    }
};

struct AtLevel {
    Tree tree;
    const uint32_t* status;
    uint8_t level;
    __device__ bool operator()(uint64_t q) const {
        return tree.level[q] == level && status[tree.group[q]] == kRowOk;
    }
};

// Selected node j's operands and its row in the level's piece, for each
// j < *count of a host bound.
struct Operands {
    Tree tree;
    const uint64_t* nodes;
    const uint64_t* count;
    unsigned level;
    uint64_t* node_row;
    Operand* a;
    Operand* b;
    __device__ void operator()(uint64_t j) const {
        if (j >= *count) return;
        const uint64_t q = nodes[j];
        const auto span = tree.node(q);
        const uint64_t m = q - span.base;
        a[j] = tree.child(span.base, span.begin, m, level);
        b[j] = tree.child(span.base, m, span.end, level);
        node_row[q] = j;
    }
};

// A failed merge j fails its group: the group's status is the least of its
// failures, its output row the NULL row, and *least the least (stage,
// group, reason) of all. Atomic minima rather than a CUB reduce by group:
// only failed merges, which are rare, write, while a reduce would add two
// node-sized arrays and a scatter pass to every level.
struct Failures {
    const uint64_t* group;
    const uint64_t* nodes;
    const uint32_t* merged;
    uint32_t* status;
    unsigned long long* least;
    Operand null_row;
    Operand* from;
    __device__ void operator()(uint64_t j) const {
        const uint32_t s = merged[j];
        if (s == kRowOk) return;
        const uint64_t g = group[nodes[j]];
        atomicMin(status + g, s);
        atomicMin(least, (uint64_t(s >> 8) << 60) | (g << 4) | (s & 15u));
        from[g] = null_row;
    }
};

struct Root {
    Tree tree;
    const uint64_t* nodes;
    const uint32_t* merged;
    __device__ bool operator()(uint64_t j) const {
        const uint64_t q = nodes[j], g = tree.group[q], base = tree.first[g];
        return merged[j] == kRowOk && q - base == (tree.first[g + 1] - base) / 2;
    }
};

struct PartOf {
    const uint64_t* part;
    __device__ uint64_t operator()(uint64_t k) const { return part[k]; }
};

struct RowTotals {
    Output column;
    __device__ Totals operator()(uint64_t row) const {
        const uint64_t p0 = column.row_parts[row], p1 = column.row_parts[row + 1];
        const uint64_t r0 = column.part_rings[p0], r1 = column.part_rings[p1];
        return {p1 - p0, r1 - r0, column.ring_coordinates[r1] - column.ring_coordinates[r0]};
    }
};
struct AddTotals {
    __device__ Totals operator()(const Totals& a, const Totals& b) const {
        return {a.parts + b.parts, a.rings + b.rings, a.vertices + b.vertices};
    }
};
// Node j's totals in its level's piece when it is a finished root, else none.
struct RootTotals {
    Root root;
    Output piece;
    __device__ Totals operator()(uint64_t j) const {
        return root(j) ? RowTotals{piece}(j) : Totals{0, 0, 0};
    }
};
struct ViewTotals {
    Output view;
    __device__ Totals operator()(const Operand& row) const { return RowTotals{view}(row.row); }
};

// The leaf view, for p <= parts + 2: row p < parts is input part p as a
// Polygon; rows parts and parts + 1 are a NULL and an EMPTY Polygon.
struct LeafView {
    uint64_t parts;
    Output view;
    __device__ void operator()(uint64_t p) const {
        view.row_parts[p] = min(p, parts);
        if (p == parts + 2) return;
        view.states[p] = p < parts ? CUGEO_GEOMETRY_CUDA_NONEMPTY : p == parts ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_EMPTY;
        view.families[p] = 3;
        view.dimensions[p] = CUGEO_GEOMETRY_CUDA_XY;
    }
};

// Group g's output row until its root is gathered, a leaf view row: its leaf
// for a group of one, else EMPTY, or NULL without a present member.
struct Start {
    Tree tree;
    const uint8_t* group_state;
    uint64_t parts;
    __device__ Operand operator()(uint64_t g) const {
        const uint64_t first = tree.first[g];
        if (tree.first[g + 1] - first == 1) return {tree.part[first], 0};
        return {group_state[g] ? parts + 1 : parts, 0};
    }
};

// The group of root k < *count of a level, for k under a host bound, reads
// row k of column `column`, that level's gathered roots.
struct Sources {
    Tree tree;
    const uint64_t* nodes;
    const uint64_t* roots;
    const uint64_t* count;
    uint32_t column;
    Operand* from;
    __device__ void operator()(uint64_t k) const {
        if (k < *count) from[tree.group[nodes[roots[k]]]] = {k, column};
    }
};

// The family mask bit of a gathered output row.
struct FamilyBit {
    const Output* table;
    __device__ unsigned operator()(const Operand& row) const {
        return table[row.column].families[row.row] == 6 ? CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON
                                                         : CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON;
    }
};

// The group field of the least failure word: (stage << 60) | (group << 4) |
// reason.
constexpr uint64_t kGroupBits = (uint64_t(1) << 56) - 1;

// Readback words: the least failure key so far, a level's finished roots
// and their totals (before level 1, the single leaves' totals), the next
// level's node count and packed sizes, and the output's family mask.
enum Word : int { kLeast, kRoots, kDone, kNodes = kDone + 3, kPacked, kMask = kPacked + 2 };
static_assert(kMask < segments::Readback::kWords);
// Column 0 of the output's gather is the leaf view, column h level h's roots;
// a group of fewer than 2^64 leaves has at most 64 levels.
static_assert(kGatherColumns > 64);

class Cascade {
  public:
    Cascade(const geometry::GeometryColumn& in, const uint64_t* offsets, uint64_t groups,
            Workspace& ws, region_union::OutputSink& sink, const region_union::Options& options)
        : in_(in), offsets_(offsets), groups_(groups), ws_(ws), scope_(ws_), words_(ws_),
          sink_(sink), options_(options),
          stop_(options.on_failure == region_union::OnFailure::kStop) {
        options_.on_failure = region_union::OnFailure::kDropRows;
        options_.tolerance = options_.decimal_scale = nullptr;
        options_.paired_precision = nullptr;
    }

    region_union::Result run() {
        status_ = sink_.row_status(groups_);
        if (!status_) status_ = scope_.get<uint32_t>(groups_);
        if (step(cudaMemsetAsync(status_, 0xff, groups_ * sizeof(uint32_t), ws_.stream)) ||
            step(words_.fill(kLeast, 1, 0xff)) || plan() || start()) return result_;
        for (unsigned level = 1; nodes_; ++level)
            if (merge_level(level)) break;
        if (result_.cuda_status) return result_;
        if (const uint64_t least = words_[kLeast]; least != UINT64_MAX) {
            result_.failed_stage = uint32_t(least >> 60);
            result_.failed_row = (least >> 4) & kGroupBits;
            result_.failure = uint32_t(least & 15u);
        }
        if (result_.exceeds_points || (stop_ && result_.failure != region_union::kNone))
            return result_;
        return finish();
    }

  private:
    bool step(int status) {
        if (status && !result_.cuda_status) result_.cuda_status = status;
        return result_.cuda_status != 0;
    }

    Piece& slot(unsigned level) { return pieces_[level % 2]; }

    bool plan() {
        auto* group_state = scope_.get<uint8_t>(groups_);
        if (groups_ && step(segments::cub_call(ws_, [&](void* temp, size_t& bytes) {
                return cub::DeviceSegmentedReduce::Max(temp, bytes, in_.states, group_state,
                    int64_t(groups_), offsets_, offsets_ + 1, ws_.stream);
            }))) return true;
        group_state_ = group_state;
        region_union::Scope plan(ws_);
        auto* leaf_part = plan.get<uint64_t>(in_.parts);
        if (step(segments::select_indices(in_.parts, IsLeaf{in_}, leaf_part, words_.word(kNodes),
                                          ws_, leaves_))) return true;
        auto* wanted = plan.get<uint8_t>(in_.rings);
        auto* group = scope_.get<uint64_t>(leaves_);
        auto* first = scope_.get<uint64_t>(groups_ + 1);
        if (step(cudaMemsetAsync(wanted, 0, in_.rings, ws_.stream))) return true;
        if (step(bulk(leaves_, LeafGroup{in_, offsets_, groups_, leaf_part, group, wanted}, ws_)))
            return true;
        if (step(cub::DeviceTransform::Transform(cuda::counting_iterator<uint64_t>{0}, first,
                int64_t(groups_ + 1), FirstLeaf{group, leaves_}, cuda::stream_ref{ws_.stream})))
            return true;
        ++ws_.primitive_calls;
        auto* part = scope_.get<uint64_t>(leaves_);
        auto* level = scope_.get<uint8_t>(leaves_);
        auto* node_row = scope_.get<uint64_t>(leaves_);
        tree_ = {first, group, part, level, node_row};
        if (!leaves_) return false;
        segments::RingFacts facts;
        const segments::RingColumn column{in_.coordinates, in_.ring_coordinates, in_.rings, 4};
        if (step(segments::ring_chunks(column, wanted, facts, ws_, &ws_.launches))) return true;
        facts.chunks = in_.vertices / segments::kChunkPoints + in_.rings;
        if (step(segments::ring_chunk_facts(column, segments::empty_box(), facts, ws_,
                                            &ws_.launches, segments::Extent::kBoxes)))
            return true;
        auto* x = plan.get<double>(leaves_);
        auto* y = plan.get<double>(leaves_);
        if (step(tabulate(leaves_, Centre{in_, facts.box, leaf_part}, ws_, x, y))) return true;
        segments::release(facts, ws_);
        auto* order = plan.get<uint64_t>(leaves_);
        if (step(segments::str_order(x, y, first, groups_, leaves_, order, ws_))) return true;
        if (step(cub::DeviceTransform::Transform(order, part, int64_t(leaves_),
                PartOf{leaf_part}, cuda::stream_ref{ws_.stream}))) return true;
        ++ws_.primitive_calls;
        if (step(cub::DeviceTransform::Transform(cuda::counting_iterator<uint64_t>{0}, level,
                int64_t(leaves_), LevelOf{tree_}, cuda::stream_ref{ws_.stream}))) return true;
        ++ws_.primitive_calls;
        return false;
    }

    // The leaf view, each group's output row until its root is gathered and
    // level 1's sizes; one read gives these with the single leaves' totals. A
    // level has at most leaves_ / 2 nodes, and at most as many as the level
    // below: level 1's cover two leaves each, and a node of level h + 1 has a
    // distinct child of level h in the same group.
    bool start() {
        const uint64_t parts = in_.parts;
        auto* rows = scope_.get<uint8_t>(3 * (parts + 2));
        view_ = {rows, rows + parts + 2, rows + 2 * (parts + 2), scope_.get<uint64_t>(parts + 3),
                 const_cast<uint64_t*>(in_.part_rings), const_cast<uint64_t*>(in_.ring_coordinates),
                 const_cast<double*>(in_.coordinates)};
        if (step(bulk(parts + 3, LeafView{parts, view_}, ws_))) return true;
        from_ = scope_.get<Operand>(groups_);
        if (step(cub::DeviceTransform::Transform(cuda::counting_iterator<uint64_t>{0}, from_,
                int64_t(groups_), Start{tree_, group_state_, parts},
                cuda::stream_ref{ws_.stream}))) return true;
        ++ws_.primitive_calls;
        if (step(segments::cub_call(ws_, [&](void* temp, size_t& bytes) {
                return cub::DeviceReduce::TransformReduce(temp, bytes, from_, done(),
                    int64_t(groups_), AddTotals{}, ViewTotals{view_}, Totals{0, 0, 0},
                    ws_.stream);
            }))) return true;
        if (prepare(1, leaves_ / 2)) return true;
        words_.fetch();
        total_ = {words_[kDone], words_[kDone + 1], words_[kDone + 2]};
        next();
        return false;
    }

    Totals* done() { return reinterpret_cast<Totals*>(words_.word(kDone)); }
    template <class T>
    T* get(uint64_t n) { return static_cast<T*>(ws_.allocate((n ? n : 1) * sizeof(T))); }

    void next() {
        nodes_ = words_[kNodes];
        packed_ = {words_[kPacked], words_[kPacked + 1]};
    }

    // Queues level `level`'s nodes (at most `bound`), their operands and their
    // packed sizes, which the next read gives.
    bool prepare(unsigned level, uint64_t bound) {
        auto* count = words_.word(kNodes);
        nodes_at_ = get<uint64_t>(bound);
        a_ = get<Operand>(bound);
        b_ = get<Operand>(bound);
        spans_ = get<PairSpan>(bound + 1);
        if (step(segments::select_indices(leaves_, AtLevel{tree_, status_, uint8_t(level)},
                                          nodes_at_, count, ws_))) return true;
        if (step(bulk(bound, Operands{tree_, nodes_at_, count, level,
                                     const_cast<uint64_t*>(tree_.node_row), a_, b_}, ws_)))
            return true;
        const Output columns[] = {view_, slot(level - 1).out,
                                  level > 1 ? slot(level - 2).out : Output{}};
        return step(region_union::detail::pair_sizes(columns, 3, a_, b_, count, bound, spans_,
            reinterpret_cast<PairSpan*>(words_.word(kPacked)), ws_));
    }

    // Level `level`: merges the nodes_ nodes the last read sized, gathers the
    // level's finished roots and queues the next level's sizes.
    bool merge_level(unsigned level) {
        region_union::Scope scope(ws_);
        const Output columns[] = {view_, slot(level - 1).out,
                                  level > 1 ? slot(level - 2).out : Output{}};
        region_union::Curves curves{};
        region_union::Selection selection{};
        if (step(region_union::detail::pack_pairs(columns, 3, a_, b_, nodes_, spans_, packed_,
                                                  scope, curves, selection))) return true;
        Piece& piece = slot(level);
        for (void* packed : {static_cast<void*>(a_), static_cast<void*>(b_),
                             static_cast<void*>(spans_), piece.memory}) ws_.release(packed);
        piece = {};
        piece.rows = nodes_;
        auto* merged = scope.get<uint32_t>(nodes_);
        auto* roots = scope.get<uint64_t>(nodes_);
        PieceSink sink(ws_, piece, merged, nullptr);
        const auto run = region_union::run(curves, selection, ws_, sink, nullptr, options_);
        if (account(run)) return true;
        if (step(bulk(nodes_, Failures{tree_.group, nodes_at_, merged, status_,
                reinterpret_cast<unsigned long long*>(words_.word(kLeast)), Operand{in_.parts, 0},
                from_}, ws_))) return true;
        const Root root{tree_, nodes_at_, merged};
        if (step(segments::select_indices(nodes_, root, roots, words_.word(kRoots), ws_)) ||
            step(segments::cub_call(ws_, [&](void* temp, size_t& bytes) {
                return cub::DeviceReduce::TransformReduce(temp, bytes,
                    cuda::counting_iterator<uint64_t>{0}, done(), int64_t(nodes_), AddTotals{},
                    RootTotals{root, piece.out}, Totals{0, 0, 0}, ws_.stream);
            }))) return true;
        if (step(bulk(nodes_, Sources{tree_, nodes_at_, roots, words_.word(kRoots), level, from_},
                      ws_))) return true;
        ws_.release(nodes_at_);
        if (prepare(level + 1, nodes_)) return true;
        words_.fetch();
        if (words_[kLeast] != UINT64_MAX && stop_) return true;
        if (gather(level, roots)) return true;
        next();
        return false;
    }

    // Level `level`'s finished roots, rows roots[k] of its piece as the last
    // read counted them, into a piece of their own.
    bool gather(unsigned level, const uint64_t* roots) {
        const uint64_t count = words_[kRoots];
        if (!count) return false;
        const Totals totals{words_[kDone], words_[kDone + 1], words_[kDone + 2]};
        Piece& done = done_[level];
        done.rows = count;
        PieceSink(ws_, done, nullptr, nullptr).allocate(totals);
        total_ = {total_.parts + totals.parts, total_.rings + totals.rings,
                  total_.vertices + totals.vertices};
        return step(region_union::detail::gather_rows(slot(level).out, roots, count, totals,
                                                      done.out, ws_));
    }

    bool account(const region_union::Result& run) {
        result_.ranges += run.ranges;
        result_.renoded += run.renoded;
        result_.depth.propagated += run.depth.propagated;
        result_.depth.rays += run.depth.rays;
        result_.depth.improper += run.depth.improper;
        result_.depth.block_rows += run.depth.block_rows;
        if (step(run.cuda_status)) return true;
        if (!run.exceeds_points) return false;
        uint64_t q = 0;
        ws_.download(&q, nodes_at_ + run.exceeding_row, sizeof q);
        result_.exceeds_points = true;
        ws_.download(&result_.exceeding_row, tree_.group + q, sizeof q);
        return true;
    }

    // Every scratch allocation precedes the sink's output.
    region_union::Result finish() {
        Output columns[kGatherColumns];
        columns[0] = view_;
        for (unsigned c = 1; c < kGatherColumns; ++c) columns[c] = done_[c].out;
        region_union::Scope scope(ws_);
        region_union::detail::ColumnGather gather;
        auto* mask = reinterpret_cast<unsigned*>(words_.word(kMask));
        if (step(region_union::detail::plan_gather(columns, kGatherColumns, from_, groups_, scope,
                                                   gather)) ||
            step(segments::cub_call(ws_, [&](void* temp, size_t& bytes) {
                return cub::DeviceReduce::TransformReduce(temp, bytes, from_, mask,
                    int64_t(groups_), cuda::std::bit_or<unsigned>{}, FamilyBit{gather.table}, 0u,
                    ws_.stream);
            }))) return result_;
        ws_.download(&result_.family_mask, mask, sizeof(unsigned));
        result_.totals = total_;
        step(region_union::detail::write_gather(gather, total_, sink_.allocate(total_), ws_));
        return result_;
    }

    const geometry::GeometryColumn& in_;
    const uint64_t* offsets_;
    uint64_t groups_;
    region_union::ScopeWorkspace ws_;
    region_union::Scope scope_;
    segments::Readback words_;
    region_union::OutputSink& sink_;
    region_union::Options options_;
    bool stop_;
    region_union::Result result_;
    uint32_t* status_ = nullptr;
    const uint8_t* group_state_ = nullptr;
    uint64_t leaves_ = 0;
    Tree tree_{};
    Output view_{};
    Operand* from_ = nullptr;  // per group: its output row's column and row
    // The prepared level's nodes, their operands and packed spans.
    uint64_t* nodes_at_ = nullptr;
    Operand* a_ = nullptr;
    Operand* b_ = nullptr;
    PairSpan* spans_ = nullptr;
    uint64_t nodes_ = 0;    // the current level's node count
    PairSpan packed_{};     // and packed totals
    Totals total_{};        // the output's totals
    Piece pieces_[2];       // level h's piece in slot h % 2
    Piece done_[kGatherColumns];  // done_[h]: level h's finished roots
};

}  // namespace

region_union::Result run_cascade(const geometry::GeometryColumn& members,
                                 const uint64_t* offsets, uint64_t groups, Workspace& workspace,
                                 region_union::OutputSink& sink,
                                 const region_union::Options& options) {
    return Cascade(members, offsets, groups, workspace, sink, options).run();
}

}  // namespace cugeo_geometry_cuda::grouped_region_union

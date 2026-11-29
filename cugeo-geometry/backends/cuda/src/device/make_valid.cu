// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the sequence of a MakeValid run (make_valid.h): the row plans and
// the subjects' rings and curves; the noding of the curves (the reference's
// crossings), their coincident copies and certification; the validity check
// from the noded arrangement; then, for the rows it rejects, the repair
// rounds (each links the edges a row has left, deletes their bridges and
// builds an area, until a row builds none), the even-odd fill of the edges
// the rounds removed (the symmetric difference of their areas) by the
// region union, the edges left and the collapsed points; and the WKB rows.
// Refusals stop the run at the first pass that finds one, naming the lowest
// row it refuses.
// Does not own: the passes (make_valid_subjects.cu, make_valid_edges.cu,
// make_valid_validity.cu, make_valid_rounds.cu, make_valid_results.cu,
// make_valid_wkb.cu), noding (region_union_noder.cuh) or the region union.
#include "make_valid_internal.cuh"

#include "region_union_noder.cuh"

#include <cub/device/device_transform.cuh>
#include <cuda/iterator>
#include <cuda/std/functional>

namespace cugeo_geometry_cuda::make_valid {
namespace detail {
namespace {

using segments::thread_count;
using segments::thread_index;

// The segment index's positions are 31-bit (region_union::Options::max_points).
constexpr uint64_t kMaxPoints = (uint64_t(1) << 31) - 1;

__global__ void fold_failure_kernel(const uint64_t* word, const uint64_t* subject_row,
                                    uint64_t* refusal) {
    if (thread_index() != 0) return;
    const uint64_t w = *word;
    if (w != kNone64) refuse(refusal, subject_row[w >> 4], kNoding);
}

// The validity arrangement links every edge, so an edge with one face on
// both sides closes a minimal ring of 3 points (kCollapsedRing). Every
// edge of a ring that traverses no edge twice lies on that ring's cycle;
// only coincident copies, already kCopies, leave such an edge. Every other
// failure refuses its row.
__global__ void validity_failures_kernel(uint64_t subjects, const uint32_t* row_status,
                                         const uint32_t* invalid, const uint64_t* subject_row,
                                         uint64_t* refusal) {
    for (uint64_t j = thread_index(); j < subjects; j += thread_count()) {
        const uint32_t status = row_status[j];
        if (status == region_union::kRowOk) continue;
        if ((status & 0xffu) == region_union::kCollapsedRing && (invalid[j] & kCopies)) continue;
        refuse(refusal, subject_row[j], kNoding);
    }
}

// The row of the first line whose points reach past `limit`.
__global__ void exceeding_kernel(Lines lines, uint64_t limit, const uint64_t* subject_row,
                                 uint64_t* refusal) {
    if (thread_index() != 0) return;
    const uint64_t lo = segments::first_at_least(
        0, lines.lines, limit + 1, [&](uint64_t i) { return lines.line_points[i + 1]; });
    if (lo < lines.lines) refuse(refusal, subject_row[lines.row_of(lo)], kPoints);
}

struct IsRepair {
    const uint32_t* invalid;
    __device__ bool operator()(uint64_t j) const { return invalid[j] != 0; }
};

__global__ void repairs_kernel(Repairs repairs, uint8_t* active) {
    for (uint64_t r = thread_index(); r < repairs.count; r += thread_count()) {
        const uint64_t j = repairs.subject[r];
        repairs.repair_of[j] = r;
        repairs.null[r] = 0;
        active[j] = 1;
    }
}

// The edges a round links: those left of the rows still building areas.
struct RoundEdge {
    const uint32_t* removed;
    const uint8_t* active;
    Lines lines;
    __device__ bool operator()(uint64_t e) const {
        return removed[e] == 0 && active[lines.row_of(e)];
    }
};

__global__ void pair_positions_kernel(const uint64_t* edges, uint64_t count, uint64_t* positions) {
    for (uint64_t k = thread_index(); k < count; k += thread_count()) {
        positions[2 * k] = 2 * edges[k];
        positions[2 * k + 1] = 2 * edges[k] + 1;
    }
}

struct Unbridged {
    const uint8_t* bridge;
    __device__ bool operator()(uint64_t i) const { return !bridge[i]; }
};

__global__ void kept_positions_kernel(const uint64_t* pairs, uint64_t count,
                                      const uint64_t* positions, uint64_t* out) {
    for (uint64_t k = thread_index(); k < count; k += thread_count()) {
        out[2 * k] = positions[2 * pairs[k]];
        out[2 * k + 1] = positions[2 * pairs[k] + 1];
    }
}

// A round links its edges once to find their bridges; the rings of that
// linking are the round's own only when it has none. A dangle closes a
// minimal ring of 3 points there, so its failures count only then.
__global__ void merge_failures_kernel(uint64_t subjects, Failures from, Failures to) {
    for (uint64_t j = thread_index(); j < subjects; j += thread_count()) {
        const uint32_t status = from.row_status[j];
        if (status == region_union::kRowOk) continue;
        atomicMin(to.row_status + j, status);
        atomicMin(reinterpret_cast<unsigned long long*>(to.word),
                  static_cast<unsigned long long>((j << 4) | (status & 0xffu)));
    }
}

// A row that built no area is done; one whose cut edges hold its first
// coordinate as a point and built an area is NULL (the reference's difference of a
// mixed-dimension collection throws).
__global__ void advance_kernel(uint64_t subjects, const uint8_t* faces, const uint8_t* cut_point,
                               const uint64_t* repair_of, uint8_t* active, uint8_t* null_repair) {
    for (uint64_t j = thread_index(); j < subjects; j += thread_count()) {
        if (!active[j]) continue;
        if (!faces[j]) {
            active[j] = 0;
        } else if (cut_point[j]) {
            null_repair[repair_of[j]] = 1;
            active[j] = 0;
        }
    }
}

class AreaSink final : public region_union::OutputSink {
  public:
    AreaSink(Scope& keep, uint64_t rows) : keep_(keep), rows_(rows) {}
    region_union::Output allocate(const region_union::Totals& totals) override {
        output = {keep_.get<uint8_t>(rows_),
                  keep_.get<uint8_t>(rows_),
                  keep_.get<uint8_t>(rows_),
                  keep_.get<uint64_t>(rows_ + 1),
                  keep_.get<uint64_t>(totals.parts + 1),
                  keep_.get<uint64_t>(totals.rings + 1),
                  keep_.get<double>(4 * totals.vertices)};
        return output;
    }
    region_union::Output output{};

  private:
    Scope& keep_;
    uint64_t rows_;
};

int memset_async(void* p, int value, uint64_t bytes, cudaStream_t stream) {
    return bytes ? int(cudaMemsetAsync(p, value, bytes, stream)) : 0;
}

}  // namespace
}  // namespace detail

using namespace detail;

struct Run::State {
    State(const Request& r, Workspace& w) : request(r), ws(w), keep(w) {}
    Request request;
    Workspace& ws;
    Scope keep;
    Outcome outcome{};
    uint64_t* refusal = nullptr;
    WkbSources sources{};
    uint64_t* offsets = nullptr;

    // Reads the refusal word: true (and the outcome names it) when a row
    // was refused.
    bool refused() {
        uint64_t word = kNone64;
        ws.download(&word, refusal, sizeof(word));
        if (word == kNone64) return false;
        outcome.refused_row = word >> 4;
        outcome.refusal = uint32_t(word & 15);
        return true;
    }
    int execute();
    int repair(const SubjectRings& rings, const Subjects& subjects, const Edges& edges,
               const int8_t* forward, Failures failures);
};

#define MV_CHECK(call)                \
    do {                              \
        if (int s_ = (call)) return s_; \
    } while (0)

int Run::State::execute() {
    const auto stream = ws.stream;
    const uint64_t n = request.count;
    refusal = keep.get<uint64_t>(1);
    MV_CHECK(memset_async(refusal, 0xff, sizeof(uint64_t), stream));
    auto* plans = keep.get<RowPlan>(n);
    auto* ring_offsets = keep.get<uint64_t>(n + 1);
    MV_CHECK(plan_rows(request, plans, ring_offsets, stream, &ws.launches));
    uint64_t ring_total = 0;
    MV_CHECK(exclusive_sum(ring_offsets, n + 1, ws, ring_total));

    Subjects subjects;
    subjects.row = keep.get<uint64_t>(n);
    MV_CHECK(plan_subjects(plans, n, subjects.row, subjects.count, ws));
    const uint64_t S = subjects.count;
    subjects.rings = keep.get<uint64_t>(S + 1);
    MV_CHECK(number_subjects(plans, ring_offsets, n, S, subjects.row, subjects.rings, stream,
                             &ws.launches));
    subjects.polygon_base = keep.get<uint64_t>(S + 1);
    MV_CHECK(count_polygons(request, plans, subjects, subjects.polygon_base, stream,
                            &ws.launches));
    MV_CHECK(exclusive_sum(subjects.polygon_base, S + 1, ws, subjects.polygons));
    subjects.first = keep.get<Point>(S);
    subjects.first_collapsed = keep.get<uint8_t>(S);
    subjects.invalid = keep.get<uint32_t>(S);
    subjects.cut_point = keep.get<uint8_t>(S);
    MV_CHECK(memset_async(subjects.invalid, 0, S * sizeof(uint32_t), stream));
    MV_CHECK(memset_async(subjects.cut_point, 0, S, stream));

    SubjectRings rings;
    rings.count = ring_total;
    rings.subject = keep.get<uint64_t>(ring_total);
    rings.column_ring = keep.get<uint64_t>(ring_total);
    rings.polygon = keep.get<uint64_t>(ring_total);
    rings.shell = keep.get<uint8_t>(ring_total);
    rings.points = keep.get<uint64_t>(ring_total + 1);
    rings.ccw = keep.get<uint8_t>(ring_total);
    rings.curve_of = keep.get<uint64_t>(ring_total);
    MV_CHECK(describe_rings(request, plans, subjects, rings, refusal, stream, &ws.launches));
    if (refused()) return 0;

    sources.count = n;
    sources.plans = plans;
    sources.column = request.column;
    sources.invalid = subjects.invalid;
    sources.cut_point = subjects.cut_point;
    sources.first = subjects.first;
    Edges edges;
    if (S) {
        Lines curves{};
        uint64_t* curve_ring = nullptr;
        MV_CHECK(write_curves(request, rings, subjects, keep, curves, curve_ring, ws));
        if (curves.points > kMaxPoints) {
            exceeding_kernel<<<1, 1, 0, stream>>>(curves, kMaxPoints, subjects.row, refusal);
            ++ws.launches;
            MV_CHECK(int(cudaGetLastError()));
            refused();
            return 0;
        }
        if (curves.lines) {
            auto* proper = keep.get<uint8_t>(curves.lines);
            MV_CHECK(memset_async(proper, 0, curves.lines, stream));
            region_union::Options noding;
            noding.chunk_pairs = request.chunk_pairs;
            const region_union::detail::FloatingNoder noder(noding,
                                                            geometry::planar::Crossing::kExtended);
            region_union::detail::NodedEdges noded;
            MV_CHECK(noder.node(curves, {}, keep, noded, proper));
            MV_CHECK(mark_crossings(curves, proper, subjects.invalid, stream, &ws.launches));
            auto* copy_of = keep.get<uint64_t>(noded.runs.lines);
            MV_CHECK(find_copies(noded.runs, noded.run_curve, subjects, copy_of, refusal, ws));
            MV_CHECK(build_edges(noded.runs, noded.run_curve, copy_of, S, keep, edges, ws));
            if (edges.lines.points > kMaxPoints) {
                exceeding_kernel<<<1, 1, 0, stream>>>(edges.lines, kMaxPoints, subjects.row,
                                                      refusal);
                ++ws.launches;
                MV_CHECK(int(cudaGetLastError()));
                refused();
                return 0;
            }
            MV_CHECK(certify_edges(curves, edges, subjects, request.chunk_pairs, refusal, ws));
        } else {
            auto* zeros = keep.get<uint64_t>(S + 1);
            MV_CHECK(memset_async(zeros, 0, (S + 1) * sizeof(uint64_t), stream));
            edges.lines = {nullptr, zeros, zeros, nullptr, S, 0, 0};
            edges.directed = edges.lines;
        }
        MV_CHECK(find_cut_points(edges, subjects, stream, &ws.launches));
        if (refused()) return 0;

        const uint64_t directed = 2 * edges.count;
        auto* forward = keep.get<int8_t>(directed);
        MV_CHECK(memset_async(forward, 1, directed, stream));
        auto* row_status = keep.get<uint32_t>(S);
        auto* failure_word = keep.get<uint64_t>(1);
        MV_CHECK(memset_async(row_status, 0xff, S * sizeof(uint32_t), stream));
        MV_CHECK(memset_async(failure_word, 0xff, sizeof(uint64_t), stream));
        const Failures failures{failure_word, row_status, 1};
        if (directed) {
            Scope arrangement_scope(ws);
            auto* positions = arrangement_scope.get<uint64_t>(directed);
            MV_CHECK(cub::DeviceTransform::Transform(cuda::counting_iterator<uint64_t>{0},
                                                     positions, int64_t(directed),
                                                     cuda::std::identity{},
                                                     cuda::stream_ref{stream}));
            ++ws.primitive_calls;
            RoundRings all;
            End* star = nullptr;
            MV_CHECK(link_rings(edges, positions, directed, forward, failures, arrangement_scope,
                                all, ws, &star));
            auto* star_at = arrangement_scope.get<uint64_t>(directed);
            MV_CHECK(star_positions(star, directed, star_at, stream, &ws.launches));
            const Arrangement arrangement{directed,      star,          star_at,
                                          all.min_label, all.ring_of_label, all.ring_count,
                                          all.rings};
            MV_CHECK(check_validity(request, rings, curves, curve_ring, edges, arrangement,
                                    subjects, ws));
            validity_failures_kernel<<<grid(S), kThreads, 0, stream>>>(
                S, row_status, subjects.invalid, subjects.row, refusal);
            ++ws.launches;
            MV_CHECK(int(cudaGetLastError()));
            if (refused()) return 0;
            MV_CHECK(memset_async(row_status, 0xff, S * sizeof(uint32_t), stream));
            MV_CHECK(memset_async(failure_word, 0xff, sizeof(uint64_t), stream));
        }
        MV_CHECK(repair(rings, subjects, edges, forward, failures));
        if (outcome.refusal != kNoRefusal) return 0;
    }
    outcome.subjects = S;
    outcome.edges = edges.count;
    sources.edges = edges.lines;

    offsets = keep.get<uint64_t>(n + 1);
    auto* family_mask = keep.get<uint32_t>(1);
    MV_CHECK(memset_async(family_mask, 0, sizeof(uint32_t), stream));
    MV_CHECK(wkb_sizes(sources, offsets, family_mask, stream, &ws.launches));
    MV_CHECK(exclusive_sum(offsets, n + 1, ws, outcome.payload_bytes));
    ws.download(&outcome.family_mask, family_mask, sizeof(uint32_t));
    return 0;
}

int Run::State::repair(const SubjectRings& rings, const Subjects& subjects, const Edges& edges,
                       const int8_t* forward, Failures failures) {
    const auto stream = ws.stream;
    const uint64_t S = subjects.count;
    Repairs repairs;
    repairs.subject = keep.get<uint64_t>(S);
    {
        Scope scope(ws);
        auto* selected = scope.get<uint64_t>(1);
        MV_CHECK(segments::select_indices(S, IsRepair{subjects.invalid}, repairs.subject,
                                          selected, ws, repairs.count));
    }
    const uint64_t R = repairs.count;
    outcome.repaired = R;
    repairs.repair_of = keep.get<uint64_t>(S);
    repairs.null = keep.get<uint8_t>(R);
    MV_CHECK(memset_async(repairs.repair_of, 0xff, S * sizeof(uint64_t), stream));
    sources.repair_of = repairs.repair_of;
    sources.repaired_subject = repairs.subject;
    sources.null_repair = repairs.null;
    if (!R) return 0;
    auto* active = keep.get<uint8_t>(S);
    auto* faces = keep.get<uint8_t>(S);
    auto* removed = keep.get<uint32_t>(edges.count);
    MV_CHECK(memset_async(active, 0, S, stream));
    MV_CHECK(memset_async(removed, 0, edges.count * sizeof(uint32_t), stream));
    repairs_kernel<<<grid(R), kThreads, 0, stream>>>(repairs, active);
    ++ws.launches;

    uint32_t round = 0;
    while (edges.count) {
        Scope scope(ws);
        auto* selected = scope.get<uint64_t>(1);
        auto* list = scope.get<uint64_t>(edges.count);
        uint64_t pairs = 0;
        MV_CHECK(segments::select_indices(edges.count, RoundEdge{removed, active, edges.lines},
                                          list, selected, ws, pairs));
        if (!pairs) break;
        ++round;
        auto* positions = scope.get<uint64_t>(2 * pairs);
        pair_positions_kernel<<<grid(pairs), kThreads, 0, stream>>>(list, pairs, positions);
        ++ws.launches;
        auto* probe_word = scope.get<uint64_t>(1);
        auto* probe_status = scope.get<uint32_t>(S);
        MV_CHECK(memset_async(probe_word, 0xff, sizeof(uint64_t), stream));
        MV_CHECK(memset_async(probe_status, 0xff, S * sizeof(uint32_t), stream));
        const Failures probe{probe_word, probe_status, failures.stage};
        RoundRings linked;
        MV_CHECK(link_rings(edges, positions, 2 * pairs, forward, probe, scope, linked, ws));
        auto* bridge = scope.get<uint8_t>(pairs);
        MV_CHECK(mark_bridges(linked, bridge, stream, &ws.launches));
        auto* kept_pairs = scope.get<uint64_t>(pairs);
        uint64_t kept = 0;
        MV_CHECK(segments::select_indices(pairs, Unbridged{bridge}, kept_pairs, selected, ws,
                                          kept));
        if (kept != pairs) {
            auto* kept_positions = scope.get<uint64_t>(2 * kept);
            if (kept) {
                kept_positions_kernel<<<grid(kept), kThreads, 0, stream>>>(kept_pairs, kept,
                                                                           positions,
                                                                           kept_positions);
                ++ws.launches;
            }
            MV_CHECK(link_rings(edges, kept_positions, 2 * kept, forward, failures, scope, linked,
                                ws));
        } else {
            merge_failures_kernel<<<grid(S), kThreads, 0, stream>>>(S, probe, failures);
            ++ws.launches;
        }
        MV_CHECK(memset_async(faces, 0, S, stream));
        MV_CHECK(build_area(edges, linked, round, S, request.chunk_pairs, removed, faces, ws));
        advance_kernel<<<grid(S), kThreads, 0, stream>>>(S, faces, subjects.cut_point,
                                                         repairs.repair_of, active, repairs.null);
        ++ws.launches;
        MV_CHECK(int(cudaGetLastError()));
    }
    outcome.iterations = round;
    fold_failure_kernel<<<1, 1, 0, stream>>>(failures.word, subjects.row, refusal);
    ++ws.launches;
    MV_CHECK(int(cudaGetLastError()));
    if (refused()) return 0;

    region_union::Curves area{};
    MV_CHECK(area_curves(edges, removed, repairs, keep, area, ws));
    AreaSink sink(keep, R);
    if (area.curves) {
        region_union::Options options;
        options.ordering = region_union::OrderingPolicy::kReferenceOrder;
        options.chunk_pairs = request.chunk_pairs;
        region_union::Selection selection;
        selection.rule.odd = true;
        const auto result = region_union::run(area, selection, ws, sink, nullptr, options);
        if (result.cuda_status) return result.cuda_status;
        if (result.exceeds_points || result.failure != region_union::kNone) {
            const uint64_t r =
                result.exceeds_points ? result.exceeding_row : result.failed_row;
            uint64_t subject = 0, row = 0;
            ws.download(&subject, repairs.subject + r, sizeof(subject));
            ws.download(&row, subjects.row + subject, sizeof(row));
            outcome.refused_row = row;
            outcome.refusal = result.exceeds_points ? kPoints : kNoding;
            return 0;
        }
    } else {
        sink.output.row_parts = keep.get<uint64_t>(R + 1);
        MV_CHECK(memset_async(sink.output.row_parts, 0, (R + 1) * sizeof(uint64_t), stream));
    }
    sources.area = sink.output;
    uint64_t* line_edges = nullptr;
    uint64_t* line_rows = nullptr;
    MV_CHECK(remaining_lines(edges, removed, repairs, keep, line_edges, line_rows, ws));
    sources.line_edges = line_edges;
    sources.line_rows = line_rows;
    Point* points = nullptr;
    uint64_t* point_rows = nullptr;
    MV_CHECK(collapse_points(request, rings, subjects, edges, repairs, keep, points, point_rows,
                             ws));
    sources.points = points;
    sources.point_rows = point_rows;
    return 0;
}

int admit(const Request& request, const Facts& input, Workspace& workspace, Outcome& outcome) {
    outcome = Outcome{};
    Scope keep(workspace);
    auto* refusal = keep.get<uint64_t>(1);
    MV_CHECK(memset_async(refusal, 0xff, sizeof(uint64_t), workspace.stream));
    MV_CHECK(admit_rows(request, input, refusal, workspace.stream, &workspace.launches));
    uint64_t word = kNone64;
    workspace.download(&word, refusal, sizeof(word));
    if (word != kNone64) {
        outcome.refused_row = word >> 4;
        outcome.refusal = uint32_t(word & 15);
    }
    return 0;
}

#undef MV_CHECK

Run::Run(const Request& request, Workspace& workspace)
    : state_(std::make_unique<State>(request, workspace)) {}

Run::~Run() = default;

int Run::execute() { return state_->execute(); }

const Outcome& Run::outcome() const { return state_->outcome; }

int Run::write(const WkbOutput& out) {
    State& s = *state_;
    return wkb_write(s.sources, s.offsets, out, s.ws.stream, &s.ws.launches);
}

}  // namespace cugeo_geometry_cuda::make_valid

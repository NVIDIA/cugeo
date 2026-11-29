// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the run of a column (or of a range of its rows) at once with its
// failing rows run again (Options::renode). Paired composition delegates to
// region_union_paired.cu; weighted composition runs under its noder
// dropping failing rows (OnFailure::kDropRows), writing its column to the
// caller's sink when no row fails, and otherwise to a workspace piece; the
// failing rows are then gathered, run alone by the snap-rounding noder
// under the caller's OnFailure, and their output, statuses, areas and
// observations put back at their rows. Rows that pass the first run keep
// its bytes; the first run with no failing row is the whole call.
// Does not own: a run (region_union.cu), the snap-rounding noder
// (region_union_snap.cu), row ranges (region_union_ranges.cu) or the
// gather and merge passes (region_union_rows.cu).
#include "region_union_rows.cuh"
#include "region_union_paired.cuh"

namespace cugeo_geometry_cuda::region_union::detail {

namespace {

struct Failed {
    const uint32_t* status;
    __device__ bool operator()(uint64_t row) const { return status[row] != kRowOk; }
};

class Held {
  public:
    explicit Held(Workspace& ws) : ws_(ws) {}
    ~Held() {
        for (auto* p : pieces_)
            if (p->memory) ws_.release(p->memory);
    }
    Held(const Held&) = delete;
    Held& operator=(const Held&) = delete;
    void hold(Piece& piece) { pieces_[count_++] = &piece; }

  private:
    Workspace& ws_;
    Piece* pieces_[2] = {nullptr, nullptr};
    int count_ = 0;
};

}  // namespace

Result run_whole(const Curves& curves, const Selection& selection, Workspace& ws, OutputSink& sink,
                 EdgeObserver* observer, const Options& options, OutputSink* failed_sink) {
    if (options.renode == Renode::kNone || !curves.rows)
        return run_once(curves, selection, ws, sink, observer, options, failed_sink);
    if (selection.composition == Composition::kOperandSides)
        return run_paired_retries(curves, selection, ws, sink, observer, options);
    Scope scope(ws);
    Held held(ws);
    const uint64_t rows = curves.rows;
    uint32_t* status = sink.row_status(rows);
    if (status == nullptr) status = scope.get<uint32_t>(rows);
    double* areas = sink.row_areas(rows);
    Piece first, second;
    held.hold(first);
    held.hold(second);
    first.rows = rows;
    StatusSink first_sink(sink, status);
    PieceSink failed_first(ws, first, nullptr, nullptr);
    Options once = options;
    once.renode = Renode::kNone;
    once.on_failure = OnFailure::kDropRows;
    Result result = run_once(curves, selection, ws, first_sink, observer, once, &failed_first);
    if (result.cuda_status != 0 || result.exceeds_points || result.failure == kNone)
        return result;

    // The failing rows, alone.
    auto* failed = scope.get<uint64_t>(rows);
    auto* word = scope.get<uint64_t>(1);
    uint64_t count = 0;
    Curves again{};
    Selection again_selection{};
    if ((result.cuda_status = segments::select_indices(rows, Failed{status}, failed, word, ws,
                                                       count)) != 0 ||
        (result.cuda_status = gather_curves(curves, selection, failed, count, scope, again,
                                             again_selection)) != 0)
        return result;
    second.rows = count;
    auto* again_status = scope.get<uint32_t>(count);
    double* again_areas = areas ? scope.get<double>(count) : nullptr;
    PieceSink again_sink(ws, second, again_status, again_areas);
    MappedObserver again_observer(observer, failed);
    Options renoded = options;
    renoded.renode = Renode::kNone;
    renoded.noder = Noder::kSnapRounding;
    renoded.snap_unit = nullptr;
    const Result r = run(again, again_selection, ws, again_sink, observer ? &again_observer : nullptr,
                         renoded);
    result.renoded = count;
    result.ranges += r.ranges;
    result.depth.propagated += r.depth.propagated;
    result.depth.rays += r.depth.rays;
    result.depth.improper += r.depth.improper;
    result.depth.block_rows += r.depth.block_rows;
    const auto column_row = [&](uint64_t j) {
        uint64_t row = kNone64;
        ws.download(&row, failed + j, sizeof(row));
        return row;
    };
    if (r.cuda_status != 0) {
        result.cuda_status = r.cuda_status;
        return result;
    }
    if (r.exceeds_points) {  // one row's snapped curves exceed the index alone
        result.failure = kNone;
        result.failed_row = UINT64_MAX;
        result.failed_stage = 0;
        result.exceeds_points = true;
        result.exceeding_row = column_row(r.exceeding_row);
        return result;
    }
    result.failure = r.failure;
    result.failed_stage = r.failed_stage;
    result.failed_row = r.failure == kNone ? UINT64_MAX : column_row(r.failed_row);
    if ((result.cuda_status = scatter_status(again_status, failed, count, status, ws.stream,
                                             &ws.launches)) != 0)
        return result;
    if (options.on_failure == OnFailure::kStop && r.failure != kNone) {
        result.family_mask = 0;  // a run stopped under kStop has no output, areas included
        result.present_family_mask = 0;
        return result;
    }
    if (areas && (result.cuda_status = scatter_areas(again_areas, failed, count, areas,
                                                     ws.stream, &ws.launches)) != 0)
        return result;
    result.family_mask |= r.family_mask;
    result.present_family_mask |= r.present_family_mask;
    result.totals = {result.totals.parts + r.totals.parts, result.totals.rings + r.totals.rings,
                     result.totals.vertices + r.totals.vertices};
    if (areas) return result;
    const Output out = sink.allocate(result.totals);
    result.cuda_status = merge_columns(first.out, rows, second.out, count, failed, nullptr,
                                       result.totals, out, ws);
    return result;
}

}  // namespace cugeo_geometry_cuda::region_union::detail

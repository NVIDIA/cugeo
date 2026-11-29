// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: region_union::run and the row ranges of a run: a column whose curve
// points, or noded edge points, exceed Options::max_points (the segment
// index's width) or whose rows exceed 2^32 - 1 runs a range of whole rows
// at a time, in row order. Each range holds the most rows whose curve
// points fit (at least one), and runs again as its first half while its
// noded edges exceed the cap; its curves are rebased to offsets of their
// own; its output is kept as a piece in workspace memory, its row statuses
// are written in place and its probed edges are observed with the range's
// first row. The column's failure is the least (stage, row, failure) over
// the ranges (under OnFailure::kStop no output, and only the statuses of
// that check kept); the pieces are appended into the sink's one column
// (append_output; the failed sink's when a row fails and run() is given
// one), or, when the sink takes areas, each range writes its
// rows' areas in place. Every row's output and status depend on that row alone,
// so the bytes are the whole column's.
// Does not own: the run of one range (region_union.cu) or what a caller
// does when a single row is over the cap (Result::exceeds_points).
#include "region_union_rows.cuh"
#include "region_union_paired.cuh"

#include <cub/device/device_transform.cuh>
#include <cuda/stream_ref>

#include <vector>

namespace cugeo_geometry_cuda::region_union {
namespace detail {

// The run of a column, or of a range of rows, at once, its failing rows run
// again by Options::renode (region_union_renode.cu).
Result run_whole(const Curves& curves, const Selection& selection, Workspace& workspace, OutputSink& sink,
                 EdgeObserver* observer, const Options& options, OutputSink* failed_sink);

namespace {

struct Shift {
    uint64_t delta;
    __device__ uint64_t operator()(uint64_t value) const { return value + delta; }
};

// out[i] = in[i] + delta (modulo 2^64) for i < count.
int shift(const uint64_t* in, uint64_t count, uint64_t delta, uint64_t* out,
          cudaStream_t stream, uint64_t* primitive_calls) {
    if (!count) return 0;
    const auto status = cub::DeviceTransform::Transform(in, out, int64_t(count), Shift{delta},
                                                        cuda::stream_ref{stream});
    if (status != cudaSuccess) return int(status);
    ++*primitive_calls;
    return 0;
}

int copy(void* out, const void* in, uint64_t bytes, cudaStream_t stream) {
    if (!bytes) return 0;
    return int(cudaMemcpyAsync(out, in, bytes, cudaMemcpyDeviceToDevice, stream));
}

// Rows [begin, end) with their curves and points.
struct Bounds {
    uint64_t end, curves[2], points[2];
    PairSpan packed, total;
};

// The range starting at row `begin`: the most rows, at least one and at
// most max_rows, whose curve points fit max_points.
__global__ void range_kernel(Curves in, const PairSpan* spans, uint64_t begin,
                             uint64_t max_points, uint64_t max_rows, Bounds* out) {
    const auto points_before = [&](uint64_t row) { return in.curve_points[in.row_curves[row]]; };
    const auto contributing = [&](uint64_t row) {
        return spans ? spans[row].points : points_before(row);
    };
    const uint64_t first = contributing(begin);
    const uint64_t last = in.rows - begin < max_rows ? in.rows : begin + max_rows;
    // The first end after begin + 1 over the cap, else last + 1.
    const uint64_t over = segments::first_at_least(
        begin + 2, last + 1, max_points + 1,
        [&](uint64_t end) { return contributing(end) - first; });
    Bounds b;
    b.end = over - 1;
    b.curves[0] = in.row_curves[begin];
    b.curves[1] = in.row_curves[b.end];
    b.points[0] = points_before(begin);
    b.points[1] = points_before(b.end);
    b.packed = {spans ? spans[b.end].curves - spans[begin].curves : b.curves[1] - b.curves[0],
                contributing(b.end) - first};
    b.total = spans ? spans[in.rows] : PairSpan{in.curves, in.points};
    *out = b;
}

int read_bounds(const Curves& in, const PairSpan* spans, uint64_t begin, uint64_t cap,
                uint64_t rows, Bounds* device, Bounds& out, Workspace& ws) {
    range_kernel<<<1, 1, 0, ws.stream>>>(in, spans, begin, cap, rows, device);
    ++ws.launches;
    if (const auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
    ws.download(&out, device, sizeof(Bounds));
    return 0;
}

// The pieces held, released together.
class Pieces {
  public:
    explicit Pieces(Workspace& ws) : ws_(ws) {}
    ~Pieces() { clear(); }
    Pieces(const Pieces&) = delete;
    Pieces& operator=(const Pieces&) = delete;
    void keep(const Piece& piece) { held_.push_back(piece); }
    void drop(Piece& piece) {
        if (piece.memory) ws_.release(piece.memory);
        piece.memory = nullptr;
    }
    void clear() {
        for (auto& piece : held_) drop(piece);
        held_.clear();
    }
    const std::vector<Piece>& held() const { return held_; }

  private:
    Workspace& ws_;
    std::vector<Piece> held_;
};

// The caller's observer, told the range's first row.
class RangeObserver final : public EdgeObserver {
  public:
    RangeObserver(EdgeObserver* inner, uint64_t first_row) : inner_(inner), first_row_(first_row) {}
    int probed(const ProbedEdges& edges, uint64_t* counts, Workspace& workspace) override {
        ProbedEdges shifted = edges;
        shifted.first_row += first_row_;
        return inner_->probed(shifted, counts, workspace);
    }
    int counted(const uint64_t* counts, Workspace& workspace) override {
        return inner_->counted(counts, workspace);
    }

  private:
    EdgeObserver* inner_;
    uint64_t first_row_;
};

bool earlier(const Result& a, const Result& b) {
    if (a.failed_stage != b.failed_stage) return a.failed_stage < b.failed_stage;
    if (a.failed_row != b.failed_row) return a.failed_row < b.failed_row;
    return a.failure < b.failure;
}

Result run_ranges(const Curves& in, const Selection& selection, Workspace& ws, OutputSink& sink,
                  EdgeObserver* observer, const Options& options, OutputSink* failed_sink,
                  const PairSpan* spans, Bounds* bounds, const Bounds* first) {
    const uint64_t cap = options.max_points < kIndexPoints ? options.max_points : kIndexPoints;
    const bool stop = options.on_failure == OnFailure::kStop;
    Result merged;
    uint32_t* status = sink.row_status(in.rows);
    double* areas = sink.row_areas(in.rows);
    Pieces pieces(ws);
    uint64_t span = kIndexRows;  // most rows of the next range
    for (uint64_t begin = 0; begin < in.rows;) {
        Bounds b{};
        if (first) {
            b = *first;
            first = nullptr;
        } else if ((merged.cuda_status = read_bounds(in, spans, begin, cap, span, bounds, b, ws))) {
            return merged;
        }
        const uint64_t rows = b.end - begin, curves = b.curves[1] - b.curves[0];
        Piece piece;
        piece.rows = rows;
        Result r;
        {
            Scope range(ws);
            Curves part{};
            Selection selected = selection;
            if (spans && (b.packed.curves != curves || b.packed.points != b.points[1] - b.points[0])) {
                Curves source = in;
                source.row_curves += begin;
                source.states += begin;
                source.rows = rows;
                Selection source_selection = selection;
                if (selection.composition == Composition::kOperandSides)
                    source_selection.operands.middle += begin;
                r.cuda_status = pack_curves(source, source_selection, nullptr, rows, -1,
                                             spans + begin, b.packed, range, part, selected);
            } else {
                auto* row_curves = range.get<uint64_t>(rows + 1);
                auto* curve_points = range.get<uint64_t>(curves + 1);
                if (selection.composition == Composition::kOperandSides) {
                    auto* middle = range.get<uint64_t>(rows);
                    const int e = shift(selection.operands.middle + begin, rows, 0 - b.curves[0],
                                          middle, ws.stream, &ws.primitive_calls);
                    if (e != 0) {
                        merged.cuda_status = e;
                        return merged;
                    }
                    selected.operands = {middle, selection.operands.role + b.curves[0]};
                }
                int s = shift(in.row_curves + begin, rows + 1, 0 - b.curves[0], row_curves, ws.stream,
                              &ws.primitive_calls);
                if (s == 0)
                    s = shift(in.curve_points + b.curves[0], curves + 1, 0 - b.points[0], curve_points,
                              ws.stream, &ws.primitive_calls);
                if (s != 0) {
                    merged.cuda_status = s;
                    return merged;
                }
                part = {in.xy + 2 * b.points[0],
                        curve_points,
                        row_curves,
                        in.weights ? in.weights + b.curves[0] : nullptr,
                        in.states ? in.states + begin : nullptr,
                        rows,
                        curves,
                        b.points[1] - b.points[0]};
            }
            if (r.cuda_status) {
                merged.cuda_status = r.cuda_status;
                return merged;
            }
            PieceSink piece_sink(ws, piece, status ? status + begin : nullptr,
                                 areas ? areas + begin : nullptr);
            RangeObserver range_observer(observer, begin);
            Options ranged = options;
            if (ranged.tolerance) ranged.tolerance += begin;
            if (ranged.decimal_scale) ranged.decimal_scale += begin;
            if (ranged.snap_unit) ranged.snap_unit += begin;
            if (ranged.paired_precision) ranged.paired_precision += begin;
            r = run_whole(part, selected, ws, piece_sink, observer ? &range_observer : nullptr,
                          ranged, nullptr);
        }
        ++merged.ranges;
        if (r.cuda_status != 0) {
            pieces.drop(piece);
            merged.cuda_status = r.cuda_status;
            return merged;
        }
        if (r.exceeds_points) {
            pieces.drop(piece);
            if (rows == 1) {  // one row over the cap: the run stops
                merged.exceeds_points = true;
                merged.exceeding_row = begin;
                return merged;
            }
            span = rows / 2;
            continue;
        }
        span = kIndexRows;
        piece.totals = r.totals;  // an area run allocates no piece
        merged.depth.propagated += r.depth.propagated;
        merged.depth.rays += r.depth.rays;
        merged.depth.improper += r.depth.improper;
        merged.depth.block_rows += r.depth.block_rows;
        merged.renoded += r.renoded;
        merged.family_mask |= r.family_mask;
        merged.present_family_mask |= r.present_family_mask;
        if (r.failure != kNone) {
            r.failed_row += begin;
            if (merged.failure == kNone || earlier(r, merged)) {
                merged.failed_row = r.failed_row;
                merged.failure = r.failure;
                merged.failed_stage = r.failed_stage;
            }
        }
        // Under kStop a failing column has no output.
        if (stop && merged.failure != kNone) {
            pieces.drop(piece);
            pieces.clear();
        } else {
            pieces.keep(piece);
        }
        begin = b.end;
    }
    if (stop && merged.failure != kNone) {
        merged.family_mask = 0;
        merged.present_family_mask = 0;
        // The whole column stops at its first failing check, so a status
        // from a later check (found by a range that failed only there) is
        // kRowOk.
        if (status != nullptr)
            merged.cuda_status =
                stop_statuses(status, in.rows, merged.failed_stage, ws.stream, &ws.launches);
        return merged;
    }
    Totals totals{0, 0, 0};
    for (const auto& p : pieces.held())
        totals = {totals.parts + p.totals.parts, totals.rings + p.totals.rings,
                  totals.vertices + p.totals.vertices};
    merged.totals = totals;
    if (areas) return merged;  // written range by range
    OutputSink& column = failed_sink && merged.failure != kNone ? *failed_sink : sink;
    const Output out = column.allocate(totals);
    Bases at{0, 0, 0, 0};
    for (const auto& p : pieces.held()) {
        if (int s = append_output(p.out, p.rows, p.totals, at, out, ws.stream,
                                  &ws.primitive_calls)) {
            merged.cuda_status = s;
            return merged;
        }
        at = {at.rows + p.rows, at.parts + p.totals.parts, at.rings + p.totals.rings,
              at.vertices + p.totals.vertices};
    }
    return merged;
}

}  // namespace
}  // namespace detail

Result run(const Curves& input, const Selection& requested, Workspace& workspace, OutputSink& sink,
           EdgeObserver* observer, const Options& options, OutputSink* failed_sink) {
    using namespace detail;
    if (options.renode != Renode::kNone) failed_sink = nullptr;
    if (requested.composition == Composition::kOperandSides && input.rows &&
        options.renode != Renode::kNone && !options.paired_precision) {
        Scope precision(workspace);
        Options prepared = options;
        Result result;
        result.cuda_status = prepare_paired_precision(input, precision, prepared.paired_precision);
        if (result.cuda_status) return result;
        return run(input, requested, workspace, sink, observer, prepared, failed_sink);
    }
    const uint64_t cap = options.max_points < kIndexPoints ? options.max_points : kIndexPoints;
    Scope sizing(workspace);
    PairSpan* spans = nullptr;
    Bounds* bounds = nullptr;
    Bounds first{};
    Result whole;
    if (input.states && input.rows && input.curves) {
        spans = sizing.get<PairSpan>(input.rows + 1);
        whole.cuda_status = curve_sizes(input, requested, nullptr, input.rows, -1, spans, workspace);
        if (whole.cuda_status) return whole;
        bounds = sizing.get<Bounds>(1);
        whole.cuda_status = read_bounds(input, spans, 0, cap, kIndexRows, bounds, first, workspace);
        if (whole.cuda_status) return whole;
    }
    const PairSpan total = spans ? first.total : PairSpan{input.curves, input.points};
    if (input.rows > 1 && (total.points > cap || input.rows > kIndexRows)) {
        if (!bounds) bounds = sizing.get<Bounds>(1);
        return run_ranges(input, requested, workspace, sink, observer, options, failed_sink,
                           spans, bounds, spans ? &first : nullptr);
    }
    {
        Scope packed(workspace);
        Curves curves = input;
        Selection selection = requested;
        if (spans && (total.curves != input.curves || total.points != input.points)) {
            whole.cuda_status = pack_curves(input, requested, nullptr, input.rows, -1, spans,
                                            total, packed, curves, selection);
            if (whole.cuda_status) return whole;
        }
        whole = run_whole(curves, selection, workspace, sink, observer, options, failed_sink);
    }
    if (whole.exceeds_points && input.rows == 1) whole.exceeding_row = 0;
    if (!whole.exceeds_points || input.rows < 2) return whole;
    // The noded edges exceed the cap.
    if (!bounds) bounds = sizing.get<Bounds>(1);
    Result ranged = run_ranges(input, requested, workspace, sink, observer, options, failed_sink,
                                spans, bounds, spans ? &first : nullptr);
    ++ranged.ranges;
    return ranged;
}

int append_output(const Output& piece, uint64_t rows, const Totals& totals, const Bases& at,
                  const Output& out, cudaStream_t stream, uint64_t* primitive_calls) {
    using detail::copy;
    using detail::shift;
    int status = copy(out.states + at.rows, piece.states, rows, stream);
    if (status == 0) status = copy(out.families + at.rows, piece.families, rows, stream);
    if (status == 0) status = copy(out.dimensions + at.rows, piece.dimensions, rows, stream);
    if (status == 0)
        status = copy(out.coordinates + 4 * at.vertices, piece.coordinates,
                      32 * totals.vertices, stream);
    if (status == 0)
        status = shift(piece.row_parts, rows + 1, at.parts, out.row_parts + at.rows, stream,
                       primitive_calls);
    if (status == 0)
        status = shift(piece.part_rings, totals.parts + 1, at.rings, out.part_rings + at.parts,
                       stream, primitive_calls);
    if (status == 0)
        status = shift(piece.ring_coordinates, totals.rings + 1, at.vertices,
                       out.ring_coordinates + at.rings, stream, primitive_calls);
    return status;
}

}  // namespace cugeo_geometry_cuda::region_union

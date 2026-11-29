// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_union_paired.cuh"
#include "region_union_rows.cuh"

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

using geometry::planar::NodingPrecision;

__global__ void precision_kernel(Curves in, NodingPrecision* precision) {
    const unsigned lane = threadIdx.x & 31;
    for (uint64_t row = segments::thread_index() >> 5; row < in.rows;
         row += segments::thread_count() >> 5) {
        double magnitude = 0.0;
        bool invalid = false;
        if (!in.states || in.states[row]) {
            const auto begin = in.curve_points[in.row_curves[row]];
            const auto end = in.curve_points[in.row_curves[row + 1]];
            for (auto p = begin + lane; p < end; p += 32) {
                const double x = in.xy[2 * p], y = in.xy[2 * p + 1];
                invalid |= !std::isfinite(x) || !std::isfinite(y);
                magnitude = fmax(magnitude, fmax(fabs(x), fabs(y)));
            }
        }
        invalid = __any_sync(0xffffffffu, invalid);
        for (unsigned offset = 16; offset; offset >>= 1)
            magnitude = fmax(magnitude, __shfl_xor_sync(0xffffffffu, magnitude, offset));
        if (!lane) precision[row] = geometry::planar::noding_precision(invalid ? NAN : magnitude);
    }
}

__global__ void attempt_precision_kernel(const NodingPrecision* precision, const uint64_t* rows,
                                         uint64_t count, unsigned round, double* value) {
    for (auto j = segments::thread_index(); j < count; j += segments::thread_count())
        value[j] = round == 5 ? precision[rows[j]].decimal_scale
                             : precision[rows[j]].tolerance[round];
}

__global__ void mask_self_kernel(const uint32_t* a, const uint32_t* b, uint64_t rows,
                                  uint8_t* states) {
    for (auto j = segments::thread_index(); j < rows; j += segments::thread_count())
        if (a[j] != kRowOk || b[j] != kRowOk) states[j] = 0;
}

__global__ void self_status_kernel(const uint32_t* a, const uint32_t* b, uint64_t rows,
                                    uint32_t* status) {
    for (auto j = segments::thread_index(); j < rows; j += segments::thread_count()) {
        if (a[j] != kRowOk) status[j] = a[j];
        else if (b[j] != kRowOk) status[j] = b[j];
    }
}

struct Failed {
    const uint32_t* status;
    __device__ bool operator()(uint64_t row) const { return status[row] != kRowOk; }
};

int launched(Workspace& ws) { ++ws.launches; return int(cudaGetLastError()); }

class PairedRetries {
  public:
    PairedRetries(const Curves& in, const Selection& selection, Workspace& ws,
                  OutputSink& sink, EdgeObserver* observer, const Options& options)
        : in_(in), selection_(selection), ws_(ws), scope_(ws_), sink_(sink),
          observer_(observer), options_(options) {}

    Result run() {
        status_ = sink_.row_status(in_.rows);
        if (!status_) status_ = scope_.get<uint32_t>(in_.rows);
        areas_ = sink_.row_areas(in_.rows);
        current_.rows = in_.rows;
        StatusSink first_sink(sink_, status_);
        PieceSink failed_sink(ws_, current_, nullptr, nullptr);
        Options first = options_;
        first.renode = Renode::kNone;
        first.on_failure = OnFailure::kDropRows;
        result_ = run_once(in_, selection_, ws_, first_sink, observer_, first, &failed_sink);
        if (result_.cuda_status || result_.exceeds_points || result_.failure == kNone)
            return result_;
        current_.totals = result_.totals;
        rows_ = scope_.get<uint64_t>(in_.rows);
        word_ = scope_.get<uint64_t>(1);
        if (retry_failed_pairs([&](unsigned round, bool self) { return attempt(round, self); },
                               [&] { return result_.failure != kNone; })) return result_;
        if (options_.on_failure == OnFailure::kStop && result_.failure != kNone) {
            result_.family_mask = 0;
            result_.present_family_mask = 0;
            result_.cuda_status = stop_statuses(status_, in_.rows, result_.failed_stage,
                                                 ws_.stream, &ws_.launches);
            return result_;
        }
        if (!areas_) {
            const auto out = sink_.allocate(result_.totals);
            result_.cuda_status = append_output(current_.out, in_.rows, result_.totals,
                {0, 0, 0, 0}, out, ws_.stream, &ws_.primitive_calls);
        }
        return result_;
    }

  private:
    bool step(int status) {
        if (status && !result_.cuda_status) result_.cuda_status = status;
        return result_.cuda_status != 0;
    }

    bool account(const Result& attempt) {
        result_.ranges += attempt.ranges;
        result_.depth.propagated += attempt.depth.propagated;
        result_.depth.rays += attempt.depth.rays;
        result_.depth.improper += attempt.depth.improper;
        result_.depth.block_rows += attempt.depth.block_rows;
        if (step(attempt.cuda_status)) return true;
        if (!attempt.exceeds_points) return false;
        result_.exceeds_points = true;
        ws_.download(&result_.exceeding_row, rows_ + attempt.exceeding_row, sizeof(uint64_t));
        return true;
    }

    bool accept(const Piece& candidate, const uint32_t* status, const double* areas,
                uint64_t count, const Result& result) {
        if (step(restore_retry_status(status, rows_, count, status_, result_, ws_))) return true;
        result_.family_mask |= result.family_mask;
        result_.present_family_mask |= result.present_family_mask;
        result_.totals = {result_.totals.parts + result.totals.parts,
                         result_.totals.rings + result.totals.rings,
                         result_.totals.vertices + result.totals.vertices};
        if (areas_) return step(scatter_areas(areas, rows_, count, areas_, ws_.stream,
                                               &ws_.launches));
        Piece merged;
        merged.rows = in_.rows;
        PieceSink sink(ws_, merged, nullptr, nullptr);
        const auto out = sink.allocate(result_.totals);
        if (step(merge_columns(current_.out, in_.rows, candidate.out, count, rows_, nullptr,
                                result_.totals, out, ws_))) return true;
        ws_.release(current_.memory);
        current_ = merged;
        return false;
    }

    bool attempt(unsigned round, bool self) {
        uint64_t count = 0;
        if (step(segments::select_indices(in_.rows, Failed{status_}, rows_, word_, ws_, count)))
            return true;
        if (!count) return false;
        if (!result_.renoded) result_.renoded = count;
        ScopeWorkspace trial(static_cast<Workspace&>(ws_));
        Scope packed(trial);
        Curves curves{};
        Selection selection{};
        if (step(gather_curves(in_, selection_, rows_, count, packed, curves, selection)))
            return true;
        auto* value = packed.get<double>(count);
        attempt_precision_kernel<<<grid(count), kThreads, 0, ws_.stream>>>(
            options_.paired_precision, rows_, count, round, value);
        if (step(launched(ws_))) return true;
        Options options = options_;
        options.renode = Renode::kNone;
        const bool decimal = round == 5;
        options.noder = decimal ? Noder::kDecimal : Noder::kTolerance;
        options.tolerance = decimal ? nullptr : value;
        options.decimal_scale = decimal ? value : nullptr;
        if (decimal) options.paired_area_check = false;
        options.paired_precision = nullptr;
        options.on_failure = OnFailure::kDropRows;
        auto* status = packed.get<uint32_t>(count);
        auto* areas = areas_ ? packed.get<double>(count) : nullptr;
        Piece candidate;
        candidate.rows = count;
        PieceSink sink(trial, candidate, status, areas);
        MappedObserver observer(observer_, rows_);
        if (!self) {
            const auto result = region_union::run(curves, selection, trial, sink,
                observer_ ? &observer : nullptr, options);
            return account(result) || accept(candidate, status, areas, count, result);
        }
        Piece a, b;
        a.rows = b.rows = count;
        auto* a_status = packed.get<uint32_t>(count);
        auto* b_status = packed.get<uint32_t>(count);
        PieceSink a_sink(trial, a, a_status, nullptr), b_sink(trial, b, b_status, nullptr);
        if (account(self_overlay_operand(curves, selection, 0, trial, a_sink, options)) ||
            account(self_overlay_operand(curves, selection, 1, trial, b_sink, options))) return true;
        Curves recomposed{};
        Selection composed_selection{};
        const Output operands[] = {a.out, b.out};
        if (step(pair_outputs(operands, 2, nullptr, nullptr, count, packed, recomposed,
                              composed_selection)))
            return true;
        mask_self_kernel<<<grid(count), kThreads, 0, ws_.stream>>>(
            a_status, b_status, count, const_cast<uint8_t*>(recomposed.states));
        if (step(launched(ws_))) return true;
        const auto result = region_union::run(recomposed, composed_selection, trial, sink,
            observer_ ? &observer : nullptr, options);
        if (account(result)) return true;
        self_status_kernel<<<grid(count), kThreads, 0, ws_.stream>>>(
            a_status, b_status, count, status);
        return step(launched(ws_)) || accept(candidate, status, areas, count, result);
    }

    const Curves& in_;
    const Selection& selection_;
    ScopeWorkspace ws_;
    Scope scope_;
    OutputSink& sink_;
    EdgeObserver* observer_;
    Options options_;
    Result result_;
    Piece current_;
    uint32_t* status_ = nullptr;
    double* areas_ = nullptr;
    uint64_t *rows_ = nullptr, *word_ = nullptr;
};

}  // namespace

int prepare_paired_precision(const Curves& input, Scope& scope,
                             const geometry::planar::NodingPrecision*& precision) {
    auto& ws = scope.workspace();
    auto* result = scope.get<geometry::planar::NodingPrecision>(input.rows);
    precision = result;
    if (!input.rows) return 0;
    precision_kernel<<<grid(input.rows, kThreads / 32), kThreads, 0, ws.stream>>>(input, result);
    return launched(ws);
}

Result run_paired_retries(const Curves& input, const Selection& selection,
                          Workspace& workspace, OutputSink& sink, EdgeObserver* observer,
                          const Options& options) {
    return PairedRetries(input, selection, workspace, sink, observer, options).run();
}

Result self_overlay_operand(const Curves& input, const Selection& selection,
                              unsigned operand, Workspace& workspace, OutputSink& sink,
                              const Options& options) {
    ScopeWorkspace scratch(workspace);
    Scope packed(scratch);
    Curves curves;
    Selection single;
    Result result;
    result.cuda_status = operand_curves(input, selection, operand, packed, curves, single);
    if (result.cuda_status) return result;
    Options strict = options;
    strict.renode = Renode::kNone;
    strict.paired_area_check = false;
    strict.strict = true;
    return run(curves, single, scratch, sink, nullptr, strict);
}

}  // namespace cugeo_geometry_cuda::region_union::detail

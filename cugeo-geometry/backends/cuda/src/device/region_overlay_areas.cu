// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the intersection's area per output row without its geometry
// (intersection_areas): the area plan (plan_area_rows), the clip boxes
// (clip_boxes) and the clipped curves as cugeo_geometry_cuda_geometry_overlay_device builds
// them, the engine under the intersection rule and the overlay's ordering
// with an area sink (OutputSink::row_areas) and failing rows dropped, and
// the lowest failing row from the rows' statuses (those before a row over
// the engine's index width when one stops the run).
// Does not own: the passes it sequences (region_overlay_rows.cu,
// region_overlay_curves.cu), the area arithmetic (region_union_areas.cu) or
// what a caller does with an area or a failure (providers).
#include "region_overlay.h"

#include "segments/primitives.cuh"
#include "segments/readback.h"

#include <cub/device/device_reduce.cuh>
#include <cuda/functional>
#include <cuda/iterator>

#include <optional>

namespace cugeo_geometry_cuda::overlay {
namespace {

// The engine's areas and row statuses go to the caller's memory.
class AreaSink final : public region_union::OutputSink {
  public:
    AreaSink(double* areas, uint32_t* statuses) : areas_(areas), statuses_(statuses) {}
    region_union::Output allocate(const region_union::Totals&) override { return {}; }
    uint32_t* row_status(uint64_t) override { return statuses_; }
    double* row_areas(uint64_t) override { return areas_; }

  private:
    double* areas_;
    uint32_t* statuses_;
};

// row << 8 | Failure for a failed row (a RowStatus's low byte), else the
// largest key.
struct FailedRow {
    const uint32_t* statuses;
    __device__ uint64_t operator()(uint64_t row) const {
        const uint32_t status = statuses[row];
        return status == region_union::kRowOk ? UINT64_MAX : (row << 8) | (status & 0xffu);
    }
};

// Releases what the driver allocated, whichever way it returns.
struct Scratch {
    region_union::Workspace& ws;
    void* held[8]{};
    int count = 0;
    template <class T>
    T* get(uint64_t items) {
        void* p = ws.allocate(items ? items * sizeof(T) : 1);
        held[count++] = p;
        return static_cast<T*>(p);
    }
    ~Scratch() {
        for (int i = count; i-- > 0;) ws.release(held[i]);
    }
};

}  // namespace

int intersection_areas(const Operands& op, double* areas, region_union::Workspace& ws,
                       AreaOutcome& outcome, segments::Readback* shared, uint64_t max_points) {
    outcome = {};
    const uint64_t rows = op.rows;
    if (!rows) return 0;
    uint64_t* launches = &ws.launches;
    Scratch scratch{ws};
    std::optional<segments::Readback> own;
    segments::Readback& read = shared ? *shared : own.emplace(ws);
    auto* left_boxes = scratch.get<double>(4 * op.left.storage_rows());
    auto* right_boxes = scratch.get<double>(4 * op.right.storage_rows());
    auto* row_rings = scratch.get<uint64_t>(rows + 1);
    OperandFacts facts;
    int status = operand_facts(op, facts, ws, launches, &read);
    // The plan's control (words 0 and 1) and the ring total (word 2) in
    // one read, the facts' words being free again.
    static_assert(sizeof(Control) == 2 * sizeof(uint64_t) && kFactsWords >= 3);
    auto* control = reinterpret_cast<Control*>(read.word(0));
    if (!status) status = read.fill(0, 1, 0xff);
    if (!status) status = read.fill(1, 1, 0);
    if (!status) status = row_boxes(op, facts, left_boxes, right_boxes, ws.stream, launches);
    release_referenced(facts, ws);
    if (!status)
        status = plan_area_rows(op, left_boxes, right_boxes, row_rings, control, ws.stream,
                                launches);
    if (!status) status = segments::exclusive_sum(row_rings, rows + 1, ws);
    if (!status) status = read.copy(2, row_rings + rows);
    if (status) {
        release(facts, ws);
        return status;
    }
    read.fetch();
    outcome.refusal = read[0];
    outcome.overlay_rows = read[1];
    if (outcome.refusal != UINT64_MAX || !read[2]) {
        release(facts, ws);
        return int(cudaMemsetAsync(areas, 0, rows * sizeof(double), ws.stream));
    }
    auto* clips = scratch.get<double>(4 * rows);
    Curves built;
    status = clip_boxes(op, facts, kIntersection, left_boxes, right_boxes, row_rings, clips,
                        ws.stream, launches);
    if (!status)
        status = build_curves(op, facts, clips, row_rings, read[2], built, ws, launches,
                              segments::kStreamPoints, &read);
    release(facts, ws);
    if (status) return status;
    auto* statuses = scratch.get<uint32_t>(rows);
    AreaSink sink(areas, statuses);
    const region_union::Curves engine_in{built.xy, built.curve_points, built.row_curves,
                                         built.weights, nullptr, rows, built.curves, built.points};
    region_union::Options options;
    options.ordering = kOrdering;
    options.on_failure = region_union::OnFailure::kDropRows;
    options.renode = region_union::Renode::kSnapRounding;
    options.max_points = max_points;
    const auto result = region_union::run(engine_in, region_union::Selection{rule_of(kIntersection)}, ws, sink, nullptr,
                                          options);
    ws.release(built.xy);
    ws.release(built.weights);
    ws.release(built.curve_points);
    ws.release(built.row_curves);
    if (result.cuda_status) return result.cuda_status;
    outcome.exceeds_points = result.exceeds_points;
    outcome.exceeding_row = result.exceeding_row;
    outcome.depth = result.depth;
    outcome.ranges = result.ranges;
    if (result.failure == region_union::kNone) return 0;
    // The engine names the lowest row of its first failing check; a caller
    // attributing failures by row wants the lowest failing row (of the rows
    // run: those before a row over the index width).
    const uint64_t run_rows = result.exceeds_points ? result.exceeding_row : rows;
    auto* lowest = scratch.get<uint64_t>(1);
    const auto keys = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                    FailedRow{statuses});
    status = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
        return cub::DeviceReduce::Reduce(temp, bytes, keys, lowest, int64_t(run_rows),
                                         cuda::minimum<uint64_t>{}, UINT64_MAX, ws.stream);
    });
    if (status) return status;
    uint64_t key = UINT64_MAX;
    ws.download(&key, lowest, sizeof(key));
    if (key != UINT64_MAX) {
        outcome.failed_row = key >> 8;
        outcome.failure = uint32_t(key & 0xffu);
    }
    return 0;
}

}  // namespace cugeo_geometry_cuda::overlay

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry_buffer.hpp"

#include "../device/geometry_buffer.h"
#include "buffer_operand.hpp"
#include "../device/region_union.h"
#include "region_union_workspace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

// The union of a range of rows: its output in a buffer of its own.
struct Piece {
    std::unique_ptr<Buffer> buffer;
    region_union::Output out{};
    region_union::Result result;
    uint64_t rows = 0;
};

class PieceSink final : public region_union::OutputSink {
  public:
    PieceSink(Context* c, Piece& piece, ContextWorkspace& workspace)
        : c_(c), piece_(piece), workspace_(workspace) {}
    region_union::Output allocate(const region_union::Totals& totals) override {
        piece_.out = allocate_output(c_, piece_.rows, totals, piece_.buffer);
        workspace_.output_allocated(piece_.buffer->bytes);
        return piece_.out;
    }

  private:
    Context* c_;
    Piece& piece_;
    ContextWorkspace& workspace_;
};

// The curves and union of rows [begin, end) of `operand` into `piece`; the
// scratch peak of the run (without its output) into `scratch`. Every buffer
// of the run is released when it returns or unwinds (a capacity failure).
void run_rows(Context* c, const buffer::Operand& operand, uint64_t begin,
              uint64_t end, const buffer::Params& params, cugeo_geometry_cuda_stats* stats, Piece& piece,
              uint64_t& scratch) {
    // The workspace outlives the drain: on an unwind the stream is retired
    // before any buffer the queued work reads is released.
    ContextWorkspace workspace(c, stats);
    const Counted counted{workspace, stats};
    Drain drain{c};
    buffer::RowRange range{operand, nullptr};
    if (begin != 0 || end != operand.column.rows)
        launched(buffer::slice_rows(operand, begin, end, workspace, range), "buffer row range launch failed");
    buffer::Curves made{};
    launched(buffer::make_curves(range.operand, params, workspace, made), "buffer curve launch failed");
    const region_union::Curves curves{made.xy,     made.curve_points, made.row_curves,
                                      nullptr,     made.states,       made.rows,
                                      made.curves, made.points};
    piece.rows = end - begin;
    PieceSink sink(c, piece, workspace);
    region_union::Options options;
    options.renode = region_union::Renode::kSnapRounding;
    piece.result = region_union::run(curves, region_union::Selection{}, workspace, sink, nullptr,
                                     options);
    buffer::release_curves(made, workspace);
    buffer::release_rows(range, workspace);
    launched(piece.result.cuda_status, "buffer union launch failed");
    drain.retire();
    scratch = workspace.scratch_peak();
}

bool earlier(const region_union::Result& a, const region_union::Result& b) {
    if (a.failed_stage != b.failed_stage) return a.failed_stage < b.failed_stage;
    if (a.failed_row != b.failed_row) return a.failed_row < b.failed_row;
    return a.failure < b.failure;
}

// One row's curves alone exceed the engine's segment index width: a
// resource limit no row range removes.
[[noreturn]] void row_over_index() {
    throw Failure(CUGEO_GEOMETRY_CUDA_CAPACITY,
                  "a buffer row's curves exceed the union engine's 2^31-point segment index");
}

// The column a range of rows at a time, after the whole column exceeded the
// device budget: ranges of half the rows first, halved again whenever a
// range exceeds it (a single row that does not fit is the column's capacity
// failure). Returns the pieces in row order, or a failed result: the least
// (stage, row, failure) over the ranges, which is the whole column's.
region_union::Result run_chunks(Context* c, const buffer::Operand& operand,
                                const buffer::Params& params, cugeo_geometry_cuda_stats* stats,
                                std::vector<Piece>& pieces, uint64_t& scratch) {
    const uint64_t rows = operand.column.rows;
    region_union::Result failed;
    uint64_t held = 0;  // bytes of the pieces kept so far
    uint64_t chunk = rows - rows / 2;
    for (uint64_t begin = 0; begin < rows;) {
        const uint64_t end = begin + std::min(chunk, rows - begin);
        Piece piece;
        uint64_t peak = 0;
        try {
            run_rows(c, operand, begin, end, params, stats, piece, peak);
        } catch (const Failure& failure) {
            if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY || end - begin == 1) throw;
            chunk = (end - begin) / 2;
            continue;
        }
        if (piece.result.exceeds_points) row_over_index();
        scratch = std::max(scratch, add(held, peak));
        if (piece.result.failure != region_union::kNone) {
            piece.result.failed_row += begin;
            if (failed.failure == region_union::kNone || earlier(piece.result, failed))
                failed = piece.result;
            // The column refuses: earlier output is not needed.
            pieces.clear();
            held = 0;
        } else if (failed.failure == region_union::kNone) {
            held = add(held, piece.buffer ? piece.buffer->bytes : 0);
            pieces.push_back(std::move(piece));
        }
        begin = end;
    }
    return failed;
}

// ST_Buffer exposes this exact diagnostic, including its backend prefix;
// EMPTY rows return POLYGON EMPTY without validating distance.
constexpr char kNonFiniteDistance[] =
    "GEOSBuffer: IllegalArgumentException: BufferOp::getResultGeometry distance must be a "
    "finite value";

// Raises CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE when the distance is not finite and a row
// `operand` reads is neither NULL nor EMPTY.
void check_distance(Context* c, const buffer::Operand& operand, double distance,
                    cugeo_geometry_cuda_stats* stats) {
    if (std::isfinite(distance)) return;
    uint64_t row = 0;
    {
        ContextWorkspace workspace(c, stats);
        const Counted counted{workspace, stats};
        Drain drain{c};
        launched(buffer::first_nonempty_row(operand, workspace, row),
                 "buffer row state launch failed");
        drain.retire();
    }
    require(row == operand.column.rows, CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE, kNonFiniteDistance);
}

// ST_Buffer refuses NaN/infinite XY on demanded Point rows.
void check_point_coordinates(Context* c, const buffer::Operand& operand, cugeo_geometry_cuda_stats* stats) {
    if (operand.region) return;
    uint64_t row = 0;
    {
        ContextWorkspace workspace(c, stats);
        const Counted counted{workspace, stats};
        Drain drain{c};
        launched(buffer::first_nonempty_row(operand, workspace, row, true),
                 "buffer Point coordinate launch failed");
        drain.retire();
    }
    if (row == operand.column.rows) return;
    char message[160]{};
    std::snprintf(message, sizeof(message), "buffer of row %llu: a Point with NaN or infinite X or Y",
                  static_cast<unsigned long long>(row));
    throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
}

[[noreturn]] void refused_row(const region_union::Result& result) {
    char message[256]{};
    std::snprintf(message, sizeof(message),
                  "buffer of row %llu: %s, even snap-rounded",
                  static_cast<unsigned long long>(result.failed_row),
                  failure_reason(result.failure));
    throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
}

}  // namespace

std::unique_ptr<Geometry> derive_buffer(Context* c, const cugeo_geometry_cuda_cpp_function_source& source,
                                        const cugeo_geometry_cuda_cuda_geometry_derive_desc& in,
                                        cugeo_geometry_cuda_stats* stats) {
    const uint64_t rows = source.rows;
    const auto operand = buffer::buffer_operand(source);
    auto geometry = std::make_unique<Geometry>();
    geometry->kind = CUGEO_GEOMETRY_CUDA_REGION;
    geometry->allocation_evidence = c->owned_evidence();
    geometry->rows = rows;
    geometry->identity = in.identity;
    check_point_coordinates(c, operand, stats);
    check_distance(c, operand, in.distance, stats);
    // Past the check a non-finite distance meets only NULL and EMPTY rows,
    // whose parts the slot chooser skips before it reads the distance.
    const buffer::Params params{in.distance, int32_t(in.quadrant_segments)};

    std::vector<Piece> pieces(1);
    region_union::Result result;
    uint64_t scratch = 0;
    try {
        run_rows(c, operand, 0, rows, params, stats, pieces[0], scratch);
        result = pieces[0].result;
    } catch (const Failure& failure) {
        if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY || rows < 2) throw;
        pieces.clear();
        result = run_chunks(c, operand, params, stats, pieces, scratch);
    }
    if (result.exceeds_points) row_over_index();
    if (result.failure != region_union::kNone) refused_row(result);

    region_union::Totals totals{0, 0, 0};
    uint32_t family_mask = 0, present_family_mask = 0;
    for (const auto& piece : pieces) {
        totals = {add(totals.parts, piece.result.totals.parts),
                  add(totals.rings, piece.result.totals.rings),
                  add(totals.vertices, piece.result.totals.vertices)};
        family_mask |= piece.result.family_mask;
        present_family_mask |= piece.result.present_family_mask;
    }
    region_union::Output out{};
    if (pieces.size() == 1) {
        geometry->buffer = std::move(pieces[0].buffer);
        out = pieces[0].out;
    } else {
        // The pieces appended in row order into the column's buffer.
        out = allocate_output(c, rows, totals, geometry->buffer);
        uint64_t held = 0;
        for (const auto& piece : pieces) held = add(held, piece.buffer->bytes);
        scratch = std::max(scratch, held);
        Drain drain{c};
        region_union::Bases at{0, 0, 0, 0};
        for (const auto& piece : pieces) {
            const auto& t = piece.result.totals;
            launched(region_union::append_output(piece.out, piece.rows, t, at, out,
                                           static_cast<cudaStream_t>(c->stream),
                                           &stats->primitive_calls),
                     "buffer chunk append failed");
            stats->d2d_bytes += 3 * piece.rows + 32 * t.vertices +
                                8 * (piece.rows + t.parts + t.rings + 3);
            at = {at.rows + piece.rows, at.parts + t.parts, at.rings + t.rings,
                  at.vertices + t.vertices};
        }
        drain.retire();
        pieces.clear();
    }
    geometry->parts = totals.parts;
    geometry->rings = totals.rings;
    geometry->vertices = totals.vertices;
    geometry->zones = {out.coordinates,      out.row_parts, out.part_rings,
                       out.ring_coordinates, out.states,    out.families,
                       out.dimensions,       nullptr,       nullptr,
                       rows,                 totals.parts,  totals.rings,
                       totals.vertices,      identity(in.identity)};
    geometry->empty_parts = 0;  // the union engine's parts each hold a shell (region_union.h Output)
    geometry->family_mask = family_mask;
    geometry->axes_mask = rows ? 1u << CUGEO_GEOMETRY_CUDA_XY : 0u;
    geometry->present_family_mask = present_family_mask;
    geometry->present_axes_mask = present_family_mask ? 1u << CUGEO_GEOMETRY_CUDA_XY : 0u;
    stats->scratch_bytes = scratch;
    return geometry;
}

}  // namespace cugeo_geometry_cuda::cuda_cpp

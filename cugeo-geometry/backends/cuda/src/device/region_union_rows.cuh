// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the driver's row plumbing between runs of the region union: an
// output piece in workspace memory and the sink that writes it, the curves
// of chosen rows gathered into a column of their own, output rows paired as
// operands, a column whose chosen rows are replaced by the rows of another,
// rows gathered from one or several columns, and values scattered to rows.
// Does not own: when the driver uses them (region_union_ranges.cu,
// region_union_renode.cu) or a run (region_union.cu).

#include "region_union_internal.cuh"

#include <stdint.h>

namespace cugeo_geometry_cuda::region_union::detail {

// A run's output column in one workspace allocation, kept until it is
// appended or merged (memory is released by the holder).
struct Piece {
    uint64_t rows = 0;
    Totals totals{};
    Output out{};
    void* memory = nullptr;
};

class StatusSink final : public OutputSink {
  public:
    StatusSink(OutputSink& sink, uint32_t* status) : sink_(sink), status_(status) {}
    Output allocate(const Totals& totals) override { return sink_.allocate(totals); }
    uint32_t* row_status(uint64_t) override { return status_; }
    double* row_areas(uint64_t rows) override { return sink_.row_areas(rows); }

  private:
    OutputSink& sink_;
    uint32_t* status_;
};

// Translate an attempt's consecutive row ranges to its original row IDs.
class MappedObserver final : public EdgeObserver {
  public:
    MappedObserver(EdgeObserver* inner, const uint64_t* rows) : inner_(inner), rows_(rows) {}
    int probed(const ProbedEdges& edges, uint64_t* counts, Workspace& workspace) override {
        ProbedEdges mapped = edges;
        mapped.row_ids = rows_ + edges.first_row;
        mapped.first_row = 0;
        return inner_->probed(mapped, counts, workspace);
    }
    int counted(const uint64_t* counts, Workspace& workspace) override {
        return inner_->counted(counts, workspace);
    }

  private:
    EdgeObserver* inner_;
    const uint64_t* rows_;
};

Result run_once(const Curves& curves, const Selection& selection, Workspace& workspace,
                OutputSink& sink, EdgeObserver* observer, const Options& options,
                OutputSink* failed_sink);

class PieceSink final : public OutputSink {
  public:
    PieceSink(Workspace& ws, Piece& piece, uint32_t* status, double* areas)
        : ws_(ws), piece_(piece), status_(status), areas_(areas) {}
    Output allocate(const Totals& t) override {
        const uint64_t rows = piece_.rows;
        const uint64_t offsets = (rows + 1) + (t.parts + 1) + (t.rings + 1);
        auto* memory =
            static_cast<uint8_t*>(ws_.allocate(32 * t.vertices + 8 * offsets + 3 * rows));
        piece_.memory = memory;
        piece_.totals = t;
        auto* coordinates = reinterpret_cast<double*>(memory);
        auto* row_parts = reinterpret_cast<uint64_t*>(memory + 32 * t.vertices);
        auto* part_rings = row_parts + rows + 1;
        auto* ring_coordinates = part_rings + t.parts + 1;
        auto* states = reinterpret_cast<uint8_t*>(ring_coordinates + t.rings + 1);
        piece_.out = {states,     states + rows,    states + 2 * rows, row_parts,
                      part_rings, ring_coordinates, coordinates};
        return piece_.out;
    }
    uint32_t* row_status(uint64_t) override { return status_; }
    double* row_areas(uint64_t) override { return areas_; }

  private:
    Workspace& ws_;
    Piece& piece_;
    uint32_t* status_;
    double* areas_;
};

// The rings (curves) and vertices (points) of gathered or paired rows.
struct PairSpan {
    uint64_t curves, points;
};

// Queue the exclusive curve/point span scan for count selected rows into
// spans[count + 1]. A null rows pointer selects consecutive rows; operand
// -1 selects both operands, 0 or 1 only that operand. NULL rows add nothing.
// Input arrays remain borrowed; scratch and work use ws and its stream.
int curve_sizes(const Curves& in, const Selection& selection, const uint64_t* rows,
                uint64_t count, int operand, PairSpan* spans, Workspace& ws);

// Pack the selected rows using their scanned spans and known host total,
// without a download. Spans may start at a nonzero base; input offsets may
// be absolute into borrowed curve/coordinate storage. Outputs use scope.
int pack_curves(const Curves& in, const Selection& selection, const uint64_t* rows,
                uint64_t count, int operand, const PairSpan* spans, PairSpan total,
                Scope& scope, Curves& out, Selection& selected);

// The curves of rows rows[0, count) (ascending) of `in`, as a column of
// `count` rows of their own (offsets from 0), allocated in `scope`. Reads
// the gathered totals (one download). NULL rows retain their state and have
// zero curves and points. A null rows pointer selects every input row.
int gather_curves(const Curves& in, const Selection& selection, const uint64_t* rows,
                  uint64_t count, Scope& scope, Curves& out, Selection& selected);

// Pack operand 0 or 1 as operand A with an empty B. Selection is operand-side;
// input row identity, states, shell/hole roles and XY bits are preserved.
// NULL rows keep their state and have zero curves and points.
// Output arrays belong to scope; the input remains borrowed. Reads one
// scanned count through the Workspace and queues copies on its stream.
int operand_curves(const Curves& in, const Selection& selection, unsigned operand,
                    Scope& scope, Curves& out, Selection& selected);

// A pairing operand: row `row` of column `column` of the columns pair_outputs reads.
struct Operand {
    uint64_t row;
    uint32_t column;
};
constexpr unsigned kPairColumns = 3;

// Repack polygonal output rows pairwise into the paired engine's XY curves:
// row r is operand A = a[r] followed by operand B = b[r] (a null a or b
// reads row r of columns[0] or columns[1]), and is NULL when A's row is.
// `count` <= kPairColumns columns are read. Each operand's rings keep their
// order; roles come from part boundaries. Columns and operands remain
// borrowed; all packed arrays belong to scope. Reads one scanned total
// through its Workspace; no geometry is computed on the host.
int pair_outputs(const Output* columns, unsigned count, const Operand* a, const Operand* b,
                 uint64_t rows, Scope& scope, Curves& out, Selection& selected);

// pair_outputs in two steps without a host read: pair_sizes queues spans[r]
// = the rings and vertices of the rows before r, for r <= bound, over n =
// *rows rows (device; bound when rows is null; n <= bound), reading a and b
// below n only; with total (device) not null, *total = spans[bound], their
// sum. pack_pairs then packs those n rows from spans, given the host copies
// of n and the sum. spans has bound + 1 entries.
int pair_sizes(const Output* columns, unsigned count, const Operand* a, const Operand* b,
               const uint64_t* rows, uint64_t bound, PairSpan* spans, PairSpan* total,
               Workspace& ws);
int pack_pairs(const Output* columns, unsigned count, const Operand* a, const Operand* b,
               uint64_t rows, const PairSpan* spans, const PairSpan& total, Scope& scope,
               Curves& out, Selection& selected);

// `out` (allocated with `total`: a's totals plus those of the replacing rows
// less those of a's replaced rows) = column a (a_rows rows) with row rows[j]
// replaced by row from[j] of column b (row j when from is null), for
// j < count (rows distinct). Every other row of a is copied bit for bit.
int merge_columns(const Output& a, uint64_t a_rows, const Output& b, uint64_t count,
                  const uint64_t* rows, const uint64_t* from, const Totals& total,
                  const Output& out, Workspace& ws);

// `out` (allocated with `total`, the copied rows' totals) row j = row
// rows[j] of `column`, for j < count, copied bit for bit.
int gather_rows(const Output& column, const uint64_t* rows, uint64_t count, const Totals& total,
                const Output& out, Workspace& ws);

// Row r of a gathered column is row from[r].row of columns[from[r].column],
// for r < rows, copied bit for bit, in two steps so that its output can be
// allocated after every scratch allocation: plan_gather reads `count` <=
// kGatherColumns host column descriptors and queues their device copy
// (gather.table) and the rows' spans in scope; write_gather copies the rows
// into `out` (allocated with their totals `total`) and allocates nothing.
// from and the columns' arrays are device memory, read until the write.
constexpr unsigned kGatherColumns = 65;
struct ColumnGather {
    const Output* table = nullptr;
    const Operand* from = nullptr;
    uint64_t rows = 0;
    const void* spans = nullptr;
};
int plan_gather(const Output* columns, unsigned count, const Operand* from, uint64_t rows,
                Scope& scope, ColumnGather& gather);
int write_gather(const ColumnGather& gather, const Totals& total, const Output& out,
                 Workspace& ws);
// The parts, rings and vertices of a planned gather's rows (one download).
Totals gather_totals(const ColumnGather& gather, Workspace& ws);

// to[rows[j]] = from[j] for j < count.
int scatter_status(const uint32_t* from, const uint64_t* rows, uint64_t count, uint32_t* to,
                   cudaStream_t stream, uint64_t* launches);
// Clear recovered rows; unrecovered rows keep their original failures.
// rows are distinct ascending indices within the engine's 32-bit row width.
// Result receives the least original (stage, row, reason) still failing.
// Uses one Workspace download and retires scratch on its stream.
int restore_retry_status(const uint32_t* retried, const uint64_t* rows, uint64_t count,
                          uint32_t* original, Result& result, Workspace& ws);
int scatter_areas(const double* from, const uint64_t* rows, uint64_t count, double* to,
                  cudaStream_t stream, uint64_t* launches);

}  // namespace cugeo_geometry_cuda::region_union::detail

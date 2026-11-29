// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the row plumbing passes of region_union_rows.cuh: gathering the
// curves of chosen rows or one operand (their curve and point spans scanned, then a thread
// per curve and per point), pairing output rows as operands (the same spans
// over each row's two operand rows), merging two columns by rows and
// gathering rows from one or several columns (each output row's part, ring
// and vertex spans scanned from its source row, then a thread per row, part,
// ring and vertex finding its row by offset search), and scattering per-row
// values.
// Does not own: when the driver gathers or merges (region_union_renode.cu)
// or the column layout (region_union.h Output).
#include "region_union_rows.cuh"

#include <cub/device/device_for.cuh>
#include <cub/device/device_transform.cuh>

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

using segments::thread_count;
using segments::thread_index;

struct Span3 {
    uint64_t parts, rings, vertices;
};
struct Add2 {
    __device__ PairSpan operator()(const PairSpan& a, const PairSpan& b) const {
        return {a.curves + b.curves, a.points + b.points};
    }
};
struct Add3 {
    __device__ Span3 operator()(const Span3& a, const Span3& b) const {
        return {a.parts + b.parts, a.rings + b.rings, a.vertices + b.vertices};
    }
};

struct RetryStatus {
    const uint32_t* retried;
    const uint64_t* rows;
    uint32_t* original;
    uint64_t* first;
    __device__ void operator()(uint64_t j) const {
        const auto row = rows[j];
        if (retried[j] == kRowOk) {
            original[row] = kRowOk;
        } else {
            const uint32_t status = original[row];
            const uint64_t key = (uint64_t(status >> 8) << 36) | (row << 4) | (status & 15u);
            atomicMin(reinterpret_cast<unsigned long long*>(first), key);
        }
    }
};

// The last j < count whose key is at most `value` (keys ascending, the first
// at most value): the row holding item `value`.
template <class KeyOf>
__device__ uint64_t row_holding(uint64_t count, uint64_t value, KeyOf key_of) {
    return segments::first_at_least(1, count, value + 1, key_of) - 1;
}

struct CurveRows {
    Curves in;
    OperandLayout operands;
    const uint64_t* rows;
    int operand;

    __device__ uint64_t row(uint64_t j) const { return rows ? rows[j] : j; }
    __device__ uint64_t begin(uint64_t r) const {
        return operand == 1 ? operands.middle[r] : in.row_curves[r];
    }
    __device__ uint64_t end(uint64_t r) const {
        return operand == 0 ? operands.middle[r] : in.row_curves[r + 1];
    }
};

__global__ void curve_spans_kernel(CurveRows source, uint64_t count,
                                   PairSpan* spans) {
    for (uint64_t j = thread_index(); j <= count; j += thread_count()) {
        if (j == count) {
            spans[j] = {0, 0};
            continue;
        }
        const uint64_t r = source.row(j);
        if (source.in.states && source.in.states[r] == 0) {
            spans[j] = {0, 0};
            continue;
        }
        const uint64_t c0 = source.begin(r), c1 = source.end(r);
        spans[j] = {c1 - c0, source.in.curve_points[c1] - source.in.curve_points[c0]};
    }
}

__global__ void gather_rows_kernel(CurveRows source, uint64_t count, const PairSpan* base, uint64_t* row_curves,
                                   uint8_t* states, uint64_t* middle) {
    for (uint64_t j = thread_index(); j <= count; j += thread_count()) {
        row_curves[j] = base[j].curves - base[0].curves;
        if (j < count && states) states[j] = source.in.states[source.row(j)];
        if (j < count && middle)
            middle[j] = source.operand >= 0 || base[j].curves == base[j + 1].curves
                ? base[j + 1].curves - base[0].curves :
                row_curves[j] + source.operands.middle[source.row(j)] - source.begin(source.row(j));
    }
}

__global__ void gather_curves_kernel(CurveRows source, uint64_t count,
                                     const PairSpan* base, PairSpan total, uint64_t* curve_points,
                                     int8_t* weights, RingRole* role) {
    for (uint64_t c = thread_index(); c <= total.curves; c += thread_count()) {
        if (c == total.curves) {
            curve_points[c] = total.points;
            continue;
        }
        const uint64_t at = c + base[0].curves;
        const uint64_t j = row_holding(count, at, [&](uint64_t i) { return base[i].curves; });
        const auto& in = source.in;
        const uint64_t first = source.begin(source.row(j)), from = first + (at - base[j].curves);
        curve_points[c] = base[j].points - base[0].points + (in.curve_points[from] - in.curve_points[first]);
        if (weights) weights[c] = in.weights[from];
        if (role) role[c] = source.operands.role[from];
    }
}

__global__ void gather_points_kernel(CurveRows source, uint64_t count,
                                     const PairSpan* base, uint64_t points, double* xy) {
    for (uint64_t p = thread_index(); p < points; p += thread_count()) {
        const uint64_t at = p + base[0].points;
        const uint64_t j = row_holding(count, at, [&](uint64_t i) { return base[i].points; });
        const auto& in = source.in;
        const uint64_t from = in.curve_points[source.begin(source.row(j))] + (at - base[j].points);
        xy[2 * p] = in.xy[2 * from];
        xy[2 * p + 1] = in.xy[2 * from + 1];
    }
}

// Where an output row of a merge comes from.
struct Source {
    const Output* column;
    uint64_t row;
};
struct Columns {
    Output a, b;
    const uint64_t* slot;  // per row of a: its row of b, or kNone64
    __device__ Source of(uint64_t r) const {
        const uint64_t j = slot[r];
        return j == kNone64 ? Source{&a, r} : Source{&b, j};
    }
};
struct Gather {
    Output column;
    const uint64_t* rows;
    __device__ Source of(uint64_t r) const { return {&column, rows[r]}; }
};
struct Table {
    const Output* column;  // device
    const Operand* from;
    __device__ Source of(uint64_t r) const {
        const Operand o = from[r];
        return {column + o.column, o.row};
    }
};
__device__ uint64_t first_ring(const Output& c, uint64_t row) {
    return c.part_rings[c.row_parts[row]];
}
__device__ uint64_t first_vertex(const Output& c, uint64_t row) {
    return c.ring_coordinates[first_ring(c, row)];
}

// Operand A and B of each pairing row, with their ring and vertex spans.
struct Pairs {
    Output column[kPairColumns];
    const Operand* a;
    const Operand* b;
    __device__ Operand left(uint64_t r) const { return a ? a[r] : Operand{r, 0}; }
    __device__ Operand right(uint64_t r) const { return b ? b[r] : Operand{r, 1}; }
    __device__ const Output& of(const Operand& o) const { return column[o.column]; }
    __device__ uint64_t rings(const Operand& o) const {
        return first_ring(of(o), o.row + 1) - first_ring(of(o), o.row);
    }
    __device__ uint64_t vertices(const Operand& o) const {
        return first_vertex(of(o), o.row + 1) - first_vertex(of(o), o.row);
    }
};

// Pairing row r's ring and vertex spans for r < *count (bound without a
// count), else zeros.
struct PairSpanOf {
    Pairs in;
    const uint64_t* count;
    uint64_t bound;
    __device__ PairSpan operator()(uint64_t r) const {
        if (r >= (count ? *count : bound)) return {0, 0};
        const auto a = in.left(r), b = in.right(r);
        return {in.rings(a) + in.rings(b), in.vertices(a) + in.vertices(b)};
    }
};

__global__ void pair_rows_kernel(Pairs in, uint64_t rows, const PairSpan* spans,
                                  uint64_t* row_curves, uint64_t* middle, uint8_t* states) {
    for (uint64_t r = thread_index(); r <= rows; r += thread_count()) {
        row_curves[r] = spans[r].curves;
        if (r == rows) continue;
        const auto a = in.left(r);
        middle[r] = spans[r].curves + in.rings(a);
        states[r] = in.of(a).states[a.row];
    }
}

__global__ void pair_curves_kernel(Pairs in, uint64_t rows, const PairSpan* spans,
                                    PairSpan total, uint64_t* curve_points, RingRole* roles) {
    for (uint64_t k = thread_index(); k <= total.curves; k += thread_count()) {
        if (k == total.curves) { curve_points[k] = total.points; continue; }
        const auto r = row_holding(rows, k, [&](uint64_t j) { return spans[j].curves; });
        const auto a = in.left(r);
        const uint64_t a_rings = in.rings(a);
        const uint64_t at = k - spans[r].curves;
        const bool second = at >= a_rings;
        const auto operand = second ? in.right(r) : a;
        const auto& source = in.of(operand);
        const uint64_t row = operand.row;
        const uint64_t ring = first_ring(source, row) + at - (second ? a_rings : 0);
        const uint64_t part = segments::first_at_least(
            source.row_parts[row] + 1, source.row_parts[row + 1], ring + 1,
            [&](uint64_t p) { return source.part_rings[p]; }) - 1;
        curve_points[k] = spans[r].points + source.ring_coordinates[ring] -
            first_vertex(source, row) + (second ? in.vertices(a) : 0);
        roles[k] = source.part_rings[part] == ring ? RingRole::kShell : RingRole::kHole;
    }
}

__global__ void pair_points_kernel(Pairs in, uint64_t rows, const PairSpan* spans,
                                    uint64_t points, double* xy) {
    for (uint64_t k = thread_index(); k < points; k += thread_count()) {
        const auto r = row_holding(rows, k, [&](uint64_t j) { return spans[j].points; });
        const auto a = in.left(r);
        const uint64_t a_points = in.vertices(a);
        const uint64_t at = k - spans[r].points;
        const bool second = at >= a_points;
        const auto operand = second ? in.right(r) : a;
        const auto& source = in.of(operand);
        const uint64_t from = first_vertex(source, operand.row) + at - (second ? a_points : 0);
        xy[2 * k] = source.coordinates[4 * from];
        xy[2 * k + 1] = source.coordinates[4 * from + 1];
    }
}

__global__ void slot_kernel(const uint64_t* rows, const uint64_t* from, uint64_t count,
                            uint64_t* slot) {
    for (uint64_t j = thread_index(); j < count; j += thread_count())
        slot[rows[j]] = from ? from[j] : j;
}

template <class Map>
__global__ void row_spans_kernel(Map in, uint64_t rows, Span3* spans) {
    for (uint64_t r = thread_index(); r <= rows; r += thread_count()) {
        if (r == rows) {
            spans[r] = {0, 0, 0};
            continue;
        }
        const Source s = in.of(r);
        const Output& c = *s.column;
        spans[r] = {c.row_parts[s.row + 1] - c.row_parts[s.row],
                    first_ring(c, s.row + 1) - first_ring(c, s.row),
                    first_vertex(c, s.row + 1) - first_vertex(c, s.row)};
    }
}

template <class Map>
__global__ void merge_rows_kernel(Map in, uint64_t rows, const Span3* base, Output out) {
    for (uint64_t r = thread_index(); r <= rows; r += thread_count()) {
        out.row_parts[r] = base[r].parts;
        if (r == rows) continue;
        const Source s = in.of(r);
        out.states[r] = s.column->states[s.row];
        out.families[r] = s.column->families[s.row];
        out.dimensions[r] = s.column->dimensions[s.row];
    }
}

template <class Map>
__global__ void merge_parts_kernel(Map in, uint64_t rows, const Span3* base, Output out) {
    const Span3 total = base[rows];
    for (uint64_t p = thread_index(); p <= total.parts; p += thread_count()) {
        if (p == total.parts) {
            out.part_rings[p] = total.rings;
            continue;
        }
        const uint64_t r = row_holding(rows, p, [&](uint64_t i) { return base[i].parts; });
        const Source s = in.of(r);
        const Output& c = *s.column;
        const uint64_t from = c.row_parts[s.row] + (p - base[r].parts);
        out.part_rings[p] = base[r].rings + (c.part_rings[from] - first_ring(c, s.row));
    }
}

template <class Map>
__global__ void merge_rings_kernel(Map in, uint64_t rows, const Span3* base, Output out) {
    const Span3 total = base[rows];
    for (uint64_t q = thread_index(); q <= total.rings; q += thread_count()) {
        if (q == total.rings) {
            out.ring_coordinates[q] = total.vertices;
            continue;
        }
        const uint64_t r = row_holding(rows, q, [&](uint64_t i) { return base[i].rings; });
        const Source s = in.of(r);
        const Output& c = *s.column;
        const uint64_t from = first_ring(c, s.row) + (q - base[r].rings);
        out.ring_coordinates[q] =
            base[r].vertices + (c.ring_coordinates[from] - first_vertex(c, s.row));
    }
}

template <class Map>
__global__ void merge_vertices_kernel(Map in, uint64_t rows, const Span3* base, Output out) {
    const uint64_t total = base[rows].vertices;
    for (uint64_t v = thread_index(); v < total; v += thread_count()) {
        const uint64_t r = row_holding(rows, v, [&](uint64_t i) { return base[i].vertices; });
        const Source s = in.of(r);
        const uint64_t from = first_vertex(*s.column, s.row) + (v - base[r].vertices);
        for (int k = 0; k < 4; ++k) out.coordinates[4 * v + k] = s.column->coordinates[4 * from + k];
    }
}

template <class T>
__global__ void scatter_kernel(const T* from, const uint64_t* rows, uint64_t count, T* to) {
    for (uint64_t j = thread_index(); j < count; j += thread_count()) to[rows[j]] = from[j];
}

int launched(uint64_t* launches) {
    ++*launches;
    return int(cudaGetLastError());
}

Pairs pairs(const Output* columns, unsigned count, const Operand* a, const Operand* b) {
    Pairs in{{}, a, b};
    for (unsigned c = 0; c < count && c < kPairColumns; ++c) in.column[c] = columns[c];
    return in;
}

// The gather's column table, carried to the device in this functor's kernel
// parameters: a copy from pageable host memory may wait for the stream.
struct CopyTable {
    Output column[kGatherColumns];
    Output* table;
    __device__ void operator()(uint64_t c) const { table[c] = column[c]; }
};

// out row r = row in.of(r) for r < rows, in two steps: scan_rows writes the
// rows' scanned spans (rows + 1), write_rows copies them, allocating nothing;
// total is the copied rows' sum.
template <class Map>
int scan_rows(const Map& in, uint64_t rows, Span3* spans, Workspace& ws) {
    row_spans_kernel<<<grid(rows + 1, kThreads), kThreads, 0, ws.stream>>>(in, rows, spans);
    if (int s = launched(&ws.launches)) return s;
    return segments::exclusive_scan(spans, rows + 1, Add3{}, Span3{0, 0, 0}, ws);
}
template <class Map>
int write_rows(const Map& in, uint64_t rows, const Span3* spans, const Totals& total,
               const Output& out, Workspace& ws) {
    merge_rows_kernel<<<grid(rows + 1, kThreads), kThreads, 0, ws.stream>>>(in, rows, spans, out);
    if (int s = launched(&ws.launches)) return s;
    merge_parts_kernel<<<grid(total.parts + 1, kThreads), kThreads, 0, ws.stream>>>(
        in, rows, spans, out);
    if (int s = launched(&ws.launches)) return s;
    merge_rings_kernel<<<grid(total.rings + 1, kThreads), kThreads, 0, ws.stream>>>(
        in, rows, spans, out);
    if (int s = launched(&ws.launches)) return s;
    if (total.vertices) {
        merge_vertices_kernel<<<grid(total.vertices, kThreads), kThreads, 0, ws.stream>>>(
            in, rows, spans, out);
        if (int s = launched(&ws.launches)) return s;
    }
    return 0;
}
template <class Map>
int copy_rows(const Map& in, uint64_t rows, const Totals& total, const Output& out,
              Workspace& ws) {
    Scope scope(ws);
    auto* spans = scope.get<Span3>(rows + 1);
    if (int s = scan_rows(in, rows, spans, ws)) return s;
    return write_rows(in, rows, spans, total, out, ws);
}

}  // namespace

int curve_sizes(const Curves& in, const Selection& selection, const uint64_t* rows,
                uint64_t count, int operand, PairSpan* spans, Workspace& ws) {
    const CurveRows source{in, selection.operands, rows, operand};
    curve_spans_kernel<<<grid(count + 1, kThreads), kThreads, 0, ws.stream>>>(source, count,
                                                                              spans);
    if (int s = launched(&ws.launches)) return s;
    return segments::exclusive_scan(spans, count + 1, Add2{}, PairSpan{0, 0}, ws);
}

int pack_curves(const Curves& in, const Selection& selection, const uint64_t* rows,
                uint64_t count, int operand, const PairSpan* spans, PairSpan total,
                Scope& scope, Curves& out, Selection& selected) {
    Workspace& ws = scope.workspace();
    const CurveRows source{in, selection.operands, rows, operand};
    auto* row_curves = scope.get<uint64_t>(count + 1);
    auto* curve_points = scope.get<uint64_t>(total.curves + 1);
    auto* weights = in.weights ? scope.get<int8_t>(total.curves) : nullptr;
    auto* states = in.states ? scope.get<uint8_t>(count) : nullptr;
    auto* xy = scope.get<double>(2 * total.points);
    const bool paired = selection.composition == Composition::kOperandSides;
    auto* middle = paired ? scope.get<uint64_t>(count) : nullptr;
    auto* role = paired ? scope.get<RingRole>(total.curves) : nullptr;
    gather_rows_kernel<<<grid(count + 1, kThreads), kThreads, 0, ws.stream>>>(
        source, count, spans, row_curves, states, middle);
    if (int s = launched(&ws.launches)) return s;
    gather_curves_kernel<<<grid(total.curves + 1, kThreads), kThreads, 0, ws.stream>>>(
        source, count, spans, total, curve_points, weights, role);
    if (int s = launched(&ws.launches)) return s;
    if (total.points) {
        gather_points_kernel<<<grid(total.points, kThreads), kThreads, 0, ws.stream>>>(
            source, count, spans, total.points, xy);
        if (int s = launched(&ws.launches)) return s;
    }
    out = {xy, curve_points, row_curves, weights, states, count, total.curves, total.points};
    selected = selection;
    selected.operands = {middle, role};
    return 0;
}

namespace {

int gather_operand(const Curves& in, const Selection& selection, const uint64_t* rows,
                   uint64_t count, int operand, Scope& scope, Curves& out, Selection& selected) {
    auto& ws = scope.workspace();
    Scope scratch(ws);
    auto* spans = scratch.get<PairSpan>(count + 1);
    if (int s = curve_sizes(in, selection, rows, count, operand, spans, ws)) return s;
    PairSpan total{};
    ws.download(&total, spans + count, sizeof(total));
    return pack_curves(in, selection, rows, count, operand, spans, total, scope, out, selected);
}

}  // namespace

int gather_curves(const Curves& in, const Selection& selection, const uint64_t* rows,
                  uint64_t count, Scope& scope, Curves& out, Selection& selected) {
    return gather_operand(in, selection, rows, count, -1, scope, out, selected);
}

int operand_curves(const Curves& in, const Selection& selection, unsigned operand,
                    Scope& scope, Curves& out, Selection& selected) {
    return gather_operand(in, selection, nullptr, in.rows, int(operand), scope, out, selected);
}

int pair_sizes(const Output* columns, unsigned count, const Operand* a, const Operand* b,
               const uint64_t* rows, uint64_t bound, PairSpan* spans, PairSpan* total,
               Workspace& ws) {
    if (auto s = cub::DeviceTransform::Transform(cuda::counting_iterator<uint64_t>{0}, spans,
            int64_t(bound + 1), PairSpanOf{pairs(columns, count, a, b), rows, bound},
            cuda::stream_ref{ws.stream})) return int(s);
    ++ws.primitive_calls;
    if (int s = segments::exclusive_scan(spans, bound + 1, Add2{}, PairSpan{0, 0}, ws)) return s;
    if (!total) return 0;
    return int(cudaMemcpyAsync(total, spans + bound, sizeof(PairSpan), cudaMemcpyDeviceToDevice,
                               ws.stream));
}

int pack_pairs(const Output* columns, unsigned count, const Operand* a, const Operand* b,
               uint64_t rows, const PairSpan* spans, const PairSpan& total, Scope& scope,
               Curves& out, Selection& selected) {
    auto& ws = scope.workspace();
    const Pairs in = pairs(columns, count, a, b);
    auto* row_curves = scope.get<uint64_t>(rows + 1);
    auto* curve_points = scope.get<uint64_t>(total.curves + 1);
    auto* middle = scope.get<uint64_t>(rows);
    auto* roles = scope.get<RingRole>(total.curves);
    auto* states = scope.get<uint8_t>(rows);
    auto* xy = scope.get<double>(2 * total.points);
    pair_rows_kernel<<<grid(rows + 1), kThreads, 0, ws.stream>>>(in, rows, spans, row_curves,
                                                                 middle, states);
    if (int s = launched(&ws.launches)) return s;
    pair_curves_kernel<<<grid(total.curves + 1), kThreads, 0, ws.stream>>>(
        in, rows, spans, total, curve_points, roles);
    if (int s = launched(&ws.launches)) return s;
    if (total.points) {
        pair_points_kernel<<<grid(total.points), kThreads, 0, ws.stream>>>(
            in, rows, spans, total.points, xy);
        if (int s = launched(&ws.launches)) return s;
    }
    out = {xy, curve_points, row_curves, nullptr, states, rows, total.curves, total.points};
    selected = {Rule{}, {middle, roles}, Composition::kOperandSides};
    return 0;
}

int pair_outputs(const Output* columns, unsigned count, const Operand* a, const Operand* b,
                 uint64_t rows, Scope& scope, Curves& out, Selection& selected) {
    auto& ws = scope.workspace();
    auto* spans = scope.get<PairSpan>(rows + 1);
    if (int s = pair_sizes(columns, count, a, b, nullptr, rows, spans, nullptr, ws)) return s;
    PairSpan total{};
    ws.download(&total, spans + rows, sizeof total);
    return pack_pairs(columns, count, a, b, rows, spans, total, scope, out, selected);
}

int merge_columns(const Output& a, uint64_t a_rows, const Output& b, uint64_t count,
                  const uint64_t* rows, const uint64_t* from, const Totals& total,
                  const Output& out, Workspace& ws) {
    Scope scope(ws);
    auto* slot = scope.get<uint64_t>(a_rows);
    if (auto e = cudaMemsetAsync(slot, 0xff, a_rows * sizeof(uint64_t), ws.stream);
        e != cudaSuccess)
        return int(e);
    if (count) {
        slot_kernel<<<grid(count, kThreads), kThreads, 0, ws.stream>>>(rows, from, count, slot);
        if (int s = launched(&ws.launches)) return s;
    }
    return copy_rows(Columns{a, b, slot}, a_rows, total, out, ws);
}

int gather_rows(const Output& column, const uint64_t* rows, uint64_t count, const Totals& total,
                const Output& out, Workspace& ws) {
    return copy_rows(Gather{column, rows}, count, total, out, ws);
}

int plan_gather(const Output* columns, unsigned count, const Operand* from, uint64_t rows,
                Scope& scope, ColumnGather& gather) {
    auto& ws = scope.workspace();
    auto* table = scope.get<Output>(kGatherColumns);
    CopyTable copy{{}, table};
    for (unsigned c = 0; c < count && c < kGatherColumns; ++c) copy.column[c] = columns[c];
    if (auto s = cub::DeviceFor::Bulk(int64_t(kGatherColumns), copy, ws.stream)) return int(s);
    ++ws.primitive_calls;
    auto* spans = scope.get<Span3>(rows + 1);
    gather = {table, from, rows, spans};
    return scan_rows(Table{table, from}, rows, spans, ws);
}

int write_gather(const ColumnGather& gather, const Totals& total, const Output& out,
                 Workspace& ws) {
    return write_rows(Table{gather.table, gather.from}, gather.rows,
                      static_cast<const Span3*>(gather.spans), total, out, ws);
}

Totals gather_totals(const ColumnGather& gather, Workspace& ws) {
    Span3 total{};
    ws.download(&total, static_cast<const Span3*>(gather.spans) + gather.rows, sizeof(total));
    return {total.parts, total.rings, total.vertices};
}

int scatter_status(const uint32_t* from, const uint64_t* rows, uint64_t count, uint32_t* to,
                   cudaStream_t stream, uint64_t* launches) {
    if (!count) return 0;
    scatter_kernel<<<grid(count, kThreads), kThreads, 0, stream>>>(from, rows, count, to);
    return launched(launches);
}

int restore_retry_status(const uint32_t* retried, const uint64_t* rows, uint64_t count,
                          uint32_t* original, Result& result, Workspace& ws) {
    Scope scope(ws);
    auto* first = scope.get<uint64_t>(1);
    if (auto status = cudaMemsetAsync(first, 0xff, sizeof(uint64_t), ws.stream);
        status != cudaSuccess) return int(status);
    if (count) {
        const auto status = cub::DeviceFor::Bulk(int64_t(count),
            RetryStatus{retried, rows, original, first}, ws.stream);
        if (status != cudaSuccess) return int(status);
        ++ws.primitive_calls;
    }
    uint64_t key = kNone64;
    ws.download(&key, first, sizeof key);
    result.failure = key == kNone64 ? kNone : uint32_t(key & 15u);
    result.failed_stage = key == kNone64 ? 0 : uint32_t(key >> 36);
    result.failed_row = key == kNone64 ? kNone64 : (key >> 4) & UINT32_MAX;
    return 0;
}

int scatter_areas(const double* from, const uint64_t* rows, uint64_t count, double* to,
                  cudaStream_t stream, uint64_t* launches) {
    if (!count) return 0;
    scatter_kernel<<<grid(count, kThreads), kThreads, 0, stream>>>(from, rows, count, to);
    return launched(launches);
}

}  // namespace cugeo_geometry_cuda::region_union::detail

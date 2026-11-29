// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "generated_rows.hpp"
#include "region_union_harness.hpp"
#include "src/device/region_overlay.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>

namespace {

using namespace union_harness;
using namespace generated_rows;

// An output column read back whole, with its row statuses when asked for.
struct Column {
    ru::Result result;
    std::vector<uint8_t> states, families, dimensions;
    std::vector<uint64_t> row_parts, part_rings, ring_coordinates;
    std::vector<double> coordinates;
    std::vector<uint32_t> status;
};

// Engine output into device arrays kept for appending.
class RawSink : public ru::OutputSink {
  public:
    explicit RawSink(uint64_t rows, bool statuses = false) : rows(rows) {
        if (statuses) status = DeviceArray<uint32_t>(rows);
    }
    uint32_t* row_status(uint64_t) override { return status.data; }
    ru::Output allocate(const ru::Totals& t) override {
        totals = t;
        states = DeviceArray<uint8_t>(rows);
        families = DeviceArray<uint8_t>(rows);
        dimensions = DeviceArray<uint8_t>(rows);
        row_parts = DeviceArray<uint64_t>(rows + 1);
        part_rings = DeviceArray<uint64_t>(t.parts + 1);
        ring_coordinates = DeviceArray<uint64_t>(t.rings + 1);
        coordinates = DeviceArray<double>(4 * t.vertices);
        return output();
    }
    ru::Output output() const {
        return {states.data,     families.data,         dimensions.data, row_parts.data,
                part_rings.data, ring_coordinates.data, coordinates.data};
    }
    void read(Column& out) const {
        out.states = states.host(rows);
        out.families = families.host(rows);
        out.dimensions = dimensions.host(rows);
        out.row_parts = row_parts.host(rows + 1);
        out.part_rings = part_rings.host(totals.parts + 1);
        out.ring_coordinates = ring_coordinates.host(totals.rings + 1);
        out.coordinates = coordinates.host(4 * totals.vertices);
    }
    uint64_t rows;
    ru::Totals totals{};
    DeviceArray<uint32_t> status;
    DeviceArray<uint8_t> states, families, dimensions;
    DeviceArray<uint64_t> row_parts, part_rings, ring_coordinates;
    DeviceArray<double> coordinates;
};

ru::Result union_into(const buffer::Operand& source, const buffer::Params& params,
                      RawSink& sink, const ru::Options& options = {}) {
    TestWorkspace workspace;
    buffer::Curves c{};
    expect(buffer::make_curves(source, params, workspace, c) == 0, "buffer curves");
    const ru::Curves in{c.xy, c.curve_points, c.row_curves, nullptr, c.states,
                        c.rows, c.curves, c.points};
    const auto result = ru::run(in, ru::Selection{}, workspace, sink, nullptr, options);
    buffer::release_curves(c, workspace);
    checked(cudaDeviceSynchronize(), "union");
    expect(result.cuda_status == 0, "union CUDA status " + std::to_string(result.cuda_status));
    return result;
}

Column whole(const buffer::Operand& source, const buffer::Params& params,
             const ru::Options& options = {}) {
    RawSink sink(source.column.rows, true);
    Column out;
    out.result = union_into(source, params, sink, options);
    out.status = sink.status.host(source.column.rows);
    const bool written = out.result.failure == ru::kNone ||
                         options.on_failure == ru::OnFailure::kDropRows;
    if (written && !out.result.exceeds_points) sink.read(out);
    return out;
}

uint32_t status_of(const ru::Result& result) {
    return result.failure == ru::kNone ? ru::kRowOk : (result.failed_stage << 8) | result.failure;
}

bool earlier(const ru::Result& a, const ru::Result& b) {
    if (a.failed_stage != b.failed_stage) return a.failed_stage < b.failed_stage;
    if (a.failed_row != b.failed_row) return a.failed_row < b.failed_row;
    return a.failure < b.failure;
}

// Rows [begin, end) of the column in one run.
ru::Result range_into(const buffer::Operand& source, const buffer::Params& params,
                      uint64_t begin, uint64_t end, RawSink& sink,
                      const ru::Options& options = {}) {
    TestWorkspace workspace;
    buffer::RowRange range{};
    expect(buffer::slice_rows(source, begin, end, workspace, range) == 0, "slice rows");
    auto result = union_into(range.operand, params, sink, options);
    buffer::release_rows(range, workspace);
    checked(cudaDeviceSynchronize(), "slice");
    if (result.failure != ru::kNone) result.failed_row += begin;
    return result;
}

// The ranges' outputs appended in row order, or the least failure.
Column appended(std::vector<std::pair<ru::Result, std::unique_ptr<RawSink>>>& pieces,
                uint64_t rows) {
    Column out;
    for (const auto& [result, sink] : pieces) {
        if (result.failure != ru::kNone &&
            (out.result.failure == ru::kNone || earlier(result, out.result)))
            out.result = result;
        out.result.family_mask |= result.family_mask;
    }
    if (out.result.failure != ru::kNone) return out;
    ru::Totals totals{0, 0, 0};
    for (const auto& [result, p] : pieces)
        totals = {totals.parts + p->totals.parts, totals.rings + p->totals.rings,
                  totals.vertices + p->totals.vertices};
    RawSink all(rows);
    const ru::Output target = all.allocate(totals);
    ru::Bases at{0, 0, 0, 0};
    uint64_t calls = 0;
    for (const auto& [result, p] : pieces) {
        expect(ru::append_output(p->output(), p->rows, p->totals, at, target, nullptr,
                                     &calls) == 0,
               "append output");
        at = {at.rows + p->rows, at.parts + p->totals.parts, at.rings + p->totals.rings,
              at.vertices + p->totals.vertices};
    }
    checked(cudaDeviceSynchronize(), "append");
    all.read(out);
    return out;
}

// The column `k` rows at a time.
Column ranged(const buffer::Operand& source, const buffer::Params& params, uint64_t k) {
    std::vector<std::pair<ru::Result, std::unique_ptr<RawSink>>> pieces;
    for (uint64_t begin = 0; begin < source.column.rows; begin += k) {
        const uint64_t end = std::min(source.column.rows, begin + k);
        auto sink = std::make_unique<RawSink>(end - begin);
        const auto result = range_into(source, params, begin, end, *sink);
        pieces.emplace_back(result, std::move(sink));
    }
    return appended(pieces, source.column.rows);
}

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

// Why two columns differ (failure, then every output array bit for bit),
// or empty.
std::string difference(const Column& got, const Column& expected) {
    const auto& a = got.result;
    const auto& b = expected.result;
    if (a.failure != b.failure || a.failed_row != b.failed_row ||
        a.failed_stage != b.failed_stage)
        return "failure " + std::to_string(a.failure) + "@" + std::to_string(a.failed_row) +
               " stage " + std::to_string(a.failed_stage) + " vs " + std::to_string(b.failure) +
               "@" + std::to_string(b.failed_row) + " stage " + std::to_string(b.failed_stage);
    if (b.failure == ru::kNone &&
        (a.family_mask != b.family_mask || !same_bits(got.states, expected.states) ||
         !same_bits(got.families, expected.families) ||
         !same_bits(got.dimensions, expected.dimensions) ||
         !same_bits(got.row_parts, expected.row_parts) ||
         !same_bits(got.part_rings, expected.part_rings) ||
         !same_bits(got.ring_coordinates, expected.ring_coordinates) ||
         !same_bits(got.coordinates, expected.coordinates)))
        return "output arrays differ";
    return "";
}

// Why two runs differ in anything they report (failure, cap, row statuses,
// family mask, every output array), bit for bit, or empty.
std::string identical(const Column& got, const Column& expected) {
    const auto& a = got.result;
    const auto& b = expected.result;
    if (a.failure != b.failure || a.failed_row != b.failed_row ||
        a.failed_stage != b.failed_stage || a.exceeds_points != b.exceeds_points)
        return "failure " + std::to_string(a.failure) + "@" + std::to_string(a.failed_row) +
               " stage " + std::to_string(a.failed_stage) + " vs " + std::to_string(b.failure) +
               "@" + std::to_string(b.failed_row) + " stage " + std::to_string(b.failed_stage);
    if (!same_bits(got.status, expected.status)) return "row statuses differ";
    if (a.family_mask != b.family_mask || !same_bits(got.states, expected.states) ||
        !same_bits(got.families, expected.families) ||
        !same_bits(got.dimensions, expected.dimensions) ||
        !same_bits(got.row_parts, expected.row_parts) ||
        !same_bits(got.part_rings, expected.part_rings) ||
        !same_bits(got.ring_coordinates, expected.ring_coordinates) ||
        !same_bits(got.coordinates, expected.coordinates))
        return "output arrays differ";
    return "";
}

int compared = 0, refusing = 0, status_columns = 0, dropped_rows = 0;
std::map<uint32_t, int> stages;      // refusing columns per failure stage
std::map<uint32_t, int> row_stages;  // refusing rows (alone) per failure stage

// The row statuses of `stopped` (the column run with OnFailure::kStop) and
// of the column run with kDropRows, against each row run alone. Only rows
// either run marks are run alone: a row marked by neither stays in the
// column without the failing rows, which must then pass every check.
std::string statuses(const buffer::Operand& source, const buffer::Params& params,
                     const Column& stopped) {
    const uint64_t rows = source.column.rows;
    ru::Options drop;
    drop.on_failure = ru::OnFailure::kDropRows;
    Column got = whole(source, params, drop);
    std::vector<uint32_t> alone(rows, ru::kRowOk);
    for (uint64_t r = 0; r < rows; ++r)
        if (stopped.status[r] != ru::kRowOk || got.status[r] != ru::kRowOk) {
            RawSink sink(1);
            alone[r] = status_of(range_into(source, params, r, r + 1, sink));
        }
    ++status_columns;
    // kStop: the rows failing the column's failing check have their own
    // status; the others passed every check made.
    for (uint64_t r = 0; r < rows; ++r) {
        const bool at_stage = (alone[r] >> 8) == stopped.result.failed_stage;
        if (stopped.status[r] != (at_stage ? alone[r] : ru::kRowOk))
            return "stopped run: status of row " + std::to_string(r);
    }
    for (uint64_t r = 0; r < rows; ++r) {
        if (got.status[r] != alone[r]) return "dropping run: status of row " + std::to_string(r);
        dropped_rows += alone[r] != ru::kRowOk;
    }
    // The other rows: as the column without the failing rows writes them.
    std::vector<uint8_t> selected(rows, 1);
    if (source.selected != nullptr)
        checked(cudaMemcpy(selected.data(), source.selected, rows, cudaMemcpyDeviceToHost),
                "selection");
    for (uint64_t r = 0; r < rows; ++r)
        if (alone[r] != ru::kRowOk) selected[r] = 0;
    const DeviceArray<uint8_t> without(selected);
    auto masked = source;
    masked.selected = without.data;
    const Column expected = whole(masked, params);
    if (expected.result.failure != ru::kNone) return "the column without its failing rows fails";
    const auto failure = got.result;
    got.result = expected.result;
    got.result.family_mask = failure.family_mask;
    if (const auto why = difference(got, expected); !why.empty()) return "dropping run: " + why;
    if (failure.failure != stopped.result.failure ||
        failure.failed_row != stopped.result.failed_row ||
        failure.failed_stage != stopped.result.failed_stage)
        return "dropping run: lowest failure differs";
    return "";
}

int agree(const std::string& name, const buffer::Operand& source, double distance) {
    const buffer::Params params{distance, 8};
    const Column expected = whole(source, params);
    if (expected.result.failure != ru::kNone) {
        ++refusing;
        ++stages[expected.result.failed_stage];
    }
    int failures = 0;
    const uint64_t rows = source.column.rows;
    const std::vector<uint64_t> sizes =
        rows <= 24 ? std::vector<uint64_t>{1, 2, 5, rows - 1}
                   : std::vector<uint64_t>{7, 16, rows / 2, rows - 1};
    for (const uint64_t k : sizes) {
        if (k == 0 || k > rows) continue;
        const Column got = ranged(source, params, k);
        ++compared;
        if (const auto why = difference(got, expected); !why.empty()) {
            std::cerr << name << " at " << distance << " in ranges of " << k << ": " << why
                      << "\n";
            ++failures;
        }
    }
    if (const auto why = statuses(source, params, expected); !why.empty()) {
        std::cerr << name << " at " << distance << ": " << why << "\n";
        ++failures;
    }
    return failures;
}

// The column under a point cap its largest row fits (from that row's curve
// points, doubled while a row alone is over it): the engine runs it a range
// of rows at a time, which must report what the uncapped run does, stopping
// and dropping; and that row alone under a lower cap must stop the run with
// exceeds_points, no failure and no output.
int capped_agree(const std::string& name, const buffer::Operand& source,
                 double distance) {
    const buffer::Params params{distance, 8};
    uint64_t largest = 0, largest_row = 0, total = 0;
    {
        TestWorkspace workspace;
        buffer::Curves c{};
        expect(buffer::make_curves(source, params, workspace, c) == 0, "buffer curves");
        checked(cudaDeviceSynchronize(), "curves");
        std::vector<uint64_t> row_curves(c.rows + 1), curve_points(c.curves + 1);
        checked(cudaMemcpy(row_curves.data(), c.row_curves, row_curves.size() * 8,
                           cudaMemcpyDeviceToHost),
                "row curves");
        checked(cudaMemcpy(curve_points.data(), c.curve_points, curve_points.size() * 8,
                           cudaMemcpyDeviceToHost),
                "curve points");
        for (uint64_t r = 0; r < c.rows; ++r) {
            const uint64_t points = curve_points[row_curves[r + 1]] - curve_points[row_curves[r]];
            if (points > largest) largest = points, largest_row = r;
        }
        total = c.points;
        buffer::release_curves(c, workspace);
        checked(cudaDeviceSynchronize(), "release");
    }
    ru::Options options;
    Column got;
    for (options.max_points = largest;; options.max_points *= 2) {
        got = whole(source, params, options);
        if (!got.result.exceeds_points) break;
    }
    const uint64_t cap = options.max_points;
    std::printf("%s at %g under a cap of %llu of %llu points: %llu ranges\n", name.c_str(),
                distance, static_cast<unsigned long long>(cap),
                static_cast<unsigned long long>(total),
                static_cast<unsigned long long>(got.result.ranges));
    expect(got.result.ranges > 1, name + ": the column fits the cap");
    std::string why = identical(got, whole(source, params));
    if (why.empty()) {
        ru::Options drop = options, drop_whole;
        drop.on_failure = drop_whole.on_failure = ru::OnFailure::kDropRows;
        why = identical(whole(source, params, drop), whole(source, params, drop_whole));
        if (!why.empty()) why = "dropping: " + why;
    }
    if (why.empty()) {
        TestWorkspace workspace;
        buffer::RowRange one{};
        expect(buffer::slice_rows(source, largest_row, largest_row + 1, workspace, one) == 0,
               "slice rows");
        ru::Options under;
        under.max_points = largest - 1;
        const Column alone = whole(one.operand, params, under);
        buffer::release_rows(one, workspace);
        checked(cudaDeviceSynchronize(), "slice");
        if (!alone.result.exceeds_points || alone.result.failure != ru::kNone ||
            alone.result.totals.vertices != 0 || !alone.states.empty())
            why = "its largest row alone under a lower cap does not stop";
    }
    if (why.empty()) return 0;
    std::cerr << name << " at " << distance << " under a point cap: " << why << "\n";
    return 1;
}

namespace ov = cugeo_geometry_cuda::overlay;

// The fixture's operand pairs (and pairs of large noisy stars) as one
// column, a pair per row, under `operation`'s depth rule with the probed
// edges observed: under a cap its largest row fits, the engine's row ranges
// must give the uncapped run's failure (stopping and dropping) and, dropping
// the failing rows, its rows and observed edges (each with its column row).
int overlay_capped(uint32_t operation) {
    std::vector<std::vector<Polygon>> rows;
    std::vector<std::vector<int8_t>> weights;
    auto add = [&](const std::vector<Polygon>& a, const std::vector<Polygon>& b) {
        std::vector<Polygon> both = a;
        both.insert(both.end(), b.begin(), b.end());
        std::vector<int8_t> w(both.size(), ov::kLeftWeight);
        for (size_t k = a.size(); k < both.size(); ++k) w[k] = ov::kRightWeight;
        rows.push_back(std::move(both));
        weights.push_back(std::move(w));
    };
    const std::string root = std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/";
    for (const auto& c : read_tsv(root + "geometry-overlay-oracle.tsv")) {
        if (c.at("a_wkb").empty() || c.at("b_wkb").empty()) continue;
        try {
            const auto a = polygons_of(parse_wkb_hex(c.at("a_wkb")));
            const auto b = polygons_of(parse_wkb_hex(c.at("b_wkb")));
            if (!a.empty() && !b.empty()) add(a, b);
        } catch (const std::exception&) {
            // not WKB the fixture reader takes (a NULL operand)
        }
    }
    for (int i = 0; i < 6; ++i) {
        auto right = star(400 + 50 * i, 40 + i).parts;
        for (auto& ring : right[0])
            for (auto& p : ring) p = {0.8 * p.x + 0.5 * i, 0.8 * p.y - 1.0};
        add(star(500 + 40 * i, 30 + i).parts, right);
    }
    uint64_t largest = 0, total = 0;
    for (const auto& row : rows) {
        uint64_t points = 0;
        for (const auto& polygon : row)
            for (const auto& ring : polygon) points += ring.size();
        largest = std::max(largest, points);
        total += points;
    }
    const ru::Rule rule = ov::rule_of(operation);
    // Stopping: the same failure. Dropping (every row completes and is
    // observed): the same failure, observed edges and rows.
    ru::Options stop, drop;
    drop.on_failure = ru::OnFailure::kDropRows;
    const Outcome stopped = rows_under(rows, weights, rule, stop, true);
    const Outcome expected = rows_under(rows, weights, rule, drop, true);
    Outcome got, got_stopped;
    for (stop.max_points = largest;; stop.max_points *= 2) {
        got_stopped = rows_under(rows, weights, rule, stop, true);
        if (!got_stopped.result.exceeds_points) break;
    }
    drop.max_points = stop.max_points;
    got = rows_under(rows, weights, rule, drop, true);
    std::printf("overlay operation %u, %zu rows under a cap of %llu of %llu points: %llu "
                "ranges (failure %u at row %llu)\n",
                operation, rows.size(), static_cast<unsigned long long>(stop.max_points),
                static_cast<unsigned long long>(total),
                static_cast<unsigned long long>(got.result.ranges), expected.result.failure,
                static_cast<unsigned long long>(expected.result.failed_row));
    auto same_failure = [](const ru::Result& a, const ru::Result& b) {
        return a.failure == b.failure && a.failed_row == b.failed_row &&
               a.failed_stage == b.failed_stage && a.exceeds_points == b.exceeds_points;
    };
    std::string why;
    if (got.result.ranges < 2 || got_stopped.result.ranges < 2) why = "the column fits the cap";
    else if (!same_failure(got_stopped.result, stopped.result)) why = "stopping: failure differs";
    else if (!same_failure(got.result, expected.result)) why = "dropping: failure differs";
    else if (got.direction != expected.direction || got.depths != expected.depths ||
             got.edge_rows != expected.edge_rows)
        why = "observed edges differ";
    else if (got.result.family_mask != expected.result.family_mask ||
             got.rows.size() != expected.rows.size() || got.rows.size() != rows.size())
        why = "output differs";
    for (size_t r = 0; why.empty() && r < got.rows.size(); ++r)
        if (row_digest(got.rows[r].first, got.rows[r].second) !=
            row_digest(expected.rows[r].first, expected.rows[r].second))
            why = "row " + std::to_string(r) + " differs";
    if (why.empty()) return 0;
    std::cerr << "overlay operation " << operation << " under a point cap: " << why << "\n";
    return 1;
}

std::vector<Geometry> oracle_inputs() {
    const std::string root = std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/";
    std::vector<Geometry> rows;
    for (const char* file : {"buffer-oracle.tsv", "buffer-snap-oracle.tsv",
                             "region-union-oracle.tsv"})
        for (const auto& c : read_tsv(root + file)) rows.push_back(parse_wkb_hex(c.at("input_wkb")));
    return rows;
}

struct Held {
    HostColumn host;
    std::unique_ptr<DeviceColumn> device;
    DeviceArray<uint8_t> selected;
    buffer::Operand source(bool with_selection = false) const {
        auto s = region_source_of(*device);
        if (with_selection) s.selected = selected.data;
        return buffer::buffer_operand(s);
    }
};

Held hold(const std::vector<Geometry>& rows, bool nulls) {
    Held h;
    std::vector<uint8_t> selected;
    for (size_t i = 0; i < rows.size(); ++i) {
        h.host.add(rows[i]);
        selected.push_back(i % 3 != 1);
        if (nulls && i % 9 == 4) {
            h.host.add_null();
            selected.push_back(1);
        }
    }
    if (nulls) {
        h.host.add(Geometry{3, {}});  // EMPTY
        selected.push_back(1);
    }
    h.device = std::make_unique<DeviceColumn>(h.host);
    h.selected = DeviceArray<uint8_t>(selected);
    return h;
}

// The refusing rows among `rows` at `distance`, each with its stage: the
// rows a run of them all with OnFailure::kDropRows marks, each confirmed
// by its run alone.
std::vector<std::pair<uint32_t, Geometry>> refusing_rows(const std::vector<Geometry>& rows,
                                                         double distance) {
    const buffer::Params params{distance, 8};
    ru::Options drop;
    drop.on_failure = ru::OnFailure::kDropRows;
    const auto column = hold(rows, false);
    const Column marked = whole(column.source(), params, drop);
    std::vector<std::pair<uint32_t, Geometry>> out;
    for (size_t r = 0; r < rows.size(); ++r) {
        if (marked.status[r] == ru::kRowOk) continue;
        const auto h = hold({rows[r]}, false);
        const uint32_t alone = status_of(whole(h.source(), params).result);
        expect(alone == marked.status[r],
               "refusing row " + std::to_string(r) + ": its status differs from its run alone");
        out.emplace_back(alone >> 8, rows[r]);
        ++row_stages[alone >> 8];
    }
    return out;
}

}  // namespace

// Usage: cugeo_geometry_cuda_buffer_row_ranges [--overlays] (only the overlay
// columns under a point cap).
int main(int argc, char** argv) {
    try {
        int failures = 0;
        if (argc > 1 && std::string(argv[1]) == "--overlays") {
            for (const uint32_t op :
                 {ov::kIntersection, ov::kDifference, ov::kUnion, ov::kSymDifference})
                failures += overlay_capped(op);
            return failures ? 1 : 0;
        }
        const auto inputs = oracle_inputs();
        const auto oracle = hold(inputs, true);
        {
            HostColumn compact, dense;
            const std::vector<uint64_t> ids{2, 9, 22};
            std::vector<uint64_t> keys;
            for (size_t i = 0; i < ids.size(); ++i) {
                compact.add(inputs.at(i));
                keys.push_back(2 * ids[i]);
            }
            compact.add_null();
            keys.push_back(UINT64_MAX);
            for (uint64_t row = 0; row <= ids.back(); ++row) {
                const auto at = std::find(ids.begin(), ids.end(), row);
                if (at == ids.end()) dense.add_null();
                else dense.add(inputs.at(size_t(at - ids.begin())));
            }
            DeviceColumn packed(compact), full(dense);
            DeviceArray<uint64_t> device_keys(keys);
            std::vector<uint8_t> selected(dense.states.size(), 1);
            selected[ids[1]] = 0;
            DeviceArray<uint8_t> device_selected(selected);
            auto mapped = buffer::buffer_operand(region_source_of(packed));
            mapped.column.rows = dense.states.size();
            mapped.column.operand_rows = {device_keys.data, keys.size()};
            auto native = buffer::buffer_operand(region_source_of(full));
            const buffer::Params params{0.5, 8};
            for (bool mask : {false, true}) {
                mapped.selected = native.selected = mask ? device_selected.data : nullptr;
                const auto expected = whole(native, params);
                expect(difference(whole(mapped, params), expected).empty(),
                       "compact Buffer payload and original row domain");
                for (uint64_t width : {1, 2, 5, 11})
                    expect(difference(ranged(mapped, params, width), expected).empty(),
                           "compact Buffer sliced payload and original row domain");
            }
        }
        const double distances[] = {0.5, -0.3, 0.25, 0.001, 0.1, -1e-3};
        for (const double d : distances) {
            failures += agree("oracle inputs", oracle.source(), d);
            failures += agree("oracle inputs, selected", oracle.source(true), d);
        }
        std::vector<Geometry> mixed;
        for (int i = 0; i < 120; ++i)
            mixed.push_back(i % 40 == 7 ? star(1500, i) : (i % 3 ? star(8 + i % 13, i) : walk(5 + i % 7, i)));
        const auto generated = hold(mixed, true);
        failures += agree("mixed sizes", generated.source(), 0.4);
        {
            std::vector<Geometry> odd;
            for (const auto& g : non_finite_rows()) odd.push_back(star(9, odd.size())), odd.push_back(g);
            const auto column = hold(odd, true);
            for (const double d : {0.05, 0.3, -0.1})
                failures += agree("non-finite rows", column.source(), d);
        }
        failures += agree("mixed sizes, selected", generated.source(true), -0.05);
        {
            const std::vector<double> coordinates{0, 0, 0, 0, 9, 9, 0, 0, 1.5, -2.25, 0, 0,
                                                  1e6, 2e6, 0, 0, 3, 3, 0, 0};
            std::vector<uint8_t> states{2, 0, 2, 2, 2}, dimensions(5, 0), selected{1, 1, 0, 1, 1};
            DeviceArray<double> c(coordinates);
            DeviceArray<uint8_t> s(states), dim(dimensions), sel(selected);
            cugeo_geometry_cuda_cpp_function_source source{};
            source.points = {c.data, s.data, dim.data, 5, {}};
            source.rows = 5;
            failures += agree("points", buffer::buffer_operand(source), 0.75);
            source.selected = sel.data;
            failures += agree("points, selected", buffer::buffer_operand(source), 2.0);
        }
        // Refusing rows: each distance's refusals, the latest stage first and
        // the earliest last, among ordinary rows.
        for (const double d : distances) {
            auto refused = refusing_rows(inputs, d);
            if (refused.empty()) continue;
            std::stable_sort(refused.begin(), refused.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            // Every row twice: under a cap its largest row fits, the column
            // then needs more than one range whatever the number of refusals.
            std::vector<Geometry> rows;
            for (int copy = 0; copy < 2; ++copy) {
                for (size_t i = 0; i < refused.size(); ++i) {
                    rows.push_back(star(12 + int(i), int(i)));
                    rows.push_back(refused[i].second);
                }
                rows.push_back(walk(20, 99));
            }
            std::printf("refusing rows at %g, stages alone:", d);
            for (const auto& r : refused) std::printf(" %u", r.first);
            const auto column = hold(rows, true);
            const auto result = whole(column.source(), {d, 8}).result;
            std::printf("; the column: row %llu, stage %u\n",
                        static_cast<unsigned long long>(result.failed_row), result.failed_stage);
            failures += agree("refusing rows at " + std::to_string(d), column.source(), d);
            failures += capped_agree("refusing rows", column.source(), d);
        }
        failures += capped_agree("oracle inputs", oracle.source(), 0.5);
        failures += capped_agree("oracle inputs", oracle.source(), 0.25);
        failures += capped_agree("mixed sizes, selected", generated.source(true), -0.05);
        for (const uint32_t op :
             {ov::kIntersection, ov::kDifference, ov::kUnion, ov::kSymDifference})
            failures += overlay_capped(op);
        std::printf("row statuses: %d columns, %d failing rows dropped\n", status_columns,
                    dropped_rows);
        std::printf("buffer row ranges: %d ranged runs compared, %d refusing columns (stages:",
                    compared, refusing);
        for (const auto& [stage, count] : stages) std::printf(" %u x%d", stage, count);
        std::printf("; refusing rows alone, stages:");
        for (const auto& [stage, count] : row_stages) std::printf(" %u x%d", stage, count);
        std::printf(")\n");
        if (failures) {
            std::cerr << failures << " difference(s)\n";
            return 1;
        }
        std::printf("buffer row ranges: identical to the whole column\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}

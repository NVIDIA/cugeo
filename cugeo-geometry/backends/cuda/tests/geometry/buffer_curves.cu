// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Expected offset-curve rings come from tools/geometry_buffer_oracle.py.
// Curve-only cases exclude rings that need union; comparisons use BUFFER tolerance.

#include "region_union_harness.hpp"

#include <cstdio>
#include <iostream>

namespace {

using namespace buffer_fixture;
namespace buffer = cugeo_geometry_cuda::buffer;

struct Curves {
    std::vector<Ring> rings;           // non-empty curves in slot order
    std::vector<uint64_t> row_curves;  // per row: first non-empty curve
    std::vector<uint8_t> states;       // per row, as the passes read it
};

// *peak: the passes' workspace high-water mark in requested bytes, curves
// included.
Curves run(const cugeo_geometry_cuda_cpp_function_source& source, const buffer::Params& params,
           uint64_t* peak = nullptr) {
    union_harness::TestWorkspace workspace;
    buffer::Curves device{};
    expect(buffer::make_curves(buffer::buffer_operand(source), params, workspace, device) == 0,
           "make_curves");
    checked(cudaDeviceSynchronize(), "curve passes");
    const uint64_t slots = device.curves;
    const auto offsets = union_harness::DeviceView<uint64_t>{device.curve_points}.host(slots + 1);
    const auto points = union_harness::DeviceView<double>{device.xy}.host(2 * offsets[slots]);
    const auto row_slots = union_harness::DeviceView<uint64_t>{device.row_curves}.host(source.rows + 1);
    Curves out;
    out.states = union_harness::DeviceView<uint8_t>{device.states}.host(source.rows);
    if (peak) *peak = workspace.peak();
    buffer::release_curves(device, workspace);
    uint64_t row = 0;
    for (uint64_t slot = 0; slot < slots; ++slot) {
        while (row <= source.rows && row_slots[row] <= slot) {
            out.row_curves.push_back(out.rings.size());
            ++row;
        }
        if (offsets[slot + 1] == offsets[slot]) continue;
        Ring ring;
        for (uint64_t k = offsets[slot]; k < offsets[slot + 1]; ++k)
            ring.push_back({points[2 * k], points[2 * k + 1]});
        out.rings.push_back(std::move(ring));
    }
    while (row <= source.rows) {
        out.row_curves.push_back(out.rings.size());
        ++row;
    }
    return out;
}

cugeo_geometry_cuda_cpp_function_source region_source(const DeviceColumn& column) {
    cugeo_geometry_cuda_cpp_function_source source{};
    source.zones = column.zones();
    source.region = 1;
    source.rows = column.rows;
    return source;
}

buffer::Params params_of(const Row& row) {
    return {std::stod(row.at("distance")), std::stoi(row.at("quad_segs"))};
}

std::vector<Ring> row_rings(const Curves& curves, uint64_t row) {
    return {curves.rings.begin() + curves.row_curves[row],
            curves.rings.begin() + curves.row_curves[row + 1]};
}

// Each curve case against the reference's rings by the BUFFER tolerance
// (buffer_fixture.hpp): the same vertex counts and directions, each ring
// following the other within tau in ring order; a resolution-limited row by
// boundaries and area only.
int oracle(const std::vector<Row>& cases) {
    int failures = 0, exact = 0, within = 0, limited = 0, checked_cases = 0;
    double worst = 0.0;
    for (const auto& c : cases) {
        HostColumn host;
        const auto input = parse_wkb_hex(c.at("input_wkb"));
        host.add(input);
        DeviceColumn column(host);
        const auto curves = run(region_source(column), params_of(c));
        if (c.at("kind") != "curve") continue;
        ++checked_cases;
        const std::string& name = c.at("name");
        const double distance = std::stod(c.at("distance"));
        const double tau = buffer_tolerance(input, distance);
        std::vector<Ring> expected;
        for (const auto& polygon : parse_wkb_hex(c.at("output_wkb")).parts)
            for (const auto& ring : polygon) expected.push_back(ring);
        const bool counts_free = resolution_limited(input, distance);
        double seen = 0.0;
        std::string diff = compare_ring_sets_within(expected, curves.rings, tau, !counts_free, &seen);
        if (diff.empty() && counts_free) {
            std::vector<Polygon> want, have;
            for (const auto& ring : expected) want.push_back({ring});
            for (const auto& ring : curves.rings) have.push_back({ring});
            const double error = std::fabs(polygons_area(have) - polygons_area(want));
            if (!(error <= area_bound(want, have, tau)))
                diff = "area differs by " + std::to_string(error);
        }
        if (!diff.empty()) {
            ++failures;
            std::cerr << name << ": " << diff << "\n";
            continue;
        }
        worst = std::fmax(worst, seen / tau);
        if (counts_free) {
            ++limited;
            std::printf("resolution-limited %s\n", name.c_str());
        } else if (same_ring_sets(expected, curves.rings)) {
            ++exact;
        } else {
            ++within;
        }
    }
    std::printf("buffer curves: %d curve cases: %d equal, %d within tau (largest boundary "
                "distance %.3g tau), %d resolution-limited\n",
                checked_cases, exact, within, worst, limited);
    return failures;
}

// Rows of `host` selected so that they hold at most half its vertices (the
// selection the curve passes gather): odd rows, the largest dropped first.
std::vector<uint8_t> sparse_selection(const HostColumn& host) {
    const uint64_t rows = host.states.size();
    std::vector<uint64_t> size(rows);
    std::vector<uint8_t> selected(rows, 0);
    uint64_t total = 0, picked = 0;
    for (uint64_t row = 0; row < rows; ++row) {
        const uint64_t r0 = host.part_rings[host.row_parts[row]];
        const uint64_t r1 = host.part_rings[host.row_parts[row + 1]];
        size[row] = host.ring_coordinates[r1] - host.ring_coordinates[r0];
        total += size[row];
        if (row % 2) {
            selected[row] = 1;
            picked += size[row];
        }
    }
    while (2 * picked > total) {
        uint64_t largest = rows;
        for (uint64_t row = 0; row < rows; ++row)
            if (selected[row] && (largest == rows || size[row] > size[largest])) largest = row;
        selected[largest] = 0;
        picked -= size[largest];
    }
    return selected;
}

// Every row of a many-row column (with an EMPTY row and a NULL row, whose
// storage holds a polygon it never reads) gets the curves of its one-row
// run; under a selection of at most half the vertices, every selected row
// gets its curves in the whole column's run and every other row reads as
// NULL with none.
int batch(const std::vector<Row>& cases, double distance) {
    HostColumn host;
    std::vector<Geometry> inputs;
    for (const auto& c : cases) {
        inputs.push_back(parse_wkb_hex(c.at("input_wkb")));
        host.add(inputs.back());
        if (inputs.size() == 3) {
            host.add(inputs.back());
            host.states.back() = 0;
        }
    }
    DeviceColumn column(host);
    const buffer::Params params{distance, 8};
    const auto all = run(region_source(column), params);
    int failures = 0;
    uint64_t row = 0;
    for (size_t i = 0; i < inputs.size(); ++i, ++row) {
        if (i == 3) {
            expect(all.row_curves[row] == all.row_curves[row + 1], "a NULL row has no curves");
            ++row;
        }
        HostColumn one;
        one.add(inputs[i]);
        DeviceColumn single(one);
        const auto alone = run(region_source(single), params);
        const auto diff = compare_ring_sets(alone.rings, row_rings(all, row));
        if (!diff.empty()) {
            ++failures;
            std::cerr << "batch row " << row << " (" << cases[i].at("name") << "): " << diff << "\n";
        }
    }
    const auto selected = sparse_selection(host);
    DeviceArray<uint8_t> device_selected(selected);
    auto source = region_source(column);
    source.selected = device_selected.data;
    const auto some = run(source, params);
    uint64_t compared = 0;
    for (uint64_t r = 0; r < column.rows; ++r) {
        const bool read = selected[r] != 0;
        const auto diff = compare_ring_sets(read ? row_rings(all, r) : std::vector<Ring>{},
                                            row_rings(some, r));
        if (!diff.empty() || some.states[r] != (read ? all.states[r] : 0)) {
            ++failures;
            std::cerr << "selected batch row " << r << ": " << diff << "\n";
        }
        compared += read;
    }
    expect(compared != 0, "the selection reads a row");
    return failures;
}

// A point column and a selection: the same circles as the region layout.
int points_and_selection() {
    const std::vector<P> points{{0, 0}, {1.5, -2.25}, {1e6, 2e6}};
    std::vector<double> coordinates;
    std::vector<uint8_t> states{2, 0, 2, 2}, dimensions(4, 0);
    HostColumn region;
    for (size_t i = 0; i < 4; ++i) {
        const P p = i == 1 ? P{9, 9} : points[i == 0 ? 0 : i - 1];
        coordinates.insert(coordinates.end(), {p.x, p.y, 0, 0});
        if (states[i] == 0) region.add_null();
        else region.add({1, {{Ring{p}}}});
    }
    DeviceArray<double> device_coordinates(coordinates);
    DeviceArray<uint8_t> device_states(states), device_dimensions(dimensions);
    cugeo_geometry_cuda_cpp_function_source point_source{};
    point_source.points = {device_coordinates.data, device_states.data, device_dimensions.data,
                           4, {}};
    point_source.rows = 4;
    DeviceColumn column(region);
    const buffer::Params params{0.75, 8};
    const auto from_points = run(point_source, params);
    const auto from_region = run(region_source(column), params);
    int failures = compare_ring_sets(from_region.rings, from_points.rings).empty() ? 0 : 1;
    if (from_points.rings.size() != 3) ++failures;
    // Deselecting row 2 reads it as NULL.
    std::vector<uint8_t> selected{1, 1, 0, 1};
    DeviceArray<uint8_t> device_selected(selected);
    point_source.selected = device_selected.data;
    const auto picked = run(point_source, params);
    if (picked.rings.size() != 2 || picked.row_curves[2] != picked.row_curves[3]) ++failures;
    if (picked.states != std::vector<uint8_t>{2, 0, 0, 2}) ++failures;
    // A selection of at most half the rows (gathered): row 3 alone.
    DeviceArray<uint8_t> last(std::vector<uint8_t>{0, 0, 0, 1});
    point_source.selected = last.data;
    const auto alone = run(point_source, params);
    if (!compare_ring_sets(row_rings(from_points, 3), alone.rings).empty() ||
        alone.row_curves != std::vector<uint64_t>{0, 0, 0, 0, 1} ||
        alone.states != std::vector<uint8_t>{0, 0, 0, 2})
        ++failures;
    if (failures) std::cerr << "points and selection: mismatch\n";
    return failures;
}

// A selection's curve passes hold scratch for the selected rows, not the
// column: one selected row of 4096 holds less than a tenth of the workspace
// bytes the whole column holds, and exactly the bytes it holds when every
// unselected ring has 64 vertices instead of 8 (same rows, parts and rings;
// only the unread geometry differs).
int selection_scratch() {
    constexpr uint64_t kRows = 4096, kPicked = kRows / 2 + 1;
    const auto column_of = [&](int unselected_vertices) {
        HostColumn host;
        for (uint64_t i = 0; i < kRows; ++i) {
            const double x = 3.0 * double(i % 64), y = 3.0 * double(i / 64);
            const int n = i == kPicked ? 8 : unselected_vertices;
            Ring ring;
            for (int k = 0; k < n; ++k) {
                const double t = 2 * M_PI * k / n;
                ring.push_back({x + 0.5 * std::cos(t), y + 0.5 * std::sin(t)});
            }
            ring.push_back(ring.front());
            host.add({3, {{ring}}});
        }
        return host;
    };
    const buffer::Params params{0.5, 8};
    std::vector<uint8_t> selected(kRows, 0);
    selected[kPicked] = 1;
    DeviceArray<uint8_t> device_selected(selected);
    DeviceColumn octagons(column_of(8)), denser(column_of(64));
    uint64_t whole = 0, one = 0, one_denser = 0;
    run(region_source(octagons), params, &whole);
    auto source = region_source(octagons);
    source.selected = device_selected.data;
    const auto picked = run(source, params, &one);
    source = region_source(denser);
    source.selected = device_selected.data;
    const auto picked_denser = run(source, params, &one_denser);
    int failures = 0;
    if (picked.rings.size() != 1 ||
        !compare_ring_sets(picked.rings, picked_denser.rings).empty())
        ++failures;
    if (10 * one >= whole || one_denser != one) {
        std::cerr << "selection scratch: " << one << " bytes for one row of " << kRows << ", "
                  << one_denser << " with denser unread rows, " << whole << " for every row\n";
        ++failures;
    }
    return failures;
}

}  // namespace

int main() {
    try {
        const std::string fixtures =
            std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/";
        const auto cases = read_tsv(fixtures + "buffer-oracle.tsv");
        auto all = cases;
        for (auto& c : read_tsv(fixtures + "buffer-max-quad-oracle.tsv"))
            all.push_back(std::move(c));
        int failures = oracle(all);
        failures += batch(cases, 0.5);
        failures += batch(cases, -0.25);
        failures += points_and_selection();
        failures += selection_scratch();
        if (failures) {
            std::cerr << failures << " failure(s)\n";
            return 1;
        }
        std::printf("buffer curves: all checks passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}

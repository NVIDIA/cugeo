// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda::overlay::LowerParts over hand-labelled probed edges, the labels
// the reference's overlay gives them (independent of the engine): a shared edge is
// an intersection line in its first copy's direction; a corner both
// boundaries reach is an intersection point; a spike (a collapse of the left
// operand) inside or outside the right operand is a line under each
// operation exactly as the reference keeps it; a line whose left operand's
// location is interior is dropped from a row with polygons; a row observed
// again (through row ids) keeps only its latest observation; points in a
// snap-rounding grid are scaled by 2^unit; rows come out in row order,
// lines before points. Each observation's counts are read between its two
// phases, as the engine reads them; an observer with marks gives the same
// rows contacts without writing parts.
#include "region_union_harness.hpp"
#include "src/device/region_overlay.h"

#include <cstdio>
#include <iostream>
#include <vector>

namespace {

using namespace buffer_fixture;
namespace ov = cugeo_geometry_cuda::overlay;
namespace ru = cugeo_geometry_cuda::region_union;

// Curve weights: 0 left (+1), 1 right (+4), 2 left reversed, 3 right reversed.
const std::vector<int8_t> kWeights{1, 4, -1, -4};

struct Edge {
    Ring points;
    uint64_t curve;
    int8_t left, right;
    uint64_t copy_of;  // the row's lowest coincident edge (its own index when none)
};

struct Observation {
    std::vector<std::vector<Edge>> rows;
    uint64_t first_row = 0;
    std::vector<uint64_t> row_ids;  // empty: row r
    std::vector<int32_t> unit;      // empty: no grid
};

struct Part {
    uint8_t kind;
    Ring points;
};

// The observation's device arrays and edges, alive until the stream drains.
struct Probed {
    DeviceArray<double> xy;
    DeviceArray<uint64_t> edge_points, row_edges, row_ids, representative, run_curve;
    DeviceArray<int8_t> depths, direction, weights;
    DeviceArray<int32_t> unit;
    ru::ProbedEdges edges{};
};

Probed probe(const Observation& o, cudaStream_t stream) {
    std::vector<double> xy;
    std::vector<uint64_t> edge_points{0}, row_edges{0}, representative, run_curve;
    std::vector<int8_t> depths;
    for (const auto& row : o.rows) {
        const uint64_t base = edge_points.size() - 1;
        for (const auto& e : row) {
            for (const auto& p : e.points) xy.insert(xy.end(), {p.x, p.y});
            edge_points.push_back(xy.size() / 2);
            depths.insert(depths.end(), {e.left, e.right});
            representative.push_back(base + e.copy_of);
            run_curve.push_back(e.curve);
        }
        row_edges.push_back(edge_points.size() - 1);
    }
    Probed p{DeviceArray<double>(xy, stream),
             DeviceArray<uint64_t>(edge_points, stream),
             DeviceArray<uint64_t>(row_edges, stream),
             DeviceArray<uint64_t>(o.row_ids, stream),
             DeviceArray<uint64_t>(representative, stream),
             DeviceArray<uint64_t>(run_curve, stream),
             DeviceArray<int8_t>(depths, stream),
             DeviceArray<int8_t>(std::vector<int8_t>(depths.size() / 2, 0), stream),
             DeviceArray<int8_t>(kWeights, stream),
             DeviceArray<int32_t>(o.unit, stream)};
    p.edges = {p.xy.data, p.edge_points.data, p.row_edges.data, p.direction.data,
               p.depths.data, o.rows.size(), edge_points.size() - 1, o.first_row,
               o.row_ids.empty() ? nullptr : p.row_ids.data};
    p.edges.representative = p.representative.data;
    p.edges.run_curve = p.run_curve.data;
    p.edges.weights = p.weights.data;
    p.edges.unit = o.unit.empty() ? nullptr : p.unit.data;
    return p;
}

// Both phases of one observation, its counts read between them.
void observe(ov::LowerParts& parts, const ru::ProbedEdges& edges,
             union_harness::TestWorkspace& workspace, cudaStream_t stream) {
    DeviceArray<uint64_t> counts(std::vector<uint64_t>(ru::kObservedCounts, 0), stream);
    checked(cudaError_t(parts.probed(edges, counts.data, workspace)), "probed");
    checked(cudaStreamSynchronize(stream), "counts");
    const std::vector<uint64_t> host = counts.host();
    checked(cudaError_t(parts.counted(host.data(), workspace)), "counted");
}

// The parts of `rows` rows after the observations, given which rows have
// polygons.
std::vector<std::vector<Part>> lower(uint32_t operation, const std::vector<Observation>& seen,
                                     const std::vector<bool>& polygons) {
    const uint64_t rows = polygons.size();
    cudaStream_t stream{};
    // Blocking: the workspace downloads on the legacy stream.
    checked(cudaStreamCreate(&stream), "create stream");
    std::vector<std::vector<Part>> out(rows);
    {
        union_harness::TestWorkspace workspace;
        workspace.stream = stream;
        std::vector<uint64_t> row_polygons{0};
        for (bool p : polygons) row_polygons.push_back(row_polygons.back() + (p ? 1 : 0));
        DeviceArray<uint64_t> polygon_offsets(row_polygons, stream);
        ov::LowerParts parts(operation, rows, workspace);
        DeviceArray<uint32_t> marks(std::vector<uint32_t>(rows, 7), stream);
        ov::LowerParts marked(operation, rows, workspace, marks.data);
        std::vector<Probed> probed;
        for (const auto& o : seen) {
            probed.push_back(probe(o, stream));
            observe(parts, probed.back().edges, workspace, stream);
            observe(marked, probed.back().edges, workspace, stream);
        }
        ov::LowerColumn column;
        checked(cudaError_t(parts.collect(polygon_offsets.data, column)), "collect");
        std::vector<uint8_t> contacts(rows, 7);
        DeviceArray<uint8_t> contact_flags(contacts, stream);
        checked(cudaError_t(marked.contacts(polygon_offsets.data, contact_flags.data)),
                "contacts");
        checked(cudaStreamSynchronize(stream), "lower stream");
        contacts = contact_flags.host();
        if (column.count) {
            std::vector<ov::LowerPart> host(column.count);
            std::vector<uint64_t> row_parts(rows + 1);
            checked(cudaMemcpy(host.data(), column.parts, host.size() * sizeof(ov::LowerPart),
                               cudaMemcpyDeviceToHost),
                    "parts");
            checked(cudaMemcpy(row_parts.data(), column.row_parts, row_parts.size() * 8,
                               cudaMemcpyDeviceToHost),
                    "row parts");
            uint64_t points = 0;
            for (const auto& p : host) points = std::max(points, p.first + p.points);
            std::vector<double> xy(2 * points);
            checked(cudaMemcpy(xy.data(), column.xy, xy.size() * 8, cudaMemcpyDeviceToHost),
                    "xy");
            for (uint64_t r = 0; r < rows; ++r) {
                for (uint64_t j = row_parts[r]; j < row_parts[r + 1]; ++j) {
                    expect(host[j].row == r, "parts ordered by row");
                    Ring ring;
                    for (uint64_t i = 0; i < host[j].points; ++i)
                        ring.push_back({xy[2 * (host[j].first + i)],
                                        xy[2 * (host[j].first + i) + 1]});
                    out[r].push_back({host[j].kind, ring});
                }
            }
        }
        for (uint64_t r = 0; r < rows; ++r)
            expect(contacts[r] == (out[r].empty() ? 0 : 1), "contacts mark rows with parts");
    }
    checked(cudaStreamDestroy(stream), "destroy stream");
    return out;
}

void same(const std::vector<std::vector<Part>>& got, const std::vector<std::vector<Part>>& want,
          const std::string& what) {
    expect(got.size() == want.size(), what + ": rows");
    for (size_t r = 0; r < got.size(); ++r) {
        expect(got[r].size() == want[r].size(), what + ": row " + std::to_string(r) + " parts " +
                                                     std::to_string(got[r].size()));
        for (size_t j = 0; j < got[r].size(); ++j)
            expect(got[r][j].kind == want[r][j].kind && got[r][j].points == want[r][j].points,
                   what + ": row " + std::to_string(r) + " part " + std::to_string(j));
    }
}

// Two squares sharing x = 2 (the right one's copy reversed), two squares
// meeting at the corner (1, 1), and a spike of the left operand along
// y = 2 inside (depths 4) or outside (depths 0) the right operand.
std::vector<Edge> shared_edge() {
    return {{{{2, 0}, {2, 2}}, 0, 1, 4, 0},
            {{{2, 2}, {2, 0}}, 1, 4, 1, 0},
            {{{0, 0}, {2, 0}}, 0, 0, 1, 2}};
}
std::vector<Edge> corner() {
    return {{{{1, 0}, {1, 1}}, 0, 1, 0, 0},
            {{{1, 1}, {0, 1}}, 0, 1, 0, 1},
            {{{1, 1}, {2, 1}}, 1, 0, 4, 2},
            {{{1, 2}, {1, 1}}, 1, 4, 0, 3}};
}
std::vector<Edge> spike(int8_t depth) {
    return {{{{0, 2}, {-2, 2}}, 0, depth, depth, 0},
            {{{-2, 2}, {0, 2}}, 0, depth, depth, 0}};
}

}  // namespace

int main() {
    try {
        const Ring shared{{2, 0}, {2, 2}}, out_spike{{0, 2}, {-2, 2}};
        const Part line{ov::kLine, shared}, point{ov::kPoint, {{1, 1}}};
        const Part spike_line{ov::kLine, out_spike};
        const Observation touching{{shared_edge(), corner(), spike(4), spike(0)}};
        same(lower(ov::kIntersection, {touching}, {false, false, false, false}),
             {{line}, {point}, {spike_line}, {}}, "intersection");
        // A spike outside the right operand is a line of the left's
        // difference and of the union and symmetric difference; inside it,
        // of none of them. The shared edge and the corner are none.
        for (uint32_t op : {ov::kDifference, ov::kUnion, ov::kSymDifference})
            same(lower(op, {touching}, {true, true, true, true}), {{}, {}, {}, {spike_line}},
                 "operation " + std::to_string(op));
        // Touching rows under union: the shared edge lies in the left
        // operand's area, so only a row without polygons keeps it.
        const Observation shared_twice{{shared_edge(), shared_edge()}};
        same(lower(ov::kUnion, {shared_twice}, {true, false}), {{}, {line}}, "in area");
        // Rows 5 and 2 of a column observed from row 1, then row 5 again
        // without parts.
        Observation first{{shared_edge(), corner()}, 1, {4, 1}, {}};
        Observation again{{{{{{9, 9}, {9, 8}}, 0, 1, 0, 0}}}, 1, {4}, {}};
        same(lower(ov::kIntersection, {first, again}, std::vector<bool>(6, false)),
             {{}, {}, {point}, {}, {}, {}}, "observed again");
        // A grid of unit 2 (coordinates 4 times the grid's), and no grid.
        Observation grid{{shared_edge(), corner()}, 0, {}, {2, INT32_MIN}};
        same(lower(ov::kIntersection, {grid}, {false, false}),
             {{{ov::kLine, {{8, 0}, {8, 8}}}}, {point}}, "grid units");
        same(lower(ov::kIntersection, {}, {false, false}), {{}, {}}, "nothing observed");
        std::puts("overlay lower parts: ok");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "buffer_fixture.hpp"
#include "exact_area.hpp"
#include "src/device/geometry_buffer.h"
#include "src/providers/buffer_operand.hpp"
#include "src/device/region_union.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace union_harness {

using namespace buffer_fixture;
namespace ru = cugeo_geometry_cuda::region_union;
namespace buffer = cugeo_geometry_cuda::buffer;

class TestWorkspace : public ru::Workspace {
  public:
    void* allocate(uint64_t bytes) override {
        void* p = nullptr;
        checked(cudaMallocAsync(&p, bytes ? bytes : 1, stream), "workspace allocate");
        sizes_[p] = bytes;
        live_ += bytes;
        requested_ += bytes;
        peak_ = std::max(peak_, live_);
        return p;
    }
    void release(void* p) override {
        const auto found = sizes_.find(p);
        if (found != sizes_.end()) {
            live_ -= found->second;
            sizes_.erase(found);
        }
        cudaFreeAsync(p, stream);
    }
    uint64_t peak() const { return peak_; }
    void reset_peak() { peak_ = live_; }
    uint64_t held() const { return live_; }
    uint64_t requested() const { return requested_; }
    std::pair<void*, uint64_t> live_block() const {
        if (sizes_.empty()) return {nullptr, 0};
        return {sizes_.begin()->first, sizes_.begin()->second};
    }
    void download(void* host, const void* device, uint64_t bytes) override {
        checked(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost), "workspace download");
    }

  private:
    std::unordered_map<void*, uint64_t> sizes_;
    uint64_t live_ = 0, peak_ = 0, requested_ = 0;
};

class TestSink : public ru::OutputSink {
  public:
    explicit TestSink(uint64_t rows) : rows_(rows) {}
    ru::Output allocate(const ru::Totals& t) override {
        totals = t;
        states = DeviceArray<uint8_t>(rows_);
        families = DeviceArray<uint8_t>(rows_);
        dimensions = DeviceArray<uint8_t>(rows_);
        row_parts = DeviceArray<uint64_t>(rows_ + 1);
        part_rings = DeviceArray<uint64_t>(t.parts + 1);
        ring_coordinates = DeviceArray<uint64_t>(t.rings + 1);
        coordinates = DeviceArray<double>(4 * t.vertices);
        return {states.data, families.data, dimensions.data, row_parts.data, part_rings.data,
                ring_coordinates.data, coordinates.data};
    }
    // Per row: its state and polygons.
    std::vector<std::pair<uint8_t, std::vector<Polygon>>> rows() const {
        const auto st = states.host(rows_);
        const auto rp = row_parts.host(rows_ + 1);
        const auto pr = part_rings.host(totals.parts + 1);
        const auto rc = ring_coordinates.host(totals.rings + 1);
        const auto co = coordinates.host(4 * totals.vertices);
        std::vector<std::pair<uint8_t, std::vector<Polygon>>> out;
        for (uint64_t row = 0; row < rows_; ++row) {
            std::vector<Polygon> polygons;
            for (uint64_t part = rp[row]; part < rp[row + 1]; ++part) {
                Polygon polygon;
                for (uint64_t ring = pr[part]; ring < pr[part + 1]; ++ring) {
                    Ring points;
                    for (uint64_t v = rc[ring]; v < rc[ring + 1]; ++v)
                        points.push_back({co[4 * v], co[4 * v + 1]});
                    polygon.push_back(std::move(points));
                }
                polygons.push_back(std::move(polygon));
            }
            out.emplace_back(st[row], std::move(polygons));
        }
        return out;
    }
    ru::Totals totals{};

  private:
    uint64_t rows_;
    DeviceArray<uint8_t> states, families, dimensions;
    DeviceArray<uint64_t> row_parts, part_rings, ring_coordinates;
    DeviceArray<double> coordinates;
};

// A sink that takes each row's area (OutputSink::row_areas) and its
// RowStatus; the engine must not ask it for a column.
class AreaSink : public ru::OutputSink {
  public:
    explicit AreaSink(uint64_t rows) : rows_(rows), areas_(rows), status_(rows) {}
    ru::Output allocate(const ru::Totals&) override {
        fail("the engine asked an area sink for an output column");
    }
    double* row_areas(uint64_t rows) override {
        expect(rows == rows_, "area sink row count");
        return areas_.data;
    }
    uint32_t* row_status(uint64_t rows) override {
        expect(rows == rows_, "area sink status count");
        return status_.data;
    }
    std::vector<double> areas() const { return areas_.host(rows_); }
    std::vector<uint32_t> statuses() const { return status_.host(rows_); }

  private:
    uint64_t rows_;
    DeviceArray<double> areas_;
    DeviceArray<uint32_t> status_;
};

// counted() precedes the next observation; range-local rows must map
// through ProbedEdges::row_ids when supplied.
class RecordingObserver : public ru::EdgeObserver {
  public:
    int probed(const ru::ProbedEdges& edges, uint64_t* counts, ru::Workspace&) override {
        expect(waiting == kNotWaiting, "observed counts read before the next observation");
        waiting = edges.edges;
        checked(cudaMemcpy(counts, &waiting, 8, cudaMemcpyHostToDevice), "observed count");
        const size_t at = direction.size();
        direction.resize(at + edges.edges);
        depths.resize(2 * (at + edges.edges));
        if (edges.edges) {
            checked(cudaMemcpy(direction.data() + at, edges.direction, edges.edges,
                               cudaMemcpyDeviceToHost),
                    "observed directions");
            checked(cudaMemcpy(depths.data() + 2 * at, edges.depths, 2 * edges.edges,
                               cudaMemcpyDeviceToHost),
                    "observed depths");
        }
        std::vector<uint64_t> row_edges(edges.rows + 1);
        checked(cudaMemcpy(row_edges.data(), edges.row_edges, row_edges.size() * 8,
                           cudaMemcpyDeviceToHost),
                "observed row edges");
        std::vector<uint64_t> edge_points(edges.edges + 1);
        checked(cudaMemcpy(edge_points.data(), edges.edge_points, edge_points.size() * 8,
                           cudaMemcpyDeviceToHost),
                "observed edge points");
        for (uint64_t k = 0; k < edges.edges; ++k) sizes.push_back(edge_points[k + 1] - edge_points[k]);
        std::vector<uint64_t> ids(edges.row_ids ? edges.rows : 0);
        if (!ids.empty())
            checked(cudaMemcpy(ids.data(), edges.row_ids, ids.size() * 8, cudaMemcpyDeviceToHost),
                    "observed row ids");
        for (uint64_t r = 0; r < edges.rows; ++r) {
            const uint64_t row = edges.first_row + (ids.empty() ? r : ids[r]);
            rows.insert(rows.end(), row_edges[r + 1] - row_edges[r], row);
        }
        calls.resize(rows.size(), call++);
        return 0;
    }
    int counted(const uint64_t* counts, ru::Workspace&) override {
        expect(counts[0] == waiting, "observed counts read with the engine's");
        waiting = kNotWaiting;
        return 0;
    }
    static constexpr uint64_t kNotWaiting = UINT64_MAX;
    uint64_t waiting = kNotWaiting;
    std::vector<int8_t> direction, depths;
    std::vector<uint64_t> rows;
    std::vector<uint32_t> calls;  // each edge's call
    std::vector<uint64_t> sizes;  // each edge's points
    uint32_t call = 0;
};

struct Outcome {
    ru::Result result;
    std::vector<double> areas;        // an area run's (OutputSink::row_areas)
    std::vector<uint32_t> statuses;   // an area run's RowStatus
    std::vector<std::pair<uint8_t, std::vector<Polygon>>> rows;
    std::vector<int8_t> direction, depths;  // observed, when asked for
    std::vector<uint64_t> edge_rows;        // each observed edge's column row
    std::vector<uint32_t> edge_calls;       // each observed edge's call
    std::vector<uint64_t> edge_sizes;       // each observed edge's points
};

// The engine under a depth rule; with `observe`, the probed edges too;
// with `areas`, each row's area in place of the column.
inline Outcome union_under(const double* xy, uint64_t points, const uint64_t* curve_points,
                           uint64_t curves, const uint64_t* row_curves, uint64_t rows,
                           const uint8_t* states, const int8_t* weights, const ru::Rule& rule,
                           const ru::Options& options = {}, bool observe = false,
                           bool areas = false) {
    TestWorkspace workspace;
    RecordingObserver observer;
    const ru::Curves in{xy, curve_points, row_curves, weights, states, rows, curves, points};
    Outcome out;
    if (areas) {
        AreaSink sink(rows);
        out.result = ru::run(in, ru::Selection{rule}, workspace, sink, observe ? &observer : nullptr, options);
        checked(cudaDeviceSynchronize(), "union areas");
        expect(out.result.cuda_status == 0,
               "union CUDA status " + std::to_string(out.result.cuda_status));
        out.areas = sink.areas();
        out.statuses = sink.statuses();
        return out;
    }
    TestSink sink(rows);
    out.result = ru::run(in, ru::Selection{rule}, workspace, sink, observe ? &observer : nullptr, options);
    checked(cudaDeviceSynchronize(), "union");
    expect(out.result.cuda_status == 0, "union CUDA status " +
                                            std::to_string(out.result.cuda_status));
    expect(observer.waiting == RecordingObserver::kNotWaiting, "every observation counted");
    if (!out.result.exceeds_points &&
        (out.result.failure == ru::kNone || options.on_failure == ru::OnFailure::kDropRows))
        out.rows = sink.rows();
    out.direction = std::move(observer.direction);
    out.depths = std::move(observer.depths);
    out.edge_rows = std::move(observer.rows);
    out.edge_calls = std::move(observer.calls);
    out.edge_sizes = std::move(observer.sizes);
    return out;
}

inline ru::Rule at_least(int32_t threshold) { return ru::Rule{threshold, INT32_MAX, 0}; }

inline Outcome union_of(const double* xy, uint64_t points, const uint64_t* curve_points,
                        uint64_t curves, const uint64_t* row_curves, uint64_t rows,
                        const uint8_t* states = nullptr, const int8_t* weights = nullptr,
                        int32_t threshold = 1, const ru::Options& options = {}) {
    return union_under(xy, points, curve_points, curves, row_curves, rows, states, weights,
                       at_least(threshold), options);
}

// Rows of polygons as curves with their interior on the right, each
// polygon's curves of its weight (default +1), under a depth rule; with
// `areas`, each row's area and RowStatus in place of the column.
inline Outcome rows_under(const std::vector<std::vector<Polygon>>& rows,
                          const std::vector<std::vector<int8_t>>& row_weights,
                          const ru::Rule& rule, const ru::Options& options = {},
                          bool observe = false, bool areas = false) {
    std::vector<double> xy;
    std::vector<uint64_t> offsets{0}, row_curves{0};
    std::vector<int8_t> weights;
    for (size_t row = 0; row < rows.size(); ++row) {
        const auto& polygons = rows[row];
        for (size_t k = 0; k < polygons.size(); ++k) {
            const auto& polygon = polygons[k];
            for (size_t i = 0; i < polygon.size(); ++i) {
                Ring ring = polygon[i];
                const bool ccw = ring_area(ring) > 0;
                if (ccw == (i == 0)) std::reverse(ring.begin(), ring.end());
                for (const auto& p : ring) xy.insert(xy.end(), {p.x, p.y});
                offsets.push_back(xy.size() / 2);
                weights.push_back(row_weights.empty() || row_weights[row].empty()
                                      ? 1
                                      : row_weights[row][k]);
            }
        }
        row_curves.push_back(offsets.size() - 1);
    }
    DeviceArray<double> d_xy(xy);
    DeviceArray<uint64_t> d_offsets(offsets), d_rows(row_curves);
    DeviceArray<int8_t> d_weights(weights);
    return union_under(d_xy.data, xy.size() / 2, d_offsets.data, offsets.size() - 1,
                       d_rows.data, rows.size(), nullptr, d_weights.data, rule, options, observe,
                       areas);
}

// One row of polygons under a depth rule.
inline Outcome polygons_under(const std::vector<Polygon>& polygons,
                              const std::vector<int8_t>& polygon_weights, const ru::Rule& rule,
                              const ru::Options& options = {}, bool observe = false) {
    return rows_under({polygons}, {polygon_weights}, rule, options, observe);
}

inline Outcome union_of_polygons(const std::vector<Polygon>& polygons,
                                 const std::vector<int8_t>& polygon_weights = {},
                                 int32_t threshold = 1, const ru::Options& options = {}) {
    return polygons_under(polygons, polygon_weights, at_least(threshold), options);
}

// A device array the test does not own, read back.
template <class T>
struct DeviceView {
    const T* data;
    std::vector<T> host(size_t n) const {
        std::vector<T> out(n);
        if (n) checked(cudaMemcpy(out.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
        return out;
    }
};

inline cugeo_geometry_cuda_cpp_function_source region_source_of(const DeviceColumn& column) {
    cugeo_geometry_cuda_cpp_function_source source{};
    source.zones = column.zones();
    source.region = 1;
    source.rows = column.rows;
    return source;
}

// Buffer curves of a column on the device, ready for the engine.
class DeviceCurves {
  public:
    DeviceCurves(const cugeo_geometry_cuda_cpp_function_source& source, const buffer::Params& params) {
        expect(buffer::make_curves(buffer::buffer_operand(source), params, workspace_, curves) == 0,
               "buffer curves");
    }
    ~DeviceCurves() { buffer::release_curves(curves, workspace_); }
    DeviceCurves(const DeviceCurves&) = delete;
    DeviceCurves& operator=(const DeviceCurves&) = delete;
    buffer::Curves curves{};

  private:
    TestWorkspace workspace_;
};

inline Outcome buffer_of(const DeviceColumn& column, const buffer::Params& params,
                         const ru::Options& options = {}) {
    const DeviceCurves made(region_source_of(column), params);
    const auto& c = made.curves;
    return union_of(c.xy, c.points, c.curve_points, c.curves, c.row_curves, column.rows, c.states,
                    nullptr, 1, options);
}

// Exact output bits of one row (state, family, part and ring structure,
// every coordinate in engine order): FNV-1a 64.
inline uint64_t row_digest(uint8_t state, const std::vector<Polygon>& polygons) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8 * i)) & 0xff;
            h *= 1099511628211ull;
        }
    };
    mix(state);
    mix(polygons.size());
    for (const auto& polygon : polygons) {
        mix(polygon.size());
        for (const auto& ring : polygon) {
            mix(ring.size());
            for (const auto& p : ring) {
                uint64_t bits[2];
                std::memcpy(bits, &p, sizeof(bits));
                mix(bits[0]);
                mix(bits[1]);
            }
        }
    }
    return h;
}

}  // namespace union_harness

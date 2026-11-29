// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_union_harness.hpp"
#include "unary_union_fixture.hpp"
#include "scalar_union_support.hpp"
#include "region_union_operand_models.hpp"
#include "src/device/region_union_rows.cuh"
#include "src/device/region_union_paired.cuh"
#include "workspace_tracking.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include <cstdio>
#include <future>
#include <iostream>
#include <memory>
#include <type_traits>

namespace {
namespace uf = unary_union_fixture;
using namespace union_harness;
using namespace scalar_union_support;

struct PairColumn {
    std::vector<double> xy;
    std::vector<uint64_t> points{0}, rows{0}, middle;
    std::vector<ru::RingRole> roles;
    std::vector<uint8_t> states;

    void operand(const uf::Geometry& geometry) {
        for (const auto& polygon : uf::xy_polygons(geometry)) {
            for (size_t r = 0; r < polygon.size(); ++r) {
                for (const auto& p : polygon[r]) { xy.push_back(p.x); xy.push_back(p.y); }
                points.push_back(xy.size() / 2);
                roles.push_back(r ? ru::RingRole::kHole : ru::RingRole::kShell);
            }
        }
    }

    void null() {
        middle.push_back(roles.size());
        rows.push_back(roles.size());
        states.push_back(0);
    }

    void pair(const uf::Geometry& a, const uf::Geometry& b) {
        operand(a);
        middle.push_back(roles.size());
        operand(b);
        rows.push_back(roles.size());
        states.push_back(2);
    }

    void scalar_pair(const uf::Geometry& input) {
        expect(input.children.size() == 2, "scalar reference requires two leaves");
        const auto y_key = [](const uf::Geometry& geometry) {
            double low = INFINITY, high = -INFINITY;
            // Polygon envelopes use the shell even when a hole lies outside it.
            for (const auto& polygon : geometry.polygons)
                for (const auto& point : polygon.front()) {
                    low = std::fmin(low, point[1]);
                    high = std::fmax(high, point[1]);
                }
            return low + high;
        };
        auto* a = &input.children[0];
        auto* b = &input.children[1];
        // Distinct envelope-centre Y keys determine the scalar oracle's two-leaf order.
        if (y_key(*b) < y_key(*a)) std::swap(a, b);
        pair(*a, *b);
    }
};

std::vector<uint32_t> validation_statuses(const PairColumn& host, const ru::Options& options) {
    workspace_tracking::DeviceWorkspace ws;
    DeviceArray<double> xy(host.xy, ws.stream);
    DeviceArray<uint64_t> points(host.points, ws.stream), rows(host.rows, ws.stream);
    DeviceArray<uint8_t> states(host.states, ws.stream);
    DeviceArray<uint32_t> status(std::vector<uint32_t>(host.states.size(), ru::kRowOk), ws.stream);
    DeviceArray<uint64_t> word(std::vector<uint64_t>{UINT64_MAX}, ws.stream);
    std::vector<uint64_t> ids(host.points.size() - 1);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = i;
    DeviceArray<uint64_t> curve_ids(ids, ws.stream);
    std::vector<uint32_t> result;
    {
        ru::Scope keep(ws);
        auto* line_of = keep.get<uint64_t>(host.xy.size() / 2);
        const auto lines = host.points.size() - 1;
        expect(ru::detail::assign_lines(points.data, lines, host.xy.size() / 2, line_of,
                                       ws.stream, &ws.launches) == 0, "validation input ownership");
        const ru::detail::Lines input{reinterpret_cast<const ru::detail::Point*>(xy.data),
            points.data, rows.data, line_of, host.states.size(), lines, host.xy.size() / 2, states.data};
        ru::detail::NodedEdges edges{input, curve_ids.data, {}};
        ru::detail::FloatingNoder noder(options);
        expect(noder.validate(input, edges, {word.data, status.data, 1}, keep) == 0,
               "floating validation runtime status");
        checked(cudaStreamSynchronize(ws.stream), "floating validation status ready");
        result = status.host(host.states.size());
    }
    checked(cudaStreamSynchronize(ws.stream), "floating validation scratch retirement");
    expect(ws.live == 0, "floating validation leaves no live scratch");
    return result;
}

void floating_validation_models() {
    struct Model { std::vector<Ring> curves; uint32_t failure; uint8_t state = 2; };
    const std::vector<Model> models{
        {{{{0,0},{4,4}},{{0,4},{4,0}}}, ru::kNodingMismatch},
        {{{{0,0},{2,2}},{{2,2},{4,4}},{{0,4},{2,2}},{{2,2},{4,0}}}, ru::kNone},
        {{{{0,0},{4,0}},{{2,0},{2,2}}}, ru::kNodingMismatch},
        {{{{0,0},{2,0},{4,0}},{{2,0},{2,2}}}, ru::kNodingMismatch},
        {{{{0,0},{2,0}},{{2,0},{4,0}},{{2,0},{2,2}}}, ru::kNone},
        {{{{0,0},{4,0}},{{2,0},{6,0}}}, ru::kNodingMismatch},
        {{{{0,0},{4,0}},{{0,0},{4,0}}}, ru::kNone},
        {{{{0,0},{2,0},{4,0}}}, ru::kNone},
        {{{{0,0},{4,0},{2,0}}}, ru::kNodingMismatch},
        {{{{NAN,0},{1,1}}}, ru::kNone, 0},
        {{{{NAN,0},{1,1}}}, ru::kNumericRange},
        {{}, ru::kNone, 1}};
    PairColumn host;
    for (const auto& model : models) {
        for (const auto& line : model.curves) {
            for (const auto& point : line) { host.xy.push_back(point.x); host.xy.push_back(point.y); }
            host.points.push_back(host.xy.size() / 2);
            host.roles.push_back(ru::RingRole::kShell);
        }
        host.middle.push_back(host.roles.size());
        host.rows.push_back(host.roles.size());
        host.states.push_back(model.state);
    }
    const auto statuses = validation_statuses(host, {});
    for (size_t row = 0; row < models.size(); ++row) {
        const auto expected = models[row].failure == ru::kNone ? ru::kRowOk
            : (1u << 8) | models[row].failure;
        expect(statuses[row] == expected,
               "floating validator disagrees with independent segment-intersection model at row " + std::to_string(row));
    }
    std::cout << "floating validation models: " << models.size()
              << " independent crossing/junction/overlap/adjacency/NULL/EMPTY/numeric rows\n";
}

template <class T>
std::vector<T> downloaded(const T* values, uint64_t count, ru::Workspace& ws) {
    std::vector<T> result(count);
    if (count) ws.download(result.data(), values, count * sizeof(T));
    return result;
}


uint64_t compare(const uf::Observation& observation, const ru::Options& options) {
    PairColumn host;
    host.null();
    host.scalar_pair(observation.input);
    DeviceArray<double> xy(host.xy);
    DeviceArray<uint64_t> points(host.points), rows(host.rows), middle(host.middle);
    DeviceArray<ru::RingRole> roles(host.roles);
    DeviceArray<uint8_t> states(host.states);
    const ru::Curves curves{xy.data, points.data, rows.data, nullptr, states.data,
                             host.states.size(), host.roles.size(), host.xy.size() / 2};
    const ru::Selection selection{ru::Rule{}, {middle.data, roles.data},
                                   ru::Composition::kOperandSides};
    TestWorkspace ws;
    Sink sink(host.states.size(), observation.input.srid);
    RecordingObserver observer;
    const auto result = ru::run(curves, selection, ws, sink, &observer, options);
    checked(cudaStreamSynchronize(ws.stream), "paired result ready");
    expect(result.cuda_status == 0 && !result.exceeds_points, observation.name + ": setup/runtime");
    if (observation.outcome == uf::Outcome::reference_error) {
        expect(result.failure != ru::kNone && result.failed_row == 1 && sink.allocations == 0,
               observation.name + ": original row error and no publication");
        expect(sink.statuses(host.states.size())[1] != ru::kRowOk,
               observation.name + ": typed row failure");
        ru::Options floating = options;
        floating.renode = ru::Renode::kNone;
        Sink original(host.states.size(), observation.input.srid);
        const auto failed = ru::run(curves, selection, ws, original, nullptr, floating);
        expect(failed.cuda_status == 0 && !failed.exceeds_points &&
               failed.failure != ru::kNone && original.allocations == 0,
               observation.name + ": independent reference error also guards the original attempt");
        expect(result.failure == failed.failure && result.failed_stage == failed.failed_stage &&
               result.failed_row == failed.failed_row &&
               sink.statuses(host.states.size()) == original.statuses(host.states.size()),
               observation.name + ": exhausted retries preserve original failure and row state");
        std::cout << "paired reference error: " << observation.name << " original stage "
                  << failed.failed_stage << ", reason " << failed.failure << '\n';
        return 0;
    }
    expect(result.failure == ru::kNone, observation.name + ": unexpected paired row failure " +
        std::to_string(result.failure) + " at stage " + std::to_string(result.failed_stage));
    expect(sink.allocations == 1 && sink.rows()[0].first == 0,
           observation.name + ": output and preceding NULL association");
    const auto actual = snapshot(sink, 1);
    check_reference(observation, actual, sink.column_srid());
    // A retry ORs in its attempts' masks; a first answer's mask is exact (the
    // NULL row counts as Polygon).
    const uint32_t family =
        actual.family == 6 ? CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON : CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON;
    expect(result.renoded ? (result.family_mask & family) != 0
                          : result.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | family),
           observation.name + ": family mask holds the row's family");
    {
        DeviceArray<uint64_t> no_curves(std::vector<uint64_t>{0, 0, 0}),
            no_points(std::vector<uint64_t>{0}), no_middle(std::vector<uint64_t>{0, 0});
        DeviceArray<uint8_t> no_states(std::vector<uint8_t>{0, 1});
        const ru::Curves empty{nullptr, no_points.data, no_curves.data, nullptr, no_states.data,
                               2, 0, 0};
        Sink empty_sink(2, observation.input.srid);
        const auto emptied = ru::run(empty,
            ru::Selection{ru::Rule{}, {no_middle.data, nullptr}, ru::Composition::kOperandSides},
            ws, empty_sink, nullptr, options);
        expect(emptied.cuda_status == 0 && emptied.failure == ru::kNone &&
               empty_sink.allocations == 1, "typed EMPTY operand preparation");
        ru::Scope packed(ws);
        ru::Curves again{};
        ru::Selection paired{};
        const ru::Output columns[] = {sink.output, empty_sink.output};
        expect(ru::detail::pair_outputs(columns, 2, nullptr, nullptr, 2, packed, again, paired) == 0,
               "polygonal output repacked as original-frame operand");
        checked(cudaStreamSynchronize(ws.stream), "repacked polygonal input ready");
        PairColumn expected;
        expected.null();
        expected.pair(actual, snapshot(empty_sink, 1));
        expected.states.back() = actual.empty ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY;  // operand A's
        expect(again.rows == expected.states.size() && again.curves == expected.roles.size() &&
               again.points == expected.xy.size() / 2 &&
               downloaded(again.states, again.rows, ws) == expected.states &&
               downloaded(again.row_curves, again.rows + 1, ws) == expected.rows &&
               downloaded(again.curve_points, again.curves + 1, ws) == expected.points &&
               downloaded(paired.operands.middle, again.rows, ws) == expected.middle &&
               downloaded(paired.operands.role, again.curves, ws) == expected.roles,
               "repacking preserves operand partition, roles, NULL and EMPTY");
        const auto coordinates = downloaded(again.xy, 2 * again.points, ws);
        for (uint64_t i = 0; i < coordinates.size(); ++i)
            expect(uf::bits(coordinates[i]) == uf::bits(expected.xy[i]),
                   "repacking preserves original-frame coordinate bits");
    }
    uint64_t points_seen = 0;
    for (auto size : observer.sizes) points_seen += size;
    return points_seen;
}

struct CaseExtent {
    const uf::Observation* observation;
    uint64_t noded_points;
};

void column_controls(const uf::Observation& example, const std::vector<CaseExtent>& admitted) {
    for (uint64_t null_rows : {uint64_t(0), uint64_t(3)}) {
        PairColumn host;
        for (uint64_t r = 0; r < null_rows; ++r) host.null();
        DeviceArray<uint64_t> rows(host.rows), points(host.points), middle(host.middle);
        DeviceArray<uint8_t> states(host.states);
        const ru::Curves curves{nullptr, points.data, rows.data, nullptr, states.data,
                                 null_rows, 0, 0};
        TestWorkspace ws;
        Sink sink(null_rows);
        const auto result = ru::run(curves,
            ru::Selection{ru::Rule{}, {middle.data, nullptr}, ru::Composition::kOperandSides}, ws, sink);
        checked(cudaStreamSynchronize(ws.stream), "payload-free paired column");
        expect(result.cuda_status == 0 && result.failure == ru::kNone && !result.exceeds_points &&
               result.totals.parts == 0 && result.totals.rings == 0 && result.totals.vertices == 0,
               "zero/all-NULL column requires no operand payload");
        const auto output = sink.rows();
        expect(output.size() == null_rows &&
               std::all_of(output.begin(), output.end(), [](const auto& row) { return row.first == 0; }),
               "payload-free NULL state publication");
    }
    PairColumn host;
    std::vector<CaseExtent> pool;
    for (auto entry : admitted)
        if (entry.observation->input.srid == example.input.srid) pool.push_back(entry);
    expect(!pool.empty(), "ranged column has one declared SRID");
    // Four copies of the largest row exceed max_points, three rows of it, so
    // the column has more than one range.
    const uint64_t repetitions = 4 * pool.size();
    uint64_t row_points = 0;
    for (uint64_t r = 0; r < repetitions; ++r) {
        host.null();
        const uint64_t begin = host.xy.size() / 2;
        const auto entry = pool[r % pool.size()];
        host.scalar_pair(entry.observation->input);
        row_points = std::max(row_points, std::max(entry.noded_points, host.xy.size() / 2 - begin));
    }
    DeviceArray<double> xy(host.xy);
    DeviceArray<uint64_t> points(host.points), rows(host.rows), middle(host.middle);
    DeviceArray<ru::RingRole> roles(host.roles);
    DeviceArray<uint8_t> states(host.states);
    const ru::Curves curves{xy.data, points.data, rows.data, nullptr, states.data,
                             host.states.size(), host.roles.size(), host.xy.size() / 2};
    const ru::Selection selection{ru::Rule{}, {middle.data, roles.data}, ru::Composition::kOperandSides};
    TestWorkspace ws;
    Sink sink(host.states.size(), example.input.srid);
    ru::Options options;
    options.max_points = row_points * 3;
    options.sector_chunk_runs = 1;
    options.ordering = ru::OrderingPolicy::kReferenceOrder;
    options.renode = ru::Renode::kSnapRounding;
    const auto result = ru::run(curves, selection, ws, sink, nullptr, options);
    checked(cudaStreamSynchronize(ws.stream), "paired range column ready");
    expect(result.cuda_status == 0 && result.failure == ru::kNone && !result.exceeds_points &&
           result.ranges > 1, "paired selection traverses actual row ranges");
    const auto output = sink.rows();
    expect(output.size() == host.states.size(), "ranged paired row count");
    for (uint64_t r = 0; r < output.size(); ++r) {
        if (!(r & 1)) { expect(output[r].first == 0, "ranged NULL association"); continue; }
        const auto& expected = *pool[(r / 2) % pool.size()].observation;
        const auto actual = snapshot(sink, r);
        check_reference(expected, actual, sink.column_srid());
    }
    std::cout << "paired payload/range controls: zero rows, all NULL, " << repetitions
              << " independent scalar rows, " << result.ranges << " range attempts\n";
}

void resource_controls(const uf::Observation& example, bool self_overlay,
                       const ru::Options& options = {}, bool scalar_order = false) {
    PairColumn host;
    if (scalar_order) host.scalar_pair(example.input);
    else host.pair(example.input.children[0], example.input.children[1]);
    DeviceArray<double> xy(host.xy);
    DeviceArray<uint64_t> points(host.points), rows(host.rows), middle(host.middle);
    DeviceArray<ru::RingRole> roles(host.roles);
    DeviceArray<uint8_t> states(host.states);
    const ru::Curves curves{xy.data, points.data, rows.data, nullptr, states.data,
                             host.states.size(), host.roles.size(), host.xy.size() / 2};
    const ru::Selection selection{ru::Rule{}, {middle.data, roles.data}, ru::Composition::kOperandSides};
    const auto attempt = [&](ru::Workspace& ws, Sink& sink) {
        return self_overlay ? ru::detail::self_overlay_operand(curves, selection, 0, ws, sink, options)
                            : ru::run(curves, selection, ws, sink, nullptr, options);
    };
    cudaStream_t raw_stream;
    checked(cudaStreamCreateWithFlags(&raw_stream, cudaStreamNonBlocking), "resource stream");
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>
        stream(raw_stream, cudaStreamDestroy);
    cudaEvent_t raw_ready, raw_retired;
    checked(cudaEventCreateWithFlags(&raw_ready, cudaEventDisableTiming), "input ready event");
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)>
        ready(raw_ready, cudaEventDestroy);
    checked(cudaEventCreateWithFlags(&raw_retired, cudaEventDisableTiming), "retired event");
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)>
        retired(raw_retired, cudaEventDestroy);
    checked(cudaEventRecord(ready.get(), nullptr), "ready uploads");
    checked(cudaStreamWaitEvent(stream.get(), ready.get(), 0), "ready-input ordering");
    uint64_t allocations = 0;
    {
        workspace_tracking::DeviceWorkspace ws;
        ws.stream = stream.get();
        Sink sink(1, example.input.srid);
        const auto result = attempt(ws, sink);
        checked(cudaStreamSynchronize(ws.stream), "successful resource trace");
        expect(result.cuda_status == 0 && result.failure == ru::kNone && !result.exceeds_points,
               "resource trace has valid geometry setup");
        check_reference(example, snapshot(sink, 0), sink.column_srid());
        expect(ws.live == 0, "successful paired scratch baseline");
        allocations = ws.attempts;
    }
    expect(allocations > 2, "resource trace covers early and late allocations");
    DeviceArray<unsigned char> scratch_word(std::vector<unsigned char>{0}, stream.get());
    DeviceArray<unsigned char> observed(std::vector<unsigned char>{0}, stream.get());
    use_scratch<<<1, 1, 0, stream.get()>>>(scratch_word.data, observed.data);
    checked(cudaGetLastError(), "load scratch-use kernel before holding the stream");
    checked(cudaStreamSynchronize(stream.get()), "scratch-use kernel ready");
    int device = 0;
    checked(cudaGetDevice(&device), "resource stream device");
    for (uint64_t fail_at : {uint64_t(0), allocations / 2, allocations - 1}) {
        HeldWorkspace ws;
        ws.stream = stream.get();
        ws.fail_at = fail_at;
        ws.observed = observed.data;
        checked(cudaMemsetAsync(observed.data, 0, 1, ws.stream), "reset scratch witness");
        Sink sink(1, example.input.srid);
        cugeo::geometry::cuda::test_support::StreamGate gate(std::chrono::seconds(60));
        std::promise<void> holding;
        auto entered = holding.get_future();
        if (fail_at == allocations - 1) { ws.gate = &gate; ws.holding = &holding; }
        auto operation = std::async(std::launch::async, [&] {
            checked(cudaSetDevice(device), "resource worker device");
            try { (void)attempt(ws, sink); }
            catch (const std::bad_alloc&) { return true; }
            return false;
        });
        if (ws.gate) {
            expect(entered.wait_for(std::chrono::seconds(20)) == std::future_status::ready,
                   "late failure reaches its live scratch gate");
            expect(gate.held() && !gate.expired(), "scratch use waits behind its stream gate");
            gate.open();
        }
        const bool failed = operation.get();
        expect(failed && ws.attempts == fail_at + 1 && ws.live == 0,
               "typed allocation failure unwinds actual paired scratch");
        checked(cudaEventRecord(retired.get(), ws.stream), "retirement after unwind");
        if (ws.gate) expect(ws.held, "late allocation failure submitted real scratch use");
        checked(cudaEventSynchronize(retired.get()), "retirement completes");
        expect(!gate.expired(), "held-stream scratch retires without gate expiry");
        if (ws.gate)
            expect(observed.host(1).front() == 0x5a,
                   "scratch remains readable through its last queued use");
    }
    for (size_t bytes : {size_t(0), size_t(8)}) {
        workspace_tracking::DeviceWorkspace ws;
        ws.stream = stream.get();
        Sink sink(1, example.input.srid);
        bool failed = false;
        {
            workspace_tracking::HostBudget budget(bytes);
            try { (void)attempt(ws, sink); }
            catch (const std::bad_alloc&) { failed = true; }
        }
        expect(failed && ws.live == 0 && sink.allocations == 0,
               "paired host bookkeeping failure unwinds delegated allocations");
        checked(cudaStreamSynchronize(ws.stream), "host bookkeeping retirement");
    }
    workspace_tracking::run();
    std::cout << "paired resource controls: " << allocations
              << " successful allocation positions; early/middle/late faults, held scratch and host failure\n";
}

uf::Geometry polygon_model(const Polygon& polygon) {
    uf::Geometry geometry;
    geometry.family = 3;
    geometry.empty = polygon.empty();
    geometry.members = polygon.empty() ? 0 : 1;
    geometry.polygons.push_back(model_polygon(polygon));
    return geometry;
}

void strict_self_models() {
    const Polygon box{{{0, 0}, {0, 4}, {4, 4}, {4, 0}, {0, 0}}};
    const Polygon inside{{{1, 1}, {1, 2}, {2, 2}, {2, 1}, {1, 1}}};
    const Polygon wound{{{0, 0}, {0, 4}, {4, 4}, {4, 0}, {0, 0},
                          {0, 4}, {4, 4}, {4, 0}, {0, 0}}};
    const Polygon collapsed{{{5, 0}, {6, 0}, {7, 0}, {5, 0}}};
    const Polygon hole{box.front(), {{1, 1}, {2, 1}, {2, 2}, {1, 2}, {1, 1}}};
    const std::vector<std::pair<Polygon, Polygon>> inputs{
        {{}, {}}, {box, inside}, {wound, inside}, {collapsed, box}, {hole, {}}, {{}, box}};
    PairColumn host;
    host.null();
    for (const auto& [a, b] : inputs) host.pair(polygon_model(a), polygon_model(b));
    DeviceArray<double> xy(host.xy);
    DeviceArray<uint64_t> points(host.points), rows(host.rows), middle(host.middle);
    DeviceArray<ru::RingRole> roles(host.roles);
    DeviceArray<uint8_t> states(host.states);
    const ru::Curves curves{xy.data, points.data, rows.data, nullptr, states.data,
        host.states.size(), host.roles.size(), host.xy.size() / 2};
    const ru::Selection selection{ru::Rule{}, {middle.data, roles.data}, ru::Composition::kOperandSides};
    for (unsigned operand = 0; operand < 2; ++operand) {
        for (auto noder : {ru::Noder::kFloating, ru::Noder::kSnapRounding, ru::Noder::kTolerance}) {
            workspace_tracking::DeviceWorkspace ws;
            Sink sink(host.states.size());
            DeviceArray<double> tolerance(std::vector<double>(host.states.size(), 0.0));
            ru::Options options;
            options.noder = noder;
            options.tolerance = tolerance.data;
            options.max_points = 23;
            options.sector_chunk_runs = 1;
            auto result = ru::detail::self_overlay_operand(curves, selection, operand,
                ws, sink, options);
            checked(cudaStreamSynchronize(ws.stream), "strict self output ready");
            uint64_t expected_allocations = 1;
            if (!operand && noder == ru::Noder::kTolerance) {
                expect(result.cuda_status == 0 && result.failure == ru::kNodingMismatch &&
                       result.failed_stage == 1 && result.failed_row == 4 &&
                       !result.exceeds_points && sink.allocations == 0 && ws.live == 0,
                       "zero-tolerance attempt retains original failure without publication");
                const auto statuses = sink.statuses(host.states.size());
                for (size_t row = 0; row < statuses.size(); ++row)
                    expect(statuses[row] == (row == 4 ? (1u << 8) | ru::kNodingMismatch : ru::kRowOk),
                           "zero-tolerance original row and typed stage remain exact");
                expected_allocations = 0;
                for (auto noding : {ru::NodingStrategy::kTree, ru::NodingStrategy::kBlocks}) {
                    options.noding = noding;
                    for (auto strategy : {ru::DepthStrategy::kPropagate, ru::DepthStrategy::kTreeRays,
                                           ru::DepthStrategy::kBlockRays}) {
                        options.depth = strategy;
                        options.ray_row_points = 0;
                        options.block_noding_points = 0;
                        options.renode = ru::Renode::kSnapRounding;
                        options.paired_area_check = false;
                        {
                            ru::Scope packed(ws);
                            ru::Curves single;
                            ru::Selection selected;
                            expect(ru::detail::operand_curves(curves, selection, operand, packed,
                                single, selected) == 0, "original operand selected for full retries");
                            result = ru::run(single, selected, ws, sink, nullptr, options);
                        }
                        checked(cudaStreamSynchronize(ws.stream), "strict retry output and retirement");
                        ++expected_allocations;
                        expect(result.cuda_status == 0 && result.failure == ru::kNone &&
                               !result.exceeds_points && result.renoded != 0 &&
                               sink.allocations == expected_allocations && ws.live == 0,
                               "full configured retry succeeds before output publication is consumed");
                        const auto collapsed = snapshot(sink, 4);
                        // Its two noded collapse edges are union lines, which
                        // restrict to MultiPolygon EMPTY.
                        expect(!collapsed.null && collapsed.family == 6 && collapsed.empty &&
                               sink.rows()[4].second.empty(),
                               "full configured retry recovers the original collapsed operand as "
                               "MultiPolygon EMPTY");
                        for (auto status : sink.statuses(host.states.size()))
                            expect(status == ru::kRowOk, "recovery clears original failure per row");
                    }
                }
            }
            expect(result.cuda_status == 0 && result.failure == ru::kNone &&
                !result.exceeds_points && sink.allocations == expected_allocations && ws.live == 0,
                "strict areal self-overlay succeeds and releases scratch: operand=" +
                std::to_string(operand) + " noder=" + std::to_string(unsigned(noder)) +
                " cuda=" + std::to_string(result.cuda_status) + " failure=" +
                std::to_string(result.failure) + " stage=" + std::to_string(result.failed_stage) +
                " row=" + std::to_string(result.failed_row) + " exceeds=" +
                std::to_string(result.exceeds_points) + " allocations=" +
                std::to_string(sink.allocations) + " live=" + std::to_string(ws.live));
            const auto actual = sink.rows();
            expect(actual.front().first == 0, "strict self-overlay preserves NULL row identity");
            // Under the zero tolerance the last publication is the full retry's union.
            const bool retried = !operand && noder == ru::Noder::kTolerance;
            for (size_t r = 0; r < inputs.size(); ++r) {
                Polygon expected = operand ? inputs[r].second : inputs[r].first;
                if (!operand && r == 2) expected = box;
                if (!operand && r == 3) expected.clear();
                const auto observed = snapshot(sink, r + 1);
                expect(observed.family == (retried && r == 3 ? 6 : 3) &&
                           observed.empty == expected.empty(),
                       retried ? "full retry keeps the collapse's lines in its family"
                               : "strict self-overlay remains Polygon or Polygon EMPTY");
                overlay_tolerance::Operands original;
                original.add(std::vector<Polygon>{operand ? inputs[r].second : inputs[r].first});
                const std::vector<Polygon> expected_parts = expected.empty()
                    ? std::vector<Polygon>{} : std::vector<Polygon>{expected};
                expect(overlay_tolerance::compare_unordered(expected_parts, actual[r + 1].second,
                    original).empty(), "strict self-overlay matches independent area-set model");
            }
            if (!operand) expect(result.ranges > 1, "strict self-overlay exercises range gathering");
            if (!operand) {
                Sink other(host.states.size()), composed(host.states.size());
                const auto b = ru::detail::self_overlay_operand(curves, selection, 1, ws, other, options);
                expect(b.cuda_status == 0 && b.failure == ru::kNone, "strict B preparation");
                {
                    ru::Scope packed(ws);
                    ru::Curves pair;
                    ru::Selection selected;
                    const ru::Output columns[] = {sink.output, other.output};
                    expect(ru::detail::pair_outputs(columns, 2, nullptr, nullptr, host.states.size(),
                        packed, pair, selected) == 0, "strict self outputs packed for composition");
                    const auto unioned = ru::run(pair, selected, ws, composed, nullptr, options);
                    expect(unioned.cuda_status == 0 && unioned.failure == ru::kNone &&
                           !unioned.exceeds_points, "strict self outputs compose on the GPU");
                }
                checked(cudaStreamSynchronize(ws.stream), "composition survives packed input retirement");
                expect(ws.live == 0, "all strict-self composition scratch retires");
                const std::vector<Polygon> answers{{}, box, box, box, hole, box};
                const auto output = composed.rows();
                expect(output.front().first == 0, "strict composition preserves NULL");
                for (size_t r = 0; r < answers.size(); ++r) {
                    overlay_tolerance::Operands input;
                    input.add(std::vector<Polygon>{inputs[r].first, inputs[r].second});
                    const auto expected = answers[r].empty() ? std::vector<Polygon>{}
                        : std::vector<Polygon>{answers[r]};
                    expect(overlay_tolerance::compare_unordered(expected, output[r + 1].second,
                        input).empty(), "strict composition matches independent area-set union");
                    expect(output[r + 1].first == (answers[r].empty() ? 1 : 2),
                           "a fully collapsed or EMPTY partner still participates");
                }
            }
        }
    }
    uf::Observation model;
    model.name = "strict self-overlay rectangle model";
    model.input.family = 6;
    model.input.empty = false;
    model.input.members = 2;
    model.input.children = {polygon_model(box), polygon_model(inside)};
    model.output = polygon_model(box);
    resource_controls(model, true);
    std::cout << "strict self models: two operands, floating/binary/tolerance, NULL/EMPTY/collapse, "
                 "roles, ranges and real retirement controls\n";
}

void precision_row_models() {
    PairColumn host;
    std::vector<double> tolerance;
    const Polygon box{{{0, 0}, {0, 4}, {4, 4}, {4, 0}, {0, 0}}};
    for (unsigned group = 0; group < 2; ++group) {
        host.pair(polygon_model(box), polygon_model({}));
        host.states.back() = CUGEO_GEOMETRY_CUDA_NULL;
        host.xy.back() = NAN;
        host.pair(polygon_model({}), polygon_model({}));
        for (unsigned row = 0; row < 3; ++row)
            host.pair(polygon_model(group ? Polygon{} : box),
                      polygon_model(group ? box : Polygon{}));
        tolerance.insert(tolerance.end(), {NAN, NAN, 0.0, NAN, 0.0});
    }
    auto decimal = tolerance;
    const double scale = cugeo_geometry_cuda::geometry::planar::noding_precision(4.0).decimal_scale;
    for (auto& value : decimal)
        if (value == 0.0) value = scale;
    DeviceArray<double> xy(host.xy.size()), values(tolerance), scales(decimal);
    // NULL retained payloads remain uninitialized for the registered initcheck.
    for (uint64_t row = 0; row < host.states.size(); ++row) {
        if (host.states[row] == CUGEO_GEOMETRY_CUDA_NULL) continue;
        const auto begin = 2 * host.points[host.rows[row]];
        const auto end = 2 * host.points[host.rows[row + 1]];
        if (end != begin)
            checked(cudaMemcpy(xy.data + begin, host.xy.data() + begin,
                               (end - begin) * sizeof(double), cudaMemcpyHostToDevice),
                    "upload present precision-row coordinates");
    }
    DeviceArray<uint64_t> points(host.points), rows(host.rows), middle(host.middle);
    DeviceArray<ru::RingRole> roles(host.roles);
    DeviceArray<uint8_t> states(host.states);
    const ru::Curves curves{xy.data, points.data, rows.data, nullptr, states.data,
        host.states.size(), host.roles.size(), host.xy.size() / 2};
    const ru::Selection selection{ru::Rule{}, {middle.data, roles.data}, ru::Composition::kOperandSides};
    for (auto strategy : {ru::DepthStrategy::kPropagate, ru::DepthStrategy::kTreeRays,
                           ru::DepthStrategy::kBlockRays}) {
        for (auto noder : {ru::Noder::kFloating, ru::Noder::kSnapRounding,
                            ru::Noder::kTolerance, ru::Noder::kDecimal}) {
            const bool precision = noder == ru::Noder::kTolerance || noder == ru::Noder::kDecimal;
            for (uint64_t cap : {uint64_t(7), ru::Options{}.max_points}) {
                for (auto policy : {ru::OnFailure::kStop, ru::OnFailure::kDropRows}) {
                    workspace_tracking::DeviceWorkspace ws;
                    Sink sink(host.states.size());
                    ru::Options options;
                    options.depth = strategy;
                    options.ray_row_points = 0;
                    options.noder = noder;
                    options.tolerance = noder == ru::Noder::kTolerance ? values.data : nullptr;
                    options.decimal_scale = noder == ru::Noder::kDecimal ? scales.data : nullptr;
                    options.max_points = cap;
                    options.on_failure = policy;
                    const auto result = ru::run(curves, selection, ws, sink, nullptr, options);
                    checked(cudaStreamSynchronize(ws.stream), "row precision survives range scratch retirement");
                    expect(result.cuda_status == 0 && !result.exceeds_points &&
                           result.failure == (precision ? ru::kNumericRange : ru::kNone) &&
                           result.failed_row == (precision ? 3u : UINT64_MAX) &&
                           sink.allocations == (precision && policy == ru::OnFailure::kStop ? 0u : 1u) && ws.live == 0,
                           "invalid precision belongs to its nonempty original row");
                    if (precision && policy == ru::OnFailure::kStop) continue;
                    if (cap == 7) expect(result.ranges > 1, "explicit precision traverses rebased row ranges");
                    const auto output = sink.rows();
                    const auto status = sink.statuses(host.states.size());
                    for (uint64_t row = 0; row < host.states.size(); ++row) {
                        const auto slot = row % 5;
                        if (slot == 3 && precision) {
                            expect(output[row].first == 0 && (status[row] & 255u) == ru::kNumericRange,
                                   "failed numeric row is distinct from a valid NULL");
                            continue;
                        }
                        expect(status[row] == ru::kRowOk && output[row].first ==
                               (slot == 0 ? 0 : slot == 1 ? 1 : 2),
                               "NULL/EMPTY rows demand no precision and retain their slots");
                        overlay_tolerance::Operands input;
                        input.add(std::vector<Polygon>{box});
                        const auto expected = slot < 2 ? std::vector<Polygon>{} : std::vector<Polygon>{box};
                        expect(overlay_tolerance::compare_unordered(expected, output[row].second, input).empty(),
                               "valid adjacent row retains independent rectangle geometry");
                    }
                }
            }
        }
    }
}

void retry_identity_models() {
    PairColumn host;
    std::vector<Polygon> expected;
    for (double magnitude : {1e15, 1.0, 1e5}) {
        const Polygon box{{{0, 0}, {0, magnitude}, {magnitude, magnitude},
                            {magnitude, 0}, {0, 0}}};
        host.pair(polygon_model(box), polygon_model({}));
        expected.push_back(box);
        if (magnitude == 1e15) { host.null(); expected.push_back({}); }
    }
    DeviceArray<double> xy(host.xy), tolerance(std::vector<double>{0, NAN, NAN, NAN});
    DeviceArray<uint64_t> points(host.points), rows(host.rows), middle(host.middle);
    DeviceArray<ru::RingRole> roles(host.roles);
    DeviceArray<uint8_t> states(host.states);
    const ru::Curves curves{xy.data, points.data, rows.data, nullptr, states.data,
        host.states.size(), host.roles.size(), host.xy.size() / 2};
    const ru::Selection selection{ru::Rule{}, {middle.data, roles.data}, ru::Composition::kOperandSides};
    for (auto strategy : {ru::DepthStrategy::kPropagate, ru::DepthStrategy::kTreeRays,
                           ru::DepthStrategy::kBlockRays}) {
        for (uint64_t cap : {uint64_t(10), ru::Options{}.max_points}) {
            for (bool areas : {false, true}) {
                workspace_tracking::DeviceWorkspace ws;
                Sink sink(host.states.size(), 0, areas);
                ru::Options options;
                options.depth = strategy;
                options.noder = ru::Noder::kTolerance;
                options.tolerance = tolerance.data;
                options.renode = ru::Renode::kSnapRounding;
                options.max_points = cap;
                options.ray_row_points = options.block_noding_points = 0;
                const auto result = ru::run(curves, selection, ws, sink, nullptr, options);
                checked(cudaStreamSynchronize(ws.stream), "mixed-magnitude retry retirement");
                expect(result.cuda_status == 0 && result.failure == ru::kNone &&
                       !result.exceeds_points && result.renoded != 0 && ws.live == 0,
                       "failed precision rows recover at their original magnitudes and positions");
                const auto status = sink.statuses(host.states.size());
                for (auto value : status) expect(value == ru::kRowOk, "retry leaves no stale numeric status");
                if (areas) {
                    expect(sink.allocations == 0, "area retries publish no geometry allocation");
                    const auto values = sink.areas(host.states.size());
                    for (size_t row = 0; row < expected.size(); ++row) {
                        if (!host.states[row]) continue;
                        const double side = expected[row][0][1].y;
                        expect(values[row] == side * side, "retried area scatters to its original row");
                    }
                } else {
                    expect(sink.allocations == 1, "retry geometry publishes one complete column");
                    const auto output = sink.rows();
                    for (size_t row = 0; row < expected.size(); ++row) {
                        expect(output[row].first == host.states[row], "retry preserves NULL and present row identity");
                        overlay_tolerance::Operands operands;
                        operands.add(std::vector<Polygon>{expected[row]});
                        const auto answer = expected[row].empty() ? std::vector<Polygon>{}
                            : std::vector<Polygon>{expected[row]};
                        expect(overlay_tolerance::compare_unordered(answer, output[row].second, operands).empty(),
                               "retry preserves each independent rectangle area set");
                    }
                }
            }
        }
    }
    std::cout << "retry identity models: distinct original/retry positions and magnitudes; "
                 "full geometry, area scatter, NULL, whole/ranged and three depth routes\n";
}

void tolerance_models() {
    precision_row_models();
    retry_identity_models();
    PairColumn host;
    std::vector<Polygon> expected;
    const auto null = [&] { host.null(); expected.push_back({}); };
    const auto pair = [&](const Polygon& a, const Polygon& b, const Polygon& answer) {
        host.pair(polygon_model(a), polygon_model(b));
        expected.push_back(answer);
    };
    for (double scale : {1e-5, 1.0, 1e10}) {
        const Polygon box{{{0, 0}, {0, 4 * scale}, {4 * scale, 4 * scale},
                            {4 * scale, 0}, {0, 0}}};
        Polygon wound = box;
        wound.front().insert(wound.front().end(), box.front().begin() + 1, box.front().end());
        const Polygon inside{{{scale, scale}, {scale, 2 * scale}, {2 * scale, 2 * scale},
                               {2 * scale, scale}, {scale, scale}}};
        const Polygon collapsed{{{5 * scale, 0}, {6 * scale, 0}, {7 * scale, 0}, {5 * scale, 0}}};
        null();
        pair(wound, inside, box);
        pair(collapsed, {}, {});
        pair({}, box, box);
    }
    DeviceArray<double> xy(host.xy);
    DeviceArray<uint64_t> points(host.points), rows(host.rows), middle(host.middle);
    DeviceArray<ru::RingRole> roles(host.roles);
    DeviceArray<uint8_t> states(host.states);
    const ru::Curves curves{xy.data, points.data, rows.data, nullptr, states.data,
        host.states.size(), host.roles.size(), host.xy.size() / 2};
    const ru::Selection selection{ru::Rule{}, {middle.data, roles.data}, ru::Composition::kOperandSides};
    for (auto strategy : {ru::DepthStrategy::kPropagate, ru::DepthStrategy::kTreeRays,
                           ru::DepthStrategy::kBlockRays}) {
        for (uint64_t cap : {uint64_t(40), ru::Options{}.max_points}) {
            workspace_tracking::DeviceWorkspace ws;
            Sink sink(host.states.size());
            RecordingObserver observer;
            ru::Options options;
            options.depth = strategy;
            options.ray_row_points = 0;
            options.block_noding_points = 0;
            options.max_points = cap;
            options.renode = ru::Renode::kSnapRounding;
            const auto result = ru::run(curves, selection, ws, sink, &observer, options);
            checked(cudaStreamSynchronize(ws.stream), "tolerance retry output and retirement");
            expect(result.cuda_status == 0 && result.failure == ru::kNone &&
                   !result.exceeds_points && result.renoded != 0 && sink.allocations == 1,
                   "tolerance/strict-self retry answers original area-set union");
            expect(ws.live == 0, "tolerance retry scratch retires after queued uses");
            if (cap == 40) expect(result.ranges > 1, "retry precision and maps traverse row ranges");
            for (uint64_t row = 0; row < expected.size(); ++row) {
                if (host.states[row] == 0) {
                    expect(sink.rows()[row].first == 0, "retry preserves preceding NULL row");
                    continue;
                }
                overlay_tolerance::Operands input;
                input.add(std::vector<Polygon>{expected[row]});
                const auto parts = expected[row].empty() ? std::vector<Polygon>{}
                    : std::vector<Polygon>{expected[row]};
                expect(overlay_tolerance::compare_unordered(parts, sink.rows()[row].second,
                    input).empty(), "retry full geometry matches independent area-set model");
                expect(sink.statuses(host.states.size())[row] == ru::kRowOk,
                       "recovered original row has no stale attempt failure");
            }
            for (auto row : observer.rows)
                expect(row < host.states.size() && host.states[row] != 0,
                       "retry observer composes range and failed-row identity");
        }
    }
    uf::Observation model;
    model.name = "tolerance retry independent double-wound area set";
    const Polygon box{{{0, 0}, {0, 4}, {4, 4}, {4, 0}, {0, 0}}};
    Polygon wound = box;
    wound.front().insert(wound.front().end(), box.front().begin() + 1, box.front().end());
    model.input.family = 6;
    model.input.empty = false;
    model.input.members = 2;
    model.input.children = {polygon_model(wound), polygon_model(box)};
    model.output = polygon_model(box);
    ru::Options options;
    options.renode = ru::Renode::kSnapRounding;
    resource_controls(model, false, options);
    std::cout << "paired tolerance models: original magnitude, failed-row/range maps, strict-self, "
                 "NULL/EMPTY/collapse, full geometry, observers and real retirement\n";
}

void retry_failure_models(const uf::Corpus& inventory) {
    const uf::Observation *without_holes = nullptr, *with_holes = nullptr, *b_only = nullptr;
    for (const auto& observation : inventory.supplement) {
        if (observation.outcome != uf::Outcome::reference_error) continue;
        const auto& children = observation.input.children;
        if (children.size() != 2 || children[0].polygons.empty() || children[1].polygons.empty()) continue;
        const auto a_rings = children[0].polygons.front().size();
        const auto b_rings = children[1].polygons.front().size();
        if (a_rings == 1 && b_rings == 1 && !without_holes) without_holes = &observation;
        if (a_rings > 1 && b_rings == 1 && !with_holes) with_holes = &observation;
        if (a_rings == 1 && b_rings > 1 && !b_only) b_only = &observation;
    }
    expect(without_holes && with_holes && b_only, "retry failures need independent shell/hole/B-only error records");
    auto run = [](const PairColumn& host, workspace_tracking::DeviceWorkspace& ws,
                  Sink& sink, const ru::Options& options, int operand = -1) {
        DeviceArray<double> xy(host.xy);
        DeviceArray<uint64_t> points(host.points), rows(host.rows), middle(host.middle);
        DeviceArray<ru::RingRole> roles(host.roles);
        DeviceArray<uint8_t> states(host.states);
        const ru::Curves curves{xy.data, points.data, rows.data, nullptr, states.data,
            host.states.size(), host.roles.size(), host.xy.size() / 2};
        const ru::Selection selection{ru::Rule{}, {middle.data, roles.data}, ru::Composition::kOperandSides};
        const auto result = operand < 0 ? ru::run(curves, selection, ws, sink, nullptr, options)
            : ru::detail::self_overlay_operand(curves, selection, unsigned(operand), ws, sink, options);
        checked(cudaStreamSynchronize(ws.stream), "failure matrix scratch retirement");
        expect(result.cuda_status == 0 && !result.exceeds_points && ws.live == 0,
               "failure controls preserve runtime/resource/retirement distinctions");
        return result;
    };
    for (auto depth : {ru::DepthStrategy::kPropagate, ru::DepthStrategy::kTreeRays,
                       ru::DepthStrategy::kBlockRays}) {
        PairColumn failed;
        failed.null();
        for (const auto* observation : {with_holes, without_holes})
            failed.pair(observation->input.children[0], observation->input.children[1]);
        ru::Options first;
        first.depth = depth;
        first.ray_row_points = first.block_noding_points = 0;
        first.on_failure = ru::OnFailure::kDropRows;
        workspace_tracking::DeviceWorkspace ws;
        Sink initial(failed.states.size());
        const auto baseline = run(failed, ws, initial, first);
        const auto statuses = initial.statuses(failed.states.size());
        expect(baseline.failure != ru::kNone && statuses[1] != ru::kRowOk && statuses[2] != ru::kRowOk &&
               (statuses[1] >> 8) != (statuses[2] >> 8), "independent errors must reach several original stages");
        ru::Options retry = first;
        retry.renode = ru::Renode::kSnapRounding;
        retry.on_failure = ru::OnFailure::kStop;
        Sink stopped(failed.states.size());
        const auto result = run(failed, ws, stopped, retry);
        expect(result.failure == baseline.failure && result.failed_stage == baseline.failed_stage &&
               result.failed_row == baseline.failed_row && stopped.allocations == 0 && result.family_mask == 0,
               "exhausted Stop preserves the original global failure without publication");
        auto expected = statuses;
        for (auto& status : expected)
            if ((status >> 8) > baseline.failed_stage) status = ru::kRowOk;
        expect(stopped.statuses(failed.states.size()) == expected,
               "Stop retires statuses from checks after the original first failing stage");

        PairColumn column;
        column.null();
        const Polygon box{{{0, 0}, {0, 4}, {4, 4}, {4, 0}, {0, 0}}};
        column.pair(polygon_model(box), polygon_model({}));
        column.pair(b_only->input.children[0], b_only->input.children[1]);
        Sink a(column.states.size()), b(column.states.size());
        run(column, ws, a, first, 0);
        run(column, ws, b, first, 1);
        expect(a.statuses(column.states.size())[2] == ru::kRowOk &&
               b.statuses(column.states.size())[2] != ru::kRowOk,
               "strict self control must fail on operand B alone");
        retry.on_failure = ru::OnFailure::kDropRows;
        Sink dropped(column.states.size());
        const auto failure = run(column, ws, dropped, retry);
        expect(failure.failure != ru::kNone && failure.failed_row == 2 && dropped.allocations == 1,
               "DropRows reports the original B-only error while publishing other rows");
        const auto output = dropped.rows();
        expect(output[0].first == 0 && output[2].first == 0 && output[2].second.empty(),
               "B-only self failure publishes no retained A geometry");
        overlay_tolerance::Operands operands;
        operands.add(std::vector<Polygon>{box});
        expect(output[1].first == 2 && overlay_tolerance::compare_unordered({box}, output[1].second, operands).empty(),
               "B-only failure leaves the independent adjacent rectangle intact");
        uint64_t vertices = 0;
        for (const auto& ring : box) vertices += ring.size();
        expect(failure.totals.parts == 1 && failure.totals.rings == box.size() &&
               failure.totals.vertices == vertices &&
               downloaded(dropped.output.row_parts, column.states.size() + 1, ws).back() == failure.totals.parts,
               "B-only failure leaves ghost parts/rings/vertices in the published totals");
    }
    std::cout << "paired failure models: distinct original stages under Stop; B-only strict self; "
                 "DropRows full geometry and no publication for failed rows\n";
}

// Fold `fold` of `folds` compares the answer and the error rows whose index
// among the corpus's answers or errors is `fold` modulo `folds`; the folds
// together compare every row. A folded run leaves retry_failure_models to
// `--failures`.
void retained(const std::string& fixtures, bool launch_scope = false, uint64_t fold = 0, uint64_t folds = 1) {
    const auto inventory = uf::read_corpus(fixtures);
    if (folds == 1) retry_failure_models(inventory);
    uint64_t compared = 0, supplement_pairs = 0, supplement_compared = 0, cascades = 0, errors = 0;
    uint64_t answers_seen = 0, errors_seen = 0;
    bool selected_error = false;
    const uf::Observation* smallest = nullptr;
    size_t smallest_points = SIZE_MAX;
    std::vector<CaseExtent> admitted;
    for (const auto* corpus : {&inventory.original, &inventory.scalar, &inventory.supplement}) {
        for (const auto& observation : *corpus) {
            const auto& input = observation.input;
            const bool pair = input.family == 6 && !input.zm && input.children.size() == 2 &&
                !input.children[0].empty && !input.children[1].empty;
            const auto leaves = std::count_if(input.children.begin(), input.children.end(),
                                              [](const uf::Geometry& child) { return !child.empty; });
            if (corpus == &inventory.supplement && !pair) {
                const bool polygons = input.family == 3 ? !input.empty
                                                        : input.family == 6 && leaves > 0;
                expect(!input.zm && polygons,
                       "supplement input must reach paired or cascade comparison");
                ++cascades;
                continue;
            }
            if (!pair) continue;
            expect(input.children[0].family == 3 && input.children[1].family == 3,
                   "scalar pair has two polygon operands");
            if (corpus == &inventory.supplement) ++supplement_pairs;
            size_t size = 0;
            for (const auto& polygon : uf::xy_polygons(input))
                for (const auto& ring : polygon) size += ring.size();
            const bool answer = observation.outcome == uf::Outcome::answer;
            if ((answer ? answers_seen++ : errors_seen++) % folds != fold) continue;
            if (launch_scope && !answer && selected_error) continue;
            if (!answer) selected_error = true;
            if (answer && size < smallest_points) { smallest = &observation; smallest_points = size; }
            uint64_t noded_points = 0;
            for (const auto strategy : {ru::DepthStrategy::kPropagate,
                                        ru::DepthStrategy::kTreeRays,
                                        ru::DepthStrategy::kBlockRays}) {
                ru::Options options;
                options.depth = strategy;
                options.ray_row_points = 0;
                options.ordering = ru::OrderingPolicy::kReferenceOrder;
                options.renode = ru::Renode::kSnapRounding;
                noded_points = std::max(noded_points, compare(observation, options));
            }
            if (answer) admitted.push_back({&observation, noded_points});
            else ++errors;
            if (corpus == &inventory.supplement) ++supplement_compared;
            ++compared;
        }
    }
    expect(compared != 0, "no independent two-component scalar cases");
    expect(supplement_pairs + cascades == inventory.supplement.size(), "incomplete supplemental paired domain");
    expect(answers_seen >= folds && errors_seen >= folds, "every fold compares an answer and a typed error");
    if (launch_scope) expect(selected_error, "launch coverage includes its retained typed failure");
    expect(smallest != nullptr, "range control has an independent scalar authority");
    column_controls(*smallest, admitted);
    ru::Options resource_options;
    resource_options.renode = ru::Renode::kSnapRounding;
    resource_controls(*smallest, false, resource_options, true);
    std::cout << (launch_scope ? "paired launch scope: " : "paired retained: ")
              << "fold " << fold << " of " << folds << ": "
              << compared << " two-nonempty-component rows (" << errors
              << " typed errors) x3 depth settings; " << supplement_compared
              << " supplemental rows; " << cascades
              << " supplemental cascades left to grouped_region_union_cascade; " << inventory.original.size() + inventory.scalar.size() +
                 inventory.supplement.size() << " complete records validated\n";
}
}  // namespace

// <fixtures>: the models and the retained corpus. --models: the models only;
// --models N: model family N only, 0 the operand, 1 the floating-validation,
// 2 the strict-self and 3 the tolerance models. --launches <fixtures>: the
// retained corpus's launch scope only. --retained <fixtures>: the retained
// corpus only. --failures <fixtures>: the retry failure models only.
// --fold K N <fixtures>: fold K of N of the retained corpus's rows.
int main(int argc, char** argv) {
    try {
        const bool launches = argc == 3 && std::string(argv[1]) == "--launches";
        const bool retained_only = argc == 3 && std::string(argv[1]) == "--retained";
        const bool models = argc >= 2 && std::string(argv[1]) == "--models";
        const int family = models && argc == 3 ? std::stoi(argv[2]) : -1;
        const bool failures = argc == 3 && std::string(argv[1]) == "--failures";
        const bool folded = argc == 5 && std::string(argv[1]) == "--fold";
        expect(argc == 2 || launches || retained_only || failures || folded ||
                   (models && argc == 3 && family >= 0 && family <= 3),
               "fixture directory required");
        if (launches) {
            retained(argv[2], true);
            return 0;
        }
        if (retained_only) {
            retained(argv[2]);
            return 0;
        }
        if (failures) {
            retry_failure_models(uf::read_corpus(argv[2]));
            return 0;
        }
        if (folded) {
            const uint64_t fold = std::stoull(argv[2]), folds = std::stoull(argv[3]);
            expect(fold < folds, "--fold K N requires K < N");
            retained(argv[4], false, fold, folds);
            return 0;
        }
        if (family < 0 || family == 0) operand_models::run();
        if (family < 0 || family == 1) floating_validation_models();
        if (family < 0 || family == 2) strict_self_models();
        if (family < 0 || family == 3) tolerance_models();
        if (models) return 0;
        retained(argv[1]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

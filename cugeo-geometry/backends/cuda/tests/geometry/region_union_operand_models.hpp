// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "src/device/region_union_stars.cuh"
#include "src/device/region_union_rows.cuh"

#include "region_union_harness.hpp"
#include "src/device/region_union_operand_sides.cuh"

#include <cstddef>
#include <iostream>

namespace operand_models {
using namespace union_harness;
namespace detail = ru::detail;

struct Box {
    double x0, y0, x1, y1;
    bool contains(P p) const { return x0 < p.x && p.x < x1 && y0 < p.y && p.y < y1; }
};
struct Area {
    Box shell;
    std::vector<Box> holes;
    bool contains(P p) const {
        if (!shell.contains(p)) return false;
        return std::none_of(holes.begin(), holes.end(), [&](const Box& h) { return h.contains(p); });
    }
};
using Operand = std::vector<Area>;

inline void area_guard() {
    const std::vector<double> operands{2, .25, 2, .8464, 0, 0, 3, 1,
                                       11, 0, 11.01, 0, 0, 11.01, 1, -1, 1, -1,
                                       NAN, 0, 0, NAN, INFINITY, INFINITY, 0, 0, 0, 0};
    const std::vector<double> results{1.25, 1.8464, 0, 1, 10, 10, 10, 1.79, 1.8,
                                       1, 1, INFINITY, NAN, INFINITY};
    const std::vector<bool> expected{false, true, true, false, true, false, false, false, true,
                                     false, false, false, false, true};
    DeviceArray<double> input(operands), output(results);
    DeviceArray<uint8_t> states(std::vector<uint8_t>(results.size(), 2));
    DeviceArray<uint32_t> status(std::vector<uint32_t>(results.size(), ru::kRowOk));
    DeviceArray<uint64_t> word(std::vector<uint64_t>{UINT64_MAX});
    TestWorkspace ws;
    expect(detail::check_operand_areas(results.size(), states.data, status.data, input.data,
        output.data, {word.data, status.data, 7}, ws) == 0, "area guard launch");
    checked(cudaStreamSynchronize(ws.stream), "area guard ready");
    const auto failures = status.host(results.size());
    const auto actual = output.host(results.size());
    for (size_t i = 0; i < results.size(); ++i) {
        const bool passes = expected[i];
        expect(failures[i] == (passes ? ru::kRowOk : (7u << 8) | ru::kAreaMismatch),
               "area guard differs from independent inequality model");
        expect(actual[i] == (passes ? results[i] : 0), "failed area is not published");
    }
    expect(word.host(1)[0] == ru::kAreaMismatch, "area guard first original row");
    DeviceArray<uint8_t> null(std::vector<uint8_t>{0});
    checked(cudaMemsetAsync(status.data, 0xff, sizeof(uint32_t), ws.stream), "NULL guard ready status");
    expect(detail::check_operand_areas(1, null.data, status.data, nullptr, nullptr,
        {word.data, status.data, 7}, ws) == 0, "NULL area guard launch");
    checked(cudaStreamSynchronize(ws.stream), "NULL area guard payload suppression");
}

inline bool contains(const Operand& operand, P point) {
    return std::any_of(operand.begin(), operand.end(), [&](const Area& a) { return a.contains(point); });
}

inline void line_graph(uint64_t count, int8_t first, int8_t last, bool partner_only = false) {
    std::vector<detail::Star> stars;
    std::vector<detail::OperandSide> host(2 * count);
    std::vector<uint64_t> identities;
    for (uint64_t k = 0; k < count; ++k) {
        stars.push_back({double(k), 0, double(k + 1), 0, 0, uint32_t(2 * k)});
        stars.push_back({double(k + 1), 0, double(k), 0, 0, uint32_t(2 * k + 1)});
        identities.push_back(k);
    }
    std::stable_sort(stars.begin(), stars.end(), [](const auto& a, const auto& b) {
        return a.x < b.x;
    });
    host.front().line = first;
    host[2 * (count - 1)].line = last;
    host.front().present = host[2 * (count - 1)].present = !partner_only;
    DeviceArray<detail::Star> nodes(stars);
    DeviceArray<detail::OperandSide> sides(host);
    DeviceArray<uint64_t> copy(identities), rows(std::vector<uint64_t>{0, count}),
        word(std::vector<uint64_t>{UINT64_MAX});
    DeviceArray<uint32_t> status(std::vector<uint32_t>{ru::kRowOk});
    detail::Lines runs{};
    runs.row_lines = rows.data;
    runs.rows = 1;
    runs.lines = count;
    TestWorkspace ws;
    {
        ru::Scope scope(ws);
        expect(detail::propagate_operand_lines(nodes.data, stars.size(), runs,
            {sides.data, copy.data, nullptr}, scope) == 0,
            "line graph propagation launch");
        checked(cudaStreamSynchronize(ws.stream), "line graph locations ready");
        expect(status.host(1)[0] == ru::kRowOk, "linear propagation does not reject competing seeds");
        for (uint64_t k = 1; k + 1 < count; ++k) {
            int8_t value = -2;
            ws.download(&value, &sides.data[2 * k].line, sizeof value);
            const auto expected = partner_only ? detail::kUnknownLocation : first >= 0 ? first : last;
            expect(value == expected, "known location reaches every connected unknown edge");
        }
    }
    checked(cudaStreamSynchronize(ws.stream), "line graph scratch retired");
}

inline void dangling_boundaries() {
    const std::vector<detail::Point> points{{0, 0}, {0, 2}, {2, 2}, {2, 0}, {0, 0}};
    DeviceArray<detail::Point> xy(points);
    DeviceArray<uint64_t> source_offsets(std::vector<uint64_t>{0, 5}),
        broken_offsets(std::vector<uint64_t>{0, 4}), rows(std::vector<uint64_t>{0, 1}),
        line_of(std::vector<uint64_t>(5, 0)), middle(std::vector<uint64_t>{1}),
        curve(std::vector<uint64_t>{0}), word(std::vector<uint64_t>{UINT64_MAX});
    DeviceArray<ru::RingRole> roles(std::vector<ru::RingRole>{ru::RingRole::kShell});
    DeviceArray<uint8_t> states(std::vector<uint8_t>{2});
    DeviceArray<uint32_t> status(std::vector<uint32_t>{ru::kRowOk});
    const detail::Lines source{xy.data, source_offsets.data, rows.data, line_of.data, 1, 1, 5};
    const detail::Lines broken{xy.data, broken_offsets.data, rows.data, line_of.data, 1, 1, 4};
    const ru::Curves input{reinterpret_cast<const double*>(xy.data), source_offsets.data,
        rows.data, nullptr, states.data, 1, 1, 5};
    TestWorkspace ws;
    {
        ru::Scope scope(ws);
        detail::OperandSides labels;
        auto* directions = scope.get<int8_t>(1);
        expect(detail::probe_operand_sides(input, source, {broken, curve.data, {}},
            {middle.data, roles.data}, {}, scope, labels, directions, nullptr,
            {word.data, status.data, 1}) == 0, "broken cyclic arrangement launch");
        checked(cudaStreamSynchronize(ws.stream), "cyclic closure ready");
        expect(status.host(1)[0] == ru::kRowOk,
               "the reference node labeller skips degree-one boundary nodes");
    }
    checked(cudaStreamSynchronize(ws.stream), "cyclic closure scratch retired");
}

inline void decimal_output_frame() {
    std::vector<detail::Ring> rings(3);
    rings[0].row = 0;
    rings[1].row = 2;
    rings[2].row = 3;
    DeviceArray<detail::Ring> records(rings);
    DeviceArray<uint64_t> offsets(std::vector<uint64_t>{0, 2, 5, 7});
    DeviceArray<double> scales(std::vector<double>{10, 1, 100, std::nextafter(.1, INFINITY)});
    DeviceArray<detail::Point> xy(std::vector<detail::Point>{
        {10, 20}, {-30, -40}, {25, -50}, {700, 900}, {0.0, -0.0}, {1, -2}, {-3, 4}});
    const std::vector<detail::Point> expected{
        {1, 2}, {-3, -4}, {.25, -.5}, {7, 9}, {0.0, -0.0}, {10, -20}, {-30, 40}};
    TestWorkspace ws;
    expect(detail::unscale_decimal_ring_points(records.data, rings.size(), offsets.data,
        expected.size(), scales.data, xy.data, ws) == 0, "decimal output conversion");
    checked(cudaStreamSynchronize(ws.stream), "decimal output ready");
    const auto actual = xy.host(expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        expect(std::memcmp(&actual[i].x, &expected[i].x, sizeof(double)) == 0 &&
               std::memcmp(&actual[i].y, &expected[i].y, sizeof(double)) == 0,
               "decimal world coordinates, row association and signed zero");
    expect(detail::unscale_decimal_ring_points(nullptr, 0, nullptr, 0, nullptr, nullptr, ws) == 0,
           "empty decimal output reads no payload");
}

inline void original_retry_failures() {
    std::vector<uint32_t> original(9, ru::kRowOk);
    original[1] = (2u << 8) | ru::kInvalidOperand;
    original[3] = (1u << 8) | ru::kNodingMismatch;
    original[5] = (7u << 8) | ru::kAreaMismatch;
    original[7] = (3u << 8) | ru::kCollapsedRing;
    const std::vector<uint64_t> row_ids{1, 3, 5, 7};
    for (const auto& retry : std::vector<std::vector<uint32_t>>{
            {ru::kRowOk, (3u << 8) | ru::kUnlinkedNode, (1u << 8) | ru::kNodingMismatch, ru::kRowOk},
            {ru::kRowOk, ru::kRowOk, (1u << 8) | ru::kNodingMismatch, ru::kRowOk},
            {ru::kRowOk, ru::kRowOk, ru::kRowOk, ru::kRowOk}}) {
        auto expected = original;
        for (size_t j = 0; j < row_ids.size(); ++j)
            if (retry[j] == ru::kRowOk) expected[row_ids[j]] = ru::kRowOk;
        uint64_t winner = UINT64_MAX;
        for (uint64_t r = 0; r < expected.size(); ++r) {
            if (expected[r] == ru::kRowOk) continue;
            if (winner == UINT64_MAX || (expected[r] >> 8) < (expected[winner] >> 8)) winner = r;
        }
        DeviceArray<uint32_t> statuses(original), retried(retry);
        DeviceArray<uint64_t> rows(row_ids);
        TestWorkspace ws;
        ru::Result result;
        expect(detail::restore_retry_status(retried.data, rows.data, row_ids.size(),
            statuses.data, result, ws) == 0, "original retry failure merge");
        expect(statuses.host(original.size()) == expected,
               "retry success clears a row; exhaustion retains its original typed failure");
        expect(result.failed_row == winner &&
            result.failed_stage == (winner == UINT64_MAX ? 0 : expected[winner] >> 8) &&
            result.failure == (winner == UINT64_MAX ? ru::kNone : expected[winner] & 255u),
            "only unrecovered original failures compete in the failure winner");
    }
}

inline void endpoint_locations() {
    const double epsilon = 0x1p-40;
    const std::vector<detail::Point> source_points{
        {0, 0}, {0, 4}, {4, 4}, {4, 0}, {0, 0},
        {1, 1}, {1, 2}, {4 + 2 * epsilon, 2}, {4 + 2 * epsilon, 1}, {1, 1}};
    const std::vector<detail::Point> noded_points{
        {0, 0}, {0, 4}, {4 + 4 * epsilon, 4}, {4 + 4 * epsilon, 0}, {0, 0},
        {1, 1}, {1, 2}, {4 + 2 * epsilon, 2},
        {4 + 2 * epsilon, 2}, {4 + 2 * epsilon, 1}, {1, 1}};
    DeviceArray<detail::Point> source_xy(source_points), noded_xy(noded_points);
    DeviceArray<uint64_t> source_offsets(std::vector<uint64_t>{0, 5, 10}),
        source_rows(std::vector<uint64_t>{0, 2}),
        source_lines(std::vector<uint64_t>{0, 0, 0, 0, 0, 1, 1, 1, 1, 1}),
        noded_offsets(std::vector<uint64_t>{0, 5, 8, 11}),
        noded_rows(std::vector<uint64_t>{0, 3}),
        noded_lines(std::vector<uint64_t>{0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2}),
        original_curve(std::vector<uint64_t>{0, 1, 1}), split(std::vector<uint64_t>{1});
    DeviceArray<ru::RingRole> roles(std::vector<ru::RingRole>(2, ru::RingRole::kShell));
    DeviceArray<uint8_t> states(std::vector<uint8_t>{2});
    DeviceArray<uint64_t> word(std::vector<uint64_t>{UINT64_MAX});
    DeviceArray<uint32_t> status(std::vector<uint32_t>{ru::kRowOk});
    const detail::Lines source{source_xy.data, source_offsets.data, source_rows.data,
                                 source_lines.data, 1, 2, source_points.size()};
    const detail::Lines noded{noded_xy.data, noded_offsets.data, noded_rows.data,
                                noded_lines.data, 1, 3, noded_points.size()};
    const ru::Curves input{reinterpret_cast<const double*>(source_xy.data), source_offsets.data,
                            source_rows.data, nullptr, states.data, 1, 2, source_points.size()};
    TestWorkspace ws;
    {
        ru::Scope scope(ws);
        detail::OperandSides labels;
        auto* direction = scope.get<int8_t>(3);
        ru::Options options;
        options.ray_row_points = 0;
        expect(detail::probe_operand_sides(input, source, {noded, original_curve.data, {}},
            {split.data, roles.data}, options, scope, labels, direction, nullptr,
            {word.data, status.data, 1}) == 0, "endpoint source-frame model");
        checked(cudaStreamSynchronize(ws.stream), "endpoint model ready");
        expect(word.host(1)[0] == UINT64_MAX, "provided noded arrangement is consistent");
        const Box original{0, 0, 4, 4};
        for (uint64_t k : {uint64_t(1), uint64_t(2)}) {
            const auto begin = k == 1 ? 5 : 8, end = k == 1 ? 8 : 11;
            const auto p = noded_points[begin], q = noded_points[end - 1];
            const bool first = original.contains({p.x, p.y}), last = original.contains({q.x, q.y});
            expect(first != last, "endpoint model distinguishes testing one end");
            int8_t actual = -1;
            checked(cudaMemcpy(&actual, &labels.sides[2 * k].line, sizeof actual,
                                 cudaMemcpyDeviceToHost), "endpoint label");
            expect(actual == int(first && last),
                   "disconnected location uses both ends against original input");
        }
    }
    checked(cudaStreamSynchronize(ws.stream), "endpoint model retired");
}

inline void add_box(const Box& box, bool hole, bool reverse, std::vector<double>& xy,
                     std::vector<uint64_t>& offsets, std::vector<ru::RingRole>& roles) {
    Ring ring{{box.x0, box.y0}, {box.x0, box.y1}, {box.x1, box.y1},
              {box.x1, box.y0}, {box.x0, box.y0}};
    if (reverse) std::reverse(ring.begin(), ring.end());
    for (const auto& p : ring) { xy.push_back(p.x); xy.push_back(p.y); }
    offsets.push_back(xy.size() / 2);
    roles.push_back(hole ? ru::RingRole::kHole : ru::RingRole::kShell);
}

inline uint64_t check(const Operand& a, const Operand& b, bool reverse, int frame,
                        ru::DepthStrategy strategy) {
    std::vector<double> xy;
    std::vector<uint64_t> offsets{0};
    std::vector<ru::RingRole> roles;
    auto add = [&](const Operand& operand) {
        for (const auto& area : operand) {
            add_box(area.shell, false, reverse, xy, offsets, roles);
            for (const auto& hole : area.holes) add_box(hole, true, reverse, xy, offsets, roles);
        }
    };
    add(a);
    const uint64_t middle = roles.size();
    add(b);
    DeviceArray<double> source_xy(xy);
    auto scaled = xy;
    const double scale = frame == 1 ? 128 : frame == 2 ? 100 : 1;
    for (auto& ordinate : scaled) ordinate *= scale;
    DeviceArray<double> noding_xy(scaled), decimal(std::vector<double>{scale});
    DeviceArray<int32_t> binary(std::vector<int32_t>{-7});
    DeviceArray<uint64_t> points(offsets), rows(std::vector<uint64_t>{0, roles.size()}),
        split(std::vector<uint64_t>{middle});
    DeviceArray<ru::RingRole> ring_roles(roles);
    DeviceArray<uint8_t> states(std::vector<uint8_t>{2});
    DeviceArray<uint64_t> word(std::vector<uint64_t>{UINT64_MAX});
    DeviceArray<uint32_t> status(std::vector<uint32_t>{ru::kRowOk});
    TestWorkspace ws;
    uint64_t compared = 0;
    {
        ru::Scope scope(ws);
        auto* line_of = scope.get<uint64_t>(xy.size() / 2);
        expect(detail::assign_lines(points.data, roles.size(), xy.size() / 2, line_of,
                                     ws.stream, &ws.launches) == 0, "model line identity");
        const detail::Lines source{reinterpret_cast<const detail::Point*>(source_xy.data),
            points.data, rows.data, line_of, 1, roles.size(), xy.size() / 2};
        auto noding = source;
        noding.xy = reinterpret_cast<const detail::Point*>(noding_xy.data);
        detail::CoordinateFrame coordinate_frame;
        if (frame == 1) coordinate_frame.binary_unit = binary.data;
        if (frame == 2) coordinate_frame.decimal_scale = decimal.data;
        detail::NodedEdges edges;
        ru::Options parameters;
        parameters.chunk_pairs = 3;
        parameters.block_noding_points = 0;
        expect(detail::FloatingNoder(parameters).node(
            noding, coordinate_frame, scope, edges) == 0, "model noding");
        const ru::Curves curves{source_xy.data, points.data, rows.data, nullptr, states.data,
            1, roles.size(), xy.size() / 2};
        auto* directions = scope.get<int8_t>(edges.runs.lines);
        auto* depths = scope.get<int8_t>(2 * edges.runs.lines);
        detail::OperandSides labels;
        ru::Options options;
        options.depth = strategy;
        options.ray_row_points = 0;
        expect(detail::probe_operand_sides(curves, source, edges, {split.data, ring_roles.data},
            options, scope, labels, directions, depths, {word.data, status.data, 1}) == 0,
            "model side passes");
        checked(cudaStreamSynchronize(ws.stream), "model labels ready");
        expect(word.host(1)[0] == UINT64_MAX && status.host(1)[0] == ru::kRowOk,
               "rectangular model is topologically consistent");
        std::vector<detail::OperandSide> sides(2 * edges.runs.lines);
        std::vector<uint64_t> copies(edges.runs.lines), run_points(edges.runs.lines + 1);
        std::vector<detail::Point> coordinates(edges.runs.points);
        checked(cudaMemcpy2D(sides.data(), sizeof(sides[0]), labels.sides, sizeof(sides[0]),
                              sizeof(sides[0].delta), sides.size(), cudaMemcpyDeviceToHost),
                "model signed contributions");
        constexpr auto tail_begin = offsetof(detail::OperandSide, left);
        constexpr auto tail_end = offsetof(detail::OperandSide, hole) + sizeof(uint8_t);
        checked(cudaMemcpy2D(reinterpret_cast<uint8_t*>(sides.data()) + tail_begin,
            sizeof(sides[0]), reinterpret_cast<uint8_t*>(labels.sides) + tail_begin,
            sizeof(sides[0]), tail_end - tail_begin, sides.size(), cudaMemcpyDeviceToHost),
            "model named locations and roles");
        ws.download(copies.data(), labels.copy_of, copies.size() * sizeof(copies[0]));
        ws.download(run_points.data(), edges.runs.line_points, run_points.size() * sizeof(uint64_t));
        ws.download(coordinates.data(), edges.runs.xy, coordinates.size() * sizeof(coordinates[0]));
        for (uint64_t k = 0; k < edges.runs.lines; ++k) {
            if (copies[k] != k) continue;
            const auto p = coordinates[run_points[k]], q = coordinates[run_points[k] + 1];
            const double dx = (q.x - p.x) / scale, dy = (q.y - p.y) / scale;
            const double step = 1 / (64 * std::max(std::abs(dx), std::abs(dy)));
            const P middle_point{(p.x + q.x) / (2 * scale), (p.y + q.y) / (2 * scale)};
            const P left{middle_point.x - dy * step, middle_point.y + dx * step};
            const P right{middle_point.x + dy * step, middle_point.y - dx * step};
            for (unsigned operand = 0; operand < 2; ++operand) {
                const auto label = sides[2 * k + operand];
                const auto& boxes = operand ? b : a;
                const bool expected_left = contains(boxes, left), expected_right = contains(boxes, right);
                expect((label.delta ? label.left : label.line) == int(expected_left) &&
                       (label.delta ? label.right : label.line) == int(expected_right),
                       "operand labels differ from independent box membership");
                ++compared;
            }
        }
    }
    checked(cudaStreamSynchronize(ws.stream), "model scratch retired");
    expect(compared != 0, "empty model comparison domain");
    return compared;
}

inline void collapsed_labels(ru::RingRole first, ru::RingRole second) {
    std::vector<double> xy;
    std::vector<uint64_t> offsets{0};
    std::vector<ru::RingRole> roles;
    const Ring backtrack{{0, 0}, {1, 0}, {2, 0}, {0, 0}};
    for (auto role : {first, second}) {
        for (const auto& point : backtrack) {
            xy.push_back(point.x);
            xy.push_back(point.y);
        }
        offsets.push_back(xy.size() / 2);
        roles.push_back(role);
    }
    DeviceArray<double> coordinates(xy);
    DeviceArray<uint64_t> points(offsets), rows(std::vector<uint64_t>{0, 2}),
        middle(std::vector<uint64_t>{2}), word(std::vector<uint64_t>{UINT64_MAX});
    DeviceArray<ru::RingRole> ring_roles(roles);
    DeviceArray<uint8_t> states(std::vector<uint8_t>{2});
    DeviceArray<uint32_t> status(std::vector<uint32_t>{ru::kRowOk});
    TestWorkspace ws;
    {
        ru::Scope scope(ws);
        auto* line_of = scope.get<uint64_t>(xy.size() / 2);
        expect(detail::assign_lines(points.data, 2, xy.size() / 2, line_of,
            ws.stream, &ws.launches) == 0, "collapse model line identity");
        const detail::Lines source{reinterpret_cast<const detail::Point*>(coordinates.data),
            points.data, rows.data, line_of, 1, 2, xy.size() / 2};
        detail::NodedEdges edges;
        ru::Options parameters;
        parameters.chunk_pairs = 3;
        parameters.block_noding_points = 0;
        expect(detail::FloatingNoder(parameters).node(
            source, {}, scope, edges) == 0, "collapse model noding");
        const ru::Curves input{coordinates.data, points.data, rows.data, nullptr,
            states.data, 1, 2, xy.size() / 2};
        detail::OperandSides labels;
        auto* direction = scope.get<int8_t>(edges.runs.lines);
        expect(detail::probe_operand_sides(input, source, edges, {middle.data, ring_roles.data},
            {}, scope, labels, direction, nullptr, {word.data, status.data, 1}) == 0,
            "collapse model locations");
        checked(cudaStreamSynchronize(ws.stream), "collapse labels ready");
        expect(word.host(1)[0] == UINT64_MAX, "cancelled boundary has consistent cyclic locations");
        uint64_t compared = 0;
        for (uint64_t k = 0; k < edges.runs.lines; ++k) {
            uint64_t copy = UINT64_MAX;
            ws.download(&copy, labels.copy_of + k, sizeof copy);
            if (copy != k) continue;
            long long delta = 1;
            int8_t location = -1;
            uint8_t hole = 0, present = 0;
            ws.download(&delta, &labels.sides[2 * k].delta, sizeof delta);
            ws.download(&location, &labels.sides[2 * k].line, sizeof location);
            ws.download(&hole, &labels.sides[2 * k].hole, sizeof hole);
            ws.download(&present, &labels.sides[2 * k].present, sizeof present);
            const bool only_holes = first == ru::RingRole::kHole && second == ru::RingRole::kHole;
            expect(delta == 0 && present && bool(hole) == only_holes && location == int(only_holes),
                "cancelled shell defaults exterior; only-hole collapse defaults interior");
            ++compared;
        }
        expect(compared != 0, "collapse model compares real representative edges");
    }
    checked(cudaStreamSynchronize(ws.stream), "collapse model scratch retired");
}

inline void run() {
    area_guard();
    endpoint_locations();
    dangling_boundaries();
    decimal_output_frame();
    original_retry_failures();
    collapsed_labels(ru::RingRole::kShell, ru::RingRole::kShell);
    collapsed_labels(ru::RingRole::kHole, ru::RingRole::kHole);
    collapsed_labels(ru::RingRole::kShell, ru::RingRole::kHole);
    for (uint64_t count : {uint64_t(5), uint64_t(257)}) {
        line_graph(count, 1, -1);
        line_graph(count, -1, 0);
        line_graph(count, 0, 0);
        line_graph(count, 1, 0);
        line_graph(count, 1, 0, true);
        line_graph(count, -1, -1);
    }
    const std::vector<std::pair<Operand, Operand>> cases{
        {{{{0, 0, 2, 2}, {}}}, {{{4, 0, 6, 2}, {}}}},
        {{{{0, 0, 4, 4}, {}}}, {{{2, -1, 6, 3}, {}}}},
        {{{{0, 0, 6, 6}, {}}}, {{{2, 2, 4, 4}, {}}}},
        {{{{0, 0, 8, 8}, {{2, 2, 6, 6}}}}, {{{3, 3, 5, 5}, {}}}},
        {{{{0, 0, 2, 2}, {}}}, {{{2, 0, 4, 2}, {}}}},
        {{{{0, 0, 2, 2}, {}}, {{2, 0, 4, 2}, {}}}, {{{1, 1, 3, 3}, {}}}},
    };
    uint64_t comparisons = 0;
    for (const auto& [a, b] : cases)
        for (bool reverse : {false, true})
            for (int frame : {0, 1, 2})
                for (auto strategy : {ru::DepthStrategy::kPropagate,
                        ru::DepthStrategy::kTreeRays, ru::DepthStrategy::kBlockRays})
                    comparisons += check(a, b, reverse, frame, strategy);
    Operand many;
    for (unsigned k = 0; k < 65; ++k)
        many.push_back({Box{3.0 * k, 0, 3.0 * k + 2, 2}, {}});
    const Operand covering{{Box{-1, 1, 196, 3}, {}}};
    for (int frame : {0, 1, 2})
        for (auto strategy : {ru::DepthStrategy::kPropagate,
                ru::DepthStrategy::kTreeRays, ru::DepthStrategy::kBlockRays})
            comparisons += check(many, covering, false, frame, strategy);
    std::cout << "paired layer models: " << comparisons
              << " independent operand-side comparisons, original/binary/decimal frames\n";
}
}  // namespace operand_models

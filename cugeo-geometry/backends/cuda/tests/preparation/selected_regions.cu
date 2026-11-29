// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "runtime/query_internal.h"

#include "fragments/query.h"
#include "preparation/device_input.h"
#include "preparation/selected_regions.h"
#include "cugeo/geometry/cuda/api.h"
#include "sanitizer_budget.h"
#include "../sdk/validity_shapes.hpp"

#include <algorithm>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using cugeo_geometry_cuda::geometry::ZonesView;
using cugeo_geometry_cuda::runtime::Drain;
using cugeo_geometry_cuda::runtime::RunContext;
using cugeo_geometry_cuda::runtime::RunScope;
using cugeo_geometry_cuda::runtime::upload;
using sx::check;

namespace proof {

uint64_t checks = 0;
void expect(bool value, const char* why) {
    ++checks;
    if (!value) throw std::runtime_error(why);
}

struct Stream {
    cudaStream_t value = nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};

void append_ring(std::vector<double>& coordinates,
                 std::vector<uint64_t>& ring_coordinates,
                 double x0, double y0, double x1, double y1) {
    const double values[10] = {x0, y0, x1, y0, x1, y1, x0, y1, x0, y0};
    for (unsigned vertex = 0; vertex < 5; ++vertex) {
        coordinates.push_back(values[2 * vertex]);
        coordinates.push_back(values[2 * vertex + 1]);
        coordinates.push_back(1000.0 + vertex);
        coordinates.push_back(-1000.0 - vertex);
    }
    ring_coordinates.push_back(ring_coordinates.back() + 5);
}

struct Fixture {
    static constexpr uint64_t rows = 2048;
    sx::DeviceArena owner;
    ZonesView regions{};
    std::vector<uint64_t> lineage;
    std::vector<uint8_t> mask;
    std::vector<int64_t> keys;
    std::vector<uint8_t> key_validity;
    const uint64_t* d_lineage = nullptr;
    const uint8_t* d_mask = nullptr;
    const int64_t* d_keys = nullptr;
    const uint8_t* d_key_validity = nullptr;

    explicit Fixture(cudaStream_t stream)
        : lineage(rows), mask(rows), keys(rows), key_validity(rows, 1) {
        std::vector<double> coordinates;
        std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
        std::vector<uint8_t> states(rows, CUGEO_GEOMETRY_CUDA_NONEMPTY), families(rows, 3),
            dimensions(rows, CUGEO_GEOMETRY_CUDA_XY);
        for (uint64_t row = 0; row < rows; ++row) {
            lineage[row] = row;
            const double x = double(row) * 10.0;
            if (row == 511) {
                families[row] = 6;
                append_ring(coordinates, ring_coordinates, x, 0, x + 4, 4);
                part_rings.push_back(part_rings.back() + 1);
                append_ring(coordinates, ring_coordinates, x + 5, 0, x + 9, 4);
                part_rings.push_back(part_rings.back() + 1);
                row_parts.push_back(row_parts.back() + 2);
            } else if (row == 1000) {
                append_ring(coordinates, ring_coordinates, x, 0, x + 4, 4);
                append_ring(coordinates, ring_coordinates, x + 1, 1, x + 3, 3);
                part_rings.push_back(part_rings.back() + 2);
                row_parts.push_back(row_parts.back() + 1);
            } else {
                append_ring(coordinates, ring_coordinates, x, 0, x + 4, 4);
                part_rings.push_back(part_rings.back() + 1);
                row_parts.push_back(row_parts.back() + 1);
            }
        }
        dimensions[8] = CUGEO_GEOMETRY_CUDA_XYZ;
        // An indexed row view may reorder and repeat source rows. Stable
        // compaction preserves relation order rather than sorting source IDs.
        lineage[512] = 511;
        for (uint64_t row = 513; row < rows; ++row) lineage[row] = row - 1;
        lineage[7] = 511;
        lineage[511] = 7;
        for (uint64_t row = 0; row < rows; ++row)
            keys[row] = int64_t(10000 + lineage[row]);
        for (auto row : {7u, 511u, 512u, 1001u}) mask[row] = 1;
        key_validity[7] = 0;

        regions.rows = rows;
        regions.parts = row_parts.back();
        regions.rings = ring_coordinates.size() - 1;
        regions.vertices = ring_coordinates.back();
        regions.identity = {0x51, 0x62, 0x51, 0x62, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
        regions.coordinate_stride = 4;
        const auto logical = sx::layout_bytes(
            {coordinates.size() * 8, row_parts.size() * 8,
             part_rings.size() * 8, ring_coordinates.size() * 8, rows, rows,
             rows, rows * 8, rows, rows * 8, rows, rows * 8, rows});
        owner.reserve(logical, 128ull << 20, 0);
        cugeo_geometry_cuda_rt_query_stats stats{};
        RunContext context;
        context.stream = stream;
        RunScope scope(context);
        Drain drain;
#define UPLOAD(field, type, values)                                           \
    do {                                                                      \
        auto* pointer = owner.allocate<type>((values).size());                \
        upload(pointer, (values).data(), (values).size(), stats);             \
        regions.field = pointer;                                              \
    } while (0)
        UPLOAD(coordinates, double, coordinates);
        UPLOAD(row_parts, uint64_t, row_parts);
        UPLOAD(part_rings, uint64_t, part_rings);
        UPLOAD(ring_coordinates, uint64_t, ring_coordinates);
        UPLOAD(states, uint8_t, states);
        UPLOAD(families, uint8_t, families);
        UPLOAD(dimensions, uint8_t, dimensions);
#undef UPLOAD
        auto* line = owner.allocate<uint64_t>(rows);
        auto* selected = owner.allocate<uint8_t>(rows);
        auto* key_values = owner.allocate<int64_t>(rows);
        auto* valid = owner.allocate<uint8_t>(rows);
        upload(line, lineage.data(), rows, stats);
        upload(selected, mask.data(), rows, stats);
        upload(key_values, keys.data(), rows, stats);
        upload(valid, key_validity.data(), rows, stats);
        d_lineage = line;
        d_mask = selected;
        d_keys = key_values;
        d_key_validity = valid;
    }
};

struct Compact {
    sx::DeviceArena owner;
    cugeo_geometry_cuda_selected_region_output output{};
    Compact(const cugeo_geometry_cuda_selected_region_shape& shape, uint64_t scratch_bytes) {
        const auto logical = sx::layout_bytes(
            {shape.vertices * 32, (shape.rows + 1) * 8,
             (shape.parts + 1) * 8, (shape.rings + 1) * 8, shape.rows,
             shape.rows, shape.rows, shape.rows * 8, shape.rows,
             shape.rows * 8, scratch_bytes});
        owner.reserve(logical, 128ull << 20, 0);
        auto& regions = output.regions;
        regions.rows = shape.rows;
        regions.parts = shape.parts;
        regions.rings = shape.rings;
        regions.vertices = shape.vertices;
        regions.coordinate_stride = 4;
        regions.coordinates = owner.allocate<double>(shape.vertices * 4);
        regions.row_parts = owner.allocate<uint64_t>(shape.rows + 1);
        regions.part_rings = owner.allocate<uint64_t>(shape.parts + 1);
        regions.ring_coordinates = owner.allocate<uint64_t>(shape.rings + 1);
        regions.states = owner.allocate<uint8_t>(shape.rows);
        regions.families = owner.allocate<uint8_t>(shape.rows);
        regions.dimensions = owner.allocate<uint8_t>(shape.rows);
        regions.ids = owner.allocate<int64_t>(shape.rows);
        regions.id_valid = owner.allocate<uint8_t>(shape.rows);
        output.source_rows = owner.allocate<uint64_t>(shape.rows);
        scratch = owner.allocate<uint8_t>(scratch_bytes);
    }
    void* scratch = nullptr;
};

std::vector<std::pair<uint64_t, uint64_t>> execute_pairs(
    cugeo_geometry_cuda_rt_query_session* session, const cugeo_geometry_cuda_rt_points& points, cudaStream_t stream,
    cugeo_geometry_cuda_query_control& observed) {
    cugeo_geometry_cuda_prepared_view view{};
    view.struct_size = sizeof(view);
    view.abi_version = 1;
    expect(cugeo_geometry_cuda_cpp_get_prepared_view(session, &view) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "prepared view query failed");
    const cugeo_geometry_cuda_query_domain domain{0, points.rows, 0, view.regions.rows, 1, 1};
    sx::DeviceArena owner;
    const uint64_t capacity = points.rows * std::max<uint64_t>(view.regions.rows, 1);
    owner.reserve(sx::layout_bytes({points.rows * cugeo_geometry_cuda_cpp_query_state_bytes(),
                                    sizeof(cugeo_geometry_cuda_query_control), sizeof(uint64_t),
                                    capacity * 8, capacity * 8}),
                  64ull << 20, 0);
    auto* states = owner.allocate<uint8_t>(
        points.rows * cugeo_geometry_cuda_cpp_query_state_bytes());
    auto* control = owner.allocate<cugeo_geometry_cuda_query_control>(1);
    auto* next = owner.allocate<uint64_t>(1);
    auto* left = owner.allocate<uint64_t>(capacity);
    auto* right = owner.allocate<uint64_t>(capacity);
    expect(cugeo_geometry_cuda_cpp_query_reset(control, stream) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "query reset failed");
    expect(cugeo_geometry_cuda_cpp_query_clear(next, sizeof(uint64_t), stream) ==
                   CUGEO_GEOMETRY_CUDA_SUCCESS &&
               cugeo_geometry_cuda_cpp_query_lanes_idle(states, points.rows, stream) ==
                   CUGEO_GEOMETRY_CUDA_SUCCESS,
           "query lane initialization failed");
    observed.pending = 1;
    while (observed.pending) {
        expect(cugeo_geometry_cuda_cpp_query_pairs_lanes_step(
                   &points, &view, &domain, points.rows, CUGEO_GEOMETRY_CUDA_INTERSECTS,
                   CUGEO_GEOMETRY_CUDA_POINT_REGION, 128, states, next, left, right,
                   capacity, control, stream) == CUGEO_GEOMETRY_CUDA_SUCCESS,
               "query step failed");
        check(cudaMemcpyAsync(&observed, control, sizeof(observed),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
    }
    expect(!observed.error && observed.output_count <= capacity,
           "selected-leaf traversal overflowed");
    std::vector<uint64_t> host_left(observed.output_count),
        host_right(observed.output_count);
    if (observed.output_count) {
        check(cudaMemcpyAsync(host_left.data(), left, observed.output_count * 8,
                              cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(host_right.data(), right, observed.output_count * 8,
                              cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
    }
    std::vector<std::pair<uint64_t, uint64_t>> result;
    for (uint64_t i = 0; i < observed.output_count; ++i)
        result.emplace_back(host_left[i], host_right[i]);
    std::sort(result.begin(), result.end());
    return result;
}

void selective(cudaStream_t stream) {
    Fixture fixture(stream);
    uint64_t analyze_bytes = 0;
    expect(cugeo_geometry_cuda_cpp_selected_region_analyze_scratch(
               Fixture::rows, &analyze_bytes, stream) ==
               CUGEO_GEOMETRY_CUDA_SUCCESS,
           "analysis scratch query failed");
    sx::DeviceArena analysis;
    analysis.reserve(analyze_bytes, 64ull << 20, 0);
    auto* analyze_scratch = analysis.allocate<uint8_t>(analyze_bytes);
    cugeo_geometry_cuda_selected_region_shape shape{};
    cugeo_geometry_cuda_selected_region_telemetry analyze_stats{};
    expect(cugeo_geometry_cuda_cpp_selected_region_analyze(
               &fixture.regions, fixture.d_lineage, fixture.d_mask,
               Fixture::rows, analyze_scratch, analyze_bytes, &shape,
               &analyze_stats, stream) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "selected-region analysis failed");
    expect(shape.rows == 4 && shape.parts == 6 && shape.rings == 7 &&
               shape.vertices == 35 &&
               shape.family_mask ==
                   (CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON) &&
               shape.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
           "selected topology shape differs");
    expect(analyze_stats.selection_items == Fixture::rows &&
               analyze_stats.topology_items == 52 &&
               analyze_stats.primitive_calls == 1 &&
               analyze_stats.kernel_launches == 0 &&
               analyze_stats.scalar_reads == 1,
           "analysis telemetry does not describe linear selected work");

    uint64_t scratch_bytes = 0;
    expect(cugeo_geometry_cuda_cpp_selected_region_materialize_scratch(
               Fixture::rows, &shape, &scratch_bytes, stream) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "materialization scratch query failed");
    Compact compact(shape, scratch_bytes);
    cugeo_geometry_cuda_selected_region_telemetry compact_stats{};
    expect(cugeo_geometry_cuda_cpp_selected_region_materialize(
               &fixture.regions, fixture.d_lineage, fixture.d_mask,
               fixture.d_keys, fixture.d_key_validity, Fixture::rows, &shape,
               &compact.output, compact.scratch, scratch_bytes, &compact_stats,
               stream) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "selected-region materialization failed");
    expect(compact_stats.selection_items == Fixture::rows &&
               compact_stats.topology_items == 52 &&
               compact_stats.copied_vertices == 35 &&
               compact_stats.primitive_calls == 4,
           "materialization telemetry is not bounded by input plus selected topology");
    expect(compact_stats.selection_items + compact_stats.topology_items <
               Fixture::rows * shape.rows,
           "materialization telemetry admits a quadratic fallback");

    std::vector<uint64_t> source_rows(shape.rows), row_parts(shape.rows + 1),
        part_rings(shape.parts + 1), ring_coordinates(shape.rings + 1);
    std::vector<int64_t> keys(shape.rows);
    std::vector<uint8_t> key_validity(shape.rows);
    check(cudaMemcpyAsync(source_rows.data(), compact.output.source_rows,
                          source_rows.size() * 8, cudaMemcpyDeviceToHost,
                          stream));
    check(cudaMemcpyAsync(row_parts.data(), compact.output.regions.row_parts,
                          row_parts.size() * 8, cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(part_rings.data(), compact.output.regions.part_rings,
                          part_rings.size() * 8, cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(ring_coordinates.data(),
                          compact.output.regions.ring_coordinates,
                          ring_coordinates.size() * 8, cudaMemcpyDeviceToHost,
                          stream));
    check(cudaMemcpyAsync(keys.data(), compact.output.regions.ids,
                          keys.size() * 8, cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(key_validity.data(),
                          compact.output.regions.id_valid,
                          key_validity.size(), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    expect(source_rows == std::vector<uint64_t>({511, 7, 511, 1000}),
           "stable original source-row lineage differs");
    expect(row_parts == std::vector<uint64_t>({0, 2, 3, 5, 6}) &&
               part_rings == std::vector<uint64_t>({0, 1, 2, 3, 4, 5, 7}) &&
               ring_coordinates ==
                   std::vector<uint64_t>({0, 5, 10, 15, 20, 25, 30, 35}),
           "compacted topology offsets differ");
    expect(keys == std::vector<int64_t>({0, 10007, 10511, 11000}) &&
               key_validity == std::vector<uint8_t>({0, 1, 1, 1}),
           "selected group-key lineage differs");

    cugeo_geometry_cuda_rt_query_session* raw = nullptr;
    cugeo_geometry_cuda_rt_query_stats preparation{};
    uint64_t copied = 0;
    const cugeo_geometry_cuda_rt_options options{preparation_test::memory_cap_with_headroom(2ull << 30),
                             128, 32768};
    const bool instrumented = preparation_test::begin_budget() != nullptr;
    int previous_device = 0, previous_independent = 0;
    if (instrumented)
        expect(cugeo_geometry_cuda_cpp_runtime_binding(0, 1, &previous_device,
                                         &previous_independent) == 0,
               "sanitizer runtime binding failed");
    const auto prepare_status = cugeo_geometry_cuda::preparation::prepare_selected_device(
        &compact.output.regions, compact.output.source_rows, &options, stream,
        nullptr, &raw, &preparation, &copied);
    if (instrumented)
        expect(cugeo_geometry_cuda_cpp_runtime_binding(previous_device, previous_independent,
                                         nullptr, nullptr) == 0,
               "sanitizer runtime binding restore failed");
    if (prepare_status)
        throw std::runtime_error(
            std::string("selected-region prepare: ") + cugeo_geometry_cuda_rt_query_error() +
            " baseline=" + std::to_string(preparation.runtime_baseline) +
            " planned=" + std::to_string(preparation.planned_peak) +
            " observed=" + std::to_string(preparation.observed_peak));
    std::unique_ptr<cugeo_geometry_cuda_rt_query_session, decltype(&cugeo_geometry_cuda_rt_release_zones)> session(
        raw, cugeo_geometry_cuda_rt_release_zones);
    cugeo_geometry_cuda_prepared_view view{};
    view.struct_size = sizeof(view);
    view.abi_version = 1;
    expect(cugeo_geometry_cuda_cpp_get_prepared_view(session.get(), &view) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "selected prepared view query failed");
    expect(view.regions.rows == 4 && view.tree_leaves == 4 && view.edges &&
               view.source_rows,
           "selected-leaf index lost compact extent or lineage");

    const double host_coordinates[] = {
        70.5, 0.5, 0, 0, 5110.5, 0.5, 0, 0,
        10000.5, 0.5, 0, 0, 10002.0, 2.0, 0, 0};
    const uint8_t host_states[] = {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                   CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY};
    const uint8_t host_dimensions[] = {CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY,
                                       CUGEO_GEOMETRY_CUDA_XY};
    sx::DeviceArena point_owner;
    point_owner.reserve(sx::layout_bytes({sizeof(host_coordinates), 4, 4}),
                        64ull << 20, 0);
    cugeo_geometry_cuda_rt_query_stats upload_stats{};
    RunContext context;
    context.stream = stream;
    RunScope scope(context);
    Drain drain;
    auto* coordinates = point_owner.allocate<double>(16);
    auto* states = point_owner.allocate<uint8_t>(4);
    auto* dimensions = point_owner.allocate<uint8_t>(4);
    upload(coordinates, host_coordinates, 16, upload_stats);
    upload(states, host_states, 4, upload_stats);
    upload(dimensions, host_dimensions, 4, upload_stats);
    const cugeo_geometry_cuda_rt_points points{coordinates, states, dimensions, 4,
                           fixture.regions.identity};
    cugeo_geometry_cuda_query_control observed{};
    const auto pairs = execute_pairs(session.get(), points, stream, observed);
    expect(pairs == std::vector<std::pair<uint64_t, uint64_t>>(
                        {{0, 7}, {1, 511}, {1, 511}, {2, 1000}}),
           "selected-leaf traversal did not emit original region row IDs");
    expect(observed.candidates <= points.rows * shape.rows &&
               observed.candidates < points.rows * Fixture::rows,
           "selected-leaf traversal telemetry admits original-domain scan");
}

void reject_bad_inputs(cudaStream_t stream) {
    Fixture fixture(stream);
    uint64_t bytes = 0;
    cugeo_geometry_cuda_cpp_selected_region_analyze_scratch(Fixture::rows, &bytes, stream);
    sx::DeviceArena owner;
    owner.reserve(sx::layout_bytes({bytes, Fixture::rows * 8, Fixture::rows}),
                  64ull << 20, 0);
    auto* scratch = owner.allocate<uint8_t>(bytes);
    auto bad_lineage = fixture.lineage;
    bad_lineage[100] = fixture.regions.rows;
    auto bad_mask = fixture.mask;
    bad_mask[17] = 2;
    cugeo_geometry_cuda_rt_query_stats stats{};
    RunContext context;
    context.stream = stream;
    RunScope scope(context);
    Drain drain;
    auto* lineage = owner.allocate<uint64_t>(Fixture::rows);
    auto* mask = owner.allocate<uint8_t>(Fixture::rows);
    upload(lineage, bad_lineage.data(), Fixture::rows, stats);
    upload(mask, fixture.mask.data(), Fixture::rows, stats);
    cugeo_geometry_cuda_selected_region_shape shape{};
    cugeo_geometry_cuda_selected_region_telemetry telemetry{};
    expect(cugeo_geometry_cuda_cpp_selected_region_analyze(
               &fixture.regions, lineage, mask, Fixture::rows, scratch, bytes,
               &shape, &telemetry, stream) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               shape.error == CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_SOURCE_ROW &&
               shape.error_row == 100,
           "out-of-domain source lineage was accepted");

    upload(mask, bad_mask.data(), Fixture::rows, stats);
    expect(cugeo_geometry_cuda_cpp_selected_region_analyze(
               &fixture.regions, lineage, mask, Fixture::rows, scratch, bytes,
               &shape, &telemetry, stream) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               shape.error == CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_MASK &&
               shape.error_row == 17,
           "analysis did not report the lowest failing relation row");

    upload(lineage, fixture.lineage.data(), Fixture::rows, stats);
    expect(cugeo_geometry_cuda_cpp_selected_region_analyze(
               &fixture.regions, lineage, mask, Fixture::rows, scratch, bytes,
               &shape, &telemetry, stream) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               shape.error == CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_MASK,
           "non-boolean selection mask was accepted");

    uint64_t wide_bytes = 0;
    const auto past_int32 = uint64_t{1} << 31;
    expect(cugeo_geometry_cuda_cpp_selected_region_analyze_scratch(
               past_int32, &wide_bytes, stream) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
               wide_bytes > sizeof(cugeo_geometry_cuda_selected_region_shape),
           "analysis scratch retained the historical int32 row limit");
    const cugeo_geometry_cuda_selected_region_shape empty{};
    expect(cugeo_geometry_cuda_cpp_selected_region_materialize_scratch(
               past_int32, &empty, &wide_bytes, stream) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "materialization scratch retained the historical int32 row limit");

    upload(mask, fixture.mask.data(), Fixture::rows, stats);
    const uint64_t malformed = 510;
    upload(const_cast<uint64_t*>(fixture.regions.part_rings) + 512,
           &malformed, 1, stats);
    expect(cugeo_geometry_cuda_cpp_selected_region_analyze(
               &fixture.regions, lineage, mask, Fixture::rows, scratch, bytes,
               &shape, &telemetry, stream) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               shape.error == CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_TOPOLOGY,
           "interior selected topology corruption was accepted");
    const uint64_t restored = 512;
    upload(const_cast<uint64_t*>(fixture.regions.part_rings) + 512, &restored,
           1, stats);

    expect(cugeo_geometry_cuda_cpp_selected_region_analyze(
               &fixture.regions, lineage, mask, Fixture::rows, scratch, bytes,
               &shape, &telemetry, stream) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "valid shape analysis did not recover after rejected inputs");
    uint64_t materialize_bytes = 0;
    expect(cugeo_geometry_cuda_cpp_selected_region_materialize_scratch(
               Fixture::rows, &shape, &materialize_bytes, stream) ==
               CUGEO_GEOMETRY_CUDA_SUCCESS,
           "negative materialization scratch query failed");
    Compact compact(shape, materialize_bytes);
    cugeo_geometry_cuda_selected_region_telemetry materialize_stats{};

    auto changed_mask = fixture.mask;
    changed_mask[8] = 1;
    upload(mask, changed_mask.data(), Fixture::rows, stats);
    expect(cugeo_geometry_cuda_cpp_selected_region_materialize(
               &fixture.regions, lineage, mask, fixture.d_keys,
               fixture.d_key_validity, Fixture::rows, &shape, &compact.output,
               compact.scratch, materialize_bytes, &materialize_stats,
               stream) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "stale shape packet accepted a changed selection mask");

    changed_mask = fixture.mask;
    changed_mask[7] = 2;
    upload(mask, changed_mask.data(), Fixture::rows, stats);
    expect(cugeo_geometry_cuda_cpp_selected_region_materialize(
               &fixture.regions, lineage, mask, fixture.d_keys,
               fixture.d_key_validity, Fixture::rows, &shape, &compact.output,
               compact.scratch, materialize_bytes, &materialize_stats,
               stream) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "non-boolean mask with unchanged selected count was accepted");

    upload(mask, fixture.mask.data(), Fixture::rows, stats);
    const uint8_t invalid_validity = 2;
    upload(const_cast<uint8_t*>(fixture.d_key_validity) + 7,
           &invalid_validity, 1, stats);
    expect(cugeo_geometry_cuda_cpp_selected_region_materialize(
               &fixture.regions, lineage, mask, fixture.d_keys,
               fixture.d_key_validity, Fixture::rows, &shape, &compact.output,
               compact.scratch, materialize_bytes, &materialize_stats,
               stream) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "invalid selected group validity reached dependent gathers");

    const uint8_t valid_validity = 0;
    upload(const_cast<uint8_t*>(fixture.d_key_validity) + 7,
           &valid_validity, 1, stats);
    const uint64_t shifted_parts[] = {fixture.regions.parts + 10,
                                      fixture.regions.parts + 12};
    upload(const_cast<uint64_t*>(fixture.regions.row_parts) + 511,
           shifted_parts, 2, stats);
    expect(cugeo_geometry_cuda_cpp_selected_region_materialize(
               &fixture.regions, lineage, mask, fixture.d_keys,
               fixture.d_key_validity, Fixture::rows, &shape, &compact.output,
               compact.scratch, materialize_bytes, &materialize_stats,
               stream) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "same-length out-of-domain source topology reached dependent gathers");
    const uint64_t restored_parts[] = {511, 513};
    upload(const_cast<uint64_t*>(fixture.regions.row_parts) + 511,
           restored_parts, 2, stats);
}


// The unique p with offsets[p] <= value < offsets[p + 1]: the owner of a ring
// or vertex, which an empty span (a ringless part) never is.
uint64_t owner(const std::vector<uint64_t>& offsets, uint64_t value) {
    for (uint64_t p = 0; p + 1 < offsets.size(); ++p)
        if (offsets[p] <= value && value < offsets[p + 1]) return p;
    throw std::runtime_error("an offset owns no value " + std::to_string(value));
}

template <class T>
std::vector<T> download_span(const T* device, uint64_t count, cudaStream_t stream) {
    std::vector<T> out(count);
    if (count)
        check(cudaMemcpyAsync(out.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost,
                              stream));
    check(cudaStreamSynchronize(stream));
    return out;
}

void ringless_members(cudaStream_t stream) {
    const std::string directory = std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/validity";
    const auto shapes = validity::shapes(directory + "/shapes.tsv");
    const auto grid = validity::points(directory, "grid");
    std::map<int, std::string> location;
    for (const auto& row : validity::table(directory + "/grid.tsv")) location[std::stoi(row[0])] = row[1];

    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    std::vector<uint8_t> states, families, dimensions;
    for (const auto& shape : shapes) {
        for (const auto& part : shape.parts) {
            for (const auto& ring : part) {
                for (const auto& [x, y] : ring) coordinates.insert(coordinates.end(), {x, y, 0, 0});
                ring_coordinates.push_back(coordinates.size() / 4);
            }
            part_rings.push_back(ring_coordinates.size() - 1);
        }
        row_parts.push_back(part_rings.size() - 1);
        states.push_back(shape.empty() ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY);
        families.push_back(shape.family());
        dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    }
    const uint64_t sources = shapes.size();
    std::vector<uint64_t> lineage;
    for (uint64_t row = sources; row-- > 0;) lineage.push_back(row);
    std::map<int, uint64_t> row_of;
    for (uint64_t row = 0; row < sources; ++row) row_of[shapes[row].id] = row;
    lineage.push_back(row_of.at(26));
    const uint64_t rows = lineage.size();
    std::vector<uint8_t> mask(rows, 0);
    std::vector<int64_t> keys(rows);
    std::vector<uint8_t> key_validity(rows, 1);
    for (uint64_t row = 0; row < rows; ++row) {
        keys[row] = int64_t(lineage[row]);
        for (const int id : {1, 9, 25, 26, 27, 28})
            mask[row] |= lineage[row] == row_of.at(id);
    }
    mask.back() = 1;

    // The host gather: the selected relation rows in order, every part of
    // each (ringless ones included), with each part's, ring's and vertex's
    // source.
    std::vector<uint64_t> want_sources, want_row_parts{0}, want_part_rings{0},
        want_ring_coordinates{0}, part_source, ring_source, vertex_source;
    std::vector<uint8_t> want_states, want_families;
    std::vector<double> want_coordinates;
    for (uint64_t row = 0; row < rows; ++row) {
        if (!mask[row]) continue;
        const auto source = lineage[row];
        want_sources.push_back(source);
        want_states.push_back(states[source]);
        want_families.push_back(families[source]);
        for (auto part = row_parts[source]; part < row_parts[source + 1]; ++part) {
            part_source.push_back(part);
            for (auto ring = part_rings[part]; ring < part_rings[part + 1]; ++ring) {
                ring_source.push_back(ring);
                for (auto v = ring_coordinates[ring]; v < ring_coordinates[ring + 1]; ++v) {
                    vertex_source.push_back(v);
                    want_coordinates.insert(want_coordinates.end(),
                                            {coordinates[4 * v], coordinates[4 * v + 1], 0, 0});
                }
                want_ring_coordinates.push_back(vertex_source.size());
            }
            want_part_rings.push_back(ring_source.size());
        }
        want_row_parts.push_back(part_source.size());
    }

    ZonesView regions{};
    regions.rows = sources;
    regions.parts = row_parts.back();
    regions.rings = ring_coordinates.size() - 1;
    regions.vertices = ring_coordinates.back();
    regions.identity = {0x53, 0x64, 0x53, 0x64, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 4326};
    regions.coordinate_stride = 4;
    sx::DeviceArena owner_arena;
    owner_arena.reserve(
        sx::layout_bytes({coordinates.size() * 8, row_parts.size() * 8, part_rings.size() * 8,
                          ring_coordinates.size() * 8, sources, sources, sources, rows * 8, rows,
                          rows * 8, rows}),
        128ull << 20, 0);
    const uint64_t* d_lineage = nullptr;
    const uint8_t* d_mask = nullptr;
    const int64_t* d_keys = nullptr;
    const uint8_t* d_key_validity = nullptr;
    {
        cugeo_geometry_cuda_rt_query_stats stats{};
        RunContext context;
        context.stream = stream;
        RunScope scope(context);
        Drain drain;
#define UPLOAD(target, type, values)                                          \
    do {                                                                      \
        auto* pointer = owner_arena.allocate<type>((values).size());          \
        upload(pointer, (values).data(), (values).size(), stats);             \
        target = pointer;                                                     \
    } while (0)
        UPLOAD(regions.coordinates, double, coordinates);
        UPLOAD(regions.row_parts, uint64_t, row_parts);
        UPLOAD(regions.part_rings, uint64_t, part_rings);
        UPLOAD(regions.ring_coordinates, uint64_t, ring_coordinates);
        UPLOAD(regions.states, uint8_t, states);
        UPLOAD(regions.families, uint8_t, families);
        UPLOAD(regions.dimensions, uint8_t, dimensions);
        UPLOAD(d_lineage, uint64_t, lineage);
        UPLOAD(d_mask, uint8_t, mask);
        UPLOAD(d_keys, int64_t, keys);
        UPLOAD(d_key_validity, uint8_t, key_validity);
#undef UPLOAD
    }

    uint64_t analyze_bytes = 0;
    expect(cugeo_geometry_cuda_cpp_selected_region_analyze_scratch(rows, &analyze_bytes, stream) ==
               CUGEO_GEOMETRY_CUDA_SUCCESS,
           "ringless analysis scratch query failed");
    sx::DeviceArena analysis;
    analysis.reserve(analyze_bytes, 64ull << 20, 0);
    auto* analyze_scratch = analysis.allocate<uint8_t>(analyze_bytes);
    cugeo_geometry_cuda_selected_region_shape shape{};
    cugeo_geometry_cuda_selected_region_telemetry stats{};
    expect(cugeo_geometry_cuda_cpp_selected_region_analyze(&regions, d_lineage, d_mask, rows,
                                             analyze_scratch, analyze_bytes, &shape, &stats,
                                             stream) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "ringless selected-region analysis failed");
    expect(shape.rows == want_sources.size() && shape.parts == part_source.size() &&
               shape.rings == ring_source.size() && shape.vertices == vertex_source.size() &&
               shape.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON),
           "ringless selected shape differs from the host gather");
    uint64_t scratch_bytes = 0;
    expect(cugeo_geometry_cuda_cpp_selected_region_materialize_scratch(rows, &shape, &scratch_bytes, stream) ==
               CUGEO_GEOMETRY_CUDA_SUCCESS,
           "ringless materialization scratch query failed");
    Compact compact(shape, scratch_bytes);
    expect(cugeo_geometry_cuda_cpp_selected_region_materialize(&regions, d_lineage, d_mask, d_keys,
                                                 d_key_validity, rows, &shape, &compact.output,
                                                 compact.scratch, scratch_bytes, &stats,
                                                 stream) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "ringless selected-region materialization failed");

    cugeo_geometry_cuda_rt_query_session* raw = nullptr;
    cugeo_geometry_cuda_rt_query_stats preparation{};
    uint64_t copied = 0;
    const cugeo_geometry_cuda_rt_options options{preparation_test::memory_cap_with_headroom(2ull << 30), 128, 32768};
    const bool instrumented = preparation_test::begin_budget() != nullptr;
    int previous_device = 0, previous_independent = 0;
    if (instrumented)
        expect(cugeo_geometry_cuda_cpp_runtime_binding(0, 1, &previous_device, &previous_independent) == 0,
               "sanitizer runtime binding failed");
    const auto prepare_status = cugeo_geometry_cuda::preparation::prepare_selected_device(
        &compact.output.regions, compact.output.source_rows, &options, stream, nullptr, &raw,
        &preparation, &copied);
    if (instrumented)
        expect(cugeo_geometry_cuda_cpp_runtime_binding(previous_device, previous_independent, nullptr,
                                         nullptr) == 0,
               "sanitizer runtime binding restore failed");
    if (prepare_status)
        throw std::runtime_error(std::string("ringless selected-region prepare: ") +
                                 cugeo_geometry_cuda_rt_query_error());
    std::unique_ptr<cugeo_geometry_cuda_rt_query_session, decltype(&cugeo_geometry_cuda_rt_release_zones)> session(raw,
                                                                           cugeo_geometry_cuda_rt_release_zones);
    cugeo_geometry_cuda_prepared_view view{};
    view.struct_size = sizeof(view);
    view.abi_version = 1;
    expect(cugeo_geometry_cuda_cpp_get_prepared_view(session.get(), &view) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "ringless prepared view query failed");

    // The materialized selection and the selected index's own view.
    for (const auto* got : {&compact.output.regions, &view.regions}) {
        expect(got->rows == want_sources.size() && got->parts == part_source.size() &&
                   got->rings == ring_source.size() && got->vertices == vertex_source.size(),
               "ringless selected extents differ from the host gather");
        const auto got_row_parts = download_span(got->row_parts, got->rows + 1, stream);
        const auto got_part_rings = download_span(got->part_rings, got->parts + 1, stream);
        const auto got_ring_coordinates =
            download_span(got->ring_coordinates, got->rings + 1, stream);
        const auto got_states = download_span(got->states, got->rows, stream);
        const auto got_families = download_span(got->families, got->rows, stream);
        const auto stride = got->coordinate_stride;
        const auto got_coordinates =
            download_span(got->coordinates, stride * got->vertices, stream);
        std::vector<double> want_xy, got_plane;
        for (uint64_t v = 0; v < vertex_source.size(); ++v) {
            want_xy.insert(want_xy.end(), {want_coordinates[4 * v], want_coordinates[4 * v + 1]});
            got_plane.insert(got_plane.end(),
                             {got_coordinates[stride * v], got_coordinates[stride * v + 1]});
        }
        expect(got_row_parts == want_row_parts && got_part_rings == want_part_rings &&
                   got_ring_coordinates == want_ring_coordinates,
               "ringless selected spans differ from the host gather");
        expect(got_states == want_states && got_families == want_families,
               "ringless selected row states or families differ from the sources'");
        expect(got_plane == want_xy, "ringless selected coordinates differ from the sources'");
        for (uint64_t ring = 0; ring < ring_source.size(); ++ring)
            expect(part_source[owner(got_part_rings, ring)] ==
                       owner(part_rings, ring_source[ring]),
                   "a selected ring's part is not its source ring's part");
        for (uint64_t v = 0; v < vertex_source.size(); ++v)
            expect(ring_source[owner(got_ring_coordinates, v)] ==
                       owner(ring_coordinates, vertex_source[v]),
                   "a selected vertex's ring is not its source vertex's ring");
    }
    expect(download_span(compact.output.source_rows, want_sources.size(), stream) ==
               want_sources,
           "ringless selected source rows differ");

    std::vector<double> host_points;
    for (const auto& [x, y] : grid) host_points.insert(host_points.end(), {x, y, 0, 0});
    const std::vector<uint8_t> point_states(grid.size(), CUGEO_GEOMETRY_CUDA_NONEMPTY),
        point_dimensions(grid.size(), CUGEO_GEOMETRY_CUDA_XY);
    sx::DeviceArena point_owner;
    point_owner.reserve(
        sx::layout_bytes({host_points.size() * 8, grid.size(), grid.size()}), 64ull << 20, 0);
    cugeo_geometry_cuda_rt_query_stats upload_stats{};
    RunContext context;
    context.stream = stream;
    RunScope scope(context);
    Drain drain;
    auto* point_coordinates = point_owner.allocate<double>(host_points.size());
    auto* d_states = point_owner.allocate<uint8_t>(grid.size());
    auto* d_dimensions = point_owner.allocate<uint8_t>(grid.size());
    upload(point_coordinates, host_points.data(), host_points.size(), upload_stats);
    upload(d_states, point_states.data(), grid.size(), upload_stats);
    upload(d_dimensions, point_dimensions.data(), grid.size(), upload_stats);
    const cugeo_geometry_cuda_rt_points points{point_coordinates, d_states, d_dimensions, grid.size(),
                           regions.identity};
    cugeo_geometry_cuda_query_control observed{};
    const auto pairs = execute_pairs(session.get(), points, stream, observed);
    std::vector<std::pair<uint64_t, uint64_t>> want;
    for (uint64_t g = 0; g < grid.size(); ++g)
        for (const auto source : want_sources)
            if (location.at(shapes[source].id)[g] != 'E') want.emplace_back(g, source);
    std::sort(want.begin(), want.end());
    expect(!want.empty() && pairs == want,
           "selected-index Point Intersects differs from PostGIS on rows with EMPTY members");
}

}  // namespace proof

int main() {
    try {
        check(cudaSetDevice(0));
        check(cudaFree(nullptr));
        proof::expect(cugeo_geometry_cuda_cpp_selected_region_ready() == CUGEO_GEOMETRY_CUDA_SUCCESS,
                      "selected-region kernels are not ready");
        proof::expect(cugeo_geometry_cuda_cpp_query_ready() == CUGEO_GEOMETRY_CUDA_SUCCESS,
                      "selected-leaf query kernels are not ready");
        proof::Stream stream;
        proof::selective(stream.value);
        proof::reject_bad_inputs(stream.value);
        proof::ringless_members(stream.value);
        std::cout << "{\"passed\":true,\"qualification\":false,"
                     "\"source_rows\":2048,\"selected_rows\":4,"
                     "\"selected_vertices\":35,\"assertions\":"
                  << proof::checks << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

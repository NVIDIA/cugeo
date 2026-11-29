// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Row-ordinal group keys (cugeo_geometry_cuda_group_keys form CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS)
// through cugeo_geometry_cuda_index_prepare and cugeo_geometry_cuda_index_prepare_selected.
//
// Owns: the keys the index groups by (row i key i, every row valid), its key
// version (the geometry's identity), and the refusal of each invalid
// row-ordinal request as CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR with no index published and no
// context bytes kept. Grouped counts are graded against a brute-force count of
// the points strictly inside each rectangle; no point lies on a boundary.
// Does not own: the VALUES form (the other index and consumer tests).
#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include "case_selection.hpp"

#include <cuda.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace cugeo::geometry::cuda;

namespace {

void expect(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void driver(CUresult status, const char* what) {
    expect(status == CUDA_SUCCESS, std::string{"CUDA driver call failed: "} + what);
}

// Row r: NULL when r % 7 == 5, EMPTY when r % 7 == 6, else the rectangle
// [3c, 3c + 2] x [3d, 3d + 2] with (c, d) = (r % 256, r / 256), holding
// r % 3 points (at x + 0.5, x + 1.0, x + 1.5, y + 1). The last row is a
// rectangle holding two points at every size, so the last generated key is
// graded. Two more points lie outside every rectangle, one NULL and one
// EMPTY.
struct Scene {
    uint64_t rows = 0;
    std::vector<double> coordinates, point_coordinates;
    std::vector<uint8_t> states, dimensions, families, point_states, point_dimensions;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    std::map<int64_t, int64_t> expected;  // row -> points strictly inside it

    bool last(uint64_t row) const { return row + 1 == rows; }
    bool present(uint64_t row) const { return last(row) || (row % 7 != 5 && row % 7 != 6); }
    uint64_t held(uint64_t row) const { return last(row) ? 2 : row % 3; }

    explicit Scene(uint64_t row_count) : rows(row_count) {
        auto point = [&](double x, double y, uint8_t state) {
            point_coordinates.insert(point_coordinates.end(), {x, y, 0.0, 0.0});
            point_states.push_back(state);
            point_dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
        };
        for (uint64_t row = 0; row < rows; ++row) {
            families.push_back(3);
            dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
            if (!present(row)) {
                states.push_back(row % 7 == 5 ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_EMPTY);
                row_parts.push_back(part_rings.size() - 1);
                continue;
            }
            states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
            const double x = 3.0 * double(row % 256), y = 3.0 * double(row / 256);
            for (auto [px, py] : {std::pair{x, y}, {x + 2, y}, {x + 2, y + 2}, {x, y + 2}, {x, y}})
                coordinates.insert(coordinates.end(), {px, py, 0.0, 0.0});
            ring_coordinates.push_back(coordinates.size() / 4);
            part_rings.push_back(ring_coordinates.size() - 1);
            row_parts.push_back(part_rings.size() - 1);
            for (uint64_t at = 0; at < held(row); ++at) point(x + 0.5 + 0.5 * double(at), y + 1, CUGEO_GEOMETRY_CUDA_NONEMPTY);
            if (held(row)) expected[int64_t(row)] = int64_t(held(row));
        }
        point(-10, -10, CUGEO_GEOMETRY_CUDA_NONEMPTY);
        point(2.5, 1, CUGEO_GEOMETRY_CUDA_NONEMPTY);
        point(0, 0, CUGEO_GEOMETRY_CUDA_NULL);
        point(0, 0, CUGEO_GEOMETRY_CUDA_EMPTY);
    }

    cugeo_geometry_cuda_geometry_desc regions(uint64_t identity) const {
        auto out = descriptor<cugeo_geometry_cuda_geometry_desc>();
        out.kind = CUGEO_GEOMETRY_CUDA_REGION;
        out.rows = rows;
        out.parts = part_rings.size() - 1;
        out.rings = ring_coordinates.size() - 1;
        out.vertices = coordinates.size() / 4;
        out.coordinate_stride_bytes = 32;
        out.coordinates = coordinates.data();
        out.coordinates_bytes = coordinates.size() * sizeof(double);
        out.states = states.data();
        out.states_bytes = states.size();
        out.dimensions = dimensions.data();
        out.dimensions_bytes = dimensions.size();
        out.families = families.data();
        out.families_bytes = families.size();
        out.row_parts = row_parts.data();
        out.row_parts_bytes = row_parts.size() * sizeof(uint64_t);
        out.part_rings = part_rings.data();
        out.part_rings_bytes = part_rings.size() * sizeof(uint64_t);
        out.ring_coordinates = ring_coordinates.data();
        out.ring_coordinates_bytes = ring_coordinates.size() * sizeof(uint64_t);
        out.identity = {identity, identity + 1, identity, identity + 1, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 0};
        return out;
    }

    cugeo_geometry_cuda_geometry_desc points() const {
        auto out = descriptor<cugeo_geometry_cuda_geometry_desc>();
        out.kind = CUGEO_GEOMETRY_CUDA_POINT;
        out.rows = out.vertices = point_states.size();
        out.coordinate_stride_bytes = 32;
        out.coordinates = point_coordinates.data();
        out.coordinates_bytes = point_coordinates.size() * sizeof(double);
        out.states = point_states.data();
        out.states_bytes = point_states.size();
        out.dimensions = point_dimensions.data();
        out.dimensions_bytes = point_dimensions.size();
        out.identity = {0x91, 0x92, 0x91, 0x92, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 0};
        return out;
    }
};

cugeo_geometry_cuda_context_options context_options(uint64_t rows) {
    auto options = cugeo::geometry::cuda::test_support::options();
    options.output_rows = std::max<uint64_t>(rows, 1024);
    options.host_output_bytes = 64ull << 20;
    options.point_tile = 128;
    options.work_per_launch = 4096;
    return options;
}

cugeo_geometry_cuda_group_keys row_ordinals(uint64_t rows) {
    auto keys = descriptor<cugeo_geometry_cuda_group_keys>();
    keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
    keys.rows = rows;
    return keys;
}

cugeo_geometry_cuda_geometry_identity identity_of(const context& c, const geometry& g) {
    return info(c, g).identity;
}

// The full-extent selection mask of `rows` (cugeo_geometry_cuda_region_selection_create_device).
result select(const context& c, const geometry& regions, const std::vector<uint64_t>& rows) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    CUcontext native{}, previous{};
    int32_t ordinal = -1;
    check(cugeo_geometry_cuda_context_cuda_identity(c.get(), &native, &ordinal, &diagnostic), diagnostic);
    driver(cuCtxGetCurrent(&previous), "current context");
    driver(cuCtxSetCurrent(native), "bind context");
    CUstream producer{};
    driver(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING), "producer stream");
    CUdeviceptr device_rows{};
    driver(cuMemAlloc(&device_rows, rows.size() * sizeof(uint64_t)), "row allocation");
    driver(cuMemcpyHtoD(device_rows, rows.data(), rows.size() * sizeof(uint64_t)), "row upload");
    auto selection = descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
    selection.count = rows.size();
    selection.rows = reinterpret_cast<const uint64_t*>(device_rows);
    selection.rows_bytes = rows.size() * sizeof(uint64_t);
    selection.cuda_context = native;
    selection.producer_stream = producer;
    selection.device_ordinal = ordinal;
    cugeo_geometry_cuda_result* mask{};
    const auto status =
        cugeo_geometry_cuda_region_selection_create_device(c.get(), regions.get(), &selection, &mask, nullptr, &diagnostic);
    driver(cuMemFree(device_rows), "row free");
    driver(cuStreamDestroy(producer), "producer stream destroy");
    driver(cuCtxSetCurrent(previous), "restore context");
    check(status, diagnostic);
    return result(mask);
}

// Grouped counts of the points each indexed region contains, keyed by the
// index's keys, checked against the geometry's identity as key version.
std::map<int64_t, int64_t> counts(const context& c, const geometry& points, const index& regions,
                                  const cugeo_geometry_cuda_geometry_identity& version) {
    const auto meta = info(regions);
    auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_CONTAINS;
    request.operand_order = CUGEO_GEOMETRY_CUDA_REGION_POINT;
    request.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    request.left_count = meta.rows;
    request.expected_region_identity = meta.region_identity;
    request.expected_key_version_hi = version.hi;
    request.expected_key_version_lo = version.lo;
    auto result = execute_prepared(c, points, regions, request);
    const auto length = info(result).length;
    std::vector<int64_t> keys(length), values(length);
    std::vector<uint8_t> valid(length);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_result_copy_counts_host(result.get(), keys.data(), valid.data(), values.data(),
                                        length, &diagnostic),
          diagnostic);
    std::map<int64_t, int64_t> out;
    for (uint64_t at = 0; at < length; ++at) {
        expect(valid[at] == 1, "row-ordinal group key is NULL");
        expect(out.emplace(keys[at], values[at]).second, "row-ordinal group key repeats");
    }
    return out;
}

void expect_key_version(const cugeo_geometry_cuda_index_info& meta, const cugeo_geometry_cuda_geometry_identity& identity) {
    expect(meta.key_version_hi == identity.hi && meta.key_version_lo == identity.lo,
           "row-ordinal key version is not the geometry's identity");
}

void whole_geometry(uint64_t rows) {
    const Scene scene(rows);
    auto c = create_context(context_options(rows));
    auto regions = upload(c, scene.regions(0x51));
    auto points = upload(c, scene.points());
    auto prepared = prepare(c, regions, row_ordinals(rows));
    const auto identity = identity_of(c, regions);
    expect_key_version(info(prepared), identity);
    expect(counts(c, points, prepared, identity) == scene.expected,
           "row-ordinal grouped counts differ from the brute-force counts");
}

// Original-row ordinals survive compaction: a selected row keeps its row of
// the full geometry as its key. The last row is selected.
void selected_rows() {
    constexpr uint64_t rows = 40;
    const Scene scene(rows);
    auto c = create_context(context_options(rows));
    auto regions = upload(c, scene.regions(0x61));
    auto points = upload(c, scene.points());
    const std::vector<uint64_t> chosen{38, 1, 4, 5, 39, 17, 22, 23, 29};
    std::map<int64_t, int64_t> expected;
    for (auto row : chosen)
        if (auto at = scene.expected.find(int64_t(row)); at != scene.expected.end()) expected.insert(*at);

    auto mask = select(c, regions, chosen);
    auto keys = row_ordinals(rows);
    cugeo_geometry_cuda_index* raw{};
    auto telemetry = descriptor<cugeo_geometry_cuda_selected_index_telemetry>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_index_prepare_selected(c.get(), regions.get(), mask.get(), &keys, &raw, &telemetry, nullptr,
                                       &diagnostic),
          diagnostic);
    index prepared(raw);
    const auto identity = identity_of(c, regions);
    expect_key_version(info(prepared), identity);
    expect(counts(c, points, prepared, identity) == expected,
           "selected row-ordinal grouped counts differ from the brute-force counts");
}

void empty_geometry() {
    const Scene scene(0);
    auto c = create_context(context_options(0));
    auto regions = upload(c, scene.regions(0x71));
    auto prepared = prepare(c, regions, row_ordinals(0));
    const auto meta = info(prepared);
    expect(meta.rows == 0, "empty row-ordinal index has rows");
    expect_key_version(meta, identity_of(c, regions));
}

// An index over one geometry serves no request that expects another
// geometry's identity as its key version, even over identical rows: the
// stale-version refusal of every prepared consumer. The same request is
// served by an index over the expected geometry.
void other_geometry_version() {
    constexpr uint64_t rows = 12;
    const Scene scene(rows);
    auto c = create_context(context_options(rows));
    auto first = upload(c, scene.regions(0x81));
    auto second = upload(c, scene.regions(0x83));
    auto points = upload(c, scene.points());
    const auto expected = identity_of(c, first);
    auto served = prepare(c, first, row_ordinals(rows));
    expect(counts(c, points, served, expected) == scene.expected,
           "row-ordinal grouped counts over the expected geometry differ from the brute-force "
           "counts");
    auto prepared = prepare(c, second, row_ordinals(rows));
    const auto meta = info(prepared);
    auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_CONTAINS;
    request.operand_order = CUGEO_GEOMETRY_CUDA_REGION_POINT;
    request.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    request.left_count = meta.rows;
    request.expected_region_identity = meta.region_identity;
    request.expected_key_version_hi = expected.hi;
    request.expected_key_version_lo = expected.lo;
    cugeo_geometry_cuda_result* out{};
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto status = cugeo_geometry_cuda_execute_prepared(c.get(), points.get(), prepared.get(), &request, &out,
                                               nullptr, &diagnostic);
    expect(status == CUGEO_GEOMETRY_CUDA_STALE_RESOURCE && out == nullptr,
           "a request expecting another geometry's key version was served: status " +
               std::to_string(status));
}

enum class Entry { whole, selected };

// One invalid row-ordinal descriptor through `entry`: refused as invalid
// input, no index published, the context's owned bytes unchanged.
template <class Mutate>
void refused(Entry entry, Mutate mutate, const char* what) {
    constexpr uint64_t rows = 9;
    const Scene scene(rows);
    auto c = create_context(context_options(rows));
    auto regions = upload(c, scene.regions(0x41));
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    std::vector<uint64_t> every(rows);
    for (uint64_t row = 0; row < rows; ++row) every[row] = row;
    result mask;
    if (entry == Entry::selected) mask = select(c, regions, every);
    const auto before = cugeo::geometry::cuda::test_support::memory(c);
    std::vector<int64_t> values(rows);
    std::vector<uint8_t> validity(rows, 1);
    auto keys = row_ordinals(rows);
    mutate(keys, values, validity);
    cugeo_geometry_cuda_index* out = reinterpret_cast<cugeo_geometry_cuda_index*>(1);
    auto telemetry = descriptor<cugeo_geometry_cuda_selected_index_telemetry>();
    const auto status =
        entry == Entry::whole
            ? cugeo_geometry_cuda_index_prepare(c.get(), regions.get(), &keys, &out, nullptr, &diagnostic)
            : cugeo_geometry_cuda_index_prepare_selected(c.get(), regions.get(), mask.get(), &keys, &out, &telemetry,
                                           nullptr, &diagnostic);
    const std::string where = std::string{what} + (entry == Entry::whole ? " (prepare)" : " (prepare selected)");
    expect(status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, where + ": status " + std::to_string(status));
    expect(out == nullptr, where + ": an index was published");
    expect(cugeo::geometry::cuda::test_support::memory(c).owned_device_bytes == before.owned_device_bytes,
           where + ": the refusal kept context bytes");
}

using Values = std::vector<int64_t>;
using Validity = std::vector<uint8_t>;

void refused_both(void (*mutate)(cugeo_geometry_cuda_group_keys&, Values&, Validity&), const char* what) {
    refused(Entry::whole, mutate, what);
    refused(Entry::selected, mutate, what);
}

void refuses_values() {
    refused_both([](cugeo_geometry_cuda_group_keys& k, Values& v, Validity&) { k.values = v.data(); }, "values");
}
void refuses_validity() {
    refused_both([](cugeo_geometry_cuda_group_keys& k, Values&, Validity& m) { k.validity = m.data(); }, "validity");
}
void refuses_row_count() {
    refused_both([](cugeo_geometry_cuda_group_keys& k, Values&, Validity&) { k.rows += 1; }, "more rows");
    refused_both([](cugeo_geometry_cuda_group_keys& k, Values&, Validity&) { k.rows -= 1; }, "fewer rows");
}
void refuses_version() {
    refused_both([](cugeo_geometry_cuda_group_keys& k, Values&, Validity&) { k.version_hi = 1; }, "version_hi");
    refused_both([](cugeo_geometry_cuda_group_keys& k, Values&, Validity&) { k.version_lo = 1; }, "version_lo");
}
void refuses_form() {
    refused_both([](cugeo_geometry_cuda_group_keys& k, Values&, Validity&) { k.form = 2; }, "unknown form");
    refused_both(
        [](cugeo_geometry_cuda_group_keys& k, Values& v, Validity& m) {
            k.form = 2;
            k.values = v.data();
            k.validity = m.data();
        },
        "unknown form with key spans");
    refused_both([](cugeo_geometry_cuda_group_keys& k, Values&, Validity&) { k.reserved0 = 1; }, "reserved0");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        static const cugeo::geometry::cuda::test::Case cases[] = {
            {"whole_geometry", [] { whole_geometry(40); }},
            // At least cugeo_geometry_cuda_group_dictionary::minimum_rows rows: the
            // preparation samples the keys for a dictionary proposal.
            {"whole_geometry_large", [] { whole_geometry(70000); }},
            {"selected_rows", selected_rows},
            {"empty_geometry", empty_geometry},
            {"other_geometry_version", other_geometry_version},
            {"refuses_values", refuses_values},
            {"refuses_validity", refuses_validity},
            {"refuses_row_count", refuses_row_count},
            {"refuses_version", refuses_version},
            {"refuses_form", refuses_form},
        };
        cugeo::geometry::cuda::test::run_selected_cases(argc, argv, cases);
    } catch (const std::exception& error) {
        std::cerr << "row_ordinal_keys: " << error.what() << "\n";
        return 1;
    }
    return 0;
}

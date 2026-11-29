// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "tests/sdk/overlay_fixture.hpp"
#include <cstring>
#include <iostream>

namespace {
using namespace overlay_fixture;
struct CapturedRow { const char *left, *right, *line; };
#include "../../../../tests/fixtures/make-line/rows.inc"

std::vector<uint8_t> bytes(const char* hex) {
    std::vector<uint8_t> out;
    if (hex) for (size_t i = 0; hex[i]; i += 2)
        out.push_back(uint8_t(std::stoul(std::string(hex + i, 2), nullptr, 16)));
    return out;
}
Handle decode(Fixture& f, bool right) {
    std::vector<uint8_t> payload, validity((std::size(captured_rows) + 7) / 8);
    std::vector<int32_t> offsets{0};
    for (size_t i = 0; i < std::size(captured_rows); ++i) {
        auto row = bytes(right ? captured_rows[i].right : captured_rows[i].left);
        if (!row.empty()) validity[i / 8] |= uint8_t(1u << (i % 8));
        payload.insert(payload.end(), row.begin(), row.end());
        offsets.push_back(int32_t(payload.size()));
    }
    auto request = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
    request.kind = CUGEO_GEOMETRY_CUDA_ANY; request.rows = std::size(captured_rows);
    request.payload = payload.data(); request.payload_bytes = payload.size();
    request.offsets = offsets.data(); request.offsets_bytes = offsets.size() * 4;
    request.validity = validity.data(); request.validity_bytes = validity.size();
    request.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    request.identity = identity(10, 0); request.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    request.identity.assurance_hi = request.identity.assurance_lo = 0;
    Handle result;
    check(cugeo_geometry_cuda_geometry_decode_wkb_host(f.context, &request, &result.value, nullptr, &f.diagnostic), f.diagnostic);
    return result;
}
void run(bool stride) {
    Fixture f;
    Handle output;
    const auto n = std::size(captured_rows);
    std::vector<std::vector<uint8_t>> expected;
    for (auto const& row : captured_rows) expected.push_back(bytes(row.line));
    for (bool mapped : {false, true}) {
        auto left = decode(f, false), right = decode(f, true);
        std::vector<uint64_t> rows;
        if (mapped) for (size_t i = 0; i < (stride ? (size_t{1} << 20) + 3 : n * 3); ++i) rows.push_back(n - 1 - i % n);
        DeviceArray<uint64_t> map(rows, f.stream);
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_make_line_desc>();
        request.count = mapped ? rows.size() : n;
        request.left_rows = request.right_rows = mapped ? map.data : nullptr;
        request.left_rows_bytes = request.right_rows_bytes = mapped ? rows.size() * 8 : 0;
        request.identity = identity(20, 0); request.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
        request.identity.assurance_hi = request.identity.assurance_lo = 0;
        request.cuda_context = f.native; request.device_ordinal = f.ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(f.stream);
        Handle line;
        check(cugeo_geometry_cuda_geometry_make_line_device(f.context, left.value, right.value, &request,
            &line.value, nullptr, &f.diagnostic), f.diagnostic);
        // The constructed rows remain readable independently of both inputs.
        cugeo_geometry_cuda_geometry_release(left.value); left.value = nullptr;
        cugeo_geometry_cuda_geometry_release(right.value); right.value = nullptr;
        auto actual = f.wkb(line.value, request.count);
        auto states = f.states(line.value);
        expect(actual.rows.size() == request.count, "MakeLine output occurrences");
        for (size_t i = 0; i < request.count; ++i) {
            const auto& wanted = captured_rows[mapped ? rows[i] : i];
            expect(actual.rows[i] == expected[mapped ? rows[i] : i], "MakeLine stored PostGIS WKB row " + std::to_string(i));
            expect((states[i] == CUGEO_GEOMETRY_CUDA_NULL) == (wanted.line == nullptr), "MakeLine NULL state");
        }
    }
    auto left = decode(f, false), right = decode(f, true);
    std::vector<uint64_t> indices{uint64_t(n)};
    DeviceArray<uint64_t> map(indices, f.stream);
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_make_line_desc>();
    request.count = 1; request.left_rows = map.data; request.left_rows_bytes = 8;
    request.identity = identity(20, 0); request.cuda_context = f.native;
    request.device_ordinal = f.ordinal; request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    expect(cugeo_geometry_cuda_geometry_make_line_device(f.context, left.value, right.value, &request,
        &output.value, nullptr, &f.diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !output.value,
        "MakeLine refuses out-of-range maps without publishing output");
    request.count = 0; request.left_rows = nullptr; request.left_rows_bytes = 0;
    check(cugeo_geometry_cuda_geometry_make_line_device(f.context, left.value, right.value, &request,
        &output.value, nullptr, &f.diagnostic), f.diagnostic);
    expect(f.wkb(output.value, 0).rows.empty(), "MakeLine zero-row output");
}
struct Endpoint { double x, y; uint8_t state; int32_t label; };
// Uniform Points of srid, or PER_VALUE Points of each row's label.
Handle points(Fixture& f, const std::vector<Endpoint>& rows, bool per_value, int32_t srid = 0) {
    std::vector<double> coordinates;
    std::vector<uint8_t> states, dimensions(rows.size(), CUGEO_GEOMETRY_CUDA_XY);
    std::vector<int32_t> labels;
    for (const auto& row : rows) {
        coordinates.insert(coordinates.end(), {row.x, row.y, 0, 0});
        states.push_back(row.state); labels.push_back(row.label);
    }
    auto d = descriptor<cugeo_geometry_cuda_geometry_desc>();
    d.kind = CUGEO_GEOMETRY_CUDA_POINT; d.rows = d.vertices = rows.size(); d.coordinate_stride_bytes = 32;
    d.coordinates = coordinates.data(); d.coordinates_bytes = coordinates.size() * 8;
    d.states = states.data(); d.dimensions = dimensions.data();
    d.states_bytes = d.dimensions_bytes = rows.size();
    d.identity = identity(per_value ? 40 : 50, per_value ? 0 : srid);
    if (per_value) {
        d.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
        d.row_srid = labels.data(); d.row_srid_bytes = labels.size() * 4;
    }
    Handle out;
    check(cugeo_geometry_cuda_geometry_upload(f.context, &d, &out.value, &f.diagnostic), f.diagnostic);
    return out;
}
cugeo_geometry_cuda_status make_line(Fixture& f, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
                       const std::vector<uint64_t>& rows, cugeo_geometry_cuda_geometry_identity output, Handle& line) {
    DeviceArray<uint64_t> map(rows, f.stream);
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_make_line_desc>();
    request.count = rows.size();
    request.left_rows = request.right_rows = map.data;
    request.left_rows_bytes = request.right_rows_bytes = rows.size() * 8;
    request.identity = output; request.cuda_context = f.native; request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    return cugeo_geometry_cuda_geometry_make_line_device(f.context, left, right, &request, &line.value, nullptr,
                                           &f.diagnostic);
}
// The root SRID of each EWKB row, 0 when the row carries none or is NULL.
std::vector<int32_t> ewkb_srids(Fixture& f, cugeo_geometry_cuda_geometry* line, uint64_t count) {
    std::vector<int32_t> out;
    for (const auto& row : f.wkb(line, count).rows) {
        int32_t srid = 0;
        if (row.size() >= 9 && (row[4] & 0x20)) std::memcpy(&srid, row.data() + 5, 4);
        out.push_back(srid);
    }
    return out;
}
// contracts/make-line.md: a present pair requires equal SRIDs, EMPTY
// endpoints included; a NULL endpoint gives NULL before SRID evaluation; the
// output inherits the endpoint SRID. A mismatch returns CUGEO_GEOMETRY_CUDA_CRS_MISMATCH
// with the stored reference diagnostic, here for endpoint SRIDs (0, 4326).
void per_value() {
    Fixture f;
    const auto per_value_identity = [](uint64_t version, int32_t srid, bool per_value) {
        auto result = identity(version, per_value ? 0 : srid);
        if (per_value) result.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
        return result;
    };
    auto left = points(f, {{1, 2, CUGEO_GEOMETRY_CUDA_NONEMPTY, 4326}, {1, 2, CUGEO_GEOMETRY_CUDA_NONEMPTY, 0},
                           {0, 0, CUGEO_GEOMETRY_CUDA_NULL, 26918}, {0, 0, CUGEO_GEOMETRY_CUDA_EMPTY, 3857},
                           {1, 2, CUGEO_GEOMETRY_CUDA_NONEMPTY, 0}, {0, 0, CUGEO_GEOMETRY_CUDA_EMPTY, 0}}, true);
    auto right = points(f, {{3, 4, CUGEO_GEOMETRY_CUDA_NONEMPTY, 4326}, {3, 4, CUGEO_GEOMETRY_CUDA_NONEMPTY, 0},
                            {3, 4, CUGEO_GEOMETRY_CUDA_NONEMPTY, 3857}, {3, 4, CUGEO_GEOMETRY_CUDA_NONEMPTY, 3857},
                            {3, 4, CUGEO_GEOMETRY_CUDA_NONEMPTY, 4326}, {0, 0, CUGEO_GEOMETRY_CUDA_EMPTY, 4326}}, true);
    auto uniform = points(f, std::vector<Endpoint>(6, {3, 4, CUGEO_GEOMETRY_CUDA_NONEMPTY, 0}), false, 4326);
    const auto labels = [&](cugeo_geometry_cuda_geometry* line) {
        return f.storage(line, [](const cugeo_geometry_cuda_geometry_desc& g) { return Fixture::download(g.row_srid, g.row_srid_bytes / 4); });
    };
    {
        // Reordered and duplicate occurrences keep their own labels.
        const std::vector<uint64_t> rows{3, 0, 1, 2, 0};
        Handle line;
        check(make_line(f, left.value, right.value, rows, per_value_identity(60, 0, true), line), f.diagnostic);
        const auto states = f.states(line.value);
        const auto written = labels(line.value);
        const std::vector<int32_t> wanted{3857, 4326, 0, 0, 4326};
        expect(states == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL,
                                              CUGEO_GEOMETRY_CUDA_NONEMPTY}, "per-value MakeLine NULL endpoint gives NULL");
        for (size_t i = 0; i < rows.size(); ++i)
            expect(states[i] == CUGEO_GEOMETRY_CUDA_NULL || written.at(i) == wanted[i],
                   "per-value MakeLine output label of row " + std::to_string(i));
        expect(ewkb_srids(f, line.value, rows.size()) == wanted, "per-value MakeLine EWKB SRIDs");
    }
    for (const auto& rows : {std::vector<uint64_t>{0, 4}, std::vector<uint64_t>{5}}) {
        Handle line;
        expect(make_line(f, left.value, right.value, rows, per_value_identity(61, 0, true), line) ==
                   CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && !line.value &&
                   std::string(f.diagnostic.message) == captured_mixed_srid_message,
               "per-value MakeLine mixed SRIDs, EMPTY included, give the stored reference error");
    }
    {
        // Uniform 4326 right operand: the left label decides each pair.
        Handle line;
        check(make_line(f, left.value, uniform.value, {0, 2}, per_value_identity(62, 0, true), line),
              f.diagnostic);
        expect(ewkb_srids(f, line.value, 2) == std::vector<int32_t>{4326, 0},
               "per-value and uniform endpoints inherit the shared SRID");
        Handle mixed;
        expect(make_line(f, left.value, uniform.value, {1}, per_value_identity(63, 0, true), mixed) ==
                   CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && !mixed.value &&
                   std::string(f.diagnostic.message) == captured_mixed_srid_message,
               "per-value SRID 0 against uniform 4326 gives the stored reference error");
    }
    {
        // A uniform output binds every present pair to its SRID.
        Handle line;
        check(make_line(f, uniform.value, right.value, {0, 4}, per_value_identity(64, 4326, false), line),
              f.diagnostic);
        expect(ewkb_srids(f, line.value, 2) == std::vector<int32_t>{4326, 4326} && labels(line.value).empty(),
               "uniform MakeLine output of per-value 4326 endpoints");
        Handle other;
        expect(make_line(f, left.value, right.value, {0}, per_value_identity(65, 3857, false), other) ==
                   CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && !other.value,
               "uniform MakeLine output with another SRID than its endpoints");
    }
    std::cout << "MakeLine per-value SRIDs passed\n";
}
}
int main(int argc, char**) {
    try { run(argc > 1); if (argc == 1) per_value(); std::cout << "MakeLine stored oracle passed\n"; return 0; }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}

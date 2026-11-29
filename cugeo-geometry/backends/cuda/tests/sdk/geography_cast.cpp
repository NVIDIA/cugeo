// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geography_cast_fixture.hpp"
#include "cugeo_geometry_cuda_test_support/lease.hpp"

using namespace geography_cast_fixture;
namespace {
struct Row { std::string name, wkt, expected; int srid; };

void compare(Fixture& f, const std::vector<Row>& rows, cugeo_geometry_cuda_geometry_kind kind) {
    std::vector<std::optional<std::string>> input, expected;
    for (const auto& row : rows) {
        input.push_back(row.wkt == "NULL" ? std::nullopt : std::make_optional(row.wkt));
        expected.push_back(row.expected == "NULL" ? std::nullopt : std::make_optional(row.expected));
    }
    auto source = f.decode(input, kind == CUGEO_GEOMETRY_CUDA_REGION ? CUGEO_GEOMETRY_CUDA_ANY : kind, rows.front().srid);
    const auto original = exported(f, source.value, rows.size());
    auto output = normalize(f, source.value, rows.front().srid ? rows.front().srid : 4326);
    expect(exported(f, source.value, rows.size()) == original, "normalization preserves immutable source");
    auto source_info = descriptor<cugeo_geometry_cuda_geometry_info>(), output_info = descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(f.context, source.value, &source_info, &f.diagnostic), f.diagnostic);
    check(cugeo_geometry_cuda_geometry_get_info(f.context, output.value, &output_info, &f.diagnostic), f.diagnostic);
    expect(source_info.present_family_mask != 0 &&
               output_info.present_family_mask == source_info.present_family_mask &&
               output_info.present_axes_mask == source_info.present_axes_mask,
           "normalization keeps the source's present-row masks");
    auto map = device_copy(std::vector<uint64_t>{rows.size() - 1, 0, 0, UINT64_MAX});
    auto gather = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
    gather.count = 4; gather.rows = static_cast<const uint64_t*>(map.pointer); gather.rows_bytes = 32;
    gather.identity.hi = 903; gather.identity.srid = rows.front().srid;
    gather.cuda_context = f.native; gather.device_ordinal = f.ordinal;
    gather.producer_stream = reinterpret_cast<CUstream>(f.stream);
    Geometry selected;
    check(cugeo_geometry_cuda_geometry_gather_device(f.context, &source.value, 1, &gather, &selected.value,
                                       nullptr, &f.diagnostic), f.diagnostic);
    auto demanded = normalize(f, selected.value, rows.front().srid ? rows.front().srid : 4326,
                              [&] { selected = Geometry{}; });
    expect(exported(f, demanded.value, 4) == std::vector<std::optional<std::string>>{
               expected.back(), expected.front(), expected.front(), std::nullopt},
           "demanded reordered duplicate and NULL occurrences");
    source = Geometry{};
    const auto actual = exported(f, output.value, rows.size());
    expect(actual.size() == expected.size(), "normalization multiplicity");
    for (size_t i = 0; i < rows.size(); ++i)
        expect(actual[i] == expected[i], rows[i].name + ": frozen complete EWKB");
    std::cout << "PASS kind " << kind << ": " << rows.size() << " frozen whole rows\n";
}

void inactive_payload(Fixture& f) {
    auto shape = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    auto& geometry = shape.geometry;
    geometry = descriptor<cugeo_geometry_cuda_geometry_desc>();
    geometry.kind = CUGEO_GEOMETRY_CUDA_POINT; geometry.rows = geometry.vertices = 1;
    geometry.coordinate_stride_bytes = geometry.coordinates_bytes = 32;
    geometry.states_bytes = geometry.dimensions_bytes = 1;
    shape.family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POINT; shape.axes_mask = CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM;
    shape.cuda_context = f.native; shape.device_ordinal = f.ordinal;
    shape.producer_stream = reinterpret_cast<CUstream>(f.stream);
    for (uint8_t state : {uint8_t(CUGEO_GEOMETRY_CUDA_NULL), uint8_t(CUGEO_GEOMETRY_CUDA_EMPTY)}) {
        auto fill = [](void* opaque, const cugeo_geometry_cuda_cuda_geometry_desc* storage) -> int {
            auto stream = reinterpret_cast<cudaStream_t>(storage->producer_stream);
            return cudaMemsetAsync(const_cast<uint8_t*>(storage->geometry.states),
                                   *static_cast<uint8_t*>(opaque), 1, stream) != cudaSuccess ||
                   cudaMemsetAsync(const_cast<uint8_t*>(storage->geometry.dimensions),
                                   CUGEO_GEOMETRY_CUDA_XYZM, 1, stream) != cudaSuccess;
        };
        Geometry source;
        check(cugeo_geometry_cuda_geometry_fill_device(f.context, &shape, fill, &state, &source.value,
                                          nullptr, &f.diagnostic), f.diagnostic);
        auto output = normalize(f, source.value, 4326);
        auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
        cugeo::geometry::cuda::test_support::OwnedLease lease;
        check(cugeo_geometry_cuda_geometry_borrow_storage_device(output.value, shape.producer_stream, &view,
                                                    lease.out(), &f.diagnostic), f.diagnostic);
        cuda(cudaStreamSynchronize(f.stream), "ordered storage read");
        expect(download<uint8_t>(view.geometry.states, 1) == std::vector<uint8_t>{state},
               "NULL/EMPTY state without initialized coordinate payload");
        expect(download<uint8_t>(view.geometry.dimensions, 1) == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_XYZM},
               "NULL/EMPTY typed axes");
    }
}

void states(Fixture& f, cugeo_geometry_cuda_geometry_kind kind) {
    auto zero = f.decode({}, kind);
    auto empty = normalize(f, zero.value, 4326);
    auto info = descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(f.context, empty.value, &info, &f.diagnostic), f.diagnostic);
    expect(info.rows == 0 && info.kind == kind, "typed zero-row normalization");
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_relabel_desc>();
    request.identity.hi = 903; request.identity.lo = 904; request.identity.srid = 4326;
    request.cuda_context = f.native; request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    Geometry relabeled;
    check(cugeo_geometry_cuda_geometry_relabel_device(f.context, zero.value, &request, &relabeled.value,
                                        nullptr, &f.diagnostic), f.diagnostic);
    expect(exported(f, relabeled.value, 0).empty(), "zero-row relabel exports");
    expect(exported(f, empty.value, 0).empty(), "zero-row output exports independently");
    auto null = f.decode({std::nullopt}, kind);
    auto copied = normalize(f, null.value, 4326);
    expect(exported(f, copied.value, 1) == std::vector<std::optional<std::string>>{std::nullopt},
           "typed all-NULL normalization");
}
}

int main(int argc, char** argv) {
    try {
        expect(argc == 2, "expected frozen fixture path");
        std::ifstream input(argv[1]);
        expect(bool(input), "cannot open frozen geography cast rows");
        std::vector<Row> rows;
        for (std::string line; std::getline(input, line);) {
            auto fields = split(line);
            expect(fields.size() == 6, "malformed frozen cast row");
            rows.push_back({fields[0] + "/" + fields[1], fields[5], fields[4], std::stoi(fields[2])});
        }
        expect(!rows.empty(), "no frozen geography cast rows");
        Fixture f;
        for (int srid : {0, 4326, 4269}) {
            std::vector<Row> packed, points;
            for (const auto& row : rows) if (row.srid == srid) {
                packed.push_back(row);
                if (row.wkt.rfind("POINT", 0) == 0 || row.wkt == "NULL") points.push_back(row);
            }
            compare(f, packed, CUGEO_GEOMETRY_CUDA_REGION);
            compare(f, points, CUGEO_GEOMETRY_CUDA_POINT);
        }
        for (auto kind : {CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_REGION}) states(f, kind);
        inactive_payload(f);
        auto bytes = std::vector<uint8_t>{1, 7, 0, 0, 0, 0, 0, 0, 0};
        auto offsets = std::vector<int64_t>{0, 9};
        uint8_t empty_state = CUGEO_GEOMETRY_CUDA_EMPTY, axes = CUGEO_GEOMETRY_CUDA_XY, family = 7;
        auto record = descriptor<cugeo_geometry_cuda_geometry_desc>();
        record.kind = CUGEO_GEOMETRY_CUDA_WKB; record.rows = 1; record.identity.lo = 904;
        record.states = &empty_state; record.dimensions = &axes; record.families = &family;
        record.states_bytes = record.dimensions_bytes = record.families_bytes = 1;
        record.wkb_payload = bytes.data(); record.wkb_payload_bytes = bytes.size();
        record.wkb_offsets = offsets.data(); record.wkb_offsets_bytes = 16;
        Geometry capsule;
        check(region_members::fill(f.context, f.native, f.ordinal,
            reinterpret_cast<CUstream>(f.stream), record, &capsule.value, nullptr, &f.diagnostic), f.diagnostic);
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_relabel_desc>();
        request.cuda_context = f.native; request.device_ordinal = f.ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(f.stream);
        auto normalized = normalize(f, capsule.value, 4326);
        expect(exported(f, normalized.value, 1) == std::vector<std::optional<std::string>>{
                   "0107000020e610000000000000"}, "typed EMPTY collection remains WKB");
        cugeo_geometry_cuda_geometry* output = reinterpret_cast<cugeo_geometry_cuda_geometry*>(1);
        expect(cugeo_geometry_cuda_geometry_to_geography_device(f.context, nullptr, &request, &output,
                                                   nullptr, &f.diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !output,
               "failed normalization publishes nothing");
        std::cout << "geography construction: ok\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n'; return 1;
    }
}

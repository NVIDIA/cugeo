// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Merge tier: complete logical input rows, mixed order, masks, dimensions,
// publication and ownership through the public gather API.
#include "tests/sdk/geometry_gather_fixture.hpp"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"

#include <iostream>
#include <limits>
#include <numeric>
#include <utility>

using namespace gather_fixture;

namespace {
std::vector<LogicalRow> points(bool preserve_unused = true) {
    std::vector<LogicalRow> out;
    for (uint8_t d : {CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_XYM, CUGEO_GEOMETRY_CUDA_XYZM}) {
        Vertex v{-0.0, std::numeric_limits<double>::denorm_min(), -1e300,
                 std::numeric_limits<double>::infinity()};
        if (!preserve_unused) {
            if (d == CUGEO_GEOMETRY_CUDA_XY || d == CUGEO_GEOMETRY_CUDA_XYM) v[2] = 0;
            if (d == CUGEO_GEOMETRY_CUDA_XY || d == CUGEO_GEOMETRY_CUDA_XYZ) v[3] = 0;
        }
        out.push_back({CUGEO_GEOMETRY_CUDA_NONEMPTY, 1, d, {{Sequence{v}}}});
        out.push_back({CUGEO_GEOMETRY_CUDA_EMPTY, 1, d, {}});
        out.push_back({CUGEO_GEOMETRY_CUDA_NULL, 1, d, {}});
    }
    return out;
}
std::vector<LogicalRow> regions() {
    auto poly = polygon();
    auto multi = poly;
    multi.family = 6;
    multi.parts.push_back({});
    auto other = poly.parts.front();
    for (auto& sequence : other)
        for (auto& vertex : sequence) vertex[0] += 10;
    multi.parts.push_back(std::move(other));
    auto line = LogicalRow{CUGEO_GEOMETRY_CUDA_NONEMPTY, 2, CUGEO_GEOMETRY_CUDA_XYZM,
                    {{{{1,2,3,4}, {5,6,7,8}}}}};
    return {poly, {CUGEO_GEOMETRY_CUDA_EMPTY, 3, CUGEO_GEOMETRY_CUDA_XYM, {}}, null_row(), multi, line};
}

std::vector<LogicalRow> model(const std::vector<std::vector<LogicalRow>>& input,
                       const std::vector<bool>& point, const std::vector<uint64_t>& rows,
                       const std::vector<uint32_t>& sources) {
    uint8_t present_family = std::numeric_limits<uint8_t>::max();
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) continue;
        const auto& row = input[sources[i]][rows[i]];
        if (row.state != CUGEO_GEOMETRY_CUDA_NULL) present_family = std::min(present_family, row.family);
    }
    if (present_family == std::numeric_limits<uint8_t>::max()) present_family = 3;
    std::vector<LogicalRow> out;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) { out.push_back(null_row()); continue; }
        const auto s = sources[i];
        auto row = input[s][rows[i]];
        if (point[s] && row.state == CUGEO_GEOMETRY_CUDA_NULL) {
            row = null_row();
            row.family = present_family;
        }
        out.push_back(row);
    }
    return out;
}

void mixtures() {
    Fixture f;
    const auto p = points(), r = regions();
    for (bool reverse : {false, true}) {
        const std::vector<std::vector<LogicalRow>> inputs = reverse
            ? std::vector<std::vector<LogicalRow>>{r, p} : std::vector<std::vector<LogicalRow>>{p, r};
        const std::vector<bool> point{!reverse, reverse};
        std::vector<uint64_t> rows;
        std::vector<uint32_t> sources;
        // Repeated, reordered rows span several blocks, including every state/axis.
        for (size_t i = 0; i < 4097; ++i) {
            const uint32_t s = i % 2;
            rows.push_back(i % 29 == 0 ? CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW : ((i / 2) * 7) % inputs[s].size());
            sources.push_back(s);
        }
        const auto expected = model(inputs, point, rows, sources);
        Handle out;
        {
            auto a = upload(f, inputs[0], point[0]);
            auto b = upload(f, inputs[1], point[1]);
            cugeo_geometry_cuda_geometry* handles[]{a.value, b.value};
            auto empty_selection = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
            empty_selection.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
            empty_selection.identity = identity(900);
            empty_selection.cuda_context = f.native;
            empty_selection.device_ordinal = f.ordinal;
            empty_selection.producer_stream = reinterpret_cast<CUstream>(f.stream);
            Handle empty_out;
            const auto status = cugeo_geometry_cuda_geometry_gather_device(f.context, handles, 2,
                &empty_selection, &empty_out.value, nullptr, &f.diagnostic);
            expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS && empty_out.value,
                   "mixed empty selection accepts omitted row/source spans");
            compare(f, empty_out.value, {});
            Selection selection(f, rows, sources);
            selection.desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
            check(cugeo_geometry_cuda_geometry_gather_device(f.context, handles, 2, &selection.desc,
                                               &out.value, nullptr, &f.diagnostic), f.diagnostic);
            for (const auto& picked : std::vector<std::pair<std::vector<uint64_t>,
                                                          std::vector<uint32_t>>>{
                     {{2, 1, 2}, {0, 0, 1}},
                     {{2, 4, 2}, {0, 1, 1}},
                     {{2, 3, 2}, {0, 1, 1}},
                     {{2, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 2}, {0, 1, 1}}}) {
                auto from = picked.second;
                if (reverse) for (auto& s : from) s = 1 - s;
                Selection selected(f, picked.first, from);
                selected.desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
                Handle result;
                check(cugeo_geometry_cuda_geometry_gather_device(f.context, handles, 2, &selected.desc,
                                                   &result.value, nullptr, &f.diagnostic), f.diagnostic);
                compare(f, result.value, model(inputs, point, picked.first, from));
            }
        }
        compare(f, out.value, expected);
        // A REGION result keeps its storage even when every selected row is Point.
        std::vector<uint64_t> again;
        for (size_t i = 0; i < expected.size(); ++i)
            if (expected[i].family == 1) again.push_back(i);
        std::reverse(again.begin(), again.end());
        std::vector<LogicalRow> selected;
        for (auto i : again) selected.push_back(expected[i]);
        Selection selection(f, again, {});
        selection.desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
        Handle chained;
        check(cugeo_geometry_cuda_geometry_gather_device(f.context, &out.value, 1, &selection.desc,
                                           &chained.value, nullptr, &f.diagnostic), f.diagnostic);
        compare(f, chained.value, selected);
    }
    for (const auto& p_rows : {std::vector<LogicalRow>{}, std::vector<LogicalRow>{{CUGEO_GEOMETRY_CUDA_NULL, 1, CUGEO_GEOMETRY_CUDA_XYZ, {}}},
                              std::vector<LogicalRow>{{CUGEO_GEOMETRY_CUDA_EMPTY, 1, CUGEO_GEOMETRY_CUDA_XYM, {}}},
                              std::vector<LogicalRow>{p.front()}}) {
        for (const auto& r_rows : {std::vector<LogicalRow>{}, std::vector<LogicalRow>{null_row()},
                                  std::vector<LogicalRow>{{CUGEO_GEOMETRY_CUDA_EMPTY, 3, CUGEO_GEOMETRY_CUDA_XYZM, {}}}}) {
            for (bool reverse : {false, true}) {
                auto a = upload(f, p_rows, true), b = upload(f, r_rows, false);
                cugeo_geometry_cuda_geometry* handles[]{reverse ? b.value : a.value, reverse ? a.value : b.value};
                std::vector<uint64_t> rows;
                std::vector<uint32_t> sources;
                if (!p_rows.empty()) {
                    rows.push_back(0); sources.push_back(reverse ? 1 : 0);
                }
                if (!r_rows.empty()) {
                    rows.push_back(0); sources.push_back(reverse ? 0 : 1);
                }
                const auto expected = reverse
                    ? model({r_rows, p_rows}, {false, true}, rows, sources)
                    : model({p_rows, r_rows}, {true, false}, rows, sources);
                for (bool empty : {false, true}) {
                    Selection selection(f, empty ? std::vector<uint64_t>{} : rows,
                                         empty ? std::vector<uint32_t>{} : sources);
                    selection.desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
                    Handle out;
                    check(cugeo_geometry_cuda_geometry_gather_device(f.context, handles, 2, &selection.desc,
                                                       &out.value, nullptr, &f.diagnostic), f.diagnostic);
                    compare(f, out.value, empty ? std::vector<LogicalRow>{} : expected);
                    if (!selection.desc.count) {
                        DeviceArray<uint64_t> zero_rows(1);
                        DeviceArray<uint32_t> zero_source(1);
                        selection.desc.rows = zero_rows.data;
                        selection.desc.source_of = zero_source.data;
                        Handle explicit_empty;
                        check(cugeo_geometry_cuda_geometry_gather_device(f.context, handles, 2, &selection.desc,
                                                           &explicit_empty.value, nullptr,
                                                           &f.diagnostic), f.diagnostic);
                        compare(f, explicit_empty.value, {});
                    }
                }
            }
        }
    }
}

// Secondary strategy coverage: separately decoded chunks and one whole decode
// are checked against input models for their respective storage contracts.
// Only Point/Polygon rows are encoded.
Handle decode(Fixture& f, const std::vector<LogicalRow>& input) {
    std::vector<uint8_t> bytes, validity((input.size() + 7) / 8);
    std::vector<int32_t> offsets{0};
    auto word = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) bytes.push_back(uint8_t(v >> (8 * b)));
    };
    auto vertex = [&](const Vertex& v, uint8_t dimension) {
        for (int axis = 0; axis < 4; ++axis) {
            if (axis == 2 && dimension != CUGEO_GEOMETRY_CUDA_XYZ && dimension != CUGEO_GEOMETRY_CUDA_XYZM) continue;
            if (axis == 3 && dimension != CUGEO_GEOMETRY_CUDA_XYM && dimension != CUGEO_GEOMETRY_CUDA_XYZM) continue;
            uint64_t bits; std::memcpy(&bits, &v[axis], 8);
            for (int b = 0; b < 8; ++b) bytes.push_back(uint8_t(bits >> (8 * b)));
        }
    };
    for (size_t i = 0; i < input.size(); ++i) {
        const auto& row = input[i];
        if (row.state != CUGEO_GEOMETRY_CUDA_NULL) {
            validity[i / 8] |= 1u << (i % 8);
            bytes.push_back(1);
            const uint32_t dimension = row.dimension == CUGEO_GEOMETRY_CUDA_XYZ ? 1000 :
                row.dimension == CUGEO_GEOMETRY_CUDA_XYM ? 2000 : row.dimension == CUGEO_GEOMETRY_CUDA_XYZM ? 3000 : 0;
            word(row.family + dimension);
            if (row.family == 1) {
                const double nan = std::numeric_limits<double>::quiet_NaN();
                vertex(row.state == CUGEO_GEOMETRY_CUDA_EMPTY ? Vertex{nan,nan,nan,nan} : row.parts[0][0][0],
                       row.dimension);
            } else {
                word(row.parts.empty() ? 0 : row.parts[0].size());
                if (!row.parts.empty()) for (const auto& ring : row.parts[0]) {
                    word(ring.size());
                    for (const auto& v : ring) vertex(v, row.dimension);
                }
            }
        }
        offsets.push_back(bytes.size());
    }
    auto desc = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
    desc.kind = CUGEO_GEOMETRY_CUDA_ANY; desc.rows = input.size();
    desc.payload = bytes.data(); desc.payload_bytes = bytes.size();
    desc.offsets = offsets.data(); desc.offsets_bytes = offsets.size() * 4;
    desc.validity = validity.data(); desc.validity_bytes = validity.size();
    desc.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    desc.identity = identity(900);
    Handle out;
    check(cugeo_geometry_cuda_geometry_decode_wkb_host(f.context, &desc, &out.value, nullptr, &f.diagnostic),
          f.diagnostic);
    return out;
}

void decoded_chunks() {
    Fixture f;
    const auto point = points(false);
    const std::vector<LogicalRow> region{polygon(), {CUGEO_GEOMETRY_CUDA_EMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {}}};
    auto a = decode(f, point), b = decode(f, region);
    expect(info(f, a.value).kind == CUGEO_GEOMETRY_CUDA_POINT && info(f, b.value).kind == CUGEO_GEOMETRY_CUDA_REGION,
           "decoded storage kinds");
    std::vector<LogicalRow> expected;
    std::vector<uint64_t> rows;
    std::vector<uint32_t> sources;
    for (size_t i = 0; i < point.size(); ++i) {
        expected.push_back(point[i].state == CUGEO_GEOMETRY_CUDA_NULL ? null_row() : point[i]);
        rows.push_back(i); sources.push_back(0);
    }
    for (size_t i = 0; i < region.size(); ++i) {
        expected.push_back(region[i]); rows.push_back(i); sources.push_back(1);
    }
    auto decoded_expected = expected;
    uint8_t lowest_family = std::numeric_limits<uint8_t>::max();
    for (const auto& row : expected)
        if (row.state != CUGEO_GEOMETRY_CUDA_NULL) lowest_family = std::min(lowest_family, row.family);
    for (auto& row : decoded_expected)
        if (row.state == CUGEO_GEOMETRY_CUDA_NULL) row.family = lowest_family;
    auto whole = decode(f, expected);
    compare(f, whole.value, decoded_expected);
    Selection selection(f, rows, sources);
    selection.desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
    cugeo_geometry_cuda_geometry* handles[]{a.value, b.value};
    Handle out;
    check(cugeo_geometry_cuda_geometry_gather_device(f.context, handles, 2, &selection.desc, &out.value,
                                       nullptr, &f.diagnostic), f.diagnostic);
    compare(f, out.value, model({point, region}, {true, false}, rows, sources));
    auto nulls = decode(f, {null_row(), null_row()});
    handles[0] = nulls.value;
    Selection selected(f, {0, 0, 1}, {0, 1, 0});
    selected.desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
    Handle merged;
    check(cugeo_geometry_cuda_geometry_gather_device(f.context, handles, 2, &selected.desc, &merged.value,
                                       nullptr, &f.diagnostic), f.diagnostic);
    compare(f, merged.value, {null_row(), polygon(), null_row()});
}

void invalid_mixtures() {
    Fixture f;
    auto p = upload(f, points(), true), r = upload(f, regions(), false);
    cugeo_geometry_cuda_geometry* handles[]{p.value, r.value};
    const auto before = cugeo::geometry::cuda::test_support::memory(f.context).owned_device_bytes;
    const auto refused = [&](std::vector<uint64_t> rows, std::vector<uint32_t> sources,
                             cugeo_geometry_cuda_geometry_identity id, cugeo_geometry_cuda_status status) {
        Selection selection(f, rows, sources, id);
        selection.desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
        Handle out;
        out.value = reinterpret_cast<cugeo_geometry_cuda_geometry*>(1);
        const auto actual = cugeo_geometry_cuda_geometry_gather_device(f.context, handles, 2, &selection.desc,
                                                         &out.value, nullptr, &f.diagnostic);
        const bool published = out.value != nullptr;
        out.value = nullptr;
        expect(actual == status && !published, "mixed failure before publication");
        expect(cugeo::geometry::cuda::test_support::memory(f.context).owned_device_bytes == before,
               "mixed failure releases owned bytes");
    };
    refused({12, 5}, {0, 1}, identity(900), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    refused({0, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW}, {0, 2}, identity(900), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    refused({0}, {0}, identity(900, 3857), CUGEO_GEOMETRY_CUDA_CRS_MISMATCH);
    auto missing = identity(100); missing.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    missing.assurance_hi = missing.assurance_lo = 0;
    auto unvalidated = upload(f, points(), true, missing);
    handles[0] = unvalidated.value;
    Selection selection(f, {0}, {1});
    selection.desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
    Handle out;
    expect(cugeo_geometry_cuda_geometry_gather_device(f.context, handles, 2, &selection.desc, &out.value,
                                        nullptr, &f.diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !out.value,
           "VALID gather checks unselected Point source assurance");
    for (auto tag : {CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID}) {
        auto id = identity(900); id.assurance = tag; id.assurance_hi = id.assurance_lo = 0;
        Selection allowed(f, {0, 1}, {0, 1}, id);
        allowed.desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
        Handle result;
        check(cugeo_geometry_cuda_geometry_gather_device(f.context, handles, 2, &allowed.desc, &result.value,
                                           nullptr, &f.diagnostic), f.diagnostic);
        compare(f, result.value, {points()[0], regions()[1]}, id);
    }
}
}  // namespace

int main() {
    try {
        mixtures(); decoded_chunks(); invalid_mixtures();
        std::cout << "mixed geometry gather: input model passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "mixed geometry gather: " << e.what() << '\n';
        return 1;
    }
}

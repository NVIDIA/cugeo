// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Captured aggregate ST_Union answers: SQL spatial extension 3.6.4 / linked
// geometry library 3.14.1 (tools/geometry_union_aggregate_oracle.py). Ring
// rotation and sibling order may differ; crossings use the overlay tolerance.
#include "tests/geometry/overlay_tolerance.hpp"
#include "tests/sdk/overlay_fixture.hpp"
#include "tests/sdk/union_aggregate_corpus.hpp"

#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>

namespace {

using namespace overlay_fixture;
namespace corpus = union_aggregate_corpus;

struct Request {
    std::vector<std::string> members;  // WKB hex in group order; "" NULL
    std::vector<uint64_t> offsets{0};
    std::vector<std::string> expected;  // per group: reference EWKB hex, "" NULL
    std::vector<std::string> names;     // per group, for messages
    std::vector<bool> retried;          // per group: overlay_tolerance::retried
};

bool areal(const corpus::Case& c) {
    for (const auto& input : c.inputs) {
        if (input.wkb.empty()) continue;
        // The little-endian type word; a member of another family need not
        // parse as fixture WKB.
        const auto type = std::stoul(input.wkb.substr(2, 2), nullptr, 16);
        if (input.wkb.substr(0, 2) != "01" || input.wkb.substr(4, 6) != "000000" ||
            (type != 3 && type != 6))
            return false;
    }
    return true;
}

// The case's groups in the reference's order, each with its members in id
// order (the aggregate groups by key; a global case is one group).
void append(const corpus::Case& c, Request& request) {
    for (const auto& group : c.groups) {
        for (const auto& input : c.inputs)
            if (!c.keyed || input.key == group.key) request.members.push_back(input.wkb);
        request.offsets.push_back(request.members.size());
        request.expected.push_back(group.ewkb);
        request.names.push_back(c.name + " key " +
                                (group.key ? std::to_string(*group.key) : std::string("NULL")));
        request.retried.push_back(overlay_tolerance::retried(c.name));
    }
}

cugeo_geometry_cuda_status unite(Fixture& f, cugeo_geometry_cuda_geometry* members, const std::vector<uint64_t>& offsets,
                   Handle& out, int32_t srid = 4326, uint64_t groups = UINT64_MAX,
                   cugeo_geometry_cuda_srid_mode mode = CUGEO_GEOMETRY_CUDA_SRID_UNIFORM) {
    DeviceArray<uint64_t> device(offsets, f.stream);
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_union_groups_desc>();
    request.group_count = groups == UINT64_MAX ? offsets.size() - 1 : groups;
    request.group_offsets = device.data;
    request.group_offsets_bytes = 8 * offsets.size();
    request.identity = identity(300, srid);
    request.identity.srid_mode = mode;
    request.cuda_context = f.native;
    request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    return cugeo_geometry_cuda_geometry_union_groups_device(f.context, members, &request, &out.value, nullptr,
                                              &f.diagnostic);
}

// The polygons of WKB hex rows (every member's vertices are operand vertices).
overlay_tolerance::Operands operands_of(const Request& request, size_t group) {
    overlay_tolerance::Operands operands;
    for (uint64_t m = request.offsets[group]; m < request.offsets[group + 1]; ++m)
        if (!request.members[m].empty())
            operands.add(polygons_of(parse_wkb_hex(request.members[m])));
    return operands;
}

std::string text(const std::vector<Polygon>& polygons) {
    std::string out;
    char point[64];
    for (const auto& polygon : polygons) {
        out += "(";
        for (const auto& ring : polygon) {
            out += "(";
            for (const auto& p : ring) {
                std::snprintf(point, sizeof(point), "%.17g %.17g,", p.x, p.y);
                out += point;
            }
            out += ")";
        }
        out += ")";
    }
    return out;
}

void compare(Fixture& f, const Request& request, cugeo_geometry_cuda_geometry* united) {
    const auto rows = f.rows(united);
    const size_t groups = request.expected.size();
    expect(rows.states.size() == groups, "one output row per group");
    uint32_t families = 0, present = 0;
    for (size_t g = 0; g < groups; ++g) {
        const auto& name = request.names[g];
        families |= 1u << (rows.families[g] - 1);
        if (rows.states[g] != 0) present |= 1u << (rows.families[g] - 1);
        if (request.expected[g].empty()) {
            expect(rows.states[g] == 0, name + ": NULL expected");
            continue;
        }
        const auto expected = parse_wkb_hex(corpus::iso_of(request.expected[g]));
        expect(rows.states[g] == (expected.empty() ? 1 : 2), name + ": EMPTY state");
        expect(rows.families[g] == expected.family,
               name + ": family " + std::to_string(rows.families[g]) + ", expected " +
                   std::to_string(expected.family));
        auto operands = operands_of(request, g);
        if (request.retried[g])
            operands.snapped(overlay_tolerance::boundary_length(polygons_of(expected)));
        const auto diff =
            overlay_tolerance::compare_unordered(polygons_of(expected), rows.polygons(g), operands);
        expect(diff.empty(), name + ": " + diff + "; expected " + text(polygons_of(expected)) +
                                 ", got " + text(rows.polygons(g)));
    }
    auto info = descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(f.context, united, &info, &f.diagnostic), f.diagnostic);
    expect(info.rows == groups, "output rows");
    expect(groups == 0 || info.family_mask == families, "family mask is every row's family");
    expect(info.present_family_mask == present &&
               info.present_axes_mask == (present ? uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) : 0u),
           "present-row masks are the families of the rows that are not NULL, in XY");
}

// `part` 0 or 1 unites every other case alone, 2 every case's group in one
// call, -1 both.
void run_corpus(Fixture& f, const std::vector<corpus::Case>& cases, int part) {
    Request all;
    size_t ran = 0;
    for (const auto& c : cases) {
        if (!areal(c)) continue;
        append(c, all);
        if (part < 0 || (part < 2 && int(ran % 2) == part)) {
            Request one;
            append(c, one);
            auto members = f.upload(one.members, c.srid);
            Handle united;
            check(unite(f, members.value, one.offsets, united, c.srid), f.diagnostic);
            compare(f, one, united.value);
        }
        ++ran;
    }
    // The corpus's polygonal cases: every Polygon/MultiPolygon pair, the
    // singleton, repeat, EMPTY and NULL forms of each family, member
    // positions and the overlap, edge, corner, hole and fill shapes.
    expect(ran >= 60, "too few polygonal corpus cases: " + std::to_string(ran));
    if (part >= 0 && part < 2) return;
    auto members = f.upload(all.members, 4326);
    Handle united;
    check(unite(f, members.value, all.offsets, united), f.diagnostic);
    // Released before the output is read: the output owns its storage.
    cugeo_geometry_cuda_geometry_release(members.value);
    members.value = nullptr;
    compare(f, all, united.value);
    std::cout << "corpus: " << ran << " cases, " << all.expected.size() << " groups\n";
}

// The context's device peak over one call uniting the case's one group,
// whose row is checked against the reference's.
uint64_t peak_of(const corpus::Case& c) {
    Fixture f(UINT64_C(4) << 30);
    Request one;
    append(c, one);
    auto members = f.upload(one.members, c.srid);
    Handle united;
    check(unite(f, members.value, one.offsets, united, c.srid), f.diagnostic);
    compare(f, one, united.value);
    auto memory = descriptor<cugeo_geometry_cuda_memory_info>();
    check(cugeo_geometry_cuda_context_get_memory_info(f.context, &memory, &f.diagnostic), f.diagnostic);
    return memory.owned_device_peak_bytes;
}

// A group's crossings grow with the square of its overlapping members; its
// device peak may grow only with the members.
void run_peak(const std::vector<corpus::Case>& cases) {
    const corpus::Case* half = nullptr;
    const corpus::Case* whole = nullptr;
    for (const auto& c : cases) {
        if (c.name == "overlapping_squares_400_global") half = &c;
        if (c.name == "overlapping_squares_800_global") whole = &c;
    }
    expect(half && whole && half->inputs.size() == 400 && whole->inputs.size() == 800,
           "the overlapping square cases");
    const uint64_t n = peak_of(*half), twice = peak_of(*whole);
    std::cout << "peak: " << n << " bytes at 400 members, " << twice << " at 800\n";
    expect(n > 0 && twice * 2 <= n * 5,
           "device peak at 800 members over 2.5 times that at 400: " + std::to_string(twice) +
               " against " + std::to_string(n));
}

// POLYGON((0 0,2 0,2 2,0 2,0 0)).
const char kSquare[] = "010300000001000000050000000000000000000000000000000000000000000000000000"
                       "400000000000000000000000000000004000000000000000400000000000000000000000"
                       "000000004000000000000000000000000000000000";
const char kPoint[] = "010100000000000000000000000000000000000000";

void expect_refused(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_status wanted, const Fixture& f,
                    const std::string& fragment, const std::string& what) {
    expect(status == wanted, what + ": status " + std::to_string(status));
    expect(std::string(f.diagnostic.message).find(fragment) != std::string::npos,
           what + ": message '" + f.diagnostic.message + "'");
}

void run_contract(Fixture& f) {
    {
        auto empty = f.upload(std::vector<std::string>{});
        Handle memberless;
        check(unite(f, empty.value, {0, 0, 0}, memberless), f.diagnostic);
        const auto nulls = f.rows(memberless.value);
        expect(nulls.states == std::vector<uint8_t>({0, 0}), "groups with no member are NULL");
        Handle none;
        check(unite(f, empty.value, {0}, none), f.diagnostic);
        expect(f.rows(none.value).states.empty(), "zero groups give zero rows");
    }
    {
        // Rows 3 and 1 are Points; the lowest is named.
        auto members = f.upload({kSquare, kPoint, "", kPoint});
        Handle out;
        expect_refused(unite(f, members.value, {0, 2, 4}, out), CUGEO_GEOMETRY_CUDA_UNSUPPORTED, f,
                       "member row 1", "non-polygonal member");
        expect(out.value == nullptr, "a refusal publishes nothing");
    }
    {
        auto members = f.upload({kSquare, kSquare});
        Handle out;
        expect_refused(unite(f, members.value, {1, 2}, out), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, f,
                       "offset position 0", "first offset");
        expect_refused(unite(f, members.value, {0, 2, 1, 2}, out), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, f,
                       "offset position 2", "decreasing offset");
        expect_refused(unite(f, members.value, {0, 1}, out), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, f,
                       "offset position 1", "last offset");
        expect_refused(unite(f, members.value, {0, 2}, out, 4326, 2), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, f,
                       "span", "offset extent");
        expect_refused(unite(f, members.value, {0, 2}, out, 3857), CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, f, "SRID",
                       "output SRID");
        // A PER_VALUE output has no label span; PER_VALUE members' srid 0 is
        // a placeholder, not a label.
        expect_refused(unite(f, members.value, {0, 2}, out, 0, UINT64_MAX, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE),
                       CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, f, "uniform label", "PER_VALUE output");
        f.upload_labels = {4326, 4326};
        auto labelled = f.upload({kSquare, kSquare});
        f.upload_labels.clear();
        expect_refused(unite(f, labelled.value, {0, 2}, out, 0, UINT64_MAX, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE),
                       CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, f, "uniform label",
                       "PER_VALUE output of PER_VALUE members");
        expect_refused(unite(f, labelled.value, {0, 2}, out, 0), CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, f, "SRID",
                       "PER_VALUE members under a UNIFORM output");
        f.upload_assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
        auto unchecked = f.upload({kSquare});
        f.upload_assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
        expect_refused(unite(f, unchecked.value, {0, 1}, out), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, f,
                       "VALID members", "VALID output over unchecked members");
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_union_groups_desc>();
        request.flags = 1;
        f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        expect(cugeo_geometry_cuda_geometry_union_groups_device(f.context, members.value, &request, &out.value,
                                                  nullptr, &f.diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
               "nonzero flags");
        expect(out.value == nullptr, "descriptor refusals publish nothing");
        auto unlabelled = f.upload({kSquare, kSquare}, 0);
        Handle kept;
        check(unite(f, unlabelled.value, {0, 2}, kept, 0), f.diagnostic);
        const auto rows = f.rows(kept.value);
        expect(rows.states == std::vector<uint8_t>({2}) && rows.families[0] == 3,
               "UNIFORM SRID 0 members unite under their SRID");
    }
    {
        // The offsets reach the device behind a held producer stream; the
        // call must wait for them (stale offsets are outside the domain).
        auto members = f.upload({kSquare, kSquare});
        const std::vector<uint64_t> real{0, 2};
        DeviceArray<uint64_t> device(std::vector<uint64_t>{9, 9}, f.stream);
        checked(cudaStreamSynchronize(f.stream), "offsets staged");
        cugeo::geometry::cuda::test_support::StreamGate gate(f.stream);
        checked(cudaMemcpyAsync(device.data, real.data(), 16, cudaMemcpyHostToDevice, f.stream),
                "late offsets");
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_union_groups_desc>();
        request.group_count = 1;
        request.group_offsets = device.data;
        request.group_offsets_bytes = 16;
        request.identity = identity(301);
        request.cuda_context = f.native;
        request.device_ordinal = f.ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(f.stream);
        Handle out;
        cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
        std::thread call([&] {
            status = cugeo_geometry_cuda_geometry_union_groups_device(f.context, members.value, &request,
                                                        &out.value, nullptr, &f.diagnostic);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        gate.open();
        call.join();
        check(status, f.diagnostic);
        const auto rows = f.rows(out.value);
        expect(rows.states.size() == 1 && rows.states[0] == 2 && rows.families[0] == 3,
               "the gated call reads the producer's offsets");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "all";
        const std::vector<std::string> modes{"all",      "peak",     "corpus",       "corpus_0",
                                             "corpus_1", "corpus_whole", "contract"};
        expect(argc <= 2 && std::find(modes.begin(), modes.end(), mode) != modes.end(),
               "usage: [peak | corpus | corpus_0 | corpus_1 | corpus_whole | contract]");
        const auto cases = corpus::read_cases(
            std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
            "/tests/geometry/fixtures/union-aggregate/cases.json");
        if (mode == "all" || mode == "peak") run_peak(cases);
        Fixture f;
        if (mode == "all" || mode == "corpus") run_corpus(f, cases, -1);
        if (mode == "corpus_0") run_corpus(f, cases, 0);
        if (mode == "corpus_1") run_corpus(f, cases, 1);
        if (mode == "corpus_whole") run_corpus(f, cases, 2);
        if (mode == "all" || mode == "contract") run_contract(f);
        std::cout << "PASS geometry_union_groups " << mode << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL geometry_union_groups: " << error.what() << "\n";
        return 1;
    }
}

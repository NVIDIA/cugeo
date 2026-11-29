// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Point/Polygon pairs whose separately rounded binary64 orientation
// determinant has another sign than the exact one
// (tests/preparation/fixtures/point-region-exact/near-boundary.tsv, answers
// from tools/point_region_exact_fixture.py's exact rational model): every
// topology predicate in both orders answers by the exact sign
// (contracts/point-region-semantics.md) through the paired, direct and
// scalar-region entries, the prepared pair cursor and counts, and, Point
// first, the prepared classification and reduction. Each pair runs alone
// under one work unit per launch and under a wide quantum, and as 32 copies
// of its Point, which take the cooperative and Point-group walks, under the
// wide quantum.
#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "row_ordinal_index.hpp"
#include "host_allocator.hpp"
#include "cugeo_geometry_cuda_test_support/lease.hpp"
#include <cuda_runtime_api.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace cugeo::geometry::cuda;
namespace {
void expect(bool condition, const std::string& why) {
    if (!condition) throw std::runtime_error(why);
}
struct Stream {
    cudaStream_t value = nullptr;
    Stream() { expect(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking) == cudaSuccess, "consumer stream"); }
    ~Stream() { if (value) cudaStreamDestroy(value); }
};
struct Case {
    std::string name, point, region, answers;
};
std::vector<Case> load(const char* path) {
    std::ifstream input(path);
    expect(bool(input), std::string("cannot open ") + path);
    std::vector<Case> rows;
    std::set<std::string> names;
    for (std::string line; std::getline(input, line);) {
        Case row;
        std::istringstream fields(line);
        expect(bool(fields >> row.name >> row.point >> row.region >> row.answers) &&
                   row.answers.size() == 12 && names.insert(row.name).second,
               "malformed or duplicate case: " + line);
        rows.push_back(row);
    }
    expect(!rows.empty(), "empty near-boundary fixture");
    return rows;
}
geometry decode(const context& c, const std::string& hex, cugeo_geometry_cuda_geometry_kind kind, uint64_t copies) {
    std::vector<uint8_t> single;
    for (size_t i = 0; i < hex.size(); i += 2) single.push_back(uint8_t(std::stoul(hex.substr(i, 2), nullptr, 16)));
    std::vector<uint8_t> bytes;
    std::vector<int32_t> offsets{0};
    for (uint64_t i = 0; i < copies; ++i) {
        bytes.insert(bytes.end(), single.begin(), single.end());
        offsets.push_back(int32_t(bytes.size()));
    }
    const std::vector<uint8_t> valid((copies + 7) / 8, 255);
    auto column = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
    column.identity.hi = uint64_t(kind) + 91;
    column.kind = kind; column.rows = copies; column.payload = bytes.data(); column.payload_bytes = bytes.size();
    column.offsets = offsets.data(); column.offsets_bytes = offsets.size() * sizeof(int32_t);
    column.validity = valid.data(); column.validity_bytes = valid.size();
    column.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry* raw = nullptr;
    check(cugeo_geometry_cuda_geometry_decode_wkb_host(c.get(), &column, &raw, nullptr, &d), d);
    return geometry(raw);
}
void booleans(const result& r, bool expected, const std::string& label, uint64_t copies) {
    expect(info(r).length == copies, label + " cardinality");
    std::vector<uint8_t> value(copies), valid(copies);
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_result_copy_booleans_host(r.get(), value.data(), valid.data(), copies, &d), d);
    for (uint64_t i = 0; i < copies; ++i)
        expect(valid[i] && bool(value[i]) == expected, label + " Point " + std::to_string(i));
}
void run(const context& c, cugeo::geometry::cuda::test::HostAllocator& allocator, const Stream& stream, const Case& row,
         uint64_t work, uint64_t copies) {
    auto p = decode(c, row.point, CUGEO_GEOMETRY_CUDA_POINT, copies);
    auto z = decode(c, row.region, CUGEO_GEOMETRY_CUDA_REGION, 1);
    auto index = row_ordinal_index::prepare(c, z);
    constexpr uint32_t operations[] = {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN,
                                       CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_TOUCHES};
    for (size_t k = 0; k < std::size(operations); ++k) for (uint32_t order = 0; order < 2; ++order) {
        allocator.refuse_from = UINT64_MAX;
        const bool hit = row.answers[2 * k + order] == '1';
        const auto label = row.name + " copies=" + std::to_string(copies) + " work=" + std::to_string(work) +
                           " op=" + std::to_string(operations[k]) + " order=" + std::to_string(order);
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_result* raw = nullptr;
        auto pairing = descriptor<cugeo_geometry_cuda_pairing_request>();
        pairing.operation = operations[k]; pairing.operand_order = order;
        pairing.mode = copies == 1 ? CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED : CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION; pairing.pair_count = copies;
        check(cugeo_geometry_cuda_evaluate_pairing(c.get(), p.get(), z.get(), &pairing, &raw, nullptr, &d), d);
        booleans(result(raw), hit, label + " paired", copies);
        const std::vector<uint64_t> targets(copies, 0);
        auto direct = descriptor<cugeo_geometry_cuda_point_region_request>();
        direct.operation = operations[k]; direct.operand_order = order;
        direct.targets = targets.data(); direct.target_count = copies;
        raw = nullptr;
        check(cugeo_geometry_cuda_evaluate_point_region(c.get(), p.get(), z.get(), &direct, &raw, nullptr, &d), d);
        booleans(result(raw), hit, label + " direct", copies);
        auto scalar = descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
        scalar.operation = operations[k]; scalar.operand_order = order; scalar.point_count = copies;
        raw = nullptr;
        check(cugeo_geometry_cuda_evaluate_scalar_region_points(c.get(), p.get(), z.get(), &scalar, &raw, nullptr, &d), d);
        booleans(result(raw), hit, label + " scalar mask", copies);
        uint64_t scalar_count = UINT64_MAX;
        check(cugeo_geometry_cuda_count_scalar_region_points(c.get(), p.get(), z.get(), &scalar, &scalar_count, nullptr, &d), d);
        expect(scalar_count == copies * uint64_t(hit), label + " scalar count");
        auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
        request.operation = operations[k]; request.operand_order = order;
        request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS; request.left_count = order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? copies : 1;
        const auto metadata = info(index);
        request.expected_region_identity = metadata.region_identity;
        request.expected_key_version_hi = metadata.key_version_hi;
        request.expected_key_version_lo = metadata.key_version_lo;
        auto cursor = create_cursor(c, p, index, request);
        std::vector<std::pair<uint64_t, uint64_t>> pairs, wanted;
        while (info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
            auto page = next(cursor, copies);
            const auto n = info(page).length;
            std::vector<uint64_t> left(n), right(n);
            check(cugeo_geometry_cuda_result_copy_pairs_host(page.get(), left.data(), right.data(), n, &d), d);
            for (size_t i = 0; i < n; ++i) pairs.emplace_back(left[i], right[i]);
        }
        if (hit) for (uint64_t i = 0; i < copies; ++i)
            wanted.emplace_back(order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? i : 0, order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? 0 : i);
        std::sort(pairs.begin(), pairs.end());
        expect(pairs == wanted, label + " prepared pairs");
        // Refusing private lane widening makes the 32 copies share one
        // Point-group edge walk.
        if (copies > 1 && order == CUGEO_GEOMETRY_CUDA_POINT_REGION) allocator.refuse_from = 8192;
        request.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
        auto counts = execute_prepared(c, p, index, request);
        expect(info(counts).length == uint64_t(hit), label + " prepared counts cardinality");
        if (hit) {
            int64_t key = -1, count = -1;
            uint8_t valid = 0;
            check(cugeo_geometry_cuda_result_copy_counts_host(counts.get(), &key, &valid, &count, 1, &d), d);
            expect(key == 0 && valid && count == int64_t(copies), label + " prepared counts");
        }
        if (order != CUGEO_GEOMETRY_CUDA_POINT_REGION) continue;
        auto classification = descriptor<cugeo_geometry_cuda_cuda_point_region_classification_desc>();
        classification.spatial = request;
        classification.expected_point_identity = info(c, p).identity;
        raw = nullptr;
        check(cugeo_geometry_cuda_classify_prepared_point_regions_device(c.get(), p.get(), index.get(), &classification, &raw,
                                                           nullptr, nullptr, &d), d);
        result classified(raw);
        auto view = descriptor<cugeo_geometry_cuda_cuda_point_region_classification_result_view>();
        cugeo::geometry::cuda::test_support::OwnedLease lease;
        check(cugeo_geometry_cuda_result_borrow_point_region_classifications_device(
                  classified.get(), reinterpret_cast<CUstream>(stream.value), &view, lease.out(), &d), d);
        classified.reset();
        std::vector<uint32_t> matches(copies);
        std::vector<uint64_t> first(copies);
        expect(view.point_count == copies &&
                   cudaMemcpyAsync(matches.data(), view.match_counts, copies * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream.value) == cudaSuccess &&
                   cudaMemcpyAsync(first.data(), view.first_regions, copies * sizeof(uint64_t),
                                   cudaMemcpyDeviceToHost, stream.value) == cudaSuccess &&
                   cudaStreamSynchronize(stream.value) == cudaSuccess,
               label + " classification lease read");
        for (uint64_t i = 0; i < copies; ++i)
            expect(matches[i] == uint32_t(hit) && (!hit || first[i] == 0),
                   label + " prepared classification Point " + std::to_string(i));
        check(lease.release(&d), d);
        auto reduction = descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
        reduction.spatial = request;
        reduction.producer_stream = reinterpret_cast<CUstream>(stream.value);
        reduction.expected_point_identity = info(c, p).identity;
        auto accumulator = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
        accumulator.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
        reduction.accumulators = &accumulator; reduction.accumulator_count = 1;
        reduction.accumulators_bytes = sizeof(accumulator);
        check(cugeo_geometry_cuda_context_cuda_identity(c.get(), &reduction.cuda_context, &reduction.device_ordinal, &d), d);
        raw = nullptr;
        check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(c.get(), p.get(), index.get(), &reduction, &raw, nullptr,
                                                         nullptr, &d), d);
        result reduced(raw);
        uint64_t region = UINT64_MAX, valid_count = UINT64_MAX;
        int64_t value = -1;
        uint8_t valid = 0;
        check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(reduced.get(), &region, &value, &valid_count, &valid,
                                                             1, 1, &d), d);
        expect(region == 0 && valid && value == int64_t(copies * hit) && valid_count == copies * uint64_t(hit),
               label + " prepared reduction");
    }
}
}  // namespace
int main(int argc, char** argv) {
    try {
        expect(argc == 2, "usage: point_region_exact near-boundary.tsv");
        const auto rows = load(argv[1]);
        // One work unit per launch resumes every walk; 32 copies take the
        // cooperative and Point-group walks.
        for (auto const& [work, copies] : {std::pair<uint64_t, uint64_t>{1, 1}, {256, 1}, {256, 32}}) {
            auto options = descriptor<cugeo_geometry_cuda_context_options>();
            options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP; options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
            options.owned_device_bytes = 1ull << 28; options.host_output_bytes = 1ull << 24;
            options.output_rows = 64; options.point_tile = copies == 1 ? 3 : copies;
            options.work_per_launch = work;
            cugeo::geometry::cuda::test::HostAllocator allocator;
            auto callbacks = allocator.callbacks();
            options.device_allocator = &callbacks;
            auto c = create_context(options);
            Stream stream;
            for (const auto& row : rows) {
                try { run(c, allocator, stream, row, work, copies); }
                catch (const std::exception& e) { throw std::runtime_error(row.name + ": " + e.what()); }
            }
            auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
            auto memory = descriptor<cugeo_geometry_cuda_memory_info>();
            check(cugeo_geometry_cuda_context_get_memory_info(c.get(), &memory, &d), d);
            expect(memory.owned_device_bytes == 0, "the context released every geometry, index and result");
        }
        std::cout << "exact Point/Region: " << rows.size()
                  << " near-boundary pairs, six predicates, both orders; 1 Point at work 1 and 256, 32 at 256\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

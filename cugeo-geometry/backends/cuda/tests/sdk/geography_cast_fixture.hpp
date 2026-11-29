// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "distance_pairs_fixture.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include <chrono>
#include <cstdlib>
#include <functional>

namespace geography_cast_fixture {
using namespace distance_test;
inline std::vector<std::optional<std::string>> exported(Fixture& f, cugeo_geometry_cuda_geometry* geometry, uint64_t rows) {
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
    request.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;
    request.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB;
    request.row_count = rows;
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    check(cugeo_geometry_cuda_geometry_export_arrow_device(f.context, geometry, &request, &schema, &array,
                                              nullptr, nullptr, &f.diagnostic), f.diagnostic);
    const auto offsets = download<int64_t>(array.array.buffers[1], rows + 1);
    const auto payload = download<uint8_t>(array.array.buffers[2], offsets.back());
    const auto validity = array.array.buffers[0]
        ? download<uint8_t>(array.array.buffers[0], (rows + 7) / 8) : std::vector<uint8_t>((rows + 7) / 8, 255);
    std::vector<std::optional<std::string>> result;
    constexpr char hex[] = "0123456789abcdef";
    for (uint64_t row = 0; row < rows; ++row) {
        result.emplace_back();
        if (!((validity[row / 8] >> (row % 8)) & 1)) continue;
        std::string value;
        for (auto i = offsets[row]; i < offsets[row + 1]; ++i) {
            value += hex[payload[i] >> 4]; value += hex[payload[i] & 15];
        }
        result.back() = std::move(value);
    }
    array.array.release(&array.array); schema.release(&schema);
    return result;
}

// Geography construction is stream-ordered: with its producer stream held
// behind a gate, the call returns without waiting and reads nothing back, and
// `while_pending` (such as releasing the input) runs before the copy may start.
// Under initcheck, whose copies synchronize (contracts/resource-retirement.md),
// the ctest sets CUGEO_GEOMETRY_CUDA_TEST_COPY_SYNCHRONIZES=1 and the stream stays open.
inline Geometry normalize(Fixture& f, cugeo_geometry_cuda_geometry* geometry, int srid,
                          const std::function<void()>& while_pending = {}) {
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_relabel_desc>();
    request.identity.hi = 901; request.identity.lo = 902; request.identity.srid = srid;
    request.cuda_context = f.native; request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    Geometry result;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    const bool gated = std::getenv("CUGEO_GEOMETRY_CUDA_TEST_COPY_SYNCHRONIZES") == nullptr;
    if (gated) {
        // Under lazy module loading a kernel's first launch may synchronize
        // the context, which a held gate would stall; an ungated construction
        // of the same storage loads the kernels first.
        Geometry loaded;
        check(cugeo_geometry_cuda_geometry_to_geography_device(f.context, geometry, &request, &loaded.value,
                                                  nullptr, &f.diagnostic), f.diagnostic);
        cuda(cudaStreamSynchronize(f.stream), "kernels loaded");
    }
    {
        cugeo::geometry::cuda::test_support::StreamGate gate(std::chrono::seconds(20));
        if (gated) {
            expect(gate.hold(f.stream) == cudaSuccess, "hold the producer stream");
            expect(gate.wait_entered(), "producer stream gate reached");
        }
        check(cugeo_geometry_cuda_geometry_to_geography_device(f.context, geometry, &request, &result.value,
                                                  &stats, &f.diagnostic), f.diagnostic);
        expect(!gated || (gate.held() && !gate.expired()),
               "geography construction returned while its producer stream was held");
        expect(stats.d2h_bytes == 0 && stats.scalar_reads == 0,
               "geography construction reads nothing back");
        if (while_pending) while_pending();
    }
    auto info = descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(f.context, result.value, &info, &f.diagnostic), f.diagnostic);
    expect(info.identity.hi == 901 && info.identity.lo == 902 && info.identity.srid == srid &&
               info.identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,
           "explicit normalized owner identity");
    return result;
}

}

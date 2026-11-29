// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host latency of the blocking gather through publication, with release and
// input-model verification outside timing. Five warmups precede per-call raw
// samples (--samples sets their count). Total rows are shared among the sources;
// --smoke uses one small case per storage kind. Run under gpu_run --exclusive
// --quiet.
#include "tests/sdk/geometry_gather_fixture.hpp"

#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <numeric>

using namespace gather_fixture;

namespace {
void bench(uint64_t total, uint32_t source_count, bool point, bool mixed, int samples) {
    Fixture f(UINT64_C(2) << 30);
    std::vector<Handle> owned;
    std::vector<cugeo_geometry_cuda_geometry*> handles;
    std::vector<LogicalRow> expected;
    std::vector<uint64_t> rows(total);
    std::vector<uint32_t> sources(total);
    std::vector<std::vector<LogicalRow>> input(source_count);
    for (uint64_t i = 0; i < total; ++i) {
        auto row = point || (mixed && i % source_count % 2 == 0)
            ? LogicalRow{CUGEO_GEOMETRY_CUDA_NONEMPTY, 1, CUGEO_GEOMETRY_CUDA_XY, {{Sequence{Vertex{double(i), -double(i), 0, 0}}}}}
            : polygon();
        if (row.family == 3)
            for (auto& vertex : row.parts[0][0]) vertex[0] += double(i) * 4;
        input[i % source_count].push_back(std::move(row));
    }
    for (uint32_t s = 0; s < source_count; ++s) {
        owned.push_back(upload(f, input[s], point || (mixed && s % 2 == 0)));
        handles.push_back(owned.back().value);
    }
    // Reverse order with duplicates and omitted input rows, independent of source count.
    for (uint64_t i = 0; i < total; ++i) {
        const auto selected = total - 1 - ((i + i / 7) % total);
        sources[i] = selected % source_count;
        rows[i] = selected / source_count;
        expected.push_back(input[sources[i]][rows[i]]);
    }
    Selection selection(f, rows, source_count == 1 ? std::vector<uint32_t>{} : sources);
    if (mixed) selection.desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
    std::vector<double> ms;
    double first_call_ms = 0;
    Handle out;
    for (int i = -6; i < samples; ++i) {
        cugeo_geometry_cuda_geometry_release(out.value); out.value = nullptr;
        const auto start = std::chrono::steady_clock::now();
        const auto status = cugeo_geometry_cuda_geometry_gather_device(f.context, handles.data(), source_count,
            &selection.desc, &out.value, nullptr, &f.diagnostic);
        const auto stop = std::chrono::steady_clock::now();
        check(status, f.diagnostic);
        const auto elapsed = std::chrono::duration<double, std::milli>(stop - start).count();
        if (i == -6) first_call_ms = elapsed;
        if (i >= 0) ms.push_back(elapsed);
    }
    if (!point) compare(f, out.value, expected);
    else {
        auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
        cugeo_geometry_cuda_device_lease* lease{};
        check(cugeo_geometry_cuda_geometry_borrow_storage_device(out.value, reinterpret_cast<CUstream>(f.stream),
                                                   &view, &lease, &f.diagnostic), f.diagnostic);
        checked(cudaStreamSynchronize(f.stream), "Point view ready");
        const Column model(expected, true);
        std::vector<double> coordinates(model.coordinates.size());
        std::vector<uint8_t> states(total), dims(total);
        checked(cudaMemcpy(coordinates.data(), view.geometry.coordinates, coordinates.size() * 8,
                           cudaMemcpyDeviceToHost), "Point coordinates");
        checked(cudaMemcpy(states.data(), view.geometry.states, total, cudaMemcpyDeviceToHost), "states");
        checked(cudaMemcpy(dims.data(), view.geometry.dimensions, total, cudaMemcpyDeviceToHost), "axes");
        const auto meta = info(f, out.value);
        expect(view.geometry.kind == CUGEO_GEOMETRY_CUDA_POINT && view.geometry.rows == total &&
               meta.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT && meta.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY &&
               states == model.states && dims == model.dimensions &&
               std::memcmp(coordinates.data(), model.coordinates.data(), coordinates.size() * 8) == 0,
               "uniform Point input model");
        check(cugeo_geometry_cuda_device_lease_release(lease, &f.diagnostic), f.diagnostic);
    }
    auto sorted = ms; std::sort(sorted.begin(), sorted.end());
    const auto median = (sorted[(sorted.size() - 1)/2] + sorted[sorted.size()/2]) / 2;
    const auto p95 = sorted[static_cast<size_t>(std::ceil(0.95 * sorted.size())) - 1];
    std::printf("{\"kind\":\"%s\",\"rows\":%llu,\"sources\":%u,\"first_call_ms\":%.9f,\"warmups\":5,\"samples\":%d,\"median_ms\":%.9f,"
                "\"p95_ms\":%.9f,\"min_ms\":%.9f,\"max_ms\":%.9f,\"raw_ms\":[",
                mixed ? "mixed" : point ? "point" : "region", (unsigned long long)total,
                source_count, first_call_ms, samples, median, p95, sorted.front(), sorted.back());
    for (size_t i = 0; i < ms.size(); ++i) std::printf("%s%.9f", i ? "," : "", ms[i]);
    std::puts("]}"); std::fflush(stdout);
}
}  // namespace
int main(int argc, char** argv) {
    try {
        bool smoke = false, mixed = false;
        int samples = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--smoke" && !smoke && !mixed) smoke = true;
            else if (arg == "--mixed" && !mixed && !smoke) mixed = true;
            else if (arg == "--samples" && !samples && i + 1 < argc) {
                const std::string value(argv[++i]);
                const auto parsed = std::from_chars(value.data(), value.data() + value.size(), samples);
                if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || samples <= 0)
                    throw std::runtime_error("--samples requires a positive int");
            } else throw std::runtime_error("expected --smoke, --mixed or --samples N");
        }
        if (!samples) samples = smoke ? 1 : 31;
        auto build = descriptor<cugeo_geometry_cuda_build_info_t>();
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_build_info(CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP, &build, &diagnostic), diagnostic);
        expect(build.build_contract_json != nullptr, "SDK build identity missing");
        std::fprintf(stderr, "{\"sdk_build\":%s}\n", build.build_contract_json);
        for (const auto rows : smoke ? std::vector<uint64_t>{1024} :
                                      std::vector<uint64_t>{1024, 65536, 1048576})
            for (const auto sources : smoke ? std::vector<uint32_t>{8} :
                                             std::vector<uint32_t>{1, 8, 64}) {
                if (mixed) {
                    if (sources > 1) bench(rows, sources, false, true, samples);
                } else for (bool point : {true, false}) bench(rows, sources, point, false, samples);
            }
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}

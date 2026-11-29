// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda_stats of cugeo_geometry_cuda_evaluate_region_pairs_device against an independent
// count: the preparation faults interposer (launch_tally.h) names every
// kernel the call launches and sees every device-to-host copy it makes.
// kernel_launches must equal the launches outside CCCL and d2h_bytes the
// bytes copied, for ST_Intersects and ST_Contains over one index on both
// sides, and for calls that fail when the runtime rejects the first launch
// of a classification, topology, selection, gather, refinement or scatter
// kernel. primitive_calls counts CUB calls, which the tally sees only as
// CCCL kernels: it is nonzero exactly when CCCL kernels ran, and at most
// their number. scalar_reads is not compared: one synchronized read may
// copy several spans.

#include "region_pair_cursor_fixture.hpp"
#include "../preparation/launch_tally.h"

#include "cugeo/geometry/cuda/cuda_interop/geometry_operations.h"

#include <cuda_runtime_api.h>

#include <memory>

using namespace region_pair_fixture;

namespace {

std::string failures;
uint64_t compared = 0;

// Every counter of every call is compared, so one run shows each that differs.
void compare(const std::string& call, const cugeo_geometry_cuda_stats& stats, const LaunchCounts& seen) {
    ++compared;
    if (stats.kernel_launches != seen.custom)
        failures += call + ": kernel_launches " + std::to_string(stats.kernel_launches) +
                    ", observed " + std::to_string(seen.custom) + "\n";
    if (stats.d2h_bytes != seen.read_bytes)
        failures += call + ": d2h_bytes " + std::to_string(stats.d2h_bytes) + ", observed " +
                    std::to_string(seen.read_bytes) + "\n";
    if (seen.unnamed || seen.projections)
        failures += call + ": the tally did not classify every launch and copy\n";
    if (bool(stats.primitive_calls) != bool(seen.cccl) || stats.primitive_calls > seen.cccl)
        failures += call + ": primitive_calls " + std::to_string(stats.primitive_calls) +
                    " against " + std::to_string(seen.cccl) + " CCCL kernels\n";
}

void driver(CUresult status, const char* operation) {
    if (status != CUDA_SUCCESS) fail(std::string(operation) + " failed");
}

// Squares in rows of 64, each overlapping its neighbours, and a NULL and an
// EMPTY row, so a call classifies, refines and leaves pairs unrefined.
std::vector<Row> squares(uint64_t rows) {
    std::vector<Row> out;
    for (uint64_t i = 0; i < rows; ++i) {
        const double x = double(i % 64), y = double(i / 64);
        out.push_back(polygon(rectangle(x, y, x + 1.5, y + 1.5)));
    }
    out.push_back(null_polygon());
    out.push_back(empty_polygon());
    return out;
}

struct Maps {
    CUcontext native = nullptr, previous = nullptr;
    int32_t ordinal = 0;
    CUstream producer = nullptr;
    CUdeviceptr rows = 0;
    uint64_t count = 0;

    Maps(cugeo_geometry_cuda_context* context, const std::vector<uint64_t>& left,
         const std::vector<uint64_t>& right)
        : count(left.size()) {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &diagnostic), diagnostic,
             "context identity");
        driver(cuCtxGetCurrent(&previous), "current context");
        driver(cuCtxSetCurrent(native), "bind context");
        driver(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING), "producer stream");
        driver(cuMemAlloc(&rows, 16 * count), "map alloc");
        driver(cuMemcpyHtoD(rows, left.data(), 8 * count), "left map upload");
        driver(cuMemcpyHtoD(rows + 8 * count, right.data(), 8 * count), "right map upload");
    }
    Maps(const Maps&) = delete;
    Maps& operator=(const Maps&) = delete;
    ~Maps() {
        cuMemFree(rows);
        cuStreamDestroy(producer);
        cuCtxSetCurrent(previous);
    }

    cugeo_geometry_cuda_cuda_region_pairs_desc request(cugeo_geometry_cuda_operation operation) const {
        auto out = descriptor<cugeo_geometry_cuda_cuda_region_pairs_desc>();
        out.operation = operation;
        out.count = count;
        out.left_rows = reinterpret_cast<const uint64_t*>(rows);
        out.right_rows = reinterpret_cast<const uint64_t*>(rows + 8 * count);
        out.left_rows_bytes = out.right_rows_bytes = 8 * count;
        out.cuda_context = native;
        out.producer_stream = producer;
        out.device_ordinal = ordinal;
        return out;
    }
};

// The fixture's context with an output row budget above this test's pairs.
cugeo_geometry_cuda_context* context() {
    cugeo_geometry_cuda_context* out = nullptr;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.owned_device_bytes = 1ull << 30;
    options.host_output_bytes = 1ull << 24;
    options.output_rows = 1 << 12;
    options.point_tile = 3;
    options.work_per_launch = 2;
    call(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &out, &diagnostic), diagnostic, "context create");
    return out;
}

// One tallied call; `kernel`, when set, names the kernel whose first launch
// the runtime rejects, and the call must then fail.
void evaluate(const std::string& call, const Handles& handles, const Maps& maps,
              cugeo_geometry_cuda_operation operation, const char* kernel = nullptr) {
    const auto in = maps.request(operation);
    cugeo_geometry_cuda_result* result = nullptr;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    std::unique_ptr<preparation_test::LaunchFailure> failure;
    if (kernel)
        failure = std::make_unique<preparation_test::LaunchFailure>(kernel,
                                                                    cudaErrorLaunchOutOfResources);
    preparation_test::LaunchTally tally;
    const auto status = cugeo_geometry_cuda_evaluate_region_pairs_device(handles.context, handles.index,
                                                           handles.index, &in, &result, &stats,
                                                           &diagnostic);
    const auto seen = tally.finish();
    if (kernel) {
        expect(failure->fired(), call + ": no launch of " + kernel + " was rejected");
        expect(status != CUGEO_GEOMETRY_CUDA_SUCCESS && !result, call + ": the call did not fail");
    } else {
        ::call(status, diagnostic, call.c_str());
        cugeo_geometry_cuda_result_release(result);
    }
    expect(seen.custom && (kernel || seen.cccl), call + ": the tally saw no custom or CCCL launch");
    compare(call, stats, seen);
}

void run() {
    const HostRegions rows(squares(1024));
    Handles handles;
    handles.context = context();
    upload_and_prepare(handles, rows);
    std::vector<uint64_t> left, right;
    for (uint64_t i = 0; i < rows.rows.size(); ++i) {
        left.push_back(i);
        right.push_back(i);
        left.push_back(i);
        right.push_back((i + 1) % rows.rows.size());
    }
    left.push_back(UINT64_MAX);
    right.push_back(0);
    const Maps maps(handles.context, left, right);

    evaluate("ST_Intersects", handles, maps, CUGEO_GEOMETRY_CUDA_INTERSECTS);
    evaluate("ST_Contains", handles, maps, CUGEO_GEOMETRY_CUDA_CONTAINS);
    // Mangled names: the evaluator's own kernels sit in an anonymous
    // namespace, so their names carry their length.
    const std::pair<cugeo_geometry_cuda_operation, const char*> rejected[] = {
        {CUGEO_GEOMETRY_CUDA_INTERSECTS, "8classify"},
        {CUGEO_GEOMETRY_CUDA_INTERSECTS, "DeviceSegmentedReduceKernel"},
        {CUGEO_GEOMETRY_CUDA_INTERSECTS, "block_boxes"},
        {CUGEO_GEOMETRY_CUDA_INTERSECTS, "DeviceSelectSweepKernel"},
        {CUGEO_GEOMETRY_CUDA_INTERSECTS, "6gather"},
        {CUGEO_GEOMETRY_CUDA_CONTAINS, "verdicts"},
        {CUGEO_GEOMETRY_CUDA_INTERSECTS, "7scatter"},
    };
    for (const auto& [operation, kernel] : rejected)
        evaluate(std::string("failing ") + kernel, handles, maps, operation, kernel);

    if (!failures.empty()) throw std::runtime_error(failures);
    std::cout << "{\"passed\":true,\"calls\":" << compared << "}\n";
}

}  // namespace

int main() {
    try {
        run();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Retained ST_UnaryUnion answers are in the fixture directory argument
// (tests/geometry/fixtures).
#include "tests/geometry/unary_union_rows.hpp"
#include "tests/support/cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include "../../examples/sample_data.h"

#include <cuda.h>

#include <chrono>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace ur = unary_union_rows;
namespace uf = unary_union_fixture;

void expect(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

// A context, and producer and consumer streams on its CUDA context, which
// this owner retains so the streams outlive a context released early.
struct Device {
    cugeo::geometry::cuda::context context = cugeo::geometry::cuda::create_context(sample_options());
    CUcontext cuda = nullptr;
    CUdevice device = 0;
    int32_t ordinal = 0;
    CUstream producer = nullptr, consumer = nullptr;
    Device() {
        auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        ur::check(cugeo_geometry_cuda_context_cuda_identity(context.get(), &cuda, &ordinal, &diagnostic),
                  diagnostic, "context identity");
        CUcontext primary = nullptr;
        ur::driver(cuDeviceGet(&device, ordinal), "device");
        ur::driver(cuDevicePrimaryCtxRetain(&primary, device), "retain primary context");
        expect(primary == cuda, "SETUP the context runs on the primary context");
        ur::driver(cuCtxPushCurrent(cuda), "push context");
        ur::driver(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING), "producer stream");
        ur::driver(cuStreamCreate(&consumer, CU_STREAM_NON_BLOCKING), "consumer stream");
    }
    ~Device() {
        cuStreamDestroy(producer);
        cuStreamDestroy(consumer);
        CUcontext popped = nullptr;
        cuCtxPopCurrent(&popped);
        cuDevicePrimaryCtxRelease(device);
    }
};

struct Derived {
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    cugeo_geometry_cuda_diagnostic diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo::geometry::cuda::geometry geometry;
};

cugeo_geometry_cuda_geometry_identity output_identity(int32_t srid) {
    return {1167, 1, 1167, 1, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, srid};
}

// The derivation of `input`; `selected` (one byte per row) is written on the
// producer stream the call waits for. `edit` adjusts the request.
template <class Edit>
Derived derive(Device& d, const cugeo::geometry::cuda::geometry& input, int32_t srid,
               const std::vector<uint8_t>& selected, Edit edit) {
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
    request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_UNARY_UNION;
    request.identity = output_identity(srid);
    request.cuda_context = d.cuda;
    request.device_ordinal = d.ordinal;
    request.producer_stream = d.producer;
    CUdeviceptr mask = 0;
    if (!selected.empty()) {
        ur::driver(cuMemAlloc(&mask, selected.size()), "selection allocation");
        ur::driver(cuMemcpyHtoDAsync(mask, selected.data(), selected.size(), d.producer),
                   "selection upload");
        request.selected = reinterpret_cast<const uint8_t*>(mask);
        request.selected_bytes = selected.size();
    }
    edit(request);
    Derived out;
    // Not null: the call clears it before any check.
    cugeo_geometry_cuda_geometry* geometry = reinterpret_cast<cugeo_geometry_cuda_geometry*>(&out);
    out.status = cugeo_geometry_cuda_geometry_derive_device(d.context.get(), input.get(), &request, &geometry,
                                              nullptr, &out.diagnostic);
    expect(out.status ? geometry == nullptr : geometry != nullptr,
           "a failed call publishes no output, a successful one an output");
    out.geometry = cugeo::geometry::cuda::geometry(geometry);
    if (mask) cuMemFree(mask);
    return out;
}

Derived derive(Device& d, const cugeo::geometry::cuda::geometry& input, int32_t srid,
               const std::vector<uint8_t>& selected = {}) {
    return derive(d, input, srid, selected, [](cugeo_geometry_cuda_cuda_geometry_derive_desc&) {});
}

std::string text(const Derived& d) {
    return std::to_string(d.status) + " (" + d.diagnostic.message + ")";
}

void expect_status(const Derived& d, cugeo_geometry_cuda_status status, const std::string& what) {
    expect(d.status == status && d.diagnostic.status == status,
           what + ": expected status " + std::to_string(status) + ", got " + text(d));
}

// Every record as a column of its own; `sampled`, every eighth answer,
// reference error and Z/M record, the first of each included.
void records_alone(Device& d, const ur::Corpus& corpus, bool sampled) {
    unsigned answers = 0, errors = 0, axes = 0, skipped = 0, seen[3] = {};
    for (const auto* o : corpus.all) {
        const auto unsupported =
            uf::bounded_expectation(o->input, true) == uf::Expectation::unsupported;
        const int kind = unsupported ? 0 : o->outcome == uf::Outcome::reference_error ? 1 : 2;
        if (sampled && seen[kind]++ % 8 != 0) {
            ++skipped;
            continue;
        }
        const auto srid = ur::Corpus::srid(*o);
        const auto input = ur::decode(d.context, {corpus.hex.at(o->name)}, srid);
        const auto result = derive(d, input, srid);
        if (unsupported) {
            expect_status(result, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, o->name + " (Z/M axes)");
            ++axes;
        } else if (o->outcome == uf::Outcome::reference_error) {
            expect_status(result, CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED, o->name + " (reference error)");
            ++errors;
        } else {
            expect(!result.status, o->name + ": " + text(result));
            const auto info = cugeo::geometry::cuda::info(d.context, result.geometry);
            expect(info.rows == 1 && info.kind == CUGEO_GEOMETRY_CUDA_REGION && info.identity.srid == srid &&
                       info.identity.hi == 1167,
                   o->name + ": output rows, kind and identity");
            ur::expect_answer(*o, ur::read(result.geometry.get(), d.consumer, srid)[0], srid,
                              "alone");
            ++answers;
        }
    }
    expect(answers + errors + axes + skipped == corpus.all.size() && answers && errors && axes,
           "every record ran");
    std::cout << "records alone: " << answers << " answers, " << errors
              << " CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED, " << axes << " Z/M refusals, " << skipped
              << " sampled out PASS\n";
}

// The answered records twice, permuted around a NULL row, decoded and as WKB
// storage, every row and then every third row selected.
void columns(Device& d, const ur::Corpus& corpus) {
    const auto column = ur::answered_column(corpus);
    const auto hex = column.hex(corpus);
    std::vector<uint8_t> thirds(column.rows.size());
    for (size_t r = 0; r < thirds.size(); ++r) thirds[r] = r % 3 == 0;
    const cugeo::geometry::cuda::geometry inputs[] = {ur::decode(d.context, hex, 0),
                                             ur::wkb_storage(d.context, hex, 0, d.cuda, d.producer)};
    const std::vector<uint8_t> masks[] = {{}, thirds};
    for (const auto& input : inputs)
        for (const auto& mask : masks) {
            const auto result = derive(d, input, 0, mask);
            expect(!result.status, "column: " + text(result));
            ur::expect_rows(column, mask, ur::read(result.geometry.get(), d.consumer, 0), "column");
        }
    std::cout << "columns: " << column.rows.size()
              << " rows decoded and WKB-stored, all and every third selected PASS\n";
}

// Every record of SRID 0 in one column; selecting only the answered rows
// suppresses the error and Z/M rows.
void suppression(Device& d, const ur::Corpus& corpus) {
    ur::Column column;
    std::vector<uint8_t> mask;
    for (const auto* o : corpus.all)
        if (ur::Corpus::srid(*o) == 0) {
            column.rows.push_back(o->input.null ? nullptr : o);
            mask.push_back(ur::Corpus::answered(*o));
        }
    const auto input = ur::decode(d.context, column.hex(corpus), 0);
    expect_status(derive(d, input, 0), CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "unselected column");
    const auto result = derive(d, input, 0, mask);
    expect(!result.status, "suppressed column: " + text(result));
    ur::expect_rows(column, mask, ur::read(result.geometry.get(), d.consumer, 0), "suppressed");
    std::cout << "suppression: " << column.rows.size() << " rows PASS\n";
}

// The call reads its selection only after the producer stream's pending
// write of it: the write is held behind a gate that opens while the call
// runs, so a call that read it early would see every row unselected.
void producer_order(Device& d, const ur::Corpus& corpus) {
    const auto column = ur::answered_column(corpus);
    const auto input = ur::decode(d.context, column.hex(corpus), 0);
    const auto rows = column.rows.size();
    CUdeviceptr mask = 0;
    ur::driver(cuMemAlloc(&mask, rows), "selection allocation");
    ur::driver(cuMemsetD8(mask, 0, rows), "unselected rows");
    cugeo::geometry::cuda::test_support::StreamGate gate(reinterpret_cast<cudaStream_t>(d.producer));
    ur::driver(cuMemsetD8Async(mask, 1, rows, d.producer), "pending selection");
    std::thread opener([&] {
        gate.wait_entered();
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        gate.open();
    });
    const auto result = derive(d, input, 0, {}, [&](auto& r) {
        r.selected = reinterpret_cast<const uint8_t*>(mask);
        r.selected_bytes = rows;
    });
    opener.join();
    cuMemFree(mask);
    expect(gate.entered() && !gate.expired(), "SETUP the gate held the producer stream");
    expect(!result.status, "producer order: " + text(result));
    ur::expect_rows(column, {}, ur::read(result.geometry.get(), d.consumer, 0), "producer order");
    std::cout << "producer order: a selection written behind a held producer stream PASS\n";
}

// Families outside Polygon and MultiPolygon are a capability gap; the
// descriptor's refusals publish nothing.
void refusals(Device& d, const ur::Corpus& corpus) {
    const std::string point = "0101000000000000000000F03F000000000000F03F";
    const std::string line =
        "010200000002000000000000000000000000000000000000000000000000000000000000000000F03F";
    const std::string polygon = corpus.hex.at(ur::answered_column(corpus).rows.front()->name);
    expect_status(derive(d, ur::decode(d.context, {polygon, line}, 0), 0), CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                  "LineString row");
    expect_status(derive(d, ur::decode(d.context, {point}, 0, CUGEO_GEOMETRY_CUDA_POINT), 0), CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                  "Point-layout row");
    const auto input = ur::decode(d.context, {polygon}, 0);
    expect_status(derive(d, input, 0, {}, [](auto& r) { r.distance = 1.0; }),
                  CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "distance");
    expect_status(derive(d, input, 0, {}, [](auto& r) { r.quadrant_segments = 8; }),
                  CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "quadrant segments");
    expect_status(derive(d, input, 0, {}, [](auto& r) { r.operation = 5; }), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                  "operation");
    expect_status(derive(d, input, 4326), CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "SRID");
    const auto unchecked = derive(d, input, 0, {}, [](auto& r) {
        r.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    });
    expect(!unchecked.status, "unchecked output: " + text(unchecked));
    expect_status(derive(d, unchecked.geometry, 0), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                  "VALID output over an unchecked input");
    expect(!derive(d, unchecked.geometry, 0, {}, [](auto& r) {
                r.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
            }).status,
           "unchecked output over an unchecked input");
    std::cout << "refusals: LineString and Point rows, descriptor, SRID and VALID PASS\n";
}

// The output stays readable through its lease after the input, the output
// handle and the context are released.
void lifetime(const ur::Corpus& corpus) {
    const auto column = ur::answered_column(corpus);
    std::vector<uf::Geometry> rows;
    {
        Device d;
        auto input = ur::decode(d.context, column.hex(corpus), 0);
        auto result = derive(d, input, 0);
        expect(!result.status, "lifetime: " + text(result));
        input.reset();
        rows = ur::read(result.geometry.get(), d.consumer, 0, [&] {
            result.geometry.reset();
            d.context.reset();
        });
    }
    ur::expect_rows(column, {}, rows, "after input, handle and context release");
    std::cout << "lifetime: output read after input, handle and context release PASS\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const bool sampled = argc == 3 && std::string(argv[2]) == "--sampled";
        expect(argc == 2 || sampled, "usage: geometry_unary_union <fixtures> [--sampled]");
        const ur::Corpus corpus(argv[1]);
        {
            Device d;
            records_alone(d, corpus, sampled);
            columns(d, corpus);
            suppression(d, corpus);
            refusals(d, corpus);
            producer_order(d, corpus);
        }
        lifetime(corpus);
        std::cout << "geometry unary union PASS\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

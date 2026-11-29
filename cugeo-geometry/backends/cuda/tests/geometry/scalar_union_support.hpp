// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: what the scalar union tests share: a sink that keeps its output
// column, RowStatus and area arrays and counts its allocations, a sink row
// as a unary-union fixture geometry, the reference comparison of one, and a
// workspace that holds its stream at a chosen allocation with a kernel
// queued on live scratch behind the gate.
// Does not own: the fixtures (unary_union_fixture.hpp) or the engine runs.

#include "region_union_harness.hpp"
#include "unary_union_fixture.hpp"
#include "workspace_tracking.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include <future>

namespace scalar_union_support {
namespace uf = unary_union_fixture;
using namespace union_harness;

class Sink final : public TestSink {
  public:
    explicit Sink(uint64_t rows, int32_t srid = 0, bool areas = false)
        : TestSink(rows), statuses_(rows), areas_(areas ? std::vector<double>(rows, NAN) : std::vector<double>{}),
          srid_(srid) {}
    ru::Output allocate(const ru::Totals& totals) override {
        ++allocations;
        output = TestSink::allocate(totals);
        return output;
    }
    uint32_t* row_status(uint64_t) override { return statuses_.data; }
    std::vector<uint32_t> statuses(uint64_t rows) const { return statuses_.host(rows); }
    double* row_areas(uint64_t) override { return areas_.count ? areas_.data : nullptr; }
    std::vector<double> areas(uint64_t rows) const { return areas_.host(rows); }
    int32_t column_srid() const { return srid_; }
    uint64_t allocations = 0;
    ru::Output output{};

  private:
    DeviceArray<uint32_t> statuses_;
    DeviceArray<double> areas_;
    int32_t srid_;
};

uf::Polygon model_polygon(const Polygon& polygon) {
    uf::Polygon result;
    for (const auto& ring : polygon) {
        uf::Ring model;
        for (const auto& p : ring) model.push_back({p.x, p.y, 0, 0});
        result.push_back(std::move(model));
    }
    return result;
}

uf::Geometry snapshot(const Sink& sink, uint64_t row) {
    const auto output = sink.rows();
    std::vector<uint8_t> families(output.size()), dimensions(output.size());
    checked(cudaMemcpy(families.data(), sink.output.families, families.size(),
                        cudaMemcpyDeviceToHost), "paired families");
    checked(cudaMemcpy(dimensions.data(), sink.output.dimensions, dimensions.size(),
                        cudaMemcpyDeviceToHost), "paired dimensions");
    expect(dimensions[row] == CUGEO_GEOMETRY_CUDA_XY, "paired XY output");
    uf::Geometry result;
    result.family = families[row];
    result.srid = sink.column_srid();
    result.null = output[row].first == 0;
    result.empty = output[row].first != 2;
    result.members = int(output[row].second.size());
    if (result.family == 3) {
        expect(output[row].second.size() <= 1, "Polygon output part count");
        result.polygons.push_back(result.empty ? uf::Polygon{} :
                                    model_polygon(output[row].second.front()));
    } else {
        expect(result.family == 6, "paired polygonal family");
        for (const auto& p : output[row].second) {
            uf::Geometry child;
            child.family = 3;
            child.empty = false;
            child.members = 1;
            child.polygons.push_back(model_polygon(p));
            result.children.push_back(std::move(child));
        }
    }
    return result;
}

void check_reference(const uf::Observation& observation, const uf::Geometry& actual,
                     int32_t column_srid) {
    const auto difference = uf::compare_reference(observation.output, actual,
                                                   column_srid, observation.input,
                                                   observation.snap_order);
    expect(difference.empty(), observation.name + ": " + difference);
}

__global__ void use_scratch(unsigned char* data, unsigned char* observed) {
    *observed = *data;
    *data = 0x5a;
}

class HeldWorkspace final : public workspace_tracking::DeviceWorkspace {
  public:
    cugeo::geometry::cuda::test_support::StreamGate* gate = nullptr;
    std::promise<void>* holding = nullptr;
    bool held = false;
    unsigned char* observed = nullptr;
    void* allocate(uint64_t bytes) override {
        if (attempts == fail_at && gate) {
            const auto block = live_block();
            if (block.first) {
                checked(cudaMemsetAsync(block.first, 0x5a, 1, stream), "initialize live scratch witness");
                checked(gate->hold(stream), "hold live operation scratch");
                expect(gate->wait_entered(), "live scratch reaches its stream gate");
                // Instrumentation may wait inside a CUDA submission; another
                // host thread opens the gate without changing stream ordering.
                holding->set_value();
                use_scratch<<<1, 1, 0, stream>>>(static_cast<unsigned char*>(block.first), observed);
                checked(cudaGetLastError(), "gated operation scratch use");
                held = true;
            }
        }
        return workspace_tracking::DeviceWorkspace::allocate(bytes);
    }
};

}  // namespace scalar_union_support

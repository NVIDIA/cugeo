// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "src/geometry/spherical_ring.cuh"
#include "src/io/wkb_vertex.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <vector>

using cugeo_geometry_cuda::geometry::spherical_arc::LonLat;
using namespace cugeo_geometry_cuda::geometry::spherical_ring;

namespace {

struct Probe {
    const char* name;
    LonLat query;
    uint64_t first_ring, rings;
    Location expected;
};

#include "geography-rings/cases.hpp"

struct Query { LonLat point; uint64_t first_ring, rings; bool short_span = false; };
struct EncodedRing { uint64_t first, count; uint32_t dimension; uint8_t order; };

struct EncodedVertices {
    cugeo_geometry_cuda::wkb::VertexSpan span;
    uint64_t size;
    __device__ LonLat operator()(uint64_t row) const {
        double x, y;
        if (span.xy(row, x, y)) return {x, y};
        return {NAN, NAN};
    }
};

__global__ void classify(const Query* queries, size_t count, const uint64_t* ring_offsets,
                         const double* forward, const double* reverse, const uint8_t* bytes,
                         const EncodedRing* encoded, Location* results) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto& q = queries[i];
    const auto* rings = ring_offsets + q.first_ring;
    results[3*i] = locate_polygon(q.point,forward,rings,q.rings);
    results[3*i+1] = locate_polygon(q.point,reverse,rings,q.rings);
    results[3*i+2] = locate_polygon(q.point, q.rings, [&](uint64_t ring) {
        const auto r = encoded[q.first_ring+ring];
        const auto readable = q.short_span ? r.count - 1 : r.count;
        return EncodedVertices{{bytes, r.first, readable, r.dimension, r.order}, r.count};
    });
}

void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
T* upload(const T* data, size_t count, cudaStream_t stream) {
    T* device = nullptr;
    checked(cudaMallocAsync(&device,count*sizeof(T),stream));
    checked(cudaMemcpyAsync(device,data,count*sizeof(T),cudaMemcpyHostToDevice,stream));
    return device;
}

int run(bool corrupt) {
    const size_t count = std::size(probes);
    if (count == 0) throw std::runtime_error("empty frozen ring corpus");
    std::vector<Query> host_queries;
    for (const auto& p : probes) host_queries.push_back({p.query,p.first_ring,p.rings});
    host_queries.push_back({{0,91},0,1});
    host_queries.push_back({{0,0},0,0});

    std::vector<uint64_t> host_offsets(std::begin(offsets), std::end(offsets));
    std::vector<double> forward(std::begin(coordinates),std::end(coordinates));
    const auto add_ring = [&](double latitude, bool short_span) {
        host_queries.push_back({{.2,.2}, host_offsets.size() - 1, 1, short_span});
        for (const LonLat p : {LonLat{0, 0}, LonLat{1, latitude}, LonLat{0, 1}, LonLat{0, 0}})
            forward.insert(forward.end(), {p.lon, p.lat, NAN, INFINITY});
        host_offsets.push_back(forward.size() / 4);
    };
    add_ring(0, true);
    add_ring(91, false);
    for (size_t i = 0; i < forward.size(); i += 4) {
        forward[i+2] = NAN;
        forward[i+3] = INFINITY;
    }
    std::vector<double> reverse = forward;
    for (size_t i = 1; i < host_offsets.size(); ++i) {
        const auto start = host_offsets[i-1], end = host_offsets[i];
        for (uint64_t j = start; j < end; ++j) {
            std::copy_n(forward.data()+4*j,4,reverse.data()+4*(start+end-1-j));
        }
    }

    std::vector<uint8_t> encoded_bytes(3);
    std::vector<EncodedRing> encoded_rings;
    for (size_t i = 1; i < host_offsets.size(); ++i) {
        const auto start = host_offsets[i-1], end = host_offsets[i];
        const uint8_t order = i % 2;
        const auto dimension = static_cast<uint32_t>((i + i / 4) % 4);
        const int axes = dimension == CUGEO_GEOMETRY_CUDA_XY ? 2 : dimension == CUGEO_GEOMETRY_CUDA_XYZM ? 4 : 3;
        encoded_rings.push_back({encoded_bytes.size(), end-start, dimension, order});
        const auto& packed = i % 2 == 0 ? forward : reverse;
        for (uint64_t j = start; j < end; ++j) {
            for (int k = 0; k < axes; ++k) {
                const double coordinate = packed[4*j + k];
                uint64_t bits;
                std::memcpy(&bits, &coordinate, sizeof(bits));
                for (int byte = 0; byte < 8; ++byte)
                    encoded_bytes.push_back(static_cast<uint8_t>(bits >> (8*(order ? byte : 7-byte))));
            }
        }
    }

    cudaStream_t stream = nullptr;
    checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto* query_d = upload(host_queries.data(),host_queries.size(),stream);
    auto* offsets_d = upload(host_offsets.data(),host_offsets.size(),stream);
    auto* forward_d = upload(forward.data(),forward.size(),stream);
    auto* reverse_d = upload(reverse.data(),reverse.size(),stream);
    auto* encoded_d = upload(encoded_rings.data(),encoded_rings.size(),stream);
    auto* bytes_d = upload(encoded_bytes.data(),encoded_bytes.size(),stream);
    std::vector<Location> host_results(3*host_queries.size());
    Location* results_d = nullptr;
    checked(cudaMallocAsync(&results_d,host_results.size()*sizeof(Location),stream));
    classify<<<(host_queries.size()+63)/64,64,0,stream>>>(
        query_d,host_queries.size(),offsets_d,forward_d,reverse_d,bytes_d,encoded_d,results_d);
    checked(cudaGetLastError());
    checked(cudaMemcpyAsync(host_results.data(),results_d,host_results.size()*sizeof(Location),
                            cudaMemcpyDeviceToHost,stream));
    checked(cudaFreeAsync(results_d,stream));
    checked(cudaFreeAsync(bytes_d,stream));
    checked(cudaFreeAsync(encoded_d,stream));
    checked(cudaFreeAsync(reverse_d,stream));
    checked(cudaFreeAsync(forward_d,stream));
    checked(cudaFreeAsync(offsets_d,stream));
    checked(cudaFreeAsync(query_d,stream));
    checked(cudaStreamSynchronize(stream));
    checked(cudaStreamDestroy(stream));

    int failures = 0;
    for (size_t i = 0; i < host_queries.size(); ++i) {
        auto expected = i < count ? probes[i].expected : Location::invalid;
        if (corrupt && i == 0) expected = Location::invalid;
        for (size_t order = 0; order < 3; ++order) {
            const auto got = host_results[3*i+order];
            if (host_queries[i].short_span && order < 2) continue;
            if (got == expected) continue;
            const char* name = i < count ? probes[i].name : "invalid-arguments";
            std::fprintf(stderr,"%s order=%zu expected=%d got=%d\n",name,order,int(expected),int(got));
            ++failures;
        }
    }
    std::printf("%zu frozen polygons, %zu GPU evaluations, %d failures\n",
                count,host_results.size(),failures);
    return failures != 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc > 1 && std::string_view(argv[1]) == "--corrupt-expected");
    } catch (const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        return 2;
    }
}

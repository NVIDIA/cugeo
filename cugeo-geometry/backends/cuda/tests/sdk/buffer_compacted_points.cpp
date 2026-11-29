// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda_geometry_derive_device BUFFER over the WKB Point column of 4096 rows
// cugeo_geometry_cuda_geometry_construct_device builds, with a one-row `selected`, which
// compacts the operand to that row. A selected POINT(Infinity 0) is refused
// CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming its row (contracts/geometry-functions.md); a
// selected finite Point at the last row derives its circle: one closed ring
// of 4 * quadrant_segments + 1 vertices, each at `distance` from the Point
// (to 1e-12 relative), and every unselected row is NULL. The context's
// allocator fences every allocation, so a read past one faults.
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + what);
}

template <class T>
T descriptor() {
    T value{};
    value.struct_size = sizeof(value);
    return value;
}

void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic) {
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
        throw std::runtime_error(std::to_string(status) + ": " + diagnostic.message);
}

cugeo_geometry_cuda_geometry_identity identity(std::uint64_t value) {
    cugeo_geometry_cuda_geometry_identity result{};
    result.hi = result.assurance_hi = value;
    result.lo = result.assurance_lo = value + 1;
    result.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    result.srid = 0;
    return result;
}

template <class T>
std::vector<T> download(const void* pointer, std::size_t bytes) {
    std::vector<T> host(bytes / sizeof(T));
    if (!host.empty())
        cuda(cudaMemcpy(host.data(), pointer, host.size() * sizeof(T), cudaMemcpyDeviceToHost),
             "download");
    return host;
}

constexpr std::uint64_t kRows = 4096;
constexpr std::uint64_t kInfinite = 7, kFinite = kRows - 1;
constexpr double kDistance = 0.5;
constexpr std::uint32_t kQuadrantSegments = 8;

double x_of(std::uint64_t row) { return double(row); }
double y_of(std::uint64_t row) { return 0.25 * double(row % 64); }

// Each context allocation ends where its own VMM mapping ends, and the
// mapping is followed by reserved, unmapped address space, so a read past
// any allocation faults whatever the placement of the others.
struct Mapping {
    CUdeviceptr base;
    std::size_t mapped;
};
std::mutex mappings_lock;
std::map<void*, Mapping> mappings;
constexpr std::size_t kUnmappedTail = std::size_t(1) << 26;

void driver(CUresult status, const char* what) {
    if (status != CUDA_SUCCESS) throw std::runtime_error(std::string("CUDA driver: ") + what);
}

CUmemAllocationProp allocation_prop() {
    CUdevice device{};
    driver(cuCtxGetDevice(&device), "device");
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    return prop;
}

cugeo_geometry_cuda_status allocate(void*, std::uint64_t bytes, std::uint64_t alignment, CUstream_st*, void** out) {
    try {
        const auto prop = allocation_prop();
        std::size_t granularity = 0;
        driver(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
               "granularity");
        const std::size_t used = (std::max<std::uint64_t>(bytes, 1) + alignment - 1) / alignment * alignment;
        const std::size_t mapped = (used + granularity - 1) / granularity * granularity;
        CUdeviceptr base{};
        driver(cuMemAddressReserve(&base, mapped + kUnmappedTail, granularity, 0, 0), "reserve");
        CUmemGenericAllocationHandle handle{};
        driver(cuMemCreate(&handle, mapped, &prop, 0), "create");
        driver(cuMemMap(base, mapped, 0, handle, 0), "map");
        driver(cuMemRelease(handle), "release handle");
        CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        driver(cuMemSetAccess(base, mapped, &access, 1), "access");
        *out = reinterpret_cast<void*>(base + mapped - used);
        const std::lock_guard<std::mutex> lock(mappings_lock);
        mappings[*out] = {base, mapped};
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << "allocate: " << e.what() << "\n";
        return CUGEO_GEOMETRY_CUDA_CAPACITY;
    }
}

// Waits for the stream: the provider calls this before its work on the
// memory has finished.
void deallocate(void*, void* pointer, std::uint64_t, std::uint64_t, CUstream_st* stream) {
    Mapping mapping{};
    {
        const std::lock_guard<std::mutex> lock(mappings_lock);
        const auto it = mappings.find(pointer);
        if (it == mappings.end()) std::abort();
        mapping = it->second;
        mappings.erase(it);
    }
    if (cuStreamSynchronize(stream) != CUDA_SUCCESS || cuMemUnmap(mapping.base, mapping.mapped) != CUDA_SUCCESS ||
        cuMemAddressFree(mapping.base, mapping.mapped + kUnmappedTail) != CUDA_SUCCESS)
        std::abort();
}

struct Fixture {
    cugeo_geometry_cuda_context* context{};
    CUcontext native{};
    int32_t ordinal{};
    cudaStream_t stream{};
    cugeo_geometry_cuda_diagnostic diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry* column{};

    Fixture() {
        auto options = descriptor<cugeo_geometry_cuda_context_options>();
        options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = UINT64_C(1) << 30;
        options.host_output_bytes = UINT64_C(1) << 24;
        options.output_rows = UINT64_C(1) << 20;
        options.point_tile = 128;
        options.work_per_launch = 128;
        auto allocator = descriptor<cugeo_geometry_cuda_device_allocator>();
        allocator.allocate = allocate;
        allocator.deallocate = deallocate;
        options.device_allocator = &allocator;
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &context, &diagnostic), diagnostic);
        check(cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &diagnostic), diagnostic);
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");

        std::vector<double> x(kRows), y(kRows);
        for (std::uint64_t row = 0; row < kRows; ++row) {
            x[row] = row == kInfinite ? std::numeric_limits<double>::infinity() : x_of(row);
            y[row] = row == kInfinite ? 0 : y_of(row);
        }
        void* device_xy = nullptr;
        cuda(cudaMalloc(&device_xy, 2 * kRows * 8), "malloc");
        cuda(cudaMemcpyAsync(device_xy, x.data(), kRows * 8, cudaMemcpyHostToDevice, stream), "upload x");
        cuda(cudaMemcpyAsync(static_cast<double*>(device_xy) + kRows, y.data(), kRows * 8,
                             cudaMemcpyHostToDevice, stream),
             "upload y");
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_construct_desc>();
        request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT;
        request.rows = kRows;
        for (int k = 0; k < 2; ++k) {
            auto& ordinate = request.ordinates[k];
            ordinate = descriptor<cugeo_geometry_cuda_cuda_float64_column_desc>();
            ordinate.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
            ordinate.length = kRows;
            ordinate.values_bytes = kRows * 8;
            ordinate.values = static_cast<const double*>(device_xy) + k * kRows;
        }
        request.identity = identity(100);
        request.cuda_context = native;
        request.producer_stream = reinterpret_cast<CUstream>(stream);
        request.device_ordinal = ordinal;
        const auto status = cugeo_geometry_cuda_geometry_construct_device(context, &request, &column, nullptr, &diagnostic);
        cuda(cudaFree(device_xy), "free");
        check(status, diagnostic);
    }
    ~Fixture() {
        cugeo_geometry_cuda_geometry_release(column);
        cudaStreamDestroy(stream);
        cugeo_geometry_cuda_context_release(context);
    }
    Fixture(const Fixture&) = delete;

    // The buffer of the column with only `row` selected; `derived` is null
    // unless the call succeeds.
    cugeo_geometry_cuda_status buffer(std::uint64_t row, cugeo_geometry_cuda_geometry*& derived) {
        std::vector<std::uint8_t> selected(kRows, 0);
        selected[row] = 1;
        void* device_selected = nullptr;
        cuda(cudaMalloc(&device_selected, kRows), "malloc");
        cuda(cudaMemcpyAsync(device_selected, selected.data(), kRows, cudaMemcpyHostToDevice, stream),
             "upload selection");
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
        request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER;
        request.distance = kDistance;
        request.quadrant_segments = kQuadrantSegments;
        request.identity = identity(200);
        request.cuda_context = native;
        request.device_ordinal = ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(stream);
        request.selected = static_cast<const std::uint8_t*>(device_selected);
        request.selected_bytes = kRows;
        derived = nullptr;
        const auto status =
            cugeo_geometry_cuda_geometry_derive_device(context, column, &request, &derived, nullptr, &diagnostic);
        cuda(cudaFree(device_selected), "free");
        return status;
    }
};

void refuses_infinite(Fixture& f) {
    cugeo_geometry_cuda_geometry* derived = nullptr;
    const auto status = f.buffer(kInfinite, derived);
    cugeo_geometry_cuda_geometry_release(derived);
    expect(status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "selected POINT(Infinity 0): status " + std::to_string(status) +
                                            " " + f.diagnostic.message);
    const auto names = "buffer of row " + std::to_string(kInfinite) + ": ";
    expect(std::string(f.diagnostic.message).rfind(names, 0) == 0,
           "selected POINT(Infinity 0): '" + std::string(f.diagnostic.message) + "' does not name row " +
               std::to_string(kInfinite));
}

void answers_finite(Fixture& f) {
    cugeo_geometry_cuda_geometry* derived = nullptr;
    check(f.buffer(kFinite, derived), f.diagnostic);
    auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo_geometry_cuda_device_lease* lease{};
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(derived, reinterpret_cast<CUstream>(f.stream), &view, &lease,
                                               &f.diagnostic),
          f.diagnostic);
    cuda(cudaStreamSynchronize(f.stream), "sync");
    const auto& g = view.geometry;
    const auto states = download<std::uint8_t>(g.states, g.states_bytes);
    const auto row_parts = download<std::uint64_t>(g.row_parts, g.row_parts_bytes);
    const auto part_rings = download<std::uint64_t>(g.part_rings, g.part_rings_bytes);
    const auto ring_coordinates = download<std::uint64_t>(g.ring_coordinates, g.ring_coordinates_bytes);
    const auto coordinates = download<double>(g.coordinates, g.coordinates_bytes);
    check(cugeo_geometry_cuda_device_lease_release(lease, &f.diagnostic), f.diagnostic);
    cugeo_geometry_cuda_geometry_release(derived);

    expect(g.kind == CUGEO_GEOMETRY_CUDA_REGION && states.size() == kRows, "finite Point: a region column of every row");
    for (std::uint64_t row = 0; row < kRows; ++row)
        expect(states[row] == (row == kFinite ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_NULL),
               "finite Point: state of row " + std::to_string(row));
    expect(row_parts[kFinite + 1] - row_parts[kFinite] == 1, "finite Point: one part");
    const auto part = row_parts[kFinite];
    expect(part_rings[part + 1] - part_rings[part] == 1, "finite Point: one ring");
    const auto ring = part_rings[part];
    const auto begin = ring_coordinates[ring], end = ring_coordinates[ring + 1];
    expect(end - begin == 4 * kQuadrantSegments + 1, "finite Point: circle vertex count");
    expect(coordinates[4 * begin] == coordinates[4 * (end - 1)] &&
               coordinates[4 * begin + 1] == coordinates[4 * (end - 1) + 1],
           "finite Point: closed ring");
    const double cx = x_of(kFinite), cy = y_of(kFinite);
    for (auto v = begin; v < end; ++v) {
        const double r = std::hypot(coordinates[4 * v] - cx, coordinates[4 * v + 1] - cy);
        expect(std::fabs(r - kDistance) <= 1e-12 * (kDistance + std::fabs(cx) + std::fabs(cy)),
               "finite Point: vertex " + std::to_string(v - begin) + " at " + std::to_string(r) +
                   " from the Point");
    }
}

}  // namespace

int main() {
    try {
        Fixture f;
        int failures = 0;
        for (const auto run : {refuses_infinite, answers_finite}) {
            try {
                run(f);
            } catch (const std::exception& e) {
                std::cerr << "FAIL " << e.what() << "\n";
                ++failures;
            }
        }
        if (failures) return 1;
        std::cout << "buffer compacted points: 2 cases\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}

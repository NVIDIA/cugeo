// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
std::string shortest(double value) {
    char buffer[40];
    for (int precision = 15; precision <= 17; ++precision) {
        std::snprintf(buffer, sizeof buffer, "%.*g", precision, value);
        if (std::strtod(buffer, nullptr) == value) break;
    }
    return buffer;
}
// Coordinates jittered around a city at 1e-7 degrees plus a few ulps, so most
// need 17 significant digits to round-trip.
double coordinate(std::mt19937_64& rng, double base) {
    const double v = base + double(int64_t(rng() % 2000001) - 1000000) * 1e-7;
    return std::nextafter(v, (rng() & 1) ? INFINITY : -INFINITY);
}
std::vector<std::string> points(uint64_t rows) {
    std::mt19937_64 rng(1);
    std::vector<std::string> out;
    out.reserve(rows);
    for (uint64_t i = 0; i < rows; ++i)
        out.push_back("POINT (" + shortest(coordinate(rng, -122.4194155)) + " " + shortest(coordinate(rng, 37.7749295)) + ")");
    return out;
}
std::vector<std::string> polygons(uint64_t rows, int vertices) {
    std::mt19937_64 rng(2);
    std::vector<std::string> out;
    out.reserve(rows);
    for (uint64_t i = 0; i < rows; ++i) {
        const double cx = coordinate(rng, 2.3522219), cy = coordinate(rng, 48.856614);
        std::string first, text = "POLYGON ((";
        for (int k = 0; k < vertices - 1; ++k) {
            const double a = 6.283185307179586 * k / (vertices - 1);
            std::string xy = shortest(cx + 1e-3 * std::cos(a)) + " " + shortest(cy + 1e-3 * std::sin(a));
            if (!k) first = xy;
            text += xy + ", ";
        }
        out.push_back(text + first + "))");
    }
    return out;
}

struct Column {
    uint8_t* chars = nullptr;
    int64_t* offsets = nullptr;
    uint64_t rows = 0, bytes = 0;
    explicit Column(const std::vector<std::string>& values) : rows(values.size()) {
        std::string text;
        std::vector<int64_t> host(rows + 1);
        for (uint64_t i = 0; i < rows; ++i) {
            host[i] = int64_t(text.size());
            text += values[i];
        }
        host[rows] = int64_t(text.size());
        bytes = text.size();
        check(cudaMalloc(&chars, bytes) == cudaSuccess && cudaMalloc(&offsets, (rows + 1) * 8) == cudaSuccess, "alloc");
        check(cudaMemcpy(chars, text.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(offsets, host.data(), (rows + 1) * 8, cudaMemcpyHostToDevice) == cudaSuccess,
              "upload");
    }
    ~Column() {
        cudaFree(chars);
        cudaFree(offsets);
    }
};

double median_ms(cugeo_geometry_cuda_context* context, const Column& column, int runs, cudaStream_t stream) {
    cugeo_geometry_cuda_cuda_wkt_column_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkt_column_desc);
    input.kind = CUGEO_GEOMETRY_CUDA_ANY;
    input.flags = CUGEO_GEOMETRY_CUDA_WKT_OFFSETS_INT64;
    input.rows = column.rows;
    input.chars = column.chars;
    input.chars_bytes = column.bytes;
    input.offsets = column.offsets;
    input.offsets_bytes = (column.rows + 1) * 8;
    input.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    input.identity.hi = input.identity.assurance_hi = 7;
    input.identity.lo = input.identity.assurance_lo = 8;
    input.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(!cugeo_geometry_cuda_context_cuda_identity(context, &input.cuda_context, &input.device_ordinal, &d), d.message);
    input.producer_stream = stream;
    std::vector<double> times;
    for (int run = 0; run < runs + 3; ++run) {
        cugeo_geometry_cuda_geometry* out = nullptr;
        const auto start = std::chrono::steady_clock::now();
        const auto status = cugeo_geometry_cuda_geometry_decode_wkt_device(context, &input, &out, nullptr, &d);
        const auto stop = std::chrono::steady_clock::now();
        if (status) throw std::runtime_error(d.message);
        cugeo_geometry_cuda_geometry_release(out);
        if (run >= 3) times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const uint64_t point_rows = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1000000;
        const uint64_t polygon_rows = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 100000;
        const int runs = argc > 3 ? std::atoi(argv[3]) : 15;
        check(cudaSetDevice(0) == cudaSuccess, "device");
        cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = 4ull << 30;

        options.host_output_bytes = 16ull << 20;
        options.output_rows = 1024;
        options.point_tile = 128;
        options.work_per_launch = 1024;
        cugeo_geometry_cuda_context* context = nullptr;
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(!cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &d), d.message);
        cudaStream_t stream = nullptr;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream");
        {
            const Column column(points(point_rows));
            const double ms = median_ms(context, column, runs, stream);
            std::printf("points   rows=%llu bytes=%llu median_ms=%.3f MB/s=%.1f Mrows/s=%.2f\n",
                        (unsigned long long)column.rows, (unsigned long long)column.bytes, ms, column.bytes / ms / 1e3,
                        column.rows / ms / 1e3);
        }
        {
            const Column column(polygons(polygon_rows, 21));
            const double ms = median_ms(context, column, runs, stream);
            std::printf("polygons rows=%llu vertices=%llu bytes=%llu median_ms=%.3f MB/s=%.1f Mvertices/s=%.2f\n",
                        (unsigned long long)column.rows, (unsigned long long)(column.rows * 21),
                        (unsigned long long)column.bytes, ms, column.bytes / ms / 1e3, column.rows * 21 / ms / 1e3);
        }
        cugeo_geometry_cuda_context_release(context);
        cudaStreamDestroy(stream);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "wkt_read_throughput: %s\n", e.what());
        return 1;
    }
}

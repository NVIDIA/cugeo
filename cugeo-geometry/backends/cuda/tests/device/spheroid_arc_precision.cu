// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "src/geometry/spheroid_arc_precision.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace arc = cugeo_geometry_cuda::geometry::spheroid_arc_precision;
using cugeo_geometry_cuda::geometry::spherical_arc::LonLat;
using cugeo_geometry_cuda::geography::threshold::Ball;
struct Row { LonLat a, b; double fraction; Ball longitude, latitude; double limit; int required; };
struct Output { arc::Coordinate point; unsigned long long available; };

void checked(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
    std::exit(2);
}

// Each thread evaluates one spatial construction and its precision status.
__global__ void evaluate(const Row* rows, Output* out, size_t count) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= count) return;
    const arc::Frame frame(rows[i].a, rows[i].b);
    const auto p = arc::coordinate(frame, rows[i].fraction);
    out[i] = {p, arc::available(p)};
}

bool enclosed(Ball actual, Ball expected, bool longitude) {
    long double high = static_cast<long double>(actual.center.hi) - expected.center.hi;
    if (longitude) high -= 360*std::round(high/360);
    const long double residual = high + actual.center.lo - static_cast<long double>(expected.center.lo);
    return std::fabs(residual) <= static_cast<long double>(actual.error) + expected.error;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ifstream input(argv[1]);
    std::vector<Row> rows;
    std::vector<std::string> names;
    std::string line;
    while (std::getline(input, line)) {
        Row row{};
        std::istringstream fields(line);
        std::string name, field;
        if (!(fields >> name)) return 2;
        double* values[] = {&row.a.lon, &row.a.lat, &row.b.lon, &row.b.lat, &row.fraction,
            &row.longitude.center.hi, &row.longitude.center.lo, &row.longitude.error,
            &row.latitude.center.hi, &row.latitude.center.lo, &row.latitude.error, &row.limit};
        for (double* value : values) {
            if (!(fields >> field)) return 2;
            char* end;
            *value = std::strtod(field.c_str(), &end);
            if (*end) return 2;
        }
        if (!(fields >> row.required) || (row.required < -1 || row.required > 1) || fields >> field) return 2;
        rows.push_back(row);
        names.push_back(name);
    }
    if (!input.eof() || rows.empty()) return 2;
    const size_t oracle_count = rows.size();
    for (const auto row : std::vector<Row>{
        {{0, 0}, {180, 0}, .5}, {{21, 37}, {-159, -37}, .5},
        {{0, 80}, {180, 80}, .5},
        {{0, 90}, {3, -90}, .5}, {{NAN, 0}, {0, 1}, .5},
        {{0, 91}, {0, 1}, .5}, {{0, 0}, {0, 1}, -1},
        {{0, 0}, {0, 1}, NAN}, {{0, 0}, {0, 1}, INFINITY},
        {{0, 0}, {0, 1}, std::nextafter(1., 2.)}}) rows.push_back(row);
    Row* device_rows;
    Output* device_out;
    cudaStream_t stream;
    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    checked(cudaMalloc(&device_rows, rows.size()*sizeof(Row)));
    checked(cudaMalloc(&device_out, rows.size()*sizeof(Output)));
    checked(cudaMemcpyAsync(device_rows, rows.data(), rows.size()*sizeof(Row), cudaMemcpyHostToDevice, stream));
    evaluate<<<(rows.size()+31)/32, 32, 0, stream>>>(device_rows, device_out, rows.size());
    checked(cudaGetLastError());
    std::vector<Output> out(rows.size());
    checked(cudaMemcpyAsync(out.data(), device_out, out.size()*sizeof(Output), cudaMemcpyDeviceToHost, stream));
    checked(cudaStreamSynchronize(stream));
    checked(cudaFree(device_out));
    checked(cudaFree(device_rows));
    checked(cudaStreamDestroy(stream));
    unsigned failures = 0;
    size_t certified = 0, unavailable = 0;
    double widest = 0, oblique_width = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto p = out[i].point;
        bool pass;
        if (i >= oracle_count || rows[i].required == -1 || (!rows[i].required && !out[i].available)) {
            pass = !out[i].available && std::isinf(p.longitude.error) && std::isinf(p.latitude.error);
            ++unavailable;
        } else {
            ++certified;
            const double width = 2*6400000*(std::acos(-1.)/180)*(p.longitude.error+p.latitude.error);
            widest = std::fmax(widest, width);
            if (names[i].find("oblique") == 0) oblique_width = std::fmax(oblique_width, width);
            pass = out[i].available && enclosed(p.longitude, rows[i].longitude, true) &&
                   enclosed(p.latitude, rows[i].latitude, false) && width < rows[i].limit;
            if (rows[i].fraction == 0 || rows[i].fraction == 1) {
                const auto endpoint = rows[i].fraction == 0 ? rows[i].a : rows[i].b;
                pass &= p.longitude.center.hi == endpoint.lon && p.latitude.center.hi == endpoint.lat &&
                    std::signbit(p.longitude.center.hi) == std::signbit(endpoint.lon) &&
                    std::signbit(p.latitude.center.hi) == std::signbit(endpoint.lat) &&
                    p.longitude.center.lo == 0 && p.latitude.center.lo == 0 &&
                    p.longitude.error == 0 && p.latitude.error == 0;
            }
        }
        if (!pass) {
            ++failures;
            std::fprintf(stderr, "FAIL row %zu %s: lon %.17g %.17g +/- %.17g lat %.17g %.17g +/- %.17g\n",
                i, i < oracle_count ? names[i].c_str() : "unavailable", p.longitude.center.hi,
                p.longitude.center.lo, p.longitude.error, p.latitude.center.hi, p.latitude.center.lo, p.latitude.error);
        }
    }
    std::printf("%zu/%zu SLERP locations certified, %zu unavailable, %u failures; maximum diameter %.17g m; oblique %.17g m\n",
        certified, oracle_count, unavailable, failures, widest, oblique_width);
    return failures != 0;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include "geometry/spherical_arc_threshold.cuh"
#include "geometry/spheroid_axis_threshold.cuh"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
using cugeo_geometry_cuda::geometry::spherical_arc::LonLat;
namespace ellipsoid = cugeo_geometry_cuda::geometry::ellipsoid_axis;
namespace sphere = cugeo_geometry_cuda::geometry::spherical_arc_threshold;
struct Case { LonLat a, b, c, d; double radius; int arc_pair, expected; };

void check(cudaError_t status) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
  std::exit(2);
}

__global__ void compare(const Case* cases, size_t count, int* results, bool spheroid_axis) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const Case c = cases[i];
  if (spheroid_axis) {
    const cugeo_geometry_cuda::geography::Point a{c.a.lon, c.a.lat}, b{c.b.lon, c.b.lat},
                                q{c.c.lon, c.c.lat}, r{c.d.lon, c.d.lat};
    results[i] = int(c.arc_pair ? ellipsoid::arc_arc(a, b, q, r, c.radius)
                                : ellipsoid::point_arc(a, q, r, c.radius));
    return;
  }
  results[i] = int(c.arc_pair ? sphere::compare_arcs(c.a,c.b,c.c,c.d,c.radius)
                              : sphere::compare_point(c.a,c.c,c.d,c.radius));
}
}

int run(const char* path, bool spheroid_axis) {
  std::ifstream input(path);
  std::vector<Case> cases;
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream row(line);
    Case c{};
    double* coords[] = {&c.a.lon, &c.a.lat, &c.b.lon, &c.b.lat, &c.c.lon, &c.c.lat,
                        &c.d.lon, &c.d.lat, &c.radius};
    for (double* value : coords) {
      std::string field;
      if (!(row >> field)) return 2;
      char* end;
      *value = std::strtod(field.c_str(), &end);
      if (end != field.c_str() + field.size()) return 2;
    }
    std::string extra;
    if (!(row >> c.arc_pair >> c.expected) || row >> extra ||
        (c.arc_pair != 0 && c.arc_pair != 1) || (c.expected != 0 && c.expected != 1)) return 2;
    cases.push_back(c);
  }
  if (!input.eof() || cases.empty()) return 2;
  Case* device_cases;
  int* device_results;
  cudaStream_t stream;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  check(cudaMalloc(&device_cases, cases.size() * sizeof(Case)));
  check(cudaMalloc(&device_results, cases.size() * sizeof(int)));
  check(cudaMemcpyAsync(device_cases, cases.data(), cases.size() * sizeof(Case), cudaMemcpyHostToDevice, stream));
  compare<<<(cases.size() + 127) / 128, 128, 0, stream>>>(device_cases, cases.size(), device_results, spheroid_axis);
  check(cudaGetLastError());
  std::vector<int> results(cases.size());
  check(cudaMemcpyAsync(results.data(), device_results, cases.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  size_t failures = 0;
  for (size_t i = 0; i < cases.size(); ++i) {
    if (results[i] == cases[i].expected) continue;
    if (++failures <= 10) std::fprintf(stderr, "row %zu: expected %d, got %d\n",
                                     i, cases[i].expected, results[i]);
  }
  check(cudaFree(device_results));
  check(cudaFree(device_cases));
  check(cudaStreamDestroy(stream));
  std::printf("%zu mathematical %s arc thresholds, %zu failures\n",
              cases.size(), spheroid_axis ? "WGS84 axis" : "spherical", failures);
  return failures != 0;
}


int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const auto sphere = run(argv[1], false);
  const auto spheroid = run(argv[2], true);
  return sphere ? sphere : spheroid;
}

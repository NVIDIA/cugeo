// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include "geometry/point_within.cuh"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
using cugeo_geometry_cuda::geography::Point;
using cugeo_geometry_cuda::geography::PointWithin;
struct Case { Point left, right; double radius; int sphere, expected, require_decision; };

void check(cudaError_t status) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
  std::exit(2);
}

// Each lane compares a mathematical Point metric and its supplied radius.
__global__ void compare(const Case* cases, size_t count, int* results) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) results[i] = int(cugeo_geometry_cuda::geography::point_within(
      cases[i].left, cases[i].right, cases[i].radius, cases[i].sphere != 0));
}
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::ifstream input(argv[1]);
  std::vector<Case> cases;
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream row(line);
    Case c{};
    std::string ax, ay, bx, by, radius, extra;
    if (!(row >> ax >> ay >> bx >> by >> radius >> c.sphere >> c.expected >> c.require_decision) || row >> extra)
      return 2;
    char* end;
    double* fields[] = {&c.left.longitude, &c.left.latitude, &c.right.longitude, &c.right.latitude, &c.radius};
    const std::string values[] = {ax, ay, bx, by, radius};
    for (int k = 0; k < 5; ++k) {
      *fields[k] = std::strtod(values[k].c_str(), &end);
      if (end != values[k].c_str() + values[k].size()) return 2;
    }
    if ((c.sphere != 0 && c.sphere != 1) || (c.expected != 0 && c.expected != 1) ||
        (c.require_decision != 0 && c.require_decision != 1)) return 2;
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
  compare<<<(cases.size() + 127) / 128, 128, 0, stream>>>(device_cases, cases.size(), device_results);
  check(cudaGetLastError());
  std::vector<int> results(cases.size());
  check(cudaMemcpyAsync(results.data(), device_results, cases.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  size_t failures = 0, decided = 0, refinement = 0;
  for (size_t i = 0; i < cases.size(); ++i) {
    if (results[i] == int(PointWithin::refine)) {
      ++refinement;
      if (!cases[i].require_decision) continue;
    } else if (results[i] == cases[i].expected) {
      ++decided;
      continue;
    }
    if (++failures <= 10) std::fprintf(stderr, "row %zu: expected %d, got %d (decision required %d)\n",
        i, cases[i].expected, results[i], cases[i].require_decision);
  }
  check(cudaFree(device_results));
  check(cudaFree(device_cases));
  check(cudaStreamDestroy(stream));
  std::printf("%zu mathematical thresholds: %zu certified, %zu refinement, %zu failures\n",
      cases.size(), decided, refinement, failures);
  return failures != 0 || decided == 0;
}

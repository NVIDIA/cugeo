// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
 * On-demand native-only terrain and CCCL scan sanitizer control.
 */
#include "adapter.cu"
#include <fstream>
std::vector<double> read_values(const std::string &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  require(file.good(), "missing ray control fixture");
  auto size = file.tellg();
  require(size > 0 && size % 8 == 0, "invalid ray control fixture");
  std::vector<double> values(size_t(size) / 8);
  file.seekg(0);
  file.read(reinterpret_cast<char *>(values.data()), size);
  require(file.good(), "truncated ray control fixture");
  return values;
}
int main(int argc, char **argv) {
  return boundary(nullptr, 0, [&] {
    require(
        argc == 2 || (argc == 3 && std::string(argv[2]) == "--resource-limit"),
        "supply independent fixture directory and optional --resource-limit");
    std::string root(argv[1]);
    driver(cuInit(0));
    CUdevice device;
    driver(cuDeviceGet(&device, 0));
    CUcontext context;
    driver(cuCtxCreate(&context, nullptr, 0, device));
    CUstream stream;
    driver(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    std::vector<double> raw_height(1201 * 1201, 250.0), geoid(4, 0.0),
        weights(1201, 0.0);
    std::vector<int64_t> indices(1201, 0);
    CugeoTerrainTile tile{raw_height.data(),
                          geoid.data(),
                          indices.data(),
                          indices.data(),
                          weights.data(),
                          weights.data(),
                          1201,
                          2,
                          2,
                          -93,
                          44};
    void *atlas = nullptr, *execution = nullptr;
    char error[1024];
    CugeoTerrainTile partial[2] = {tile, tile};
    partial[1].raw = nullptr;
    int rejected =
        cugeo_terrain_build(reinterpret_cast<uintptr_t>(context),
                            reinterpret_cast<uintptr_t>(stream), partial, 2,
                            &atlas, error, sizeof(error));
    require(rejected == 1 && atlas == nullptr,
            "partial terrain preparation failure was not contained");
    if (argc == 3) {
      size_t total_memory = 0;
      driver(cuDeviceTotalMem(&total_memory, device));
      std::vector<CugeoTerrainTile> oversized(
          total_memory / (raw_height.size() * sizeof(double)) + 1, tile);
      rejected = cugeo_terrain_build(reinterpret_cast<uintptr_t>(context),
                                     reinterpret_cast<uintptr_t>(stream),
                                     oversized.data(), oversized.size(), &atlas,
                                     error, sizeof(error));
      require(rejected == 3 && atlas == nullptr,
              "unavailable terrain allocation did not return resource limit");
    }
    int code = cugeo_terrain_build(reinterpret_cast<uintptr_t>(context),
                                   reinterpret_cast<uintptr_t>(stream), &tile,
                                   1, &atlas, error, sizeof(error));
    if (code)
      throw Failure{code, error};
    auto rows = read_values(root + "/B02-rows.bin"),
         raw = read_values(root + "/B02-raw.bin"),
         pixels = read_values(root + "/B02-pixels.bin");
    std::vector<double> repeated;
    for (int i = 0; i < 40; ++i)
      repeated.insert(repeated.end(), rows.begin(), rows.begin() + 12);
    size_t count = 40 * pixels.size();
    require(count > 256, "sanitizer control must exercise device prefix scan");
    CUdeviceptr output, status;
    driver(cuMemAlloc(&output, count * 24));
    driver(cuMemAlloc(&status, 8));
    code = cugeo_terrain_compute(
        atlas, reinterpret_cast<uintptr_t>(stream), repeated.data(), 40,
        raw.data(), raw.size() / 3, pixels.data(), pixels.size(), 65536, output,
        status, &execution, error, sizeof(error));
    if (code)
      throw Failure{code, error};
    code = cugeo_terrain_close(atlas, error, sizeof(error));
    if (code)
      throw Failure{code, error};
    code = cugeo_terrain_execution_close(execution, error, sizeof(error));
    if (code)
      throw Failure{code, error};
    void *host;
    driver(cuMemHostAlloc(&host, count * 24 + 8, 0));
    driver(cuMemcpyDtoHAsync(host, output, count * 24, stream));
    driver(cuMemcpyDtoHAsync(static_cast<char *>(host) + count * 24, status, 8,
                             stream));
    driver(cuStreamSynchronize(stream));
    auto values = static_cast<double *>(host);
    for (size_t i = 0; i < count; ++i)
      require(std::isfinite(values[i]) && std::isfinite(values[count + i]) &&
                  std::abs(values[2 * count + i] - 250.0) < 1e-6,
              "constant-height analytic intersection differs");
    require(*reinterpret_cast<uint64_t *>(static_cast<char *>(host) +
                                          count * 24) == 0,
            "constant-height control unresolved");
    driver(cuMemFreeHost(host));
    driver(cuMemFree(output));
    driver(cuMemFree(status));
    driver(cuStreamDestroy(stream));
    driver(cuCtxDestroy(context));
    std::printf("NATIVE_ONLY_SANITIZER rays=%zu analytic_height_m=250 "
                "large_cccl_scan=passed partial_failure_cleanup=passed "
                "resource_limit=%s\n",
                count, argc == 3 ? "passed" : "not_requested");
  });
}

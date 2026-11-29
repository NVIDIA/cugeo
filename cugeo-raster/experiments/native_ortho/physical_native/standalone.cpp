// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "physical.h"
#include <cuda.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static void cuda(CUresult status) {
  if (status != CUDA_SUCCESS) {
    const char *detail = nullptr;
    cuGetErrorString(status, &detail);
    throw std::runtime_error(detail ? detail : "CUDA failure");
  }
}
static std::string read(const char *path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("configuration read failed");
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}
static void npy(const char *path, const double *values, size_t rows, size_t cols) {
  std::string header = "{'descr': '<f8', 'fortran_order': False, 'shape': (3, " +
      std::to_string(rows) + ", " + std::to_string(cols) + "), }";
  header.append((64 - (10 + header.size() + 1) % 64) % 64, ' ');
  header += '\n';
  if (header.size() > 65535) throw std::runtime_error("NPY header extent");
  const unsigned char prefix[] = {0x93, 'N','U','M','P','Y',1,0,
      static_cast<unsigned char>(header.size() & 255),
      static_cast<unsigned char>(header.size() >> 8)};
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char *>(prefix), sizeof(prefix));
  file.write(header.data(), header.size());
  file.write(reinterpret_cast<const char *>(values), 3 * rows * cols * sizeof(double));
  if (!file) throw std::runtime_error("NPY write failed");
}
int main(int argc, char **argv) {
  if (argc != 10) {
    std::cerr << "library config.json parameters.json band detector rows cols nodes.npy descriptor.json\n";
    return 2;
  }
  try {
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) throw std::runtime_error(dlerror());
#define LOAD(name) auto name = reinterpret_cast<decltype(&cugeo_local_physical_##name)>(dlsym(library, "cugeo_local_physical_" #name)); if (!name) throw std::runtime_error("missing physical export " #name)
    LOAD(open); LOAD(plan); LOAD(describe); LOAD(bytes_release); LOAD(compute); LOAD(wait); LOAD(close);
#undef LOAD
    CugeoPhysicalError error{}; error.size = sizeof(error);
    auto check = [&](int status) {
      if (status) throw std::runtime_error("native status " + std::to_string(status) + ": " + reinterpret_cast<char *>(error.message));
    };
    CugeoPhysicalModel *model = nullptr;
    const auto config = read(argv[2]), parameters = read(argv[3]);
    check(open(reinterpret_cast<const uint8_t *>(config.data()), config.size(), &model, &error));
    check(plan(model, reinterpret_cast<const uint8_t *>(parameters.data()), parameters.size(), &error));
    CUcontext context = nullptr;
    const auto before_init = cuCtxGetCurrent(&context);
    if (before_init != CUDA_ERROR_NOT_INITIALIZED || context != nullptr)
      throw std::runtime_error("open/plan initialized CUDA");
    CugeoPhysicalBytes *bytes = nullptr; CugeoPhysicalView view{};
    check(describe(model, &bytes, &view, &error));
    { std::ofstream file(argv[9]); file.write(reinterpret_cast<const char *>(view.data),view.length); if(!file) throw std::runtime_error("descriptor export"); }
    check(bytes_release(&bytes, &error));
    const size_t rows = std::stoull(argv[6]), cols = std::stoull(argv[7]);
    if (!rows || !cols || rows > std::numeric_limits<size_t>::max()/cols/24)
      throw std::runtime_error("output extent");
    const size_t size = rows*cols*24;
    cuda(cuInit(0)); CUdevice device; cuda(cuDeviceGet(&device, 0));
    cuda(cuDevicePrimaryCtxRetain(&context, device)); cuda(cuCtxPushCurrent(context));
    CUstream stream; cuda(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    CUdeviceptr output=0, unresolved=0; cuda(cuMemAlloc(&output,size)); cuda(cuMemAlloc(&unresolved,8));
    size_t index = SIZE_MAX;
    check(compute(model,argv[4],argv[5],reinterpret_cast<uintptr_t>(context),reinterpret_cast<uintptr_t>(stream),output,size,unresolved,&index,&error));
    check(close(&model,&error));
    if (model) throw std::runtime_error("close did not consume model");
    void *host=nullptr; cuda(cuMemHostAlloc(&host,size,0));
    void *count=nullptr; cuda(cuMemHostAlloc(&count,8,0));
    cuda(cuMemcpyDtoHAsync(host,output,size,stream)); cuda(cuMemcpyDtoHAsync(count,unresolved,8,stream));
    cuda(cuStreamSynchronize(stream));
    if (*static_cast<uint64_t *>(count)) throw std::runtime_error("unresolved authentic nodes");
    npy(argv[8],static_cast<double *>(host),rows,cols);
    cuda(cuMemFreeHost(count));cuda(cuMemFreeHost(host));cuda(cuMemFree(unresolved));cuda(cuMemFree(output));
    cuda(cuStreamDestroy(stream));CUcontext popped;cuda(cuCtxPopCurrent(&popped));cuda(cuDevicePrimaryCtxRelease(device));
    dlclose(library);
    std::cout << "PASS native standalone " << rows*cols << " nodes; Python interpreter absent; open/plan before cuInit\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

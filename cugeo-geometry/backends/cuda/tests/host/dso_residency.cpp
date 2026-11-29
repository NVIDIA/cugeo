// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The SDK image must stay mapped after its last dlclose (`-z nodelete`): CUDA
// 13.1's shared runtime keeps stale registrations for never-used kernels of an
// unloaded image. See README.md "Image residency".
#include <dlfcn.h>

#include <cstdio>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <libcugeo_geometry_cuda.so>\n", argv[0]);
    return 2;
  }
  void* image = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (image == nullptr) {
    std::fprintf(stderr, "dlopen: %s\n", dlerror());
    return 1;
  }
  if (dlclose(image) != 0) {
    std::fprintf(stderr, "dlclose: %s\n", dlerror());
    return 1;
  }
  void* resident = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
  if (resident == nullptr) {
    std::fprintf(stderr, "%s was unmapped by dlclose; link it with -z nodelete\n", argv[1]);
    return 1;
  }
  dlclose(resident);
  std::puts("cugeo-geometry-cuda image stays resident after dlclose");
  return 0;
}

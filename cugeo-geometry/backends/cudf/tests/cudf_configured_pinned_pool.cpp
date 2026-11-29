// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cudf/utilities/pinned_memory.hpp>
#include <cuda_runtime_api.h>

#include <fstream>
#include <iostream>

int main() {
  if (!::cudf::config_default_pinned_memory_resource(::cudf::pinned_mr_options{4096})) return 2;
  static_cast<void>(::cudf::get_pinned_memory_resource());
  std::ifstream maps("/proc/self/maps");
  if (!maps) return 2;
  std::cout << maps.rdbuf() << std::flush;
  return maps.bad() || !std::cout ? 2 : 0;
}

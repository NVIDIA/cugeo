// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The KvikIO pool size a process has after cugeo-geometry-cudf opens its first
// Parquet source, run once per case because the pool belongs to the process:
//
//   live_kvikio_setup_test derived PARQUET      KVIKIO_NTHREADS unset, pool
//       unconfigured: one thread per usable CPU, at least 4 and at most 16,
//       and libcudf's compatibility mode;
//   live_kvikio_setup_test environment PARQUET  KVIKIO_NTHREADS=1: 1 thread;
//   live_kvikio_setup_test host PARQUET         the host sized the pool to 2
//       before cugeo-geometry-cudf ran: 2 threads.
//
// Opening the source reads its footers through the configured pool.

#include "cugeo/geometry/cudf/api.h"
#include "support/native_test_context.hpp"

#include <kvikio/bounce_buffer.hpp>
#include <kvikio/compat_mode.hpp>
#include <kvikio/defaults.hpp>

#include <sched.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace {

void expect(bool condition, std::string const& message) {
  if (condition) return;
  std::fprintf(stderr, "live_kvikio_setup_test: %s\n", message.c_str());
  std::exit(1);
}

unsigned usable_cpus() {
  cpu_set_t mask;
  CPU_ZERO(&mask);
  expect(sched_getaffinity(0, sizeof(mask), &mask) == 0, "sched_getaffinity");
  return static_cast<unsigned>(CPU_COUNT(&mask));
}

void open_source(cugeo_geometry_cudf_context* context, std::string_view path) {
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  descriptor.path = {reinterpret_cast<std::uint8_t const*>(path.data()), path.size()};
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  cugeo_geometry_cudf_parquet_source* source{};
  auto const status = cugeo_geometry_cudf_parquet_source_open(context, &descriptor, &source, &diagnostic);
  expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS,
         "source open: status " + std::to_string(status) + ": " + diagnostic.message);
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_info);
  auto const described = cugeo_geometry_cudf_parquet_source_get_info(source, &info, &diagnostic);
  expect(described == CUGEO_GEOMETRY_CUDF_SUCCESS && info.row_count > 0,
         "source info: status " + std::to_string(described) + ": " + diagnostic.message);
  cugeo_geometry_cudf_parquet_source_release(source);
}

}

int main(int argc, char** argv) {
  expect(argc == 3, "usage: live_kvikio_setup_test derived|environment|host PARQUET");
  std::string_view const mode{argv[1]};
  unsigned expected{};
  if (mode == "derived") {
    unsetenv("KVIKIO_NTHREADS");
    expected = std::clamp(usable_cpus(), 4u, 16u);
  } else if (mode == "environment") {
    setenv("KVIKIO_NTHREADS", "1", 1);
    expected = 1;
  } else if (mode == "host") {
    unsetenv("KVIKIO_NTHREADS");
    kvikio::defaults::set_thread_pool_nthreads(2);
    expected = 2;
  } else {
    expect(false, "unknown mode " + std::string{mode});
  }
  unsetenv("KVIKIO_COMPAT_MODE");
  {
    cugeo::geometry::cudf::test::NativeContext context;
    open_source(context.value, argv[2]);
    auto const threads = kvikio::defaults::thread_pool_nthreads();
    expect(threads == expected, std::string{mode} + ": KvikIO pool has " +
                                    std::to_string(threads) + " threads, expected " +
                                    std::to_string(expected));
    expect(kvikio::defaults::compat_mode() == kvikio::CompatMode::ON,
           std::string{mode} + ": KvikIO compatibility mode is not libcudf's ON");
    std::printf("%.*s: KvikIO pool %u threads (usable CPUs %u)\n",
                static_cast<int>(mode.size()), mode.data(), threads, usable_cpus());
  }
  // KvikIO retains free pinned buffers at exit; release them while CUDA is live.
  kvikio::CudaPinnedBounceBufferPool::instance().clear();
  kvikio::CudaPageAlignedPinnedBounceBufferPool::instance().clear();
  return 0;
}

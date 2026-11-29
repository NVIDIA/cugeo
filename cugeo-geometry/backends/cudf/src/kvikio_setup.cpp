// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "kvikio_setup.hpp"

#include "native_context_state.hpp"

#include <cudf/io/config_utils.hpp>
#include <kvikio/defaults.hpp>

#include <sched.h>

#include <cstdlib>
#include <mutex>
#include <thread>

namespace cugeo::geometry::cudf::detail {

KvikioPoolFacts current_kvikio_pool_facts() {
  KvikioPoolFacts facts;
  facts.environment_sets_threads = std::getenv("KVIKIO_NTHREADS") != nullptr;
  facts.current_threads = kvikio::defaults::thread_pool_nthreads();
  cpu_set_t mask;
  CPU_ZERO(&mask);
  auto const affinity =
      sched_getaffinity(0, sizeof(mask), &mask) == 0 ? CPU_COUNT(&mask) : 0;
  auto const cpus = affinity > 0 ? static_cast<std::size_t>(affinity)
                                 : std::size_t{std::thread::hardware_concurrency()};
  facts.usable_cpus = cpus > 0 ? cpus : 1;
  return facts;
}

// libcudf applies its policy (set_up_kvikio) when it creates its first
// datasource, after that datasource's file handle was constructed under
// KvikIO's AUTO default: the handle can use cuFile on a GDS-capable host, and
// on every host it probes cuFile (driver open, /etc/cufile.json, cufile.log).
// Applying the policy before any datasource exists makes every handle use
// compatibility mode unless KVIKIO_COMPAT_MODE selects otherwise.
void configure_kvikio_once(NativeContextState const& native) {
  static std::once_flag flag;
  std::call_once(flag, [&native] {
    auto const threads = kvikio_pool_threads(current_kvikio_pool_facts());
    auto scope = native.primary_scope();
    ::cudf::io::kvikio_integration::set_up_kvikio();
    if (threads && kvikio::defaults::thread_pool_nthreads() != *threads)
      kvikio::defaults::set_thread_pool_nthreads(*threads);
    scope.finish();
  });
}

}

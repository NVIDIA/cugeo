// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// kvikio_pool_threads: the KvikIO pool size cugeo-geometry-cudf sets, from the
// process's facts. KVIKIO_NTHREADS is left to libcudf, a pool someone already
// sized to more than 1 keeps its size; otherwise one thread per usable CPU,
// at least libcudf's default of 4 and at most 16.

#include "kvikio_setup.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>

namespace {

using cugeo::geometry::cudf::detail::KvikioPoolFacts;
using cugeo::geometry::cudf::detail::kvikio_pool_threads;

int failures = 0;

void expect(KvikioPoolFacts facts, std::optional<std::uint32_t> expected,
            char const* what) {
  auto const actual = kvikio_pool_threads(facts);
  if (actual == expected) return;
  ++failures;
  std::fprintf(stderr, "kvikio_setup_test: %s: expected %s%u, got %s%u\n", what,
               expected ? "" : "none ", expected.value_or(0), actual ? "" : "none ",
               actual.value_or(0));
}

}

int main() {
  expect({false, 1, 12}, 12, "unconfigured pool, 12 CPUs");
  expect({false, 1, 16}, 16, "unconfigured pool, 16 CPUs");
  expect({false, 1, 20}, 16, "unconfigured pool, 20 CPUs");
  expect({false, 1, 192}, 16, "unconfigured pool, 192 CPUs");
  expect({false, 1, 4}, 4, "unconfigured pool, 4 CPUs");
  expect({false, 1, 2}, 4, "unconfigured pool, fewer CPUs than libcudf's default");
  expect({false, 1, 1}, 4, "unconfigured pool, one CPU");
  expect({true, 1, 20}, std::nullopt, "KVIKIO_NTHREADS=1 is the user's choice");
  expect({true, 8, 20}, std::nullopt, "KVIKIO_NTHREADS=8 is the user's choice");
  expect({false, 2, 20}, 2, "a host sized the pool below the CPUs");
  expect({false, 4, 20}, 4, "libcudf sized the pool first");
  expect({false, 64, 20}, 64, "a host sized the pool above the CPUs");
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

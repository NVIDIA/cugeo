// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Apply libcudf's KvikIO policy before constructing the first datasource.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace cugeo::geometry::cudf::detail {

class NativeContextState;

// The facts the pool size follows from.
struct KvikioPoolFacts {
  // KVIKIO_NTHREADS is set in the process environment.
  bool environment_sets_threads{};
  // kvikio::defaults::thread_pool_nthreads() before cugeo-geometry-cudf configures it.
  std::size_t current_threads{};
  // CPUs this process may run on (its affinity mask), at least 1.
  std::size_t usable_cpus{};
};

// KvikIO's pool size when KVIKIO_NTHREADS is unset and nobody has resized it
// (kvikio/defaults.hpp, thread_pool_nthreads).
inline constexpr std::size_t kKvikioUnconfiguredThreads = 1;
// libcudf's pool size when KVIKIO_NTHREADS is unset (set_up_kvikio).
inline constexpr std::uint32_t kLibcudfDefaultThreads = 4;
// The most threads cugeo-geometry-cudf asks for.
inline constexpr std::uint32_t kMostCopyThreads = 16;

// The pool size to hold after libcudf's set_up_kvikio, or nullopt to leave
// it to KVIKIO_NTHREADS: the host's size when the pool was already sized,
// else the size cugeo-geometry-cudf chooses.
//
// In KvikIO's compatibility mode (libcudf's default) every read is split
// into tasks that pool threads serve with one buffered pread into a pinned
// bounce buffer each. Parquet reads advise the kernel to read their bytes
// ahead (parquet_read_ahead.hpp), so the device's queue depth comes from the
// kernel, and the pool mostly copies from the page cache: CPU work, sized
// by the usable CPUs, at least libcudf's 4 and at most kMostCopyThreads,
// which bounds the pinned bounce buffers the pool holds at once.
[[nodiscard]] inline std::optional<std::uint32_t> kvikio_pool_threads(
    KvikioPoolFacts const& facts) noexcept {
  constexpr auto most = std::numeric_limits<std::uint32_t>::max();
  if (facts.environment_sets_threads) return std::nullopt;
  if (facts.current_threads != kKvikioUnconfiguredThreads)
    return static_cast<std::uint32_t>(std::min<std::size_t>(facts.current_threads, most));
  auto const cpus = std::min<std::size_t>(facts.usable_cpus, kMostCopyThreads);
  return std::max(kLibcudfDefaultThreads, static_cast<std::uint32_t>(cpus));
}

// The facts of this process now.
[[nodiscard]] KvikioPoolFacts current_kvikio_pool_facts();

// Applies libcudf's KvikIO policy (set_up_kvikio) and then the pool size of
// kvikio_pool_threads, judged on the facts before set_up_kvikio runs, once
// per process, in `native`'s primary context (set_up_kvikio initializes the
// CUDA runtime).
// Every reader calls it before creating its first datasource, so the first
// handle of the process already uses the policy.
void configure_kvikio_once(NativeContextState const& native);

}

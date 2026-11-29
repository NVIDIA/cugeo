// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the uniqueness and carried declarations of minted geometry
// identities, across threads.
// Does not own: how the SDK compares identities.
#include "check.hpp"
#include <cugeo/geometry/cudf_interop/runtime/identity.hpp>
#include <algorithm>
#include <functional>
#include <set>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace interop = cugeo::geometry::cudf_interop;
using interop_test::require;

void carries_assurance_and_srid() {
  for (auto [assurance, srid] : {std::pair<uint32_t, int32_t>{CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 0},
                                 {CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 4326}, {CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID, -1}}) {
    const auto identity = interop::geometry_identity(assurance, srid);
    require(identity.assurance == assurance && identity.srid == srid, "the declarations are carried");
    require(identity.assurance_hi == identity.hi && identity.assurance_lo == identity.lo,
            "the assurance words repeat the identity");
    require(identity.hi != 0 || identity.lo != 0, "an identity is never zero");
  }
}

void unique_across_threads() {
  constexpr size_t kThreads = 8, kEach = 4096;
  std::vector<std::vector<std::pair<uint64_t, uint64_t>>> minted(kThreads);
  std::vector<std::thread> threads;
  for (size_t t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (size_t i = 0; i < kEach; ++i) {
        const auto identity = interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 0);
        minted[t].emplace_back(identity.hi, identity.lo);
      }
    });
  }
  for (auto& thread : threads) thread.join();
  std::set<std::pair<uint64_t, uint64_t>> seen;
  for (const auto& batch : minted) seen.insert(batch.begin(), batch.end());
  require(seen.size() == kThreads * kEach, "no two calls return the same identity");
}
} // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> cases{
      {"carries_assurance_and_srid", carries_assurance_and_srid},
      {"unique_across_threads", unique_across_threads},
  };
  return interop_test::run_cases(cases);
}

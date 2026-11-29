// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "resource_accounting.h"
#include <array>
#include <cassert>
#include <limits>
#include <thread>
#include <vector>

using namespace cugeo_terrain_resources;

// On-demand CPU control of adapter.h's capacity/live/high-water contract.
int main(int argc, char **) {
  auto budget = std::make_shared<Budget>(64);
  auto info = [&] {
    std::array<size_t, 3> out{};
    budget->info(out.data());
    return out;
  };
  auto retained = std::make_shared<Charge>(budget);
  assert(retained->resize(32));
  auto lease = retained;
  retained.reset();
  assert(info()[1] == 32);
  assert(lease->resize(48));
  assert(!lease->resize(65));
  assert((info() == std::array<size_t,3>{64,48,48}));
  {
    Charge moved(std::move(*lease));
    assert(moved.resize(16));
    assert(info()[1] == 16);
  }
  assert(info()[1] == 0);
  lease.reset();
  assert(info()[1] == 0);
  {
    Charge full(budget);
    assert(full.resize(64));
    assert(!full.resize(65));
    assert(info()[1] == 64);
  }
  assert(info()[1] == 0);
  std::vector<std::thread> workers;
  for (int i=0; i<4; ++i) workers.emplace_back([&] {
    for (int j=0; j<1000; ++j) {
      Charge live(budget);
      assert(live.resize(16));
    }
  });
  for (auto &worker: workers) worker.join();
  assert(info()[1] == (argc == 1 ? 0u : 1u));
  assert(info()[2] <= 64);
  Budget large(std::numeric_limits<size_t>::max());
  assert(large.reserve(std::numeric_limits<size_t>::max()));
  assert(!large.reserve(1));
  large.release(std::numeric_limits<size_t>::max());
}

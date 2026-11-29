// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the self-test of cugeo_geometry_cudf_interop_test_support/counting_resource.hpp:
// every resource() of one CountingResource shares its counts; an allocation
// adds its bytes to `live` and one to `allocations`, a deallocation removes
// its bytes; while `refuse` is set an allocation throws rmm::out_of_memory and
// counts nothing; the counts outlive the CountingResource.
// Does not own: what a consumer allocates through it (wkb_column_test).
#include "../check.hpp"
#include <cugeo_geometry_cudf_interop_test_support/counting_resource.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>
#include <cuda_runtime_api.h>
#include <functional>
#include <memory>
#include <optional>
#include <utility>

namespace {
using cugeo_geometry_cudf_interop_test_support::CountingResource;
using interop_test::require;

void counts_allocations_across_resources() {
  rmm::cuda_stream stream;
  CountingResource counting;
  auto first = counting.resource();
  auto second = counting.resource();
  void* a = first.allocate(stream.value(), 1000, 256);
  void* b = second.allocate(stream.value(), 24, 256);
  require(a != nullptr && b != nullptr, "allocations return memory");
  require(counting.counts->live.load() == 1024 && counting.counts->allocations.load() == 2,
          "both resources count into one Counts");
  require(cudaMemsetAsync(a, 0, 1000, stream.value()) == cudaSuccess, "the memory is device memory");
  first.deallocate(stream.value(), a, 1000, 256);
  require(counting.counts->live.load() == 24 && counting.counts->allocations.load() == 2,
          "a deallocation removes its bytes and keeps the allocation count");
  second.deallocate(stream.value(), b, 24, 256);
  require(counting.counts->live.load() == 0, "every byte is returned");
  require(cudaStreamSynchronize(stream.value()) == cudaSuccess, "stream drains");
}

void refusal_throws_and_counts_nothing() {
  rmm::cuda_stream stream;
  CountingResource counting;
  auto resource = counting.resource();
  counting.counts->refuse.store(true);
  bool refused = false;
  try {
    resource.allocate(stream.value(), 64, 256);
  } catch (const rmm::out_of_memory&) {
    refused = true;
  }
  require(refused, "a refusing resource throws rmm::out_of_memory");
  require(counting.counts->live.load() == 0 && counting.counts->allocations.load() == 0,
          "a refusal counts nothing");
  counting.counts->refuse.store(false);
  void* pointer = resource.allocate(stream.value(), 64, 256);
  require(counting.counts->allocations.load() == 1, "allocation resumes after refuse is cleared");
  resource.deallocate(stream.value(), pointer, 64, 256);
}

void counts_outlive_the_counting_resource() {
  rmm::cuda_stream stream;
  std::optional<CountingResource> counting{std::in_place};
  const auto counts = counting->counts;
  auto resource = counting->resource();
  counting.reset();
  void* pointer = resource.allocate(stream.value(), 32, 256);
  require(counts->live.load() == 32, "a resource counts after its CountingResource is gone");
  resource.deallocate(stream.value(), pointer, 32, 256);
  require(counts->live.load() == 0, "and returns its bytes");
}
}  // namespace

int main() {
  const std::pair<const char*, std::function<void()>> cases[] = {
      {"counts_allocations_across_resources", counts_allocations_across_resources},
      {"refusal_throws_and_counts_nothing", refusal_throws_and_counts_nothing},
      {"counts_outlive_the_counting_resource", counts_outlive_the_counting_resource},
  };
  return interop_test::run_cases(cases);
}

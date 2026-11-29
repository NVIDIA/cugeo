// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The comparison-count step (stage_plan/stage_bag_comparison.cuh) against an
// independent truth table: for every comparison, every left key (valid, and
// NULL) and every bag (valid members, NULL members, both, neither, repeats),
// the device count equals the members for which the SQL comparison
// `left OP member` is TRUE, evaluated member by member on the host by SQL's
// three-valued rules. A CUDA failure the helper meets reaches boundary() in
// its class: an injected cudaErrorMemoryAllocation is ALLOCATION_FAILED, any
// other error INTERNAL_FAILURE.

#include "api_boundary.hpp"
#include "stage_plan/stage_bag_comparison.cuh"

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

namespace stage = cugeo::geometry::cudf::detail::stage;
using stage::BagComparison;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, std::string const& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    if (g_failures < 40) std::fprintf(stderr, "FAIL %s\n", what.c_str());
  }
}

void cuda(cudaError_t status, char const* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
    std::exit(1);
  }
}

using Key = std::optional<std::int64_t>;
using Bag = std::vector<Key>;

constexpr BagComparison kComparisons[] = {
    BagComparison::kEqual,     BagComparison::kNotEqual,       BagComparison::kLess,
    BagComparison::kLessEqual, BagComparison::kGreater,        BagComparison::kGreaterEqual,
    BagComparison::kDistinct,  BagComparison::kNotDistinct};

char const* name(BagComparison comparison) {
  switch (comparison) {
    case BagComparison::kEqual: return "=";
    case BagComparison::kNotEqual: return "<>";
    case BagComparison::kLess: return "<";
    case BagComparison::kLessEqual: return "<=";
    case BagComparison::kGreater: return ">";
    case BagComparison::kGreaterEqual: return ">=";
    case BagComparison::kDistinct: return "IS DISTINCT FROM";
    case BagComparison::kNotDistinct: return "IS NOT DISTINCT FROM";
  }
  return "?";
}

// SQL: whether `left OP member` is TRUE (a NULL comparison is not).
bool sql_true(BagComparison comparison, Key const& left, Key const& member) {
  if (comparison == BagComparison::kDistinct) {
    if (!left.has_value() || !member.has_value()) return left.has_value() != member.has_value();
    return *left != *member;
  }
  if (comparison == BagComparison::kNotDistinct) {
    if (!left.has_value() || !member.has_value()) return left.has_value() == member.has_value();
    return *left == *member;
  }
  if (!left.has_value() || !member.has_value()) return false;
  switch (comparison) {
    case BagComparison::kEqual: return *left == *member;
    case BagComparison::kNotEqual: return *left != *member;
    case BagComparison::kLess: return *left < *member;
    case BagComparison::kLessEqual: return *left <= *member;
    case BagComparison::kGreater: return *left > *member;
    case BagComparison::kGreaterEqual: return *left >= *member;
    default: return false;
  }
}

std::string describe(Key const& key) { return key.has_value() ? std::to_string(*key) : "NULL"; }

std::string describe(Bag const& bag) {
  std::string text = "[";
  for (std::size_t i = 0; i < bag.size(); ++i) text += (i ? ", " : "") + describe(bag[i]);
  return text + "]";
}

template <typename T>
T* upload(std::vector<T> const& host, rmm::cuda_stream_view stream) {
  T* device{};
  cuda(cudaMallocAsync(&device, std::max<std::size_t>(host.size(), 1) * sizeof(T), stream.value()),
       "allocate");
  if (!host.empty()) {
    cuda(cudaMemcpyAsync(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice,
                         stream.value()),
         "upload");
  }
  return device;
}

// A cudf-style null mask (bit i set: row i valid) of `keys`.
std::vector<std::uint32_t> mask_of(std::vector<Key> const& keys) {
  std::vector<std::uint32_t> mask((keys.size() + 31) / 32 + 1, 0);
  for (std::size_t i = 0; i < keys.size(); ++i) {
    if (keys[i].has_value()) mask[i / 32] |= 1u << (i % 32);
  }
  return mask;
}

std::vector<std::int64_t> values_of(std::vector<Key> const& keys) {
  std::vector<std::int64_t> values;
  for (auto const& key : keys) values.push_back(key.value_or(-999));
  return values;
}

// Every (left, bag) pair of `lefts` x `bags` under `comparison`, counted on
// the device; one count per pair, left-major.
std::vector<std::int64_t> device_counts(std::vector<Bag> const& bags, std::vector<Key> const& lefts,
                                        BagComparison comparison, rmm::cuda_stream_view stream,
                                        rmm::device_async_resource_ref mr) {
  std::vector<Key> members;
  std::vector<std::int64_t> offsets{0};
  for (auto const& bag : bags) {
    members.insert(members.end(), bag.begin(), bag.end());
    offsets.push_back(static_cast<std::int64_t>(members.size()));
  }
  auto* const member_values = upload(values_of(members), stream);
  auto* const member_mask = upload(mask_of(members), stream);
  auto* const member_offsets = upload(offsets, stream);
  // The members start one bit into their mask, as a sliced cudf column does.
  std::vector<Key> shifted{std::nullopt};
  shifted.insert(shifted.end(), members.begin(), members.end());
  auto* const shifted_values = upload(values_of(shifted), stream);
  auto* const shifted_mask = upload(mask_of(shifted), stream);
  auto const sorted = stage::sort_bags(shifted_values + 1, shifted_mask, 1, member_offsets,
                                       static_cast<std::int64_t>(bags.size()), stream, mr);
  auto const unshifted = stage::sort_bags(member_values, member_mask, 0, member_offsets,
                                          static_cast<std::int64_t>(bags.size()), stream, mr);
  std::vector<Key> pair_lefts;
  std::vector<std::int64_t> pair_bags;
  for (auto const& left : lefts) {
    for (std::size_t b = 0; b < bags.size(); ++b) {
      pair_lefts.push_back(left);
      pair_bags.push_back(static_cast<std::int64_t>(b));
    }
  }
  auto* const left_values = upload(values_of(pair_lefts), stream);
  auto* const left_mask = upload(mask_of(pair_lefts), stream);
  auto* const bag_ids = upload(pair_bags, stream);
  auto const pairs = static_cast<std::int64_t>(pair_bags.size());
  auto const counts = stage::count_bag_comparisons(sorted, bag_ids, left_values, left_mask, 0,
                                                   pairs, comparison, stream, mr);
  auto const again = stage::count_bag_comparisons(unshifted, bag_ids, left_values, left_mask, 0,
                                                  pairs, comparison, stream, mr);
  std::vector<std::int64_t> host(static_cast<std::size_t>(pairs));
  std::vector<std::int64_t> host_again(host.size());
  if (pairs != 0) {
    cuda(cudaMemcpyAsync(host.data(), counts.data(), host.size() * sizeof(std::int64_t),
                         cudaMemcpyDeviceToHost, stream.value()),
         "download");
    cuda(cudaMemcpyAsync(host_again.data(), again.data(), host.size() * sizeof(std::int64_t),
                         cudaMemcpyDeviceToHost, stream.value()),
         "download");
  }
  stream.synchronize();
  check(host == host_again, std::string{"mask offset 1 == 0 under "} + name(comparison));
  for (void* p : {static_cast<void*>(member_values), static_cast<void*>(member_mask),
                  static_cast<void*>(member_offsets), static_cast<void*>(shifted_values),
                  static_cast<void*>(shifted_mask), static_cast<void*>(left_values),
                  static_cast<void*>(left_mask), static_cast<void*>(bag_ids)}) {
    cuda(cudaFreeAsync(p, stream.value()), "free");
  }
  stream.synchronize();
  return host;
}

std::int64_t at(std::vector<Bag> const& bags, std::vector<Key> const& lefts,
                std::vector<std::int64_t> const& counts, Key const& left, Bag const& bag) {
  for (std::size_t l = 0; l < lefts.size(); ++l) {
    for (std::size_t b = 0; b < bags.size(); ++b) {
      if (lefts[l] == left && bags[b] == bag) return counts[l * bags.size() + b];
    }
  }
  return -1;
}

// The status boundary() reports when a CUB step of the helper fails with
// `error` on its size query (`on_size`) or on its run.
cugeo_geometry_cudf_status injected(cudaError_t error, bool on_size, rmm::cuda_stream_view stream,
                                    rmm::device_async_resource_ref mr) {
  return cugeo::geometry::cudf::detail::boundary(nullptr, [&] {
    stage::bag_comparison_detail::with_temporary(
        [&](void* storage, std::size_t& bytes) {
          if (storage == nullptr) bytes = 256;
          return (storage == nullptr) == on_size ? error : cudaSuccess;
        },
        "injected step", stream, mr);
  });
}

void injected_failures(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) {
  for (bool const on_size : {true, false}) {
    auto const where = std::string{on_size ? " on the size query" : " on the run"};
    check(injected(cudaErrorMemoryAllocation, on_size, stream, mr) ==
              CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
          "injected cudaErrorMemoryAllocation is ALLOCATION_FAILED" + where);
    check(injected(cudaErrorInvalidValue, on_size, stream, mr) ==
              CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
          "injected cudaErrorInvalidValue is INTERNAL_FAILURE" + where);
  }
}

}

int main() {
  // ctest keeps the whole output, so the initcheck entry's external-defect
  // waiver line, printed after thousands of reports, reaches its records
  // (bag_comparison_test.sanitizer.cmake).
  std::printf("CTEST_FULL_OUTPUT\n");
  std::fflush(stdout);
  rmm::cuda_stream stream;
  rmm::mr::cuda_memory_resource resource;
  rmm::device_async_resource_ref const mr{resource};
  Key const null{};
  std::vector<Bag> const bags{
      {},                                   // neither
      {null},                               // NULL members only
      {null, null},
      {10},                                 // valid members only
      {10, null},                           // both
      {30, 10, 20},                         // unsorted valid members
      {null, 20, 10, null, 20, 30, 10, 10},  // repeats and NULLs between
      {-5, 7, null, 7, 7},
  };
  std::vector<Key> const lefts{null, 10, 7, 20, -100, 100, 15};
  for (auto const comparison : kComparisons) {
    auto const counts = device_counts(bags, lefts, comparison, stream, mr);
    for (std::size_t l = 0; l < lefts.size(); ++l) {
      for (std::size_t b = 0; b < bags.size(); ++b) {
        std::int64_t truth = 0;
        for (auto const& member : bags[b]) truth += sql_true(comparison, lefts[l], member) ? 1 : 0;
        auto const got = counts[l * bags.size() + b];
        check(got == truth, describe(lefts[l]) + " " + name(comparison) + " " +
                                describe(bags[b]) + ": " + std::to_string(got) + ", want " +
                                std::to_string(truth));
      }
    }
  }
  // The NULL rules the match-bag reduction counts by.
  auto const count = [&](BagComparison comparison, Key const& left, Bag const& bag) {
    return at(bags, lefts, device_counts(bags, lefts, comparison, stream, mr), left, bag);
  };
  Bag const ten_null{10, null};
  check(count(BagComparison::kNotEqual, 10, ten_null) == 0, "10 <> [10, NULL] counts 0");
  check(count(BagComparison::kDistinct, 10, ten_null) == 1,
        "10 IS DISTINCT FROM [10, NULL] counts 1");
  check(count(BagComparison::kEqual, null, ten_null) == 0, "NULL = [10, NULL] counts 0");
  check(count(BagComparison::kNotDistinct, null, ten_null) == 1,
        "NULL IS NOT DISTINCT FROM [10, NULL] counts 1");
  // No bag and no pair.
  check(device_counts({}, lefts, BagComparison::kEqual, stream, mr).empty(), "no bag, no pair");
  injected_failures(stream, mr);
  if (g_failures != 0) {
    std::fprintf(stderr, "bag comparison: %d of %d checks FAILED\n", g_failures, g_checks);
    return 1;
  }
  std::printf("bag comparison counts (SQL truth table): %d checks PASS\n", g_checks);
  return 0;
}

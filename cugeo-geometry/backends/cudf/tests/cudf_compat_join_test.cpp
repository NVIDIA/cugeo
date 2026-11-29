// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudf_compat.hpp"
#include "support/host_io.hpp"

#include <cudf/column/column.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/table/table_view.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace compat = cugeo::geometry::cudf::detail::cudf_compat;

namespace {

int g_checks{};

#define CHECK(condition, ...)                                           \
  do {                                                                  \
    ++g_checks;                                                         \
    if (!(condition)) {                                                 \
      std::fprintf(stderr, "CHECK FAILED %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                                \
      std::fprintf(stderr, "\n");                                       \
      std::abort();                                                     \
    }                                                                   \
  } while (false)

void runtime(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
    std::abort();
  }
}

// A device resource that counts its allocations and, while armed, fails the
// `fail_at`-th (from 1) as RMM's limiting resources do (rmm::out_of_memory),
// or with `pool_error` as a CUDA memory pool does (::cuda::cuda_error with
// cudaErrorMemoryAllocation).
struct Failing final {
  struct Shared final {
    rmm::mr::cuda_memory_resource upstream;
    bool armed{};
    std::uint64_t allocations{};
    std::uint64_t fail_at{};
    std::uint64_t failures{};
    std::int64_t live_bytes{};
    bool pool_error{};
  };

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    ++shared->allocations;
    if (shared->armed && shared->allocations == shared->fail_at) {
      ++shared->failures;
      if (shared->pool_error) {
        throw ::cuda::cuda_error{cudaErrorMemoryAllocation, "injected join allocation failure"};
      }
      throw rmm::out_of_memory{"injected join allocation failure"};
    }
    auto* pointer =
        rmm::device_async_resource_ref{shared->upstream}.allocate(stream, bytes, alignment);
    shared->live_bytes += static_cast<std::int64_t>(bytes);
    return pointer;
  }
  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept {
    shared->live_bytes -= static_cast<std::int64_t>(bytes);
    rmm::device_async_resource_ref{shared->upstream}.deallocate(stream, pointer, bytes, alignment);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    auto* pointer = allocate(::cuda::stream_ref{cudaStream_t{}}, bytes, alignment);
    runtime(cudaStreamSynchronize(cudaStream_t{}));
    return pointer;
  }
  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
    runtime(cudaDeviceSynchronize());
    deallocate(::cuda::stream_ref{cudaStream_t{}}, pointer, bytes, alignment);
  }
  friend bool operator==(Failing const& left, Failing const& right) noexcept {
    return left.shared == right.shared;
  }
  friend bool operator!=(Failing const& left, Failing const& right) noexcept {
    return !(left == right);
  }
  friend constexpr void get_property(Failing const&, ::cuda::mr::device_accessible) noexcept {}

  Shared* shared;
};

using Any = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;

// Installs `resource` as the RMM current device resource for its scope.
class Current final {
 public:
  explicit Current(Any resource)
      : previous_(rmm::mr::set_current_device_resource(std::move(resource))) {}
  Current(Current const&) = delete;
  Current& operator=(Current const&) = delete;
  ~Current() { static_cast<void>(rmm::mr::set_current_device_resource(std::move(previous_))); }

 private:
  Any previous_;
};

// INT32 keys; nullopt is NULL.
using Keys = std::vector<std::optional<std::int32_t>>;
using Pairs = std::vector<std::pair<std::int32_t, std::int32_t>>;

std::unique_ptr<::cudf::column> upload(Keys const& keys, ::cuda::stream_ref stream,
                                     rmm::device_async_resource_ref resource) {
  auto const rows = static_cast<::cudf::size_type>(keys.size());
  std::vector<std::int32_t> values(keys.size());
  std::vector<::cudf::bitmask_type> mask((keys.size() + 31) / 32 + 1, 0);
  ::cudf::size_type nulls = 0;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    if (keys[i].has_value()) {
      values[i] = *keys[i];
      mask[i / 32] |= ::cudf::bitmask_type{1} << (i % 32);
    } else {
      ++nulls;
    }
  }
  rmm::device_buffer data(values.data(), values.size() * sizeof(std::int32_t), stream, resource);
  rmm::device_buffer valid{};
  if (nulls != 0) {
    valid = rmm::device_buffer(mask.data(), mask.size() * sizeof(::cudf::bitmask_type), stream,
                               resource);
  }
  runtime(cudaStreamSynchronize(stream.get()));
  return std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::INT32}, rows,
                                        std::move(data), std::move(valid), nulls);
}

Pairs oracle(Keys const& left, Keys const& right, ::cudf::null_equality nulls) {
  Pairs out;
  for (std::size_t i = 0; i < left.size(); ++i) {
    for (std::size_t j = 0; j < right.size(); ++j) {
      auto const both_null = !left[i].has_value() && !right[j].has_value();
      auto const equal = left[i].has_value() && right[j].has_value() && *left[i] == *right[j];
      if (equal || (both_null && nulls == ::cudf::null_equality::EQUAL)) {
        out.emplace_back(static_cast<std::int32_t>(i), static_cast<std::int32_t>(j));
      }
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

Pairs sorted_pairs(compat::join_pairs const& pairs, ::cuda::stream_ref stream) {
  CHECK(pairs.first != nullptr && pairs.second != nullptr, "pair vectors present");
  CHECK(pairs.first->size() == pairs.second->size(), "pair vectors of one length");
  using Indices = cugeo::geometry::cudf::test::DeviceValues<std::int32_t>;
  auto const [first, second] = cugeo::geometry::cudf::test::download_all(
      stream.get(), Indices{pairs.first->data(), pairs.first->size()},
      Indices{pairs.second->data(), pairs.second->size()});
  Pairs out;
  for (std::size_t i = 0; i < first.size(); ++i) out.emplace_back(first[i], second[i]);
  std::sort(out.begin(), out.end());
  return out;
}

struct Case final {
  std::string name;
  Keys left;
  Keys right;
};

std::vector<Case> cases() {
  Keys many;
  for (std::int32_t i = 0; i < 5000; ++i) {
    if (i % 97 == 0) {
      many.push_back(std::nullopt);
    } else {
      many.push_back(i % 613);
    }
  }
  Keys few{std::nullopt, 0, 1, 1, 7, 612, 612, 612, 9999};
  return {
      {"duplicates and NULLs, smaller right", many, few},
      {"duplicates and NULLs, smaller left", few, many},
      {"no NULLs", {1, 2, 3, 2, 1}, {2, 2, 4, 1}},
      {"no matches", {1, 2, 3}, {4, 5}},
      {"empty left", {}, {1, 2}},
      {"empty right", {1, 2}, {}},
  };
}

enum class Path { kCount, kFree };

// One join of `c` on `stream`, every allocation from `resource`.
compat::join_pairs join(Path path, Case const& c, ::cudf::null_equality nulls,
                        ::cuda::stream_ref stream, rmm::device_async_resource_ref resource,
                        std::size_t& counted) {
  auto const left = upload(c.left, stream, resource);
  auto const right = upload(c.right, stream, resource);
  ::cudf::table_view const left_view{{left->view()}};
  ::cudf::table_view const right_view{{right->view()}};
  if (path == Path::kFree) {
    auto pairs = compat::inner_join(left_view, right_view, nulls, stream, resource);
    counted = pairs.first->size();
    return pairs;
  }
  ::cudf::hash_join const table{right_view, nulls, stream, resource};
  compat::inner_join_count const count{table, left_view, stream};
  counted = count.size();
  return count.retrieve(resource);
}

void joins_fail_cleanly() {
  rmm::cuda_stream stream_owner;
  ::cuda::stream_ref const stream{stream_owner.value()};
  Failing::Shared shared;
  Failing const failing{&shared};
  Current const current{Any{failing}};
  rmm::device_async_resource_ref const resource{rmm::mr::get_current_device_resource_ref()};
  for (auto const path : {Path::kCount, Path::kFree}) {
    for (auto const nulls : {::cudf::null_equality::EQUAL, ::cudf::null_equality::UNEQUAL}) {
      for (auto const& c : cases()) {
        auto const label = std::string{path == Path::kCount ? "count" : "free"} + " " +
                           (nulls == ::cudf::null_equality::EQUAL ? "EQUAL" : "UNEQUAL") + " " +
                           c.name;
        auto const want = oracle(c.left, c.right, nulls);
        shared.allocations = 0;
        shared.armed = false;
        std::size_t counted{};
        auto const whole = sorted_pairs(join(path, c, nulls, stream, resource, counted), stream);
        auto const allocations = shared.allocations;
        CHECK(whole == want, "[%s] %zu pairs, oracle %zu", label.c_str(), whole.size(),
              want.size());
        CHECK(counted == want.size(), "[%s] counted %zu, oracle %zu", label.c_str(), counted,
              want.size());
        CHECK(shared.live_bytes == 0, "[%s] %lld bytes held after the join", label.c_str(),
              static_cast<long long>(shared.live_bytes));
        std::uint64_t raised = 0;
        for (std::uint64_t at = 1; at <= allocations; ++at) {
          shared.allocations = 0;
          shared.failures = 0;
          shared.fail_at = at;
          shared.armed = true;
          auto caught = false;
          try {
            std::size_t ignored{};
            static_cast<void>(join(path, c, nulls, stream, resource, ignored));
          } catch (rmm::out_of_memory const&) {
            caught = true;
          }
          shared.armed = false;
          runtime(cudaStreamSynchronize(stream.get()));
          CHECK(caught && shared.failures == 1,
                "[%s] allocation %llu of %llu: caught %d, %llu failures", label.c_str(),
                static_cast<unsigned long long>(at), static_cast<unsigned long long>(allocations),
                static_cast<int>(caught), static_cast<unsigned long long>(shared.failures));
          CHECK(shared.live_bytes == 0, "[%s] allocation %llu: %lld bytes held", label.c_str(),
                static_cast<unsigned long long>(at), static_cast<long long>(shared.live_bytes));
          ++raised;
        }
        std::size_t again_counted{};
        auto const again =
            sorted_pairs(join(path, c, nulls, stream, resource, again_counted), stream);
        CHECK(again == want, "[%s] after the failures: %zu pairs", label.c_str(), again.size());
        std::printf("%s: %llu allocations, each raised rmm::out_of_memory (%llu)\n",
                    label.c_str(), static_cast<unsigned long long>(allocations),
                    static_cast<unsigned long long>(raised));
      }
    }
  }
}

// Child process: hash_join::inner_join_size with each of its allocations
// failing in turn. Exits 0 when every failure is raised as an exception (a
// CUB scratch failure arrives as ::cudf::cuda_error); a failure that
// terminates the process aborts the child instead.
[[noreturn]] void raw_size_child() {
  rmm::cuda_stream stream_owner;
  ::cuda::stream_ref const stream{stream_owner.value()};
  Failing::Shared shared;
  Failing const failing{&shared};
  Current const current{Any{failing}};
  rmm::device_async_resource_ref const resource{rmm::mr::get_current_device_resource_ref()};
  auto const c = cases().front();
  auto const left = upload(c.left, stream, resource);
  auto const right = upload(c.right, stream, resource);
  ::cudf::table_view const left_view{{left->view()}};
  ::cudf::table_view const right_view{{right->view()}};
  ::cudf::hash_join const table{right_view, ::cudf::null_equality::EQUAL,
                              stream, resource};
  shared.allocations = 0;
  static_cast<void>(table.inner_join_size(left_view, stream));
  auto const allocations = shared.allocations;
  for (std::uint64_t at = 1; at <= allocations; ++at) {
    shared.allocations = 0;
    shared.fail_at = at;
    shared.armed = true;
    try {
      static_cast<void>(table.inner_join_size(left_view, stream));
    } catch (std::exception const&) {
    }
    shared.armed = false;
  }
  std::_Exit(0);
}

void raw_size_raises() {
  std::fflush(stdout);
  auto const child = ::fork();
  CHECK(child >= 0, "fork");
  if (child == 0) raw_size_child();
  int status = 0;
  CHECK(::waitpid(child, &status, 0) == child, "waitpid");
  auto const aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
  auto const exited = WIFEXITED(status) && WEXITSTATUS(status) == 0;
  std::printf("hash_join::inner_join_size under failing allocations: %s\n",
              exited ? "raised" : (aborted ? "terminated" : "other"));
  CHECK(exited, "inner_join_size child status %d: expected every failure raised", status);
}

// The build row of each probe key (NULL equal to NULL), or JoinNoMatch.
std::vector<std::int32_t> distinct_oracle(Keys const& build, Keys const& probe) {
  std::vector<std::int32_t> out;
  for (auto const& key : probe) {
    auto const at = std::find(build.begin(), build.end(), key);
    out.push_back(at == build.end() ? ::cudf::JoinNoMatch
                                    : static_cast<std::int32_t>(at - build.begin()));
  }
  return out;
}

// One distinct_index over `build` probed with `probe`, every allocation from
// `resource` (also the RMM current device resource).
std::vector<std::int32_t> distinct_find(::cudf::column_view build, ::cudf::column_view probe,
                                        ::cuda::stream_ref stream,
                                        rmm::device_async_resource_ref resource) {
  compat::distinct_index const index{::cudf::table_view{{build}}, stream, resource};
  auto const rows = index.find(::cudf::table_view{{probe}}, stream, resource);
  std::vector<std::int32_t> out(rows->size());
  if (!out.empty()) {
    runtime(cudaMemcpyAsync(out.data(), rows->data(), out.size() * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, stream.get()));
  }
  runtime(cudaStreamSynchronize(stream.get()));
  return out;
}

// distinct_index's build and probe with each allocation of the RMM current
// device resource failing in turn, reported as rmm::out_of_memory and as a
// CUDA pool's ::cuda::cuda_error: each raises rmm::out_of_memory, frees every
// byte it took, and the next run equals the oracle.
void distinct_index_fails_cleanly() {
  rmm::cuda_stream stream_owner;
  ::cuda::stream_ref const stream{stream_owner.value()};
  Failing::Shared shared;
  Failing const failing{&shared};
  Current const current{Any{failing}};
  rmm::device_async_resource_ref const resource{rmm::mr::get_current_device_resource_ref()};
  Keys build{std::nullopt};
  for (std::int32_t i = 0; i < 3000; ++i) build.push_back(i * 7 - 1000);
  Keys probe;
  for (std::int32_t i = 0; i < 5000; ++i) {
    probe.push_back(i % 89 == 0 ? std::optional<std::int32_t>{} : (i * 13) % 25000 - 1000);
  }
  auto const want = distinct_oracle(build, probe);
  auto const built = upload(build, stream, resource);
  auto const probed = upload(probe, stream, resource);
  auto const uploaded = shared.live_bytes;
  shared.allocations = 0;
  CHECK(distinct_find(built->view(), probed->view(), stream, resource) == want,
        "distinct_index: rows differ");
  auto const allocations = shared.allocations;
  CHECK(shared.live_bytes == uploaded && allocations > 1,
        "distinct_index: %lld bytes held, %llu allocations",
        static_cast<long long>(shared.live_bytes - uploaded),
        static_cast<unsigned long long>(allocations));
  for (auto const pool_error : {false, true}) {
    shared.pool_error = pool_error;
    for (std::uint64_t at = 1; at <= allocations; ++at) {
      shared.allocations = 0;
      shared.failures = 0;
      shared.fail_at = at;
      shared.armed = true;
      auto caught = false;
      try {
        static_cast<void>(distinct_find(built->view(), probed->view(), stream, resource));
      } catch (rmm::out_of_memory const&) {
        caught = true;
      }
      shared.armed = false;
      runtime(cudaStreamSynchronize(stream.get()));
      CHECK(caught && shared.failures == 1 && shared.live_bytes == uploaded,
            "distinct_index (%s): allocation %llu of %llu: caught %d, %lld bytes held",
            pool_error ? "pool error" : "out of memory", static_cast<unsigned long long>(at),
            static_cast<unsigned long long>(allocations), static_cast<int>(caught),
            static_cast<long long>(shared.live_bytes - uploaded));
    }
  }
  shared.pool_error = false;
  CHECK(distinct_find(built->view(), probed->view(), stream, resource) == want,
        "distinct_index: rows differ after the failures");
  std::printf("distinct_index: %llu allocations, each raised rmm::out_of_memory\n",
              static_cast<unsigned long long>(allocations));
}

}

int main() {
  raw_size_raises();
  joins_fail_cleanly();
  distinct_index_fails_cleanly();
  std::printf("cudf_compat_join_test: %d checks passed\n", g_checks);
  return 0;
}

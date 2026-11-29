// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_executor_support.hpp"

#include "device_memory_limit.hpp"
#include "device_memory_pool.hpp"
#include "device_memory_router.hpp"
#include "staging_call.hpp"

#include <cuda/memory_resource>
#include <cuda/stream_ref>
#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace detail = cugeo::geometry::cudf::detail;
using AnyResource = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
using detail::RouterAllocation;

void cuda_runtime_check(cudaError_t status) {
  CHECK(status == cudaSuccess, "CUDA %s", cudaGetErrorString(status));
}

// The Q1-, Q2- and Q3-shaped oracle programs with their oracle cases.
struct OracleQuery final {
  char const* oracle_case;
  Build build;
  bool both_tables;
  bool streamed;
};

std::vector<OracleQuery> oracle_queries() {
  std::vector<OracleQuery> queries;
  for (bool const streamed : {false, true}) {
    queries.push_back({"q1_generic",
                       [](auto& b) { sb::build_q1_generic(b, {"POINT (5 5)", 3.0, 5}); }, false,
                       streamed});
    queries.push_back({"q2_generic", [](auto& b) { sb::build_q2_generic(b, {"Z1"}); }, true,
                       streamed});
    queries.push_back({"q3_generic",
                       [](auto& b) {
                         sb::build_q3_generic(b, {oracle::kQ3PolygonWkt, 1.0, trip::kPickupTsUs});
                       },
                       false, streamed});
  }
  return queries;
}

Run run_query(Executor& executor, Tables& tables, OracleQuery const& query) {
  return execute(executor, query.build, query.both_tables ? both(tables) : trip_only(tables),
                 query.streamed ? &tables.chunks : nullptr);
}

void compare_query(OracleQuery const& query, Run const& run) {
  CompareOptions options;
  if (std::string_view{query.oracle_case} == "q3_generic") options.approximate = {4};
  compare_case(query.oracle_case, run, find_case(query.oracle_case), options);
}


void escape() {
  Context context;
  CHECK(detail::device_temporaries_routed(0), "the router is not the current resource");
  cuda_runtime_check(cudaSetDevice(0));
  cudaStream_t stream{};
  cuda_runtime_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  router_coverage::Counter counter;
  auto* const previous = detail::observe_router_allocations(&counter);
  detail::DeviceMemoryLimit limit{AnyResource{rmm::mr::cuda_memory_resource{}}, 0};
  limit.route_temporaries_of(0, true);
  auto const allocate_free = [&] {
    auto current = rmm::mr::get_current_device_resource_ref();
    auto* pointer = current.allocate(::cuda::stream_ref{stream}, 256, 256);
    CHECK(pointer != nullptr, "allocation");
    current.deallocate(::cuda::stream_ref{stream}, pointer, 256, 256);
  };
  {
    detail::StagingCallBinding call{0};
    detail::DeviceMemoryBinding bound{&limit};
    allocate_free();
  }
  allocate_free();
  auto const clean = counter.snapshot();
  {
    detail::StagingCallBinding call{0};
    allocate_free();
  }
  auto const escaped = counter.snapshot() - clean;
  detail::observe_router_allocations(previous);
  cuda_runtime_check(cudaStreamSynchronize(stream));
  cuda_runtime_check(cudaStreamDestroy(stream));
  CHECK(clean.routed.allocations == 1 && clean.routed.bytes == 256, "routed %s",
        router_coverage::format(clean).c_str());
  CHECK(clean.unrouted_outside_call.allocations == 1, "outside a call %s",
        router_coverage::format(clean).c_str());
  CHECK(!router_coverage::escape(clean).has_value(), "a routed allocation failed the verdict");
  CHECK(escaped.unrouted_in_call.allocations == 1 && escaped.unrouted_in_call.bytes == 256,
        "escape %s", router_coverage::format(escaped).c_str());
  CHECK(router_coverage::escape(escaped).has_value(), "the verdict missed a deliberate escape");
  g_checks += 5;
}


// releasing_routed_on_throw: a call that throws returns the routed blocks it
// left live (stream-ordered and synchronous) and none its own objects freed
// while it unwound; a block allocated before it,
// by an enclosing call, by a call that returns, or on another thread at an
// address the call freed stays charged and usable.
void released_on_throw() {
  Context context;
  cuda_runtime_check(cudaSetDevice(0));
  cudaStream_t stream{};
  cuda_runtime_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  ::cuda::stream_ref const ref{stream};
  detail::DeviceMemoryLimit limit{AnyResource{rmm::mr::cuda_memory_resource{}}, 0};
  limit.route_temporaries_of(0, true);
  constexpr std::size_t kBytes = 256;
  auto current = rmm::mr::get_current_device_resource_ref();
  auto const throws = [](auto&& body) {
    try {
      detail::releasing_routed_on_throw([&] {
        body();
        throw std::runtime_error{"call failed"};
      });
    } catch (std::runtime_error const&) {
      return true;
    }
    return false;
  };
  detail::DeviceMemoryBinding bound{&limit};
  auto* const before = current.allocate(ref, kBytes, 256);
  void* elsewhere = nullptr;
  CHECK(throws([&] {
          (void)current.allocate(ref, kBytes, 256);
          (void)current.allocate_sync(kBytes, 256);
          auto* const freed = current.allocate(ref, kBytes, 256);
          current.deallocate(ref, freed, kBytes, 256);
          rmm::device_buffer owned{kBytes, ref, current};
          std::thread other{[&] {
            detail::DeviceMemoryBinding other_bound{&limit};
            elsewhere = current.allocate(ref, kBytes, 256);
          }};
          other.join();
        }),
        "the call did not throw");
  CHECK(limit.used_bytes() == 2 * kBytes, "after a failed call: %llu bytes charged",
        static_cast<unsigned long long>(limit.used_bytes()));
  void* enclosing = nullptr;
  void* returned = nullptr;
  detail::releasing_routed_on_throw([&] {
    enclosing = current.allocate(ref, kBytes, 256);
    CHECK(throws([&] { (void)current.allocate(ref, kBytes, 256); }), "the inner call did not throw");
    returned = detail::releasing_routed_on_throw([&] { return current.allocate(ref, kBytes, 256); });
  });
  CHECK(limit.used_bytes() == 4 * kBytes, "after a nested failed call: %llu bytes charged",
        static_cast<unsigned long long>(limit.used_bytes()));
  for (auto* const block : {before, elsewhere, enclosing, returned}) {
    cuda_runtime_check(cudaMemsetAsync(block, 0, kBytes, stream));
    current.deallocate(ref, block, kBytes, 256);
  }
  cuda_runtime_check(cudaStreamSynchronize(stream));
  CHECK(limit.used_bytes() == 0, "%llu bytes still charged",
        static_cast<unsigned long long>(limit.used_bytes()));
  bound.release();
  cuda_runtime_check(cudaStreamDestroy(stream));
  g_checks += 5;
}

// The context limits a thread's routed allocations were charged to.
thread_local std::set<void const*>* routed_owners = nullptr;

class Attribution final : public detail::RouterObserver {
 public:
  void allocated(RouterAllocation kind, void const* owner, std::size_t) noexcept override {
    if (kind == RouterAllocation::unrouted_in_call) escaped.fetch_add(1);
    if (kind == RouterAllocation::routed && routed_owners != nullptr) {
      routed_owners->insert(owner);
    }
  }
  std::atomic<std::uint64_t> escaped{0};
};

void attribution() {
  constexpr int kRounds = 3;
  Context first;
  Context second;
  Tables first_tables = import_tables(first);
  Tables second_tables = import_tables(second);
  CHECK(detail::device_temporaries_routed(0), "the router is not the current resource");
  auto const queries = oracle_queries();
  Attribution observer;
  auto* const previous = detail::observe_router_allocations(&observer);
  struct Worker final {
    Context* context;
    Tables* tables;
    std::set<void const*> owners;
    std::vector<Run> runs;
  };
  std::array<Worker, 2> workers{Worker{&first, &first_tables, {}, {}},
                                Worker{&second, &second_tables, {}, {}}};
  std::barrier start{2};
  auto const work = [&](Worker& worker) {
    routed_owners = &worker.owners;
    Executor executor{*worker.context};
    start.arrive_and_wait();
    for (int round = 0; round < kRounds; ++round) {
      for (auto const& query : queries) {
        worker.runs.push_back(run_query(executor, *worker.tables, query));
      }
    }
    routed_owners = nullptr;
  };
  std::thread one{work, std::ref(workers[0])};
  std::thread two{work, std::ref(workers[1])};
  one.join();
  two.join();
  detail::observe_router_allocations(previous);
  for (auto const& worker : workers) {
    for (std::size_t i = 0; i < worker.runs.size(); ++i) {
      compare_query(queries[i % queries.size()], worker.runs[i]);
    }
  }
  CHECK(observer.escaped.load() == 0, "%llu allocations passed the router unrouted inside a call",
        static_cast<unsigned long long>(observer.escaped.load()));
  for (auto const& worker : workers) {
    CHECK(worker.owners.size() == 1, "a thread's routed allocations went to %zu contexts",
          worker.owners.size());
  }
  CHECK(*workers[0].owners.begin() != *workers[1].owners.begin(),
        "both threads' routed allocations went to one context");
  g_checks += 4;
  release_tables(first_tables);
  release_tables(second_tables);
}


void parquet_read() {
  ContextResources resources;
  resources.maximum_rows = 1 << 20;
  resources.input_device_bytes = 256 * kMiB;
  resources.composite_device_bytes = 512 * kMiB;
  Context context{resources};
  router_coverage::Counter counter;
  auto* const previous = detail::observe_router_allocations(&counter);
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  std::string const path{CUGEO_GEOMETRY_CUDF_ROUTER_PARQUET};
  descriptor.path = bytes(path);
  cugeo_geometry_cudf_parquet_source* source{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_parquet_source_open(context.value, &descriptor, &source, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "open %s: %s", path.c_str(), diag.message);
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_info);
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_parquet_source_get_info(source, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "source info");
  std::vector<std::string> names;
  for (std::uint64_t c = 0; c < info.column_count; ++c) {
    auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    diag = diagnostic();
    CHECK(cugeo_geometry_cudf_parquet_source_get_column_info(source, c, &column, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "column info %llu", static_cast<unsigned long long>(c));
    names.emplace_back(reinterpret_cast<char const*>(column.name.data), column.name.size);
  }
  std::vector<cugeo_geometry_cudf_bytes> columns;
  for (auto const& name : names) columns.push_back(bytes(name));
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = columns.size();
  projection.columns = columns.data();
  projection.input_id = bytes("trip");
  projection.row_domain_name = bytes("trip-rows");
  cugeo_geometry_cudf_table* table{};
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_parquet_source_read(source, &projection, &table, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "read: %s", diag.message);
  auto table_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_table_get_info(table, &table_info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "table info");
  cugeo_geometry_cudf_table_release(table);
  cugeo_geometry_cudf_parquet_source_release(source);
  detail::observe_router_allocations(previous);
  auto const counts = counter.snapshot();
  std::printf("[router coverage] parquet_read %zu columns, %llu rows: %s\n", names.size(),
              static_cast<unsigned long long>(table_info.row_count),
              router_coverage::format(counts).c_str());
  CHECK(table_info.row_count == info.row_count, "read %llu of %llu rows",
        static_cast<unsigned long long>(table_info.row_count),
        static_cast<unsigned long long>(info.row_count));
  CHECK(counts.routed.allocations != 0, "the read routed nothing");
  auto const escaped = router_coverage::escape(counts);
  CHECK(!escaped.has_value(), "parquet read: %s", escaped->c_str());
  g_checks += 3;
}


constexpr int kRepetitions = 5;

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

// Runs `pair` `iterations` times on each of `threads` threads, each with its
// own stream, after `enter` on each thread, and returns the median over
// kRepetitions of the wall nanoseconds per pair one thread saw.
double time_pairs(int threads, int iterations, std::function<void()> const& enter,
                  std::function<void(::cuda::stream_ref)> const& pair) {
  std::vector<double> samples;
  for (int repetition = 0; repetition < kRepetitions; ++repetition) {
    std::barrier ready{threads + 1};
    std::barrier done{threads + 1};
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
      workers.emplace_back([&] {
        cuda_runtime_check(cudaSetDevice(0));
        cudaStream_t stream{};
        cuda_runtime_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        enter();
        pair(::cuda::stream_ref{stream});
        ready.arrive_and_wait();
        for (int i = 0; i < iterations; ++i) pair(::cuda::stream_ref{stream});
        done.arrive_and_wait();
        cuda_runtime_check(cudaStreamSynchronize(stream));
        cuda_runtime_check(cudaStreamDestroy(stream));
      });
    }
    ready.arrive_and_wait();
    auto const started = std::chrono::steady_clock::now();
    done.arrive_and_wait();
    auto const elapsed = std::chrono::steady_clock::now() - started;
    for (auto& worker : workers) worker.join();
    samples.push_back(std::chrono::duration<double, std::nano>(elapsed).count() / iterations);
  }
  return median(samples);
}

void cost() {
  cuda_runtime_check(cudaSetDevice(0));
  auto const* pool = detail::device_pool(0, detail::real_device_pool_ops());
  CHECK(pool != nullptr, "device 0 has no stream-ordered pool");
  AnyResource pool_resource{::cuda::device_memory_pool_ref{pool->handle()}};
  detail::DeviceMemoryLimit limit{*pool, 0};
  limit.route_temporaries_of(0, true);
  AnyResource limited{limit.resource()};
  AnyResource router = detail::make_device_memory_router(AnyResource{pool_resource}, 0);
  std::printf("router cost: ns per allocate/free pair, median of %d repetitions; overhead is "
              "against the row it names\n",
              kRepetitions);
  std::printf("%8s %7s %-28s %10s %10s\n", "bytes", "threads", "path", "ns/pair", "overhead");
  auto const nothing = [] {};
  auto const bind = [&] {
    static thread_local std::optional<detail::DeviceMemoryBinding> binding;
    binding.emplace(&limit);
  };
  for (std::size_t const bytes : {std::size_t{8}, std::size_t{256}, std::size_t{65536}}) {
    for (int const threads : {1, 2, 4, 8, 16}) {
      int const iterations = 20000 / threads + 2000;
      auto const through = [bytes](rmm::device_async_resource_ref resource) {
        return [resource, bytes](::cuda::stream_ref stream) mutable {
          auto* pointer = resource.allocate(stream, bytes, 256);
          resource.deallocate(stream, pointer, bytes, 256);
        };
      };
      auto const through_current = [bytes](::cuda::stream_ref stream) {
        auto resource = rmm::mr::get_current_device_resource_ref();
        auto* pointer = resource.allocate(stream, bytes, 256);
        resource.deallocate(stream, pointer, bytes, 256);
      };
      auto const row = [&](char const* path, double ns, double baseline, char const* against) {
        std::printf("%8zu %7d %-28s %10.1f %+9.1f %s\n", bytes, threads, path, ns, ns - baseline,
                    against);
      };
      auto const direct = time_pairs(threads, iterations, nothing,
                                     through(rmm::device_async_resource_ref{pool_resource}));
      row("pool", direct, direct, "pool");
      auto previous = rmm::mr::set_current_device_resource(AnyResource{pool_resource});
      auto const current_pool = time_pairs(threads, iterations, nothing, through_current);
      row("current=pool", current_pool, direct, "pool");
      auto const charged =
          time_pairs(threads, iterations, nothing, through(rmm::device_async_resource_ref{limited}));
      row("limit", charged, direct, "pool");
      rmm::mr::set_current_device_resource(AnyResource{router});
      auto const unbound = time_pairs(threads, iterations, nothing, through_current);
      row("current=router unbound", unbound, current_pool, "current=pool");
      {
        // One routed block live: every unbound free looks its pointer up.
        detail::DeviceMemoryBinding bound{&limit};
        auto current = rmm::mr::get_current_device_resource_ref();
        auto* live = current.allocate_sync(256, 256);
        bound.release();
        auto const unbound_live = time_pairs(threads, iterations, nothing, through_current);
        row("current=router unbound+live", unbound_live, current_pool, "current=pool");
        current.deallocate_sync(live, 256, 256);
      }
      auto const bound = time_pairs(threads, iterations, bind, through_current);
      row("current=router bound", bound, charged, "limit");
      rmm::mr::set_current_device_resource(std::move(previous));
    }
  }
  CHECK(limit.used_bytes() == 0, "%llu bytes still charged",
        static_cast<unsigned long long>(limit.used_bytes()));
  ++g_checks;
}


void host_overhead() {
  constexpr int kHostThreads = 4;
  constexpr std::size_t kBytes = 256;
  constexpr auto kWindow = std::chrono::milliseconds{1500};
  cuda_runtime_check(cudaSetDevice(0));
  auto const* pool = detail::device_pool(0, detail::real_device_pool_ops());
  CHECK(pool != nullptr, "device 0 has no stream-ordered pool");
  AnyResource pool_resource{::cuda::device_memory_pool_ref{pool->handle()}};
  AnyResource router = detail::make_device_memory_router(AnyResource{pool_resource}, 0);
  // Made while the pool is current, so the contexts install no router of
  // their own and their calls bind to whichever resource is current.
  auto previous = rmm::mr::set_current_device_resource(AnyResource{pool_resource});
  Context first;
  Context second;
  Tables first_tables = import_tables(first);
  Tables second_tables = import_tables(second);
  auto const queries = oracle_queries();
  std::printf("host overhead: %d host threads, %zu-byte allocate/free pairs through the current "
              "resource, %lld ms windows, median of %d\n",
              kHostThreads, kBytes, static_cast<long long>(kWindow.count()), kRepetitions);
  std::printf("%-8s %-7s %10s %14s\n", "current", "queries", "ns/pair", "executions/s");
  for (bool const routed : {false, true}) {
    rmm::mr::set_current_device_resource(routed ? AnyResource{router} : AnyResource{pool_resource});
    for (bool const busy : {false, true}) {
      std::vector<double> pair_ns;
      std::vector<double> rates;
      for (int repetition = 0; repetition < kRepetitions; ++repetition) {
        std::atomic<bool> stop{false};
        std::atomic<std::uint64_t> executions{0};
        std::vector<std::thread> query_threads;
        if (busy) {
          for (auto const& [context, tables] : {std::pair{&first, &first_tables},
                                                std::pair{&second, &second_tables}}) {
            query_threads.emplace_back([&stop, &executions, &queries, context = context,
                                        tables = tables] {
              Executor executor{*context};
              while (!stop.load()) {
                for (auto const& query : queries) {
                  auto const run = run_query(executor, *tables, query);
                  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "%s: %s", query.oracle_case,
                        run.message.c_str());
                  executions.fetch_add(1);
                }
              }
            });
          }
          std::this_thread::sleep_for(std::chrono::milliseconds{200});
        }
        std::atomic<std::uint64_t> pairs{0};
        std::barrier ready{kHostThreads + 1};
        std::atomic<bool> host_stop{false};
        std::vector<std::thread> host_threads;
        for (int t = 0; t < kHostThreads; ++t) {
          host_threads.emplace_back([&] {
            cuda_runtime_check(cudaSetDevice(0));
            cudaStream_t stream{};
            cuda_runtime_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            std::uint64_t done = 0;
            ready.arrive_and_wait();
            while (!host_stop.load(std::memory_order_relaxed)) {
              auto resource = rmm::mr::get_current_device_resource_ref();
              auto* pointer = resource.allocate(::cuda::stream_ref{stream}, kBytes, 256);
              resource.deallocate(::cuda::stream_ref{stream}, pointer, kBytes, 256);
              ++done;
            }
            pairs.fetch_add(done);
            cuda_runtime_check(cudaStreamSynchronize(stream));
            cuda_runtime_check(cudaStreamDestroy(stream));
          });
        }
        ready.arrive_and_wait();
        auto const executions_before = executions.load();
        auto const started = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(kWindow);
        host_stop.store(true);
        for (auto& thread : host_threads) thread.join();
        auto const seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        auto const ran = executions.load() - executions_before;
        stop.store(true);
        for (auto& thread : query_threads) thread.join();
        CHECK(pairs.load() != 0, "no host allocation ran");
        pair_ns.push_back(seconds * 1e9 * kHostThreads / static_cast<double>(pairs.load()));
        rates.push_back(static_cast<double>(ran) / seconds);
      }
      std::printf("%-8s %-7s %10.1f %14.1f\n", routed ? "router" : "pool", busy ? "running" : "none",
                  median(pair_ns), median(rates));
    }
  }
  release_tables(first_tables);
  release_tables(second_tables);
  rmm::mr::set_current_device_resource(std::move(previous));
  ++g_checks;
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  sections("escape", [] { escape(); });
  sections("released_on_throw", [] { released_on_throw(); });
  sections("attribution", [] { attribution(); });
  sections("parquet_read", [] { parquet_read(); });
  sections.named_only("cost", [] { cost(); });
  sections.named_only("host_overhead", [] { host_overhead(); });
  sections.finish();
  std::printf("live stage router: %d checks: PASS\n", g_checks);
  return 0;
}

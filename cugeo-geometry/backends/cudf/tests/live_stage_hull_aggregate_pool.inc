// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The `pool_errors` and `pool_exhaustion` sections of
// live_stage_hull_aggregate_test.cpp (included there, after the allocator
// sections).

namespace {

// Expects `allocate` to throw rmm::out_of_memory (oom) or ::cuda::cuda_error
// with `status`, never anything else.
template <class Allocate>
void expect_failure(char const* label, bool oom, cudaError_t status, Allocate&& allocate) {
  try {
    static_cast<void>(allocate());
    CHECK(false, "[%s] allocation succeeded", label);
  } catch (rmm::out_of_memory const& error) {
    CHECK(oom, "[%s] out of memory for a CUDA error: %s", label, error.what());
  } catch (::cuda::cuda_error const& error) {
    CHECK(!oom && error.status() == status, "[%s] cuda_error %d", label,
          static_cast<int>(error.status()));
  } catch (std::exception const& error) {
    CHECK(false, "[%s] unexpected exception: %s", label, error.what());
  }
  ++g_checks;
}

void pool_errors(Context const& context) {
  using cugeo::geometry::cudf::detail::DeviceMemoryLimit;
  using cugeo::geometry::cudf::detail::SpatialChildAllocator;
  CurrentContext current(context.cuda());
  // An upstream that throws what a CCCL resource throws.
  {
    FakeUpstream upstream;
    DeviceMemoryLimit limit{::cuda::mr::any_resource<::cuda::mr::device_accessible>{upstream}, 0};
    auto resource = limit.resource();
    ::cuda::stream_ref const stream{cudaStream_t{}};
    for (auto const failure : {FakeUpstream::kCudaOutOfMemory, FakeUpstream::kCudaInvalidValue}) {
      upstream.shared->failure = failure;
      auto const oom = failure == FakeUpstream::kCudaOutOfMemory;
      auto const status = oom ? cudaErrorMemoryAllocation : cudaErrorInvalidValue;
      auto const* label = oom ? "fake exhausted" : "fake invalid value";
      expect_failure(label, oom, status, [&] { return resource.allocate(stream, kMiB, kGranule); });
      expect_failure(label, oom, status, [&] { return resource.allocate_sync(kMiB, kGranule); });
      CHECK(limit.used_bytes() == 0, "[%s] %llu left charged", label,
            static_cast<unsigned long long>(limit.used_bytes()));
      ++g_checks;
    }
  }
  // A real pool the driver refuses past 32 MiB.
  ::cuda::memory_pool_properties properties{};
  properties.max_pool_size = 32 * kMiB;
  ::cuda::device_memory_pool capped{::cuda::device_ref{0}, properties};
  cugeo::geometry::cudf::detail::DevicePool const pool{capped.get(),
                                              cugeo::geometry::cudf::detail::real_device_pool_ops()};
  CUstream stream_handle{};
  CHECK(cuStreamCreate(&stream_handle, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS, "stream");
  ::cuda::stream_ref const stream{reinterpret_cast<cudaStream_t>(stream_handle)};
  {
    DeviceMemoryLimit limit{pool, 0};
    auto resource = limit.resource();
    auto* held = resource.allocate(stream, 16 * kMiB, kGranule);
    // The driver's own refusal, unwrapped, is a cuda_error.
    expect_failure("driver", false, cudaErrorMemoryAllocation, [&] {
      return ::cuda::device_memory_pool_ref{capped.get()}.allocate(stream, 32 * kMiB, kGranule);
    });
    expect_failure("pool stream-ordered", true, cudaSuccess,
                   [&] { return resource.allocate(stream, 32 * kMiB, kGranule); });
    expect_failure("pool synchronous", true, cudaSuccess,
                   [&] { return resource.allocate_sync(32 * kMiB, kGranule); });
    limit.bind_sync_stream(context.cuda(), stream_handle);
    expect_failure("pool bound stream", true, cudaSuccess,
                   [&] { return resource.allocate_sync(32 * kMiB, kGranule); });
    SpatialChildAllocator child{limit};
    auto const& callbacks = child.callbacks();
    void* out = nullptr;
    auto const got =
        callbacks.allocate(callbacks.user_data, 32 * kMiB, kGranule, stream_handle, &out);
    CHECK(got == CUGEO_GEOMETRY_CUDA_CAPACITY, "child status %d for the exhausted pool", got);
    CHECK(limit.used_bytes() == 16 * kMiB, "%llu charged after the refusals",
          static_cast<unsigned long long>(limit.used_bytes()));
    // The pool still serves what fits.
    auto* more = resource.allocate(stream, 8 * kMiB, kGranule);
    resource.deallocate(stream, more, 8 * kMiB, kGranule);
    resource.deallocate(stream, held, 16 * kMiB, kGranule);
    CHECK(cuStreamSynchronize(stream_handle) == CUDA_SUCCESS, "stream sync");
    CHECK(limit.used_bytes() == 0, "%llu left charged",
          static_cast<unsigned long long>(limit.used_bytes()));
    g_checks += 4;
  }
  CHECK(cuStreamDestroy(stream_handle) == CUDA_SUCCESS, "stream destroy");
  ++g_checks;
}

// Fails each of the pool allocations of one run in turn (every `stride`-th),
// as running out of memory, and every fifth as an invalid value.
void pool_exhaustion(HullTables& t, std::uint64_t stride) {
  ContextResources resources;
  resources.maximum_rows = std::uint64_t{1} << 20;
  resources.input_device_bytes = 256 * kMiB;
  resources.spatial_device_bytes = 512 * kMiB;
  resources.relational_device_bytes = 1024 * kMiB;
  resources.export_device_bytes = 64 * kMiB;
  resources.composite_device_bytes = (256 + 512 + 1024 + 64) * kMiB + 16;
  Context context{resources};
  auto const data = skewed_data::make_data(3000);
  auto const total = data.keys.size();
  auto* const saved_hp = t.hp;
  auto saved_chunks = std::move(t.hp_chunks);
  t.hp = skewed_data::import(context, data, 0, total);
  std::vector<std::size_t> bounds;
  for (std::size_t b = 0; b < total; b += 4099) bounds.push_back(b);
  bounds.push_back(total);
  t.hp_chunks = chunks_of(kHp, total, bounds, [&](std::size_t begin, std::size_t end) {
    return skewed_data::import(context, data, begin, end);
  });
  auto const want = skewed_data::expected(data, 0);
  auto& native =
      *static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context.value->native_state());
  auto& state = *native.device_memory().state();
  CHECK(native.device_memory().pool() != nullptr, "the context has no device pool");
  auto const pool = std::make_shared<FailingPool::Shared>(state);
  state.upstream = ::cuda::mr::any_resource<::cuda::mr::device_accessible>{FailingPool{pool}};
  {
    Executor executor{context};
    // Only the executions fail; reading their results does not.
    executor.after_execute = [&] { pool->armed = false; };
    Runner r{executor, t, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
    auto const run = [&](char const* input) {
      pool->allocations = 0;
      pool->failures = 0;
      pool->armed = true;
      return r.run(hp_groups(), kReadsHp, input);
    };
    for (auto const streamed : {false, true}) {
      auto const* input = streamed ? kHp : nullptr;
      auto const tag = std::string{streamed ? " streamed" : " resident"};
      auto const whole = run(input);
      auto const allocations = pool->allocations.load();
      skewed_data::check_oracle("pool whole" + tag, whole.run, want, false);
      CHECK(pool->failures == 0 && allocations != 0, "[pool whole%s] %llu allocations",
            tag.c_str(), static_cast<unsigned long long>(allocations));
      ++g_checks;
      for (auto const error : {cudaErrorMemoryAllocation, cudaErrorInvalidValue}) {
        auto const oom = error == cudaErrorMemoryAllocation;
        pool->error = error;
        std::uint64_t recovered = 0;
        std::uint64_t retried = 0;
        std::uint64_t refused = 0;
        // Any other error fails the same way wherever it lands: every fifth.
        auto const step = oom ? stride : std::max<std::uint64_t>(stride, 5);
        for (std::uint64_t at = 1; at <= allocations; at += step) {
          auto const label = std::string{oom ? "pool exhausted" : "pool invalid value"} +
                             " at allocation " + std::to_string(at) + tag;
          pool->fail_at = at;
          auto const got = run(input);
          pool->fail_at = 0;
          auto const& hull = got.hooks.hull;
          auto const reacted = hull.room_retries + hull.group_splits + hull.area_splits +
                               hull.abandoned_reductions + hull.failed_spills;
          // The failed allocation is never retried as it was: a step runs
          // again only after making room.
          CHECK(pool->failures == 1, "[%s] %llu failures", label.c_str(),
                static_cast<unsigned long long>(pool->failures.load()));
          if (!oom) {
            CHECK(got.run.status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE && reacted == 0,
                  "[%s] status %d (%s), %llu retries or splits", label.c_str(), got.run.status,
                  got.run.message.c_str(), static_cast<unsigned long long>(reacted));
          } else if (got.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
            skewed_data::check_oracle(label, got.run, want, false);
            same_result(label, got.run, whole.run);
            ++recovered;
            if (reacted != 0) ++retried;
          } else {
            // Device exhaustion: an allocation refused, or the spatial SDK's
            // capacity refusal.
            CHECK(got.run.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED ||
                      got.run.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                  "[%s] status %d (%s)",
                  label.c_str(), got.run.status, got.run.message.c_str());
            ++refused;
          }
          g_checks += 2;
        }
        std::printf("pool %s%s: %llu allocations, %llu recovered (%llu by spilling, retrying "
                    "or splitting), %llu refused\n",
                    oom ? "exhausted" : "invalid value", tag.c_str(),
                    static_cast<unsigned long long>(allocations),
                    static_cast<unsigned long long>(recovered),
                    static_cast<unsigned long long>(retried),
                    static_cast<unsigned long long>(refused));
        std::fflush(stdout);
        CHECK(!oom || retried != 0, "[pool exhausted%s] nothing recovered by making room",
              tag.c_str());
        ++g_checks;
      }
      pool->error = cudaErrorMemoryAllocation;
      // No room at all.
      pool->cap = state.rmm_live_bytes.load();
      auto const failed = run(input);
      pool->cap = UINT64_MAX;
      CHECK(failed.run.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, "[pool full%s] status %d %s",
            tag.c_str(), failed.run.status, failed.run.message.c_str());
      auto const again = run(input);
      same_result("pool after failures" + tag, again.run, whole.run);
      ++g_checks;
    }
  }
  state.upstream = std::move(pool->pool);
  for (auto* chunk : t.hp_chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(t.hp);
  t.hp = saved_hp;
  t.hp_chunks = std::move(saved_chunks);
}

}

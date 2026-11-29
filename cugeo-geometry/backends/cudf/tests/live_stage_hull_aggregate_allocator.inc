// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


namespace {

constexpr std::uint64_t kGranule = CUGEO_GEOMETRY_CUDF_DEVICE_CHARGE_GRANULE_BYTES;

std::uint64_t granules(std::uint64_t bytes) { return ApplicationAllocator::charged(bytes); }

// A device-accessible upstream that hands out distinct addresses without
// backing memory, or throws the selected failure.
struct FakeUpstream final {
  // kCudaOutOfMemory and kCudaInvalidValue throw ::cuda::cuda_error as a CCCL
  // resource (the device pool's) does.
  enum Failure {
    kNone, kOutOfMemory, kRmmBadAlloc, kBadAlloc, kOther, kCudaOutOfMemory, kCudaInvalidValue
  };
  struct Shared {
    std::atomic<std::uintptr_t> next{0x10000};
    std::atomic<Failure> failure{kNone};
  };

  void* allocate(::cuda::stream_ref, std::size_t bytes, std::size_t) {
    switch (shared->failure.load()) {
      case kOutOfMemory: throw rmm::out_of_memory{"fake upstream exhausted"};
      case kRmmBadAlloc: throw rmm::bad_alloc{"fake upstream CUDA error"};
      case kBadAlloc: throw std::bad_alloc{};
      case kOther: throw std::runtime_error{"fake upstream failure"};
      case kCudaOutOfMemory:
        throw ::cuda::cuda_error{cudaErrorMemoryAllocation, "fake pool exhausted"};
      case kCudaInvalidValue: throw ::cuda::cuda_error{cudaErrorInvalidValue, "fake pool refusal"};
      case kNone: break;
    }
    return reinterpret_cast<void*>(shared->next.fetch_add(granules(bytes) + kGranule));
  }
  void deallocate(::cuda::stream_ref, void*, std::size_t, std::size_t) noexcept {}
  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    return allocate(::cuda::stream_ref{cudaStream_t{}}, bytes, alignment);
  }
  void deallocate_sync(void*, std::size_t, std::size_t) noexcept {}
  friend bool operator==(FakeUpstream const& left, FakeUpstream const& right) noexcept {
    return left.shared == right.shared;
  }
  friend bool operator!=(FakeUpstream const& left, FakeUpstream const& right) noexcept {
    return !(left == right);
  }
  friend constexpr void get_property(FakeUpstream const&, ::cuda::mr::device_accessible) noexcept {}

  std::shared_ptr<Shared> shared = std::make_shared<Shared>();
};

void child_allocator_failures() {
  using cugeo::geometry::cudf::detail::DeviceMemoryLimit;
  FakeUpstream upstream;
  DeviceMemoryLimit limit{::cuda::mr::any_resource<::cuda::mr::device_accessible>{upstream}, kMiB};
  cugeo::geometry::cudf::detail::SpatialChildAllocator child{limit};
  auto const& callbacks = child.callbacks();
  struct Case {
    FakeUpstream::Failure failure;
    cugeo_geometry_cuda_status want;
  };
  for (auto const& [failure, want] :
       {Case{FakeUpstream::kOutOfMemory, CUGEO_GEOMETRY_CUDA_CAPACITY},
        Case{FakeUpstream::kRmmBadAlloc, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR},
        Case{FakeUpstream::kBadAlloc, CUGEO_GEOMETRY_CUDA_CAPACITY},
        Case{FakeUpstream::kOther, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR},
        Case{FakeUpstream::kCudaOutOfMemory, CUGEO_GEOMETRY_CUDA_CAPACITY},
        Case{FakeUpstream::kCudaInvalidValue, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR}}) {
    upstream.shared->failure = failure;
    void* out = nullptr;
    auto const got = callbacks.allocate(callbacks.user_data, 4096, kGranule, nullptr, &out);
    CHECK(got == want, "upstream failure %d: status %d", static_cast<int>(failure), got);
    CHECK(limit.used_bytes() == 0, "upstream failure %d left %llu charged",
          static_cast<int>(failure), static_cast<unsigned long long>(limit.used_bytes()));
    g_checks += 2;
  }
}

// Threads charging through the limit's RMM resource and through the child's
// allocator race for the last bytes of one small limit, round after round.
void concurrent_charges() {
  using cugeo::geometry::cudf::detail::DeviceMemoryLimit;
  constexpr std::uint64_t kLimit = 16 * kGranule;
  constexpr int kThreads = 8;
  constexpr int kRounds = 2000;
  FakeUpstream upstream;
  DeviceMemoryLimit limit{::cuda::mr::any_resource<::cuda::mr::device_accessible>{upstream}, kLimit};
  cugeo::geometry::cudf::detail::SpatialChildAllocator child{limit};
  auto const& callbacks = child.callbacks();
  auto resource = limit.resource();
  ::cuda::stream_ref const stream{cudaStream_t{}};
  std::uint64_t overshoots = 0;
  for (int round = 0; round < kRounds; ++round) {
    std::atomic<int> ready{0};
    std::vector<std::vector<void*>> held(kThreads);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t] {
        ++ready;
        while (ready.load() < kThreads) {
        }
        for (;;) {
          void* pointer = nullptr;
          if (t % 2 == 0) {
            try {
              pointer = resource.allocate(stream, kGranule, kGranule);
            } catch (rmm::out_of_memory const&) {
              return;
            }
          } else if (callbacks.allocate(callbacks.user_data, kGranule, kGranule, nullptr,
                                        &pointer) != CUGEO_GEOMETRY_CUDA_SUCCESS) {
            return;
          }
          held[t].push_back(pointer);
        }
      });
    }
    for (auto& thread : threads) thread.join();
    std::uint64_t granted = 0;
    for (auto const& pointers : held) granted += pointers.size() * kGranule;
    if (granted > kLimit || limit.used_bytes() != granted) ++overshoots;
    for (int t = 0; t < kThreads; ++t) {
      for (auto* pointer : held[t]) {
        if (t % 2 == 0) {
          resource.deallocate(stream, pointer, kGranule, kGranule);
        } else {
          callbacks.deallocate(callbacks.user_data, pointer, kGranule, kGranule, nullptr);
        }
      }
    }
  }
  CHECK(overshoots == 0, "%llu of %d rounds granted past the limit",
        static_cast<unsigned long long>(overshoots), kRounds);
  CHECK(limit.peak_bytes() <= kLimit && limit.used_bytes() == 0, "peak %llu, used %llu",
        static_cast<unsigned long long>(limit.peak_bytes()),
        static_cast<unsigned long long>(limit.used_bytes()));
  g_checks += 2;
}

void device_allocator(HullTables& t) {
  child_allocator_failures();
  concurrent_charges();
  ::cuda::device_memory_pool pool{::cuda::device_ref{0}};
  ApplicationAllocator application{reinterpret_cast<CUmemoryPool>(pool.get())};
  auto const callbacks = application.callbacks();
  auto const current = rmm::mr::get_current_device_resource_ref();
  {
    ContextResources resources;
    resources.maximum_rows = std::uint64_t{1} << 20;
    resources.input_device_bytes = 256 * kMiB;
    resources.spatial_device_bytes = 512 * kMiB;
    resources.relational_device_bytes = 1024 * kMiB;
    resources.export_device_bytes = 64 * kMiB;
    resources.composite_device_bytes = (256 + 512 + 1024 + 64) * kMiB + 16;
    resources.device_memory_limit_bytes = 2 * CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES;
    resources.device_allocator = &callbacks;
    Context context{resources};
    CHECK(rmm::mr::get_current_device_resource_ref() == current, "current resource replaced");
    auto const data = skewed_data::make_data(3000);
    auto const total = data.keys.size();
    auto* const saved_hp = t.hp;
    t.hp = skewed_data::import(context, data, 0, total);
    auto const want = skewed_data::expected(data, 0);
    CHECK(application.allocations.load() != 0, "nothing allocated through the allocator");
    CHECK(device_memory(context).used_bytes == application.live.load(), "used %llu, held %llu",
          static_cast<unsigned long long>(device_memory(context).used_bytes),
          static_cast<unsigned long long>(application.live.load()));
    g_checks += 3;
    {
      Executor executor{context};
      Runner r{executor, t, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
      auto const resident = application.live.load();
      auto const whole = r.run(hp_groups(), kReadsHp, nullptr);
      skewed_data::check_oracle("allocator whole", whole.run, want, false);
      auto const memory = device_memory(context);
      // The most the run held beyond the tables.
      auto const need = memory.peak_bytes - resident;
      std::printf("allocator whole: resident %llu, run needs %llu\n",
                  static_cast<unsigned long long>(resident), static_cast<unsigned long long>(need));
      CHECK(memory.used_bytes == application.live.load(), "used after run");
      // No refusal yet: every charge was an allocation the allocator made.
      CHECK(memory.peak_bytes == application.peak.load(), "peak %llu, allocator high-water %llu",
            static_cast<unsigned long long>(memory.peak_bytes),
            static_cast<unsigned long long>(application.peak.load()));
      // The router became current with this binary's first context.
      CHECK(memory.libcudf_temporaries_routed == 1, "allocator context not routed");
      CHECK(memory.peak_bytes <= memory.limit_bytes, "peak %llu",
            static_cast<unsigned long long>(memory.peak_bytes));
      g_checks += 4;
      for (auto const leave : {need * 7 / 8, need * 3 / 4, need / 2, need / 8, std::uint64_t{0}}) {
        auto const label = "allocator leaving " + std::to_string(leave / 1024) + " KiB";
        auto const refusals = application.refusals.load();
        application.budget = application.live.load() + leave;
        auto const got = r.run(hp_groups(), kReadsHp, nullptr);
        application.budget = UINT64_MAX;
        std::printf("%s: status %d (%s) spilled %llu refusals %llu\n", label.c_str(),
                    got.run.status, got.run.message.c_str(),
                    static_cast<unsigned long long>(got.hooks.hull.spilled_rows),
                    static_cast<unsigned long long>(application.refusals.load() - refusals));
        std::fflush(stdout);
        CHECK(application.refusals.load() > refusals, "[%s] never refused", label.c_str());
        if (got.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
          skewed_data::check_oracle(label, got.run, want, false);
          same_result(label, got.run, whole.run);
        } else {
          // Device exhaustion: an allocation refused, or the spatial SDK's
          // capacity refusal.
          CHECK(got.run.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED ||
                    got.run.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                "[%s] status %d %s", label.c_str(), got.run.status, got.run.message.c_str());
        }
        auto const again = r.run(hp_groups(), kReadsHp, nullptr);
        same_result(label + " then lifted", again.run, whole.run);
        CHECK(device_memory(context).used_bytes == application.live.load(), "[%s] used",
              label.c_str());
        g_checks += 3;
      }
      // The limit leaves little room, its bytes held through the allocator:
      // each run equals the oracle, and the hull state spills under the
      // smaller room at least.
      bool spilled = false;
      for (auto const leave : {8 * kMiB, 4 * kMiB}) {
        auto const label = "allocator limit leaving " + std::to_string(leave / 1024) + " KiB";
        Observed got{};
        {
          Occupied occupied{context, leave};
          CHECK(device_memory(context).used_bytes == application.live.load(), "[%s] occupied",
                label.c_str());
          got = r.run(hp_groups(), kReadsHp, nullptr);
        }
        std::printf("%s: status %d (%s) spilled %llu\n", label.c_str(), got.run.status,
                    got.run.message.c_str(),
                    static_cast<unsigned long long>(got.hooks.hull.spilled_rows));
        std::fflush(stdout);
        skewed_data::check_oracle(label, got.run, want, false);
        same_result(label, got.run, whole.run);
        spilled |= got.hooks.hull.spilled_rows != 0;
        CHECK(device_memory(context).used_bytes == application.live.load(), "[%s] used",
              label.c_str());
        g_checks += 2;
      }
      CHECK(spilled, "allocator limit: no run spilled");
      ++g_checks;
    }
    cugeo_geometry_cudf_table_release(t.hp);
    t.hp = saved_hp;
    CHECK(application.releases.load() == 0, "released while the context is live");
    ++g_checks;
  }
  CHECK(application.releases.load() == 1, "release calls %d", application.releases.load());
  CHECK(application.live.load() == 0 && application.sizes.empty(), "allocator still holds %llu",
        static_cast<unsigned long long>(application.live.load()));
  CHECK(rmm::mr::get_current_device_resource_ref() == current, "current resource changed");
  g_checks += 3;
  {
    // The allocator's reported reserve counts as free in the context's
    // available bytes, without a limit to cap it.
    ApplicationAllocator reporting{reinterpret_cast<CUmemoryPool>(pool.get())};
    auto const reporting_callbacks = reporting.callbacks();
    ContextResources resources;
    resources.device_allocator = &reporting_callbacks;
    Context context{resources};
    constexpr std::uint64_t kReported = std::uint64_t{1} << 50;
    CHECK(device_memory(context).available_bytes < kReported, "unreported reserve counted");
    reporting.reserve = kReported;
    auto const reported = device_memory(context).available_bytes;
    CHECK(reported >= kReported, "reported reserve not counted: %llu",
          static_cast<unsigned long long>(reported));
    g_checks += 2;
  }
}

// Between executions the process pool holds the bytes its contexts charge:
// at most those (each charge is rounded up to
// CUGEO_GEOMETRY_CUDF_DEVICE_CHARGE_GRANULE_BYTES), and an allocation
// moves both by the same amount, including the cugeo-geometry-cuda child's bytes
// (cugeo_geometry_cudf_context_get_device_memory).
void pool_accounting(Context const& main_context) {
  ContextResources resources;
  resources.maximum_rows = std::uint64_t{1} << 20;
  resources.device_memory_limit_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES;
  Context limited{resources};
  auto const data = skewed_data::make_data(500);
  auto* table = skewed_data::import(limited, data, 0, data.keys.size());
  auto const native = [](Context const& context) -> auto const& {
    return *static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context.value->native_state());
  };
  auto const* process_pool = native(limited).device_memory().pool();
  CHECK(process_pool != nullptr, "no process pool");
  auto const pool_used = [&] {
    // SDK releases enqueue frees on its private stream; pool usage describes
    // completed allocations only after the corresponding context retires them.
    CurrentContext current(limited.cuda());
    cuda_check(cuCtxSynchronize());
    return ::cuda::device_memory_pool_ref{process_pool->handle()}.attribute(
        ::cuda::memory_pool_attributes::used_mem_current);
  };
  auto const charged = [&] {
    return native(main_context).device_memory().used_bytes() +
           native(limited).device_memory().used_bytes();
  };
  auto const used_before = pool_used();
  auto const charged_before = charged();
  std::printf("pool accounting: charged %llu, pool in use %llu\n",
              static_cast<unsigned long long>(charged_before),
              static_cast<unsigned long long>(used_before));
  CHECK(used_before <= charged_before, "pool in use %llu, contexts charge %llu",
        static_cast<unsigned long long>(used_before),
        static_cast<unsigned long long>(charged_before));
  {
    CurrentContext current(limited.cuda());
    rmm::device_buffer buffer(64 * kMiB, ::cuda::stream_ref{cudaStream_t{}},
                              native(limited).input_resource());
    CHECK(pool_used() - used_before == 64 * kMiB && charged() - charged_before == 64 * kMiB,
          "pool moved %llu, charge moved %llu",
          static_cast<unsigned long long>(pool_used() - used_before),
          static_cast<unsigned long long>(charged() - charged_before));
  }
  CHECK(pool_used() == used_before && charged() == charged_before, "not returned");
  {
    auto const spatial_before = limited.spatial_owned_bytes();
    auto decoded = decode_wkb(limited,
                              slice(oracle::kHullPointWkb, 0, oracle::kHullRows),
                              CUGEO_GEOMETRY_CUDA_POINT);
    auto const spatial_delta = limited.spatial_owned_bytes() - spatial_before;
    auto const used_delta = pool_used() - used_before;
    auto const charged_delta = charged() - charged_before;
    CHECK(spatial_delta != 0 && used_delta == spatial_delta &&
              charged_delta == spatial_delta,
          "spatial held %llu, pool moved %llu, charge moved %llu",
          static_cast<unsigned long long>(spatial_delta),
          static_cast<unsigned long long>(used_delta),
          static_cast<unsigned long long>(charged_delta));
    cugeo_geometry_cuda_geometry_release(decoded.geometry);
    CHECK(limited.spatial_owned_bytes() == spatial_before &&
              pool_used() == used_before && charged() == charged_before,
          "spatial allocation not returned");
    g_checks += 2;
  }
  cugeo_geometry_cudf_table_release(table);
  g_checks += 3;
  {
    // api.h permits releasing the caller's context before its children.
    auto const retained_pool_before = pool_used();
    auto owner = std::make_unique<Context>(resources);
    std::weak_ptr<cugeo::geometry::cudf::detail::LimitedDeviceResource::State> const limit_state =
        native(*owner).device_memory().state();
    auto* const spatial = owner->spatial;
    auto const cuda_context = owner->cuda();
    auto decoded = decode_wkb(*owner,
                              slice(oracle::kHullPointWkb, 0, oracle::kHullRows),
                              CUGEO_GEOMETRY_CUDA_POINT);
    auto const owned = owner->spatial_owned_bytes();
    owner.reset();
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    CHECK(cugeo_geometry_cuda_geometry_get_info(spatial, decoded.geometry, &info, &diag) ==
              CUGEO_GEOMETRY_CUDA_SUCCESS && info.rows == oracle::kHullRows,
          "retained spatial geometry %s", diag.message);
    CHECK(!limit_state.expired(), "retained geometry lost its allocator state");
    {
      auto const retained_state = limit_state.lock();
      CHECK(owned != 0 && retained_state->used() == owned,
            "retained spatial bytes %llu, limit holds %llu",
            static_cast<unsigned long long>(owned),
            static_cast<unsigned long long>(retained_state->used()));
    }
    {
      CurrentContext current(cuda_context);
      rmm::cuda_stream stream;
      ::cuda::stream_ref const stream_ref = stream;
      auto const consumer = reinterpret_cast<CUstream>(stream_ref.get());
      cugeo_geometry_cuda_cuda_geometry_desc view = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_desc);
      cugeo::geometry::cuda::test_support::OwnedLease lease;
      CHECK(cugeo_geometry_cuda_geometry_borrow_storage_device(decoded.geometry, consumer, &view,
                                                  lease.out(), &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
            "retained geometry storage %s", diag.message);
      CHECK(view.geometry.rows == oracle::kHullRows &&
                view.geometry.vertices == oracle::kHullRows,
            "retained point storage extent");
      std::vector<double> coordinates(view.geometry.rows * 2);
      std::vector<cugeo_geometry_cuda_row_state> states(view.geometry.rows);
      cuda_check(cuMemcpyDtoHAsync(states.data(),
                                   reinterpret_cast<CUdeviceptr>(view.geometry.states),
                                   states.size(), consumer));
      cuda_check(cuStreamSynchronize(consumer));
      for (std::size_t row = 0; row < view.geometry.rows; ++row)
        if (states[row] == CUGEO_GEOMETRY_CUDA_NONEMPTY)
          cuda_check(cuMemcpyDtoHAsync(coordinates.data() + row * 2,
                                       reinterpret_cast<CUdeviceptr>(
                                           view.geometry.coordinates + row * 4),
                                       2 * sizeof(double), consumer));
      cuda_check(cuStreamSynchronize(consumer));
      for (std::size_t row = 0; row < oracle::kHullRows; ++row) {
        auto const wkb = unhex(oracle::kHullPointWkb[row]);
        if (!wkb.has_value()) {
          CHECK(states[row] == CUGEO_GEOMETRY_CUDA_NULL, "retained NULL Point row %zu", row);
        } else {
          CHECK(wkb->size() == 21 && (*wkb)[0] == 1,
                "Point oracle encoding row %zu", row);
          std::uint64_t xy[2]{};
          for (std::size_t axis = 0; axis < 2; ++axis)
            for (std::size_t byte = 0; byte < 8; ++byte)
              xy[axis] |= std::uint64_t{(*wkb)[5 + axis * 8 + byte]} << (byte * 8);
          auto const empty = std::isnan(std::bit_cast<double>(xy[0])) &&
                             std::isnan(std::bit_cast<double>(xy[1]));
          CHECK(states[row] == (empty ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY),
                "retained Point state row %zu", row);
          if (!empty)
            for (std::size_t axis = 0; axis < 2; ++axis)
              CHECK(std::bit_cast<std::uint64_t>(coordinates[row * 2 + axis]) == xy[axis],
                    "retained Point ordinate row %zu axis %zu", row, axis);
        }
        ++g_checks;
      }
      CHECK(lease.release(&diag) == CUGEO_GEOMETRY_CUDA_SUCCESS, "retained storage release %s", diag.message);
    }
    cugeo_geometry_cuda_geometry_release(decoded.geometry);
    CHECK(limit_state.expired(), "retired geometry retained its allocator state");
    CHECK(pool_used() == retained_pool_before, "retired geometry retained pool bytes");
    g_checks += 5;
  }
}

// One device free-memory query serves a limit's available bytes until
// something the pool's accounting does not show changes device ownership.
void device_free_samples(Context const& main_context) {
  using cugeo::geometry::cudf::detail::DeviceMemoryLimit;
  using cugeo::geometry::cudf::detail::device_free_queries;
  using cugeo::geometry::cudf::detail::invalidate_device_free_samples;
  auto const& native =
      *static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(main_context.value->native_state());
  auto const* process_pool = native.device_memory().pool();
  CHECK(process_pool != nullptr, "no process pool");
  CurrentContext current(main_context.cuda());
  DeviceMemoryLimit limit{*process_pool, 0};
  // Long enough that only the invalidations below take new samples.
  limit.state()->sample_lifetime = std::chrono::hours{1};
  auto const queries = [&] { return device_free_queries(); };

  invalidate_device_free_samples();
  auto const q0 = queries();
  auto const first = limit.available_bytes();
  CHECK(queries() == q0 + 1, "first reading made %llu queries",
        static_cast<unsigned long long>(queries() - q0));
  CHECK(limit.available_bytes() == first && queries() == q0 + 1, "second reading queried");
  g_checks += 2;
  {
    // Pool memory: the reading moves by the bytes allocated, without a query.
    auto resource = limit.resource();
    rmm::device_buffer buffer(64 * kMiB, ::cuda::stream_ref{cudaStream_t{}}, resource);
    auto const held = limit.available_bytes();
    CHECK(queries() == q0 + 1, "pool allocation queried");
    CHECK(first - held == 64 * kMiB, "reading moved %llu for 64 MiB",
          static_cast<unsigned long long>(first - held));
    invalidate_device_free_samples();
    auto const fresh = limit.available_bytes();
    CHECK(queries() == q0 + 2, "invalidation did not query");
    std::printf("device free samples: derived %llu, fresh %llu\n",
                static_cast<unsigned long long>(held), static_cast<unsigned long long>(fresh));
    g_checks += 3;
  }
  auto const q1 = queries();
  static_cast<void>(limit.available_bytes());
  CHECK(queries() == q1, "pool free queried");
  // A VMM child reports ownership outside its context's non-pool resource.
  FakeUpstream reported_upstream;
  DeviceMemoryLimit reporting_limit{
      ::cuda::mr::any_resource<::cuda::mr::device_accessible>{reported_upstream}, 0};
  reporting_limit.state()->sample_lifetime = std::chrono::hours{1};
  static_cast<void>(reporting_limit.available_bytes());
  auto const reported_queries = queries();
  auto child = reporting_limit.child_state();
  static_cast<void>(DeviceMemoryLimit::spatial_owned_limit(child.get(), 4096));
  static_cast<void>(reporting_limit.available_bytes());
  CHECK(queries() == reported_queries + 1, "owned change did not query");
  static_cast<void>(DeviceMemoryLimit::spatial_owned_limit(child.get(), 4096));
  static_cast<void>(reporting_limit.available_bytes());
  CHECK(queries() == reported_queries + 1, "unchanged owned bytes queried");
  static_cast<void>(DeviceMemoryLimit::spatial_owned_limit(child.get(), 0));
  g_checks += 3;
  // A failed allocation queries again.
  static_cast<void>(limit.available_bytes());
  auto const q2 = queries();
  try {
    rmm::device_buffer huge(std::uint64_t{1} << 50, ::cuda::stream_ref{cudaStream_t{}}, limit.resource());
    CHECK(false, "a 1 PiB allocation succeeded");
  } catch (rmm::out_of_memory const&) {
  }
  CHECK(cudaPeekAtLastError() == cudaSuccess, "pool refusal left a runtime last-error");
  static_cast<void>(limit.available_bytes());
  CHECK(queries() == q2 + 1, "failed allocation did not query");
  auto recovered = decode_wkb(main_context, slice(oracle::kHullPointWkb, 0, 1), CUGEO_GEOMETRY_CUDA_POINT);
  cugeo_geometry_cuda_geometry_release(recovered.geometry);
  g_checks += 2;
  // Without the pool every allocation and free queries again.
  FakeUpstream upstream;
  DeviceMemoryLimit plain{::cuda::mr::any_resource<::cuda::mr::device_accessible>{upstream}, 0};
  plain.state()->sample_lifetime = std::chrono::hours{1};
  static_cast<void>(plain.available_bytes());
  auto const q3 = queries();
  static_cast<void>(plain.available_bytes());
  CHECK(queries() == q3, "unchanged plain reading queried");
  auto plain_resource = plain.resource();
  ::cuda::stream_ref const stream{cudaStream_t{}};
  auto* pointer = plain_resource.allocate(stream, kMiB, kGranule);
  static_cast<void>(plain.available_bytes());
  CHECK(queries() == q3 + 1, "plain allocation did not query");
  plain_resource.deallocate(stream, pointer, kMiB, kGranule);
  static_cast<void>(plain.available_bytes());
  CHECK(queries() == q3 + 2, "plain free did not query");
  // An expired sample is read again.
  limit.state()->sample_lifetime = std::chrono::steady_clock::duration::zero();
  auto const q4 = queries();
  static_cast<void>(limit.available_bytes());
  static_cast<void>(limit.available_bytes());
  CHECK(queries() == q4 + 2, "expired samples made %llu queries",
        static_cast<unsigned long long>(queries() - q4));
  g_checks += 4;
  // An upstream's reported reserve adds to the device's free bytes on every
  // reading, without a device query; a throwing report adds nothing; a limit
  // still caps the sum.
  constexpr std::uint64_t kGiB = 1024 * kMiB;
  std::atomic<std::uint64_t> reported{0};
  std::atomic<bool> fail{false};
  auto const reserve = [&]() -> std::uint64_t {
    if (fail.load()) throw std::runtime_error{"reserve unavailable"};
    return reported.load();
  };
  DeviceMemoryLimit pooled{::cuda::mr::any_resource<::cuda::mr::device_accessible>{upstream}, 0,
                           reserve};
  pooled.state()->sample_lifetime = std::chrono::hours{1};
  auto const unreported = pooled.available_bytes();
  auto const q5 = queries();
  reported = 8 * kGiB;
  CHECK(pooled.available_bytes() == unreported + 8 * kGiB, "reserve not added");
  fail = true;
  CHECK(pooled.available_bytes() == unreported, "a throwing reserve added bytes");
  fail = false;
  CHECK(queries() == q5, "reading the reserve queried the device");
  DeviceMemoryLimit capped{::cuda::mr::any_resource<::cuda::mr::device_accessible>{upstream},
                           unreported + kGiB, reserve};
  CHECK(capped.available_bytes() == unreported + kGiB, "the limit did not cap the reserve");
  g_checks += 4;
}

}

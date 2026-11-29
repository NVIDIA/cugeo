// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The `device_memory_limit` section of live_stage_hull_aggregate_test.cpp
// (included there, after the skewed section).

namespace {

// libcudf's temporaries come from RMM's current device resource: on a thread
// bound to the limited context they are charged to its limit until freed;
// elsewhere they are not.
void routed_temporaries(Context const& context) {
  auto const& native =
      *static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context.value->native_state());
  CurrentContext current(context.cuda());
  auto const before = device_memory(context).used_bytes;
  {
    rmm::device_buffer outside(kMiB, ::cuda::stream_ref{cudaStream_t{}},
                               rmm::mr::get_current_device_resource_ref());
    CHECK(device_memory(context).used_bytes == before, "unbound temporary charged");
  }
  {
    std::unique_ptr<rmm::device_buffer> temporary;
    {
      cugeo::geometry::cudf::detail::DeviceMemoryBinding binding{&native.device_memory()};
      temporary = std::make_unique<rmm::device_buffer>(
          kMiB, ::cuda::stream_ref{cudaStream_t{}}, rmm::mr::get_current_device_resource_ref());
    }
    CHECK(device_memory(context).used_bytes == before + kMiB, "bound temporary not charged");
    temporary.reset();
  }
  CHECK(device_memory(context).used_bytes == before, "routed temporary not returned");
  g_checks += 3;
}

// A cugeo-geometry-cuda object made on the borrowed child retains the child, so it
// may be released after the context: the child reports that release to the
// context's limit, which must still be there.
void child_outlives_context(std::uint64_t limit) {
  ContextResources resources;
  resources.device_memory_limit_bytes = limit;
  auto context = std::make_unique<Context>(resources);
  std::array<double, 4> coordinates{0.5, 0.5, 0.0, 0.0};
  std::array<std::uint8_t, 1> states{CUGEO_GEOMETRY_CUDA_NONEMPTY};
  std::array<std::uint8_t, 1> dimensions{CUGEO_GEOMETRY_CUDA_XY};
  cugeo_geometry_cuda_geometry_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
  desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
  desc.rows = 1;
  desc.vertices = 1;
  desc.coordinate_stride_bytes = 4 * sizeof(double);
  desc.coordinates_bytes = sizeof(coordinates);
  desc.states_bytes = states.size();
  desc.dimensions_bytes = dimensions.size();
  desc.coordinates = coordinates.data();
  desc.states = states.data();
  desc.dimensions = dimensions.data();
  desc.identity.hi = 0x11e7;
  desc.identity.assurance_hi = desc.identity.hi;
  desc.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  cugeo_geometry_cuda_geometry* geometry{};
  {
    CurrentContext current(context->cuda());
    CHECK(cugeo_geometry_cuda_geometry_upload(context->spatial, &desc, &geometry, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
          "upload %s", diag.message);
  }
  CHECK(context->spatial_owned_bytes() != 0, "child owns no bytes");
  context.reset();
  cugeo_geometry_cuda_geometry_release(geometry);
  ++g_checks;
}

// On a discrete device, an execution whose export envelope (2 GiB) is above
// its context's limit (the 1 GiB minimum) publishes the limit as its export
// ceiling and runs: equal to the host oracle and to the run under a 4 GiB
// limit.
void export_envelope_above_the_limit(HullTables& t) {
  auto const data = skewed_data::make_data(3000);
  auto const total = data.keys.size();
  auto const want = skewed_data::expected(data, 0);
  auto const run_under = [&](std::uint64_t limit) {
    ContextResources resources;
    resources.maximum_rows = std::uint64_t{1} << 20;
    resources.input_device_bytes = 256 * kMiB;
    resources.spatial_device_bytes = 512 * kMiB;
    resources.relational_device_bytes = 1024 * kMiB;
    resources.export_device_bytes = 2048 * kMiB;
    resources.composite_device_bytes = (256 + 512 + 1024 + 2048) * kMiB + 16;
    resources.device_memory_limit_bytes = limit;
    Context context{resources};
    auto* const saved_hp = t.hp;
    t.hp = skewed_data::import(context, data, 0, total);
    Observed got{};
    {
      Executor executor{context};
      Runner r{executor, t, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
      got = r.run(hp_groups(), kReadsHp, nullptr);
    }
    cugeo_geometry_cudf_table_release(t.hp);
    t.hp = saved_hp;
    return got;
  };
  auto const wide = run_under(4096 * kMiB);
  auto const limited = run_under(CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES);
  skewed_data::check_oracle("export envelope above the limit", limited.run, want, false);
  same_result("export envelope above the limit", limited.run, wide.run);
  ++g_checks;
}

// The generic AGGREGATE's MIN of a TEXT value per group, with each
// allocation of the run failing in turn (as the exhausted pool does): a run
// that completes equals the unfailed run, one that does not fails for
// memory, and no byte stays charged once the Executor is gone.
void sorted_groupby_faults(Context const& context, HullTables& t, std::uint64_t residents) {
  Program const program = [](StageProgramBuilder& b) {
    auto const rows = hp_read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const grouped =
        b.aggregate(rows, {b.field_in(rows, kHpGrp)},
                    {{sb::AggKind::MIN, b.field_in(rows, kHpGrp), sb::text(true)}},
                    {{kAggKey, "grp", sb::text(true)}, {kAggCollect, "least", sb::text(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(grouped, {{b.field_in(grouped, kAggKey), false, true}}));
  };
  auto& native = *static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(
      context.value->native_state());
  auto& state = *native.device_memory().state();
  auto const pool = std::make_shared<FailingPool::Shared>(state);
  state.upstream = ::cuda::mr::any_resource<::cuda::mr::device_accessible>{FailingPool{pool}};
  {
    Executor executor{context};
    executor.after_execute = [&] { pool->armed = false; };
    Runner r{executor, t, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
    auto const run = [&] {
      pool->allocations = 0;
      pool->failures = 0;
      pool->armed = true;
      return r.run(program, kReadsHp, nullptr);
    };
    auto const whole = run();
    auto const allocations = pool->allocations.load();
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, whole.run, "sorted groupby whole");
    std::uint64_t refused = 0;
    for (std::uint64_t at = 1; at <= allocations; ++at) {
      auto const label = "sorted groupby failing allocation " + std::to_string(at);
      pool->fail_at = at;
      auto const got = run();
      pool->fail_at = 0;
      CHECK(pool->failures == 1, "[%s] %llu failures", label.c_str(),
            static_cast<unsigned long long>(pool->failures.load()));
      if (got.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
        same_result(label, got.run, whole.run);
      } else {
        CHECK(got.run.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, "[%s] status %d %s",
              label.c_str(), got.run.status, got.run.message.c_str());
        ++refused;
      }
      g_checks += 2;
    }
    std::printf("sorted groupby: %llu allocations, %llu refused\n",
                static_cast<unsigned long long>(allocations),
                static_cast<unsigned long long>(refused));
  }
  state.upstream = std::move(pool->pool);
  CHECK(device_memory(context).used_bytes == residents,
        "[sorted groupby] used %llu after the runs, %llu before",
        static_cast<unsigned long long>(device_memory(context).used_bytes),
        static_cast<unsigned long long>(residents));
  ++g_checks;
}

void device_memory_limit(HullTables& t) {
  ContextResources resources;
  resources.maximum_rows = std::uint64_t{1} << 20;
  resources.input_device_bytes = 256 * kMiB;
  resources.spatial_device_bytes = 512 * kMiB;
  resources.relational_device_bytes = 1024 * kMiB;
  resources.export_device_bytes = 64 * kMiB;
  resources.composite_device_bytes = (256 + 512 + 1024 + 64) * kMiB + 16;
  resources.device_memory_limit_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES;
  Context context{resources};
  CHECK(context.info.device_memory_limit_bytes == CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES,
        "context info limit");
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
  routed_temporaries(context);
  for (auto const limit : {std::uint64_t{0}, std::uint64_t{CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES}}) {
    child_outlives_context(limit);
  }
  auto const residents = device_memory(context).used_bytes;
  // On its own Executor: a run that fails for memory retains nothing once
  // its Executor is gone.
  {
    auto const program = hp_groups();
    {
      Executor executor{context};
      Runner r{executor, t, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
      for (auto const streamed : {false, true}) {
        auto const* input = streamed ? kHp : nullptr;
        auto const tag = std::string{streamed ? " streamed" : " resident"};
        auto const whole = r.run(program, kReadsHp, input);
        skewed_data::check_oracle("limit whole" + tag, whole.run, want, false);
        CHECK(whole.hooks.hull.spilled_rows == 0, "[whole%s] spilled", tag.c_str());
        ++g_checks;
        if (!streamed) {
          r.partition_bits = 2;
          r.spill_ranges = ~std::uint64_t{0};
          auto const spilled = r.run(program, kReadsHp, input);
          r.partition_bits = 0;
          r.spill_ranges = 0;
          skewed_data::check_oracle("limit forced spill" + tag, spilled.run, want, false);
          same_result("limit forced spill" + tag, spilled.run, whole.run);
          CHECK(spilled.hooks.hull.spilled_rows != 0, "[limit forced spill%s] no spill", tag.c_str());
          ++g_checks;
        }
        // Resident, the state must spill, or a state step retry or split,
        // somewhere in the headroom sweep. Below 4 MiB headroom descends in
        // 256 KiB steps until a run fails for memory: each run that completes
        // is still equal to the oracle and to the whole run, including runs
        // that fit without spilling. The recovery band depends on the
        // allocator and key layout, so it is found rather than fixed.
        // Streamed, the chunks are residents already and 8 MiB holds the state.
        auto const step = kMiB / 4;
        bool reacted = false;
        auto const check_run = [&](std::uint64_t leave) {
          auto const label = "limit leaving " + std::to_string(leave / 1024) + " KiB" + tag;
          Observed got{};
          {
            Occupied occupied{context, leave};
            got = r.run(program, kReadsHp, input);
          }
          auto const& hull = got.hooks.hull;
          std::printf("%s: status %d (%s) bits %llu spilled %llu splits %llu room retries %llu "
                      "group splits %llu area splits %llu\n",
                      label.c_str(), got.run.status, got.run.message.c_str(),
                      static_cast<unsigned long long>(hull.partition_bits),
                      static_cast<unsigned long long>(hull.spilled_rows),
                      static_cast<unsigned long long>(hull.splits),
                      static_cast<unsigned long long>(hull.room_retries),
                      static_cast<unsigned long long>(hull.group_splits),
                      static_cast<unsigned long long>(hull.area_splits));
          std::fflush(stdout);
          return std::pair{label, got};
        };
        auto const check_completed = [&](std::string const& label, Observed const& got) {
          skewed_data::check_oracle(label, got.run, want, false);
          same_result(label, got.run, whole.run);
          auto const& hull = got.hooks.hull;
          reacted |= hull.spilled_rows != 0 || hull.room_retries != 0 || hull.group_splits != 0 ||
                     hull.area_splits != 0;
          ++g_checks;
        };
        for (auto const leave : streamed ? std::vector{8 * kMiB} : std::vector{8 * kMiB, 4 * kMiB}) {
          auto const [label, got] = check_run(leave);
          check_completed(label, got);
        }
        if (!streamed) {
          std::uint64_t completed{};
          auto leave = 4 * kMiB - step;
          for (; leave != 0; leave -= step) {
            auto const [label, got] = check_run(leave);
            if (got.run.status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
              // Device exhaustion: an allocation refused, or the spatial SDK's
              // capacity refusal.
              CHECK(got.run.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED ||
                        got.run.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                    "[%s] status %d %s", label.c_str(), got.run.status, got.run.message.c_str());
              break;
            }
            check_completed(label, got);
            ++completed;
          }
          CHECK(leave != 0, "every headroom down to %llu KiB completed",
                static_cast<unsigned long long>(step / 1024));
          CHECK(completed != 0, "no descending headroom completed");
          CHECK(reacted, "the natural-budget sweep spilled no state and retried or split no step");
          g_checks += 4;
        }
        {
          Occupied occupied{context, 0};
          auto const failed = r.run(program, kReadsHp, input);
          std::printf("exhausted%s: status %d (%s)\n", tag.c_str(), failed.run.status,
                      failed.run.message.c_str());
          CHECK(failed.run.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, "[exhausted%s] status %d %s",
                tag.c_str(), failed.run.status, failed.run.message.c_str());
          ++g_checks;
        }
        auto const again = r.run(program, kReadsHp, input);
        same_result("limit after exhaustion" + tag, again.run, whole.run);
      }
    }
    CHECK(device_memory(context).used_bytes == residents, "used %llu after the runs, %llu before",
          static_cast<unsigned long long>(device_memory(context).used_bytes),
          static_cast<unsigned long long>(residents));
    ++g_checks;
  }
  sorted_groupby_faults(context, t, residents);
  auto const memory = device_memory(context);
  CHECK(memory.limit_bytes == CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES, "limit");
  CHECK(memory.peak_bytes <= memory.limit_bytes && memory.peak_bytes > memory.limit_bytes / 2,
        "peak %llu", static_cast<unsigned long long>(memory.peak_bytes));
  g_checks += 2;
  for (auto* chunk : t.hp_chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(t.hp);
  t.hp = saved_hp;
  t.hp_chunks = std::move(saved_chunks);
  export_envelope_above_the_limit(t);
}

}

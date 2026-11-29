// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_executor_support.hpp"
// Of its programs this binary runs spatial_null_empty alone.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "live_stage_executor_programs.hpp"
#pragma GCC diagnostic pop
#include "live_stage_failing_pool.hpp"
#include "context_core.hpp"
#include "native_context_state.hpp"
#include "native_ops.hpp"
#include "runtime_faults.hpp"
#include "call_site.h"

#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <cugeo/geometry/cuda/api.h>

#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <iostream>
#include <string>
#include <string_view>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;

// The provider context's readings a live device lease holds up: its host
// reservation (each lease's bookkeeping is charged there) and its owned
// device bytes (the borrowed result stays allocated while a lease holds it).
struct ProviderReading final {
  std::uint64_t host_reserved{};
  std::uint64_t owned_device{};
  bool operator==(ProviderReading const&) const = default;
};

ProviderReading provider_reading(Context const& context) {
  cugeo_geometry_cuda_memory_info memory = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_memory_info);
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  CHECK(cugeo_geometry_cuda_context_get_memory_info(context.spatial, &memory, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
        "provider memory info: %s", diag.message);
  return {memory.host_reserved_bytes, memory.owned_device_bytes};
}

std::size_t retained_leases() { return cugeo::geometry::cudf_interop::retained_device_leases().size(); }

void build_program(StageProgramBuilder& b) { build_spatial_null_empty(b, true); }

void allocation_failures(Executor& ex, Tables& t, Context const& context) {
  auto& native =
      *static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context.value->native_state());
  auto& state = *native.device_memory().state();
  CHECK(native.device_memory().pool() != nullptr, "the context has no device pool");
  auto const pool = std::make_shared<FailingPool::Shared>(state);
  state.upstream = ::cuda::mr::any_resource<::cuda::mr::device_accessible>{FailingPool{pool}};
  ex.after_execute = [&] { pool->armed = false; };
  auto const& expected = find_case("spatial_null_empty");
  auto const run = [&] {
    pool->allocations = 0;
    pool->failures = 0;
    pool->armed = true;
    return execute(ex, build_program, both(t));
  };
  auto const retained = retained_leases();
  auto const before = provider_reading(context);
  compare_case("allocation_failures whole", run(), expected);
  auto const allocations = pool->allocations.load();
  CHECK(pool->failures == 0 && allocations != 0, "[allocation_failures] %llu allocations",
        static_cast<unsigned long long>(allocations));
  CHECK(provider_reading(context) == before, "[allocation_failures] a clean run left provider "
                                             "bytes live");
  std::uint64_t recovered = 0;
  std::uint64_t refused = 0;
  for (std::uint64_t at = 1; at <= allocations; ++at) {
    auto const label = "allocation_failures: pool exhausted at allocation " + std::to_string(at);
    pool->fail_at = at;
    auto const got = run();
    pool->fail_at = 0;
    CHECK(pool->failures == 1, "[%s] %llu failures", label.c_str(),
          static_cast<unsigned long long>(pool->failures.load()));
    if (got.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      compare_case(label, got, expected);
      ++recovered;
    } else {
      // An allocation the SDK makes through the context's device allocator
      // is refused as SDK capacity (contracts/status-classes.toml).
      CHECK(got.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED || got.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            "[%s] status %d (%s)", label.c_str(), got.status, got.message.c_str());
      ++refused;
    }
    auto const after = provider_reading(context);
    CHECK(after == before,
          "[%s] a device lease outlived the failure: provider host reservation %llu -> %llu, "
          "owned device bytes %llu -> %llu",
          label.c_str(), static_cast<unsigned long long>(before.host_reserved),
          static_cast<unsigned long long>(after.host_reserved),
          static_cast<unsigned long long>(before.owned_device),
          static_cast<unsigned long long>(after.owned_device));
    CHECK(retained_leases() == retained, "[%s] %zu leases retained", label.c_str(),
          retained_leases() - retained);
    g_checks += 3;
  }
  std::printf("allocation_failures: %llu allocations, %llu recovered, %llu refused\n",
              static_cast<unsigned long long>(allocations),
              static_cast<unsigned long long>(recovered),
              static_cast<unsigned long long>(refused));
  std::fflush(stdout);
  CHECK(refused != 0, "[allocation_failures] no allocation failure was refused");
  compare_case("allocation_failures after the failures", run(), expected);
  ex.after_execute = nullptr;
  state.upstream = std::move(pool->pool);
}

void build_existence(StageProgramBuilder& b, std::uint64_t join_kind) {
  auto const trips = b.read(sb::kTrip, sb::kTripRows,
                            sb::trip_fields({trip::kId, trip::kPickupWkb}));
  auto const zones = b.read(sb::kZone, sb::kZoneRows,
                            sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const point = sb::geom_from_wkb(b, b.field_in(trips, trip::kPickupWkb), sb::kPointFamily);
  auto const region = sb::geom_from_wkb(b, b.field_in(zones, zone::kBoundaryWkb),
                                        sb::kRegionFamilies);
  auto const kept = b.join(trips, zones,
                            sb::spatial_predicate(b, "spatial:within", point, region),
                            join_kind);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(kept, {b.field_in(kept, trip::kId)},
                     {{5220, "id", sb::int64(false)}}));
}

// trip -> FILTER ST_DWithin(pickup, POINT (5 5), 3) -> PROJECT (id,
// ST_Distance(pickup, POINT (5 5))) -> TOP_K 5 by distance -> RESULT, the
// distance handed over by a VALUE term: the DWithin scan's point metric
// pages are SDK leases.
constexpr std::uint32_t kMetricOut = 5200;
void build_metric_top_k(StageProgramBuilder& b) {
  auto const trips = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  auto const pickup = [&](std::uint64_t relation) {
    return sb::geom_from_wkb(b, b.field_in(relation, trip::kPickupWkb), sb::kPointFamily);
  };
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const within = sb::dwithin(b, pickup(trips), b.literal_geometry("POINT (5 5)"),
                                  b.literal(sb::float64(false), true, sb::float_bits(3.0)));
  auto const filter = b.filter(trips, within);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const distance = sb::distance(b, pickup(filter), b.literal_geometry("POINT (5 5)"));
  b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, within, distance);
  auto const project = b.project(filter, {b.field_in(filter, trip::kId), distance},
                                 {{kMetricOut, "id", sb::int64(false)},
                                  {kMetricOut + 1, "distance", sb::float64(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  b.result(b.top_k(project, {{b.field_in(project, kMetricOut + 1), false, false}}, 5));
}

using Reached = bool (*)(stage::StageRuntimeTestHooks const&);
bool any_path(stage::StageRuntimeTestHooks const&) { return true; }
bool existence_path(stage::StageRuntimeTestHooks const& h) {
  return h.spatial_join_existence_runs != 0;
}
bool point_metric_scan(stage::StageRuntimeTestHooks const& h) {
  return h.point_metric.scans != 0 && h.point_metric.reused != 0;
}

// The bit of the SDK's lease release in the seam's call site mask.
constexpr std::uint32_t kLeaseRelease =
    1u << static_cast<std::uint32_t>(cugeo_geometry_cuda::primitives::CallSite::LeaseRelease);

std::uint64_t lease_releases(cugeo::geometry::cuda::test::RuntimeFaults const& faults) {
  using cugeo::geometry::cuda::test::kStreamGetCtx;
  std::uint64_t releases = 0;
  auto const calls = faults.calls(kStreamGetCtx);
  for (std::uint64_t call = 1; call <= calls; ++call) {
    if ((faults.call_sites(kStreamGetCtx, call) & kLeaseRelease) != 0) ++releases;
  }
  return releases;
}

// Fails each lease release of `run`'s program in turn (oracle case
// `oracle`); `reached` holds of the first clean run's hooks when the
// program took the path whose leases the section is about.
void release_retry(Context const& context, std::string const& section, char const* oracle,
                   std::function<Run()> const& run, Reached reached) {
  using cugeo::geometry::cuda::test::kStreamGetCtx;
  auto const faults = cugeo::geometry::cuda::test::load_runtime_faults();
  auto const& expected = find_case(oracle);
  stage::StageRuntimeTestHooks hooks;
  stage::set_stage_runtime_test_hooks(&hooks);
  compare_case(section + " whole", run(), expected);
  stage::set_stage_runtime_test_hooks(nullptr);
  CHECK(reached(hooks), "[%s] the program did not take its path: %llu fast, %llu generic "
        "frames, %llu point metric scans", section.c_str(),
        static_cast<unsigned long long>(hooks.fused_fast_frames),
        static_cast<unsigned long long>(hooks.fused_generic_frames),
        static_cast<unsigned long long>(hooks.point_metric.scans));
  auto const retained = retained_leases();
  auto const before = provider_reading(context);
  faults.reset();
  compare_case(section + " counted", run(), expected);
  auto const releases = lease_releases(faults);
  CHECK(releases != 0, "[%s] the program released no device lease", section.c_str());
  CHECK(retained_leases() == retained && provider_reading(context) == before,
        "[%s] a clean run left a lease live", section.c_str());
  std::uint64_t owning = 0;
  for (std::uint64_t nth = 1; nth <= releases; ++nth) {
    auto const label = section + ": lease release " + std::to_string(nth) + " of " +
                       std::to_string(releases) + " fails";
    faults.reset();
    faults.arm_at(kStreamGetCtx, kLeaseRelease, 0, nth, CUDA_ERROR_INVALID_VALUE);
    auto const failed = run();
    faults.disarm();
    CHECK(faults.fired(), "[%s] the release was not failed", label.c_str());
    CHECK(failed.status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "[%s] status %d (%s)", label.c_str(),
          failed.status, failed.message.c_str());
    CHECK(retained_leases() == retained + 1, "[%s] %zu leases retained, expected 1",
          label.c_str(), retained_leases() - retained);
    auto const held = provider_reading(context);
    // A lease over a result the run made holds that result's device bytes; one
    // over the row states of a geometry that outlives the run holds bytes
    // already owned before it.
    if (held.owned_device > before.owned_device) ++owning;
    CHECK(held.host_reserved > before.host_reserved && held.owned_device >= before.owned_device,
          "[%s] the retained lease holds no provider bytes: host reservation %llu -> %llu, "
          "owned device bytes %llu -> %llu",
          label.c_str(), static_cast<unsigned long long>(before.host_reserved),
          static_cast<unsigned long long>(held.host_reserved),
          static_cast<unsigned long long>(before.owned_device),
          static_cast<unsigned long long>(held.owned_device));

    faults.reset();
    faults.arm_at(kStreamGetCtx, kLeaseRelease, 0, 1, CUDA_ERROR_INVALID_VALUE);
    auto const served = run();
    faults.disarm();
    CHECK(faults.fired(), "[%s] the retry made no lease release", label.c_str());
    compare_case(label + ", served while its retry fails", served, expected);
    CHECK(retained_leases() == retained + 1,
          "[%s] %zu leases retained after a failed retry, expected 1", label.c_str(),
          retained_leases() - retained);

    compare_case(label + ", served after the fault clears", run(), expected);
    auto const after = provider_reading(context);
    CHECK(retained_leases() == retained, "[%s] %zu leases retained after the retry",
          label.c_str(), retained_leases() - retained);
    CHECK(after == before,
          "[%s] the retry left the lease live: provider host reservation %llu -> %llu, owned "
          "device bytes %llu -> %llu",
          label.c_str(), static_cast<unsigned long long>(before.host_reserved),
          static_cast<unsigned long long>(after.host_reserved),
          static_cast<unsigned long long>(before.owned_device),
          static_cast<unsigned long long>(after.owned_device));
    g_checks += 9;
  }
  CHECK(owning != 0, "[%s] no retained lease held owned device bytes", section.c_str());
  std::printf("%s: %llu lease releases failed, retained and retried; %llu held owned device "
              "bytes\n",
              section.c_str(), static_cast<unsigned long long>(releases),
              static_cast<unsigned long long>(owning));
  std::fflush(stdout);
}

// Retains a lease of a second context and releases that context: its
// retirement releases the lease again, which fails too when `persists`.
void retire_second_context(Executor& ex, Tables& t, Context const& context, bool persists) {
  using cugeo::geometry::cuda::test::kStreamGetCtx;
  std::string const section = persists ? "retire_abandoned" : "retire_recovered";
  auto const faults = cugeo::geometry::cuda::test::load_runtime_faults();
  auto const& expected = find_case("spatial_null_empty");
  auto const run = [&] { return execute(ex, build_program, both(t)); };
  compare_case(section + " whole", run(), expected);
  auto const retained = retained_leases();
  auto const before = provider_reading(context);
  cugeo::geometry::cudf::detail::reset_native_retirement_telemetry();
  {
    Context second;
    Tables second_tables = import_tables(second);
    {
      Executor second_executor{second};
      faults.reset();
      faults.arm_at(kStreamGetCtx, kLeaseRelease, 0, 1, CUDA_ERROR_INVALID_VALUE);
      auto const failed = execute(second_executor, build_program, both(second_tables));
      faults.disarm();
      CHECK(faults.fired(), "[%s] the second context's release was not failed",
            section.c_str());
      CHECK(failed.status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "[%s] status %d (%s)", section.c_str(),
            failed.status, failed.message.c_str());
      CHECK(retained_leases() == retained + 1, "[%s] %zu leases retained, expected 1",
            section.c_str(), retained_leases() - retained);
      compare_case(section + ", first context served beside the retained lease", run(),
                   expected);
      CHECK(retained_leases() == retained + 1,
            "[%s] the first context's execution released the second's lease", section.c_str());
    }
    release_tables(second_tables);
    faults.reset();
    if (persists) faults.arm_at(kStreamGetCtx, kLeaseRelease, 0, 1, CUDA_ERROR_INVALID_VALUE);
  }
  auto const retirement_releases = lease_releases(faults);
  bool const retirement_failed = faults.fired() != 0;
  faults.disarm();
  auto const telemetry = cugeo::geometry::cudf::detail::native_retirement_telemetry();
  CHECK(retirement_releases == 1, "[%s] the retirement made %llu lease releases, expected 1",
        section.c_str(), static_cast<unsigned long long>(retirement_releases));
  // fired() reports the last armed call, so it is read only when armed.
  CHECK(!persists || retirement_failed, "[%s] the retirement's release was not failed",
        section.c_str());
  CHECK(telemetry.abandoned == (persists ? 1u : 0u),
        "[%s] %llu contexts retired without CUDA cleanup, expected %d", section.c_str(),
        static_cast<unsigned long long>(telemetry.abandoned), persists ? 1 : 0);
  CHECK(retained_leases() == retained, "[%s] %zu leases retained after the retirement",
        section.c_str(), retained_leases() - retained);
  compare_case(section + ", first context served after the retirement", run(), expected);
  CHECK(retained_leases() == retained && provider_reading(context) == before,
        "[%s] the first context's provider readings moved", section.c_str());
  g_checks += 10;
  std::printf("%s: second context retired %s\n", section.c_str(),
              persists ? "without CUDA cleanup, its lease live" : "with its lease released");
  std::fflush(stdout);
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables = import_tables(context);
  {
    Executor executor{context};
    sections("allocation_failures", [&] { allocation_failures(executor, tables, context); });
    auto const program = [&](Build const& build, std::vector<Input> (*inputs)(Tables const&)) {
      return [&executor, &tables, build, inputs] { return execute(executor, build, inputs(tables)); };
    };
    sections("release_retry", [&] {
      release_retry(context, "release_retry", "spatial_null_empty", program(build_program, both),
                    any_path);
    });
    sections("release_retry_existence", [&] {
      release_retry(context, "release_retry_existence", "sj_point_semi",
                    program([](StageProgramBuilder& b) { build_existence(b, CUGEO_GEOMETRY_CUDF_JOIN_SEMI); }, both),
                    existence_path);
      release_retry(context, "release_retry_existence_anti", "sj_point_anti",
                    program([](StageProgramBuilder& b) { build_existence(b, CUGEO_GEOMETRY_CUDF_JOIN_ANTI); }, both),
                    existence_path);
    });
    sections("release_retry_metric_top_k", [&] {
      release_retry(context, "release_retry_metric_top_k", "pc_metric_top_k",
                    program(build_metric_top_k, trip_only), point_metric_scan);
    });
    sections("retire_recovered", [&] { retire_second_context(executor, tables, context, false); });
    sections("retire_abandoned", [&] { retire_second_context(executor, tables, context, true); });
  }
  sections.finish();
  release_tables(tables);
  std::cout << "live stage device leases: " << g_checks << " checks: PASS\n";
  return 0;
}

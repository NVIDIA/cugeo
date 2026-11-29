// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Repeated-region expectations use an independent rectangle model.
#include "prepared_geometry.hpp"
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {

struct PreparedGeometryRegistryTestAccess final {
  static void after_upgrade(PreparedGeometryRegistry& registry, void (*hook)(void*), void* data) {
    registry.after_upgrade_for_test_ = hook;
    registry.test_data_ = data;
  }

  static void lock_from_another_thread(PreparedGeometryRegistry const& registry) {
    std::thread probe{[&] { std::lock_guard lock{registry.mutex_}; }};
    probe.join();
  }
};

}

namespace {

Predicate const kWithin{"spatial:within", false, std::nullopt};
Predicate const kIntersects{"spatial:intersects", false, std::nullopt};

cugeo_geometry_cudf_prepared_geometry_info object_info(cugeo_geometry_cudf_prepared_geometry* object) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_prepared_geometry_info);
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_prepared_geometry_get_info(object, &info, &diag);
  CHECK(status == CUGEO_GEOMETRY_CUDF_SUCCESS, "prepared geometry info %d %s", status, diag.message);
  return info;
}

std::uint64_t used_device_bytes(Context const& context) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_context_get_device_memory(context.value, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "device memory %s", diag.message);
  return info.used_bytes;
}

cugeo_geometry_cudf_status create_object(Context const& context, cugeo_geometry_cuda_geometry* geometry,
                           cugeo_geometry_cudf_parquet_source* source, char const* field,
                           cugeo_geometry_cudf_prepared_geometry** object, std::string* message = nullptr) {
  auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_prepared_geometry_desc);
  desc.geometry = geometry;
  desc.source = source;
  desc.field_name = field == nullptr ? cugeo_geometry_cudf_bytes{} : bytes(field);
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_prepared_geometry_create(context.value, &desc, object, &diag);
  if (message != nullptr) *message = diag.message;
  return status;
}

// The oracle's zone table with its boundary decoded once (CUGEO_GEOMETRY_CUDA_ANY).
struct PreparedZone final {
  Decoded decoded;
  cugeo_geometry_cudf_prepared_geometry* object{};
  cugeo_geometry_cudf_prepared_geometry_info info{};

  PreparedZone(Context const& context, cugeo_geometry_cudf_parquet_source* source = nullptr,
               char const* field = nullptr)
      : decoded(decode_wkb(context, slice(oracle::kZoneBoundaryWkb, 0, oracle::kZoneRows),
                           CUGEO_GEOMETRY_CUDA_ANY)) {
    std::string message;
    auto const status = create_object(context, decoded.geometry, source, field, &object,
                                      &message);
    CHECK(status == CUGEO_GEOMETRY_CUDF_SUCCESS && object != nullptr, "prepared geometry create %d %s",
          status, message.c_str());
    info = object_info(object);
  }
  PreparedZone(PreparedZone const&) = delete;
  PreparedZone& operator=(PreparedZone const&) = delete;
  // The test's own decode reference goes to the first table import's owner;
  // without one it is released here.
  ~PreparedZone() {
    if (object != nullptr) cugeo_geometry_cudf_prepared_geometry_release(object);
    if (!imported && decoded.geometry != nullptr) cugeo_geometry_cuda_geometry_release(decoded.geometry);
  }

  // A zone table whose sidecar binds the object (`bound`), or names its
  // geometry under a fresh owner.
  cugeo_geometry_cudf_table* import(Context const& context, bool bound = true) {
    if (imported) cugeo_geometry_cuda_geometry_retain(decoded.geometry);
    imported = true;
    TableImport table(context, oracle::kZoneRows);
    std::vector<std::optional<std::int64_t>> ids(std::begin(oracle::kZoneId),
                                                 std::end(oracle::kZoneId));
    table.fixed<std::int64_t>(zone::kZoneId, "zone_id", sb::int64(false), ids);
    table.text(zone::kName, "name", sb::text(false),
               slice(oracle::kZoneName, 0, oracle::kZoneRows));
    table.geometry(zone::kBoundaryWkb, "boundary_wkb", false, decoded, 0,
                   bound ? std::optional<cugeo_geometry_cudf_identity>{info.identity} : std::nullopt);
    return table.import(sb::kZone, sb::kZoneRows);
  }

  bool imported{};
};

void expect_counters(char const* check, cugeo_geometry_cudf_prepared_geometry* object, std::uint64_t prepared,
                     std::uint64_t hits, std::uint64_t evictions, bool retained) {
  auto const info = object_info(object);
  CHECK(info.index_preparations == prepared && info.index_hits == hits &&
            info.index_evictions == evictions && (info.index_retained == 1) == retained &&
            info.index_leases == 0,
        "[%s] object counters: %llu preparations (want %llu), %llu hits (want %llu), "
        "%llu evictions (want %llu), retained %u, leases %u",
        check, static_cast<unsigned long long>(info.index_preparations),
        static_cast<unsigned long long>(prepared),
        static_cast<unsigned long long>(info.index_hits),
        static_cast<unsigned long long>(hits),
        static_cast<unsigned long long>(info.index_evictions),
        static_cast<unsigned long long>(evictions), info.index_retained, info.index_leases);
  CHECK(!retained || info.index_device_bytes > 0, "[%s] retained index bytes", check);
  ++g_checks;
}

// Runs `c` against its oracle case; the execution prepared `preparations`
// indexes.
void oracle_run(Executor& ex, Tables& t, JoinCase const& c, bool streamed,
                std::uint64_t preparations, std::string const& check) {
  auto const observed = run_case(ex, t, c, streamed);
  compare_or_status(check, observed.run, find_case(c.label));
  CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", check.c_str(),
        observed.run.status, observed.run.message.c_str());
  CHECK(observed.hooks.spatial_join_index_preparations == preparations,
        "[%s] %llu index preparations, want %llu", check.c_str(),
        static_cast<unsigned long long>(observed.hooks.spatial_join_index_preparations),
        static_cast<unsigned long long>(preparations));
  ++g_checks;
}

void reuse(Context& context, Executor& ex, Tables& base) {
  PreparedZone zone{context};
  CHECK(zone.info.row_count == oracle::kZoneRows && zone.info.file_count == 0 &&
            zone.info.geometry_device_bytes > 0 && zone.info.index_retained == 0 &&
            zone.info.geometry_version.hi == zone.decoded.version.hi &&
            zone.info.geometry_version.lo == zone.decoded.version.lo &&
            (zone.info.identity.hi != 0 || zone.info.identity.lo != 0),
        "created object info");
  Tables t{base.trip, zone.import(context), base.chunks};
  Predicate const covered_by{"spatial:covered_by", false, std::nullopt};
  JoinCase const pairs{"sj_pairs_project", covered_by, false, {}, {}, Consumer::kProject};
  JoinCase pairs_covered{"sj_pairs_project", covered_by, false, {}, {}, Consumer::kProject};
  auto const before = used_device_bytes(context);
  oracle_run(ex, t, pairs_covered, false, 1, "first execution prepares");
  expect_counters("first execution prepares", zone.object, 1, 0, 0, true);
  auto const retained = object_info(zone.object).index_device_bytes;
  // The retained index is the context's: in its device bytes once, beside
  // what it held before the first execution.
  CHECK(used_device_bytes(context) == before + retained,
        "retained index in the context's bytes: %llu, want %llu + %llu",
        static_cast<unsigned long long>(used_device_bytes(context)),
        static_cast<unsigned long long>(before), static_cast<unsigned long long>(retained));
  oracle_run(ex, t, pairs_covered, false, 0, "second execution reuses");
  expect_counters("second execution reuses", zone.object, 1, 1, 0, true);
  pairs_covered.zones_left = true;
  oracle_run(ex, t, pairs_covered, false, 0, "zone-left input order reuses");
  oracle_run(ex, t, pairs_covered, true, 0, "streamed Point side reuses");
  expect_counters("other orders reuse", zone.object, 1, 3, 0, true);
  CHECK(used_device_bytes(context) == before + retained, "reuse retains nothing more");
  // A new import of the same object (another query's table) reuses it.
  auto* again = zone.import(context);
  Tables t2{base.trip, again, base.chunks};
  oracle_run(ex, t2, {"sj_q4_within", kWithin, false}, false, 0, "new import reuses");
  expect_counters("new import reuses", zone.object, 1, 4, 0, true);
  // An execution's lease keeps the index: eviction while a streamed
  // execution pulls its chunks releases nothing, and the rows stay the
  // oracle's.
  Tables leased{base.trip, again, base.chunks};
  std::vector<std::pair<std::uint64_t, std::uint32_t>> pulls;
  leased.chunks.loader = [&](std::size_t index, std::uint64_t* first) {
    std::uint64_t bytes = 1;
    auto pull_diag = diagnostic();
    CHECK(cugeo_geometry_cudf_prepared_geometry_evict_index(zone.object, &bytes, &pull_diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "evict under a lease %s", pull_diag.message);
    pulls.emplace_back(bytes, object_info(zone.object).index_leases);
    auto* table = leased.chunks.tables[index];
    cugeo_geometry_cudf_table_retain(table);
    *first = leased.chunks.firsts[index];
    return table;
  };
  oracle_run(ex, leased, {"sj_q4_within", kWithin, false}, true, 0,
             "eviction under a lease");
  CHECK(!pulls.empty(), "the streamed execution pulled no chunk");
  for (auto const& [bytes, leases] : pulls) {
    CHECK(bytes == 0 && leases == 1,
          "eviction under a lease released %llu bytes with %u leases",
          static_cast<unsigned long long>(bytes), leases);
  }
  expect_counters("eviction under a lease", zone.object, 1, 5, 0, true);
  // Eviction after the execution returns the bytes; the next execution
  // prepares again.
  auto const held = used_device_bytes(context);
  std::uint64_t evicted{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_prepared_geometry_evict_index(zone.object, &evicted, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "evict %s", diag.message);
  CHECK(evicted == retained, "evicted %llu, retained %llu",
        static_cast<unsigned long long>(evicted), static_cast<unsigned long long>(retained));
  CHECK(used_device_bytes(context) == held - retained,
        "eviction returns the index bytes: %llu, want %llu",
        static_cast<unsigned long long>(used_device_bytes(context)),
        static_cast<unsigned long long>(held - retained));
  expect_counters("evicted", zone.object, 1, 5, 1, false);
  evicted = 1;
  CHECK(cugeo_geometry_cudf_prepared_geometry_evict_index(zone.object, &evicted, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS &&
            evicted == 0,
        "evicting no index releases 0 bytes");
  oracle_run(ex, t2, pairs, false, 1, "after eviction prepares again");
  expect_counters("after eviction prepares again", zone.object, 2, 5, 1, true);
  // The same geometry under a fresh owner binds the geometry alone.
  auto* unbound = zone.import(context, false);
  Tables t3{base.trip, unbound, base.chunks};
  oracle_run(ex, t3, pairs, false, 1, "unbound geometry prepares its own");
  expect_counters("unbound geometry prepares its own", zone.object, 2, 5, 1, true);
  cugeo_geometry_cudf_table_release(unbound);
  cugeo_geometry_cudf_table_release(again);
  cugeo_geometry_cudf_table_release(t.zone);
  ++g_checks;
}

// Region frames gathered from the dense zone frame, joined in both input
// orders: TOP_K 3 by zone_id DESC (a subset in a new order) and LIMIT 3 (the
// first rows, which start where the dense frame starts). Each execution
// prepares its own index; its pairs are sj_pairs_project's over the kept zones.
void gathered_frames(Executor& ex, Tables& t) {
  auto const& pinned = find_case("sj_pairs_project");
  auto const width = std::strlen(pinned.types);
  std::vector<std::int64_t> const ids(std::begin(oracle::kZoneId), std::end(oracle::kZoneId));
  auto largest = ids;
  std::sort(largest.begin(), largest.end(), std::greater<>{});
  largest.resize(3);
  std::vector<std::int64_t> const first(ids.begin(), ids.begin() + 3);
  for (auto const top_k : {true, false}) {
    auto const& kept = top_k ? largest : first;
    PairBag want;
    for (std::size_t row = 0; row < pinned.rows; ++row) {
      auto const* trip_id = pinned.cells[row * width];
      auto const* zone_id = pinned.cells[row * width + 1];
      CHECK(trip_id != nullptr && zone_id != nullptr, "sj_pairs_project ids are not NULL");
      if (std::find(kept.begin(), kept.end(), std::stoll(zone_id)) != kept.end()) {
        want.emplace_back(std::stoll(trip_id), std::stoll(zone_id));
      }
    }
    std::sort(want.begin(), want.end());
    for (auto const zones_left : {false, true}) {
      auto const check = std::string{top_k ? "TOP_K 3" : "LIMIT 3"} + " gathered region frame" +
                         (zones_left ? " zone left" : "");
      auto const o = run_built(ex, t, false, 0, [&](StageProgramBuilder& b) {
        auto const trips = all_trips(b);
        auto zones = all_zones(b);
        if (top_k) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
          zones = b.top_k(zones, {{b.field_in(zones, zone::kZoneId), true, false}}, 3);
        } else {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          zones = b.limit(zones, 3);
        }
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const condition = sb::spatial_predicate(b, "spatial:covered_by",
                                                     pickup_of(b, trips), boundary_of(b, zones));
        auto const joined = zones_left ? b.join(zones, trips, condition, CUGEO_GEOMETRY_CUDF_JOIN_INNER)
                                       : b.join(trips, zones, condition, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
        b.result(project_pairs(b, joined));
      });
      CHECK(o.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", check.c_str(), o.run.status,
            o.run.message.c_str());
      auto const got = native_pairs(o.run);
      CHECK(got == want, "[%s] %zu pairs, want %zu", check.c_str(), got.size(), want.size());
      CHECK(o.hooks.spatial_join_index_preparations == 1, "[%s] %llu index preparations, want 1",
            check.c_str(),
            static_cast<unsigned long long>(o.hooks.spatial_join_index_preparations));
      ++g_checks;
    }
  }
}

namespace gra {
#include "live_stage_grouped_region_shapes.inc"
}

// SPATIAL_JOIN's region reduction over a zone table bound to the object
// (gra_q10: zone LEFT JOIN trip ON ST_Within, grouped by zone): the first
// execution prepares the object's index and retains it, later ones, resident
// and streamed, lease it; every execution reduces each Point frame and forms
// no pair.
void region_reduction(Context& context, Executor& ex, Tables& base) {
  PreparedZone zone{context};
  auto* table = zone.import(context);
  gra::Shape s;
  s.oracle = "gra_q10";
  s.zones_left = true;
  s.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
  s.keys = gra::Keys::kIdName;
  s.tail = gra::Tail::kById;
  struct Step final {
    char const* check;
    bool streamed;
    std::uint64_t frames;
    std::uint64_t hits;
  };
  for (auto const& step : {Step{"first reduction prepares", false, 1, 0},
                           Step{"second reduction reuses", false, 1, 1},
                           Step{"streamed reduction reuses", true, 4, 2}}) {
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    b.result(gra::grouped_region(b, s, true));
    auto const run = ex.run(b, {{sb::kZone, table}, {sb::kTrip, base.trip}},
                            step.streamed ? &base.chunks : nullptr);
    stage::set_stage_runtime_test_hooks(nullptr);
    compare_or_status(step.check, run, find_case(gra::oracle_of(s)));
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && hooks.region_reduction_runs == step.frames &&
              hooks.region_reduction_declines == 0 && hooks.spatial_join_runs == 0,
          "[%s] status %d, reduced %llu (want %llu), declined %llu, join runs %llu", step.check,
          run.status, static_cast<unsigned long long>(hooks.region_reduction_runs),
          static_cast<unsigned long long>(step.frames),
          static_cast<unsigned long long>(hooks.region_reduction_declines),
          static_cast<unsigned long long>(hooks.spatial_join_runs));
    ++g_checks;
    expect_counters(step.check, zone.object, 1, step.hits, 0, true);
  }
  cugeo_geometry_cudf_table_release(table);
}

void misses(Context& context, Executor& ex, Tables& base) {
  PreparedZone zone{context};
  Tables t{base.trip, zone.import(context), base.chunks};
  oracle_run(ex, t, {"sj_q4_within", kWithin, false}, false, 1, "dense run retains");
  expect_counters("dense run retains", zone.object, 1, 0, 0, true);
  // A selected region frame.
  std::vector<std::int64_t> const zones{2, 4, 5};
  for (auto const zones_left : {false, true}) {
    oracle_run(ex, t, {"sj_sparse_zones", kIntersects, zones_left, {}, zones}, false, 1,
               "selected region frame");
  }
  // Reordered region frames.
  for (auto const zones_left : {false, true}) {
    JoinCase q4{"sj_q4_contains", {"spatial:contains", true, std::nullopt}, zones_left};
    q4.reorder = true;
    oracle_run(ex, t, q4, false, 1, "reordered region frame");
  }
  gathered_frames(ex, t);
  expect_counters("selected, gathered and reordered frames miss", zone.object, 1, 0, 0, true);
  // A region side whose rows repeat: a SORT over the pairs of a dense join
  // (which uses the retained index), joined again; the second join's index
  // is its own. Grouped by (zone, second trip): every repeat counted.
  std::vector<HostZone> host_zones;
  for (std::size_t z = 0; z < oracle::kZoneRows; ++z) {
    host_zones.push_back(parse_zone(oracle::kZoneBoundaryWkb[z]));
  }
  auto const trips = host_trips();
  std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> want;
  for (std::size_t z = 0; z < host_zones.size(); ++z) {
    std::int64_t mult = 0;
    for (auto const& tr : trips) {
      if (tr.pickup && matches(kWithin, host_zones[z], tr.pickup->first, tr.pickup->second)) {
        ++mult;
      }
    }
    if (mult == 0) continue;
    for (auto const& t2 : trips) {
      if (t2.pickup &&
          matches(kIntersects, host_zones[z], t2.pickup->first, t2.pickup->second)) {
        want[{oracle::kZoneId[z], t2.id}] += mult;
      }
    }
  }
  auto const o = run_built(ex, t, false, 0, [](StageProgramBuilder& b) {
    auto const trips =
        b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
    auto const zones = b.read(sb::kZone, sb::kZoneRows,
                              sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
    auto const first = within_join(b, trips, zones);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const derived = b.sort(first, {{b.field_in(first, trip::kId), true, false}});
    auto const again =
        b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const g = pickup_of(b, again);
    auto const other = b.project(again, {b.field_in(again, trip::kId), g},
                                 {{44, "id2", sb::int64(false)},
                                  {42, "pickup2", b.occurrence_type(g)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const second = b.join(
        other, derived,
        sb::spatial_predicate(b, "spatial:intersects", b.field_in(other, 42),
                              boundary_of(b, derived)),
        CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(second, {b.field_in(second, zone::kZoneId), b.field_in(second, 44)},
                         {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                         {{kOutZoneId, "z", sb::int64(false)},
                          {kOutTripId, "t2", sb::int64(false)},
                          {kOutCount, "n", sb::int64(false)}}));
  });
  CHECK(o.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[repeated region] status %d %s", o.run.status,
        o.run.message.c_str());
  std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> got;
  auto const& r = *o.run.result;
  for (std::size_t row = 0; row < r.rows; ++row) {
    got[{r.columns[0].integer(row), r.columns[1].integer(row)}] = r.columns[2].integer(row);
  }
  CHECK(got == want, "[repeated region] %zu groups, want %zu", got.size(), want.size());
  CHECK(o.hooks.spatial_join_pairs > o.hooks.spatial_join_index_pairs,
        "[repeated region] the second join expands repeated regions");
  CHECK(o.hooks.spatial_join_index_preparations == 1,
        "[repeated region] %llu index preparations: the dense join reuses, the repeating "
        "side prepares its own",
        static_cast<unsigned long long>(o.hooks.spatial_join_index_preparations));
  expect_counters("repeating frame misses", zone.object, 1, 1, 0, true);
  cugeo_geometry_cudf_table_release(t.zone);
}


std::unique_ptr<::cudf::column> device_column(::cudf::data_type type, void const* data,
                                            std::size_t bytes, ::cudf::size_type rows) {
  rmm::device_buffer buffer{data, bytes, ::cudf::get_default_stream()};
  return std::make_unique<::cudf::column>(type, rows, std::move(buffer), rmm::device_buffer{}, 0);
}

// The zone rows as Parquet: zone_id (Int64) and boundary_wkb (Binary WKB).
void write_zone_file(std::filesystem::path const& path) {
  std::vector<std::int64_t> ids(std::begin(oracle::kZoneId), std::end(oracle::kZoneId));
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  for (std::size_t z = 0; z < oracle::kZoneRows; ++z) {
    auto const wkb = *unhex(oracle::kZoneBoundaryWkb[z]);
    chars.append(reinterpret_cast<char const*>(wkb.data()), wkb.size());
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  auto const rows = static_cast<::cudf::size_type>(oracle::kZoneRows);
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(device_column(::cudf::data_type{::cudf::type_id::INT64}, ids.data(),
                                  ids.size() * sizeof(std::int64_t), rows));
  rmm::device_buffer char_buffer{chars.data(), chars.size(), ::cudf::get_default_stream()};
  columns.push_back(::cudf::make_strings_column(
      rows,
      device_column(::cudf::data_type{::cudf::type_id::INT32}, offsets.data(),
                    offsets.size() * sizeof(std::int32_t), rows + 1),
      std::move(char_buffer), 0, rmm::device_buffer{}));
  ::cudf::table table{std::move(columns)};
  ::cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("zone_id").set_nullability(false);
  metadata.column_metadata[1].set_name("boundary_wkb").set_nullability(false)
      .set_output_as_binary(true);
  auto options =
      ::cudf::io::parquet_writer_options::builder(::cudf::io::sink_info{path.string()}, table.view())
          .metadata(std::move(metadata))
          .build();
  ::cudf::io::write_parquet(options);
}

cugeo_geometry_cudf_parquet_source* open_source(Context const& context, std::filesystem::path const& path) {
  auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  auto const text = path.string();
  desc.path = bytes(text);
  cugeo_geometry_cudf_parquet_source* source{};
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_parquet_source_open(context.value, &desc, &source, &diag);
  CHECK(status == CUGEO_GEOMETRY_CUDF_SUCCESS && source != nullptr, "open %s: %d %s", text.c_str(), status,
        diag.message);
  return source;
}

struct ::stat stat_of(std::filesystem::path const& path) {
  struct ::stat value{};
  CHECK(::stat(path.c_str(), &value) == 0, "stat %s", path.c_str());
  return value;
}

std::int64_t nanoseconds(struct ::timespec const& value) {
  return static_cast<std::int64_t>(value.tv_sec) * 1'000'000'000 + value.tv_nsec;
}

cugeo_geometry_cudf_status check_source(cugeo_geometry_cudf_prepared_geometry* object) {
  auto diag = diagnostic();
  return cugeo_geometry_cudf_prepared_geometry_check_source(object, &diag);
}

enum class Change { kStatusTime, kModificationTime, kSize, kInode };

char const* change_name(Change change) {
  switch (change) {
    case Change::kStatusTime: return "status-change time (chmod)";
    case Change::kModificationTime: return "modification time";
    case Change::kSize: return "size";
    case Change::kInode: return "inode";
  }
  return "";
}

void apply(Change change, std::filesystem::path const& path) {
  auto const before = stat_of(path);
  switch (change) {
    case Change::kStatusTime:
      // The mode toggles and returns: only the status-change time moves.
      CHECK(::chmod(path.c_str(), before.st_mode ^ S_IXUSR) == 0, "chmod");
      CHECK(::chmod(path.c_str(), before.st_mode) == 0, "chmod back");
      break;
    case Change::kModificationTime: {
      struct ::timespec const times[2]{before.st_atim,
                                       {before.st_mtim.tv_sec + 7, before.st_mtim.tv_nsec}};
      CHECK(::utimensat(AT_FDCWD, path.c_str(), times, 0) == 0, "utimensat");
      break;
    }
    case Change::kSize: {
      std::ofstream out{path, std::ios::binary | std::ios::app};
      out.put('\0');
      break;
    }
    case Change::kInode: {
      auto const copy = path.string() + ".copy";
      std::filesystem::copy_file(path, copy);
      struct ::timespec const times[2]{before.st_atim, before.st_mtim};
      CHECK(::utimensat(AT_FDCWD, copy.c_str(), times, 0) == 0, "utimensat copy");
      std::filesystem::rename(copy, path);
      break;
    }
  }
  auto const after = stat_of(path);
  auto const moved = [&] {
    switch (change) {
      case Change::kStatusTime:
        return nanoseconds(after.st_ctim) != nanoseconds(before.st_ctim) &&
               after.st_ino == before.st_ino && after.st_size == before.st_size &&
               nanoseconds(after.st_mtim) == nanoseconds(before.st_mtim);
      case Change::kModificationTime:
        return nanoseconds(after.st_mtim) != nanoseconds(before.st_mtim) &&
               after.st_ino == before.st_ino && after.st_size == before.st_size;
      case Change::kSize:
        return after.st_size != before.st_size && after.st_ino == before.st_ino;
      case Change::kInode:
        return after.st_ino != before.st_ino && after.st_size == before.st_size &&
               nanoseconds(after.st_mtim) == nanoseconds(before.st_mtim);
    }
    return false;
  }();
  CHECK(moved, "the %s change moved its detector", change_name(change));
}

void source_stamps(Context& context, Executor& ex, Tables& base) {
  auto const root = std::filesystem::temp_directory_path() /
                    ("cugeo_geometry_cudf_prepared_geometry_" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  for (auto const change :
       {Change::kStatusTime, Change::kModificationTime, Change::kSize, Change::kInode}) {
    auto const path = root / "zone.parquet";
    std::filesystem::remove(path);
    write_zone_file(path);
    auto* source = open_source(context, path);
    auto source_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_info);
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_parquet_source_get_info(source, &source_info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS &&
              source_info.file_count == 1 && source_info.row_count == oracle::kZoneRows,
          "source info: %llu files", static_cast<unsigned long long>(source_info.file_count));
    auto stamp = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_file_stamp);
    CHECK(cugeo_geometry_cudf_parquet_source_get_file_stamp(source, 0, &stamp, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "file stamp %s", diag.message);
    auto const opened = stat_of(path);
    CHECK(stamp.device == opened.st_dev && stamp.inode == opened.st_ino &&
              stamp.size_bytes == static_cast<std::uint64_t>(opened.st_size) &&
              stamp.modified_ns == nanoseconds(opened.st_mtim) &&
              stamp.changed_ns == nanoseconds(opened.st_ctim),
          "the file stamp is the file's stat");
    auto missing = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_file_stamp);
    CHECK(cugeo_geometry_cudf_parquet_source_get_file_stamp(source, 1, &missing, &diag) ==
              CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
          "a file index past file_count");
    {
      PreparedZone zone{context, source, "boundary_wkb"};
      CHECK(zone.info.file_count == 1, "object file count");
      CHECK(check_source(zone.object) == CUGEO_GEOMETRY_CUDF_SUCCESS, "an unchanged source checks");
      Tables t{base.trip, zone.import(context), base.chunks};
      oracle_run(ex, t, {"sj_q4_within", kWithin, false}, false, 1, "source-backed object");
      apply(change, path);
      CHECK(check_source(zone.object) == CUGEO_GEOMETRY_CUDF_IO_ERROR, "a changed %s fails the check",
            change_name(change));
      auto const observed = run_case(ex, t, {"sj_q4_within", kWithin, false}, false);
      CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_IO_ERROR,
            "an execution reading the bound geometry after the %s changed: status %d %s",
            change_name(change), observed.run.status, observed.run.message.c_str());
      cugeo_geometry_cudf_table_release(t.zone);
    }
    cugeo_geometry_cudf_parquet_source_release(source);
    ++g_checks;
  }
  // Create refuses a descriptor whose parts do not match.
  auto const path = root / "zone.parquet";
  std::filesystem::remove(path);
  write_zone_file(path);
  auto* source = open_source(context, path);
  auto zone = decode_wkb(context, slice(oracle::kZoneBoundaryWkb, 0, oracle::kZoneRows),
                         CUGEO_GEOMETRY_CUDA_ANY);
  auto trips = decode_wkb(context, slice(oracle::kTripPickupWkb, 0, oracle::kTripRows),
                          CUGEO_GEOMETRY_CUDA_POINT);
  cugeo_geometry_cudf_prepared_geometry* object{};
  CHECK(create_object(context, zone.geometry, source, "missing", &object) ==
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && object == nullptr,
        "a field the source lacks");
  CHECK(create_object(context, zone.geometry, source, "zone_id", &object) ==
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "a field that is not Binary");
  CHECK(create_object(context, zone.geometry, source, nullptr, &object) ==
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "a source without a field");
  CHECK(create_object(context, zone.geometry, nullptr, "boundary_wkb", &object) ==
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "a field without a source");
  CHECK(create_object(context, trips.geometry, source, "boundary_wkb", &object) ==
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "geometry rows that differ from the source's");
  CHECK(create_object(context, nullptr, nullptr, nullptr, &object) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "no geometry");
  {
    Context other;
    auto foreign = decode_wkb(other, slice(oracle::kZoneBoundaryWkb, 0, oracle::kZoneRows),
                              CUGEO_GEOMETRY_CUDA_ANY);
    CHECK(create_object(context, foreign.geometry, nullptr, nullptr, &object) ==
              CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
          "geometry of another context");
    auto* other_source = open_source(other, path);
    CHECK(create_object(context, zone.geometry, other_source, "boundary_wkb", &object) ==
              CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
          "a source of another context");
    cugeo_geometry_cudf_parquet_source_release(other_source);
    cugeo_geometry_cuda_geometry_release(foreign.geometry);
  }
  cugeo_geometry_cuda_geometry_release(trips.geometry);
  cugeo_geometry_cuda_geometry_release(zone.geometry);
  cugeo_geometry_cudf_parquet_source_release(source);
  std::filesystem::remove_all(root);
  ++g_checks;
}

void release(Context& context, Executor& ex, Tables& base) {
  auto const empty = used_device_bytes(context);
  std::uint64_t held{};
  {
    PreparedZone zone{context};
    Tables t{base.trip, zone.import(context), base.chunks};
    oracle_run(ex, t, {"sj_q4_within", kWithin, false}, false, 1, "before release");
    auto const info = object_info(zone.object);
    held = info.geometry_device_bytes + info.index_device_bytes;
    CHECK(used_device_bytes(context) >= empty + held, "the object's bytes are the context's");
    cugeo_geometry_cudf_table_release(t.zone);
  }
  CHECK(used_device_bytes(context) == empty,
        "releasing the object and its table returns %llu bytes: used %llu, want %llu",
        static_cast<unsigned long long>(held),
        static_cast<unsigned long long>(used_device_bytes(context)),
        static_cast<unsigned long long>(empty));
  ++g_checks;
}

// Tier: merge. The registry must never release a final shared owner while
// holding its lock, including when another thread drops the last public handle.
void registry_release() {
  using cugeo::geometry::cudf::detail::PreparedGeometryRegistry;
  using cugeo::geometry::cudf::detail::PreparedGeometryRegistryTestAccess;
  using cugeo::geometry::cudf::detail::PreparedGeometryState;

  struct Device final {
    std::function<void()> on_free;
    std::uint64_t lent{};

    static cugeo_geometry_cudf_status allocate(void* opaque, std::uint64_t bytes, std::uint64_t,
                                 std::uintptr_t, void** out) {
      if (cudaMalloc(out, bytes) != cudaSuccess) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
      static_cast<Device*>(opaque)->lent += bytes;
      return CUGEO_GEOMETRY_CUDF_SUCCESS;
    }
    static void deallocate(void* opaque, void* pointer, std::uint64_t bytes, std::uint64_t,
                           std::uintptr_t stream) {
      auto& self = *static_cast<Device*>(opaque);
      if (self.on_free) self.on_free();
      CHECK(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess,
            "retire allocator block");
      CHECK(cudaFree(pointer) == cudaSuccess, "free allocator block");
      self.lent -= bytes;
    }
  } device;
  auto allocator = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
  allocator.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
  allocator.user_data = &device;
  allocator.allocate = Device::allocate;
  allocator.deallocate = Device::deallocate;
  ContextResources resources;
  resources.device_allocator = &allocator;
  {
    Context context{resources};
    auto const baseline = used_device_bytes(context);
    auto const lent_before = device.lent;
    for (int mismatch = 0; mismatch != 4; ++mismatch) {
      PreparedGeometryRegistry registry;
      auto decoded = decode_wkb(context, slice(oracle::kZoneBoundaryWkb, 0, 1), CUGEO_GEOMETRY_CUDA_ANY);
      cugeo_geometry_cudf_prepared_geometry* object{};
      CHECK(create_object(context, decoded.geometry, nullptr, nullptr, &object) == CUGEO_GEOMETRY_CUDF_SUCCESS,
            "create registry candidate");
      auto const info = object_info(object);
      std::weak_ptr<PreparedGeometryState> weak = object->state().shared_from_this();
      registry.add(object->state().shared_from_this());
      CHECK(registry.find(decoded.geometry, info.geometry_version, info.identity, 1) != nullptr,
            "matching registry candidate stays live");
      cugeo_geometry_cuda_geometry_release(decoded.geometry);
      CHECK(used_device_bytes(context) > baseline, "candidate owns device memory");

      bool released_in_find{};
      bool inside_find{};
      bool allocator_reached{};
      device.on_free = [&] {
        CHECK(inside_find && released_in_find && weak.expired(),
              "find releases the final candidate owner through the allocator");
        if (!allocator_reached) {
          std::fprintf(stderr, "registry mismatch %d: final-owner allocator callback\n", mismatch);
        }
        PreparedGeometryRegistryTestAccess::lock_from_another_thread(registry);
        allocator_reached = true;
      };
      struct Release final {
        cugeo_geometry_cudf_prepared_geometry** object;
        bool* released;
        bool* allocator_reached;
      } release{&object, &released_in_find, &allocator_reached};
      PreparedGeometryRegistryTestAccess::after_upgrade(registry, [](void* opaque) {
        auto& value = *static_cast<Release*>(opaque);
        auto* handle = std::exchange(*value.object, nullptr);
        CHECK(handle != nullptr, "the candidate's last public handle is live");
        std::thread releaser{[handle] { cugeo_geometry_cudf_prepared_geometry_release(handle); }};
        releaser.join();
        CHECK(!*value.allocator_reached, "find keeps the candidate alive after handle release");
        *value.released = true;
      }, &release);
      auto* geometry = mismatch == 0 ? nullptr : decoded.geometry;
      auto version = info.geometry_version;
      auto owner = info.identity;
      if (mismatch == 1) version.hi ^= 1;
      if (mismatch == 2) owner.lo ^= 1;
      auto const rows = mismatch == 3 ? 2u : 1u;
      inside_find = true;
      CHECK(registry.find(geometry, version, owner, rows) == nullptr,
            "a mismatching candidate does not bind");
      inside_find = false;
      device.on_free = nullptr;
      PreparedGeometryRegistryTestAccess::after_upgrade(registry, nullptr, nullptr);
      CHECK(released_in_find && allocator_reached && weak.expired(),
            "final-owner allocator callback was exercised");
      CHECK(used_device_bytes(context) == baseline && device.lent == lent_before,
            "find returns all candidate device memory");
      CHECK(registry.find(decoded.geometry, info.geometry_version, info.identity, 1) == nullptr,
            "an expired registry entry does not bind");
      ++g_checks;
    }
  }
  CHECK(device.lent == 0, "context release returns all allocator blocks");
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables;
  tables.trip = import_trip(context, 0, oracle::kTripRows);
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  tables.chunks.input_id = sb::kTrip;
  tables.chunks.total_rows = oracle::kTripRows;
  append_chunks(tables.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  {
    Executor executor{context};
    sections("reuse", [&] { reuse(context, executor, tables); });
    sections("misses", [&] { misses(context, executor, tables); });
    sections("region_reduction", [&] { region_reduction(context, executor, tables); });
    sections("source_stamps", [&] { source_stamps(context, executor, tables); });
    sections("release", [&] { release(context, executor, tables); });
    sections("registry_release", [&] { registry_release(); });
  }
  sections.finish();
  for (auto* chunk : tables.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(tables.trip);
  std::printf("prepared geometry objects (PostgreSQL oracle + host model): %d checks PASS\n",
              g_checks);
  return 0;
}

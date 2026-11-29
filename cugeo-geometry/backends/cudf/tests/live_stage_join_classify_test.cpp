// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma GCC diagnostic ignored "-Wunused-function"
#include "stage_program_builder.hpp"
#include "sdk_fast_path_fault.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "live_stage_occupied.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "result_stream.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "support/join_profile.hpp"

// Corrupts the next borrowed classification view: the real lease, with its
// multi-match segment counts no longer describing its arrays.
namespace malformed_view {
enum class Corruption { none, extra_match, no_segments };
inline Corruption armed{};
inline cugeo_geometry_cuda_device_lease* lease{};
inline bool released{};
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_point_region_classifications_device(
    cugeo_geometry_cuda_result* result, CUstream stream,
    cugeo_geometry_cuda_cuda_point_region_classification_result_view* view, cugeo_geometry_cuda_device_lease** lease,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
  using Function = decltype(&cugeo_geometry_cuda_result_borrow_point_region_classifications_device);
  static auto const forward = cugeo::geometry::cuda::test_support::next_symbol<Function>(
      "cugeo_geometry_cuda_result_borrow_point_region_classifications_device");
  auto const status = forward(result, stream, view, lease, diagnostic);
  using malformed_view::Corruption;
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || malformed_view::armed == Corruption::none) return status;
  if (malformed_view::armed == Corruption::extra_match) {
    if (view->multi_point_count == 0) std::abort();
    ++view->multi_match_count;
  } else {
    if (view->multi_match_count == 0) std::abort();
    view->multi_point_count = 0;
  }
  malformed_view::armed = Corruption::none;
  malformed_view::lease = *lease;
  return status;
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_device_lease_release(cugeo_geometry_cuda_device_lease* lease,
                                                  cugeo_geometry_cuda_diagnostic* diagnostic) {
  using Function = decltype(&cugeo_geometry_cuda_device_lease_release);
  static auto const forward =
      cugeo::geometry::cuda::test_support::next_symbol<Function>("cugeo_geometry_cuda_device_lease_release");
  auto const status = forward(lease, diagnostic);
  if (lease != nullptr && lease == malformed_view::lease && status == CUGEO_GEOMETRY_CUDA_SUCCESS) {
    malformed_view::released = true;
    malformed_view::lease = nullptr;
  }
  return status;
}

namespace {

std::string hex_bytes(std::vector<std::uint8_t> const& bytes) {
  static char const* digits = "0123456789abcdef";
  std::string out;
  for (auto b : bytes) {
    out.push_back(digits[b >> 4]);
    out.push_back(digits[b & 15]);
  }
  return out;
}

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}

void put_f64(std::vector<std::uint8_t>& out, double d) {
  std::uint64_t value;
  std::memcpy(&value, &d, 8);
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}

using Ring = std::vector<std::pair<double, double>>;
using Poly = std::vector<Ring>;

void poly_body(std::vector<std::uint8_t>& out, Poly const& poly) {
  out.push_back(1);
  put_u32(out, 3);
  put_u32(out, static_cast<std::uint32_t>(poly.size()));
  for (auto const& ring : poly) {
    put_u32(out, static_cast<std::uint32_t>(ring.size()));
    for (auto [x, y] : ring) {
      put_f64(out, x);
      put_f64(out, y);
    }
  }
}

std::string polygon(Poly const& poly) {
  std::vector<std::uint8_t> out;
  poly_body(out, poly);
  return hex_bytes(out);
}

std::string point(double x, double y) {
  std::vector<std::uint8_t> out{1};
  put_u32(out, 1);
  put_f64(out, x);
  put_f64(out, y);
  return hex_bytes(out);
}

Ring box(double x0, double y0, double x1, double y1) {
  return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}};
}

struct Data final {
  std::vector<std::string> zone_wkb;
  std::vector<std::optional<std::int64_t>> zone_ids;
  std::vector<std::string> zone_names;
  std::vector<std::optional<std::string>> pickup, dropoff;
  std::vector<std::optional<std::int64_t>> trip_ids;
};

void add_zone(Data& d, std::string wkb) {
  d.zone_ids.push_back(static_cast<std::int64_t>(d.zone_ids.size() + 1));
  d.zone_names.push_back("z" + std::to_string(d.zone_ids.size()));
  d.zone_wkb.push_back(std::move(wkb));
}

// The stage oracle's jc_zone and jc_trip tables.
Data classify_data() {
  Data d;
  for (std::size_t z = 0; z < oracle::kJcZoneRows; ++z) {
    d.zone_ids.push_back(oracle::kJcZoneZoneId[z]);
    d.zone_names.push_back(oracle::kJcZoneName[z]);
    d.zone_wkb.push_back(oracle::kJcZoneBoundaryWkb[z]);
  }
  auto const wkb = [](char const* hex) {
    return hex == nullptr ? std::optional<std::string>{} : std::optional<std::string>{hex};
  };
  for (std::size_t t = 0; t < oracle::kJcTripRows; ++t) {
    d.trip_ids.push_back(oracle::kJcTripId[t]);
    d.pickup.push_back(wkb(oracle::kJcTripPickupWkb[t]));
    d.dropoff.push_back(wkb(oracle::kJcTripDropoffWkb[t]));
  }
  return d;
}

// `copies` identical zones and `trips` Points inside all of them.
Data overlap_data(std::size_t copies, std::size_t trips) {
  Data d;
  for (std::size_t z = 0; z < copies; ++z) add_zone(d, polygon({box(0, 0, 10, 10)}));
  for (std::size_t t = 0; t < trips; ++t) {
    d.trip_ids.push_back(static_cast<std::int64_t>(t + 1));
    d.pickup.push_back(point(1 + static_cast<double>(t % 80) * 0.1,
                             1 + static_cast<double>(t / 80) * 0.1));
    d.dropoff.push_back(d.pickup.back());
  }
  return d;
}

std::vector<char const*> pointers(std::vector<std::optional<std::string>> const& values,
                                  std::size_t begin, std::size_t end) {
  std::vector<char const*> out;
  for (std::size_t i = begin; i < end; ++i) out.push_back(values[i] ? values[i]->c_str() : nullptr);
  return out;
}

cugeo_geometry_cudf_table* import_trips(Context const& context, Data const& d, std::size_t begin,
                          std::size_t end) {
  TableImport table(context, end - begin);
  table.fixed<std::int64_t>(trip::kId, "id", sb::int64(false),
                            std::vector<std::optional<std::int64_t>>(
                                d.trip_ids.begin() + static_cast<std::ptrdiff_t>(begin),
                                d.trip_ids.begin() + static_cast<std::ptrdiff_t>(end)));
  table.geometry(trip::kPickupWkb, "pickup_wkb", true,
                 decode_wkb(context, pointers(d.pickup, begin, end), CUGEO_GEOMETRY_CUDA_POINT));
  table.geometry(trip::kDropoffWkb, "dropoff_wkb", true,
                 decode_wkb(context, pointers(d.dropoff, begin, end), CUGEO_GEOMETRY_CUDA_POINT));
  return table.import(sb::kTrip, sb::kTripRows);
}

// `device_columns`: CUDA-resident columns, which a partition cache keeps for
// the later scans of a partitioned input.
cugeo_geometry_cudf_table* import_zones(Context const& context, Data const& d, std::int32_t srid = 0,
                          char const* input_id = sb::kZone,
                          char const* row_domain = sb::kZoneRows, bool device_columns = false) {
  TableImport table(context, d.zone_ids.size());
  if (device_columns) table.device_columns();
  table.fixed<std::int64_t>(zone::kZoneId, "zone_id", sb::int64(false), d.zone_ids);
  std::vector<char const*> names;
  std::vector<char const*> wkb;
  for (auto const& name : d.zone_names) names.push_back(name.c_str());
  for (auto const& w : d.zone_wkb) wkb.push_back(w.c_str());
  table.text(zone::kName, "name", sb::text(false), names);
  table.geometry(zone::kBoundaryWkb, "boundary_wkb", false,
                 decode_wkb(context, wkb, CUGEO_GEOMETRY_CUDA_ANY, srid), srid);
  return table.import(input_id, row_domain);
}

// A second zone Read: zone_id as kZoneD, the boundary as kRegionD.
std::uint64_t second_zones(StageProgramBuilder& b) {
  auto const zones =
      b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const g = boundary_of(b, zones);
  return b.project(zones, {b.field_in(zones, zone::kZoneId), g},
                   {{kZoneD, "zone_id2", sb::int64(false)},
                    {kRegionD, "region2", b.occurrence_type(g)}});
}

struct Spec final {
  char const* predicate{};
  bool region_first{};
  bool chain{};
  bool sparse{};
  bool zones_left{};
  std::optional<double> radius;
  bool count{};
};

std::string label(Spec const& s) {
  return std::string(s.radius ? "dwithin" : s.predicate) + (s.region_first ? " rf" : " pf") +
         (s.chain ? " chain" : " single") + (s.sparse ? " sparse" : "") +
         (s.zones_left ? " zl" : "");
}

// Single: SPATIAL_JOIN(trip, zones) on the dropoff, projected to (trip id,
// zone id). Chain: SPATIAL_JOIN(SPATIAL_JOIN(trip, zones) on the pickup,
// zones) on the dropoff, projected to (trip id, zone id, zone id).
Program program(Spec s, std::vector<std::int64_t> ids) {
  return [s, ids](StageProgramBuilder& b) {
    auto trips = s.chain ? b.read(sb::kTrip, sb::kTripRows,
                                  sb::trip_fields({trip::kId, trip::kPickupWkb,
                                                   trip::kDropoffWkb}))
                         : b.read(sb::kTrip, sb::kTripRows,
                                  sb::trip_fields({trip::kId, trip::kDropoffWkb}));
    if (s.sparse) trips = id_filter(b, trips, trip::kId, ids);
    auto const on = [&](std::uint64_t pt, std::uint64_t region) {
      if (s.radius) {
        return s.region_first ? sb::dwithin(b, region, pt, radius(b, *s.radius))
                              : sb::dwithin(b, pt, region, radius(b, *s.radius));
      }
      return s.region_first ? sb::spatial_predicate(b, s.predicate, region, pt)
                            : sb::spatial_predicate(b, s.predicate, pt, region);
    };
    auto const left = s.chain ? within_join(b, trips, all_zones(b)) : trips;
    auto const zones = second_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const predicate = on(dropoff_of(b, left), b.field_in(zones, kRegionD));
    auto const joined = s.zones_left ? b.join(zones, left, predicate, CUGEO_GEOMETRY_CUDF_JOIN_INNER)
                                     : b.join(left, zones, predicate, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    if (s.count) {
      b.result(keyless_count(b, joined));
      return;
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    if (!s.chain) {
      b.result(b.project(joined, {b.field_in(joined, trip::kId), b.field_in(joined, kZoneD)},
                         {{kOutTripId, "trip_id", sb::int64(false)},
                          {kOutZoneD, "zone2", sb::int64(false)}}));
      return;
    }
    b.result(b.project(joined,
                       {b.field_in(joined, trip::kId), b.field_in(joined, zone::kZoneId),
                        b.field_in(joined, kZoneD)},
                       {{kOutTripId, "trip_id", sb::int64(false)},
                        {kOutZoneId, "zone1", sb::int64(false)},
                        {kOutZoneD, "zone2", sb::int64(false)}}));
  };
}

using Rows = std::vector<std::vector<std::int64_t>>;

Rows rows_of(Run const& run) {
  Rows out;
  if (!run.result) return out;
  auto const& result = *run.result;
  for (std::size_t row = 0; row < result.rows; ++row) {
    std::vector<std::int64_t> values;
    for (auto const& column : result.columns) values.push_back(column.integer(row));
    out.push_back(std::move(values));
  }
  std::sort(out.begin(), out.end());
  return out;
}

struct Inputs final {
  cugeo_geometry_cudf_table* trips{};
  cugeo_geometry_cudf_table* zones{};
  Chunks* chunks{};
};

struct Outcome final {
  cugeo_geometry_cudf_status status{};
  std::string message;
  Rows rows;
  stage::StageRuntimeTestHooks hooks;
  join_profile::Observation profile{};
};

// `decline_first` != 0 declines every classification from that attempt on,
// so the pair cursor serves the rest of the join.
Outcome execute(Executor& ex, Inputs const& in, Program const& p, bool streamed,
                std::uint64_t capacity, std::uint64_t decline_first,
                bool index_sharing_off = false) {
  stage::StageRuntimeTestHooks hooks;
  hooks.spatial_join_page_capacity = capacity;
  hooks.region_index_sharing_off = index_sharing_off;
  hooks.faults.classify_decline_first = decline_first;
  hooks.faults.classify_decline_count = decline_first != 0 ? std::uint64_t{1} << 60 : 0;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  p(b);
  if (streamed) in.chunks->next = 1;
  auto run = join_profile::run([&] {
    return ex.run(b, {{sb::kZone, in.zones}, {sb::kTrip, in.trips}},
                  streamed ? in.chunks : nullptr);
  });
  stage::set_stage_runtime_test_hooks(nullptr);
  return {run.status, run.message, rows_of(run), hooks, join_profile::last};
}

void print_row(char const* side, std::vector<std::int64_t> const& row) {
  std::fprintf(stderr, "  %s:", side);
  for (auto v : row) std::fprintf(stderr, " %lld", static_cast<long long>(v));
  std::fprintf(stderr, "\n");
}

void expect_same(std::string const& check, Outcome const& want, Outcome const& got) {
  ++g_checks;
  if (want.status == got.status && want.rows == got.rows) {
    got.profile.check(got.status);
    return;
  }
  Rows only_want;
  Rows only_got;
  std::set_difference(want.rows.begin(), want.rows.end(), got.rows.begin(), got.rows.end(),
                      std::back_inserter(only_want));
  std::set_difference(got.rows.begin(), got.rows.end(), want.rows.begin(), want.rows.end(),
                      std::back_inserter(only_got));
  for (std::size_t i = 0; i < only_want.size() && i < 8; ++i) print_row("missing", only_want[i]);
  for (std::size_t i = 0; i < only_got.size() && i < 8; ++i) print_row("extra", only_got[i]);
  CHECK(false, "[%s] status %d vs %d, rows %zu vs %zu: %s / %s", check.c_str(), want.status,
        got.status, want.rows.size(), got.rows.size(), want.message.c_str(),
        got.message.c_str());
}

// The (trip id, zone id) pairs of jc oracle case `name`.
std::multimap<std::int64_t, std::int64_t> reference_pairs(std::string const& name) {
  auto const& c = find_case(name);
  CHECK(std::strcmp(c.status, "CUGEO_GEOMETRY_CUDF_SUCCESS") == 0 && std::strcmp(c.types, "ii") == 0,
        "oracle case %s: status %s, types %s", c.name, c.status, c.types);
  std::multimap<std::int64_t, std::int64_t> out;
  for (std::size_t row = 0; row < c.rows; ++row) {
    out.emplace(std::stoll(c.cells[2 * row]), std::stoll(c.cells[2 * row + 1]));
  }
  return out;
}

// The chain oracle is a Cartesian product of independently captured pickup and dropoff pairs.
Outcome reference(Spec const& s, std::set<std::int64_t> const& kept) {
  auto const predicate =
      s.radius ? std::string{"dwithin"} : std::string{s.predicate}.substr(std::strlen("spatial:"));
  auto const dropoffs =
      reference_pairs("jc_" + predicate + (s.region_first ? "_rf" : "_pf") + "_dropoff");
  Outcome out{CUGEO_GEOMETRY_CUDF_SUCCESS, "", {}, {}};
  if (!s.chain) {
    for (auto const& [t, z] : dropoffs) {
      if (kept.count(t) != 0) out.rows.push_back({t, z});
    }
  } else {
    for (auto const& [t, z1] : reference_pairs("jc_within_pf_pickup")) {
      if (kept.count(t) == 0) continue;
      auto const [lo, hi] = dropoffs.equal_range(t);
      for (auto it = lo; it != hi; ++it) out.rows.push_back({t, z1, it->second});
    }
  }
  std::sort(out.rows.begin(), out.rows.end());
  return out;
}

// The quick subset (sanitizers), the merge subset, or every case.
enum class Scope { quick, merge, full };

// `only`: one predicate ("spatial:within", ...), "dwithin", or all (nullptr).
// `part` of `parts`: the cases whose index is `part` modulo `parts`.
void differential(Context const& context, Scope scope, char const* only, std::size_t part = 0,
                  std::size_t parts = 1) {
  auto const quick = scope == Scope::quick;
  auto const wanted = [&](char const* predicate) {
    return only == nullptr || std::strcmp(only, predicate) == 0;
  };
  // Every jc_trip row: one full period of the pickup grid walk, so every
  // grid Point, the near-vertex ones, the outside one, NULL and EMPTY are
  // each a pickup once.
  auto const data = classify_data();
  std::size_t const trip_count = quick ? 240 : data.trip_ids.size();
  auto* zones = import_zones(context, data);
  auto* trips = import_trips(context, data, 0, trip_count);
  Chunks chunks;
  chunks.input_id = sb::kTrip;
  chunks.total_rows = trip_count;
  std::vector<std::size_t> const bounds{0, trip_count / 4, trip_count / 4, trip_count * 3 / 4,
                                        trip_count};
  append_chunks(chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trips(context, data, first, last);
  });
  std::vector<std::int64_t> sparse;
  for (std::size_t i = 0; i < trip_count; i += 3) sparse.push_back(*data.trip_ids[i]);
  std::set<std::int64_t> all_kept;
  for (std::size_t i = 0; i < trip_count; ++i) all_kept.insert(*data.trip_ids[i]);
  std::set<std::int64_t> const sparse_kept(sparse.begin(), sparse.end());
  Inputs const in{trips, zones, &chunks};
  Executor ex{context};

  std::vector<Spec> specs;
  for (auto const* predicate : {"spatial:within", "spatial:contains", "spatial:intersects",
                                "spatial:covers", "spatial:covered_by"}) {
    if (!wanted(predicate)) continue;
    for (bool region_first : {false, true}) {
      for (bool sparse_points : {false, true}) {
        if (quick && region_first == sparse_points) continue;
        if (!quick || !region_first) {
          specs.push_back(Spec{predicate, region_first, false, sparse_points, false, {}, false});
        }
        for (bool zones_left : {false, true}) {
          if (quick && zones_left != region_first) continue;
          specs.push_back(
              Spec{predicate, region_first, true, sparse_points, zones_left, {}, false});
        }
      }
    }
  }
  for (bool region_first : {false, true}) {
    for (bool chain : {false, true}) {
      if (!wanted("dwithin")) continue;
      if (quick && (region_first || !chain)) continue;
      specs.push_back(Spec{nullptr, region_first, chain, false, false, 0.5, false});
    }
  }
  struct Variant final {
    bool streamed;
    std::uint64_t capacity;
    std::uint64_t decline_first;
  };
  std::vector<Variant> const variants =
      quick   ? std::vector<Variant>{{true, 3, 0}, {false, 1, 3}}
      : scope == Scope::merge
          ? std::vector<Variant>{{false, 0, 0}, {true, 3, 0}, {true, 3, 2}}
          : std::vector<Variant>{{false, 0, 0}, {false, 3, 0}, {true, 0, 0},
                                 {true, 17, 0}, {false, 1, 3}, {true, 3, 2}};
  // Within (interior only), Intersects (interior and boundary) and DWithin
  // (the cursor) run every variant. Contains, Covers and CoveredBy classify
  // the same way and page through the same emission, so they skip the
  // resident small pages (resident capacity 3, capacity 1 with a decline);
  // they keep streamed capacity 3 with a decline.
  auto const every_variant = only == nullptr || std::strcmp(only, "spatial:within") == 0 ||
                             std::strcmp(only, "spatial:intersects") == 0 ||
                             std::strcmp(only, "dwithin") == 0;
  std::size_t nonempty = 0;
  std::size_t ran = 0;
  for (std::size_t i = part; i < specs.size(); i += parts) {
    auto const& s = specs[i];
    ++ran;
    auto const p = program(s, sparse);
    auto const name = label(s);
    auto const cursor = execute(ex, in, p, false, 0, 1);
    CHECK(cursor.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] cursor status %d: %s", name.c_str(),
          cursor.status, cursor.message.c_str());
    CHECK(cursor.hooks.spatial_join_classified_points == 0 ||
              cursor.hooks.spatial_join_classify_declines >= 1,
          "[%s] reference not the pair cursor", name.c_str());
    if (!cursor.rows.empty()) ++nonempty;
    expect_same(name + " vs PostGIS", reference(s, s.sparse ? sparse_kept : all_kept), cursor);
    for (auto const& v : variants) {
      if (scope == Scope::full && !every_variant && !v.streamed && v.capacity != 0) continue;
      auto const got = execute(ex, in, p, v.streamed, v.capacity, v.decline_first);
      auto const check = name + (v.streamed ? " streamed" : " resident") + " cap " +
                         std::to_string(v.capacity) + " decline " +
                         std::to_string(v.decline_first);
      expect_same(check, cursor, got);
      if (!s.chain && got.hooks.spatial_join_classify_splits == 0) {
        CHECK(got.profile.sums.matches == cursor.rows.size(),
              "[%s] exact matches differ from PostGIS rows", check.c_str());
      }
      // Path reached: at the default page the chain's second join classifies
      // its compacted dropoffs in one slice and expands its pairs to the size
      // that classification counted.
      if (s.chain && !s.radius && v.decline_first == 0 && v.capacity == 0 &&
          !cursor.rows.empty()) {
        ++g_checks;
        CHECK(got.hooks.spatial_join_counted_expansions != 0,
              "[%s] no expansion used its counted size", check.c_str());
      }
      if (!s.radius && v.decline_first == 0) {
        ++g_checks;
        CHECK(got.hooks.spatial_join_classified_points > 0 &&
                  got.hooks.spatial_join_classify_declines == 0,
              "[%s] not classified: %llu Points, %llu declines", check.c_str(),
              static_cast<unsigned long long>(got.hooks.spatial_join_classified_points),
              static_cast<unsigned long long>(got.hooks.spatial_join_classify_declines));
      }
    }
  }
  ++g_checks;
  CHECK(nonempty >= ran / 2, "only %zu of %zu cases produced rows", nonempty, ran);
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(trips);
  cugeo_geometry_cudf_table_release(zones);
}

// `only_kib`: the one envelope to run, else every envelope of `scope`.
// `runs`: the classified run, the pair cursor's, or both.
enum class OverlapRuns { both, classified, cursor };
void overlapping_zones(Context const& context, Scope scope,
                       std::optional<std::uint64_t> only_kib = std::nullopt,
                       OverlapRuns runs = OverlapRuns::both) {
  auto const quick = scope == Scope::quick;
  constexpr std::size_t kZones = 300;
  constexpr std::size_t kPoints = 400;
  auto const data = overlap_data(kZones, kPoints);
  auto* zones = import_zones(context, data);
  auto* trips = import_trips(context, data, 0, kPoints);
  Inputs const in{trips, zones, nullptr};
  Executor ex{context};
  Spec const s{"spatial:within", false, false, false, false, {}, true};
  auto const p = program(s, {});
  constexpr std::int64_t kPairs = static_cast<std::int64_t>(kZones * kPoints);
  auto const envelopes = quick                   ? std::vector<std::uint64_t>{64, 0}
                         : scope == Scope::merge ? std::vector<std::uint64_t>{16, 0}
                                                 : std::vector<std::uint64_t>{16, 64, 256, 0};
  for (auto const kib : envelopes) {
    if (only_kib && kib != *only_kib) continue;
    if (kib != 0) {
      ex.relational_bytes = kib << 10;
    } else {
      ex.relational_bytes.reset();
    }
    auto const envelope = std::to_string(kib) + " KiB";
    if (runs != OverlapRuns::classified && !quick) {
      auto const cursor = execute(ex, in, p, false, 0, 1);
      ++g_checks;
      CHECK(cursor.status == CUGEO_GEOMETRY_CUDF_SUCCESS && cursor.rows.size() == 1 &&
                cursor.rows[0][0] == kPairs,
            "[overlap %s] cursor status %d: %s", envelope.c_str(), cursor.status,
            cursor.message.c_str());
      cursor.profile.check(cursor.status);
    }
    if (runs == OverlapRuns::cursor) continue;
    auto const classified = execute(ex, in, p, false, 0, 0);
    ++g_checks;
    CHECK(classified.status == CUGEO_GEOMETRY_CUDF_SUCCESS && classified.rows.size() == 1 &&
              classified.rows[0][0] == kPairs,
          "[overlap %s] classifier status %d: %s", envelope.c_str(), classified.status,
          classified.message.c_str());
    classified.profile.check(classified.status);
    auto const& h = classified.hooks;
    ++g_checks;
    CHECK(h.spatial_join_classify_declines == 0 && h.spatial_join_classified_points == kPoints,
          "[overlap %s] %llu Points classified, %llu declines", envelope.c_str(),
          static_cast<unsigned long long>(h.spatial_join_classified_points),
          static_cast<unsigned long long>(h.spatial_join_classify_declines));
    if (kib != 0) {
      ++g_checks;
      CHECK(h.spatial_join_classify_splits > 0, "[overlap %s] no slice was split",
            envelope.c_str());
    }
    std::printf("overlap %s: %llu classified, %llu splits, %llu capacity retries\n",
                envelope.c_str(),
                static_cast<unsigned long long>(h.spatial_join_classified_points),
                static_cast<unsigned long long>(h.spatial_join_classify_splits),
                static_cast<unsigned long long>(h.spatial_join_capacity_retries));
  }
  cugeo_geometry_cudf_table_release(trips);
  cugeo_geometry_cudf_table_release(zones);
}

// SPATIAL_JOIN(SPATIAL_JOIN(trip, zones) on the pickup, second zones) on the
// dropoff, projected to (trip id, zone id, zone id); the second zones are
// every zone row, or the rows whose id is in `selected`.
Program index_sharing_program(std::vector<std::int64_t> const& selected) {
  return [selected](StageProgramBuilder& b) {
    auto const trips = b.read(sb::kTrip, sb::kTripRows,
                              sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb}));
    auto const first = within_join(b, trips, all_zones(b));
    auto zones =
        b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
    if (!selected.empty()) zones = id_filter(b, zones, zone::kZoneId, selected);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const g = boundary_of(b, zones);
    auto const second_zones = b.project(zones, {b.field_in(zones, zone::kZoneId), g},
                                        {{kZoneD, "zone_id2", sb::int64(false)},
                                         {kRegionD, "region2", b.occurrence_type(g)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const joined = b.join(first, second_zones,
                               sb::spatial_predicate(b, "spatial:within", dropoff_of(b, first),
                                                     b.field_in(second_zones, kRegionD)),
                               CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(joined,
                       {b.field_in(joined, trip::kId), b.field_in(joined, zone::kZoneId),
                        b.field_in(joined, kZoneD)},
                       {{kOutTripId, "trip_id", sb::int64(false)},
                        {kOutZoneId, "zone1", sb::int64(false)},
                        {kOutZoneD, "zone2", sb::int64(false)}}));
  };
}

// Region index sharing (stage_region_index.hpp, IndexSharing::kShare): two
// joins over every row of one zone geometry share one prepared index; a join
// over a selection of its rows prepares its own. Every Point lies in every
// zone, so the chain's rows are every (trip, zone, selected zone), the same
// with sharing on and off, resident and streamed.
void index_sharing(Context const& context) {
  constexpr std::size_t kZones = 6;
  constexpr std::size_t kPoints = 40;
  auto const data = overlap_data(kZones, kPoints);
  auto* zones = import_zones(context, data);
  auto* trips = import_trips(context, data, 0, kPoints);
  Chunks chunks;
  chunks.input_id = sb::kTrip;
  chunks.total_rows = kPoints;
  append_chunks(chunks, std::vector<std::size_t>{0, kPoints / 2, kPoints},
                [&](std::size_t first, std::size_t last) {
                  return import_trips(context, data, first, last);
                });
  Inputs const in{trips, zones, &chunks};
  Executor ex{context};
  for (auto const& selected : {std::vector<std::int64_t>{}, std::vector<std::int64_t>{2, 3, 5}}) {
    Rows want;
    for (std::size_t t = 1; t <= kPoints; ++t) {
      for (std::size_t z = 1; z <= kZones; ++z) {
        for (std::size_t s = 1; s <= kZones; ++s) {
          if (selected.empty() ||
              std::find(selected.begin(), selected.end(), static_cast<std::int64_t>(s)) !=
                  selected.end()) {
            want.push_back({static_cast<std::int64_t>(t), static_cast<std::int64_t>(z),
                            static_cast<std::int64_t>(s)});
          }
        }
      }
    }
    std::sort(want.begin(), want.end());
    auto const p = index_sharing_program(selected);
    for (auto const streamed : {false, true}) {
      for (auto const sharing_off : {false, true}) {
        auto const label = std::string{selected.empty() ? "every zone" : "selected zones"} +
                           (streamed ? " streamed" : " resident") +
                           (sharing_off ? " sharing off" : " sharing on");
        auto const got = execute(ex, in, p, streamed, 0, 0, sharing_off);
        ++g_checks;
        CHECK(got.status == CUGEO_GEOMETRY_CUDF_SUCCESS && got.rows == want,
              "[%s] status %d (%s), %zu rows, want %zu", label.c_str(), got.status,
              got.message.c_str(), got.rows.size(), want.size());
        std::uint64_t const preparations = selected.empty() && !sharing_off ? 1 : 2;
        CHECK(got.hooks.spatial_join_index_preparations == preparations,
              "[%s] %llu index preparations, want %llu", label.c_str(),
              static_cast<unsigned long long>(got.hooks.spatial_join_index_preparations),
              static_cast<unsigned long long>(preparations));
        got.profile.check(got.status);
      }
    }
  }
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(trips);
  cugeo_geometry_cudf_table_release(zones);
}

// Every (trip, zone, zone) of an overlap chain: each Point lies in every zone.
Rows overlap_chain_rows(std::size_t points, std::size_t zones) {
  Rows rows;
  for (std::size_t t = 1; t <= points; ++t) {
    for (std::size_t z = 1; z <= zones; ++z) {
      for (std::size_t s = 1; s <= zones; ++s) {
        rows.push_back({static_cast<std::int64_t>(t), static_cast<std::int64_t>(z),
                        static_cast<std::int64_t>(s)});
      }
    }
  }
  std::sort(rows.begin(), rows.end());
  return rows;
}

// The two-join chain under a device memory limit (the 1 GiB minimum) whose
// headroom falls after the execution started: before the second trip chunk
// is read, all but kLeave bytes of what the context may still allocate are
// held, as state allocated since the start (an index, another join's page)
// would. Every later run opens beside the zone index and, for the second
// join, the first join's page, so its page bound is at most a quarter of
// what the limit still leaves over 104 bytes per pair (Env::page_bytes,
// stage_join.hpp "Pages"), far below the relational budget fixed at the
// start; and the chain's rows are complete.
void limited_chain() {
  constexpr std::size_t kZones = 8;
  constexpr std::size_t kPoints = 400;
  constexpr std::uint64_t kLeave = 4 * kMiB;
  ContextResources resources;
  resources.device_memory_limit_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES;
  Context context{resources};
  auto const data = overlap_data(kZones, kPoints);
  auto* zones = import_zones(context, data);
  auto* trips = import_trips(context, data, 0, kPoints);
  Chunks chunks;
  chunks.input_id = sb::kTrip;
  chunks.total_rows = kPoints;
  append_chunks(chunks, std::vector<std::size_t>{0, kPoints / 2, kPoints},
                [&](std::size_t first, std::size_t last) {
                  return import_trips(context, data, first, last);
                });
  std::unique_ptr<Occupied> held;
  chunks.loader = [&](std::size_t index, std::uint64_t* first) {
    if (index == 1) held = std::make_unique<Occupied>(context, kLeave);
    auto* table = chunks.tables[index];
    cugeo_geometry_cudf_table_retain(table);
    *first = chunks.firsts[index];
    return table;
  };
  Executor ex{context};
  Inputs const in{trips, zones, &chunks};
  auto const got = execute(ex, in, index_sharing_program({}), true, 0, 0);
  held.reset();
  ++g_checks;
  CHECK(got.status == CUGEO_GEOMETRY_CUDF_SUCCESS && got.rows == overlap_chain_rows(kPoints, kZones),
        "[limited chain] status %d (%s), %zu rows", got.status, got.message.c_str(),
        got.rows.size());
  // The hold leaves kLeave; what the first chunk's runs still held when it
  // was taken is freed since, at most as much again.
  auto const bound = got.hooks.spatial_join_min_page_bound;
  CHECK(bound >= 1 && bound * 4 * 104 <= 2 * kLeave,
        "[limited chain] smallest page bound %llu pairs, want at most %llu",
        static_cast<unsigned long long>(bound),
        static_cast<unsigned long long>(2 * kLeave / 4 / 104));
  got.profile.check(got.status);
  chunks.loader = {};
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(trips);
  cugeo_geometry_cudf_table_release(zones);
}

// A chain whose first join reads the zones as row-range partitions of a
// partitioned input (one partitioned consumer per input: a second join over
// the same input is refused, src/stage_plan/stage_roles.cpp) and whose
// second join reads a resident copy. Each partition upload is a new geometry version:
// its index is prepared on every visit of the partition, pulled or restored
// from the partition cache, and retired when the join moves on, so it is
// never taken for another upload and its registry entry leaves with it;
// the copy's index is prepared once. Rows
// are complete, resident and streamed, with the cache on and off, and once
// the execution ends the context's spatial memory is back at its baseline.
void index_sharing_partitioned(Context const& context) {
  constexpr std::size_t kZones = 6;
  constexpr std::size_t kPoints = 40;
  constexpr char const* kZoneCopy = "zone_copy";
  constexpr char const* kZoneCopyRows = "zone_copy_rows";
  auto const data = overlap_data(kZones, kPoints);
  auto const zone_rows = [&](std::size_t first, std::size_t last) {
    Data part;
    for (std::size_t z = first; z < last; ++z) {
      part.zone_ids.push_back(data.zone_ids[z]);
      part.zone_names.push_back(data.zone_names[z]);
      part.zone_wkb.push_back(data.zone_wkb[z]);
    }
    return import_zones(context, part, 0, sb::kZone, sb::kZoneRows, true);
  };
  auto* empty_zones = zone_rows(0, 0);
  auto* copy = import_zones(context, data, 0, kZoneCopy, kZoneCopyRows);
  auto* trips = import_trips(context, data, 0, kPoints);
  Chunks chunks;
  chunks.input_id = sb::kTrip;
  chunks.total_rows = kPoints;
  append_chunks(chunks, std::vector<std::size_t>{0, kPoints / 2, kPoints},
                [&](std::size_t first, std::size_t last) {
                  return import_trips(context, data, first, last);
                });
  Chunks partitions;
  partitions.input_id = sb::kZone;
  partitions.total_rows = kZones;
  append_chunks(partitions, std::vector<std::size_t>{0, 2, 4, kZones}, zone_rows);
  Program const program = [&](StageProgramBuilder& b) {
    auto const trips_read =
        b.read(sb::kTrip, sb::kTripRows,
               sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb}));
    auto const first = within_join(b, trips_read, all_zones(b));
    auto const zones =
        b.read(kZoneCopy, kZoneCopyRows, sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const g = boundary_of(b, zones);
    auto const second_zones = b.project(zones, {b.field_in(zones, zone::kZoneId), g},
                                        {{kZoneD, "zone_id2", sb::int64(false)},
                                         {kRegionD, "region2", b.occurrence_type(g)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const joined = b.join(first, second_zones,
                               sb::spatial_predicate(b, "spatial:within", dropoff_of(b, first),
                                                     b.field_in(second_zones, kRegionD)),
                               CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(joined,
                       {b.field_in(joined, trip::kId), b.field_in(joined, zone::kZoneId),
                        b.field_in(joined, kZoneD)},
                       {{kOutTripId, "trip_id", sb::int64(false)},
                        {kOutZoneId, "zone1", sb::int64(false)},
                        {kOutZoneD, "zone2", sb::int64(false)}}));
  };
  Executor ex{context};
  auto const want = overlap_chain_rows(kPoints, kZones);
  for (auto const streamed : {false, true}) {
    for (auto const cache_off : {false, true}) {
      auto const label = std::string{streamed ? "streamed" : "resident"} +
                         (cache_off ? " cache off" : " cache on");
      auto const baseline = context.spatial_owned_bytes();
      stage::StageRuntimeTestHooks hooks;
      hooks.region_partition_cache_off = cache_off;
      stage::set_stage_runtime_test_hooks(&hooks);
      StageProgramBuilder b;
      program(b);
      auto const run =
          ex.run(b, {{sb::kZone, empty_zones}, {kZoneCopy, copy}, {sb::kTrip, trips}},
                 streamed ? &chunks : nullptr, &partitions);
      stage::set_stage_runtime_test_hooks(nullptr);
      ++g_checks;
      CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && rows_of(run) == want,
            "[partitioned %s] status %d (%s), %zu rows, want %zu", label.c_str(), run.status,
            run.message.c_str(), rows_of(run).size(), want.size());
      // Every partition visit is a pull, from the producer or restored from
      // the cache (a second scan per streamed chunk replays it): one index
      // each, and one for the copy.
      CHECK(hooks.region_partition_pulls != 0 &&
                (streamed && !cache_off) == (hooks.region_partition_restores != 0) &&
                hooks.spatial_join_index_preparations == hooks.region_partition_pulls + 1,
            "[partitioned %s] %llu pulls, %llu restores, %llu index preparations", label.c_str(),
            static_cast<unsigned long long>(hooks.region_partition_pulls),
            static_cast<unsigned long long>(hooks.region_partition_restores),
            static_cast<unsigned long long>(hooks.spatial_join_index_preparations));
      // The registry of shared indexes holds live ones only: the current
      // partition's and the copy's at most, none once the execution ends.
      CHECK(hooks.region_index_peak <= 2 && hooks.region_indexes_left == 0,
            "[partitioned %s] index registry peak %llu, %llu left", label.c_str(),
            static_cast<unsigned long long>(hooks.region_index_peak),
            static_cast<unsigned long long>(hooks.region_indexes_left));
      CHECK(context.spatial_owned_bytes() == baseline,
            "[partitioned %s] spatial bytes %llu after the run, %llu before", label.c_str(),
            static_cast<unsigned long long>(context.spatial_owned_bytes()),
            static_cast<unsigned long long>(baseline));
    }
  }
  for (auto* chunk : partitions.tables) cugeo_geometry_cudf_table_release(chunk);
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(trips);
  cugeo_geometry_cudf_table_release(copy);
  cugeo_geometry_cudf_table_release(empty_zones);
}

// Real differing operand SRIDs remain demanded unless an ON guard or LIMIT
// excludes them (contracts/expressions.md and contracts/limit.md).
void sdk_row_error_inputs(Context const& context) {
  auto const data = overlap_data(1, 2);
  auto* zones = import_zones(context, data, 4326);
  auto* trips = import_trips(context, data, 0, 2);
  Chunks chunks;
  chunks.input_id = sb::kTrip;
  chunks.total_rows = 2;
  chunks.tables = {import_trips(context, data, 0, 1), import_trips(context, data, 1, 2)};
  chunks.firsts = {0, 1};
  Inputs const inputs{trips, zones, &chunks};
  Executor ex{context};
  enum class Demand { required, rejected, limit_zero };
  for (auto demand : {Demand::required, Demand::rejected, Demand::limit_zero}) {
    Program const query = [=](StageProgramBuilder& b) {
      auto const points = b.read(sb::kTrip, sb::kTripRows,
          {{trip::kId, "id", sb::int64(false)},
           {trip::kDropoffWkb, "dropoff_wkb", sb::geometry(sb::kPointFamily, true)}});
      auto const regions = b.read(sb::kZone, sb::kZoneRows,
          {{zone::kZoneId, "zone_id", sb::int64(false)},
           {zone::kBoundaryWkb, "boundary_wkb", sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, false, true, 4326)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto predicate = sb::spatial_predicate(b, "spatial:within",
          b.field_in(points, trip::kDropoffWkb), b.field_in(regions, zone::kBoundaryWkb));
      if (demand == Demand::rejected) {
        auto const zero = b.literal(sb::int64(false), true, sb::signed_bits(0));
        predicate = sb::and_(b, predicate, sb::compare(b, "core:less_than", "int64",
            {b.field_in(points, trip::kId), zero}));
      }
      auto rows = b.join(points, regions, predicate, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      rows = b.project(rows, {b.field_in(rows, trip::kId), b.field_in(rows, zone::kZoneId)},
          {{kOutTripId, "trip_id", sb::int64(false)}, {kOutZoneD, "zone_id", sb::int64(false)}});
      if (demand == Demand::limit_zero) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        rows = b.limit(rows, 0);
      }
      b.result(rows);
    };
    auto const want = demand == Demand::required
        ? sdk_status_expectations::expected(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
              &cugeo::geometry::cudf::detail::SdkStatusMap::spatial)
        : CUGEO_GEOMETRY_CUDF_SUCCESS;
    for (auto streamed : {false, true}) {
      expect_same("real mixed SRID demand " + std::to_string(static_cast<int>(demand)) +
                      (streamed ? " streamed" : " resident"),
                  Outcome{want, "", {}, {}}, execute(ex, inputs, query, streamed, 1, 0));
    }
  }
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(trips);
  cugeo_geometry_cudf_table_release(zones);
}

// A returned query batch has published rows (contracts/result-streams.md).
// Retrying the whole pair domain after it would duplicate those rows.
void sdk_after_publication(Context const& context, Executor& ex, Inputs const& inputs,
                           Program const& query, Outcome const& expected) {
  using namespace sdk_fast_path_fault;
  sdk_decode_fault::Fault const fault{"late CRS mismatch", CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "synthetic"};
  for (auto sdk_output : {false, true}) {
    stage::StageRuntimeTestHooks hooks;
    hooks.spatial_join_page_capacity = 3;
    cugeo::geometry::cudf::detail::ResultStreamTestHooks batches;
    batches.batch_rows = 1;
    stage::set_stage_runtime_test_hooks(&hooks);
    cugeo::geometry::cudf::detail::set_result_stream_test_hooks(&batches);
    auto remaining = expected.rows;
    auto const run = join_profile::run([&] {
      StageProgramBuilder b;
      query(b);
      auto const prepared = ex.prepare(b, {{sb::kZone, inputs.zones}, {sb::kTrip, inputs.trips}});
      CHECK(prepared->status == CUGEO_GEOMETRY_CUDF_SUCCESS, "late fault compile: %s", prepared->message.c_str());
      cugeo_geometry_cudf_result_stream* stream{};
      auto diag = diagnostic();
      CHECK(cugeo_geometry_cudf_execute_result_stream(context.value, prepared->program, &prepared->desc, 0,
                                        &stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "late fault stream");
      auto const take = [&](cugeo_geometry_cudf_result* batch) {
        auto const rows = rows_of(Run{CUGEO_GEOMETRY_CUDF_SUCCESS, "", to_host(batch)});
        CHECK(!rows.empty(), "late fault requires published rows");
        for (auto const& row : rows) {
          auto const it = std::lower_bound(remaining.begin(), remaining.end(), row);
          CHECK(it != remaining.end() && *it == row, "published row absent from PostGIS bag");
          remaining.erase(it);
        }
        cugeo_geometry_cudf_result_release(batch);
      };
      cugeo_geometry_cudf_result* batch{};
      CHECK(cugeo_geometry_cudf_result_stream_next(stream, &batch, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS && batch != nullptr,
            "late fault first batch: %s", diag.message);
      take(batch);
      Armed injection{Entry::classify, fault, sdk_output};
      cugeo_geometry_cudf_status status{};
      for (;;) {
        batch = nullptr;
        status = cugeo_geometry_cudf_result_stream_next(stream, &batch, &diag);
        if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) break;
        CHECK(batch != nullptr, "stream ended without late classification fault");
        take(batch);
      }
      auto const want = sdk_status_expectations::expected(
          fault.status, &cugeo::geometry::cudf::detail::SdkStatusMap::spatial);
      CHECK(injection.fired && injection.consumed && status == want && batch == nullptr,
            "late fault SDK output=%d: status %d want %d, fired=%d consumed=%d",
            sdk_output, status, want, injection.fired, injection.consumed);
      CHECK(cugeo_geometry_cudf_result_stream_next(stream, &batch, &diag) == want && batch == nullptr,
            "late fault not sticky");
      CHECK(cugeo_geometry_cudf_result_stream_close(stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "late fault close");
      cugeo_geometry_cudf_result_stream_release(stream);
      return Run{status, "", std::nullopt};
    });
    cugeo::geometry::cudf::detail::set_result_stream_test_hooks(nullptr);
    stage::set_stage_runtime_test_hooks(nullptr);
    join_profile::last.check(run.status);
    ++g_checks;
    expect_same("late fault then clean", expected, execute(ex, inputs, query, false, 3, 0));
  }
}

// Capacity failures without SDK output retry to a one-Point slice before
// declining. Valid operands can recover from an intermediate row failure;
// SDK storage alone publishes no query row (contracts/expressions.md).
void sdk_statuses(Context const& context, bool exhaustive) {
  using namespace sdk_fast_path_fault;
  sdk_row_error_inputs(context);
  auto const data = classify_data();
  auto* zones = import_zones(context, data);
  auto* trips = import_trips(context, data, 0, data.trip_ids.size());
  Chunks chunks;
  chunks.input_id = sb::kTrip;
  chunks.total_rows = data.trip_ids.size();
  auto const middle = data.trip_ids.size() / 2;
  chunks.tables = {import_trips(context, data, 0, middle),
                   import_trips(context, data, middle, data.trip_ids.size())};
  chunks.firsts = {0, middle};
  Inputs const inputs{trips, zones, &chunks};
  Spec const spec{"spatial:within", false, false, false, false, {}, false};
  auto const query = program(spec, {});
  std::set<std::int64_t> kept;
  for (auto id : data.trip_ids) kept.insert(*id);
  auto const expected = reference(spec, kept);
  Executor ex{context};
  for (auto streamed : {false, true}) {
    for (auto const& fault : sdk_decode_fault::kFaults) {
      if (!exhaustive && fault.status != CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED &&
          fault.status != CUGEO_GEOMETRY_CUDA_SUCCESS) continue;
      for (auto publish : {false, true}) {
        if (publish && fault.status == CUGEO_GEOMETRY_CUDA_SUCCESS) continue;
        auto const check = std::string{"join SDK "} + fault.name +
                           (streamed ? " streamed" : " resident") +
                           (publish ? " SDK output" : " no SDK output");
        {
          Armed injection{Entry::classify, fault, publish, !publish};
          auto const got = execute(ex, inputs, query, streamed, 3, 0);
          CHECK(injection.fired && injection.consumed,
                "[%s] injection not completed (streamed=%d, publish=%d, fired=%d, consumed=%d)",
                check.c_str(), streamed, publish, injection.fired, injection.consumed);
          // An injected semantic failure leaves the valid fixture operands unchanged.
          auto const row_failure = fault.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH ||
              fault.status == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS || fault.status == CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE ||
              fault.status == CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED ||
              fault.status == CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED;
          auto const decline = !publish && sdk_status_expectations::declines(fault.status);
          if (row_failure || decline) {
            expect_same(check, expected, got);
            if (decline) {
              CHECK(got.hooks.spatial_join_classify_declines != 0,
                    "[%s] no cursor fallback", check.c_str());
              if (fault.status == CUGEO_GEOMETRY_CUDA_CAPACITY)
                CHECK(got.hooks.spatial_join_capacity_retries != 0,
                      "[%s] no page-capacity retry", check.c_str());
            }
          } else {
            auto const want = sdk_status_expectations::expected(
                fault.status, &cugeo::geometry::cudf::detail::SdkStatusMap::spatial);
            CHECK(got.status == want && got.rows.empty(),
                  "[%s] status %d want %d", check.c_str(), got.status, want);
          }
          got.profile.check(got.status);
          ++g_checks;
        }
        expect_same(check + " then clean", expected,
                    execute(ex, inputs, query, streamed, 3, 0));
      }
    }
  }
  sdk_after_publication(context, ex, inputs, query, expected);
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(trips);
  cugeo_geometry_cudf_table_release(zones);
}

// A borrowed classification whose multi-match segments do not describe its
// arrays fails the join before any pair is placed: CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
// (contracts/statuses.md), the borrowed lease released, and the next query
// on the context returns every row. Each zone is three identical copies, so
// every matched Point has several matches and the view has segments.
void malformed_classification(Context const& context) {
  constexpr std::size_t kZones = 3;
  constexpr std::size_t kPoints = 40;
  auto const data = overlap_data(kZones, kPoints);
  auto* zones = import_zones(context, data);
  auto* trips = import_trips(context, data, 0, kPoints);
  Inputs const in{trips, zones, nullptr};
  Executor ex{context};
  Spec const s{"spatial:within", false, false, false, false, {}, true};
  auto const p = program(s, {});
  using malformed_view::Corruption;
  for (auto corruption : {Corruption::extra_match, Corruption::no_segments}) {
    auto const name = corruption == Corruption::extra_match ? "extra match" : "no segments";
    malformed_view::released = false;
    malformed_view::armed = corruption;
    auto const got = execute(ex, in, p, false, 0, 0);
    auto const fired = malformed_view::armed == Corruption::none;
    malformed_view::armed = Corruption::none;
    ++g_checks;
    CHECK(fired, "[malformed %s] no classification borrowed", name);
    CHECK(got.status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE && got.rows.empty() &&
              got.message.find("malformed spatial join classification") != std::string::npos,
          "[malformed %s] status %d: %s", name, got.status, got.message.c_str());
    ++g_checks;
    CHECK(malformed_view::released, "[malformed %s] borrowed lease not released", name);
    auto const clean = execute(ex, in, p, false, 0, 0);
    ++g_checks;
    CHECK(clean.status == CUGEO_GEOMETRY_CUDF_SUCCESS && clean.rows.size() == 1 &&
              clean.rows[0][0] == static_cast<std::int64_t>(kZones * kPoints),
          "[malformed %s] then clean: status %d: %s", name, clean.status, clean.message.c_str());
  }
  cugeo_geometry_cudf_table_release(trips);
  cugeo_geometry_cudf_table_release(zones);
}

}

// Sections: one per predicate of the differential (within, contains,
// intersects, covers, covered_by, dwithin) and overlap, and each as a
// named-only merge-tier form: `<predicate>_merge_<n>`, the merge cases in
// kMergeShares shares; overlap_merge_16k and overlap_merge_16k_cursor, the
// classified and the pair cursor's run at 16 KiB; and overlap_merge_default.
// index_sharing, index_sharing_partitioned and limited_chain run in the
// merge tier as they are. `--quick` first selects the
// sanitizer subset.
constexpr std::size_t kMergeShares = 4;

int main(int argc, char** argv) {
  bool const quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
  auto const scope = quick ? Scope::quick : Scope::full;
  if (quick) {
    argv[1] = argv[0];
    --argc;
    ++argv;
  }
  ::setenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1", 1);
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  for (auto const* predicate : {"within", "contains", "intersects", "covers", "covered_by"}) {
    auto const qualified = std::string{"spatial:"} + predicate;
    sections(predicate, [&] { differential(context, scope, qualified.c_str()); });
    for (std::size_t part = 0; part < kMergeShares; ++part) {
      auto const name = std::string{predicate} + "_merge_" + std::to_string(part);
      sections.named_only(name.c_str(), [&] {
        differential(context, Scope::merge, qualified.c_str(), part, kMergeShares);
      });
    }
  }
  sections("malformed_classification", [&] { malformed_classification(context); });
  sections("sdk_statuses", [&] { sdk_statuses(context, true); });
  sections("sdk_statuses_merge", [&] { sdk_statuses(context, false); });
  sections("dwithin", [&] { differential(context, scope, "dwithin"); });
  sections.named_only("dwithin_merge", [&] { differential(context, Scope::merge, "dwithin"); });
  sections("overlap", [&] { overlapping_zones(context, scope); });
  sections.named_only("overlap_merge_16k", [&] {
    overlapping_zones(context, Scope::merge, 16, OverlapRuns::classified);
  });
  sections.named_only("overlap_merge_16k_cursor",
                      [&] { overlapping_zones(context, Scope::merge, 16, OverlapRuns::cursor); });
  sections.named_only("overlap_merge_default",
                      [&] { overlapping_zones(context, Scope::merge, 0); });
  sections("index_sharing", [&] { index_sharing(context); });
  sections("index_sharing_partitioned", [&] { index_sharing_partitioned(context); });
  sections("limited_chain", [] { limited_chain(); });
  sections.finish();
  std::printf("SPATIAL_JOIN classification vs PostGIS and the pair cursor: %d checks PASS\n",
              g_checks);
  return 0;
}

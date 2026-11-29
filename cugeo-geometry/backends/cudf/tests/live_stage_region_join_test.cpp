// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The SPATIAL_JOIN of two region inputs on the GPU through the public C ABI:
// `zone a [LEFT] JOIN zone_n b ON P(a.boundary, b.boundary)
// [AND a.zone_id < b.zone_id]` for P each of ST_Intersects, ST_Contains,
// ST_Within, ST_Covers, ST_CoveredBy, ST_Touches and ST_DWithin (radii between
// the rows' distances, and NULL), either operand order and either input order,
// over the stage oracle's `zone` rows (Polygons, a holed Polygon, a
// two-part MultiPolygon; overlaps, shared edges and corner touches) and
// `zone_n` (the same rows plus a NULL boundary), against an independent host
// model of rectangle-ring regions.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "prepared_geometry.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "support/join_profile.hpp"

namespace {

constexpr char const* kZoneN = "zone_n";
constexpr char const* kZoneNRows = "zone_n_rows";
constexpr std::uint32_t kOutLeft = 1480;
constexpr std::uint32_t kOutRight = 1481;
constexpr std::int64_t kNull = std::numeric_limits<std::int64_t>::min();

cugeo_geometry_cudf_table* import_zone_n(Context const& context, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<std::optional<std::int64_t>> ids(oracle::kZoneNullId + begin,
                                               oracle::kZoneNullId + end);
  table.fixed<std::int64_t>(zone::kZoneId, "zone_id", sb::int64(false), ids);
  table.text(zone::kName, "name", sb::text(false), slice(oracle::kZoneNullName, begin, end));
  table.geometry(zone::kBoundaryWkb, "boundary_wkb", true,
                 decode_wkb(context, slice(oracle::kZoneNullBoundaryWkb, begin, end),
                            CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(kZoneN, kZoneNRows);
}


// The sample points of rows a and b (every ring axis-aligned): the
// coordinates of both rows' edges cut the plane into open cells, open edges
// and points of one location each; each piece holds one sample, the cells'
// samples being midpoints on both axes.
struct Samples final {
  std::vector<double> xs, ys;
  std::size_t x_coordinates{}, y_coordinates{};  // the first ones are edge coordinates
};

Samples samples(HostZone const& a, HostZone const& b) {
  Samples out;
  for (auto const* zone : {&a, &b}) {
    for (auto const& r : rings(*zone)) {
      out.xs.insert(out.xs.end(), {r.x0, r.x1});
      out.ys.insert(out.ys.end(), {r.y0, r.y1});
    }
  }
  auto const widen = [](std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    auto const n = v.size();
    for (std::size_t i = 1; i < n; ++i) v.push_back((v[i - 1] + v[i]) / 2);
    return n;
  };
  out.x_coordinates = widen(out.xs);
  out.y_coordinates = widen(out.ys);
  return out;
}

// Closed region a covers closed region b.
bool region_covers(HostZone const& a, HostZone const& b) {
  auto const s = samples(a, b);
  for (auto const x : s.xs) {
    for (auto const y : s.ys) {
      if (locate(b, x, y) != Where::kExterior && locate(a, x, y) == Where::kExterior) {
        return false;
      }
    }
  }
  return true;
}

// The interiors of a and b meet: their intersection is open, so it holds a
// whole open cell when it is not empty.
bool interiors_meet(HostZone const& a, HostZone const& b) {
  auto const s = samples(a, b);
  for (auto i = s.x_coordinates; i < s.xs.size(); ++i) {
    for (auto j = s.y_coordinates; j < s.ys.size(); ++j) {
      if (locate(a, s.xs[i], s.ys[j]) == Where::kInterior &&
          locate(b, s.xs[i], s.ys[j]) == Where::kInterior) {
        return true;
      }
    }
  }
  return false;
}

// P(first, second) of the SQL predicate `predicate` over two areal rows:
// Contains equals Covers there; Touches is a shared point and no shared
// interior point.
bool topology_holds(std::string const& predicate, HostZone const& first, HostZone const& second) {
  if (predicate == "spatial:intersects") return regions_intersect(first, second);
  if (predicate == "spatial:touches") {
    return regions_intersect(first, second) && !interiors_meet(first, second);
  }
  if (predicate == "spatial:contains" || predicate == "spatial:covers") {
    return region_covers(first, second);
  }
  return region_covers(second, first);
}

constexpr char const* kPredicates[] = {"spatial:intersects", "spatial:contains",
                                       "spatial:within",     "spatial:covers",
                                       "spatial:covered_by", "spatial:touches"};

// One join predicate: a topology name, or ST_DWithin at `radius` (NULL
// when absent).
struct JoinPredicate final {
  char const* name{};
  bool dwithin{};
  std::optional<double> radius;
  JoinPredicate(char const* topology) : name(topology) {}  // NOLINT: implicit by design
  static JoinPredicate within(std::optional<double> radius) {
    JoinPredicate out{"spatial:dwithin"};
    out.dwithin = true;
    out.radius = radius;
    return out;
  }
  std::string label() const {
    if (!dwithin) return name;
    return std::string{"spatial:dwithin "} + (radius ? std::to_string(*radius) : "NULL");
  }
};

bool holds(JoinPredicate const& p, HostZone const& first, HostZone const& second) {
  if (!p.dwithin) return topology_holds(p.name, first, second);
  return p.radius.has_value() && region_distance(first, second) <= *p.radius;
}

struct HostRegion final {
  std::int64_t id{};
  std::optional<HostZone> zone;  // nullopt: NULL
};

std::vector<HostRegion> host_zones(bool with_null) {
  std::vector<HostRegion> out;
  auto const rows = with_null ? oracle::kZoneNullRows : oracle::kZoneRows;
  for (std::size_t i = 0; i < rows; ++i) {
    auto const* wkb = with_null ? oracle::kZoneNullBoundaryWkb[i] : oracle::kZoneBoundaryWkb[i];
    auto const id = with_null ? oracle::kZoneNullId[i] : oracle::kZoneId[i];
    out.push_back({id, wkb == nullptr ? std::nullopt : std::optional{parse_zone(wkb)}});
  }
  return out;
}

struct Shape final {
  char const* label{};
  bool zone_n_first{};  // SQL operand order: ST_Intersects(b, a)
  bool zone_n_left{};   // input order: zone_n b JOIN zone a
  bool residual{};      // AND a.zone_id < b.zone_id
  bool left{};          // LEFT JOIN, the left input preserved
};

// (left input id, right input id), with kNull for a LEFT join's missing side.
PairBag expected(Shape const& s, JoinPredicate const& predicate) {
  auto const a = host_zones(false);
  auto const b = host_zones(true);
  auto const& lefts = s.zone_n_left ? b : a;
  auto const& rights = s.zone_n_left ? a : b;
  PairBag pairs;
  for (auto const& l : lefts) {
    bool matched = false;
    for (auto const& r : rights) {
      if (!l.zone || !r.zone) continue;
      // The zone a row and the zone_n b row, in SQL operand order.
      auto const& a_zone = s.zone_n_left ? *r.zone : *l.zone;
      auto const& b_zone = s.zone_n_left ? *l.zone : *r.zone;
      if (!(s.zone_n_first ? holds(predicate, b_zone, a_zone) : holds(predicate, a_zone, b_zone))) {
        continue;
      }
      auto const a_id = s.zone_n_left ? r.id : l.id;
      auto const b_id = s.zone_n_left ? l.id : r.id;
      if (s.residual && !(a_id < b_id)) continue;
      pairs.emplace_back(l.id, r.id);
      matched = true;
    }
    if (s.left && !matched) pairs.emplace_back(l.id, kNull);
  }
  std::sort(pairs.begin(), pairs.end());
  return pairs;
}


std::uint64_t constant_intersects(StageProgramBuilder& b, std::uint64_t input,
                                  bool constant_first) {
  auto const rows = boundary_of(b, input);
  auto const point = b.literal_geometry("POINT (3.5 3.5)");
  return sb::spatial_predicate(b, "spatial:intersects", constant_first ? point : rows,
                               constant_first ? rows : point);
}

void build(StageProgramBuilder& b, Shape const& s, JoinPredicate const& predicate,
           bool constant_filter = false, bool constant_first = false) {
  auto const a = b.read(sb::kZone, sb::kZoneRows,
                        sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
  auto const n = b.read(kZoneN, kZoneNRows,
                        {{zone::kZoneId, "zone_id", sb::int64(false)},
                         {zone::kBoundaryWkb, "boundary_wkb", sb::binary(true)}});
  // zone_n's fields again under their own ids (the two Reads would otherwise
  // publish one field id twice).
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const ng = sb::geom_from_wkb(b, b.field_in(n, zone::kBoundaryWkb), sb::kRegionFamilies);
  auto const nb = b.project(n, {b.field_in(n, zone::kZoneId), ng},
                            {{kZoneD, "zone_id2", sb::int64(false)},
                             {kRegionD, "region2", b.occurrence_type(ng)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const ag = boundary_of(b, a);
  auto const bg = b.field_in(nb, kRegionD);
  auto const first = s.zone_n_first ? bg : ag;
  auto const second = s.zone_n_first ? ag : bg;
  std::uint64_t on{};
  if (predicate.dwithin) {
    auto const radius =
        predicate.radius ? b.literal(sb::float64(false), true, sb::float_bits(*predicate.radius))
                         : b.literal(sb::float64(true), false, 0);
    on = sb::dwithin(b, first, second, radius);
  } else {
    on = sb::spatial_predicate(b, predicate.name, first, second);
  }
  if (s.residual) {
    on = sb::and_(b, on, sb::compare(b, "core:less_than", "int64",
                                     {b.field_in(a, zone::kZoneId), b.field_in(nb, kZoneD)}));
  }
  auto const kind = s.left ? CUGEO_GEOMETRY_CUDF_JOIN_LEFT : CUGEO_GEOMETRY_CUDF_JOIN_INNER;
  auto joined = s.zone_n_left ? b.join(nb, a, on, kind) : b.join(a, nb, on, kind);
  if (constant_filter) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    joined = b.filter(joined, constant_intersects(b, joined, constant_first));
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const left_id = s.zone_n_left ? b.field_in(joined, kZoneD) : b.field_in(joined, zone::kZoneId);
  auto const right_id =
      s.zone_n_left ? b.field_in(joined, zone::kZoneId) : b.field_in(joined, kZoneD);
  b.result(b.project(joined, {left_id, right_id},
                     {{kOutLeft, "left_id", sb::int64(false)},
                      {kOutRight, "right_id", sb::int64(s.left)}}));
}

PairBag native_bag(Run const& run) {
  CHECK(run.result.has_value() && run.result->columns.size() == 2, "pair shape");
  PairBag pairs;
  auto const& right = run.result->columns[1];
  for (std::size_t row = 0; row < run.result->rows; ++row) {
    pairs.emplace_back(run.result->columns[0].integer(row),
                       right.valid(row) ? right.integer(row) : kNull);
  }
  std::sort(pairs.begin(), pairs.end());
  return pairs;
}

std::string describe(PairBag const& pairs) {
  std::string text;
  for (auto const& [l, r] : pairs) {
    text += "(" + std::to_string(l) + "," + (r == kNull ? "NULL" : std::to_string(r)) + ")";
  }
  return text;
}

struct Setup final {
  cugeo_geometry_cudf_table* zone{};
  cugeo_geometry_cudf_table* zone_n{};
  Chunks zone_chunks;    // one row per chunk
  Chunks zone_n_chunks;  // two rows per chunk
};

// The predicates run in this many sections, side by side
// (cmake/CugeoGeometryCudfLiveStageTests.cmake).
constexpr std::size_t kCaseParts = 3;

// `part` of kCaseParts: the predicates whose index is `part` modulo
// kCaseParts.
void cases(Executor& ex, Setup& s, std::size_t part) {
  std::vector<Shape> const shapes{
      {"inner"},
      {"inner, operands swapped", true},
      {"inner, zone_n left", false, true},
      {"inner, zone_n left, operands swapped", true, true},
      {"inner, residual", false, false, true},
      {"inner, zone_n left, residual", true, true, true},
      {"left", false, false, false, true},
      {"left, zone_n left", false, true, false, true},
      {"left, residual", true, false, true, true},
  };
  std::vector<JoinPredicate> predicates(std::begin(kPredicates), std::end(kPredicates));
  // ST_DWithin radii: zero, halfway between consecutive distinct distances
  // of the rows (so no distance lies near a radius), beyond all, and NULL.
  std::vector<double> distances;
  for (auto const& a : host_zones(false)) {
    for (auto const& b : host_zones(true)) {
      if (a.zone && b.zone) distances.push_back(region_distance(*a.zone, *b.zone));
    }
  }
  std::sort(distances.begin(), distances.end());
  distances.erase(std::unique(distances.begin(), distances.end()), distances.end());
  CHECK(distances.size() >= 3 && distances.front() == 0, "zone distances");
  predicates.push_back(JoinPredicate::within(0.0));
  for (std::size_t i = 1; i + 1 < distances.size() && i < 4; ++i) {
    predicates.push_back(JoinPredicate::within((distances[i] + distances[i + 1]) / 2));
  }
  predicates.push_back(JoinPredicate::within(distances.back() * 2));
  predicates.push_back(JoinPredicate::within(std::nullopt));
  for (auto p = part; p < predicates.size(); p += kCaseParts) {
  auto const& predicate = predicates[p];
  for (auto const& shape : shapes) {
    auto const want = expected(shape, predicate);
    for (auto* chunks : {static_cast<Chunks*>(nullptr), &s.zone_chunks, &s.zone_n_chunks}) {
      for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
        // Pages are the predicate's business only through the cursor, which
        // ST_Intersects exercises at every capacity.
        if (capacity == 3 && predicate.label() != "spatial:intersects") continue;
        stage::StageRuntimeTestHooks hooks;
        hooks.spatial_join_page_capacity = capacity;
        stage::set_stage_runtime_test_hooks(&hooks);
        StageProgramBuilder b;
        build(b, shape, predicate);
        auto run = join_profile::run([&] {
          return ex.run(b, {{sb::kZone, s.zone}, {kZoneN, s.zone_n}}, chunks);
        });
        stage::set_stage_runtime_test_hooks(nullptr);
        auto const check = predicate.label() + " " + shape.label +
                           (chunks == nullptr ? " resident"
                            : chunks == &s.zone_chunks ? " zone streamed"
                                                       : " zone_n streamed") +
                           " capacity " + std::to_string(capacity);
        CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d: %s", check.c_str(),
              static_cast<int>(run.status), run.message.c_str());
        auto const got = native_bag(run);
        CHECK(got == want, "[%s] pairs %s, want %s", check.c_str(), describe(got).c_str(),
              describe(want).c_str());
        if (!shape.left && !shape.residual && !shape.zone_n_left && !shape.zone_n_first &&
            predicate.label() == "spatial:intersects") {
          auto const& oracle_case = find_case("sj_region_intersects");
          compare_or_status(check, run, oracle_case);
          CHECK(join_profile::last.sums.matches == oracle_case.rows,
                "[%s] exact matches differ from PostGIS rows", check.c_str());
        }
        join_profile::last.check(run.status);
        // The streamed input is the probe side, one run per chunk; resident,
        // the left input probes the right one's index in one run. A NULL
        // radius pairs nothing and runs no cursor.
        auto const runs = predicate.dwithin && !predicate.radius ? std::uint64_t{0}
                          : chunks == nullptr                    ? std::uint64_t{1}
                                                                 : chunks->tables.size();
        CHECK(hooks.spatial_join_region_pair_runs == runs &&
                  hooks.spatial_join_probe_index_preparations == runs &&
                  hooks.spatial_join_index_preparations == 1 &&
                  hooks.spatial_join_cursor_runs == 0,
              "[%s] region-pair runs %llu, probe preparations %llu, index preparations %llu, "
              "point cursor runs %llu (want %llu runs, one index)",
              check.c_str(), static_cast<unsigned long long>(hooks.spatial_join_region_pair_runs),
              static_cast<unsigned long long>(hooks.spatial_join_probe_index_preparations),
              static_cast<unsigned long long>(hooks.spatial_join_index_preparations),
              static_cast<unsigned long long>(hooks.spatial_join_cursor_runs),
              static_cast<unsigned long long>(runs));
        ++g_checks;
      }
    }
  }
  }
}

// contracts/carried-geometry.md, Spatial join profile: constant predicates are
// outside the join's SDK work; a later filter does not change completed work.
void profile_ownership(Executor& ex, Setup& s) {
  Shape const shape{"inner"};
  StageProgramBuilder baseline_program;
  build(baseline_program, shape, "spatial:intersects");
  auto baseline = join_profile::run([&] {
    return ex.run(baseline_program, {{sb::kZone, s.zone}, {kZoneN, s.zone_n}});
  });
  compare_or_status("profile ownership baseline", baseline, find_case("sj_region_intersects"));
  join_profile::last.check(baseline.status);
  auto const join_work = join_profile::last.sums;
  auto const zones = host_zones(false);
  auto const selected = [&](std::int64_t id) {
    auto const row = std::find_if(zones.begin(), zones.end(),
                                  [&](auto const& zone) { return zone.id == id; });
    return row != zones.end() && row->zone &&
           locate(*row->zone, 3.5, 3.5) != Where::kExterior;
  };
  for (bool constant_first : {false, true}) {
    for (bool project : {false, true}) {
      StageProgramBuilder b;
      auto input = b.read(sb::kZone, sb::kZoneRows,
                           sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
      b.begin_stage(project ? CUGEO_GEOMETRY_CUDF_IMPL_PROJECT : CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const hit = constant_intersects(b, input, constant_first);
      if (project) {
        constexpr std::uint32_t kHit = 1482;
        input = b.project(input, {b.field_in(input, zone::kZoneId), hit},
                            {{zone::kZoneId, "zone_id", sb::int64(false)},
                             {kHit, "hit", sb::boolean(true)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        input = b.filter(input, b.field_in(input, kHit));
      } else {
        input = b.filter(input, hit);
      }
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const id = b.field_in(input, zone::kZoneId);
      b.result(b.project(input, {id, id}, {{kOutLeft, "left_id", sb::int64(false)},
                                          {kOutRight, "right_id", sb::int64(false)}}));
      auto run = join_profile::run([&] { return ex.run(b, {{sb::kZone, s.zone}}); }, false);
      PairBag want;
      for (auto const& row : zones)
        if (selected(row.id)) want.emplace_back(row.id, row.id);
      CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && native_bag(run) == want,
            "constant predicate result differs from independent rectangle model");
      join_profile::last.check(run.status, {});
      ++g_checks;
    }
    StageProgramBuilder b;
    build(b, shape, "spatial:intersects", true, constant_first);
    auto run = join_profile::run([&] {
      return ex.run(b, {{sb::kZone, s.zone}, {kZoneN, s.zone_n}});
    }, false);
    auto want = expected(shape, "spatial:intersects");
    std::erase_if(want, [&](auto const& pair) { return !selected(pair.first); });
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && native_bag(run) == want,
          "join plus constant filter differs from independent rectangle model");
    join_profile::last.check(run.status, join_work);
    ++g_checks;
  }
}

// A region-pair cursor advance that reports CUGEO_GEOMETRY_CUDA_CAPACITY (injected) is
// retried at half the capacity: the pair bag is unchanged, every retry is
// counted and no page exceeds the configured capacity. Retries down to one
// pair that still do not fit exhaust the join (CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED) and
// leak no provider bytes; the next execution is unaffected.
void capacity_halving(Executor& ex, Setup& s, Context const& context) {
  constexpr std::uint64_t kCapacity = 8;
  struct Window final {
    std::uint64_t first;
    std::uint64_t count;
  };
  // Before the first page (8 -> 4 -> 2) and at later advances (a later
  // chunk's cursor when streamed, whose capacity is at most its pair bound:
  // one probe row times the resident rows, so two halvings still fit).
  std::vector<Window> const windows{{1, 2}, {2, 1}, {3, 2}, {4, 1}};
  std::vector<Shape> const shapes{{"inner"}, {"left", false, false, false, true}};
  auto const baseline = context.spatial_owned_bytes();
  for (auto const& shape : shapes) {
    auto const want = expected(shape, "spatial:intersects");
    for (auto* chunks : {static_cast<Chunks*>(nullptr), &s.zone_chunks}) {
      auto const execute = [&](Window w, stage::StageRuntimeTestHooks& hooks) {
        hooks.spatial_join_page_capacity = kCapacity;
        hooks.faults.pair_capacity_first = w.first;
        hooks.faults.pair_capacity_count = w.count;
        stage::set_stage_runtime_test_hooks(&hooks);
        StageProgramBuilder b;
        build(b, shape, "spatial:intersects");
        auto run = join_profile::run([&] {
          return ex.run(b, {{sb::kZone, s.zone}, {kZoneN, s.zone_n}}, chunks);
        });
        stage::set_stage_runtime_test_hooks(nullptr);
        return run;
      };
      auto const name = std::string{shape.label} + (chunks == nullptr ? " resident" : " streamed");
      stage::StageRuntimeTestHooks clean_hooks;
      auto const clean = execute({std::numeric_limits<std::uint64_t>::max(), 1}, clean_hooks);
      CHECK(clean.status == CUGEO_GEOMETRY_CUDF_SUCCESS && native_bag(clean) == want, "[%s] clean run",
            name.c_str());
      join_profile::last.check(clean.status);
      auto const advances = clean_hooks.faults.pair_advances;
      std::fprintf(stderr, "[capacity_halving %s] %llu pair advances\n", name.c_str(),
                   static_cast<unsigned long long>(advances));
      for (auto const w : windows) {
        if (w.first > advances) continue;
        auto const check = name + " capacity injected at advances [" + std::to_string(w.first) +
                           ", +" + std::to_string(w.count) + ")";
        stage::StageRuntimeTestHooks hooks;
        auto const run = execute(w, hooks);
        CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d: %s", check.c_str(),
              static_cast<int>(run.status), run.message.c_str());
        auto const got = native_bag(run);
        CHECK(got == want, "[%s] pairs %s, want %s", check.c_str(), describe(got).c_str(),
              describe(want).c_str());
        join_profile::last.check(run.status);
        CHECK(hooks.spatial_join_capacity_retries == w.count, "[%s] %llu retries, want %llu",
              check.c_str(), static_cast<unsigned long long>(hooks.spatial_join_capacity_retries),
              static_cast<unsigned long long>(w.count));
        CHECK(hooks.spatial_join_pairs == clean_hooks.spatial_join_pairs,
              "[%s] %llu pairs, want %llu", check.c_str(),
              static_cast<unsigned long long>(hooks.spatial_join_pairs),
              static_cast<unsigned long long>(clean_hooks.spatial_join_pairs));
        CHECK(hooks.spatial_join_max_page_pairs <= kCapacity, "[%s] %llu pairs in a page",
              check.c_str(), static_cast<unsigned long long>(hooks.spatial_join_max_page_pairs));
        CHECK(context.spatial_owned_bytes() == baseline, "[%s] leaked provider bytes",
              check.c_str());
        ++g_checks;
      }
      // Halved down to one pair, then CAPACITY at one pair: exhausted.
      stage::StageRuntimeTestHooks exhausted_hooks;
      auto const exhausted = execute({1, 64}, exhausted_hooks);
      expect_status(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, exhausted, name + " capacity exhausted at one pair");
      join_profile::last.check(exhausted.status);
      CHECK(context.spatial_owned_bytes() == baseline, "[%s] exhaustion leaked provider bytes",
            name.c_str());
      stage::StageRuntimeTestHooks after_hooks;
      auto const after = execute({0, 0}, after_hooks);
      CHECK(after.status == CUGEO_GEOMETRY_CUDF_SUCCESS && native_bag(after) == want, "[%s] after exhaustion",
            name.c_str());
      g_checks += 2;
    }
  }
}

std::uint64_t used_device_bytes(Context const& context) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_context_get_device_memory(context.value, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "device memory %s", diag.message);
  return info.used_bytes;
}

// The zone rows as a prepared geometry object, and a zone table bound to it.
struct PreparedZone final {
  cugeo_geometry_cudf_prepared_geometry* object{};
  cugeo_geometry_cudf_table* table{};

  explicit PreparedZone(Context const& context) {
    auto decoded = decode_wkb(context, slice(oracle::kZoneBoundaryWkb, 0, oracle::kZoneRows),
                              CUGEO_GEOMETRY_CUDA_ANY);
    auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_prepared_geometry_desc);
    desc.geometry = decoded.geometry;
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_prepared_geometry_create(context.value, &desc, &object, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "prepared geometry create %s", diag.message);
    TableImport import(context, oracle::kZoneRows);
    std::vector<std::optional<std::int64_t>> ids(std::begin(oracle::kZoneId),
                                                 std::end(oracle::kZoneId));
    import.fixed<std::int64_t>(zone::kZoneId, "zone_id", sb::int64(false), ids);
    import.text(zone::kName, "name", sb::text(false),
                slice(oracle::kZoneName, 0, oracle::kZoneRows));
    import.geometry(zone::kBoundaryWkb, "boundary_wkb", false, decoded, 0, info().identity);
    table = import.import(sb::kZone, sb::kZoneRows);
  }
  PreparedZone(PreparedZone const&) = delete;
  PreparedZone& operator=(PreparedZone const&) = delete;
  ~PreparedZone() {
    cugeo_geometry_cudf_table_release(table);
    cugeo_geometry_cudf_prepared_geometry_release(object);
  }

  [[nodiscard]] cugeo_geometry_cudf_prepared_geometry_info info() const {
    auto out = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_prepared_geometry_info);
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_prepared_geometry_get_info(object, &out, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "prepared geometry info %s", diag.message);
    return out;
  }
  // The retained index's own figure (cugeo_geometry_cuda_index_get_info).
  [[nodiscard]] std::uint64_t index_retained_bytes() const {
    auto hit = object->state().lease_index();
    CHECK(hit.index != nullptr, "no retained index");
    auto out = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
    auto diag = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto const status = cugeo_geometry_cuda_index_get_info(hit.index, &out, &diag);
    cugeo_geometry_cuda_index_release(hit.index);
    CHECK(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "index info %s", diag.message);
    return out.retained_device_bytes;
  }
};

}

// While set, cugeo_geometry_cuda_index_get_info fails with CUGEO_GEOMETRY_CUDA_DEVICE_ERROR and writes no
// output.
bool g_index_info_fails = false;

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_index_get_info(cugeo_geometry_cuda_index* index, cugeo_geometry_cuda_index_info* output,
                                             cugeo_geometry_cuda_diagnostic* diagnostic) {
  if (g_index_info_fails) {
    if (diagnostic != nullptr) {
      diagnostic->status = CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
      std::snprintf(diagnostic->message, sizeof(diagnostic->message), "injected index info failure");
    }
    return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  }
  using Function = decltype(&cugeo_geometry_cuda_index_get_info);
  static auto const forward =
      cugeo::geometry::cuda::test_support::next_symbol<Function>("cugeo_geometry_cuda_index_get_info");
  return forward(index, output, diagnostic);
}

namespace {

// CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE set to `strategy`, or unset for null.
class ForcedStrategy final {
 public:
  explicit ForcedStrategy(char const* strategy) {
    CHECK(strategy == nullptr ? unsetenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE") == 0
                              : setenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE", strategy, 1) == 0,
          "set strategy");
  }
  ForcedStrategy(ForcedStrategy const&) = delete;
  ForcedStrategy& operator=(ForcedStrategy const&) = delete;
  ~ForcedStrategy() { unsetenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE"); }
};

// `zone_n b JOIN zone a ON ST_Intersects(a.boundary, b.boundary)` with the
// zone rows a prepared geometry object, which the resident side's index is
// retained for. A packed STR cursor stores its overlay on that index; the
// object's footprint and eviction count it from then on, and a later cursor
// reuses it.
Shape const kPreparedShape{"inner, zone_n left", false, true};

// Runs kPreparedShape under `predicate` and `strategy` and checks its pairs;
// its hooks.
stage::StageRuntimeTestHooks prepared_run(Executor& ex, Setup& s, PreparedZone const& zone,
                                          JoinPredicate const& predicate, char const* strategy) {
  ForcedStrategy const forced{strategy};
  stage::StageRuntimeTestHooks hooks;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  build(b, kPreparedShape, predicate);
  auto run = ex.run(b, {{sb::kZone, zone.table}, {kZoneN, s.zone_n}});
  stage::set_stage_runtime_test_hooks(nullptr);
  auto const check = predicate.label() + ", prepared zone, " +
                     (strategy == nullptr ? "unforced" : strategy);
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d: %s", check.c_str(),
        static_cast<int>(run.status), run.message.c_str());
  auto const got = native_bag(run);
  auto const want = expected(kPreparedShape, predicate);
  CHECK(got == want, "[%s] pairs %s, want %s", check.c_str(), describe(got).c_str(),
        describe(want).c_str());
  return hooks;
}

void prepared_overlay(Executor& ex, Setup& s, Context const& context) {
  PreparedZone zone{context};
  auto const execute = [&](char const* strategy) {
    return prepared_run(ex, s, zone, "spatial:intersects", strategy);
  };
  auto const footprint = [&](char const* when) {
    auto const info = zone.info();
    auto const retained = zone.index_retained_bytes();
    CHECK(info.index_retained == 1 && info.index_device_bytes == retained,
          "[%s] object index bytes %llu, retained index %llu", when,
          static_cast<unsigned long long>(info.index_device_bytes),
          static_cast<unsigned long long>(retained));
    ++g_checks;
    return retained;
  };
  execute("binary_bvh");
  auto const bvh = footprint("binary BVH retains the index");
  auto const before = used_device_bytes(context);
  execute("packed_str");
  auto const overlaid = footprint("packed STR stores its overlay");
  CHECK(overlaid > bvh, "overlay adds no bytes: %llu after, %llu before",
        static_cast<unsigned long long>(overlaid), static_cast<unsigned long long>(bvh));
  CHECK(used_device_bytes(context) == before + (overlaid - bvh),
        "context bytes %llu, want %llu + the overlay's %llu",
        static_cast<unsigned long long>(used_device_bytes(context)),
        static_cast<unsigned long long>(before),
        static_cast<unsigned long long>(overlaid - bvh));
  auto const held = used_device_bytes(context);
  auto const again = execute("packed_str");
  CHECK(again.region_pair_cursors.strategies[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR] == 1,
        "the second cursor ran no packed STR");
  CHECK(footprint("packed STR reuses the overlay") == overlaid && used_device_bytes(context) == held,
        "a second overlay: context bytes %llu, want %llu",
        static_cast<unsigned long long>(used_device_bytes(context)),
        static_cast<unsigned long long>(held));
  std::uint64_t evicted{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_prepared_geometry_evict_index(zone.object, &evicted, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "evict %s", diag.message);
  CHECK(evicted == overlaid && used_device_bytes(context) == held - overlaid,
        "evicted %llu (want %llu), context bytes %llu (want %llu)",
        static_cast<unsigned long long>(evicted), static_cast<unsigned long long>(overlaid),
        static_cast<unsigned long long>(used_device_bytes(context)),
        static_cast<unsigned long long>(held - overlaid));
  CHECK(zone.info().index_device_bytes == 0, "evicted object still counts index bytes");
  g_checks += 3;
}

// api.h, cugeo_geometry_cudf_prepared_geometry_info and cugeo_geometry_cudf_prepared_geometry_evict_index:
// when the SDK cannot report the retained index's footprint, both return its
// status's class (CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE for CUGEO_GEOMETRY_CUDA_DEVICE_ERROR); get_info
// leaves *output's payload cleared, and eviction releases nothing, keeps the
// index retained and leaves *evicted_bytes 0.
void footprint_failure(Executor& ex, Setup& s, Context const& context) {
  PreparedZone zone{context};
  prepared_run(ex, s, zone, "spatial:intersects", "binary_bvh");
  auto const before = zone.info();
  CHECK(before.index_retained == 1 && before.index_device_bytes > 0, "no retained index");
  constexpr std::uint64_t kStale = 0xfeedfacecafebeefULL;
  auto out = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_prepared_geometry_info);
  out.row_count = out.file_count = out.geometry_device_bytes = kStale;
  out.index_device_bytes = out.index_preparations = kStale;
  out.index_hits = out.index_evictions = kStale;
  out.index_retained = out.index_leases = 7;
  std::uint64_t evicted = kStale;
  auto diag = diagnostic();
  g_index_info_fails = true;
  auto const info_status = cugeo_geometry_cudf_prepared_geometry_get_info(zone.object, &out, &diag);
  auto const evict_status = cugeo_geometry_cudf_prepared_geometry_evict_index(zone.object, &evicted, &diag);
  g_index_info_fails = false;
  CHECK(info_status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "info under a failed footprint: status %d",
        static_cast<int>(info_status));
  for (auto const value : {out.row_count, out.file_count, out.geometry_device_bytes,
                           out.index_device_bytes, out.index_preparations, out.index_hits,
                           out.index_evictions}) {
    CHECK(value == 0, "info left %llu on failure", static_cast<unsigned long long>(value));
  }
  CHECK(out.index_retained == 0 && out.index_leases == 0 && out.identity.hi == 0 &&
            out.identity.lo == 0 && out.struct_size == sizeof(out),
        "info left its fields or lost its header on failure");
  CHECK(evict_status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE && evicted == 0,
        "evict under a failed footprint: status %d, evicted %llu", static_cast<int>(evict_status),
        static_cast<unsigned long long>(evicted));
  auto const after = zone.info();
  CHECK(after.index_retained == 1 && after.index_evictions == before.index_evictions &&
            after.index_device_bytes == before.index_device_bytes,
        "a failed eviction released the index: retained %u, evictions %llu (want %llu)",
        after.index_retained, static_cast<unsigned long long>(after.index_evictions),
        static_cast<unsigned long long>(before.index_evictions));
  CHECK(cugeo_geometry_cudf_prepared_geometry_evict_index(zone.object, &evicted, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS &&
            evicted == before.index_device_bytes,
        "evict after the failure: %s, evicted %llu (want %llu)", diag.message,
        static_cast<unsigned long long>(evicted),
        static_cast<unsigned long long>(before.index_device_bytes));
  g_checks += 5;
}

// The telemetry of a region-pair cursor the test opens itself, as the join
// opens its own: zone_n's rows, indexed one key per row, against the
// object's retained index.
cugeo_geometry_cuda_region_pair_cursor_telemetry sdk_cursor(Context const& context, PreparedZone const& zone,
                                              JoinPredicate const& predicate) {
  auto decoded = decode_wkb(
      context, slice(oracle::kZoneNullBoundaryWkb, 0, oracle::kZoneNullRows), CUGEO_GEOMETRY_CUDA_ANY);
  auto group_keys = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();
  group_keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
  group_keys.rows = oracle::kZoneNullRows;
  cugeo_geometry_cuda_index* probe{};
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  auto diag = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  CHECK(cugeo_geometry_cuda_index_prepare(context.spatial, decoded.geometry, &group_keys, &probe, &stats,
                            &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
        "oracle probe index %s", diag.message);
  auto probe_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
  CHECK(cugeo_geometry_cuda_index_get_info(probe, &probe_info, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS, "probe info");
  auto hit = zone.object->state().lease_index();
  CHECK(hit.index != nullptr, "no retained index");
  auto resident_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
  CHECK(cugeo_geometry_cuda_index_get_info(hit.index, &resident_info, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS, "resident info");
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_region_pair_request>();
  request.operation = predicate.dwithin ? CUGEO_GEOMETRY_CUDA_DWITHIN : CUGEO_GEOMETRY_CUDA_INTERSECTS;
  if (predicate.dwithin) {
    request.radius = *predicate.radius;
    request.flags = CUGEO_GEOMETRY_CUDA_REGION_PAIR_RIGHT_FIRST;
  }
  request.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
  request.left_count = probe_info.rows;
  request.expected_left_identity = probe_info.region_identity;
  request.expected_right_identity = resident_info.region_identity;
  cugeo_geometry_cuda_region_pair_cursor* cursor{};
  CHECK(cugeo_geometry_cuda_region_pair_cursor_create(context.spatial, probe, hit.index, &request, &cursor,
                                        &stats, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
        "oracle cursor %s", diag.message);
  auto out = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
  CHECK(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &out, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
        "oracle cursor telemetry %s", diag.message);
  (void)cugeo_geometry_cuda_region_pair_cursor_cancel(cursor, &diag);
  cugeo_geometry_cuda_region_pair_cursor_release(cursor);
  cugeo_geometry_cuda_index_release(hit.index);
  cugeo_geometry_cuda_index_release(probe);
  cugeo_geometry_cuda_geometry_release(decoded.geometry);
  return out;
}

// The execution's region-pair cursor counters (Env::RegionPairCursors, the
// query profile's region_pair_cursor_* fields;
// contracts/carried-geometry.md, Region-pair cursors) against the SDK's telemetry
// of the same cursor: ST_Intersects and ST_DWithin, unforced and under each
// forced strategy; and, unforced, ST_DWithin at FLT_MAX, whose radius the
// SDK declines packed STR for (NONFINITE).
void cursor_counters(Executor& ex, Setup& s, Context const& context) {
  PreparedZone zone{context};
  std::vector<std::uint32_t> seen_strategies, seen_declines;
  auto const record = [&](JoinPredicate const& predicate, char const* strategy) {
    auto const hooks = prepared_run(ex, s, zone, predicate, strategy);
    ForcedStrategy const forced{strategy};
    auto const want = sdk_cursor(context, zone, predicate);
    auto const& got = hooks.region_pair_cursors;
    auto const check = predicate.label() + " " + (strategy == nullptr ? "unforced" : strategy);
    std::uint64_t strategies_total{}, declines_total{};
    for (auto const count : got.strategies) strategies_total += count;
    for (auto const count : got.declines) declines_total += count;
    CHECK(got.opened == 1 && hooks.spatial_join_region_pair_runs == 1 &&
              strategies_total == 1 && declines_total == 1 &&
              got.strategies[want.candidate_strategy] == 1 &&
              got.declines[want.candidate_decline] == 1,
          "[%s] %llu cursors, strategy %u and decline %u not counted",
          check.c_str(), static_cast<unsigned long long>(got.opened),
          want.candidate_strategy, want.candidate_decline);
    seen_strategies.push_back(want.candidate_strategy);
    seen_declines.push_back(want.candidate_decline);
    ++g_checks;
  };
  for (auto const& predicate :
       std::vector<JoinPredicate>{"spatial:intersects", JoinPredicate::within(0.0)}) {
    for (auto const* strategy : {static_cast<char const*>(nullptr), "binary_bvh", "packed_str"}) {
      record(predicate, strategy);
    }
  }
  record(JoinPredicate::within(FLT_MAX), nullptr);
  auto const distinct = [](std::vector<std::uint32_t> values) {
    std::sort(values.begin(), values.end());
    return std::unique(values.begin(), values.end()) - values.begin();
  };
  CHECK(distinct(seen_strategies) >= 2 && distinct(seen_declines) >= 2,
        "the cases reached one strategy or one decline only");
  ++g_checks;
}

Chunks chunked(Context const& context, char const* input, std::size_t rows, std::size_t step,
               cugeo_geometry_cudf_table* (*import)(Context const&, std::size_t, std::size_t)) {
  Chunks chunks;
  chunks.input_id = input;
  chunks.total_rows = rows;
  std::vector<std::size_t> bounds;
  for (std::size_t first = 0; first < rows; first += step) bounds.push_back(first);
  bounds.push_back(rows);
  append_chunks(chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import(context, first, last);
  });
  return chunks;
}

cugeo_geometry_cudf_table* import_zone_range(Context const& context, std::size_t begin, std::size_t end) {
  return import_zone_rows(context, begin, end);
}

// The zone rows with rows 0, 2 and 4 each the one member of a
// GEOMETRYCOLLECTION, imported as one sidecar the decode keeps in WKB
// storage (CUGEO_GEOMETRY_CUDA_WKB): a collection of one region intersects what its member
// intersects, so the host model's ST_Intersects pairs hold unchanged.
cugeo_geometry_cudf_table* import_wrapped_zone(Context const& context, std::size_t begin, std::size_t end) {
  std::vector<std::string> hex;
  for (auto z = begin; z < end; ++z) {
    hex.push_back((z % 2 == 0 ? std::string{"010700000001000000"} : std::string{}) +
                  oracle::kZoneBoundaryWkb[z]);
  }
  std::vector<char const*> rows;
  for (auto const& row : hex) rows.push_back(row.c_str());
  TableImport table(context, end - begin);
  std::vector<std::optional<std::int64_t>> ids(oracle::kZoneId + begin, oracle::kZoneId + end);
  table.fixed<std::int64_t>(zone::kZoneId, "zone_id", sb::int64(false), ids);
  table.text(zone::kName, "name", sb::text(false), slice(oracle::kZoneName, begin, end));
  table.geometry(zone::kBoundaryWkb, "boundary_wkb", false, decode_wkb(context, rows, CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(sb::kZone, sb::kZoneRows);
}

// contracts/expressions.md, ST_MakeValid semantics: a resident input's
// imported WKB geometry is derived once per execution and flags value, and
// every streamed chunk read against it shares the result. A resident
// imported WKB zone joined by ST_Intersects to zone_n, resident and streamed
// two rows per chunk (three chunks), answers the host model's pairs and
// derives its operand once; with the WKB zone streamed one row per chunk,
// the pairs hold.
void imported_wkb(Executor& ex, Setup& s, Context const& context) {
  auto* const wrapped = import_wrapped_zone(context, 0, oracle::kZoneRows);
  auto wrapped_chunks = chunked(context, sb::kZone, oracle::kZoneRows, 1, import_wrapped_zone);
  CHECK(s.zone_n_chunks.tables.size() == 3, "zone_n streams in three chunks");
  Shape const shape{"inner"};
  auto const want = expected(shape, "spatial:intersects");
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &s.zone_n_chunks, &wrapped_chunks}) {
    auto const check = std::string{"imported WKB zone, "} +
                       (chunks == nullptr           ? "resident"
                        : chunks == &wrapped_chunks ? "zone streamed"
                                                    : "zone_n streamed");
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    build(b, shape, "spatial:intersects");
    auto const run = ex.run(b, {{sb::kZone, wrapped}, {kZoneN, s.zone_n}}, chunks);
    stage::set_stage_runtime_test_hooks(nullptr);
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d: %s", check.c_str(),
          static_cast<int>(run.status), run.message.c_str());
    auto const got = native_bag(run);
    CHECK(got == want, "[%s] pairs %s, want %s", check.c_str(), describe(got).c_str(),
          describe(want).c_str());
    CHECK(chunks == &wrapped_chunks ? hooks.topology_operand_derives != 0
                                    : hooks.topology_operand_derives == 1,
          "[%s] %llu operand derivations", check.c_str(),
          static_cast<unsigned long long>(hooks.topology_operand_derives));
    ++g_checks;
  }
  for (auto* chunk : wrapped_chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(wrapped);
}

}

int main(int argc, char** argv) {
  ::setenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1", 1);
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Setup setup;
  setup.zone = import_zone(context);
  setup.zone_n = import_zone_n(context, 0, oracle::kZoneNullRows);
  setup.zone_chunks = chunked(context, sb::kZone, oracle::kZoneRows, 1, import_zone_range);
  setup.zone_n_chunks = chunked(context, kZoneN, oracle::kZoneNullRows, 2, import_zone_n);
  {
    Executor executor{context};
    for (std::size_t part = 0; part < kCaseParts; ++part) {
      auto const name = "cases_" + std::to_string(part);
      sections(name.c_str(), [&] { cases(executor, setup, part); });
    }
    sections("profile_ownership", [&] { profile_ownership(executor, setup); });
    sections("capacity_halving", [&] { capacity_halving(executor, setup, context); });
    sections("prepared_overlay", [&] { prepared_overlay(executor, setup, context); });
    sections("footprint_failure", [&] { footprint_failure(executor, setup, context); });
    sections("cursor_counters", [&] { cursor_counters(executor, setup, context); });
    sections("imported_wkb", [&] { imported_wkb(executor, setup, context); });
  }
  sections.finish();
  for (auto* chunk : setup.zone_chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  for (auto* chunk : setup.zone_n_chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(setup.zone_n);
  cugeo_geometry_cudf_table_release(setup.zone);
  std::printf("region x region SPATIAL_JOIN (host rectangle model): %d checks PASS\n", g_checks);
  return 0;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The KNN_JOIN group bound's target index on the GPU: one preparation per
// stage over a resident target, and a new one when the target frame or its
// geometry changes (backends/cudf/contracts/knn-join.md, "Group bound",
// "Target index").
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "live_stage_knn_support.hpp"
#include "program_execution_schema.hpp"
#include "stage_plan/stage_aggregate.hpp"
#include "stage_plan/stage_knn_group_bound.hpp"
#include "stage_plan/stage_knn_join.hpp"
#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>
#include <cudf/column/column_factories.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <variant>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using Spec = sb::KnnTopKSpec;

constexpr char const* kAddresses = "addresses";
constexpr char const* kAddressRows = "addresses_rows";
constexpr char const* kHospitals = "hospitals";
constexpr char const* kHospitalRows = "hospitals_rows";
constexpr std::uint32_t kAddressId = 70;
constexpr std::uint32_t kAddressWkb = 71;
constexpr std::uint32_t kHospitalId = 72;
constexpr std::uint32_t kHospitalWkb = 73;


struct XY final {
  double x{};
  double y{};
};
using Ring = std::vector<XY>;  // closed: last == first
using Shape = std::vector<Ring>;  // one exterior ring per part, no holes

struct Places final {
  std::vector<std::int64_t> ids;
  std::vector<XY> addresses;
  std::vector<std::int64_t> hospital_ids;
  std::vector<Shape> hospitals;
};

std::string hex(std::vector<std::uint8_t> const& bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out;
  for (auto const byte : bytes) {
    out.push_back(kDigits[byte >> 4u]);
    out.push_back(kDigits[byte & 15u]);
  }
  return out;
}

template <class T>
void put(std::vector<std::uint8_t>& out, T value) {
  std::uint8_t bytes[sizeof(T)];
  std::memcpy(bytes, &value, sizeof(T));
  out.insert(out.end(), bytes, bytes + sizeof(T));
}

std::string point_wkb(XY p) {
  std::vector<std::uint8_t> out{1};
  put<std::uint32_t>(out, 1);
  put(out, p.x);
  put(out, p.y);
  return hex(out);
}

void polygon_body(std::vector<std::uint8_t>& out, Ring const& ring) {
  put<std::uint32_t>(out, 1);
  put<std::uint32_t>(out, static_cast<std::uint32_t>(ring.size()));
  for (auto const& p : ring) {
    put(out, p.x);
    put(out, p.y);
  }
}

std::string shape_wkb(Shape const& shape) {
  std::vector<std::uint8_t> out{1};
  if (shape.size() == 1) {
    put<std::uint32_t>(out, 3);
    polygon_body(out, shape.front());
  } else {
    put<std::uint32_t>(out, 6);
    put<std::uint32_t>(out, static_cast<std::uint32_t>(shape.size()));
    for (auto const& ring : shape) {
      out.push_back(1);
      put<std::uint32_t>(out, 3);
      polygon_body(out, ring);
    }
  }
  return hex(out);
}

// A star-shaped ring around `c`: every vertex at its own angle, at most `r` away.
Ring star(std::mt19937_64& rng, XY c, double r) {
  std::uniform_int_distribution<int> vertices(5, 18);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  auto const n = vertices(rng);
  std::vector<double> angles;
  for (int i = 0; i < n; ++i) angles.push_back(unit(rng) * 2.0 * M_PI);
  std::sort(angles.begin(), angles.end());
  Ring ring;
  for (auto const a : angles) {
    auto const rr = r * (0.4 + 0.6 * unit(rng));
    ring.push_back({c.x + rr * std::cos(a), c.y + rr * std::sin(a)});
  }
  ring.push_back(ring.front());
  return ring;
}

// Addresses clustered around a few towns; hospitals near the towns, a sixth
// of them two-part MultiPolygons. Every 37th address sits on a hospital's
// center, inside it (distance 0). `shift` moves every hospital.
Places places(std::uint64_t seed, std::size_t address_rows, std::size_t hospital_rows,
              XY shift = {}) {
  std::mt19937_64 rng{seed};
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<XY> towns;
  std::vector<double> spread;
  for (int t = 0; t < 6; ++t) {
    towns.push_back({-80.0 + 9.0 * unit(rng), 35.0 + 6.0 * unit(rng)});
    spread.push_back(0.05 + 0.6 * unit(rng));
  }
  Places out;
  std::vector<XY> centers;
  for (std::size_t h = 0; h < hospital_rows; ++h) {
    auto const t = static_cast<std::size_t>(unit(rng) * static_cast<double>(towns.size()));
    XY const c{towns[t].x + normal(rng) * spread[t] * 1.5 + shift.x,
               towns[t].y + normal(rng) * spread[t] * 1.5 + shift.y};
    auto const r = 0.005 + 0.05 * unit(rng);
    Shape shape{star(rng, c, r)};
    if (h % 6 == 5) shape.push_back(star(rng, {c.x + 3.0 * r, c.y - r}, r));
    centers.push_back(c);
    out.hospital_ids.push_back(static_cast<std::int64_t>(500 + h));
    out.hospitals.push_back(std::move(shape));
  }
  for (std::size_t a = 0; a < address_rows; ++a) {
    // Ids are not row order, so the key order is no positional property.
    out.ids.push_back(static_cast<std::int64_t>((a * 7919) % 100003) + 10);
    if (a % 37 == 0) {
      out.addresses.push_back(centers[a % centers.size()]);
      continue;
    }
    auto const t = static_cast<std::size_t>(unit(rng) * static_cast<double>(towns.size()));
    out.addresses.push_back({towns[t].x + normal(rng) * spread[t],
                             towns[t].y + normal(rng) * spread[t] * 0.8});
  }
  return out;
}


double segment_distance(XY p, XY a, XY b) {
  auto const dx = b.x - a.x;
  auto const dy = b.y - a.y;
  auto const length = dx * dx + dy * dy;
  auto t = length == 0.0 ? 0.0 : ((p.x - a.x) * dx + (p.y - a.y) * dy) / length;
  t = std::clamp(t, 0.0, 1.0);
  return std::hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

bool inside(XY p, Ring const& ring) {
  bool in = false;
  for (std::size_t i = 0, j = ring.size() - 2; i + 1 < ring.size(); j = i++) {
    auto const& a = ring[i];
    auto const& b = ring[j];
    if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) {
      in = !in;
    }
  }
  return in;
}

double distance(XY p, Shape const& shape) {
  auto best = std::numeric_limits<double>::infinity();
  for (auto const& ring : shape) {
    if (inside(p, ring)) return 0.0;
    for (std::size_t i = 0; i + 1 < ring.size(); ++i) {
      best = std::min(best, segment_distance(p, ring[i], ring[i + 1]));
    }
  }
  return best;
}

struct Ranked final {
  std::int64_t id{};
  double average{};
};

// The k nearest distances of address `a`, summed nearest first (the
// ORDERED fold's pair order), over k.
double nearest_average(XY a, std::vector<Shape> const& hospitals, std::uint64_t k) {
  std::vector<double> d;
  for (auto const& shape : hospitals) d.push_back(distance(a, shape));
  std::sort(d.begin(), d.end());
  auto const n = std::min<std::size_t>(k, d.size());
  double sum{};
  for (std::size_t i = 0; i < n; ++i) sum += d[i];
  return sum / static_cast<double>(n);
}

// AVG order, then id ascending, under the limit. The averages at the limit
// must differ by more than the comparison tolerance, so the oracle's rows
// are the only correct ones.
std::vector<Ranked> top(std::vector<Ranked> rows, std::uint64_t limit, bool descending) {
  std::sort(rows.begin(), rows.end(), [&](Ranked const& a, Ranked const& b) {
    if (a.average != b.average) return descending ? a.average > b.average : a.average < b.average;
    return a.id < b.id;
  });
  CHECK(rows.size() > limit, "the brute force has rows past the limit");
  auto const at = rows[limit - 1].average;
  auto const next = rows[limit].average;
  CHECK(std::fabs(at - next) > 1e-9 * std::max(1.0, std::fabs(at)),
        "the generated places tie at the limit (%.17g, %.17g)", at, next);
  rows.resize(limit);
  return rows;
}

// The k nearest AVG of addresses [begin, end) against `hospitals`.
void rank(std::vector<Ranked>& out, Places const& p, std::size_t begin, std::size_t end,
          std::vector<Shape> const& hospitals, std::uint64_t k) {
  for (auto a = begin; a < end; ++a) {
    out.push_back({p.ids[a], nearest_average(p.addresses[a], hospitals, k)});
  }
}

// `got` (key, AVG columns) equals `want` row for row: keys exactly, AVGs
// within the D7 Float64 tolerance (the brute force's point-segment distance
// is not the SDK's operation order).
void expect_rows(std::string const& check, std::vector<std::int64_t> const& keys,
                 std::vector<double> const& averages, std::vector<Ranked> const& want) {
  ++g_checks;
  CHECK(keys.size() == want.size() && averages.size() == want.size(),
        "[%s] %zu rows, brute force %zu", check.c_str(), keys.size(), want.size());
  for (std::size_t r = 0; r < want.size(); ++r) {
    CHECK(keys[r] == want[r].id &&
              std::fabs(averages[r] - want[r].average) <=
                  1e-12 * std::max(1.0, std::fabs(want[r].average)),
          "[%s] row %zu: (%lld, %.17g), brute force (%lld, %.17g)", check.c_str(), r,
          static_cast<long long>(keys[r]), averages[r], static_cast<long long>(want[r].id),
          want[r].average);
  }
}


Spec address_spec(std::uint64_t k, std::uint64_t limit, bool descending) {
  Spec spec;
  spec.k = k;
  spec.limit = limit;
  spec.query_field = kAddressWkb;
  spec.target_field = kHospitalWkb;
  spec.keys = {kAddressId};
  spec.average_descending = descending;
  return spec;
}

void address_program(StageProgramBuilder& b, Spec const& spec) {
  auto const query = b.read(kAddresses, kAddressRows,
                            {{kAddressId, "address_id", sb::int64(false)},
                             {kAddressWkb, "address_wkb", sb::binary(false)}});
  auto const target = b.read(kHospitals, kHospitalRows,
                             {{kHospitalId, "hospital_id", sb::int64(false)},
                              {kHospitalWkb, "hospital_wkb", sb::binary(false)}});
  b.result(sb::knn_top_k_program(b, query, target, spec));
}

std::vector<std::string> address_hex(Places const& p, std::size_t begin, std::size_t end) {
  std::vector<std::string> out;
  for (auto a = begin; a < end; ++a) out.push_back(point_wkb(p.addresses[a]));
  return out;
}

std::vector<std::string> hospital_hex(std::vector<Shape> const& hospitals) {
  std::vector<std::string> out;
  for (auto const& shape : hospitals) out.push_back(shape_wkb(shape));
  return out;
}

std::vector<char const*> pointers(std::vector<std::string> const& rows) {
  std::vector<char const*> out;
  for (auto const& row : rows) out.push_back(row.c_str());
  return out;
}

cugeo_geometry_cudf_table* import_addresses(Context const& context, Places const& p, std::size_t begin,
                              std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<std::optional<std::int64_t>> ids(p.ids.begin() + static_cast<std::ptrdiff_t>(begin),
                                               p.ids.begin() + static_cast<std::ptrdiff_t>(end));
  table.fixed<std::int64_t>(kAddressId, "address_id", sb::int64(false), ids);
  auto const rows = address_hex(p, begin, end);
  table.geometry(kAddressWkb, "address_wkb", false,
                 decode_wkb(context, pointers(rows), CUGEO_GEOMETRY_CUDA_POINT));
  return table.import(kAddresses, kAddressRows);
}

cugeo_geometry_cudf_table* import_hospitals(Context const& context, Places const& p) {
  TableImport table(context, p.hospitals.size());
  std::vector<std::optional<std::int64_t>> ids(p.hospital_ids.begin(), p.hospital_ids.end());
  table.fixed<std::int64_t>(kHospitalId, "hospital_id", sb::int64(false), ids);
  auto const rows = hospital_hex(p.hospitals);
  table.geometry(kHospitalWkb, "hospital_wkb", false,
                 decode_wkb(context, pointers(rows), CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(kHospitals, kHospitalRows);
}

std::vector<std::int64_t> int64_column(HostColumn const& column, std::uint64_t rows) {
  std::vector<std::int64_t> out;
  for (std::size_t r = 0; r < rows; ++r) out.push_back(column.fixed<std::int64_t>(r));
  return out;
}

std::vector<double> double_column(HostColumn const& column, std::uint64_t rows) {
  std::vector<double> out;
  for (std::size_t r = 0; r < rows; ++r) out.push_back(column.fixed<double>(r));
  return out;
}

// Every frame of a stage with fast frames ran on the fast path, and the
// stage prepared its target index once (contracts/knn-join.md,
// "Group bound", "Target index").
void expect_one_preparation(std::string const& check,
                            stage::StageRuntimeTestHooks const& hooks,
                            std::uint64_t fast_frames) {
  ++g_checks;
  CHECK(hooks.fused_fast_frames >= fast_frames && hooks.fused_generic_frames == 0 &&
            hooks.knn_top_k_index_preparations == 1,
        "[%s] %llu fast and %llu generic frames, %llu target index preparations", check.c_str(),
        static_cast<unsigned long long>(hooks.fused_fast_frames),
        static_cast<unsigned long long>(hooks.fused_generic_frames),
        static_cast<unsigned long long>(hooks.knn_top_k_index_preparations));
}


// Q12 (trip pickups against zone_g) streamed over the four trip chunks, one
// of them empty: the oracle's rows, three fast frames over one target index.
void q12_streamed(Executor& ex, KnnTables& t) {
  struct Case final {
    char const* oracle;
    std::uint64_t k;
    std::uint64_t limit;
    bool descending;
  };
  for (auto const& c : {Case{"knn_top_k_g_k5_l7_desc", 5, 7, true},
                        Case{"knn_top_k_g_k40_l7_asc", 40, 7, false}}) {
    Spec spec;
    spec.k = c.k;
    spec.limit = c.limit;
    spec.query_field = trip::kPickupWkb;
    spec.target_field = kTargetWkb;
    spec.keys = {trip::kId};
    spec.average_descending = c.descending;
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    auto fields = sb::trip_fields({trip::kId});
    fields.push_back(sb::trip_field(trip::kPickupWkb));
    auto const query = b.read(sb::kTrip, sb::kTripRows, fields);
    auto const target = targets(b, kGeneral);
    b.result(sb::knn_top_k_program(b, query, target, spec));
    auto const run = ex.run(b, {{sb::kTrip, t.base.trip}, {kGeneral, t.general}},
                            &t.base.chunks);
    stage::set_stage_runtime_test_hooks(nullptr);
    auto const check = std::string{c.oracle} + " streamed";
    compare_knn(check, run, find_case(c.oracle));
    expect_one_preparation(check, hooks, 3);
  }
}

// Addresses streamed in rewindable chunks [0,150) [150,150) [150,400)
// [400,600), and resident, against 40 hospitals.
void addresses_streamed(Executor& ex, Context const& context) {
  auto const p = places(991, 600, 40);
  auto* const hospitals = import_hospitals(context, p);
  auto* const addresses = import_addresses(context, p, 0, p.ids.size());
  Chunks chunks;
  chunks.input_id = kAddresses;
  chunks.total_rows = p.ids.size();
  chunks.rewindable = true;
  std::vector<std::size_t> const bounds{0, 150, 150, 400, 600};
  append_chunks(chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_addresses(context, p, first, last);
  });
  struct Case final {
    std::uint64_t k;
    std::uint64_t limit;
    bool descending;
  };
  for (auto const& c : {Case{3, 10, true}, Case{4, 12, false}}) {
    std::vector<Ranked> all;
    rank(all, p, 0, p.ids.size(), p.hospitals, c.k);
    auto const want = top(all, c.limit, c.descending);
    for (auto const streamed : {false, true}) {
      auto const check = std::string{"addresses k"} + std::to_string(c.k) +
                         (c.descending ? " desc" : " asc") +
                         (streamed ? " streamed" : " resident");
      stage::StageRuntimeTestHooks hooks;
      stage::set_stage_runtime_test_hooks(&hooks);
      StageProgramBuilder b;
      address_program(b, address_spec(c.k, c.limit, c.descending));
      auto const run = ex.run(b, {{kAddresses, addresses}, {kHospitals, hospitals}},
                              streamed ? &chunks : nullptr);
      stage::set_stage_runtime_test_hooks(nullptr);
      CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result.has_value(), "[%s] status %d: %s",
            check.c_str(), run.status, run.message.c_str());
      auto const& host = *run.result;
      CHECK(host.columns.size() == 2, "[%s] %zu columns", check.c_str(), host.columns.size());
      expect_rows(check, int64_column(host.columns[0], host.rows),
                  double_column(host.columns[1], host.rows), want);
      expect_one_preparation(check, hooks, streamed ? 3 : 1);
    }
  }
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(addresses);
  cugeo_geometry_cudf_table_release(hospitals);
}

cugeo_geometry_cudf_prepared_geometry_info prepared_info(cugeo_geometry_cudf_prepared_geometry* object) {
  auto out = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_prepared_geometry_info);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_prepared_geometry_get_info(object, &out, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "prepared geometry info %s", diag.message);
  return out;
}

// The hospitals as a prepared geometry object and a table bound to it,
// addresses resident and streamed: the brute force's rows; the
// branch-and-bound prepares its own index on each execution
// (contracts/knn-join.md, "Group bound", "Target index": never a prepared
// geometry object's retained one), and the held groups' pairs are the
// exact search's, so no DEFAULT join searches the object and its index is
// never prepared.
void prepared_target(Executor& ex, Context const& context) {
  auto const p = places(993, 600, 40);
  auto const rows = hospital_hex(p.hospitals);
  auto decoded = decode_wkb(context, pointers(rows), CUGEO_GEOMETRY_CUDA_ANY);
  auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_prepared_geometry_desc);
  desc.geometry = decoded.geometry;
  cugeo_geometry_cudf_prepared_geometry* object{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_prepared_geometry_create(context.value, &desc, &object, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "prepared geometry create %s", diag.message);
  TableImport import(context, p.hospitals.size());
  std::vector<std::optional<std::int64_t>> ids(p.hospital_ids.begin(), p.hospital_ids.end());
  import.fixed<std::int64_t>(kHospitalId, "hospital_id", sb::int64(false), ids);
  import.geometry(kHospitalWkb, "hospital_wkb", false, decoded, 0,
                  prepared_info(object).identity);
  auto* const hospitals = import.import(kHospitals, kHospitalRows);
  auto* const addresses = import_addresses(context, p, 0, p.ids.size());
  Chunks chunks;
  chunks.input_id = kAddresses;
  chunks.total_rows = p.ids.size();
  chunks.rewindable = true;
  std::vector<std::size_t> const bounds{0, 200, 400, 600};
  append_chunks(chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_addresses(context, p, first, last);
  });
  constexpr std::uint64_t k = 3;
  constexpr std::uint64_t limit = 10;
  std::vector<Ranked> all;
  rank(all, p, 0, p.ids.size(), p.hospitals, k);
  auto const want = top(all, limit, true);
  for (auto const streamed : {false, true}) {
    auto const check =
        std::string{"prepared hospitals"} + (streamed ? " streamed" : " resident");
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    address_program(b, address_spec(k, limit, true));
    auto const run = ex.run(b, {{kAddresses, addresses}, {kHospitals, hospitals}},
                            streamed ? &chunks : nullptr);
    stage::set_stage_runtime_test_hooks(nullptr);
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result.has_value(), "[%s] status %d: %s",
          check.c_str(), run.status, run.message.c_str());
    auto const& host = *run.result;
    CHECK(host.columns.size() == 2, "[%s] %zu columns", check.c_str(), host.columns.size());
    expect_rows(check, int64_column(host.columns[0], host.rows),
                double_column(host.columns[1], host.rows), want);
    expect_one_preparation(check, hooks, streamed ? 3 : 1);
    auto const info = prepared_info(object);
    ++g_checks;
    CHECK(info.index_preparations == 0 && info.index_retained == 0 && info.index_hits == 0,
          "[%s] prepared object index: %llu preparations, %llu hits, retained %u, %llu bytes",
          check.c_str(), static_cast<unsigned long long>(info.index_preparations),
          static_cast<unsigned long long>(info.index_hits), info.index_retained,
          static_cast<unsigned long long>(info.index_device_bytes));
  }
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(addresses);
  cugeo_geometry_cudf_table_release(hospitals);
  cugeo_geometry_cudf_prepared_geometry_release(object);
}

// The nearest cursor's page calls answered in place of the SDK while armed
// (cugeo_geometry_cuda_point_region_nearest_cursor_next below), during one fast-path
// attempt only (StageRuntimeTestHooks::knn_top_k_attempts): CUGEO_GEOMETRY_CUDA_CAPACITY,
// unpublished, on every page call down to a one-row page, which ends the
// arming; or CUGEO_GEOMETRY_CUDA_UNSUPPORTED, unpublished, on the first page call. The
// generic composition the decline runs is answered by the SDK.
namespace page_fault {

struct State final {
  stage::StageRuntimeTestHooks const* hooks{};
  std::uint64_t attempt{};
  cugeo_geometry_cuda_status status{CUGEO_GEOMETRY_CUDA_SUCCESS};
  bool spent{};
  std::uint64_t answers{};
};

State state;

bool refuses(std::uint64_t capacity) {
  if (state.hooks == nullptr || state.spent || state.status == CUGEO_GEOMETRY_CUDA_SUCCESS ||
      state.hooks->knn_top_k_attempts != state.attempt) {
    return false;
  }
  ++state.answers;
  if (state.status != CUGEO_GEOMETRY_CUDA_CAPACITY || capacity <= 1) state.spent = true;
  return true;
}

}

// The index references live (cugeo_geometry_cuda_index_prepare and _prepare_selected
// outputs and cugeo_geometry_cuda_index_retain, less cugeo_geometry_cuda_index_release, interposed below)
// while armed, and how many were live at the first preparation after the
// stage counted a decline: the generic composition's.
namespace index_lives {

struct State final {
  stage::StageRuntimeTestHooks const* hooks{};
  std::int64_t live{};
  std::optional<std::int64_t> at_generic;
};

State state;

void prepared(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_index* const* output) {
  if (state.hooks == nullptr || status != CUGEO_GEOMETRY_CUDA_SUCCESS || output == nullptr ||
      *output == nullptr) {
    return;
  }
  if (state.hooks->knn_top_k_declines != 0 && !state.at_generic.has_value()) {
    state.at_generic = state.live;
  }
  ++state.live;
}

}

// Addresses streamed in chunks [0,200) [200,400) [400,600) against 40
// hospitals, the second frame declined while the first frame's index is held
// (contracts/knn-join.md, "Group bound", "Target index"): by the kernel
// for a resource limit (CUGEO_GEOMETRY_CUDA_CAPACITY at a one-row page) or a missing
// capability (CUGEO_GEOMETRY_CUDA_UNSUPPORTED), or before the kernel prepares or reuses the
// index (StageRuntimeTestHooks::knn_top_k_decline_first). Each releases the
// index before the generic composition prepares its own (no index reference
// is live at that preparation), and the third frame prepares it again. Each
// returns the brute force's rows.
void declines(Executor& ex, Context const& context) {
  auto const p = places(994, 600, 40);
  auto* const hospitals = import_hospitals(context, p);
  auto* const addresses = import_addresses(context, p, 0, p.ids.size());
  Chunks chunks;
  chunks.input_id = kAddresses;
  chunks.total_rows = p.ids.size();
  chunks.rewindable = true;
  std::vector<std::size_t> const bounds{0, 200, 400, 600};
  append_chunks(chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_addresses(context, p, first, last);
  });
  constexpr std::uint64_t k = 3;
  constexpr std::uint64_t limit = 10;
  std::vector<Ranked> all;
  rank(all, p, 0, p.ids.size(), p.hospitals, k);
  auto const want = top(all, limit, true);
  struct Case final {
    char const* name;
    // CUGEO_GEOMETRY_CUDA_SUCCESS: the decline comes before the kernel.
    cugeo_geometry_cuda_status status;
  };
  for (auto const& c : {Case{"for a resource limit", CUGEO_GEOMETRY_CUDA_CAPACITY},
                        Case{"for a missing capability", CUGEO_GEOMETRY_CUDA_UNSUPPORTED},
                        Case{"before the kernel", CUGEO_GEOMETRY_CUDA_SUCCESS}}) {
    auto const check = std::string{"decline "} + c.name;
    auto const injected = c.status == CUGEO_GEOMETRY_CUDA_SUCCESS;
    stage::StageRuntimeTestHooks hooks;
    // Counts every fast-path attempt; declines the second one when injected.
    hooks.knn_top_k_decline_first =
        injected ? 2 : std::numeric_limits<std::uint64_t>::max() / 2;
    hooks.knn_top_k_decline_count = 1;
    page_fault::state = {&hooks, 2, c.status};
    index_lives::state = {&hooks, 0, std::nullopt};
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    address_program(b, address_spec(k, limit, true));
    auto const run = ex.run(b, {{kAddresses, addresses}, {kHospitals, hospitals}}, &chunks);
    stage::set_stage_runtime_test_hooks(nullptr);
    auto const answers = page_fault::state.answers;
    page_fault::state = {};
    auto const lives = index_lives::state;
    index_lives::state = {};
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result.has_value(), "[%s] status %d: %s",
          check.c_str(), run.status, run.message.c_str());
    auto const& host = *run.result;
    CHECK(host.columns.size() == 2, "[%s] %zu columns", check.c_str(), host.columns.size());
    expect_rows(check, int64_column(host.columns[0], host.rows),
                double_column(host.columns[1], host.rows), want);
    ++g_checks;
    CHECK((answers != 0) != injected && hooks.knn_top_k_declines == 1 &&
              hooks.fused_generic_frames == 1 && hooks.fused_fast_frames >= 2 &&
              hooks.knn_top_k_index_preparations == 2,
          "[%s] %llu injected answers, %llu declines, %llu generic and %llu fast frames, "
          "%llu target index preparations (want 2)",
          check.c_str(), static_cast<unsigned long long>(answers),
          static_cast<unsigned long long>(hooks.knn_top_k_declines),
          static_cast<unsigned long long>(hooks.fused_generic_frames),
          static_cast<unsigned long long>(hooks.fused_fast_frames),
          static_cast<unsigned long long>(hooks.knn_top_k_index_preparations));
    ++g_checks;
    CHECK(lives.at_generic == std::int64_t{0} && lives.live == 0,
          "[%s] %lld index references live as the generic composition prepared its index "
          "(want 0, %s), %lld after the execution",
          check.c_str(), static_cast<long long>(lives.at_generic.value_or(-1)),
          lives.at_generic.has_value() ? "observed" : "never observed",
          static_cast<long long>(lives.live));
  }
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(addresses);
  cugeo_geometry_cudf_table_release(hospitals);
}


struct OwnedGeometry final {
  explicit OwnedGeometry(Decoded value) : decoded(value) {}
  OwnedGeometry(OwnedGeometry const&) = delete;
  OwnedGeometry& operator=(OwnedGeometry const&) = delete;
  ~OwnedGeometry() { cugeo_geometry_cuda_geometry_release(decoded.geometry); }
  Decoded decoded;
};

std::shared_ptr<::cudf::column> int64_device(std::vector<std::int64_t> const& values,
                                           ::cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr) {
  auto column = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64},
                                          static_cast<::cudf::size_type>(values.size()),
                                          ::cudf::mask_state::UNALLOCATED, stream, mr);
  CHECK(cudaMemcpyAsync(column->mutable_view().head<std::int64_t>(), values.data(),
                        values.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                        stream.get()) == cudaSuccess,
        "upload int64 column");
  CHECK(cudaStreamSynchronize(stream.get()) == cudaSuccess, "int64 column upload");
  return std::shared_ptr<::cudf::column>(column.release());
}

// A frame of rows [first, first + rows) of a READ of (INT64 id, geometry).
stage::Frame read_frame(stage::Env& env, std::shared_ptr<::cudf::column> ids,
                        Decoded const& geometry, std::uint64_t first, bool streamed) {
  stage::Frame frame;
  frame.rows = ids->size();
  frame.row_ids = stage::dense_row_ids(env, first, frame.rows);
  frame.dense_first = first;
  frame.streamed = streamed;
  stage::Column id;
  id.kind = stage::Column::Kind::kValue;
  id.view = ids->view();
  id.owned = std::move(ids);
  frame.columns.push_back(std::move(id));
  stage::Column shape;
  shape.kind = stage::Column::Kind::kGeometry;
  shape.geometry.handle = geometry.geometry;
  shape.geometry.base_first_row = first;
  shape.geometry.rows = geometry.info.rows;
  shape.geometry.kind = geometry.info.kind;
  shape.geometry.family_mask = geometry.info.family_mask;
  shape.geometry.streamed = streamed;
  frame.columns.push_back(std::move(shape));
  return frame;
}

// Five streamed chunks of 120 addresses: the first against target frame T
// over hospitals A; the second against T after its geometry was decoded
// again from A's bytes (a new geometry identity in the same frame); the
// third, fourth and fifth against another frame U over hospitals B (A
// moved), with a spill of the stage's state (StageRuntime::spill_at_least)
// between the third and the fourth. Each chunk's TopK reads the target it
// was given, so the delivered groups are the TopK of those per-chunk AVGs,
// each with its k pairs; four preparations (T, T again, U, U after the
// spill). The spill and finish() each release the held index: the
// provider's owned bytes drop by at least the spill's amount at finish, and
// the spill reports bytes that left, never more.
void target_change(Context const& context) {
  auto const p = places(992, 600, 30);
  auto const moved = places(992, 0, 30, {0.37, -0.21});
  constexpr std::uint64_t k = 3;
  constexpr std::uint64_t limit = 15;
  constexpr std::size_t chunk_rows = 120;
  std::vector<Ranked> all;
  rank(all, p, 0, 2 * chunk_rows, p.hospitals, k);
  rank(all, p, 2 * chunk_rows, 600, moved.hospitals, k);
  auto const want = top(all, limit, true);

  StageProgramBuilder b;
  address_program(b, address_spec(k, limit, true));
  auto const& descriptor = b.finish();
  stage::StagePlan const plan{descriptor};
  cugeo::geometry::cudf::detail::ProgramExecutionSchema const schema{std::pmr::new_delete_resource(),
                                                            descriptor};
  std::size_t knn_stage = plan.stages().size();
  for (std::size_t s = 0; s < plan.stages().size(); ++s) {
    if (plan.strategy(s).strategy == stage::Strategy::kKnnGroupBound) knn_stage = s;
  }
  CHECK(knn_stage < plan.stages().size(), "a KNN_JOIN group bound stage");

  CurrentContext current(context.cuda());
  cudaStream_t raw{};
  CHECK(cudaStreamCreate(&raw) == cudaSuccess, "stream");
  ::cuda::stream_ref const stream{raw};
  // Counts the stage's device bytes, so a reclamation's freed bytes are
  // measured, not taken from its report.
  rmm::mr::statistics_resource_adaptor stats{rmm::mr::cuda_memory_resource{}};
  rmm::device_async_resource_ref const mr{stats};
  auto const baseline = context.spatial_owned_bytes();
  auto const hospitals_a = hospital_hex(p.hospitals);
  auto const hospitals_b = hospital_hex(moved.hospitals);
  {
    OwnedGeometry a{decode_wkb(context, pointers(hospitals_a), CUGEO_GEOMETRY_CUDA_ANY)};
    OwnedGeometry a_again{decode_wkb(context, pointers(hospitals_a), CUGEO_GEOMETRY_CUDA_ANY)};
    OwnedGeometry bg{decode_wkb(context, pointers(hospitals_b), CUGEO_GEOMETRY_CUDA_ANY)};
    CHECK(a.decoded.info.identity.hi != a_again.decoded.info.identity.hi ||
              a.decoded.info.identity.lo != a_again.decoded.info.identity.lo,
          "a second decode has its own identity");
    std::vector<std::unique_ptr<OwnedGeometry>> chunk_points;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
    stage::Env env{plan, schema, stream, mr, {},
                   cugeo::geometry::cudf::detail::RetainedLeases{
                       cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}};
#pragma GCC diagnostic pop
    env.spatial = context.spatial;
    env.cuda_context = context.cuda();
    env.device_ordinal = context.info.device_ordinal;
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    stage::KnnGroupBound knn{
        plan, knn_stage,
        std::get<stage::KnnGroupBoundFacts>(stage::knn_group_bound_facts(plan, knn_stage))};
    auto join = std::make_unique<stage::KnnJoinState>(plan, knn_stage, nullptr);
    // The AGGREGATE the held groups' rows fold into.
    stage::AggregateState groups{plan, plan.stages()[knn.aggregate_stage()].first_relation};
    // The query ids of the pairs paged to the sink (the join relation's
    // field 0).
    std::vector<std::int64_t> delivered;
    auto const sink = [&](stage::Frame const& page) {
      std::shared_ptr<::cudf::column> keep;
      auto const ids = stage::as_column(env, page.columns[0], page.rows, keep);
      std::vector<std::int64_t> host(static_cast<std::size_t>(page.rows));
      CHECK(host.empty() || cudaMemcpy(host.data(), ids.data<std::int64_t>(),
                                       host.size() * sizeof(std::int64_t),
                                       cudaMemcpyDeviceToHost) == cudaSuccess,
            "copy delivered query ids");
      delivered.insert(delivered.end(), host.begin(), host.end());
      return true;
    };
    auto const target_ids = [&](Places const& from) {
      return int64_device(from.hospital_ids, stream, mr);
    };
    auto t = read_frame(env, target_ids(p), a.decoded, 0, false);
    auto const u = read_frame(env, target_ids(moved), bg.decoded, 0, false);
    std::vector<stage::Frame const*> const order{&t, &t, &u, &u, &u};
    std::vector<std::uint64_t> preparations;
    std::uint64_t reported{};
    std::uint64_t spilled{};
    std::uint64_t pieces_freed{};
    for (std::size_t c = 0; c < order.size(); ++c) {
      auto const first = c * chunk_rows;
      auto const rows = address_hex(p, first, first + chunk_rows);
      chunk_points.push_back(
          std::make_unique<OwnedGeometry>(decode_wkb(context, pointers(rows), CUGEO_GEOMETRY_CUDA_POINT)));
      std::vector<std::int64_t> ids(
          p.ids.begin() + static_cast<std::ptrdiff_t>(first),
          p.ids.begin() + static_cast<std::ptrdiff_t>(first + chunk_rows));
      auto const query =
          read_frame(env, int64_device(ids, stream, mr), chunk_points.back()->decoded, first, true);
      if (c == 1) t = read_frame(env, target_ids(p), a_again.decoded, 0, false);
      if (c == 3) {
        CHECK(cudaStreamSynchronize(raw) == cudaSuccess, "retire the third frame");
        auto const held = context.spatial_owned_bytes();
        auto const device = stats.get_bytes_counter().value;
        reported = knn.spill_at_least(env, std::numeric_limits<std::uint64_t>::max());
        CHECK(cudaStreamSynchronize(raw) == cudaSuccess, "retire the reclamation");
        spilled = held - context.spatial_owned_bytes();
        pieces_freed = static_cast<std::uint64_t>(device - stats.get_bytes_counter().value);
      }
      knn.run(env, query, *order[c], true, *join, sink, groups);
      preparations.push_back(hooks.knn_top_k_index_preparations);
    }
    CHECK(cudaStreamSynchronize(raw) == cudaSuccess, "retire the last frame");
    auto const held = context.spatial_owned_bytes();
    knn.finish(env, u, *join, sink, groups);
    join.reset();
    CHECK(cudaStreamSynchronize(raw) == cudaSuccess, "retire the stage");
    auto const finished = held - context.spatial_owned_bytes();
    stage::set_stage_runtime_test_hooks(nullptr);
    ++g_checks;
    CHECK(hooks.fused_fast_frames == 5 && hooks.fused_generic_frames == 0,
          "[target change] %llu fast, %llu generic frames",
          static_cast<unsigned long long>(hooks.fused_fast_frames),
          static_cast<unsigned long long>(hooks.fused_generic_frames));
    CHECK((preparations == std::vector<std::uint64_t>{1, 2, 3, 4, 4}),
          "[target change] preparations after each chunk %llu %llu %llu %llu %llu",
          static_cast<unsigned long long>(preparations[0]),
          static_cast<unsigned long long>(preparations[1]),
          static_cast<unsigned long long>(preparations[2]),
          static_cast<unsigned long long>(preparations[3]),
          static_cast<unsigned long long>(preparations[4]));
    // contracts/knn-join.md, "Group bound", "Target index": the spill
    // and finish() release the held index, and the spill counts its bytes
    // (stage_reclaimable.hpp: spill_at_least returns the device bytes that
    // left; the index's own figure, which allocation rounding can exceed).
    // finish() folds the held groups' rows (the exact search's pairs) into
    // the AGGREGATE and pages one empty page through the DEFAULT join, whose
    // own index is released with the join state before the measurement.
    // The reclamation also spills the held pieces (their pair rows, lineage
    // included), whose device bytes the counting resource sees leave.
    ++g_checks;
    CHECK(spilled != 0 && pieces_freed != 0 && reported != 0 &&
              reported <= spilled + pieces_freed && finished >= spilled,
          "[target change] spill released %llu provider and %llu stage bytes and reported "
          "%llu; finish released %llu",
          static_cast<unsigned long long>(spilled), static_cast<unsigned long long>(pieces_freed),
          static_cast<unsigned long long>(reported), static_cast<unsigned long long>(finished));
    // The held groups are the TopK's, each folded once from its own pairs;
    // no pair went through DEFAULT.
    auto const folded = groups.finish(env);
    std::shared_ptr<::cudf::column> keep;
    auto const keys = stage::as_column(env, folded.columns[0], folded.rows, keep);
    std::vector<std::int64_t> got(static_cast<std::size_t>(folded.rows));
    CHECK(got.empty() || cudaMemcpy(got.data(), keys.data<std::int64_t>(),
                                    got.size() * sizeof(std::int64_t),
                                    cudaMemcpyDeviceToHost) == cudaSuccess,
          "copy folded group keys");
    std::vector<std::int64_t> wanted;
    for (auto const& row : want) wanted.push_back(row.id);
    std::sort(wanted.begin(), wanted.end());
    std::sort(got.begin(), got.end());
    ++g_checks;
    CHECK(got == wanted && delivered.empty(),
          "[target change] %zu groups folded, want %zu; %zu pairs paged", got.size(),
          wanted.size(), delivered.size());
  }
  ++g_checks;
  CHECK(context.spatial_owned_bytes() == baseline,
        "[target change] %llu provider bytes kept after the stage, baseline %llu",
        static_cast<unsigned long long>(context.spatial_owned_bytes()),
        static_cast<unsigned long long>(baseline));
  CHECK(cudaStreamDestroy(raw) == cudaSuccess, "stream destroy");
}

}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_index_prepare(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* regions,
                                           const cugeo_geometry_cuda_group_keys* keys, cugeo_geometry_cuda_index** output,
                                           cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
  using Function = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, const cugeo_geometry_cuda_group_keys*,
                                    cugeo_geometry_cuda_index**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
  static auto const forward =
      cugeo::geometry::cuda::test_support::next_symbol<Function>("cugeo_geometry_cuda_index_prepare");
  auto const status = forward(context, regions, keys, output, stats, diagnostic);
  index_lives::prepared(status, output);
  return status;
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_index_prepare_selected(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* regions, cugeo_geometry_cuda_result* selection,
    const cugeo_geometry_cuda_group_keys* keys, cugeo_geometry_cuda_index** output, cugeo_geometry_cuda_selected_index_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
  using Function = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_result*,
                                    const cugeo_geometry_cuda_group_keys*, cugeo_geometry_cuda_index**,
                                    cugeo_geometry_cuda_selected_index_telemetry*, cugeo_geometry_cuda_stats*,
                                    cugeo_geometry_cuda_diagnostic*);
  static auto const forward =
      cugeo::geometry::cuda::test_support::next_symbol<Function>("cugeo_geometry_cuda_index_prepare_selected");
  auto const status =
      forward(context, regions, selection, keys, output, telemetry, stats, diagnostic);
  index_lives::prepared(status, output);
  return status;
}

extern "C" void cugeo_geometry_cuda_index_retain(cugeo_geometry_cuda_index* index) {
  using Function = void (*)(cugeo_geometry_cuda_index*);
  static auto const forward =
      cugeo::geometry::cuda::test_support::next_symbol<Function>("cugeo_geometry_cuda_index_retain");
  forward(index);
  if (index_lives::state.hooks != nullptr && index != nullptr) ++index_lives::state.live;
}

extern "C" void cugeo_geometry_cuda_index_release(cugeo_geometry_cuda_index* index) {
  using Function = void (*)(cugeo_geometry_cuda_index*);
  static auto const forward =
      cugeo::geometry::cuda::test_support::next_symbol<Function>("cugeo_geometry_cuda_index_release");
  forward(index);
  if (index_lives::state.hooks != nullptr && index != nullptr) --index_lives::state.live;
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_nearest_cursor_next(
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor, uint64_t capacity, cugeo_geometry_cuda_result** output,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
  if (page_fault::refuses(capacity)) {
    *output = nullptr;
    if (diagnostic != nullptr) {
      diagnostic->status = page_fault::state.status;
      std::snprintf(diagnostic->message, sizeof(diagnostic->message), "injected page answer");
    }
    return page_fault::state.status;
  }
  using Function = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_point_region_nearest_cursor*, uint64_t, cugeo_geometry_cuda_result**,
                                    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
  static auto const forward = cugeo::geometry::cuda::test_support::next_symbol<Function>(
      "cugeo_geometry_cuda_point_region_nearest_cursor_next");
  return forward(cursor, capacity, output, stats, diagnostic);
}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  KnnTables tables;
  tables.base.trip = import_trip(context, 0, oracle::kTripRows);
  tables.general = import_general(context);
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  tables.base.chunks.input_id = sb::kTrip;
  tables.base.chunks.total_rows = oracle::kTripRows;
  tables.base.chunks.rewindable = true;
  append_chunks(tables.base.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  {
    Executor executor{context};
    sections("q12_streamed", [&] { q12_streamed(executor, tables); });
    sections("addresses_streamed", [&] { addresses_streamed(executor, context); });
    sections("prepared_target", [&] { prepared_target(executor, context); });
    sections("declines", [&] { declines(executor, context); });
    sections("target_change", [&] { target_change(context); });
  }
  sections.finish();
  release_tables(tables);
  std::printf("native KNN_JOIN group bound target index: %d checks PASS\n", g_checks);
  return 0;
}

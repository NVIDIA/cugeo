// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <map>
#include <random>

namespace skewed_data {

struct Data final {
  std::vector<std::optional<std::string>> keys;
  std::vector<std::optional<std::pair<double, double>>> points;
  std::vector<std::string> hex;
};

std::string point_hex(double x, double y) {
  unsigned char bytes[21];
  bytes[0] = 1;
  std::uint32_t const type = 1;
  std::memcpy(bytes + 1, &type, 4);
  std::memcpy(bytes + 5, &x, 8);
  std::memcpy(bytes + 13, &y, 8);
  static char const* digits = "0123456789abcdef";
  std::string out;
  for (auto const b : bytes) {
    out.push_back(digits[b >> 4]);
    out.push_back(digits[b & 15]);
  }
  return out;
}

Data make_data(std::size_t heavy, int small_groups = 600) {
  Data d;
  std::mt19937_64 rng(20260929);
  auto add = [&](std::optional<std::string> key, std::optional<std::pair<double, double>> pt) {
    d.keys.push_back(std::move(key));
    d.points.push_back(pt);
  };
  constexpr double kPi = 3.14159265358979323846;
  for (std::size_t i = 0; i < heavy; ++i) {
    auto const a = 2 * kPi * static_cast<double>(i) / static_cast<double>(heavy);
    add(std::string{"heavy"}, std::pair{1e6 * std::cos(a), 1e6 * std::sin(a)});
  }
  std::uniform_int_distribution<int> coord(0, 999);
  for (int g = 0; g < small_groups; ++g) {
    auto n = static_cast<int>(1 + std::int64_t{g} * g * 7 % 61);
    if (g % 50 == 0) n = 400;
    char name[128];
    if (g % 7 == 0) {
      std::snprintf(name, sizeof name, "k%s%03d", std::string(80, 'x').c_str(), g);
    } else {
      std::snprintf(name, sizeof name, "g%03d", g);
    }
    for (int i = 0; i < n; ++i) {
      add(std::string{name}, std::pair{static_cast<double>(coord(rng) + 1000 * g),
                                       static_cast<double>(coord(rng))});
    }
  }
  for (int i = 0; i < 900; ++i) {
    add(std::nullopt, std::pair{static_cast<double>(coord(rng)), static_cast<double>(coord(rng))});
  }
  for (int i = 0; i < 40; ++i) {
    add(std::string{}, std::pair{static_cast<double>(coord(rng)), static_cast<double>(coord(rng))});
  }
  for (int i = 0; i < 30; ++i) {
    add(std::string{"line"},
        std::pair{static_cast<double>(i % 10), static_cast<double>(2 * (i % 10))});
  }
  add(std::string{"single"}, std::pair{5.0, 7.0});
  for (int i = 0; i < 6; ++i) add(std::string{"nullgeo"}, std::nullopt);
  for (int i = 0; i < 3; ++i) add(std::string{"mix"}, std::nullopt);
  for (int i = 0; i < 5; ++i) {
    add(std::string{"mix"},
        std::pair{static_cast<double>(coord(rng)), static_cast<double>(coord(rng))});
  }
  std::vector<std::size_t> order(d.keys.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::shuffle(order.begin(), order.end(), rng);
  Data s;
  for (auto const i : order) {
    s.keys.push_back(d.keys[i]);
    s.points.push_back(d.points[i]);
  }
  for (auto const& p : s.points) s.hex.push_back(p ? point_hex(p->first, p->second) : "");
  return s;
}

cugeo_geometry_cudf_table* import(Context const& context, Data const& d, std::size_t begin, std::size_t end) {
  std::vector<char const*> keys;
  std::vector<char const*> hex;
  for (auto i = begin; i < end; ++i) {
    keys.push_back(d.keys[i] ? d.keys[i]->c_str() : nullptr);
    hex.push_back(d.points[i] ? d.hex[i].c_str() : nullptr);
  }
  TableImport table(context, end - begin);
  table.text(kHpGrp, "grp", sb::text(true), keys);
  table.geometry(kHpPt, "pt", true, decode_wkb(context, hex, CUGEO_GEOMETRY_CUDA_POINT));
  return table.import(kHp, kHpRows);
}

struct Expected final {
  std::optional<std::string> key;
  std::optional<double> area;
  std::int64_t rows{};
};

double cross(std::pair<double, double> o, std::pair<double, double> a,
             std::pair<double, double> b) {
  return (a.first - o.first) * (b.second - o.second) - (a.second - o.second) * (b.first - o.first);
}

std::optional<double> hull_area(std::vector<std::pair<double, double>> pts) {
  if (pts.empty()) return std::nullopt;
  std::sort(pts.begin(), pts.end());
  pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
  if (pts.size() < 3) return 0.0;
  std::vector<std::pair<double, double>> h(2 * pts.size());
  std::size_t k = 0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    while (k >= 2 && cross(h[k - 2], h[k - 1], pts[i]) <= 0) --k;
    h[k++] = pts[i];
  }
  for (std::size_t i = pts.size() - 1, t = k + 1; i-- > 0;) {
    while (k >= t && cross(h[k - 2], h[k - 1], pts[i]) <= 0) --k;
    h[k++] = pts[i];
  }
  h.resize(k - 1);
  long double area = 0;
  for (std::size_t i = 0; i < h.size(); ++i) {
    auto const& a = h[i];
    auto const& b = h[(i + 1) % h.size()];
    area += static_cast<long double>(a.first) * b.second -
            static_cast<long double>(b.first) * a.second;
  }
  return static_cast<double>(std::fabs(area) / 2);
}

// Keyed: sorted by key, NULL first. HAVING COUNT(*) > `min_rows`.
std::vector<Expected> expected(Data const& d, std::int64_t min_rows) {
  std::map<std::optional<std::string>,
           std::pair<std::vector<std::pair<double, double>>, std::int64_t>>
      groups;
  for (std::size_t i = 0; i < d.keys.size(); ++i) {
    auto& g = groups[d.keys[i]];
    ++g.second;
    if (d.points[i]) g.first.push_back(*d.points[i]);
  }
  std::vector<Expected> out;
  for (auto& [key, g] : groups) {  // std::optional orders nullopt first
    if (g.second <= min_rows) continue;
    out.push_back({key, hull_area(g.first), g.second});
  }
  return out;
}

void check_oracle(std::string const& label, Run const& run, std::vector<Expected> const& want,
                  bool keyless) {
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d: %s", label.c_str(), run.status,
        run.message.c_str());
  auto const& h = *run.result;
  CHECK(h.rows == want.size(), "[%s] rows %llu, want %zu", label.c_str(),
        static_cast<unsigned long long>(h.rows), want.size());
  g_checks += 2;
  auto const area_col = keyless ? 0 : 1;
  for (std::size_t r = 0; r < want.size(); ++r) {
    auto const& w = want[r];
    if (!keyless) {
      auto const& k = h.columns[0];
      auto const valid = k.valid(r);
      CHECK(valid == w.key.has_value() && (!valid || k.text(r) == *w.key), "[%s] row %zu key",
            label.c_str(), r);
      auto const got_rows = h.columns[2].integer(r);
      CHECK(got_rows == w.rows, "[%s] row %zu rows %lld want %lld", label.c_str(), r,
            static_cast<long long>(got_rows), static_cast<long long>(w.rows));
      g_checks += 2;
    }
    auto const& a = h.columns[area_col];
    auto const valid = a.valid(r);
    CHECK(valid == w.area.has_value(), "[%s] row %zu area validity", label.c_str(), r);
    ++g_checks;
    if (valid && w.area) {
      auto const got = a.fixed<double>(r);
      CHECK(std::fabs(got - *w.area) <= 1e-9 * std::max(1.0, std::fabs(*w.area)),
            "[%s] row %zu area %.17g want %.17g", label.c_str(), r, got, *w.area);
      ++g_checks;
    }
  }
}

}

enum class SkewedPart { modes, bounds, merge_bound_faults };

// The forced and natural modes below, one section each.
constexpr std::size_t kSkewedModes = 10;
// The shares of the fault part's injected calls, one section each.
constexpr std::uint64_t kSkewedFaultParts = 3;

// `mode`: the index of the one mode the modes part runs; `calls`: the share
// of the injected calls a fault part runs.
void skewed(HullTables& t, SkewedPart part, std::size_t mode = 0, FaultCalls calls = {}) {
  // A context whose row envelope holds the synthetic table.
  ContextResources resources;
  resources.maximum_rows = std::uint64_t{1} << 20;
  resources.input_device_bytes = 256 * kMiB;
  resources.spatial_device_bytes = 512 * kMiB;
  resources.relational_device_bytes = 1024 * kMiB;
  resources.export_device_bytes = 64 * kMiB;
  resources.composite_device_bytes = (256 + 512 + 1024 + 64) * kMiB + 16;
  Context context{resources};
  Executor executor{context};
  Runner r{executor, t, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
  auto const* heavy_env = std::getenv("HULL_AGG_HEAVY");
  auto const heavy = heavy_env != nullptr ? std::stoul(heavy_env) : std::size_t{3000};
  auto const data = skewed_data::make_data(heavy);
  auto const total = data.keys.size();
  std::printf("skewed: %zu rows, heavy group %zu\n", total, heavy);
  // The synthetic table replaces `hp` for this section.
  auto* const saved_hp = t.hp;
  auto saved_chunks = std::move(t.hp_chunks);
  auto saved_fine = std::move(t.hp_fine);
  t.hp = skewed_data::import(context, data, 0, total);
  auto const importer = [&](std::size_t begin, std::size_t end) {
    return skewed_data::import(context, data, begin, end);
  };
  std::vector<std::size_t> bounds;
  for (std::size_t b = 0; b < total; b += 4099) bounds.push_back(b);
  bounds.push_back(total);
  t.hp_chunks = chunks_of(kHp, total, bounds, importer);
  std::vector<std::size_t> fine_bounds;
  for (std::size_t b = 0; b < total; b += 257) fine_bounds.push_back(b);
  fine_bounds.push_back(total);
  t.hp_fine = chunks_of(kHp, total, fine_bounds, importer);
  auto const restore = [&] {
    for (auto* chunk : t.hp_chunks.tables) cugeo_geometry_cudf_table_release(chunk);
    for (auto* chunk : t.hp_fine.tables) cugeo_geometry_cudf_table_release(chunk);
    cugeo_geometry_cudf_table_release(t.hp);
    t.hp = saved_hp;
    t.hp_chunks = std::move(saved_chunks);
    t.hp_fine = std::move(saved_fine);
  };

  struct P final {
    char const* name;
    Program program;
    std::vector<skewed_data::Expected> want;
    bool keyless;
  };
  std::vector<P> programs{
      {"groups", hp_groups(), skewed_data::expected(data, 0), false},
      {"having", hp_groups({rows_above(30)}), skewed_data::expected(data, 30), false},
  };
  {
    // Keyless over the heavy group only.
    skewed_data::Data heavy_only;
    for (std::size_t i = 0; i < total; ++i) {
      if (data.keys[i] && *data.keys[i] == "heavy") {
        heavy_only.keys.push_back(std::string{"x"});
        heavy_only.points.push_back(data.points[i]);
      }
    }
    auto want = skewed_data::expected(heavy_only, 0);
    want.front().key.reset();
    programs.push_back({"keyless_heavy", hp_keyless("heavy"), want, true});
  }
  constexpr auto kAll = ~std::uint64_t{0};
  constexpr std::uint64_t kHuge = std::uint64_t{1} << 40;
  struct Mode final {
    char const* name;
    std::uint32_t bits;
    std::uint64_t after;
    std::uint64_t spill;
    std::uint64_t finish;
    std::uint64_t batch;
    std::uint64_t range;
    std::uint64_t merge;
    bool fine;
    std::uint64_t headroom;
    std::vector<std::uint64_t> schedule;
  };
  std::vector<Mode> const modes{
      {"split16_spill", 1, 0, kAll, 0, 0, 256, 0, false, 0, {}},
      {"never_partitioned_batch", 3, 1000, kAll, 0, 64, 512, 0, false, 0, {}},
      {"resident_split_finish1", 1, 0, 0, 1, 7, 512, 0, false, 0, {}},
      {"reduce_before_spill", 2, 0, kAll, 0, 0, 4096, 1, true, 0, {}},
      {"natural_headroom1", 0, 0, 0, 0, 0, 0, 0, false, 1, {}},
      {"natural_headroom1_fine", 0, 0, 0, 0, 0, 0, 1, true, 1, {}},
      {"sched_huge_tiny", 0, 0, 0, 0, 0, 0, 0, false, 1, {kHuge, 1, kHuge, 1, 64 << 20, 1}},
      {"sched_tiny_huge", 0, 0, 0, 0, 0, 0, 0, false, kHuge, {1, kHuge, 1, kHuge}},
      {"sched_fine_mixed", 0, 0, 0, 0, 0, 0, 1, true, 1,
       {kHuge, kHuge, 1, 1 << 20, 4 << 20, 1, kHuge, 200000, 1}},
      {"sched_decreasing", 0, 0, 0, 0, 0, 0, 0, false, 1,
       {kHuge, 1ull << 30, 64 << 20, 4 << 20, 1 << 20, 100000, 10000, 1}},
  };
  CHECK(modes.size() == kSkewedModes && mode < modes.size(), "skewed mode %zu of %zu", mode,
        modes.size());
  auto const* only = std::getenv("HULL_AGG_MODES");
  auto const* scale_env = std::getenv("HULL_AGG_RANGE_SCALE");
  auto const scale = scale_env != nullptr ? std::stoull(scale_env) : 64ULL;
  auto const* floor_env = std::getenv("HULL_AGG_BYTES_FLOOR");
  auto const forced_floor = floor_env != nullptr ? std::stoull(floor_env) : 1ULL;
  auto clear = [&] {
    r.partition_bits = 0;
    r.spill_ranges = r.finish_ranges = r.headroom = r.partition_after = r.batch_rows = 0;
    r.range_bytes = r.merge_rows = r.bytes_floor = 0;
    r.fine = false;
    r.headrooms.clear();
    r.ex.relational_bytes.reset();
  };
  if (part == SkewedPart::merge_bound_faults) {
    // The merging spool's streamed merges: two ranges from the first frame,
    // the last spilled after every frame and the first never split or
    // spilled, under an injected headroom whose merge limit (headroom /
    // MergingSpool::kMergeWorking, a 1-byte bytes floor) is below one
    // 4099-row chunk's groups in a range. The first range's merges each take
    // it past the limit, so it merges in slices of at most the limit
    // (stage_merge_spool.hpp, "Bound"). A failure injected at a spatial call
    // is absorbed with the areas equal to the run without the limit bit for
    // bit, or refused with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED.
    constexpr std::uint64_t kLimit = 8 << 10;
    clear();
    auto const base = r.run(programs[0].program, kReadsHp, kHp);
    skewed_data::check_oracle("skewed merge bound base", base.run, programs[0].want, false);
    r.partition_bits = 1;
    r.spill_ranges = 1;
    r.range_bytes = std::uint64_t{1} << 40;
    r.bytes_floor = 1;
    r.headroom = kLimit * stage::MergingSpool::kMergeWorking;
    auto const clean = r.run(programs[0].program, kReadsHp, kHp);
    skewed_data::check_oracle("skewed merge bound clean", clean.run, programs[0].want, false);
    same_result("skewed merge bound clean", clean.run, base.run);
    auto const& hull = clean.hooks.hull;
    std::printf("skewed merge bound clean: status %d bits %llu spilled %llu merges past the "
                "%llu byte limit %llu, in %llu slices (%llu left unmerged), most bytes merged at "
                "once %llu\n",
                clean.run.status, static_cast<unsigned long long>(hull.partition_bits),
                static_cast<unsigned long long>(hull.spilled_rows),
                static_cast<unsigned long long>(kLimit),
                static_cast<unsigned long long>(hull.merge_batched_reductions),
                static_cast<unsigned long long>(hull.merge_reduction_batches),
                static_cast<unsigned long long>(hull.merge_skipped_reductions),
                static_cast<unsigned long long>(hull.merge_max_reduced_bytes));
    std::fflush(stdout);
    CHECK(hull.merge_batched_reductions != 0, "[skewed merge bound clean] no merge past the limit");
    CHECK(hull.merge_max_reduced_bytes != 0 && hull.merge_max_reduced_bytes <= kLimit,
          "[skewed merge bound clean] %llu bytes merged at once over the %llu byte limit",
          static_cast<unsigned long long>(hull.merge_max_reduced_bytes),
          static_cast<unsigned long long>(kLimit));
    g_checks += 2;
    auto const baseline = context.spatial_owned_bytes();
    inject_every_spatial_call(
        "skewed merge bound faults", 3,
        [&](std::uint64_t n) {
          auto observed = r.run(programs[0].program, kReadsHp, kHp, n);
          return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls,
                          observed.hooks.hull.abandoned_reductions +
                              observed.hooks.hull.room_retries +
                              observed.hooks.hull.group_splits +
                              observed.hooks.hull.area_splits +
                              observed.hooks.hull.finish_narrowings +
                              observed.hooks.hull.parted_finishes};
        },
        [&](std::string const& check, Run const& run) { same_result(check, run, base.run); },
        [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); },
        calls);
    clear();
    restore();
    return;
  }
  auto const& m = modes[mode];
  auto const selected =
      part == SkewedPart::modes &&
      (only == nullptr ||
       std::string{","}.append(only).append(",").find(std::string{","} + m.name + ",") !=
           std::string::npos);
  for (auto const& p : programs) {
    // HAVING changes only the tail: the forced modes run without it.
    if (!selected || (m.range != 0 && std::string{p.name} == "having")) continue;
    for (auto const fine : {false, true}) {
      for (auto const streamed : {false, true}) {
        if ((fine && !streamed) || m.fine != fine) continue;
        clear();
        r.fine = fine;
        auto const base = r.run(p.program, kReadsHp, streamed ? kHp : nullptr);
        auto const base_label = std::string{"skewed "} + p.name +
                                (streamed ? " streamed" : " resident") + (fine ? " fine" : "") +
                                " base";
        skewed_data::check_oracle(base_label, base.run, p.want, p.keyless);
        clear();
        r.partition_bits = m.bits;
        r.partition_after = m.after;
        r.spill_ranges = m.spill;
        r.finish_ranges = m.finish;
        r.batch_rows = m.batch;
        r.range_bytes = m.range * scale;
        // The small limits must bite: no bytes floor under them.
        r.bytes_floor = m.range != 0 ? forced_floor : 0;
        r.merge_rows = m.merge;
        r.fine = m.fine;
        r.headroom = m.headroom;
        r.headrooms = m.schedule;
        auto const started = std::chrono::steady_clock::now();
        auto const got = r.run(p.program, kReadsHp, streamed ? kHp : nullptr);
        auto const ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - started)
                            .count();
        auto const label = std::string{"skewed "} + p.name +
                           (streamed ? " streamed" : " resident") + (fine ? " fine" : "") +
                           " " + m.name;
        auto const& hull = got.hooks.hull;
        std::printf("%s: %.0f ms status %d bits %llu spilled %llu (%llu B) finish %llu "
                    "reductions %llu splits %llu depth %llu\n",
                    label.c_str(), ms, got.run.status,
                    static_cast<unsigned long long>(hull.partition_bits),
                    static_cast<unsigned long long>(hull.spilled_rows),
                    static_cast<unsigned long long>(hull.spilled_bytes),
                    static_cast<unsigned long long>(hull.finish_ranges),
                    static_cast<unsigned long long>(hull.reductions),
                    static_cast<unsigned long long>(hull.splits),
                    static_cast<unsigned long long>(hull.max_depth));
        std::fflush(stdout);
        skewed_data::check_oracle(label, got.run, p.want, p.keyless);
        same_result(label, got.run, base.run);
        if (m.range != 0 && m.range * scale <= (32 << 10) && forced_floor == 1 &&
            std::string{p.name} == "groups") {
          // The state (over 1 MiB) is many times the forced limit.
          CHECK(hull.splits != 0, "[%s] no split", label.c_str());
          ++g_checks;
        }
        if (m.range == 0 && m.bits == 0) {
          // A tiny headroom reading does not split this state (a few MiB):
          // the bytes floor holds it, in one finish step or, with the
          // group state spilled frame by frame unmerged beside it, two.
          CHECK(hull.splits == 0 && hull.finish_ranges <= 2, "[%s] splits %llu finish %llu",
                label.c_str(), static_cast<unsigned long long>(hull.splits),
                static_cast<unsigned long long>(hull.finish_ranges));
          ++g_checks;
        }
      }
    }
  }
  if (part == SkewedPart::modes) {
    clear();
    restore();
    return;
  }
  // Lowered relational envelopes (a real limit): the state fits by
  // partitioning and spilling, or the run fails cleanly for want of memory.
  for (auto const mib : {64ull, 16ull, 4ull}) {
    for (auto const streamed : {false, true}) {
      clear();
      auto const base = r.run(programs[0].program, kReadsHp, streamed ? kHp : nullptr);
      r.ex.relational_bytes = mib << 20;
      auto const got = r.run(programs[0].program, kReadsHp, streamed ? kHp : nullptr);
      auto const& hull = got.hooks.hull;
      auto const label = std::string{"skewed envelope "} + std::to_string(mib) + " MiB" +
                         (streamed ? " streamed" : " resident");
      std::printf("%s: status %d (%s) bits %llu spilled %llu splits %llu depth %llu\n",
                  label.c_str(), got.run.status, got.run.message.c_str(),
                  static_cast<unsigned long long>(hull.partition_bits),
                  static_cast<unsigned long long>(hull.spilled_rows),
                  static_cast<unsigned long long>(hull.splits),
                  static_cast<unsigned long long>(hull.max_depth));
      std::fflush(stdout);
      CHECK(got.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS || got.run.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
            "[%s] status %d: %s", label.c_str(), got.run.status, got.run.message.c_str());
      ++g_checks;
      if (got.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
        skewed_data::check_oracle(label, got.run, programs[0].want, false);
        same_result(label, got.run, base.run);
      }
    }
  }
  clear();
  restore();
}

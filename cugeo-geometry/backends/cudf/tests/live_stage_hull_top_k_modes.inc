// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The `adversarial_<n>` and `schedules_<n>` sections of live_stage_hull_top_k_test.cpp
// (included there, after its Runner, cases and helpers).

// Adversarial spill modes: spill before partitioning (partition only after
// a frame or two, or never), finish batches of a few rows, 256 ranges, and
// ranges over a small byte limit, which split by more hash bits as frames
// come and again at the finish -- from one bit, or from one never
// partitioned range, with everything spilled. Every case of `scope` against
// the oracle, and every case bit for bit against its unspilled run. `part`
// of `parts`: the modes whose index is `part` modulo `parts` (the sections
// run side by side).
void adversarial(Runner& r, std::size_t part, std::size_t parts, Scope scope) {
  struct Mode final {
    std::uint32_t bits;
    std::uint64_t after;
    std::uint64_t spill;
    std::uint64_t finish;
    bool fine;
    std::uint64_t batch;
    std::uint64_t range;
  };
  constexpr auto kAll = ~std::uint64_t{0};
  std::vector<Mode> const modes{
      {3, 2, kAll, 1, true, 0, 0},       {3, 2, 1, 0, true, 0, 0},
      {3, 1, 1, 1, false, 0, 0},         {0, 0, kAll, 0, true, 1, 0},
      {3, 0, kAll, 1, true, 2, 0},       {8, 1, kAll, 0, false, 3, 0},
      {3, 1000, kAll, 0, true, 0, 0},    {8, 3, kAll, 0, true, 1, 0},
      {2, 0, 0, 0, true, 1, 0},          {1, 0, kAll, 0, false, 0, 1024},
      {1, 0, kAll, 1, true, 0, 512},     {3, 1000, kAll, 0, false, 0, 1024},
      {2, 0, 0, 0, false, 0, 256}};
  auto const* only = std::getenv("HULL_TOP_K_CASES");
  // The unspilled run depends only on the case, the input mode and the
  // chunking: one per (case, streamed, fine), shared by the modes.
  std::map<std::tuple<std::string, bool, bool>, Run> unspilled;
  for (std::size_t index = 0; index < modes.size(); ++index) {
    if (index % parts != part) continue;
    auto const& m = modes[index];
    auto set = [&] {
      r.reset();
      r.partition_bits = m.bits;
      r.partition_after = m.after;
      r.spill_ranges = m.spill;
      r.finish_ranges = m.finish;
      r.batch_rows = m.batch;
      r.range_bytes = m.range;
      // The small limits must bite: no bytes floor under them.
      r.bytes_floor = m.range != 0 ? 1 : 0;
      r.fine = m.fine;
      r.merge_rows = m.fine ? 1 : 0;
    };
    char tag[200];
    std::snprintf(tag, sizeof tag,
                  " (adversarial bits %u after %llu spill %llx finish %llu batch %llu range %llu%s)",
                  m.bits, static_cast<unsigned long long>(m.after),
                  static_cast<unsigned long long>(m.spill), static_cast<unsigned long long>(m.finish),
                  static_cast<unsigned long long>(m.batch), static_cast<unsigned long long>(m.range),
                  m.fine ? " fine" : "");
    set();
    oracle_cases(r, tag, scope);
    for (auto const& c : cases()) {
      if (only != nullptr &&
          std::string{","}.append(only).append(",").find(std::string{","} + c.name + ",") ==
              std::string::npos) {
        continue;
      }
      for (auto const streamed : {false, true}) {
        auto const key = std::make_tuple(std::string{c.name}, streamed, m.fine);
        if (unspilled.count(key) == 0) {
          r.reset();
          r.fine = m.fine;
          unspilled.emplace(key, r.run(program(c.shape), c.reads, streamed).run);
        }
        auto const& base = unspilled.at(key);
        set();
        auto const got = r.run(program(c.shape), c.reads, streamed);
        auto const label = c.label + (streamed ? " streamed" : " resident") + tag;
        auto const& hull = got.hooks.hull;
        std::printf("%s: bits %llu spilled %llu finish %llu splits %llu depth %llu\n",
                    label.c_str(), static_cast<unsigned long long>(hull.partition_bits),
                    static_cast<unsigned long long>(hull.spilled_rows),
                    static_cast<unsigned long long>(hull.finish_ranges),
                    static_cast<unsigned long long>(hull.splits),
                    static_cast<unsigned long long>(hull.max_depth));
        same_result(label, got.run, base);
        if (m.range != 0 && std::string{c.name} == "hq5") {
          // hq5's state is several times the range limit: it must split.
          CHECK(hull.splits != 0 && hull.max_depth > m.bits, "[%s] splits %llu depth %llu",
                label.c_str(), static_cast<unsigned long long>(hull.splits),
                static_cast<unsigned long long>(hull.max_depth));
          ++g_checks;
        }
      }
    }
  }
  r.reset();
}

// The natural partition, split, reserve and spill policy (not the forcing
// hooks) under an injected device headroom that changes from chunk to chunk,
// alone and with a small range limit. Every case against the oracle and bit
// for bit against its unspilled run. Without the small limit, the bytes
// floor keeps these few-KiB states whole: no split and one finish step.
// One section per schedule: `part` is the schedule's index. The split
// schedule, the costliest, runs its cases in kSplitScheduleShares sections:
// `share` of `shares` takes the cases whose index is `share` modulo `shares`.
constexpr std::size_t kScheduleParts = 5;
constexpr std::size_t kSplitSchedule = 4;
constexpr std::size_t kSplitScheduleShares = 3;

void schedules(Runner& r, std::size_t part, std::size_t share = 0, std::size_t shares = 1) {
  constexpr std::uint64_t kHuge = std::uint64_t{1} << 40;
  struct Mode final {
    char const* name;
    std::vector<std::uint64_t> schedule;
    std::uint64_t headroom;  // resident runs
    bool fine;
    std::uint64_t merge;
    std::uint64_t range;
  };
  std::vector<Mode> const modes{
      {"huge_tiny", {kHuge, 1, kHuge, 1, 64 << 20, 1}, 1, false, 0, 0},
      {"tiny_huge", {1, kHuge, 1, kHuge}, kHuge, false, 0, 0},
      {"fine_mixed", {kHuge, kHuge, 1, 1 << 20, 4 << 20, 1, kHuge, 200000, 1}, 1, true, 1, 0},
      {"decreasing", {kHuge, 1ull << 30, 64 << 20, 4 << 20, 1 << 20, 100000, 10000, 1}, 1, true,
       0, 0},
      {"split", {kHuge, 1, kHuge, 1 << 20, 1}, 1, true, 1, 256},
  };
  CHECK(modes.size() == kScheduleParts && part < modes.size(), "schedule %zu of %zu", part,
        modes.size());
  auto const* only = std::getenv("HULL_TOP_K_CASES");
  auto const& m = modes[part];
  auto const all = cases();
  for (auto i = share; i < all.size(); i += shares) {
    auto const& c = all[i];
    if (only != nullptr &&
        std::string{","}.append(only).append(",").find(std::string{","} + c.name + ",") ==
            std::string::npos) {
      continue;
    }
    for (auto const streamed : {false, true}) {
      r.reset();
      r.fine = m.fine;
      auto const base = r.run(program(c.shape), c.reads, streamed);
      r.reset();
      r.fine = m.fine;
      r.merge_rows = m.merge;
      r.range_bytes = m.range;
      r.bytes_floor = m.range != 0 ? 1 : 0;
      r.headroom = m.headroom;
      r.headrooms = m.schedule;
      auto const got = r.run(program(c.shape), c.reads, streamed);
      auto const label = c.label + (streamed ? " streamed" : " resident") + " (schedule " +
                         m.name + ")";
      auto const& hull = got.hooks.hull;
      std::printf("%s: status %d bits %llu spilled %llu finish %llu splits %llu depth %llu\n",
                  label.c_str(), got.run.status,
                  static_cast<unsigned long long>(hull.partition_bits),
                  static_cast<unsigned long long>(hull.spilled_rows),
                  static_cast<unsigned long long>(hull.finish_ranges),
                  static_cast<unsigned long long>(hull.splits),
                  static_cast<unsigned long long>(hull.max_depth));
      std::fflush(stdout);
      compare_case(label, got.run, find_case(c.name), c.options);
      same_result(label, got.run, base.run);
      if (m.range == 0) {
        CHECK(hull.splits == 0 && hull.finish_ranges <= 1, "[%s] splits %llu finish %llu",
              label.c_str(), static_cast<unsigned long long>(hull.splits),
              static_cast<unsigned long long>(hull.finish_ranges));
        ++g_checks;
      }
    }
  }
  r.reset();
}

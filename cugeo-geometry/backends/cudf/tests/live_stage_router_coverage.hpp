// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Include through live_stage_context.hpp so reporting shares the context lifetime.
// CUGEO_GEOMETRY_CUDF_TEST_ROUTER_COVERAGE_PATHS uses tab-separated binary, section and query
// path fields (tests/router_coverage_paths.tsv); missing or unmatched paths fail.

#include "device_memory_router.hpp"
#include "support/router_allocation_counter.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>

namespace router_coverage {

// The failure `counts` show, if any: an allocation passed through on a
// thread inside a call of this library's escaped its context.
[[nodiscard]] inline std::optional<std::string> escape(Counts const& counts) {
  if (counts.unrouted_in_call.allocations == 0) return std::nullopt;
  return std::to_string(counts.unrouted_in_call.allocations) + " allocations (" +
         std::to_string(counts.unrouted_in_call.bytes) +
         " bytes) passed the router unrouted on a thread inside a call";
}

inline std::string format(Counts const& counts) {
  auto const tally = [](Tally t) {
    return std::to_string(t.allocations) + "/" + std::to_string(t.bytes);
  };
  return "routed " + tally(counts.routed) + " unrouted_in_call " +
         tally(counts.unrouted_in_call) + " unrouted_outside_call " +
         tally(counts.unrouted_outside_call);
}

[[nodiscard]] inline bool enabled() {
  static bool const value = [] {
    auto const* text = std::getenv("CUGEO_GEOMETRY_CUDF_TEST_ROUTER_COVERAGE");
    return text != nullptr && std::string_view{text} == "1";
  }();
  return value;
}

// The expected query paths' file, or null when the run checks none.
[[nodiscard]] inline char const* paths_file() {
  static char const* const value = [] {
    auto const* text = std::getenv("CUGEO_GEOMETRY_CUDF_TEST_ROUTER_COVERAGE_PATHS");
    return enabled() && text != nullptr && *text != '\0' ? text : nullptr;
  }();
  return value;
}

// The run checks its query paths: a case may run one form of each path.
[[nodiscard]] inline bool paths_only() { return paths_file() != nullptr; }

struct State final {
  Counter counter;
  std::string section{"(none)"};
  // Per section and query path, the executions and their counts.
  std::map<std::string, std::pair<std::uint64_t, Counts>> paths;
  // Per section, the query paths its executions reached.
  std::map<std::string, std::set<std::string>> reached;
  Counts in_executions;
};

// The coverage state, observing every router of this image from the first
// call on; null when the mode is off. Leaked: worker threads may allocate
// until the process exits.
inline State* state() {
  if (!enabled()) return nullptr;
  static State* const value = [] {
    auto* created = new State;
    cugeo::geometry::cudf::detail::observe_router_allocations(&created->counter);
    std::printf("router coverage: counting router allocations\n");
    return created;
  }();
  return value;
}

inline void enter_section(char const* name) {
  if (auto* s = state()) s->section = name;
}

// Records one execution's counts under `path`, prints them, and returns
// its failure, if any.
[[nodiscard]] inline std::optional<std::string> record_execution(std::string const& path,
                                                                 Counts const& counts) {
  auto* s = state();
  if (s == nullptr) return std::nullopt;
  auto const key = s->section + " " + path;
  s->reached[s->section].insert(path);
  auto& [executions, total] = s->paths[key];
  ++executions;
  total += counts;
  s->in_executions += counts;
  std::printf("[router coverage] %s: %s\n", key.c_str(), format(counts).c_str());
  return escape(counts);
}

// The difference, if any, between the query paths `reached` per section by
// `binary` and those `file` lists for it.
[[nodiscard]] inline std::optional<std::string> compare_paths(
    std::map<std::string, std::set<std::string>> const& reached, std::string const& binary,
    char const* file) {
  std::ifstream in{file};
  if (!in) return std::string{"cannot read the expected query paths "} + file;
  std::map<std::string, std::set<std::string>> expected;
  std::string line;
  while (std::getline(in, line)) {
    auto const first = line.find('\t');
    auto const second = first == std::string::npos ? first : line.find('\t', first + 1);
    if (second == std::string::npos || line.find('\t', second + 1) != std::string::npos) {
      return std::string{"unrecognized line in "} + file + ": " + line;
    }
    if (line.substr(0, first) != binary) continue;
    expected[line.substr(first + 1, second - first - 1)].insert(line.substr(second + 1));
  }
  if (expected.empty()) return std::string{file} + " lists no query path of " + binary;
  std::ostringstream difference;
  auto const differ = [&](auto const& left, auto const& right, char const* what) {
    for (auto const& [section, paths] : left) {
      auto const other = right.find(section);
      for (auto const& path : paths) {
        if (other != right.end() && other->second.count(path) != 0) continue;
        difference << "\n  " << what << ": " << binary << '\t' << section << '\t' << path;
      }
    }
  };
  differ(expected, reached, "expected, not reached");
  differ(reached, expected, "reached, not expected");
  if (difference.tellp() == 0) return std::nullopt;
  return std::string{"the query paths differ from "} + file + difference.str();
}

// The binary's totals, inside and outside executions, and its failure, if
// any. `router_current`: the router was the device's current resource.
// `binary`: the name paths_file() lists the binary's paths under.
[[nodiscard]] inline std::optional<std::string> finish(bool router_current,
                                                       std::string const& binary) {
  auto* s = state();
  if (s == nullptr) return std::nullopt;
  auto const all = s->counter.snapshot();
  std::printf("router coverage per section and query path (allocations/bytes):\n");
  for (auto const& [key, value] : s->paths) {
    std::printf("  %s x%llu: %s\n", key.c_str(), static_cast<unsigned long long>(value.first),
                format(value.second).c_str());
  }
  std::printf("router coverage in executions: %s\n", format(s->in_executions).c_str());
  std::printf("router coverage outside executions: %s\n",
              format(all - s->in_executions).c_str());
  std::fflush(stdout);
  if (!router_current) return "the router was not the current device resource";
  if (all.routed.allocations == 0) return "no allocation was routed";
  if (auto escaped = escape(all)) return escaped;
  if (paths_file() == nullptr) return std::nullopt;
  return compare_paths(s->reached, binary, paths_file());
}

}

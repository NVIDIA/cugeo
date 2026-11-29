// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

class Sections final {
 public:
  Sections(int argc, char** argv) {
    if (argc > 0) {
      binary_ = argv[0];
      binary_.erase(0, binary_.find_last_of('/') + 1);
    }
    for (int i = 1; i < argc; ++i) {
      std::string name{argv[i]};
      CHECK(!name.empty() && name != "-", "empty section argument");
      if (name.front() == '-') {
        excluded_.push_back(name.substr(1));
      } else {
        included_.push_back(name);
      }
    }
    CHECK(included_.empty() || excluded_.empty(),
          "sections are either named or excluded, not both");
  }
  Sections(Sections const&) = delete;
  Sections& operator=(Sections const&) = delete;

  // Runs `body` when `name` is selected, and prints its wall time and the
  // stage programs it executed.
  template <typename Body>
  void operator()(char const* name, Body&& body) {
    run(name, selected(name), body);
  }

  // A section that runs only when named (a variant for sanitizer runs).
  template <typename Body>
  void named_only(char const* name, Body&& body) {
    run(name, std::find(included_.begin(), included_.end(), name) != included_.end(), body);
  }

  // Registers a section this build cannot run; true when the selection holds it.
  bool unavailable(char const* name) {
    known_.emplace_back(name);
    return selected(name);
  }

  // Every named or excluded section exists, and something ran.
  void finish() const {
    for (auto const* list : {&included_, &excluded_}) {
      for (auto const& name : *list) {
        if (std::find(known_.begin(), known_.end(), name) != known_.end()) continue;
        std::string known;
        for (auto const& section : known_) known.append(" ").append(section);
        CHECK(false, "unknown section %s; the sections are:%s", name.c_str(), known.c_str());
      }
    }
    CHECK(ran_ != 0, "no section ran");
    auto const coverage =
        router_coverage::finish(cugeo::geometry::cudf::detail::device_temporaries_routed(0), binary_);
    CHECK(!coverage.has_value(), "router coverage: %s", coverage->c_str());
  }

 private:
  template <typename Body>
  void run(char const* name, bool selected, Body& body) {
    known_.emplace_back(name);
    if (!selected) return;
    router_coverage::enter_section(name);
    auto const start = std::chrono::steady_clock::now();
    std::uint64_t const executions = g_executions;
    body();
    auto const seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("[section %s] %.1f s, %llu executions\n", name, seconds,
                static_cast<unsigned long long>(g_executions - executions));
    std::fflush(stdout);
    ++ran_;
  }

  bool selected(std::string const& name) const {
    if (!included_.empty()) {
      return std::find(included_.begin(), included_.end(), name) != included_.end();
    }
    return std::find(excluded_.begin(), excluded_.end(), name) == excluded_.end();
  }

  std::string binary_;
  std::vector<std::string> included_;
  std::vector<std::string> excluded_;
  std::vector<std::string> known_;
  std::uint64_t ran_{};
};

}

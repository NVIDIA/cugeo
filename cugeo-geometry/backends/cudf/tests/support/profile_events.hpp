// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Set CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1 before the first call whose standard-error events are captured.
#include <fcntl.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::test {

// The descriptor of the test's standard error: while profile_events captures
// fd 2, the saved descriptor it restores; otherwise 2. A failure that stops
// the test inside a captured call writes here to be seen.
inline int uncaptured_stderr = 2;

// Runs `call` with standard error redirected to `log`, and returns the lines
// it wrote whose "stage" is `stage`.
template <class Call>
std::vector<std::string> profile_events(std::filesystem::path const& log, std::string const& stage,
                                        Call&& call) {
  std::fflush(stderr);
  auto const file = ::open(log.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
  auto const saved = ::dup(2);
  if (file < 0 || saved < 0 || ::dup2(file, 2) < 0) {
    std::fprintf(stderr, "profile events: redirect standard error to %s\n", log.c_str());
    std::abort();
  }
  ::close(file);
  uncaptured_stderr = saved;
  std::forward<Call>(call)();
  std::fflush(stderr);
  uncaptured_stderr = 2;
  ::dup2(saved, 2);
  ::close(saved);
  std::ifstream in{log};
  std::vector<std::string> events;
  auto const key = "\"stage\":\"" + stage + "\"";
  for (std::string line; std::getline(in, line);)
    if (line.find(key) != std::string::npos) events.push_back(line);
  return events;
}

// The unsigned field `name` of a profile event; aborts the test when the event
// does not carry it.
inline std::uint64_t profile_field(std::string const& event, std::string const& name) {
  auto const key = "\"" + name + "\":";
  auto const at = event.find(key);
  if (at == std::string::npos) {
    std::fprintf(stderr, "profile event without %s: %s\n", name.c_str(), event.c_str());
    std::abort();
  }
  return std::strtoull(event.c_str() + at + key.size(), nullptr, 10);
}

}

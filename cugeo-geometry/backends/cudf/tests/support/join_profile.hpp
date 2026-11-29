// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "support/profile_events.hpp"
#include "sdk_fast_path_fault.hpp"

#include <optional>

#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>

namespace join_profile {

struct Counts {
  std::uint64_t candidates{}, refinements{}, matches{};
  void add(std::uint64_t c, std::uint64_t r, std::uint64_t m) {
    candidates += c;
    refinements += r;
    matches += m;
  }
};
inline Counts* observing{};

// Independent SDK snapshots at release, after all adapter telemetry reads.
template <class Cursor, class Info, class GetInfo, class Read>
void completed(Cursor* cursor, GetInfo get_info, Read read) {
  if (observing == nullptr) return;
  auto info = cugeo::geometry::cuda::descriptor<Info>();
  auto diag = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  if (get_info(cursor, &info, &diag) != CUGEO_GEOMETRY_CUDA_SUCCESS) std::abort();
  if (info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) read(info, diag);
}

// contracts/carried-geometry.md, Spatial join profile.
struct Observation {
  Counts sums;
  std::vector<std::string> records;
  void check(cugeo_geometry_cudf_status status) const { check(status, sums); }
  void check(cugeo_geometry_cudf_status status, Counts const& expected) const {
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      CHECK(records.empty(), "failed join published a successful profile");
      return;
    }
    CHECK(records.size() == 1, "join profile: expected one stage_program record");
    auto const& event = records.front();
    using cugeo::geometry::cudf::test::profile_field;
    CHECK(profile_field(event, "candidate_pairs") == expected.candidates &&
              profile_field(event, "refinement_pairs") == expected.refinements &&
              profile_field(event, "exact_match_pairs") == expected.matches,
          "join profile differs from completed SDK sums (%llu, %llu, %llu): %s",
          static_cast<unsigned long long>(expected.candidates),
          static_cast<unsigned long long>(expected.refinements),
          static_cast<unsigned long long>(expected.matches), event.c_str());
    std::printf("SDK_PROFILE_PAIRS candidates=%llu refinements=%llu matches=%llu\n",
                static_cast<unsigned long long>(expected.candidates),
                static_cast<unsigned long long>(expected.refinements),
                static_cast<unsigned long long>(expected.matches));
  }
};
inline Observation last;

template <class Call>
auto run(Call&& call, bool observe_sdk = true) {
  Counts counts;
  observing = observe_sdk ? &counts : nullptr;
  sdk_fast_path_fault::observe = [](auto entry, auto status, auto const* telemetry) {
    if (observing != nullptr && entry == sdk_fast_path_fault::Entry::classify &&
        status == CUGEO_GEOMETRY_CUDA_SUCCESS)
      observing->add(telemetry->candidate_pairs, telemetry->refinement_pairs,
                     telemetry->exact_match_pairs);
  };
  auto const log = std::filesystem::temp_directory_path() /
                   ("join-profile-" + std::to_string(::getpid()) + ".log");
  std::optional<Run> result;
  auto events = cugeo::geometry::cudf::test::profile_events(log, "operator", [&] {
    result.emplace(std::forward<Call>(call)());
  });
  sdk_fast_path_fault::observe = nullptr;
  observing = nullptr;
  std::filesystem::remove(log);
  last = {counts, {}};
  for (auto& event : events)
    if (event.find("\"operator\":\"stage_program\"") != std::string::npos)
      last.records.push_back(std::move(event));
  return std::move(*result);
}

}

extern "C" void cugeo_geometry_cuda_pair_cursor_release(cugeo_geometry_cuda_pair_cursor* cursor) {
  join_profile::completed<cugeo_geometry_cuda_pair_cursor, cugeo_geometry_cuda_pair_cursor_info>(
      cursor, cugeo_geometry_cuda_pair_cursor_get_info, [&](auto const&, auto& diag) {
        auto t = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pair_cursor_telemetry>();
        if (cugeo_geometry_cuda_pair_cursor_get_telemetry(cursor, &t, &diag) != CUGEO_GEOMETRY_CUDA_SUCCESS) std::abort();
        join_profile::observing->add(t.candidate_pairs, t.refinement_pairs, t.exact_match_pairs);
      });
  cugeo::geometry::cuda::test_support::next_symbol<decltype(&cugeo_geometry_cuda_pair_cursor_release)>(
      "cugeo_geometry_cuda_pair_cursor_release")(cursor);
}

extern "C" void cugeo_geometry_cuda_region_pair_cursor_release(cugeo_geometry_cuda_region_pair_cursor* cursor) {
  join_profile::completed<cugeo_geometry_cuda_region_pair_cursor, cugeo_geometry_cuda_region_pair_cursor_info>(
      cursor, cugeo_geometry_cuda_region_pair_cursor_get_info, [&](auto const&, auto& diag) {
        auto t = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
        if (cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &t, &diag) != CUGEO_GEOMETRY_CUDA_SUCCESS) std::abort();
        join_profile::observing->add(t.bbox_candidate_pairs, t.refinement_pairs, t.exact_match_pairs);
      });
  cugeo::geometry::cuda::test_support::next_symbol<decltype(&cugeo_geometry_cuda_region_pair_cursor_release)>(
      "cugeo_geometry_cuda_region_pair_cursor_release")(cursor);
}

extern "C" void cugeo_geometry_cuda_point_dwithin_join_cursor_release(cugeo_geometry_cuda_point_dwithin_join_cursor* cursor) {
  join_profile::completed<cugeo_geometry_cuda_point_dwithin_join_cursor, cugeo_geometry_cuda_point_dwithin_join_cursor_info>(
      cursor, cugeo_geometry_cuda_point_dwithin_join_cursor_get_info, [&](auto const& t, auto&) {
        join_profile::observing->add(t.candidate_pairs, t.candidate_pairs, t.emitted_rows);
      });
  cugeo::geometry::cuda::test_support::next_symbol<decltype(&cugeo_geometry_cuda_point_dwithin_join_cursor_release)>(
      "cugeo_geometry_cuda_point_dwithin_join_cursor_release")(cursor);
}

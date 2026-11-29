// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <concepts>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <string_view>
#include <type_traits>

namespace cugeo::geometry::cudf::test {

// True for cugeo_geometry_cudf_status and for the type of the CUGEO_GEOMETRY_CUDF_* constants, which is
// not cugeo_geometry_cudf_status.
template <class Value>
inline constexpr bool is_status_v =
    std::same_as<std::remove_cvref_t<Value>, cugeo_geometry_cudf_status> ||
    std::same_as<std::remove_cvref_t<Value>, std::remove_cv_t<decltype(CUGEO_GEOMETRY_CUDF_SUCCESS)>>;

// Checks that `outcome` is `expected`; on a mismatch prints `what`, both
// statuses and the diagnostic, then aborts. `outcome` is one of:
// - a call, run once: its cugeo_geometry_cudf_status or CUGEO_GEOMETRY_CUDF_* constant result, or the
//   status of the cugeo::geometry::cudf::detail::StatusError it throws; a call that
//   returns anything else and does not throw is CUGEO_GEOMETRY_CUDF_SUCCESS;
// - a finished result with a `status` member, and a `message` or
//   `diag.message` member that is printed, never compared;
// - an cugeo_geometry_cudf_status or an CUGEO_GEOMETRY_CUDF_* constant.
template <class Outcome>
void expect_status(cugeo_geometry_cudf_status expected, Outcome&& outcome, std::string_view what = {}) {
  cugeo_geometry_cudf_status got{CUGEO_GEOMETRY_CUDF_SUCCESS};
  std::string detail;
  if constexpr (std::is_invocable_v<Outcome&>) {
    using Result = std::invoke_result_t<Outcome&>;
    try {
      if constexpr (is_status_v<Result>) {
        got = static_cast<cugeo_geometry_cudf_status>(std::invoke(outcome));
      } else {
        static_cast<void>(std::invoke(outcome));
      }
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      got = error.status();
      detail = error.what();
    }
  } else if constexpr (requires { outcome.status; }) {
    got = outcome.status;
    if constexpr (requires { outcome.message; }) {
      detail = outcome.message;
    } else if constexpr (requires { outcome.diag.message; }) {
      detail = outcome.diag.message;
    }
  } else {
    static_assert(is_status_v<Outcome>,
                  "expect_status takes a call, a result with a status, or an cugeo_geometry_cudf_status");
    got = static_cast<cugeo_geometry_cudf_status>(outcome);
  }
  if (got == expected) return;
  std::string const label{what};
  std::fprintf(stderr, "%s: status %d (%s), want %d\n", label.c_str(), static_cast<int>(got),
               detail.c_str(), static_cast<int>(expected));
  std::abort();
}

}

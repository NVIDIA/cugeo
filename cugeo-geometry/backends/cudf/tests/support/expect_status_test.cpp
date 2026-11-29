// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-test of cugeo::geometry::cudf::test::expect_status (expect_status.hpp): a call
// is run once and yields the status it returns, the status of the StatusError
// it throws, or CUGEO_GEOMETRY_CUDF_SUCCESS when it returns anything else; a result yields
// its `status` and its message is never compared; a bare status is itself.
// Every form aborts when the status is not the expected one.
#include "expect_status.hpp"
#include "self_test.hpp"

#include <string>

namespace cugeo::geometry::cudf::test {
namespace {

struct Result {
  cugeo_geometry_cudf_status status;
  std::string message;
};

struct Diagnostic {
  char message[16];
};

struct DiagnosedResult {
  cugeo_geometry_cudf_status status;
  Diagnostic diag;
};

void holds()
{
  int calls = 0;
  expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, [&] {
    ++calls;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  });
  expect(calls == 1, "a call is run once");
  expect_status(CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, [&] {
    ++calls;
    return CUGEO_GEOMETRY_CUDF_DATA_CONTRACT;
  });
  expect(calls == 2, "a call returning a status is run once");
  expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [] {
    throw cugeo::geometry::cudf::detail::StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "refused");
  });
  expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, [] { return 7.0; });
  expect_status(CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, [] { return cugeo_geometry_cudf_status{CUGEO_GEOMETRY_CUDF_DATA_CONTRACT}; });
  expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, [] {});
  expect_status(CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, Result{CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, "any text"});
  expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, DiagnosedResult{CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, {"any text"}});
  expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, CUGEO_GEOMETRY_CUDF_SUCCESS);
  expect_status(CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, cugeo_geometry_cudf_status{CUGEO_GEOMETRY_CUDF_DATA_CONTRACT});
}

void refuses()
{
  aborts([] { expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, [] { return CUGEO_GEOMETRY_CUDF_DATA_CONTRACT; }, "returned"); },
         "a call returning another status aborts");
  aborts(
      [] {
        expect_status(CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, [] {
          throw cugeo::geometry::cudf::detail::StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "refused");
        });
      },
      "a call throwing another status aborts");
  aborts([] { expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [] { return 7.0; }); },
         "a call that succeeds aborts when a refusal is expected");
  aborts([] { expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, Result{CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, ""}); },
         "a result with another status aborts");
  aborts(
      [] { expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, DiagnosedResult{CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, {"diag"}}); },
      "a diagnosed result with another status aborts");
  aborts([] { expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT); },
         "another bare status aborts");
  aborts([] { expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, cugeo_geometry_cudf_status{CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT}); },
         "another typed status aborts");
}

}

void expect_status_self_test()
{
  holds();
  refuses();
}

}

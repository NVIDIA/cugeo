// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "spatial_status.hpp"

#include "sdk_status_expectations.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace {

using cugeo::geometry::cudf::detail::SdkStatusMap;
using cugeo::geometry::cudf::detail::StatusError;
using cugeo::geometry::cudf::detail::kSdkStatusRows;
using cugeo::geometry::cudf::detail::map_decode_status;
using cugeo::geometry::cudf::detail::map_encoded_srid_decode_status;
using cugeo::geometry::cudf::detail::map_geojson_frame_status;
using cugeo::geometry::cudf::detail::map_geometry_decode_status;
using cugeo::geometry::cudf::detail::map_geometry_export_status;
using cugeo::geometry::cudf::detail::map_spatial_status;
using cugeo::geometry::cudf::detail::map_undeclared_decode_status;
using cugeo::geometry::cudf::detail::require_spatial_status;
using cugeo::geometry::cudf::detail::throw_spatial_failure;
using sdk_status_expectations::Context;
using sdk_status_expectations::kExpected;

cugeo_geometry_cuda_diagnostic make_diagnostic() {
  cugeo_geometry_cuda_diagnostic result{};
  result.struct_size = sizeof(result);
  return result;
}

using Mapper = cugeo_geometry_cudf_status (*)(cugeo_geometry_cuda_status) noexcept;

struct MapperCase final {
  char const* name;
  Context context;
  Mapper mapper;
};

constexpr MapperCase kContexts[] = {
    {"spatial", &SdkStatusMap::spatial, &map_spatial_status},
    {"decode", &SdkStatusMap::decode, &map_decode_status},
    {"undeclared_decode", &SdkStatusMap::undeclared_decode, &map_undeclared_decode_status},
    {"encoded_srid_decode", &SdkStatusMap::encoded_srid_decode, &map_encoded_srid_decode_status},
    {"geometry_export", &SdkStatusMap::geometry_export, &map_geometry_export_status},
    {"geojson_frame", &SdkStatusMap::geojson_frame, &map_geojson_frame_status},
};
static_assert(sizeof(SdkStatusMap) == std::size(kContexts) * sizeof(cugeo_geometry_cudf_status),
              "a context of the table has no mapper case here");

// Each context's mapper gives every status of cugeo/geometry/cuda/api.h, and values
// the enum does not define, the cugeo_geometry_cudf_status of sdk_status_expectations.hpp.
void each_mapper_returns_the_expected_status() {
  std::size_t compared = 0;
  for (auto const& [name, context, mapper] : kContexts) {
    for (auto const& row : kSdkStatusRows) {
      auto const want = sdk_status_expectations::expected(row.status, context);
      if (mapper(row.status) != want) {
        std::fprintf(stderr, "%s in context %s maps to %d, expected %d\n", row.name, name,
                     static_cast<int>(mapper(row.status)), static_cast<int>(want));
        assert(false);
      }
      ++compared;
    }
    for (auto status : {cugeo_geometry_cuda_status{-1}, cugeo_geometry_cuda_status{4}, cugeo_geometry_cuda_status{999}})
      assert(mapper(status) == sdk_status_expectations::expected(status, context));
  }
  assert(compared != 0);
}

void fast_path_declines_follow_status_meaning() {
  for (auto const& row : kSdkStatusRows) {
    assert(cugeo::geometry::cudf::detail::fast_path_may_decline(row.status) ==
           sdk_status_expectations::declines(row.status));
  }
  for (auto status : {cugeo_geometry_cuda_status{-1}, cugeo_geometry_cuda_status{4}, cugeo_geometry_cuda_status{999}})
    assert(!cugeo::geometry::cudf::detail::fast_path_may_decline(status));
}

// A success raised as a failure is never reported as a success.
void success_raised_as_a_failure_is_internal() {
  for (auto const& [name, context, mapper] : kContexts) {
    static_cast<void>(name);
    static_cast<void>(context);
    assert(mapper(CUGEO_GEOMETRY_CUDA_SUCCESS) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  }
}

// A geometry decode declared with SRID 0 reports the undeclared_decode
// context's status and one declared with any other SRID the decode context's.
void geometry_decode_status_follows_the_declared_srid() {
  std::size_t differing = 0;
  for (auto const& row : kSdkStatusRows) {
    auto const undeclared =
        sdk_status_expectations::expected(row.status, &SdkStatusMap::undeclared_decode);
    auto const declared = sdk_status_expectations::expected(row.status, &SdkStatusMap::decode);
    assert(map_geometry_decode_status(row.status, 0) == undeclared);
    for (std::int32_t srid : {4326, 3857}) assert(map_geometry_decode_status(row.status, srid) == declared);
    if (undeclared != declared) ++differing;
  }
  assert(differing != 0);
  assert(map_geometry_decode_status(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, 0) == CUGEO_GEOMETRY_CUDF_DATA_CONTRACT);
  assert(map_geometry_decode_status(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, 4326) == CUGEO_GEOMETRY_CUDF_SRID_MISMATCH);
  using cugeo::geometry::cudf::detail::GeometryDecodeFailure;
  for (auto const status : {CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR}) {
    assert(map_geometry_decode_status(status, 0, GeometryDecodeFailure::EncodedSrid) == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
    assert(map_geometry_decode_status(status, 4326, GeometryDecodeFailure::EncodedSrid) == map_decode_status(status));
  }
}

// An encoded label an SRID-0 decode cannot retain is a capability gap only
// when no declaration covers it: a declared uniform SRID 0 is contradicted,
// as a positive one is, while per-value storage keeps no label outside
// 0..999999 whatever the uniform declaration.
void encoded_label_gap_excludes_declared_srids() {
  using cugeo::geometry::cudf::detail::UniformSrid;
  using cugeo::geometry::cudf::detail::encoded_label_gap;
  auto identity = [](std::int32_t srid, cugeo_geometry_cuda_srid_mode mode) {
    auto value = cugeo_geometry_cuda_geometry_identity{};
    value.srid = srid;
    value.srid_mode = mode;
    return value;
  };
  auto const uniform = identity(0, CUGEO_GEOMETRY_CUDA_SRID_UNIFORM);
  auto const per_value = identity(0, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE);
  assert(encoded_label_gap(uniform, false));
  assert(encoded_label_gap(uniform, false, UniformSrid::Undeclared));
  assert(!encoded_label_gap(uniform, false, UniformSrid::Declared));
  assert(!encoded_label_gap(uniform, true));
  assert(!encoded_label_gap(identity(4326, CUGEO_GEOMETRY_CUDA_SRID_UNIFORM), false));
  for (auto const declared : {UniformSrid::Undeclared, UniformSrid::Declared}) {
    assert(encoded_label_gap(per_value, false, declared));
    assert(!encoded_label_gap(per_value, true, declared));
  }
}

// The expectations hold exactly one row per status of cugeo/geometry/cuda/api.h, so
// an SDK status added or removed without its expected row fails here.
void every_sdk_status_has_one_expected_row() {
  for (auto const& row : kSdkStatusRows) {
    auto const rows = std::count_if(std::begin(kExpected), std::end(kExpected),
                                    [&](auto const& expected) { return expected.status == row.status; });
    if (rows != 1) std::fprintf(stderr, "%s has %d expected rows\n", row.name, static_cast<int>(rows));
    assert(rows == 1);
  }
  for (auto const& expected : kExpected) assert(sdk_status_expectations::defined(expected.status));
}

// An SDK evaluation that does not execute its inputs raises the missing
// capability BACKEND_MISMATCH with the SDK's message.
void unexecuted_evaluation_is_a_backend_mismatch() {
  auto diagnostic = make_diagnostic();
  constexpr char detail[] = "an operand is not a Polygon or MultiPolygon";
  std::memcpy(diagnostic.message, detail, sizeof(detail));
  try {
    throw_spatial_failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, diagnostic, "overlay geometry rows");
  } catch (StatusError const& error) {
    assert(error.status() == CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH);
    assert(std::strcmp(error.what(), detail) == 0);
    return;
  }
  assert(false);
}

void require_wrapper_preserves_status_and_subject() {
  require_spatial_status(CUGEO_GEOMETRY_CUDA_SUCCESS, "success does not throw");
  try {
    require_spatial_status(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "unsupported SDK status");
  } catch (StatusError const& error) {
    assert(error.status() == CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH);
    assert(std::strcmp(error.what(), "unsupported SDK status") == 0);
    return;
  }
  assert(false);
}

void provider_diagnostic_is_owned() {
  auto diagnostic = make_diagnostic();
  constexpr char detail[] = "provider rejected stale geometry";
  std::memcpy(diagnostic.message, detail, sizeof(detail));
  try {
    throw_spatial_failure(CUGEO_GEOMETRY_CUDA_STALE_RESOURCE, diagnostic, "fallback");
  } catch (StatusError const& error) {
    std::fill(std::begin(diagnostic.message), std::end(diagnostic.message), 'x');
    assert(error.status() == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
    assert(std::strcmp(error.what(), detail) == 0);
    return;
  }
  assert(false);
}

void fallback_and_malformed_success_are_safe() {
  auto diagnostic = make_diagnostic();
  try {
    throw_spatial_failure(CUGEO_GEOMETRY_CUDA_SUCCESS, diagnostic, "missing provider result");
  } catch (StatusError const& error) {
    assert(error.status() == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(std::strcmp(error.what(), "missing provider result") == 0);
    return;
  }
  assert(false);
}

void unterminated_provider_diagnostic_is_bounded() {
  auto diagnostic = make_diagnostic();
  std::fill(std::begin(diagnostic.message), std::end(diagnostic.message), 'x');
  try {
    throw_spatial_failure(CUGEO_GEOMETRY_CUDA_CAPACITY, diagnostic, "fallback");
  } catch (StatusError const& error) {
    assert(error.status() == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
    assert(std::strlen(error.what()) == CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES - 1);
    return;
  }
  assert(false);
}

void diagnostic_reason_survives_failure_and_clears_on_reuse() {
  using cugeo::geometry::cudf::detail::boundary;
  struct Pair {
    cugeo_geometry_cudf_status status;
    cugeo_geometry_cudf_diagnostic_reason reason;
  };
  for (auto const pair : {Pair{CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL},
                          Pair{CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED}}) {
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    for (auto const* message : {"observed geometry changed", "a differently worded refusal"}) {
      assert(boundary(&diagnostic, [&] { throw StatusError(pair.status, message, pair.reason); })
             == pair.status);
      assert(diagnostic.status == pair.status);
      assert(diagnostic.reason == pair.reason);
      assert(std::strcmp(diagnostic.message, message) == 0);
      auto invalid = diagnostic;
      --invalid.struct_size;
      auto const before = invalid;
      assert(boundary(&invalid, [] {}) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
      assert(std::memcmp(&invalid, &before, sizeof(invalid)) == 0);
      assert(boundary(&diagnostic, [] {}) == CUGEO_GEOMETRY_CUDF_SUCCESS);
      assert(diagnostic.reason == CUGEO_GEOMETRY_CUDF_REASON_NONE && diagnostic.message[0] == '\0');
      diagnostic.reason = pair.reason;
      assert(boundary(&diagnostic, [] { throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "descriptor"); })
             == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
      assert(diagnostic.reason == CUGEO_GEOMETRY_CUDF_REASON_NONE);
      diagnostic.reason = pair.reason;
      assert(boundary(&diagnostic, [] { throw std::runtime_error("device failure"); })
             == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
      assert(diagnostic.reason == CUGEO_GEOMETRY_CUDF_REASON_NONE);
      diagnostic.reason = pair.reason;
      assert(boundary(&diagnostic, [] { throw std::bad_alloc{}; }) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
      assert(diagnostic.reason == CUGEO_GEOMETRY_CUDF_REASON_NONE);
    }
  }
}

}

int main() {
  each_mapper_returns_the_expected_status();
  fast_path_declines_follow_status_meaning();
  success_raised_as_a_failure_is_internal();
  every_sdk_status_has_one_expected_row();
  geometry_decode_status_follows_the_declared_srid();
  encoded_label_gap_excludes_declared_srids();
  unexecuted_evaluation_is_a_backend_mismatch();
  require_wrapper_preserves_status_and_subject();
  provider_diagnostic_is_owned();
  fallback_and_malformed_success_are_safe();
  unterminated_provider_diagnostic_is_bounded();
  diagnostic_reason_survives_failure_and_clears_on_reuse();
}

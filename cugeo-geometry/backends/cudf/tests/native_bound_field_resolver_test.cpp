// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "native_bound_field_resolver.hpp"
#include "native_table_state.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <span>

namespace {

using cugeo::geometry::cudf::detail::BoundFieldKind;
using cugeo::geometry::cudf::detail::BoundFieldMapping;
using cugeo::geometry::cudf::detail::NativeOrdinaryField;
using cugeo::geometry::cudf::detail::StatusError;
using cugeo::geometry::cudf::detail::VerifiedGeometryField;

cugeo_geometry_cudf_status status(auto&& call) {
  try {
    call();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  }
}

}

int main() {
  std::array<NativeOrdinaryField, 2> ordinary{};
  ordinary[0].field_id = 10;
  ordinary[1].field_id = 11;
  std::array<VerifiedGeometryField, 2> geometry{};
  geometry[0].facts.geometry_ordinal = 0;
  geometry[0].facts.field_id = 20;
  geometry[0].borrowed_provider_token = 0x1234;
  geometry[1].facts.geometry_ordinal = 1;
  geometry[1].facts.field_id = 21;
  geometry[1].borrowed_provider_token = 0x5678;

  auto resolved = cugeo::geometry::cudf::detail::resolve_native_bound_field_parts(
      BoundFieldMapping{BoundFieldKind::ordinary, 1, 11, 101}, ordinary,
      geometry);
  assert(resolved.kind == BoundFieldKind::ordinary);
  assert(resolved.ordinary == &ordinary[1].view);
  assert(resolved.geometry == nullptr);
  assert(resolved.borrowed_provider_token == 0);

  resolved = cugeo::geometry::cudf::detail::resolve_native_bound_field_parts(
      BoundFieldMapping{BoundFieldKind::geometry, 0, 20, 102}, ordinary,
      geometry);
  assert(resolved.kind == BoundFieldKind::geometry);
  assert(resolved.ordinary == nullptr);
  assert(resolved.geometry == &geometry[0].facts);
  assert(resolved.borrowed_provider_token == 0x1234);

  assert(status([&] {
           (void)cugeo::geometry::cudf::detail::resolve_native_bound_field_parts(
               BoundFieldMapping{BoundFieldKind::ordinary, 2, 0, 0}, ordinary,
               geometry);
         }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(status([&] {
           (void)cugeo::geometry::cudf::detail::resolve_native_bound_field_parts(
               BoundFieldMapping{BoundFieldKind::geometry, 2, 0, 0}, ordinary,
               geometry);
         }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  // A column whose storage a Parquet scanner table released is never
  // resolved, even though its ordinal is in range. (Through the public API
  // this is defense in depth: only Binary scanner columns release their
  // storage, and execution binding already refuses a Binary scanner column as
  // an ordinary field with TYPE_MISMATCH before resolution.)
  ordinary[1].storage_released = true;
  assert(status([&] {
           (void)cugeo::geometry::cudf::detail::resolve_native_bound_field_parts(
               BoundFieldMapping{BoundFieldKind::ordinary, 1, 11, 101},
               ordinary, geometry);
         }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  ordinary[1].storage_released = false;
  geometry[0].borrowed_provider_token = 0;
  assert(status([&] {
           (void)cugeo::geometry::cudf::detail::resolve_native_bound_field_parts(
               BoundFieldMapping{BoundFieldKind::geometry, 0, 0, 0}, ordinary,
               geometry);
         }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(status([&] {
           (void)cugeo::geometry::cudf::detail::resolve_native_bound_field_parts(
               BoundFieldMapping{static_cast<BoundFieldKind>(99), 0, 0, 0},
               ordinary, geometry);
         }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
}

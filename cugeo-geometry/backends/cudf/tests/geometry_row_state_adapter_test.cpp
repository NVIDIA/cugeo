// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "cugeo_geometry_cuda_table_adapter.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <cassert>
#include <cstdint>

namespace {

using cugeo::geometry::cudf::detail::GeometryRowStateView;
using cugeo::geometry::cudf::detail::LiteralRegionIntersectsMaskView;
using cugeo::geometry::cudf::detail::CugeoGeometryCudaAdapterOps;
using cugeo::geometry::cudf::detail::StatusError;
using cugeo::geometry::cudf::detail::VerifiedGeometryFacts;
using cugeo::geometry::cudf::detail::VerifiedGeometryField;

constexpr auto kGeometry = std::uintptr_t{0x1230};
constexpr auto kRowsGeometry = std::uintptr_t{0x1240};
auto const kContext = reinterpret_cast<CUcontext>(std::uintptr_t{0x4560});
auto const kStream = reinterpret_cast<CUstream>(std::uintptr_t{0x7890});
std::uint8_t states[]{0, 1, 2};

struct Fake final {
  GeometryRowStateView view{};
  cugeo_geometry_cudf_status borrow_status{CUGEO_GEOMETRY_CUDF_SUCCESS};
  cugeo_geometry_cudf_status release_status{CUGEO_GEOMETRY_CUDF_SUCCESS};
  bool publish_on_failure{};
  int borrows{};
  int releases{};
  int callbacks{};
  LiteralRegionIntersectsMaskView mask{};
  int filters{};
} fake;

void unused_retain(void*) noexcept {}
void unused_release(void*) noexcept {}
cugeo_geometry_cudf_status unused_inspect(
    void*, void*,
    cugeo::geometry::cudf::detail::CugeoGeometryCudaGeometryObservation*) noexcept {
  return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
}

cugeo_geometry_cudf_status borrow(void* geometry, CUstream stream,
                    GeometryRowStateView* output, void** lease) noexcept {
  assert(geometry == reinterpret_cast<void*>(kGeometry));
  assert(stream == kStream);
  assert(output != nullptr && lease != nullptr);
  ++fake.borrows;
  if (fake.borrow_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    if (fake.publish_on_failure) *lease = &fake;
    return fake.borrow_status;
  }
  *output = fake.view;
  *lease = &fake;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status release(void* lease) noexcept {
  assert(lease == &fake);
  ++fake.releases;
  return fake.release_status;
}

cugeo_geometry_cudf_status filter_regions(
    void* context, void* literal, void* rows, std::uint64_t literal_row,
    std::uint64_t first_row, std::uint64_t row_count, CUstream stream,
    LiteralRegionIntersectsMaskView* output, void** lease) noexcept {
  assert(context == reinterpret_cast<void*>(kContext));
  assert(literal == reinterpret_cast<void*>(kGeometry));
  assert(rows == reinterpret_cast<void*>(kRowsGeometry));
  assert(literal_row == 0 && first_row == 0 && row_count == 3);
  assert(stream == kStream && output != nullptr && lease != nullptr);
  ++fake.filters;
  *output = fake.mask;
  *lease = &fake;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status wrong_release(void*) noexcept
{
  assert(false && "lease must retain the matched release callback");
  return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
}

void failed(void* state) noexcept {
  assert(state == &fake);
  ++fake.callbacks;
}

CugeoGeometryCudaAdapterOps const ops{
    unused_retain, unused_release, unused_inspect, borrow, release};

VerifiedGeometryFacts facts(std::uint32_t family, std::uint64_t rows = 3) {
  VerifiedGeometryFacts result{};
  result.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
  result.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
  result.normalized_family_mask = family;
  result.normalized_axes = CUGEO_GEOMETRY_CUDF_AXES_XY;
  result.rows = rows;
  return result;
}

VerifiedGeometryField field(std::uint32_t family, std::uint64_t rows,
                            std::uintptr_t token) {
  return {facts(family, rows), token};
}

GeometryRowStateView view(std::uint32_t kind, std::uint64_t rows = 3) {
  return {kind,
          CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP,
          cugeo::geometry::cudf::detail::kGeometryRowStateEncodingU8,
          rows,
          rows,
          rows == 0 ? nullptr : states,
          kContext,
          7};
}

cugeo_geometry_cudf_status capture(auto&& operation) {
  try {
    operation();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  }
}

void reset(GeometryRowStateView selected) {
  fake = {};
  fake.view = selected;
  fake.borrow_status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  fake.release_status = CUGEO_GEOMETRY_CUDF_SUCCESS;
}

void literal_region_filter_is_typed_and_reconciled() {
  using cugeo::geometry::cudf::detail::filter_literal_region_intersects;
  reset(view(CUGEO_GEOMETRY_CUDA_REGION));
  fake.mask = {3, states, states, kContext, 7};
  auto mask_ops = ops;
  mask_ops.filter_literal_region_intersects = filter_regions;
  auto literal = field(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, 1, kGeometry);
  auto rows = field(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, 3, kRowsGeometry);
  auto mask = filter_literal_region_intersects(
      literal, rows, reinterpret_cast<void*>(kContext), 0, 0, 3, kContext, 7,
      kStream, mask_ops);
  assert(mask.view.length == 3 && mask.view.values == states &&
         mask.view.validity == states && fake.filters == 1);
  assert(mask.lease->release() == CUGEO_GEOMETRY_CUDF_SUCCESS && fake.releases == 1);

  reset(view(CUGEO_GEOMETRY_CUDA_REGION));
  fake.mask = {3, states, states, kContext, 7};
  auto retryable = filter_literal_region_intersects(
      literal, rows, reinterpret_cast<void*>(kContext), 0, 0, 3, kContext, 7,
      kStream, mask_ops, failed, &fake);
  fake.release_status = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  assert(retryable.lease->release() == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.releases == 1 && fake.callbacks == 1);
  fake.release_status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  assert(retryable.lease->release() == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(fake.releases == 2 && fake.callbacks == 1);

  reset(view(CUGEO_GEOMETRY_CUDA_REGION));
  fake.mask = {3, states, states, kContext, 7};
  auto bad_literal = field(CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON, 1, kGeometry);
  assert(capture([&] {
    (void)filter_literal_region_intersects(
        bad_literal, rows, reinterpret_cast<void*>(kContext), 0, 0, 3,
        kContext, 7, kStream, mask_ops);
  }) == CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  assert(fake.filters == 0 && fake.releases == 0);

  reset(view(CUGEO_GEOMETRY_CUDA_REGION));
  fake.mask = {2, states, states, kContext, 7};
  assert(capture([&] {
    (void)filter_literal_region_intersects(
        literal, rows, reinterpret_cast<void*>(kContext), 0, 0, 3,
        kContext, 7, kStream, mask_ops);
  }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.filters == 1 && fake.releases == 1);
}

void point_polygon_and_zero_rows_reconcile() {
  using cugeo::geometry::cudf::detail::borrow_geometry_row_states;
  for (auto const& candidate : {
           facts(CUGEO_GEOMETRY_CUDF_FAMILY_POINT), facts(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
           facts(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 0), facts(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, 0)})
  for (auto const kind : {CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_REGION}) {
    if (candidate.normalized_family_mask != CUGEO_GEOMETRY_CUDF_FAMILY_POINT && kind == CUGEO_GEOMETRY_CUDA_POINT) continue;
    reset(view(kind, candidate.rows));
    auto borrowed =
        borrow_geometry_row_states(candidate, kGeometry, kContext, 7, kStream, ops, failed, &fake);
    assert(borrowed.view.length == candidate.rows);
    assert(borrowed.view.bytes == candidate.rows);
    assert((candidate.rows == 0) == (borrowed.view.states == nullptr));
    assert(borrowed.lease != nullptr && borrowed.lease->live());
    assert(borrowed.lease->release() == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(!borrowed.lease->live());
    assert(fake.borrows == 1 && fake.releases == 1 && fake.callbacks == 0);
  }
}

void null_empty_nonempty_semantics_are_exact() {
  using cugeo::geometry::cudf::detail::geometry_row_state_is_null;
  using cugeo::geometry::cudf::detail::geometry_row_state_valid;
  bool const expected_is_null[]{true, false, false};
  bool const expected_valid[]{false, true, true};
  for (std::size_t index = 0; index != 3; ++index) {
    assert(geometry_row_state_is_null(states[index]) ==
           expected_is_null[index]);
    assert(geometry_row_state_valid(states[index]) == expected_valid[index]);
  }
}

void metadata_mismatch_rolls_back_exactly() {
  using cugeo::geometry::cudf::detail::borrow_geometry_row_states;
  auto const point = facts(CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  for (int variant = 0; variant != 7; ++variant) {
    auto selected = view(CUGEO_GEOMETRY_CUDA_POINT);
    switch (variant) {
      case 0: selected.kind = CUGEO_GEOMETRY_CUDA_WKB; break;
      case 1: selected.provider += 1; break;
      case 2: selected.encoding += 1; break;
      case 3: selected.length += 1; break;
      case 4: selected.bytes += 1; break;
      case 5: selected.cuda_context = reinterpret_cast<CUcontext>(0x9990); break;
      case 6: selected.device_ordinal += 1; break;
    }
    reset(selected);
    assert(capture([&] {
      (void)borrow_geometry_row_states(point, kGeometry, kContext, 7, kStream,
                                       ops, failed, &fake);
    }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(fake.borrows == 1 && fake.releases == 1 && fake.callbacks == 0);
  }
}

void unsupported_families_never_reach_provider() {
  using cugeo::geometry::cudf::detail::borrow_geometry_row_states;
  for (auto candidate : {facts(CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON),
                         facts(CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING)}) {
    reset(view(CUGEO_GEOMETRY_CUDA_REGION));
    assert(capture([&] {
      (void)borrow_geometry_row_states(candidate, kGeometry, kContext, 7,
                                       kStream, ops, failed, &fake);
    }) == CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
    assert(fake.borrows == 0 && fake.releases == 0);
  }
}

void capacity_rejection_rolls_back_and_retries() {
  using cugeo::geometry::cudf::detail::borrow_geometry_row_states;
  reset(view(CUGEO_GEOMETRY_CUDA_POINT));
  fake.borrow_status = CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  assert(capture([&] {
    (void)borrow_geometry_row_states(facts(CUGEO_GEOMETRY_CUDF_FAMILY_POINT), kGeometry,
                                     kContext, 7, kStream, ops, failed, &fake);
  }) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  assert(fake.borrows == 1 && fake.releases == 0 && fake.callbacks == 0);
  fake.borrow_status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  auto retried = borrow_geometry_row_states(
      facts(CUGEO_GEOMETRY_CUDF_FAMILY_POINT), kGeometry, kContext, 7, kStream, ops, failed,
      &fake);
  assert(retried.lease->release() == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(fake.borrows == 2 && fake.releases == 1);
}

void release_failure_is_retryable_and_fail_closed() {
  using cugeo::geometry::cudf::detail::borrow_geometry_row_states;
  reset(view(CUGEO_GEOMETRY_CUDA_POINT));
  auto borrowed = borrow_geometry_row_states(
      facts(CUGEO_GEOMETRY_CUDF_FAMILY_POINT), kGeometry, kContext, 7, kStream, ops, failed,
      &fake);
  fake.release_status = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  assert(borrowed.lease->release() == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(borrowed.lease->live());
  assert(fake.releases == 1 && fake.callbacks == 1);
  fake.release_status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  assert(borrowed.lease->release() == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(!borrowed.lease->live());
  assert(fake.releases == 2 && fake.callbacks == 1);

  reset(view(CUGEO_GEOMETRY_CUDA_REGION));
  fake.view.length += 1;
  fake.release_status = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  assert(capture([&] {
    (void)borrow_geometry_row_states(facts(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON), kGeometry,
                                     kContext, 7, kStream, ops, failed, &fake);
  }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.borrows == 1 && fake.releases == 1 && fake.callbacks == 1);
}

void matched_release_callback_is_immutable() {
  using cugeo::geometry::cudf::detail::borrow_geometry_row_states;
  reset(view(CUGEO_GEOMETRY_CUDA_POINT));
  auto mutable_ops = ops;
  auto borrowed = borrow_geometry_row_states(
      facts(CUGEO_GEOMETRY_CUDF_FAMILY_POINT), kGeometry, kContext, 7, kStream,
      mutable_ops, failed, &fake);
  mutable_ops.release_row_states = wrong_release;
  assert(borrowed.lease->release() == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(fake.releases == 1);
}

void failure_must_not_publish_a_lease() {
  using cugeo::geometry::cudf::detail::borrow_geometry_row_states;
  reset(view(CUGEO_GEOMETRY_CUDA_POINT));
  fake.borrow_status = CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  fake.publish_on_failure = true;
  assert(capture([&] {
    (void)borrow_geometry_row_states(facts(CUGEO_GEOMETRY_CUDF_FAMILY_POINT), kGeometry,
                                     kContext, 7, kStream, ops, failed, &fake);
  }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.borrows == 1 && fake.releases == 1);
}

bool reject_allocation(void* state) noexcept
{
  assert(state == &fake);
  return false;
}

void allocation_failure_precedes_provider_borrow()
{
  using cugeo::geometry::cudf::detail::borrow_geometry_row_states;
  reset(view(CUGEO_GEOMETRY_CUDA_POINT));
  assert(capture([&] {
    (void)borrow_geometry_row_states(
        facts(CUGEO_GEOMETRY_CUDF_FAMILY_POINT), kGeometry, kContext, 7, kStream, ops,
        failed, &fake, reject_allocation, &fake);
  }) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
  assert(fake.borrows == 0 && fake.releases == 0 && fake.callbacks == 0);
}

void symbol_image_identity_is_exact()
{
  using cugeo::geometry::cudf::detail::CugeoGeometryCudaImageIdentity;
  using cugeo::geometry::cudf::detail::cugeo_geometry_cuda_symbols_share_image;
  int first{};
  int second{};
  auto const good = CugeoGeometryCudaImageIdentity{&first, "/opt/libcugeo_geometry_cuda.so"};
  assert(cugeo_geometry_cuda_symbols_share_image(good, good, good));
  assert(!cugeo_geometry_cuda_symbols_share_image(
      good, {&second, good.path}, good));
  assert(!cugeo_geometry_cuda_symbols_share_image(
      good, {good.base, "/tmp/interposed.so"}, good));
  assert(!cugeo_geometry_cuda_symbols_share_image(
      good, good, {&second, good.path}));
  assert(!cugeo_geometry_cuda_symbols_share_image(
      good, good, {good.base, "/tmp/dependency.so"}));
  assert(!cugeo_geometry_cuda_symbols_share_image({}, good, good));
}

}

int main() {
  point_polygon_and_zero_rows_reconcile();
  null_empty_nonempty_semantics_are_exact();
  metadata_mismatch_rolls_back_exactly();
  unsupported_families_never_reach_provider();
  capacity_rejection_rolls_back_and_retries();
  release_failure_is_retryable_and_fail_closed();
  matched_release_callback_is_immutable();
  failure_must_not_publish_a_lease();
  allocation_failure_precedes_provider_borrow();
  symbol_image_identity_is_exact();
  literal_region_filter_is_typed_and_reconciled();
}

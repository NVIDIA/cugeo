// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_knn_candidates.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/type_checks.hpp>

#include <algorithm>
#include <limits>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

// The sort keys' policies, static const so that every value libcudf reads
// from them is the one written here, whenever it reads them. Keys: query,
// distance (NULL after every distance), geometry key, frame position.
std::vector<::cudf::order> const& key_order() {
  static std::vector<::cudf::order> const policy(4, ::cudf::order::ASCENDING);
  return policy;
}

std::vector<::cudf::null_order> const& key_nulls() {
  static std::vector<::cudf::null_order> const policy{
      ::cudf::null_order::BEFORE, ::cudf::null_order::AFTER, ::cudf::null_order::BEFORE,
      ::cudf::null_order::BEFORE};
  return policy;
}

bool has_layout(::cudf::table_view const& tile) {
  using ::cudf::type_id;
  static constexpr type_id kLayout[] = {type_id::INT32, type_id::FLOAT64, type_id::UINT64,
                                        type_id::UINT64};
  if (tile.num_columns() < 4) return false;
  for (::cudf::size_type column = 0; column < 4; ++column) {
    if (tile.column(column).type().id() != kLayout[column]) return false;
  }
  return !tile.column(KnnCandidates::kQuery).has_nulls() &&
         !tile.column(KnnCandidates::kFrame).has_nulls();
}

std::unique_ptr<::cudf::column> gather_one(::cudf::column_view values, ::cudf::column_view map,
                                         ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr) {
  auto gathered = cudf_compat::gather(::cudf::table_view{{values}}, map,
                                      ::cudf::out_of_bounds_policy::DONT_CHECK,
                                      ::cudf::negative_index_policy::NOT_ALLOWED, stream, mr, mr);
  return std::move(gathered->release().front());
}

// Under rank_absent_last, the geometry key: the geometry row of a non-NULL
// distance, else 0 for an absent target and 1 for a present one, so that the
// NULL-distance rows order by their class, then frame position alone.
std::unique_ptr<::cudf::column> ranked_geometry(::cudf::column_view distance,
                                              ::cudf::column_view geometry,
                                              ::cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr) {
  auto const ranked = ::cudf::is_valid(distance, stream, mr);
  auto const present = ::cudf::is_valid(geometry, stream, mr);
  auto const absent_first = ::cudf::cast(present->view(), ::cudf::data_type{::cudf::type_id::UINT64},
                                       stream, mr);
  return ::cudf::copy_if_else(geometry, absent_first->view(), ranked->view(), stream, mr);
}

}

std::unique_ptr<::cudf::column> KnnCandidates::merge(::cudf::table_view const& tile,
                                                   ::cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr) {
  if (!has_layout(tile) ||
      (retained_ != nullptr && !::cudf::have_same_types(retained_->view(), tile))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN candidate tile layout");
  }
  auto const held = retained_ == nullptr ? ::cudf::size_type{0} : retained_->num_rows();
  if (std::int64_t{held} + tile.num_rows() > std::numeric_limits<::cudf::size_type>::max()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "KNN candidates past 2^31 - 1 rows");
  }
  ::cudf::numeric_scalar<::cudf::size_type> const first{0, true, stream, mr};
  if (retained_ != nullptr && (tile.num_rows() == 0 || k_ == 0)) {
    return ::cudf::sequence(held, first, stream, mr);
  }
  auto const none = ::cudf::column_view{::cudf::data_type{::cudf::type_id::INT32}, 0, nullptr, nullptr, 0};
  if (tile.num_rows() == 0 || k_ == 0) {
    retained_ = cudf_compat::gather(tile, none, ::cudf::out_of_bounds_policy::DONT_CHECK,
                                    ::cudf::negative_index_policy::NOT_ALLOWED, stream, mr, mr);
    return ::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32});
  }
  std::unique_ptr<::cudf::table> staged_owner;
  auto staged = tile;
  if (held != 0) {
    staged_owner =
        ::cudf::concatenate(std::vector<::cudf::table_view>{retained_->view(), tile}, stream, mr);
    staged = staged_owner->view();
  }
  auto const rows = staged.num_rows();
  auto const distance = staged.column(kDistance);
  std::unique_ptr<::cudf::column> geometry_key;
  if (rank_absent_last_) {
    geometry_key = ranked_geometry(distance, staged.column(kGeometry), stream, mr);
  }
  auto const order = cudf_compat::sorted_order(
      ::cudf::table_view{{staged.column(kQuery), distance,
                        geometry_key != nullptr ? geometry_key->view() : staged.column(kGeometry),
                        staged.column(kFrame)}},
      key_order(), key_nulls(), stream, mr, mr);
  // A row's rank is its sorted position minus its query's first one.
  auto const queries = gather_one(staged.column(kQuery), order->view(), stream, mr);
  auto const starts = cudf_compat::ascending_lower_bound(
      ::cudf::table_view{{queries->view()}}, ::cudf::table_view{{queries->view()}},
      ::cudf::null_order::AFTER, stream, mr);
  auto const positions = ::cudf::sequence(rows, first, stream, mr);
  auto const rank =
      ::cudf::binary_operation(positions->view(), starts->view(), ::cudf::binary_operator::SUB,
                             ::cudf::data_type{::cudf::type_id::INT32}, stream, mr);
  ::cudf::numeric_scalar<::cudf::size_type> const limit{
      static_cast<::cudf::size_type>(
          std::min<std::uint64_t>(k_, std::numeric_limits<::cudf::size_type>::max())),
      true, stream, mr};
  auto keep = ::cudf::binary_operation(rank->view(), limit, ::cudf::binary_operator::LESS,
                                     ::cudf::data_type{::cudf::type_id::BOOL8}, stream, mr);
  if (!rank_absent_last_) {
    // NULL distances sort after a query's other rows, so dropping them
    // leaves every other row's rank as it is.
    auto const valid = ::cudf::is_valid(distance, stream, mr);
    auto const eligible = gather_one(valid->view(), order->view(), stream, mr);
    keep = ::cudf::binary_operation(keep->view(), eligible->view(),
                                  ::cudf::binary_operator::LOGICAL_AND,
                                  ::cudf::data_type{::cudf::type_id::BOOL8}, stream, mr);
  }
  auto selected =
      cudf_compat::apply_retention_mask(::cudf::table_view{{order->view()}}, keep->view(), stream, mr);
  retained_ = cudf_compat::gather(staged, selected->get_column(0).view(),
                                  ::cudf::out_of_bounds_policy::DONT_CHECK,
                                  ::cudf::negative_index_policy::NOT_ALLOWED, stream, mr, mr);
  return std::move(selected->release().front());
}

::cudf::table_view KnnCandidates::view() const {
  return retained_ == nullptr ? ::cudf::table_view{} : retained_->view();
}

std::unique_ptr<::cudf::table> KnnCandidates::release() noexcept { return std::move(retained_); }

}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "stage_plan/stage_aggregate.hpp"

#include "api_boundary.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_exact_sums.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "streamed_merge.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/scalar/scalar.hpp>

#include <algorithm>
#include <string>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

::cudf::data_type decimal128(std::int32_t scale) {
  return ::cudf::data_type{::cudf::type_id::DECIMAL128, -scale};
}

::cudf::data_type int64() { return ::cudf::data_type{::cudf::type_id::INT64}; }

// A column of a side table entry (Float64 digits or NUMERIC parts), not a
// running state column.
bool exact_role(AggregateState::PartialRole role) {
  using Role = AggregateState::PartialRole;
  return role == Role::kFloatBin || role == Role::kFloatDigit || role == Role::kNumericScale ||
         role == Role::kNumericLow || role == Role::kNumericHigh ||
         role == Role::kNumericExtreme;
}

}

std::unique_ptr<::cudf::column> grouping_column(Env& env, ValueType const& type,
                                              ::cudf::column_view key) {
  switch (type.logical) {
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: return float64_keys(env, key);
    case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC: return numeric_group_keys(key, env.stream, env.mr).first;
    default: return nullptr;
  }
}

::cudf::size_type AggregateState::key_columns() const noexcept {
  if (keyless_) return 1;
  auto const unlabelled = std::count(labelled_.begin(), labelled_.end(), false);
  return static_cast<::cudf::size_type>(unlabelled + (dictionary_ != nullptr ? 1 : 0));
}

std::vector<AggregateState::PartialColumn> AggregateState::partial_layout() const {
  // An ORDERED state is a fold in input order: partial states never combine.
  if (ordered_) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ordered aggregate partial merge");
  auto const& value = plan_.relations()[relation_];
  std::vector<PartialColumn> layout;
  for (std::size_t i = 0; i < value.aggregate_count; ++i) {
    auto const& spec = plan_.aggregates()[value.first_aggregate + i];
    auto const& argument = spec.argument;
    switch (spec.kind) {
      case AggregateKind::kCountRows:
      case AggregateKind::kCountValid:
        layout.push_back({i, PartialRole::kCount, int64()});
        break;
      case AggregateKind::kSum:
      case AggregateKind::kAverage:
        if (argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
          layout.push_back({i, PartialRole::kSumCount, int64()});
          layout.push_back({i, PartialRole::kFloatBin, ::cudf::data_type{::cudf::type_id::INT32}});
          layout.push_back({i, PartialRole::kFloatDigit, decimal128(0)});
          break;
        }
        if (argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
          layout.push_back({i, PartialRole::kSumCount, int64()});
          layout.push_back(
              {i, PartialRole::kNumericScale, ::cudf::data_type{::cudf::type_id::INT32}});
          layout.push_back({i, PartialRole::kNumericLow, decimal128(0)});
          layout.push_back({i, PartialRole::kNumericHigh, decimal128(0)});
          break;
        }
        layout.push_back(
            {i, PartialRole::kSum,
             decimal128(argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL ? argument.scale : 0)});
        if (wide_decimal(argument)) {
          layout.push_back({i, PartialRole::kSumHigh, decimal128(argument.scale)});
        }
        layout.push_back({i, PartialRole::kSumCount, int64()});
        if (spec.kind == AggregateKind::kAverage && argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION) {
          layout.push_back({i, PartialRole::kDays, decimal128(0)});
        }
        break;
      case AggregateKind::kMin:
      case AggregateKind::kMax:
        if (argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
          layout.push_back(
              {i, PartialRole::kNumericScale, ::cudf::data_type{::cudf::type_id::INT32}});
          layout.push_back({i, PartialRole::kNumericExtreme, decimal128(0)});
          break;
        }
        layout.push_back({i, PartialRole::kExtreme,
                          argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 ? int64()
                                                                 : physical_type(argument)});
        break;
      case AggregateKind::kCollect:
        // No fused region merges bounds.
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partial state of an ST_Collect aggregate");
      case AggregateKind::kUnion:
        // Its members are kept, not reduced: no partial state carries them.
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partial state of an ST_Union aggregate");
    }
  }
  if (static_cast<std::size_t>(std::count_if(layout.begin(), layout.end(),
                                             [](PartialColumn const& column) {
                                               return !exact_role(column.role);
                                             })) +
          static_cast<std::size_t>(std::count_if(
              key_scale_.begin(), key_scale_.end(),
              [](std::size_t state) { return state != kNoExact; })) !=
      states_.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "aggregate partial layout");
  }
  return layout;
}

std::vector<std::unique_ptr<::cudf::column>> AggregateState::key_values(Env& env,
                                                                     Frame const& rows) const {
  auto const& value = plan_.relations()[relation_];
  std::vector<std::unique_ptr<::cudf::column>> keys;
  for (std::size_t i = 0; i < value.item_count; ++i) {
    auto const column = evaluate(env, plan_.items()[value.first_item + i], rows);
    std::shared_ptr<::cudf::column> hold;
    auto const view = as_column(env, column, rows.rows, hold);
    keys.push_back(std::make_unique<::cudf::column>(view, env.stream, env.mr));
  }
  return keys;
}

void AggregateState::add_count(std::uint64_t count) {
  if (!keyless_ || ordered_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "aggregate count of a keyed or ordered state");
  }
  counted_ = checked_signed_count_merge(counted_, count, "count");
  counts_held_ = true;
}

void AggregateState::merge_counts(Env& env) {
  if (!counts_held_) return;
  auto const total = constant_column(::cudf::data_type{::cudf::type_id::INT64}, counted_, 1,
                                     env.stream, env.mr);
  std::vector<::cudf::column_view> const states(partial_layout().size(), total->view());
  merge_partials(env, {}, ::cudf::table_view{states});
  counted_ = 0;
  counts_held_ = false;
}

void AggregateState::merge_partials(Env& env, std::vector<::cudf::column_view> const& keys,
                                    ::cudf::table_view states) {
  if (auto* hooks = stage_runtime_test_hooks(); hooks != nullptr) ++hooks->aggregate_partial_merges;
  auto const& value = plan_.relations()[relation_];
  // Without state columns (an AGGREGATE of keys only), the keys carry the
  // row count.
  auto const rows = states.num_columns() != 0 ? states.num_rows()
                    : keys.empty()            ? ::cudf::size_type{0}
                                              : keys.front().size();
  auto const layout = partial_layout();
  if (dictionary_ != nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "aggregate partials over labelled keys");
  }
  if (keys.size() != value.item_count ||
      static_cast<std::size_t>(states.num_columns()) != layout.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "aggregate partial arity");
  }
  std::vector<std::unique_ptr<::cudf::column>> key_owned;
  std::vector<std::unique_ptr<::cudf::column>> key_scales;
  if (keyless_) {
    ::cudf::numeric_scalar<std::int32_t> zero{0, true, env.stream, env.mr};
    key_owned.push_back(::cudf::make_column_from_scalar(zero, rows, env.stream, env.mr));
  }
  for (std::size_t i = 0; i < keys.size(); ++i) {
    auto const expression = plan_.items()[value.first_item + i];
    auto const& type = plan_.expressions()[expression].type;
    if (keys[i].size() != rows || keys[i].type() != physical_type(type)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "aggregate partial key");
    }
    // Float64 keys group by their total-order keys and NUMERIC keys by their
    // canonical text (keeping the display scale), as accumulate() does.
    if (type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
      auto [canonical, display] = numeric_group_keys(keys[i], env.stream, env.mr);
      key_owned.push_back(std::move(canonical));
      key_scales.push_back(std::move(display));
      continue;
    }
    key_owned.push_back(type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                            ? float64_keys(env, keys[i])
                            : std::make_unique<::cudf::column>(keys[i], env.stream, env.mr));
  }
  std::vector<::cudf::column_view> key_views;
  for (auto const& key : key_owned) key_views.push_back(key->view());
  auto columns = key_views;
  // Per exact slot: the keys then its bin and digit columns.
  std::vector<std::vector<::cudf::column_view>> exact_rows(exact_.size());
  for (std::size_t i = 0; i < layout.size(); ++i) {
    auto const state = states.column(static_cast<::cudf::size_type>(i));
    auto const nullable = layout[i].role == PartialRole::kExtreme ||
                          layout[i].role == PartialRole::kFloatBin ||
                          layout[i].role == PartialRole::kNumericScale;
    if (state.type() != layout[i].type || (!nullable && state.has_nulls())) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "aggregate partial state " + std::to_string(i));
    }
    if (exact_role(layout[i].role)) {
      auto& entry = exact_rows[exact_slot_[layout[i].aggregate]];
      if (entry.empty()) entry = key_views;
      entry.push_back(state);
      continue;
    }
    columns.push_back(state);
  }
  // The NUMERIC keys' display scales follow every aggregate's states.
  for (auto const& scales : key_scales) columns.push_back(scales->view());
  if (rows == 0) return;
  // The rows grouped first, so the spool holds one row per group per add;
  // then held in every spool or (out of device memory) in none.
  auto part = own_.with_room(env, [&] {
    Chunk out;
    out.states = merged(env, ::cudf::table_view{columns});
    out.digits.resize(exact_.size());
    out.families.resize(value.aggregate_count);
    for (std::size_t slot = 0; slot < exact_rows.size(); ++slot) {
      if (!exact_rows[slot].empty()) {
        out.digits[slot] = digit_rows(env, ::cudf::table_view{exact_rows[slot]});
      }
    }
    return out;
  });
  auto const bytes = commit(env, part, own_, nullptr);
  own_.relieve(env, bytes);
}

}

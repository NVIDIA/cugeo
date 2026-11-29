// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the finalization of the generic AGGREGATE state (see
// stage_aggregate.hpp): each aggregate's result from its merged state
// columns and exact Float64 side tables. Does not own accumulating or
// merging the state (stage_aggregate.cpp).

#include "stage_plan/stage_aggregate.hpp"

#include "cuda_failure.hpp"
#include "exact_aggregate_arithmetic.hpp"
#include "grouped_spatial_average_kernels.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_exact_float8.hpp"
#include "stage_plan/stage_exact_sums.hpp"
#include "stage_plan/stage_geometry_rows.hpp"
#include "stage_plan/stage_member_grouping.hpp"
#include "stage_plan/stage_ordered_float8.hpp"
#include "stage_plan/stage_geometry_aggregate.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "text_offsets.hpp"

#include <cugeo/geometry/cudf_interop/runtime/identity.hpp>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <array>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ColumnPtr = std::unique_ptr<::cudf::column>;

// Host Numeric text (exact scale) -> STRING column. The fence precedes the
// return: pageable host sources must not be freed before the copy engine read
// them (see grouped_spatial_aggregate.cpp strings_from_host).
ColumnPtr strings_from_host(Env& env, std::vector<std::string> const& values,
                            std::vector<bool> const& valid) {
  auto const rows = static_cast<::cudf::size_type>(values.size());
  std::vector<std::int64_t> offsets(values.size() + 1, 0);
  std::string chars;
  for (std::size_t row = 0; row < values.size(); ++row) {
    if (valid[row]) chars.append(values[row]);
    offsets[row + 1] = static_cast<std::int64_t>(chars.size());
  }
  auto const wide =
      text_offsets_width(static_cast<std::int64_t>(chars.size())) == ::cudf::type_id::INT64;
  std::vector<std::int32_t> narrow;
  if (!wide) narrow.assign(offsets.begin(), offsets.end());
  std::vector<::cudf::bitmask_type> words(
      ::cudf::bitmask_allocation_size_bytes(rows) / sizeof(::cudf::bitmask_type), 0);
  ::cudf::size_type nulls{};
  for (std::size_t row = 0; row < values.size(); ++row) {
    if (valid[row]) {
      words[row / 32] |= ::cudf::bitmask_type{1} << (row % 32);
    } else {
      ++nulls;
    }
  }
  auto offsets_column = ::cudf::make_fixed_width_column(
      ::cudf::data_type{wide ? ::cudf::type_id::INT64 : ::cudf::type_id::INT32}, rows + 1,
      ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  rmm::device_buffer char_buffer{chars.size(), env.stream, env.mr};
  rmm::device_buffer mask{words.size() * sizeof(::cudf::bitmask_type), env.stream, env.mr};
  auto uploaded = cudaSuccess;
  auto upload = [&](void* output, void const* input, std::size_t bytes) {
    if (uploaded == cudaSuccess && bytes != 0) {
      uploaded =
          cudaMemcpyAsync(output, input, bytes, cudaMemcpyHostToDevice, env.stream.get());
    }
  };
  if (wide) {
    upload(offsets_column->mutable_view().head<void>(), offsets.data(),
           offsets.size() * sizeof(std::int64_t));
  } else {
    upload(offsets_column->mutable_view().head<void>(), narrow.data(),
           narrow.size() * sizeof(std::int32_t));
  }
  upload(char_buffer.data(), chars.data(), chars.size());
  upload(mask.data(), words.data(), mask.size());
  auto const fenced = cudaStreamSynchronize(env.stream.get());
  require_cuda(uploaded, "upload aggregate Numeric text");
  require_cuda(fenced, "complete aggregate Numeric text upload");
  return ::cudf::make_strings_column(rows, std::move(offsets_column), std::move(char_buffer),
                                   nulls, nulls == 0 ? rmm::device_buffer{0, env.stream,
                                                                          env.mr}
                                                     : std::move(mask));
}

// Validity from count > 0.
std::pair<rmm::device_buffer, ::cudf::size_type> present_groups(Env& env,
                                                              ::cudf::column_view counts) {
  auto const zero = env.valid_scalar(::cudf::data_type{::cudf::type_id::INT64}, 0);
  auto present = binary_with_scalar(env, counts, *zero, false, ::cudf::binary_operator::GREATER,
                                    ::cudf::data_type{::cudf::type_id::BOOL8});
  auto [mask, nulls] = ::cudf::bools_to_mask(present->view(), env.stream, env.mr);
  return {std::move(*mask), nulls};
}

ColumnPtr with_mask(ColumnPtr column, std::pair<rmm::device_buffer, ::cudf::size_type> mask) {
  if (mask.second != 0) {
    column->set_null_mask(std::move(mask.first), mask.second);
  } else if (column->nullable()) {
    column->set_null_mask(rmm::device_buffer{}, 0);
  }
  return column;
}

// Narrows an exact Decimal128(0) sum to Int64 (SUM(int4) -> int8, SUM of
// Durations), raising `out_of_range` with `subject` instead of wrapping.
// `scale` is the factor that takes a value to the domain whose Int64 range
// bounds it: 1, or 1000 for a millisecond Duration, whose sum must also be a
// PostgreSQL (microsecond) interval.
ColumnPtr narrow_to_int64(Env& env, ::cudf::column_view sums, ::cudf::column_view counts,
                          ::cudf::data_type output, cugeo_geometry_cudf_status out_of_range,
                          char const* subject, std::int64_t scale = 1) {
  if (sums.size() != 0) {
    auto const [low, high] = ::cudf::minmax(sums, env.stream, env.mr);
    auto const lo = static_cast<::cudf::fixed_point_scalar<numeric::decimal128> const&>(*low)
                        .value(env.stream);
    auto const hi = static_cast<::cudf::fixed_point_scalar<numeric::decimal128> const&>(*high)
                        .value(env.stream);
    if (lo < __int128_t{std::numeric_limits<std::int64_t>::min() / scale} ||
        hi > __int128_t{std::numeric_limits<std::int64_t>::max() / scale}) {
      throw StatusError(out_of_range, subject);
    }
  }
  auto narrowed =
      ::cudf::cast(sums, ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr);
  if (output.id() != ::cudf::type_id::INT64) {
    auto contents = narrowed->release();
    narrowed = std::make_unique<::cudf::column>(output, sums.size(), std::move(*contents.data),
                                              rmm::device_buffer{0, env.stream, env.mr}, 0);
  }
  return with_mask(std::move(narrowed), present_groups(env, counts));
}

// Each group's box labelled with its members' SRID (`high`, `low`: their
// greatest and least, NULL for no present member). A group whose members
// differ in SRID raises PostGIS's ST_Collect error (CUGEO_GEOMETRY_CUDF_MIXED_SRID). A
// group whose members are all EMPTY takes their collection (`empty_members`).
Column collected_bounds(Env& env, std::array<::cudf::column_view, 4> const& box,
                        ::cudf::column_view high, ::cudf::column_view low, std::uint32_t families,
                        ::cudf::size_type groups,
                        std::function<Column()> const& empty_members = {}) {
  if (auto const mixed = values_internal::differing_labels(env, low, high)) {
    throw aggregate_mixed_srid_error("LWGEOM_collect_garray", families, *mixed);
  }
  auto boxes = box_geometry(env, box, high, groups);
  if (box[0].null_count() == high.null_count()) return boxes;
  if (!empty_members) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "missing EMPTY collection state");
  auto empty = empty_members();
  auto absent = ::cudf::is_null(box[0], env.stream, env.mr);
  auto sources = ::cudf::cast(absent->view(), ::cudf::data_type{::cudf::type_id::UINT32},
                            env.stream, env.mr);
  auto const source_of = sources->view();
  auto rows = dense_row_ids(env, 0, groups);
  std::vector<cugeo_geometry_cuda_geometry*> const parts{boxes.geometry.handle, empty.geometry.handle};
  auto const identity = gathered_identity(
      env, parts, cugeo::geometry::cudf_interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 0),
      "collected envelopes of different SRIDs", true);
  auto geometry = gather_geometry_rows(env, parts, rows->view(), &source_of, identity, false);
  auto const info = values_internal::inspected_geometry(
      env, geometry.get(), "inspect collected envelopes");
  auto result = values_internal::publish_positional_geometry(
      env, std::move(geometry), info, identity, groups);
  result.geometry.unconstrained_labels = true;
  return result;
}

}

Frame AggregateState::finalize(Env& env, ::cudf::table_view groups_in,
                               std::vector<::cudf::table_view> const& exact, Owner const& owner) {
  if (dictionary_ != nullptr) dictionary_->collapse(env);
  auto const& value = plan_.relations()[relation_];
  auto const fields = plan_.fields_of(relation_);
  auto const key_count = key_columns();
  // Each output is a new column, a new geometry column; or, moved out of the
  // owned groups once nothing can fail, a state column (with a validity
  // mask); or a labelled key: dictionary column `label` gathered lazily
  // through the labels.
  struct Output final {
    ColumnPtr made;
    std::size_t state{};
    std::optional<std::pair<rmm::device_buffer, ::cudf::size_type>> mask;
    std::optional<Column> geometry;
    std::size_t label{kNoExact};
  };
  std::vector<Output> outputs;
  auto const make = [&](ColumnPtr column) {
    outputs.push_back({std::move(column), 0, std::nullopt, std::nullopt});
  };
  // Geometry members are assembled by their aggregate; targets are the groups' keys.
  // Every read of the collection is ST_Area(ST_ConvexHull(·)) and every
  // member an XY Point (one dimension, so no dimension error): its kept Point
  // rows travel as lists in every part, and the reading stage computes each
  // group's area from them for the rows that reach it.
  auto const hull_lists = [&](std::size_t aggregate) {
    auto const& spec = plan_.aggregates()[value.first_aggregate + aggregate];
    auto const slot = exact_slot_[aggregate];
    return spec.kind == AggregateKind::kCollect && spec.collect_planar &&
           slot != kNoExact && side_merge_[slot] == kHull && !side_held_[complete_slot_[aggregate]];
  };
  auto const unioned = [&](std::size_t aggregate, ::cudf::table_view members,
                           ::cudf::table_view targets, ::cudf::size_type count,
                           ::cudf::column_view const* dimension_errors = nullptr) {
    auto geometry = aggregate_geometry_groups(env, relation_, members, key_count, targets, count,
                                    families_[aggregate],
                                    plan_.aggregates()[value.first_aggregate + aggregate].kind ==
                                        AggregateKind::kCollect);
    if (dimension_errors != nullptr) {
      geometry = with_column_error(env, std::move(geometry), *dimension_errors,
          StatusError(CUGEO_GEOMETRY_CUDF_GEOMETRY_EVALUATION_FAILED, "ST_Collect: mixed dimension geometries"));
    }
    outputs.push_back({nullptr, 0, std::nullopt, std::move(geometry)});
  };
  ::cudf::size_type groups{};
  auto const none = groups_in.num_columns() == 0;
  if (none) {
    // No input row: a keyless aggregate is still exactly one row (COUNT 0,
    // every other aggregate NULL); a grouped aggregate has no group.
    groups = keyless_ ? 1 : 0;
    for (std::size_t i = 0; i < value.item_count; ++i) {
      make(::cudf::make_empty_column(physical_type(fields[i].type)));
    }
    for (std::size_t i = 0; i < value.aggregate_count; ++i) {
      auto const& spec = plan_.aggregates()[value.first_aggregate + i];
      if (spec.kind == AggregateKind::kCollect && spec.collect_bounds) {
        auto const nulls = ::cudf::make_fixed_width_column(
            ::cudf::data_type{::cudf::type_id::FLOAT64}, groups, ::cudf::mask_state::ALL_NULL,
            env.stream, env.mr);
        auto const labels = ::cudf::make_fixed_width_column(
            ::cudf::data_type{::cudf::type_id::INT32}, groups, ::cudf::mask_state::ALL_NULL,
            env.stream, env.mr);
        auto const box = nulls->view();
        outputs.push_back({nullptr, 0, std::nullopt,
                           collected_bounds(env, {box, box, box, box}, labels->view(),
                                            labels->view(), families_[i], groups)});
        continue;
      }
      if (hull_lists(i)) {
        make(hull_member_lists(env, ::cudf::table_view{}, key_count, ::cudf::table_view{}, groups,
                               families_[i], std::nullopt));
        continue;
      }
      if (spec.kind == AggregateKind::kUnion || spec.kind == AggregateKind::kCollect) {
        unioned(i, ::cudf::table_view{}, ::cudf::table_view{}, groups);
        continue;
      }
      auto const type = physical_type(spec.result);
      if (spec.kind == AggregateKind::kCountRows ||
          spec.kind == AggregateKind::kCountValid) {
        make(constant_column(::cudf::data_type{::cudf::type_id::INT64}, 0, groups, env.stream,
                             env.mr));
      } else if (type.id() == ::cudf::type_id::STRING) {
        make(strings_from_host(env, std::vector<std::string>(groups),
                               std::vector<bool>(groups, false)));
      } else {
        make(::cudf::make_fixed_width_column(type, groups, ::cudf::mask_state::ALL_NULL, env.stream,
                                           env.mr));
      }
    }
  } else {
    // Each exact side row's running group, before the keys are released.
    std::vector<ColumnPtr> exact_labels_of(exact.size());
    {
      std::vector<::cudf::column_view> running_keys;
      for (::cudf::size_type i = 0; i < key_count; ++i) {
        running_keys.push_back(groups_in.column(i));
      }
      for (std::size_t slot = 0; slot < exact.size(); ++slot) {
        if (exact[slot].num_columns() == 0 || side_merge_[slot] >= kKeep) continue;
        std::vector<::cudf::column_view> side_keys;
        for (::cudf::size_type i = 0; i < key_count; ++i) {
          side_keys.push_back(exact[slot].column(i));
        }
        exact_labels_of[slot] = equal_row_labels(env, ::cudf::table_view{side_keys},
                                                 ::cudf::table_view{running_keys},
                                                 "exact Float8 group labels");
      }
    }
    // A side table's rows after the keys (the bin, then `values` value
    // columns; empty ones when the table has no row) and their labels.
    auto const empty_labels = ::cudf::make_empty_column(::cudf::type_id::INT32);
    std::vector<std::unique_ptr<::cudf::table>> empty_sides;
    auto const side = [&](std::size_t aggregate, ::cudf::size_type values) {
      auto const slot = exact_slot_[aggregate];
      if (exact[slot].num_columns() == 0) {
        std::vector<ColumnPtr> columns;
        columns.push_back(::cudf::make_empty_column(::cudf::type_id::INT32));
        for (::cudf::size_type i = 0; i < values; ++i) {
          columns.push_back(::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::DECIMAL128, 0}));
        }
        empty_sides.push_back(std::make_unique<::cudf::table>(std::move(columns)));
        return std::pair{empty_labels->view(), empty_sides.back()->view()};
      }
      std::vector<::cudf::column_view> columns;
      for (::cudf::size_type i = key_count; i < exact[slot].num_columns(); ++i) {
        columns.push_back(exact[slot].column(i));
      }
      if (static_cast<::cudf::size_type>(columns.size()) != values + 1) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "aggregate side table layout");
      }
      return std::pair{exact_labels_of[slot]->view(), ::cudf::table_view{columns}};
    };
    // A NUMERIC SUM/AVG, exact at the group's largest display scale.
    auto const numeric_result = [&](std::size_t aggregate, ::cudf::column_view counts,
                                    bool average) {
      auto const [labels, rows] = side(aggregate, 2);
      return numeric_side_sums(labels, rows, counts, average, env.stream, env.mr);
    };
    // A Float64 SUM/AVG: the exact sum rounded once (stage_exact_float8.hpp).
    auto const exact_result = [&](std::size_t aggregate, ::cudf::column_view counts,
                                  bool average) {
      auto const [labels, digits] = side(aggregate, 1);
      auto result = finalize_exact_float8(labels, digits, counts, average, env.stream, env.mr);
      if (result.overflow) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: overflow");
      }
      return with_mask(std::move(result.values), present_groups(env, counts));
    };
    // A collection's members as aggregate_geometry_groups reads them: a
    // hull-reduced collection's kept Point rows as EWKB, then its complete
    // members.
    std::vector<std::unique_ptr<::cudf::table>> held;
    auto const members_of = [&](std::size_t aggregate) -> ::cudf::table_view {
      auto const slot = exact_slot_[aggregate];
      if (side_merge_[slot] != kHull) return exact[slot];
      std::vector<::cudf::table_view> parts;
      if (exact[slot].num_columns() != 0 && exact[slot].num_rows() != 0) {
        held.push_back(hull_member_wkb(env, relation_, exact[slot], key_count));
        parts.push_back(held.back()->view());
      }
      auto const complete = exact[complete_slot_[aggregate]];
      if (complete.num_columns() != 0 && complete.num_rows() != 0) parts.push_back(complete);
      if (parts.size() < 2) return parts.empty() ? ::cudf::table_view{} : parts.front();
      held.push_back(::cudf::concatenate(parts, env.stream, env.mr));
      return held.back()->view();
    };
    groups = groups_in.num_rows();
    if (!keyless_) {
      // The state keys: the labels, then the other keys in key order.
      auto position = static_cast<::cudf::size_type>(dictionary_ != nullptr ? 1 : 0);
      std::size_t label = 0;
      for (std::size_t i = 0; i < value.item_count; ++i) {
        if (labelled_[i]) {
          outputs.push_back({nullptr, 0, std::nullopt, std::nullopt, label++});
          continue;
        }
        auto const column = static_cast<std::size_t>(position);
        auto const key = groups_in.column(position++);
        if (fields[i].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
          make(float64_from_keys(env, key));
        } else if (key_scale_[i] != kNoExact) {
          // The group's largest display scale prints its NUMERIC key.
          make(numeric_key_display(
              key, groups_in.column(key_count + static_cast<::cudf::size_type>(key_scale_[i])),
              env.stream, env.mr));
        } else {
          outputs.push_back({nullptr, column, std::nullopt, std::nullopt});
        }
      }
    }
    auto cursor = static_cast<std::size_t>(key_count);
    // The next state column, and its position.
    auto take = [&]() -> ::cudf::column_view {
      return groups_in.column(static_cast<::cudf::size_type>(cursor++));
    };
    auto const moved = [&](std::optional<std::pair<rmm::device_buffer, ::cudf::size_type>> mask) {
      outputs.push_back({nullptr, cursor - 1, std::move(mask), std::nullopt});
    };
    for (std::size_t i = 0; i < value.aggregate_count; ++i) {
      auto const& spec = plan_.aggregates()[value.first_aggregate + i];
      if (spec.kind == AggregateKind::kCollect && spec.collect_bounds) {
        std::array<ColumnPtr, 4> ordinates;
        std::array<::cudf::column_view, 4> box;
        for (std::size_t k = 0; k < box.size(); ++k) {
          ordinates[k] = float64_from_bound_keys(env, take());
          box[k] = ordinates[k]->view();
        }
        auto const high = take();
        auto const low = take();
        auto const empties = [&] {
          return aggregate_geometry_groups(
              env, relation_, exact[exact_slot_[i]], key_count,
              leading(groups_in, static_cast<std::size_t>(key_count)), groups,
              families_[i], true);
        };
        outputs.push_back({nullptr, 0, std::nullopt,
                           collected_bounds(env, box, high, low, families_[i], groups, empties)});
        continue;
      }
      if (hull_lists(i)) {
        static_cast<void>(take());
        static_cast<void>(take());
        make(hull_member_lists(env, exact[exact_slot_[i]], key_count,
                               leading(groups_in, static_cast<std::size_t>(key_count)), groups,
                               families_[i], side_labels_[exact_slot_[i]].srid));
        continue;
      }
      if (spec.kind == AggregateKind::kCollect && spec.collect_planar) {
        auto const minimum = take();
        auto const maximum = take();
        auto mismatch = ::cudf::binary_operation(minimum, maximum, ::cudf::binary_operator::NOT_EQUAL,
            ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
        auto const errors = mismatch->view();
        unioned(i, members_of(i), leading(groups_in, static_cast<std::size_t>(key_count)), groups,
                &errors);
        continue;
      }
      if (spec.kind == AggregateKind::kUnion || spec.kind == AggregateKind::kCollect) {
        unioned(i, members_of(i), leading(groups_in, static_cast<std::size_t>(key_count)), groups);
        continue;
      }
      auto const result_type = physical_type(spec.result);
      switch (spec.kind) {
        case AggregateKind::kCountRows:
        case AggregateKind::kCountValid:
          static_cast<void>(take());
          moved(std::nullopt);
          break;
        case AggregateKind::kSum: {
          if (spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
            auto const counts = take();
            make(exact_result(i, counts, false));
            break;
          }
          if (spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
            auto const counts = take();
            make(numeric_result(i, counts, false));
            break;
          }
          auto const sums = take();
          auto const sums_at = cursor - 1;
          if (wide_decimal(spec.argument)) {
            auto const high = take();
            auto const counts = take();
            make(with_mask(wide_sums(sums, high, env.stream, env.mr),
                           present_groups(env, counts)));
            break;
          }
          auto const counts = take();
          if (spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ||
              spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION) {
            auto const millisecond = spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION &&
                                     spec.argument.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
            auto const integer = spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32;
            make(narrow_to_int64(env, sums, counts, result_type,
                                 integer ? CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE
                                         : CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE,
                                 integer ? "bigint out of range" : "interval out of range",
                                 millisecond ? 1000 : 1));
          } else {
            // Int64 -> Decimal(38,0), Decimal(p,s) -> Decimal(38,s): exact.
            outputs.push_back({nullptr, sums_at, present_groups(env, counts), std::nullopt});
          }
          break;
        }
        case AggregateKind::kAverage: {
          if (spec.ordered) {
            auto const counts = take();
            auto const sums = take();
            static_cast<void>(take());  // Sxx: AVG does not read it
            make(ordered_float8_average(counts, sums, env.stream, env.mr));
            break;
          }
          if (spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
            auto const counts = take();
            make(exact_result(i, counts, true));
            break;
          }
          if (spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
            auto const counts = take();
            make(numeric_result(i, counts, true));
            break;
          }
          auto const sums = take();
          auto const high = wide_decimal(spec.argument) ? take() : ::cudf::column_view{};
          auto const counts = take();
          if (spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION) {
            auto const days = take();
            auto duration = ::cudf::make_fixed_width_column(
                ::cudf::data_type{::cudf::type_id::DURATION_MICROSECONDS}, groups,
                ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
            if (groups != 0) {
              auto valid = ::cudf::make_fixed_width_column(
                  ::cudf::data_type{::cudf::type_id::BOOL8}, groups,
                  ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
              rmm::device_buffer errors{sizeof(std::uint32_t), env.stream, env.mr};
              require_cuda(cudaMemsetAsync(errors.data(), 0, errors.size(), env.stream.get()),
                           "initialize interval AVG errors");
              auto const status = launch_interval_average_finalize(
                  sums.head<__int128_t>(), days.head<__int128_t>(),
                  counts.head<std::int64_t>(), static_cast<std::uint64_t>(groups),
                  duration->mutable_view().head<std::int64_t>(),
                  valid->mutable_view().head<bool>(),
                  static_cast<std::uint32_t*>(errors.data()),
                  reinterpret_cast<CUstream>(env.stream.get()));
              if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(status, "interval AVG");
              std::uint32_t host_errors{};
              require_cuda(cudaMemcpyAsync(&host_errors, errors.data(), sizeof(host_errors),
                                           cudaMemcpyDeviceToHost, env.stream.get()),
                           "read interval AVG errors");
              require_cuda(cudaStreamSynchronize(env.stream.get()),
                           "complete interval AVG");
              if ((host_errors & (kIntervalAverageOverflow | kIntervalAverageDurationRange)) !=
                  0) {
                throw StatusError(CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE, "interval out of range");
              }
              if (host_errors != 0) {
                throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "interval AVG count");
              }
              auto [mask, nulls] = ::cudf::bools_to_mask(valid->view(), env.stream, env.mr);
              if (nulls != 0) duration->set_null_mask(std::move(*mask), nulls);
            }
            make(std::move(duration));
          } else {
            // Int32/Int64/Decimal -> PostgreSQL numeric division, exact text.
            make(exact_averages(sums, high, counts, env.stream, env.mr));
          }
          break;
        }
        case AggregateKind::kMin:
        case AggregateKind::kMax: {
          if (spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
            auto const [labels, rows] = side(i, 1);
            make(numeric_side_extremes(labels, rows, groups, spec.kind == AggregateKind::kMax,
                                       env.stream, env.mr));
            break;
          }
          auto const extreme = take();
          if (spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
            make(float64_from_keys(env, extreme));
          } else {
            moved(std::nullopt);
          }
          break;
        }
        case AggregateKind::kCollect:
        case AggregateKind::kUnion:
          break;
      }
    }
  }
  Frame result;
  result.rows = groups;
  result.row_ids = dense_row_ids(env, 0, groups);
  result.dense_first = 0;
  // Nothing below allocates device memory: the state columns move out of
  // the groups only now.
  std::vector<ColumnPtr> state;
  if (!none) {
    auto owned = owner();
    if (owned == nullptr || owned->num_columns() != groups_in.num_columns()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "aggregate state owner");
    }
    state = owned->release();
  }
  std::shared_ptr<::cudf::column> labels;
  if (!none && dictionary_ != nullptr) labels = std::move(state.at(0));
  for (auto& output : outputs) {
    if (output.label != kNoExact) {
      if (labels == nullptr || labels->size() != groups) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "aggregate output extent");
      }
      result.columns.push_back(lazy_column(dictionary_->values(output.label), labels));
      continue;
    }
    if (output.geometry.has_value()) {
      if (output.geometry->geometry.rows != static_cast<std::uint64_t>(groups)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "aggregate output extent");
      }
      result.columns.push_back(std::move(*output.geometry));
      continue;
    }
    auto column =
        output.made != nullptr ? std::move(output.made) : std::move(state.at(output.state));
    if (output.mask.has_value()) column = with_mask(std::move(column), std::move(*output.mask));
    if (column->size() != groups) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "aggregate output extent");
    }
    Column value;
    value.kind = Column::Kind::kValue;
    value.owned = std::shared_ptr<::cudf::column>(column.release());
    value.view = value.owned->view();
    result.columns.push_back(std::move(value));
  }
  keep_positional(result);
  return result;
}

}

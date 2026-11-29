// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_values.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "cudf_compat.hpp"
#include "date_trunc.hpp"
#include "date_trunc_kernels.hpp"
#include "geometry_literal_contract.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_arithmetic.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_kernels.hpp"
#include "stage_plan/stage_row_family_read.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "timestamp_subtract_kernels.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/merge.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_buffer.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {

using namespace values_internal;

bool geometry_any_nonempty(Env& env, GeometryColumn const& geometry,
                           ::cudf::column const* selected) {
  return geometry_largest_state(env, geometry, selected) == CUGEO_GEOMETRY_CUDA_NONEMPTY;
}

std::uint8_t geometry_largest_state(Env& env, GeometryColumn const& geometry,
                                    ::cudf::column const* selected) {
  if (selected != nullptr &&
      (selected->type().id() != ::cudf::type_id::BOOL8 || selected->nullable() ||
       static_cast<std::uint64_t>(selected->size()) != geometry.rows)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "selected geometry row state domain");
  }
  if (geometry.null_constant) return CUGEO_GEOMETRY_CUDA_NULL;
  if (geometry.constant && selected == nullptr) {
    return geometry_row_state(env, geometry, geometry.constant_row);
  }
  if (geometry.rows == 0) return CUGEO_GEOMETRY_CUDA_NULL;
  inspect_pending_geometry(env, geometry);
  auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();
  auto lease = sdk_device_lease(env.retained_leases);
  env.spatial_call("borrow geometry row states");
  auto* const stream = reinterpret_cast<CUstream>(env.stream.get());
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_geometry_borrow_row_states_device(geometry.handle, stream, &view, out,
                                                       diagnostic);
      },
      "borrow geometry row states");
  if (view.length != geometry.rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry row state extent");
  }
  if (geometry.constant && geometry.constant_row >= view.length) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry row state probe");
  }
  auto const first = geometry.constant ? geometry.constant_row : 0;
  auto const count = geometry.constant ? 1 : view.length;
  auto const* states = static_cast<std::uint8_t const*>(view.states) + first;
  std::unique_ptr<::cudf::column> demanded;
  if (selected != nullptr) {
    auto mask = selected->view();
    if (geometry.constant) {
      auto const row = static_cast<::cudf::size_type>(geometry.constant_row);
      mask = ::cudf::slice(mask, {row, row + 1}, env.stream).front();
    }
    ::cudf::column_view const bytes{::cudf::data_type{::cudf::type_id::UINT8},
                                static_cast<::cudf::size_type>(count), states, nullptr, 0};
    demanded = ::cudf::binary_operation(bytes, mask, ::cudf::binary_operator::MUL,
                                     ::cudf::data_type{::cudf::type_id::UINT8}, env.stream,
                                     env.mr);
    states = demanded->view().head<std::uint8_t>();
  }
  auto const largest = max_byte(states, count, env.stream, env.mr);
  lease.release("release geometry row states");
  return largest;
}

namespace {

// GeometryLabels of each operand; the per-value ones share one readback, and
// a column operand builds no null mask for it. A column operand's storage
// stays borrowed through that readback, which completes the reads of it, so
// releasing it waits on nothing.
template <std::size_t N>
std::array<GeometryLabels, N> labels_of(
    Env& env, std::array<std::pair<Frame const*, GeometryColumn const*>, N> const& operands) {
  std::array<GeometryLabels, N> labels;
  std::array<Column, N> values;
  std::array<Column, N> present;
  std::array<std::shared_ptr<::cudf::column>, N> keep;
  std::array<std::shared_ptr<::cudf::column>, N> keep_present;
  std::vector<Int32Rows> columns;
  std::vector<std::size_t> per_value;
  std::vector<ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease>> storage;
  storage.reserve(N);
  for (std::size_t i = 0; i < N; ++i) {
    auto const& [relation, geometry] = operands[i];
    auto const identity = geometry_identity(env, *geometry);
    if (identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_UNIFORM) {
      labels[i] = {identity.srid};
      continue;
    }
    std::optional<::cudf::column_view> rows;
    if (geometry->constant || geometry->null_constant) {
      values[i] = geometry_srids(env, *relation, *geometry);
    } else {
      auto srids = per_value_srid_rows(env, *relation, *geometry);
      values[i] = std::move(srids.labels);
      present[i] = std::move(srids.present);
      storage.push_back(std::move(srids.storage));
      rows = as_column(env, present[i], relation->rows, keep_present[i]);
    }
    columns.push_back({as_column(env, values[i], relation->rows, keep[i]), rows});
    per_value.push_back(i);
  }
  auto const ranges = int32_ranges(columns, env.stream, env.mr);
  for (auto& lease : storage) lease.release("release geometry labels");
  for (std::size_t k = 0; k < per_value.size(); ++k) {
    auto const& range = ranges[k];
    if (!range.has_value()) continue;
    labels[per_value[k]] = range->low == range->high ? GeometryLabels{range->low}
                                                      : GeometryLabels{std::nullopt, true};
  }
  return labels;
}

}

GeometryLabels geometry_labels(Env& env, Frame const& relation, GeometryColumn const& geometry) {
  return labels_of<1>(env, {{{&relation, &geometry}}})[0];
}

std::array<GeometryLabels, 2> geometry_labels(Env& env, Frame const& first_relation,
                                              GeometryColumn const& first,
                                              Frame const& second_relation,
                                              GeometryColumn const& second) {
  return labels_of<2>(env, {{{&first_relation, &first}, {&second_relation, &second}}});
}

std::optional<GeometryRowFamily> geometry_first_non_point(Env& env,
                                                          GeometryColumn const& geometry) {
  if (geometry.constant || geometry.null_constant || geometry.carried != nullptr ||
      (geometry.kind != CUGEO_GEOMETRY_CUDA_REGION && geometry.kind != CUGEO_GEOMETRY_CUDA_WKB) || geometry.rows == 0) {
    return std::nullopt;
  }
  inspect_pending_geometry(env, geometry);
  auto desc = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
  desc.geometry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  auto lease = sdk_device_lease(env.retained_leases);
  env.spatial_call("borrow geometry storage");
  auto* const stream = reinterpret_cast<CUstream>(env.stream.get());
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_geometry_borrow_storage_device(geometry.handle, stream, &desc, out,
                                                    diagnostic);
      },
      "borrow geometry storage");
  std::optional<GeometryRowFamily> found;
  auto const& view = desc.geometry;
  if (view.rows != geometry.rows || view.states == nullptr || view.families == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry storage extent");
  }
  // Read while the lease holds the storage.
  auto const row = first_present_family_other_than(view.states, view.families, view.rows, 1,
                                                    env.stream, env.mr);
  if (row < view.rows) {
    std::uint8_t family{};
    require_cuda(cudaMemcpyAsync(&family, view.families + row, 1, cudaMemcpyDeviceToHost,
                                 env.stream.get()),
                 "read geometry row family");
    require_cuda(cudaStreamSynchronize(env.stream.get()), "read geometry row family");
    found = GeometryRowFamily{geometry.base_first_row + row,
                              family >= 1 && family <= 32 ? 1u << (family - 1) : 0u};
  }
  lease.release("release geometry storage");
  return found;
}

std::uint32_t relation_row_family(Env& env, Frame const& relation,
                                  GeometryColumn const& geometry, ::cudf::size_type position) {
  if (geometry.kind == CUGEO_GEOMETRY_CUDA_POINT) return CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
  if (geometry.constant && std::has_single_bit(geometry.family_mask)) {
    return geometry.family_mask;
  }
  // The geometry row `position` reads: a constant's constant_row (its
  // storage may hold rows of other families), `position` itself when dense,
  // else a one-row map.
  auto const dense = geometry.constant || values_internal::geometry_dense(relation, geometry);
  if (geometry.constant) position = static_cast<::cudf::size_type>(geometry.constant_row);
  struct Scratch final {
    ColumnPtr rows;
    std::unique_ptr<::cudf::table> gathered;
  };
  inspect_pending_geometry(env, geometry);
  auto desc = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
  desc.geometry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  auto lease = sdk_device_lease(env.retained_leases);
  auto* const stream = reinterpret_cast<CUstream>(env.stream.get());
  auto const family = read_row_family(
      lease, env.resource_owner, Scratch{},
      [&](Scratch& scratch) {
        scratch.rows = dense ? nullptr
                             : geometry_rows(env, relation, geometry, position, position + 1,
                                               env.mr);
        env.spatial_call("borrow geometry storage");
      },
      [&](cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_geometry_borrow_storage_device(geometry.handle, stream, &desc, out,
                                                    diagnostic);
      },
      [&](std::uint8_t& destination, Scratch& scratch) {
        auto const& view = desc.geometry;
        if (view.rows != geometry.rows || view.families == nullptr) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry storage extent");
        }
        std::uint8_t const* byte = view.families + position;
        if (!dense) {
          ::cudf::column_view const families{::cudf::data_type{::cudf::type_id::UINT8},
                                           static_cast<::cudf::size_type>(view.rows), view.families,
                                           nullptr, 0};
          scratch.gathered = cudf_compat::gather(
              ::cudf::table_view{{families}}, scratch.rows->view(),
              ::cudf::out_of_bounds_policy::DONT_CHECK,
              ::cudf::negative_index_policy::NOT_ALLOWED, env.stream, env.mr, env.mr);
          byte = scratch.gathered->get_column(0).view().data<std::uint8_t>();
        }
        require_cuda(cudaMemcpyAsync(&destination, byte, 1, cudaMemcpyDeviceToHost,
                                     env.stream.get()),
                     "read geometry row family");
      });
  require_cuda(cudaStreamSynchronize(env.stream.get()), "read geometry row family");
  return family >= 1 && family <= 32 ? 1u << (family - 1) : 0u;
}

std::string non_point_row_note(Env& env, GeometryColumn const& geometry,
                               std::string const& label) {
  if ((geometry.family_mask & CUGEO_GEOMETRY_CUDF_FAMILY_POINT) == 0) return {};
  auto const other = geometry_first_non_point(env, geometry);
  if (!other) return {};
  return "; " + label + "row " + std::to_string(other->row) + " is a " +
         family_names(other->family);
}

bool geometry_row_null(Env& env, GeometryColumn const& geometry, std::uint64_t row) {
  if (geometry.null_constant) return true;
  return geometry_row_state(env, geometry, row) == CUGEO_GEOMETRY_CUDA_NULL;
}

std::uint8_t geometry_row_state(Env& env, GeometryColumn const& geometry,
                                std::uint64_t row) {
  if (geometry.null_constant) return CUGEO_GEOMETRY_CUDA_NULL;
  if (geometry.handle == nullptr || row >= geometry.rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry row state probe");
  }
  inspect_pending_geometry(env, geometry);
  auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();
  auto lease = sdk_device_lease(env.retained_leases);
  env.spatial_call("borrow geometry row states");
  auto* const stream = reinterpret_cast<CUstream>(env.stream.get());
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_geometry_borrow_row_states_device(geometry.handle, stream, &view, out,
                                                       diagnostic);
      },
      "borrow geometry row states");
  if (view.length != geometry.rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry row state probe");
  }
  std::uint8_t state{};
  require_cuda(cudaMemcpyAsync(&state, view.states + row, 1, cudaMemcpyDeviceToHost,
                               env.stream.get()),
               "geometry row state probe");
  require_cuda(cudaStreamSynchronize(env.stream.get()), "geometry row state probe");
  lease.release("release geometry row states");
  return state;
}

std::shared_ptr<::cudf::column> dense_row_ids(Env& env, std::uint64_t first,
                                            ::cudf::size_type rows) {
  auto ids = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT64}, rows,
                                       ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  require(launch_sequence(ids->mutable_view().data<std::uint64_t>(), first,
                          static_cast<std::uint64_t>(rows),
                          reinterpret_cast<CUstream>(env.stream.get())),
          "dense row ids");
  return ColumnPtr(ids.release());
}

std::unique_ptr<::cudf::column> row_positions(Env& env, ::cudf::size_type rows) {
  auto positions = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32}, rows,
                                             ::cudf::mask_state::UNALLOCATED, env.stream,
                                             env.mr);
  require(launch_sequence(positions->mutable_view().data<std::int32_t>(), 0,
                          static_cast<std::uint64_t>(rows),
                          reinterpret_cast<CUstream>(env.stream.get())),
          "row positions");
  return positions;
}

std::unique_ptr<::cudf::column> equal_row_labels(Env& env, ::cudf::table_view rows,
                                               ::cudf::table_view targets, char const* subject) {
  auto const count = rows.num_rows();
  if (count == 0) return ::cudf::make_empty_column(::cudf::type_id::INT32);
  auto [left, right] =
      cudf_compat::inner_join(rows, targets, ::cudf::null_equality::EQUAL, env.stream, env.mr);
  if (static_cast<::cudf::size_type>(left->size()) != count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, subject);
  }
  ::cudf::column_view const at{::cudf::data_type{::cudf::type_id::INT32}, count, left->data(), nullptr,
                             0};
  ::cudf::column_view const label{::cudf::data_type{::cudf::type_id::INT32}, count, right->data(),
                                nullptr, 0};
  // ::cudf::scatter copies its target before scattering. `at` is a permutation
  // of [0, count), so every target row is overwritten; `label` serves as the
  // target because it is written, which a fresh column is not.
  return std::move(::cudf::scatter(::cudf::table_view{{label}}, at, ::cudf::table_view{{label}},
                                 env.stream, env.mr)
                       ->release()
                       .front());
}

Column resolved(Env& env, Column const& column) {
  if (column.kind != Column::Kind::kValue || column.lazy == nullptr) return column;
  auto& lazy = *column.lazy;
  if (lazy.cache == nullptr) {
    auto gathered = cudf_compat::gather(::cudf::table_view{{lazy.source.view}}, lazy.map->view(),
                                        ::cudf::out_of_bounds_policy::DONT_CHECK,
                                        ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                        env.mr, env.mr);
    lazy.cache = ColumnPtr(std::move(gathered->release().front()).release());
  }
  Column result;
  result.kind = Column::Kind::kValue;
  result.owned = lazy.cache;
  result.view = lazy.cache->view();
  result.errors = column.errors;
  result.error_list = column.error_list;
  result.wkb_declared_family_mask = column.wkb_declared_family_mask;
  result.wkb_lineage = column.wkb_lineage;
  result.wkb_source_row = column.wkb_source_row;
  return result;
}

void resolve_all(Env& env, std::vector<Column> const& columns) {
  std::vector<::cudf::column const*> maps;
  for (auto const& column : columns) {
    if (column.kind != Column::Kind::kValue || column.lazy == nullptr ||
        column.lazy->cache != nullptr) {
      continue;
    }
    auto const* map = column.lazy->map.get();
    if (std::find(maps.begin(), maps.end(), map) == maps.end()) maps.push_back(map);
  }
  for (auto const* map : maps) {
    std::vector<LazyGather*> pending;
    std::vector<::cudf::column_view> sources;
    for (auto const& column : columns) {
      if (column.kind != Column::Kind::kValue || column.lazy == nullptr ||
          column.lazy->cache != nullptr || column.lazy->map.get() != map ||
          std::find(pending.begin(), pending.end(), column.lazy.get()) != pending.end() ||
          (!sources.empty() && column.lazy->source.view.size() != sources.front().size())) {
        continue;
      }
      pending.push_back(column.lazy.get());
      sources.push_back(column.lazy->source.view);
    }
    if (pending.size() < 2) continue;  // resolved() gathers a lone column
    auto gathered = cudf_compat::gather(::cudf::table_view{sources}, map->view(),
                                        ::cudf::out_of_bounds_policy::DONT_CHECK,
                                        ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                        env.mr, env.mr);
    auto released = gathered->release();
    for (std::size_t i = 0; i < pending.size(); ++i) {
      pending[i]->cache = ColumnPtr(released[i].release());
    }
  }
}

Column lazy_column(Column const& source, std::shared_ptr<::cudf::column> map) {
  if (source.kind != Column::Kind::kValue || map == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "lazy gather source");
  }
  Column result = source;
  result.owned.reset();
  result.view = {};
  result.lazy = std::make_shared<LazyGather>();
  result.lazy->source = source.lazy == nullptr ? source : source.lazy->source;
  result.lazy->map = std::move(map);
  result.wkb_declared_family_mask = source.wkb_declared_family_mask;
  result.wkb_lineage = source.wkb_lineage;
  return result;
}

std::shared_ptr<::cudf::column> const& geometry_ids(Frame const& relation,
                                                  GeometryColumn const& geometry) {
  if (geometry.positional) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ids of positional geometry outside its frame");
  }
  if (geometry.lineage == 0) return relation.row_ids;
  if (geometry.lineage > relation.lineage.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry lineage column");
  }
  return relation.lineage[geometry.lineage - 1];
}

std::unique_ptr<::cudf::column> geometry_rows(Env& env, Frame const& relation,
                                            GeometryColumn const& geometry) {
  return geometry_rows(env, relation, geometry, 0, relation.rows, env.mr);
}

std::unique_ptr<::cudf::column> geometry_rows(Env& env, Frame const& relation,
                                            GeometryColumn const& geometry, ::cudf::size_type begin,
                                            ::cudf::size_type end,
                                            rmm::device_async_resource_ref mr) {
  if (geometry.positional) {
    if (static_cast<std::uint64_t>(relation.rows) != geometry.rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "positional geometry rows");
    }
    ::cudf::numeric_scalar<std::int32_t> first{begin, true, env.stream, mr};
    return ::cudf::sequence(end - begin, first, env.stream, mr);
  }
  auto const ids =
      ::cudf::slice(geometry_ids(relation, geometry)->view(), {begin, end}, env.stream).front();
  if (geometry.carried != nullptr) {
    // Every frame id is one of the carried ids (the breaker carried them).
    return cudf_compat::ascending_lower_bound(::cudf::table_view{{geometry.carried->ids->view()}},
                                              ::cudf::table_view{{ids}}, ::cudf::null_order::AFTER,
                                              env.stream, mr);
  }
  return offset_ids(ids, geometry.base_first_row, ::cudf::data_type{::cudf::type_id::INT32},
                    env.stream, mr);
}

std::unique_ptr<::cudf::column> float64_keys(Env& env, ::cudf::column_view values) {
  std::shared_ptr<::cudf::column> keep;
  auto const base = zero_offset(env, values, keep);
  auto keys = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64},
                                        base.size(), ::cudf::mask_state::UNALLOCATED,
                                        env.stream, env.mr);
  require(launch_float64_total_order_keys(
              base.head<double>(), keys->mutable_view().head<std::int64_t>(),
              static_cast<std::uint64_t>(base.size()),
              reinterpret_cast<CUstream>(env.stream.get())),
          "Float64 total-order keys");
  if (base.nullable()) {
    keys->set_null_mask(::cudf::copy_bitmask(base, env.stream, env.mr),
                        base.null_count());
  }
  return keys;
}

std::unique_ptr<::cudf::column> float64_from_keys(Env& env, ::cudf::column_view keys) {
  std::shared_ptr<::cudf::column> keep;
  auto const base = zero_offset(env, keys, keep);
  auto values = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::FLOAT64},
                                          base.size(), ::cudf::mask_state::UNALLOCATED,
                                          env.stream, env.mr);
  require(launch_float64_from_total_order_keys(
              base.head<std::int64_t>(), values->mutable_view().head<double>(),
              static_cast<std::uint64_t>(base.size()),
              reinterpret_cast<CUstream>(env.stream.get())),
          "Float64 from total-order keys");
  if (base.nullable()) {
    values->set_null_mask(::cudf::copy_bitmask(base, env.stream, env.mr),
                          base.null_count());
  }
  return values;
}

std::unique_ptr<::cudf::column> float64_bound_keys(Env& env, ::cudf::column_view values,
                                                 bool maximum) {
  std::shared_ptr<::cudf::column> keep;
  auto const base = zero_offset(env, values, keep);
  auto keys = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, base.size(),
                                        ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  require(launch_float64_bound_keys(base.head<double>(), keys->mutable_view().head<std::int64_t>(),
                                    static_cast<std::uint64_t>(base.size()), maximum,
                                    reinterpret_cast<CUstream>(env.stream.get())),
          "Float64 box extreme keys");
  if (base.nullable()) {
    keys->set_null_mask(::cudf::copy_bitmask(base, env.stream, env.mr), base.null_count());
  }
  return keys;
}

std::unique_ptr<::cudf::column> float64_from_bound_keys(Env& env, ::cudf::column_view keys) {
  std::shared_ptr<::cudf::column> keep;
  auto const base = zero_offset(env, keys, keep);
  auto values = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::FLOAT64}, base.size(),
                                          ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  require(launch_float64_from_bound_keys(base.head<std::int64_t>(),
                                         values->mutable_view().head<double>(),
                                         static_cast<std::uint64_t>(base.size()),
                                         reinterpret_cast<CUstream>(env.stream.get())),
          "Float64 from box extreme keys");
  if (base.nullable()) {
    values->set_null_mask(::cudf::copy_bitmask(base, env.stream, env.mr), base.null_count());
  }
  return values;
}

namespace {

// Value columns, lazy gather maps (one per distinct map), lineage and row
// ids as one table so compaction/gather is one call. A lazily gathered
// column is not gathered here: its map is (the composed map replaces it).
struct ValueTable final {
  std::vector<::cudf::column_view> views;
  std::vector<std::size_t> ordinals;  // eager value column per leading view
  std::vector<std::size_t> presence;
  std::vector<::cudf::column const*> maps;  // distinct lazy maps, after them
};

ValueTable value_table(Frame const& input) {
  ValueTable table;
  for (std::size_t i = 0; i < input.columns.size(); ++i) {
    auto const& column = input.columns[i];
    if (column.kind == Column::Kind::kValue && column.lazy == nullptr && !absent_column(column)) {
      table.views.push_back(column.view);
      table.ordinals.push_back(i);
    }
  }
  for (std::size_t i = 0; i < input.columns.size(); ++i) {
    auto const& column = input.columns[i];
    if (column.kind == Column::Kind::kDeferred && column.deferred.presence != nullptr) {
      table.views.push_back(column.deferred.presence->view());
      table.presence.push_back(i);
    }
  }
  for (auto const& column : input.columns) {
    if (column.kind != Column::Kind::kValue || column.lazy == nullptr) continue;
    auto const* map = column.lazy->map.get();
    if (std::find(table.maps.begin(), table.maps.end(), map) == table.maps.end()) {
      table.maps.push_back(map);
      table.views.push_back(map->view());
    }
  }
  for (auto const& column : input.columns) {
    if (column.errors != nullptr) table.views.push_back(column.errors->view());
  }
  for (auto const& ids : input.lineage) table.views.push_back(ids->view());
  if (input.distance != nullptr) table.views.push_back(input.distance->view());
  if (input.row_errors != nullptr) table.views.push_back(input.row_errors->view());
  if (input.row_ids != nullptr) table.views.push_back(input.row_ids->view());
  return table;
}

// A table without a column has no row count of its own: a gathered or
// compacted frame would report zero rows whatever it held.
void require_row_count(Frame const& input, ValueTable const& table) {
  if (table.views.empty() && input.rows != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage frame without a row-aligned column");
  }
}

Frame rebuild(Frame const& input, ValueTable const& table,
                 std::unique_ptr<::cudf::table> output) {
  Frame result;
  result.rows = output->num_rows();
  result.streamed = input.streamed;
  result.columns = input.columns;
  auto columns = output->release();
  std::size_t next = 0;
  for (auto const ordinal : table.ordinals) {
    auto& column = result.columns[ordinal];
    column.owned = ColumnPtr(columns[next++].release());
    column.view = column.owned->view();
  }
  for (auto const ordinal : table.presence) {
    result.columns[ordinal].deferred.presence = ColumnPtr(columns[next++].release());
  }
  std::vector<ColumnPtr> maps;
  for (std::size_t i = 0; i < table.maps.size(); ++i) {
    maps.push_back(ColumnPtr(columns[next++].release()));
  }
  for (auto& column : result.columns) {
    if (column.kind != Column::Kind::kValue || column.lazy == nullptr) continue;
    auto const at = static_cast<std::size_t>(
        std::find(table.maps.begin(), table.maps.end(), column.lazy->map.get()) -
        table.maps.begin());
    column = lazy_column(column, maps.at(at));
  }
  for (std::size_t i = 0; i < input.columns.size(); ++i) {
    if (input.columns[i].errors == nullptr) continue;
    result.columns[i].errors = ColumnPtr(columns[next++].release());
    result.columns[i].error_list = input.columns[i].error_list;
  }
  for (std::size_t i = 0; i < input.lineage.size(); ++i) {
    result.lineage.push_back(ColumnPtr(columns[next++].release()));
  }
  if (input.distance != nullptr) {
    result.distance = ColumnPtr(columns[next++].release());
    result.distance_source = input.distance_source;
  }
  if (input.row_errors != nullptr) {
    result.row_errors = ColumnPtr(columns[next++].release());
    result.row_error_list = input.row_error_list;
  }
  if (input.row_ids != nullptr) result.row_ids = ColumnPtr(columns[next++].release());
  if (next != columns.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage frame rebuild arity");
  }
  return result;
}

}

Frame filter_relation(Env& env, Frame const& input, ::cudf::column_view mask) {
  auto const table = value_table(input);
  require_row_count(input, table);
  auto output = cudf_compat::apply_retention_mask(::cudf::table_view{table.views}, mask,
                                                  env.stream, env.mr);
  auto result = rebuild(input, table, std::move(output));
  if (result.rows == input.rows) result.dense_first = input.dense_first;
  return result;
}

Frame gather_relation(Env& env, Frame const& input, ::cudf::column_view map) {
  auto const table = value_table(input);
  require_row_count(input, table);
  auto output = cudf_compat::gather(::cudf::table_view{table.views}, map,
                                    ::cudf::out_of_bounds_policy::DONT_CHECK,
                                    ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                    env.mr, env.mr);
  return rebuild(input, table, std::move(output));
}

Frame slice_relation(Env& env, Frame const& input, ::cudf::size_type begin, ::cudf::size_type end,
                     bool ids) {
  if (begin == 0 && end == input.rows) return input;
  auto const sliced = [&](std::shared_ptr<::cudf::column> const& column) {
    return column == nullptr ? nullptr
                             : std::make_shared<::cudf::column>(
                                   ::cudf::slice(column->view(), {begin, end}, env.stream).front(),
                                   env.stream, env.mr);
  };
  auto const sliced_ids = [&](std::shared_ptr<::cudf::column> const& column) {
    ++env.sliced_id_columns;
    return sliced(column);
  };
  auto const dense_ids = [&](std::uint64_t first, ::cudf::size_type rows) {
    ++env.sliced_id_columns;
    return dense_row_ids(env, first, rows);
  };
  Frame result;
  result.rows = end - begin;
  result.streamed = input.streamed;
  // Ids align geometry (aligns_through_ids); without such a column they are
  // kept only when asked for or when no value column carries the frame's
  // row count (below).
  auto const keep = ids || std::any_of(input.columns.begin(), input.columns.end(),
                                       [](Column const& c) {
    return c.wkb_lineage.has_value() ||
           (c.kind == Column::Kind::kGeometry && aligns_through_ids(c.geometry));
  });
  if (input.dense_first.has_value()) {
    result.dense_first = *input.dense_first + static_cast<std::uint64_t>(begin);
    if (keep) result.row_ids = dense_ids(*result.dense_first, result.rows);
  } else if (keep) {
    result.row_ids = sliced_ids(input.row_ids);
  }
  if (keep) {
    for (auto const& lineage : input.lineage) result.lineage.push_back(sliced_ids(lineage));
  }
  result.distance = sliced(input.distance);
  result.distance_source = input.distance_source;
  result.row_errors = sliced(input.row_errors);
  result.row_error_list = input.row_error_list;
  for (auto const& column : input.columns) {
    // Geometry stays aligned through the sliced ids; scalars broadcast.
    if (column.kind == Column::Kind::kDeferred) {
      auto part = column;
      part.deferred.presence = sliced(column.deferred.presence);
      result.columns.push_back(std::move(part));
    } else if (column.kind != Column::Kind::kValue || absent_column(column)) {
      result.columns.push_back(column);
    } else if (column.lazy == nullptr) {
      auto part = column;
      part.view = ::cudf::slice(column.view, {begin, end}, env.stream).front();
      result.columns.push_back(std::move(part));
    } else if (column.lazy->cache != nullptr) {
      Column part;
      part.wkb_declared_family_mask = column.wkb_declared_family_mask;
      part.wkb_lineage = column.wkb_lineage;
      part.wkb_source_row = column.wkb_source_row;
      part.owned = column.lazy->cache;
      part.view = ::cudf::slice(part.owned->view(), {begin, end}, env.stream).front();
      result.columns.push_back(std::move(part));
    } else {
      result.columns.push_back(lazy_column(column, sliced(column.lazy->map)));
    }
    result.columns.back().errors = sliced(column.errors);
    result.columns.back().error_list = column.error_list;
  }
  // A frame holds a row-aligned column, or the ids that carry its row count.
  if (value_table(result).views.empty()) {
    result.row_ids = result.dense_first.has_value()
                         ? dense_ids(*result.dense_first, result.rows)
                         : sliced_ids(input.row_ids);
  }
  return result;
}

Frame empty_relation(Env& env, std::size_t relation) {
  Frame result;
  result.rows = 0;
  result.row_ids = dense_row_ids(env, 0, 0);
  result.dense_first = 0;
  for (auto const& field : env.plan.fields_of(relation)) {
    Column column;
    if (geometry_valued(env.plan, field)) {
      // No row to borrow from: a NULL constant, so any later spatial call
      // over it takes the constant path and yields its zero-row result (as
      // for the empty side of a CONSTANT_JOIN).
      column.kind = Column::Kind::kGeometry;
      column.geometry.constant = true;
      column.geometry.null_constant = true;
    } else {
      column.kind = Column::Kind::kValue;
      column.owned = ColumnPtr(::cudf::make_empty_column(physical_type(field.type)).release());
      column.view = column.owned->view();
    }
    result.columns.push_back(std::move(column));
  }
  return result;
}

}

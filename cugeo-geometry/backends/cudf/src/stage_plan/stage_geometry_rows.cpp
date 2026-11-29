// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_geometry_rows.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "geometry_storage_spans.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_join_search.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <rmm/device_buffer.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda_runtime_api.h>

#include <exception>

namespace cugeo::geometry::cudf::detail::stage::values_internal {

cugeo_geometry_cuda_geometry_info inspected_geometry(Env& env, cugeo_geometry_cuda_geometry* handle, char const* subject) {
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call(subject);
  auto const status = cugeo_geometry_cuda_geometry_get_info(env.spatial, handle, &info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, subject);
  return info;
}

std::unique_ptr<::cudf::column> selected_rows(Env& env, Frame const& relation,
                                            GeometryColumn const& geometry) {
  if (!geometry.constant && geometry_dense(relation, geometry)) return nullptr;
  auto const rows = static_cast<::cudf::size_type>(geometry.rows);
  if (geometry.constant) {
    if (rows == 1) return nullptr;
    ::cudf::numeric_scalar<std::int32_t> const row(static_cast<std::int32_t>(geometry.constant_row),
                                                 true, env.stream, env.mr);
    auto const map = ::cudf::make_column_from_scalar(row, 1, env.stream, env.mr);
    return row_flags(map->view(), rows, env.stream, env.mr);
  }
  auto const map = geometry_rows(env, relation, geometry);
  return row_flags(map->view(), rows, env.stream, env.mr);
}

Column publish_row_preserving_geometry(Column const& source,
                                       CarriedGeometry::Owned owned,
                                       cugeo_geometry_cuda_geometry_identity const& identity, cugeo_geometry_cuda_geometry_info const& info) {
  auto const& geometry = source.geometry;
  Column result = source;
  auto& out = result.geometry;
  out.kind = info.kind;
  out.family_mask = info.family_mask;
  out.pending = nullptr;
  // Owned rows survive any stage breaker, whatever their source did.
  out.streamed = false;
  if (geometry.carried != nullptr) {
    auto carried = std::make_shared<CarriedGeometry>();
    carried->ids = geometry.carried->ids;
    carried->geometry = std::move(owned);
    carried->identity = identity;
    out.handle = carried->geometry.get();
    out.carried = std::move(carried);
    out.derived = nullptr;
  } else {
    out.derived = std::shared_ptr<cugeo_geometry_cuda_geometry>(owned.release(), CarriedGeometry::Release{});
    out.handle = out.derived.get();
  }
  return result;
}

std::optional<ConstantGeometryKey> constant_geometry_key(
    Expr const& expression, std::uint64_t variant,
    std::initializer_list<GeometryColumn const*> operands) {
  ConstantGeometryKey key;
  key.expression = &expression;
  key.variant = variant;
  if (operands.size() > key.handles.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "constant geometry operands");
  }
  std::size_t slot = 0;
  for (auto const* operand : operands) {
    if (!operand->constant || operand->null_constant || operand->unavailable ||
        operand->streamed || operand->handle == nullptr) {
      return std::nullopt;
    }
    key.handles[slot] = operand->handle;
    key.rows[slot] = operand->constant_row;
    ++slot;
  }
  return key;
}

ConstantGeometry const* computed_constant(Env& env, ConstantGeometryKey const& key) {
  auto const found = env.constant_geometries.find(key);
  return found == env.constant_geometries.end() ? nullptr : &found->second;
}

void remember_constant(Env& env, ConstantGeometryKey const& key, Column const& value,
                       std::initializer_list<GeometryColumn const*> operands,
                       std::shared_ptr<::cudf::column const> contacts) {
  ConstantGeometry entry;
  entry.value = value;
  for (auto const* operand : operands) entry.operands.push_back(*operand);
  entry.contacts = std::move(contacts);
  env.constant_geometries.emplace(key, std::move(entry));
}

std::shared_ptr<::cudf::column> fresh_positional_ids(Env& env, ::cudf::size_type rows) {
  auto ids = dense_row_ids(env, env.positional_ids, rows);
  env.positional_ids += static_cast<std::uint64_t>(rows);
  return ids;
}

Column publish_positional_geometry(Env& env, CarriedGeometry::Owned geometry,
                                   cugeo_geometry_cuda_geometry_info const& info,
                                   cugeo_geometry_cuda_geometry_identity const& identity,
                                   ::cudf::size_type rows) {
  if (geometry == nullptr || info.rows != static_cast<std::uint64_t>(rows)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "positional geometry rows");
  }
  auto carried = std::make_shared<CarriedGeometry>();
  carried->ids = fresh_positional_ids(env, rows);
  carried->geometry = std::move(geometry);
  carried->identity = identity;
  Column result;
  result.kind = Column::Kind::kGeometry;
  auto& out = result.geometry;
  out.kind = info.kind;
  out.family_mask = info.family_mask;
  out.rows = static_cast<std::uint64_t>(rows);
  out.handle = carried->geometry.get();
  out.carried = std::move(carried);
  out.positional = true;
  return result;
}

namespace {

// Fills a copy of every span of `source`, its row labels from `labels`.
struct LabelFill final {
  cugeo_geometry_cuda_geometry_desc const* source{};
  std::int32_t const* labels{};
  ::cuda::stream_ref stream;
  std::exception_ptr failure;
};

int fill_labelled(void* state, cugeo_geometry_cuda_cuda_geometry_desc const* storage) noexcept {
  auto& fill = *static_cast<LabelFill*>(state);
  try {
    auto target = storage->geometry;
    auto source = *fill.source;
    void const* sources[kGeometryStorageSpans]{};
    each_geometry_span(source, [&](std::size_t span, void const*& pointer, std::uint64_t) {
      sources[span] = pointer;
    });
    sources[kGeometryStorageSpans - 1] = fill.labels;
    each_geometry_span(target, [&](std::size_t span, void const*& pointer, std::uint64_t bytes) {
      if (bytes == 0) return;
      require_cuda(cudaMemcpyAsync(const_cast<void*>(pointer), sources[span], bytes,
                                   cudaMemcpyDeviceToDevice, fill.stream.get()),
                   "copy labelled geometry storage");
    });
    return 0;
  } catch (...) {
    fill.failure = std::current_exception();
    return 1;
  }
}

std::int32_t int32_value(Env& env, ::cudf::scalar const& value) {
  return static_cast<::cudf::numeric_scalar<std::int32_t> const&>(value).value(env.stream);
}

}

Column publish_labelled_geometry(Env& env, CarriedGeometry::Owned geometry,
                                 cugeo_geometry_cuda_geometry_identity identity, ::cudf::column_view labels,
                                 ::cudf::size_type rows) {
  if (labels.type().id() != ::cudf::type_id::INT32 || labels.size() != rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry row labels");
  }
  Int32Rows const counted{labels, std::nullopt};
  auto const range = int32_ranges(std::span{&counted, 1}, env.stream, env.mr).front();
  identity.srid = 0;
  identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_UNIFORM;
  auto* const stream = reinterpret_cast<CUstream>(env.stream.get());
  if (range.has_value() && range->low != range->high) {
    auto const zeroed = ::cudf::replace_nulls(
        labels, ::cudf::numeric_scalar<std::int32_t>{0, true, env.stream, env.mr}, env.stream,
        env.mr);
    auto storage = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    storage.geometry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
    auto lease = sdk_device_lease(env.retained_leases);
    env.spatial_call("borrow labelled geometry storage");
    lease.acquire(
        [&](cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
          return cugeo_geometry_cuda_geometry_borrow_storage_device(geometry.get(), stream, &storage, out,
                                                      diagnostic);
        },
        "borrow labelled geometry storage");
    auto const& view = storage.geometry;
    if (view.rows != static_cast<std::uint64_t>(rows) || view.row_srid_bytes != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "labelled geometry storage");
    }
    identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
    auto shape = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    shape.geometry = view;
    each_geometry_span(shape.geometry,
                       [](std::size_t, void const*& pointer, std::uint64_t) { pointer = nullptr; });
    shape.geometry.identity = identity;
    shape.geometry.row_srid_bytes = view.rows * sizeof(std::int32_t);
    shape.family_mask = storage.family_mask;
    shape.axes_mask = storage.axes_mask;
    shape.cuda_context = env.cuda_context;
    shape.producer_stream = stream;
    shape.device_ordinal = env.device_ordinal;
    LabelFill fill{&view, zeroed->view().data<std::int32_t>(), env.stream, {}};
    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry* labelled{};
    env.spatial_call("fill labelled geometry");
    auto const filled = cugeo_geometry_cuda_geometry_fill_device(env.spatial, &shape, fill_labelled, &fill,
                                                   &labelled, &stats, &diagnostic);
    if (fill.failure) std::rethrow_exception(fill.failure);
    if (filled != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(filled, diagnostic, "fill labelled geometry");
    CarriedGeometry::Owned owned{labelled};
    lease.release("release labelled geometry storage");
    geometry = std::move(owned);
  } else if (range.has_value() && range->low != 0) {
    identity.srid = range->low;
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_relabel_desc>();
    request.identity = identity;
    request.cuda_context = env.cuda_context;
    request.producer_stream = stream;
    request.device_ordinal = env.device_ordinal;
    cugeo_geometry_cuda_geometry* relabeled{};
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("relabel geometry");
    auto const labeled = cugeo_geometry_cuda_geometry_relabel_device(env.spatial, geometry.get(), &request,
                                                       &relabeled, nullptr, &diagnostic);
    if (labeled != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(labeled, diagnostic, "relabel geometry");
    geometry = CarriedGeometry::Owned{relabeled};
  }
  auto const info = inspected_geometry(env, geometry.get(), "inspect labelled geometry");
  auto result = publish_positional_geometry(env, std::move(geometry), info, identity, rows);
  result.geometry.unconstrained_labels = true;
  return result;
}

std::optional<std::pair<std::int32_t, std::int32_t>> differing_labels(Env& env,
                                                                      ::cudf::column_view low,
                                                                      ::cudf::column_view high) {
  if (low.size() == 0) return std::nullopt;
  auto const differ = ::cudf::binary_operation(low, high, ::cudf::binary_operator::NOT_EQUAL,
                                             ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
                                             env.mr);
  rmm::device_buffer found{sizeof(std::int32_t), env.stream, env.mr};
  rmm::device_buffer scratch;
  first_set(differ->view(), static_cast<std::int32_t*>(found.data()), scratch, env.stream,
            env.mr);
  ::cudf::size_type at{};
  require_cuda(cudaMemcpyAsync(&at, found.data(), sizeof(at), cudaMemcpyDeviceToHost,
                               env.stream.get()),
               "read first differing label");
  require_cuda(cudaStreamSynchronize(env.stream.get()), "read first differing label");
  if (at == low.size()) return std::nullopt;
  auto const first = ::cudf::get_element(low, at, env.stream, env.mr);
  auto const second = ::cudf::get_element(high, at, env.stream, env.mr);
  return std::pair{int32_value(env, *first), int32_value(env, *second)};
}

Column positional_constant_geometry(Env& env, GeometryColumn const& geometry,
                                    ::cudf::size_type rows) {
  if (!geometry.constant || geometry.null_constant || geometry.handle == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "positional rows of a constant geometry");
  }
  auto const map = constant_column(::cudf::data_type{::cudf::type_id::UINT64}, geometry.constant_row,
                                   rows, env.stream, env.mr);
  auto const identity = derived_identity(env, geometry);
  auto gathered = gather_geometry_rows(env, geometry.handle, map->view(), identity);
  auto const info = inspected_geometry(env, gathered.get(), "inspect positional constant rows");
  return publish_positional_geometry(env, std::move(gathered), info, identity, rows);
}

Column positional_null_geometry(Env& env, ::cudf::size_type rows) {
  auto carried = std::make_shared<CarriedGeometry>();
  carried->ids = fresh_positional_ids(env, rows);
  Column result;
  result.kind = Column::Kind::kGeometry;
  result.geometry.constant = true;
  result.geometry.null_constant = true;
  result.geometry.carried = std::move(carried);
  return result;
}

}

namespace cugeo::geometry::cudf::detail::stage {
void inspect_pending_geometry(Env& env, GeometryColumn const& geometry) {
  if (geometry.pending == nullptr || geometry.pending->inspected) return;
  (void)values_internal::inspected_geometry(env, geometry.handle, "inspect pending geometry");
  geometry.pending->inspected = true;
}
}

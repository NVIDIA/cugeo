// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_row_geometry.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "cudf_compat.hpp"
#include "spatial_status.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cub/device/device_for.cuh>

#include <cuda_runtime_api.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

void release_result(void*, cugeo_geometry_cuda_result* result) noexcept
{
  cugeo_geometry_cuda_result_release(result);
}

cugeo_geometry_cuda_status release_lease(void*, cugeo_geometry_cuda_device_lease* lease,
                           cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_device_lease_release(lease, diagnostic);
}

cugeo::geometry::cudf_interop::handle_ops<cugeo_geometry_cuda_result> result_ops() noexcept
{
  return {nullptr, release_result};
}

cugeo::geometry::cudf_interop::lease_ops<cugeo_geometry_cuda_device_lease> lease_ops() noexcept
{
  return {nullptr, release_lease};
}

// Writes Point row `row` of x/y/state into a filled geometry's storage: the
// state as given (CugeoGeometryCuda validates it), XY for a NONEMPTY row and NaN
// otherwise, unused Z/M slots NaN, dimensions XY.
struct WritePointRow {
  double const* x;
  double const* y;
  std::uint8_t const* state;
  std::int32_t const* srid;
  std::int32_t* row_srid;
  double* coordinates;
  std::uint8_t* states;
  std::uint8_t* dimensions;
  __device__ void operator()(std::uint64_t row) const
  {
    auto const value = state[row];
    auto const nonempty = value == CUGEO_GEOMETRY_CUDA_NONEMPTY;
    auto* out = coordinates + 4 * row;
    out[0] = nonempty ? x[row] : CUDART_NAN;
    out[1] = nonempty ? y[row] : CUDART_NAN;
    out[2] = CUDART_NAN;
    out[3] = CUDART_NAN;
    states[row] = value;
    if (row_srid != nullptr) row_srid[row] = value==CUGEO_GEOMETRY_CUDA_NULL ? 0 : srid[row];
    dimensions[row] = 0;  // XY
  }
};

struct GatherSrid {
  std::uint64_t const* rows;
  std::uint8_t const* states;
  std::int32_t const* labels;
  std::int32_t uniform;
  std::int32_t* output;
  __device__ void operator()(std::uint64_t i) const {
    const auto row=rows[i];
    output[i]=states[row]==CUGEO_GEOMETRY_CUDA_NULL ? 0 : labels!=nullptr ? labels[row] : uniform;
  }
};

struct PointFill {
  WritePointRow write;
  std::uint64_t rows;
  cudaStream_t stream;
};

int fill_points(void* state, cugeo_geometry_cuda_cuda_geometry_desc const* storage) noexcept
{
  auto const& fill = *static_cast<PointFill const*>(state);
  if (fill.rows == 0) return 0;
  auto write = fill.write;
  write.row_srid=const_cast<std::int32_t*>(storage->geometry.row_srid);
  write.coordinates = const_cast<double*>(storage->geometry.coordinates);
  write.states = const_cast<std::uint8_t*>(storage->geometry.states);
  write.dimensions = const_cast<std::uint8_t*>(storage->geometry.dimensions);
  if (write.coordinates == nullptr || write.states == nullptr || write.dimensions == nullptr) {
    return 1;
  }
  return cub::DeviceFor::Bulk(fill.rows, write, fill.stream) == cudaSuccess ? 0 : 1;
}

std::uint64_t mix(std::uint64_t value) noexcept
{
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

}

std::unique_ptr<::cudf::table> gather_point_rows(
    cugeo_geometry_cuda_context* spatial_context, cugeo_geometry_cuda_geometry* points,
    std::uint64_t const* rows, std::uint64_t count, CUcontext cuda_context,
    std::int32_t device_ordinal, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource,
    cugeo::geometry::cudf_interop::lease_quarantine<cugeo_geometry_cuda_device_lease> quarantine)
{
  if (spatial_context == nullptr || points == nullptr ||
      (count != 0 && rows == nullptr)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "streamed point row gather");
  }
  if (count > static_cast<std::uint64_t>(
                  std::numeric_limits<::cudf::size_type>::max())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "streamed point row gather rows");
  }
  auto const size = static_cast<::cudf::size_type>(count);
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::FLOAT64}, size,
      ::cudf::mask_state::UNALLOCATED, stream, resource));
  columns.push_back(::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::FLOAT64}, size,
      ::cudf::mask_state::UNALLOCATED, stream, resource));
  if (count == 0) {
    columns.push_back(::cudf::make_fixed_width_column(
        ::cudf::data_type{::cudf::type_id::UINT8}, 0,
        ::cudf::mask_state::UNALLOCATED, stream, resource));
    columns.push_back(::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32},0,
                                                   ::cudf::mask_state::UNALLOCATED,stream,resource));
    return std::make_unique<::cudf::table>(std::move(columns));
  }

  // The coordinate result stays on the device, so one gather covers every row.
  ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease> lease{lease_ops(), quarantine};
  {
    auto selection = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
    selection.count = count;
    selection.rows = rows;
    selection.rows_bytes = count * sizeof(std::uint64_t);
    selection.cuda_context = cuda_context;
    selection.producer_stream = reinterpret_cast<CUstream>(stream.get());
    selection.device_ordinal = device_ordinal;
    ProviderHandleOwner<cugeo_geometry_cuda_result> coordinates{result_ops()};
    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    coordinates.acquire(
        [&](cugeo_geometry_cuda_result** output, cugeo_geometry_cuda_diagnostic* acquired) noexcept {
          return cugeo_geometry_cuda_gather_point_coordinates_device(
              spatial_context, points, &selection, output, &stats, acquired);
        },
        "gather streamed point coordinates");
    auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_coordinate_result_view>();
    lease.acquire(
        [&](cugeo_geometry_cuda_device_lease** output, cugeo_geometry_cuda_diagnostic* acquired) noexcept {
          return cugeo_geometry_cuda_result_borrow_point_coordinates_device(
              coordinates.get(), reinterpret_cast<CUstream>(stream.get()),
              &view, output, acquired);
        },
        "borrow streamed point coordinates");
    if (view.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES || view.length != count ||
        view.capacity < view.length || view.x == nullptr || view.y == nullptr ||
        view.cuda_context != cuda_context ||
        view.device_ordinal != device_ordinal) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "malformed streamed point coordinate lease");
    }
    require_cuda(cudaMemcpyAsync(columns[0]->mutable_view().data<double>(),
                                 view.x, count * sizeof(double),
                                 cudaMemcpyDeviceToDevice, stream.get()),
                 "copy streamed point X");
    require_cuda(cudaMemcpyAsync(columns[1]->mutable_view().data<double>(),
                                 view.y, count * sizeof(double),
                                 cudaMemcpyDeviceToDevice, stream.get()),
                 "copy streamed point Y");
    // The blocking release fences every read of the leased coordinates.
    lease.release("release streamed point coordinates");
  }

  auto storage = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** output, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_geometry_borrow_storage_device(
            points, reinterpret_cast<CUstream>(stream.get()), &storage, output,
            diagnostic);
      },
      "borrow streamed point row states");
  auto const& states=storage.geometry;
  if (states.states == nullptr || states.rows > static_cast<std::uint64_t>(
                                      std::numeric_limits<::cudf::size_type>::max()) ||
      storage.cuda_context != cuda_context ||
      storage.device_ordinal != device_ordinal) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "malformed streamed point row-state lease");
  }
  // Row IDs were validated against the geometry extent by the gather above.
  ::cudf::column_view const all_states{
      ::cudf::data_type{::cudf::type_id::UINT8},
      static_cast<::cudf::size_type>(states.rows), states.states, nullptr, 0};
  ::cudf::column_view const map{::cudf::data_type{::cudf::type_id::UINT64}, size,
                              rows, nullptr, 0};
  auto gathered = cudf_compat::gather(
      ::cudf::table_view{{all_states}}, map, ::cudf::out_of_bounds_policy::DONT_CHECK,
      ::cudf::negative_index_policy::NOT_ALLOWED, stream,
      resource, resource);
  columns.push_back(::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32},size,
                                                 ::cudf::mask_state::UNALLOCATED,stream,resource));
  GatherSrid fill_labels{rows,states.states,states.row_srid,states.identity.srid,
                   columns.back()->mutable_view().data<std::int32_t>()};
  require_cuda(cub::DeviceFor::Bulk(count,fill_labels,stream.get()),"gather streamed point SRIDs");
  lease.release("release streamed point row states");
  if (gathered == nullptr || gathered->num_columns() != 1 ||
      gathered->num_rows() != size) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "streamed point row states");
  }
  auto labels=std::move(columns.back());columns.pop_back();
  columns.push_back(std::move(gathered->release().front()));
  columns.push_back(std::move(labels));
  return std::make_unique<::cudf::table>(std::move(columns));
}

PointRowGeometry::PointRowGeometry(
    cugeo_geometry_cuda_context* spatial_context, ::cudf::column_view const& x,
    ::cudf::column_view const& y, ::cudf::column_view const& state,
    ::cudf::column_view const* srid,cugeo_geometry_cuda_geometry_identity identity, CUcontext cuda_context,
    std::int32_t device_ordinal, ::cuda::stream_ref stream)
    : rows_(static_cast<std::uint64_t>(x.size())), identity_(identity)
{
  if (spatial_context == nullptr || x.type().id() != ::cudf::type_id::FLOAT64 ||
      y.type().id() != ::cudf::type_id::FLOAT64 ||
      state.type().id() != ::cudf::type_id::UINT8 || y.size() != x.size() ||
      state.size() != x.size() || x.nullable() || y.nullable() ||
      state.nullable() || (identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE) != (srid!=nullptr) ||
      (srid!=nullptr && (srid->type().id()!=::cudf::type_id::INT32 || srid->size()!=x.size() || srid->nullable()))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "streamed point row geometry");
  }
  if (rows_ > std::numeric_limits<std::uint64_t>::max() / 32) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "streamed point row geometry rows");
  }
  auto shape = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
  shape.geometry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  shape.geometry.kind = CUGEO_GEOMETRY_CUDA_POINT;
  shape.geometry.rows = rows_;
  shape.geometry.vertices = rows_;
  shape.geometry.coordinate_stride_bytes = 32;
  shape.geometry.coordinates_bytes = rows_ * 32;
  shape.geometry.states_bytes = rows_;
  shape.geometry.dimensions_bytes = rows_;
  shape.geometry.identity = identity_;
  shape.geometry.row_srid_bytes=srid!=nullptr ? rows_*sizeof(std::int32_t) : 0;
  // Every row is XY (WritePointRow), the evidence a Point upload reports.
  shape.family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
  shape.axes_mask = rows_ == 0 ? 0u : static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY);
  shape.cuda_context = cuda_context;
  shape.producer_stream = reinterpret_cast<CUstream>(stream.get());
  shape.device_ordinal = device_ordinal;
  PointFill fill{{x.data<double>(), y.data<double>(), state.data<std::uint8_t>(), srid!=nullptr ? srid->data<std::int32_t>() : nullptr,
                  nullptr,nullptr,nullptr,nullptr},
                 rows_,
                 stream.get()};
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_geometry* geometry{};
  auto const status = cugeo_geometry_cuda_geometry_fill_device(spatial_context, &shape, fill_points, &fill,
                                                 &geometry, &stats, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || geometry == nullptr) {
    if (geometry != nullptr) cugeo_geometry_cuda_geometry_release(geometry);
    // A row CugeoGeometryCuda rejects (an unknown state) is bad data; other failures
    // keep their meaning.
    throw StatusError(map_decode_status(status),
                      spatial_diagnostic_message(diagnostic, "fill streamed point rows"));
  }
  geometry_ = geometry;
}

PointRowGeometry::~PointRowGeometry() noexcept
{
  if (geometry_ != nullptr) cugeo_geometry_cuda_geometry_release(geometry_);
}

cugeo_geometry_cuda_geometry_identity derived_point_identity(std::uint64_t basis_hi,
                                               std::uint64_t basis_lo,
                                               std::uint64_t salt) noexcept
{
  static std::atomic<std::uint64_t> derivations{0};
  auto const sequence = derivations.fetch_add(1, std::memory_order_relaxed);
  cugeo_geometry_cuda_geometry_identity identity{};
  identity.hi = mix(basis_hi ^ mix(salt ^ 0x73747265616d6564ULL));
  identity.lo = mix(basis_lo ^ mix(sequence ^ 0x706f696e74726f77ULL));
  if (identity.hi == 0) identity.hi = 1;
  if (identity.lo == 0) identity.lo = 1;
  identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
  identity.srid = 0;
  return identity;
}

}

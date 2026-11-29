// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: cuDF demanded-row mask/gather value support.
// Does not own: scalar authority, provider computation or persistent query state.
#include <cugeo/geometry/velox/interop/function_values.h>
#include <cugeo/geometry/velox/interop/columns.h>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cuda_runtime_api.h>

namespace cugeo::geometry::velox {
std::unique_ptr<::cudf::column> demandedRows(::cudf::table_view input, const CuGeoGeometryFunctionRecipe& recipe,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  if (recipe.radius_state==CUGEO_GEOMETRY_RADIUS_NULL) {
    ::cudf::numeric_scalar<bool> no(false,true,stream,resource);
    return ::cudf::make_column_from_scalar(no,input.num_rows(),stream,resource);
  }
  auto mask = ::cudf::is_valid(input.column(recipe.arguments[0]),stream,resource);
  for (uint32_t argument = 1; argument < recipe.argument_count; ++argument) {
    auto valid = ::cudf::is_valid(input.column(recipe.arguments[argument]),stream,resource);
    mask = ::cudf::binary_operation(mask->view(),valid->view(),::cudf::binary_operator::LOGICAL_AND,
        ::cudf::data_type{::cudf::type_id::BOOL8},stream,resource);
  }
  if (recipe.guard_channel!=UINT32_MAX) {
    mask = ::cudf::binary_operation(mask->view(),input.column(recipe.guard_channel),
        ::cudf::binary_operator::LOGICAL_AND,::cudf::data_type{::cudf::type_id::BOOL8},stream,resource);
    ::cudf::numeric_scalar<bool> no(false,true,stream,resource);
    mask = ::cudf::replace_nulls(mask->view(),no,stream,resource);
  }
  return mask;
}
void applyProviderValidity(::cudf::column& output, const ::cudf::column_view& valid,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  auto [mask,nulls] = ::cudf::bools_to_mask(valid,stream,resource);
  output.set_null_mask(std::move(*mask),nulls);
}
std::unique_ptr<::cudf::column> restoreDemandedRows(::cudf::column_view dense,
    ::cudf::column_view demand,::cuda::stream_ref stream,rmm::device_async_resource_ref resource) {
  // Stable compaction and this exclusive rank are inverses. Unselected rows
  // take the positive out-of-range index `dense.size()`, which NULLIFY turns
  // into SQL NULL. No negative-index interpretation or unbounded row map.
  auto bits=::cudf::cast(demand,::cudf::data_type{::cudf::type_id::INT32},stream,resource);
  auto rank=::cudf::scan(bits->view(),*::cudf::make_sum_aggregation<::cudf::scan_aggregation>(),
      ::cudf::scan_type::EXCLUSIVE,::cudf::null_policy::EXCLUDE,stream,resource);
  ::cudf::numeric_scalar<int32_t> absent(dense.size(),true,stream,resource);
  auto map=::cudf::copy_if_else(rank->view(),absent,demand,stream,resource);
  auto result=::cudf::gather(::cudf::table_view({dense}),map->view(),::cudf::out_of_bounds_policy::NULLIFY,
      stream,::cudf::memory_resources{resource,resource});
  auto restored=std::move(result->release()[0]);
  // NULLIFY leaves the payload of an out-of-range row unwritten.
  if (::cudf::is_fixed_width(restored->type()) && restored->has_nulls())
    zeroNullPayloads(restored->mutable_view(),stream);
  return restored;
}
std::unique_ptr<::cudf::column> nullColumn(uint32_t kind, ::cudf::size_type rows,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  if (kind==7) {
    ::cudf::string_scalar null("",false,stream,resource);
    return ::cudf::make_column_from_scalar(null,rows,stream,resource);
  }
  auto output = ::cudf::make_numeric_column(physicalColumnType(kind),rows,::cudf::mask_state::ALL_NULL,stream,resource);
  // Deterministic bytes under NULL make sanitizer evidence independent of
  // whether the next ordinary consumer loads its masked physical values.
  if (rows) CUDF_CUDA_TRY(cudaMemsetAsync(output->mutable_view().head<void>(),0,
      uint64_t(rows)*::cudf::size_of(output->type()),stream.get()));
  return output;
}
} // namespace cugeo::geometry::velox

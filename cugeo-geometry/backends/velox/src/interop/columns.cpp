// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: fragment-code mapping, declaration refusals over device tables and
// the Velox errors of WKB decode and export.
// Does not own: semantic binding, geometry validation or resource lifetime.
#include <cugeo/geometry/velox/interop/columns.h>
#include <cugeo/geometry/velox/errors/errors.h>
#include <cugeo/geometry/cudf_interop/interop/columns.hpp>
#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>
#include <velox/common/base/Exceptions.h>
#include <bit>
#include <string>
namespace cugeo::geometry::velox {
::cudf::data_type physicalColumnType(uint32_t kind) {
  switch (kind) {
    case 1: return ::cudf::data_type{::cudf::type_id::BOOL8};
    case 2: return ::cudf::data_type{::cudf::type_id::INT32};
    case 3: return ::cudf::data_type{::cudf::type_id::INT64};
    case 4: return ::cudf::data_type{::cudf::type_id::FLOAT64};
    case 5: case 6: case 7: return ::cudf::data_type{::cudf::type_id::STRING};
    default: VELOX_FAIL("unadmitted field type");
  }
}
CuGeoGeometryFamily declaredFamily(const CuGeoGeometryFragmentField& field) {
  VELOX_CHECK(field.kind == CUGEO_GEOMETRY_FIELD_GEOMETRY && std::has_single_bit(field.family_mask),
      "expected an admitted single-family geometry declaration");
  return std::countr_zero(field.family_mask) + 1;
}
cudf_interop::wkb_family wkbFamily(uint32_t family) {
  switch (family) {
    case 1: return cudf_interop::wkb_family::point;
    case 3: return cudf_interop::wkb_family::polygon;
    default: VELOX_FAIL("declared WKB requires the Point or Polygon family");
  }
}
void validateColumns(::cudf::table_view table, const std::vector<CuGeoGeometryFragmentField>& fields,
                     ::cuda::stream_ref stream,rmm::device_async_resource_ref mr) {
  std::vector<cudf_interop::column_declaration> declarations;
  for (const auto& field : fields) declarations.push_back({physicalColumnType(field.kind), field.nullable != 0});
  const auto mismatch=cudf_interop::find_column_mismatch(table,declarations,stream,mr);
  if (!mismatch) return;
  using reason=cudf_interop::column_mismatch::reason;
  const auto subject="column "+std::to_string(mismatch->column);
  switch (mismatch->kind) {
    case reason::count: refuse(RefusalClass::UnsupportedMeaning,"runtime input",
        "the column count differs from the fragment declarations");
    case reason::type: refuse(RefusalClass::UnsupportedMeaning,subject,"the runtime type differs from its declaration");
    case reason::null: refuse(RefusalClass::UnsupportedMeaning,subject,"a NULL contradicts the non-nullable declaration");
  }
  VELOX_UNREACHABLE();
}
cugeo::geometry::cuda::geometry decodeWkb(const cudf_interop::spatial_session& session, ::cudf::column_view column,
    uint32_t family, cugeo_geometry_cuda_geometry_identity identity, ::cuda::stream_ref producer,
    rmm::device_async_resource_ref mr, cudf_interop::wkb_decode_options options) {
  auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_geometry* raw=nullptr;
  const auto decoded=cudf_interop::decode_wkb(session.get(),session.cuda_context(),session.device(),
      column,wkbFamily(family),identity,producer,mr,&raw,&diagnostic,options);
  cugeo::geometry::cuda::geometry geometry(raw);
  checkDecode(decoded.status,diagnostic,identity.srid);
  require(!decoded.mismatch,RefusalClass::UnsupportedMeaning,"WKB column",
      "the data contradicts the declared family or XY axes");
  return geometry;
}
std::unique_ptr<::cudf::column> exportWkb(const cudf_interop::spatial_session& session, cugeo_geometry_cuda_geometry* geometry,
    uint64_t rows, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<::cudf::column> output;
  checkSpatial(cudf_interop::export_wkb(session.get(),geometry,rows,stream,mr,&output,&diagnostic),
      diagnostic);
  return output;
}
} // namespace cugeo::geometry::velox

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: WKB column descriptors over cuDF STRING columns, declared-family
// checks and device WKB export into cuDF.
// Does not own: semantic assurance, device resources, indexes or spatial kernels.
#include <cugeo/geometry/cudf_interop/interop/bytes.hpp>
#include <cugeo/geometry/cudf_interop/interop/geometry_export.hpp>
#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>
#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cugeo/geometry/cuda/api.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/device_buffer.hpp>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cugeo::geometry::cudf_interop {
cugeo_geometry_cuda_status describe_wkb_column(::cudf::column_view column, const byte_span& bytes, ::cuda::stream_ref producer,
    rmm::device_async_resource_ref mr, cugeo_geometry_cuda_cuda_wkb_column_desc* description,
    std::unique_ptr<::cudf::column>* empty_offsets, cugeo_geometry_cuda_diagnostic* diagnostic) {
  empty_offsets->reset();
  description->rows = column.size();
  if (bytes.offsets == nullptr) {
    if (column.size() != 0) throw std::invalid_argument("describe_wkb_column needs the byte span of a nonempty column");
    // cuDF's empty string column can lack offsets; create just the single
    // required zero metadata offset. No geometry bytes are synthesized.
    if (const auto status = zero_offsets(producer, mr, empty_offsets, diagnostic); status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      return status;
    }
    description->offsets = (*empty_offsets)->view().data<int32_t>();
    description->offsets_bytes = sizeof(int32_t);
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
  }
  if (bytes.offset_width == sizeof(int64_t)) description->flags |= CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64;
  description->offsets = static_cast<const int32_t*>(bytes.offsets);
  description->offsets_bytes = bytes.offsets_bytes;
  description->payload = bytes.chars;
  description->payload_bytes = bytes.chars_bytes;
  if (const auto validity = column_validity(column); validity.bits != nullptr) {
    description->validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    description->validity = validity.bits;
    description->validity_bytes = validity.bytes;
    description->validity_bit_offset = validity.bit_offset;
  }
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

wkb_decode decode_wkb(cugeo_geometry_cuda_context* context, CUcontext cuda, int32_t device,
    ::cudf::column_view column, wkb_family family, cugeo_geometry_cuda_geometry_identity identity,
    ::cuda::stream_ref producer, rmm::device_async_resource_ref mr,
    cugeo_geometry_cuda_geometry** output, cugeo_geometry_cuda_diagnostic* diagnostic, wkb_decode_options options) {
  if (!output) throw std::invalid_argument("decode_wkb: output is null");
  *output = nullptr;
  if (column.type().id() != ::cudf::type_id::STRING ||
      (family != wkb_family::any && family != wkb_family::point &&
       family != wkb_family::polygon && family != wkb_family::multipolygon))
    throw std::invalid_argument("declared WKB requires byte storage and a recognized family");
  auto description = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_wkb_column_desc>();
  description.kind = family == wkb_family::any ? CUGEO_GEOMETRY_CUDA_ANY :
                     family == wkb_family::point ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
  description.identity = identity;
  if (options.project_xy) description.flags |= CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY;
  if (options.explicit_srid) description.flags |= CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID;
  description.cuda_context = cuda;
  description.device_ordinal = device;
  description.producer_stream = producer.get();
  byte_span bytes;
  if (column.size() != 0 && view_bytes(column, false, producer, &bytes) != byte_span_fault::none)
    throw std::invalid_argument("WKB offsets must be signed Int32 or Int64");
  std::unique_ptr<::cudf::column> empty_offsets;
  if (const auto status = describe_wkb_column(column, bytes, producer, mr, &description, &empty_offsets, diagnostic);
      status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    return {status, false};
  }
  cugeo_geometry_cuda_geometry* geometry = nullptr;
  auto status = cugeo_geometry_cuda_geometry_decode_wkb_device(context, &description, &geometry, nullptr, diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) return {status, false};
  cugeo::geometry::cuda::geometry owned(geometry);
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  status = cugeo_geometry_cuda_geometry_get_info(context, geometry, &info, diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) return {status, false};
  const uint32_t mask = family == wkb_family::any       ? 127u
                        : family == wkb_family::point ? CUGEO_GEOMETRY_CUDA_FAMILY_POINT
                        : family == wkb_family::polygon ? CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON
                                                        : CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
  if ((info.family_mask & ~mask) != 0 || (info.axes_mask & ~CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) != 0) return {CUGEO_GEOMETRY_CUDA_SUCCESS, true};
  *output = owned.release();
  return {CUGEO_GEOMETRY_CUDA_SUCCESS, false};
}
cugeo_geometry_cuda_status export_wkb(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry,
    uint64_t rows, ::cuda::stream_ref stream, rmm::device_async_resource_ref resource,
    std::unique_ptr<::cudf::column>* output, cugeo_geometry_cuda_diagnostic* diagnostic) {
  output->reset();
  constexpr auto row_bound = uint64_t(std::numeric_limits<::cudf::size_type>::max());
  if (rows >= row_bound) {
    diagnostic->status = CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
    std::snprintf(diagnostic->message, sizeof(diagnostic->message),
        "a WKB export of %llu rows exceeds the %llu rows of a cuDF STRING column", (unsigned long long)rows,
        (unsigned long long)(row_bound - 1));
    return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
  }
  auto owner = std::make_shared<geometry_export>();
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto status = cugeo_geometry_cuda_geometry_get_info(context, geometry, &info, diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
    return status;
  const auto flags = info.kind == CUGEO_GEOMETRY_CUDA_WKB && info.identity.srid
                         ? static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB)
                         : 0u;
  status = owner->run(context, geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, flags, 0, rows, 0, 0, {}, diagnostic);
  if (status!=CUGEO_GEOMETRY_CUDA_SUCCESS) return status;
  // cuDF's device Arrow importer does not admit Binary in this closure.
  // Adapt the public Binary buffers to its byte-string physical layout;
  // the engine output remains VARBINARY and no UTF-8 claim is introduced.
  const auto& array=owner->array();
  if (!owner->schema().format || std::strcmp(owner->schema().format,"Z")!=0 ||
      array.length!=int64_t(rows) || array.offset || array.n_buffers!=3 ||
      array.n_children || array.dictionary || !array.buffers)
    throw std::runtime_error("unexpected SDK WKB Arrow layout");
  // Destroyed on return or unwind: waits for the copy, then releases owner.
  stream_retention retention;
  return copy_wkb_export(std::move(owner), {}, std::nullopt, stream, resource, retention, output,
      diagnostic);
}

cugeo_geometry_cuda_status copy_wkb_export(std::shared_ptr<const geometry_export> exported, const wkb_copy_bounds& bounds,
    std::optional<uint64_t> longest_row, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr,
    stream_retention& retention, std::unique_ptr<::cudf::column>* output, cugeo_geometry_cuda_diagnostic* diagnostic) {
  output->reset();
  if (!exported) throw std::invalid_argument("copy_wkb_export: no export");
  constexpr auto int32_max = uint64_t(std::numeric_limits<int32_t>::max());
  if (bounds.int32_payload > int32_max || (bounds.row && *bounds.row > int32_max))
    throw std::invalid_argument("copy_wkb_export: a bound exceeds INT32_MAX");
  if (!bounds.row && !bounds.keep_int64)
    throw std::invalid_argument("copy_wkb_export: an unbounded row requires Int64 offsets");
  if (!exported->schema().format ||
      (std::strcmp(exported->schema().format, "Z") != 0 && std::strcmp(exported->schema().format, "U") != 0))
    throw std::invalid_argument("copy_wkb_export: the export does not have Int64 offsets");
  // The export retains SDK storage its release frees without ordering after
  // the copy's reads: retention holds it past them, on every exit.
  struct retain_on_exit final {
    stream_retention& retention;
    ::cuda::stream_ref stream;
    std::shared_ptr<const geometry_export>& exported;
    ~retain_on_exit() { retention.retain(stream, std::move(exported)); }
  } const retained{retention, stream, exported};
  const auto view = export_wkb_view(exported->array(), ::cudf::type_id::INT64);
  const auto payload = exported->info().payload_bytes;
  if (bounds.row && payload > *bounds.row) {
    if (!longest_row) {
      std::vector<int64_t> offsets(size_t(view.size()) + 1);
      CUDF_CUDA_TRY(cudaMemcpyAsync(offsets.data(), view.child(0).head(), offsets.size() * sizeof(int64_t),
          cudaMemcpyDeviceToHost, stream.get()));
      CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
      uint64_t longest = 0;
      for (size_t row = 0; row + 1 < offsets.size(); ++row)
        longest = std::max(longest, uint64_t(offsets[row + 1] - offsets[row]));
      longest_row = longest;
    }
    if (*longest_row > *bounds.row) {
      diagnostic->status = CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
      std::snprintf(diagnostic->message, sizeof(diagnostic->message),
          "a row of %llu bytes exceeds the %llu-byte bound of a libcudf string", (unsigned long long)*longest_row,
          (unsigned long long)*bounds.row);
      return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
    }
  }
  // Each piece is copied from mr; copying the STRING view whole would take
  // libcudf temporaries from the current resource for a nullable view.
  auto offsets = bounds.keep_int64 || payload > bounds.int32_payload
      ? std::make_unique<::cudf::column>(view.child(0), stream, mr)
      : ::cudf::cast(view.child(0), ::cudf::data_type{::cudf::type_id::INT32}, stream, mr);
  rmm::device_buffer chars{view.head(), payload, stream, mr};
  *output = ::cudf::make_strings_column(view.size(), std::move(offsets), std::move(chars), view.null_count(),
      ::cudf::copy_bitmask(view, stream, mr));
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
} // namespace cugeo::geometry::cudf_interop

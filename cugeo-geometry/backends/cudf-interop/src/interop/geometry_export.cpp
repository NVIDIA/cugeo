// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the Arrow C Device roots of an SDK geometry export and the libcudf
// views over them.
// Does not own: the encodings, or the copy of an export into a column.
#include <cugeo/geometry/cudf_interop/interop/geometry_export.hpp>
#include <cugeo/geometry/cuda/api.hpp>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace cugeo::geometry::cudf_interop {
namespace {
const ::cudf::bitmask_type* validity_of(const ArrowArray& array) noexcept {
  return static_cast<const ::cudf::bitmask_type*>(array.buffers[0]);
}
} // namespace

geometry_export::geometry_export() noexcept {
  schema_.release = nullptr;
  array_.array.release = nullptr;
}
geometry_export::~geometry_export() { reset(); }

bool geometry_export::reset() noexcept {
  outcome_ = nullptr;
  if (array_.array.release != nullptr) array_.array.release(&array_.array);
  if (schema_.release != nullptr) schema_.release(&schema_);
  return array_.array.release == nullptr && schema_.release == nullptr;
}

void geometry_export::adopt_for_test(cugeo_geometry_cuda_context* context, ArrowSchema schema, ArrowDeviceArray array,
                            const cugeo_geometry_cuda_geometry_export_info& info) noexcept {
  reset();
  context_ = context;
  schema_ = schema;
  array_ = array;
  info_ = info;
}

cugeo_geometry_cuda_status geometry_export::run(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry, uint32_t encoding,
                                  uint32_t flags, uint64_t first_row, uint64_t row_count,
                                  uint32_t geometry_type, uint32_t decimal_digits,
                                 std::span<const int32_t> effective_srids,
                                  cugeo_geometry_cuda_diagnostic* diagnostic) {
  reset();
  context_ = context;
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
  request.encoding = encoding;
  request.flags = flags;
  request.first_row = first_row;
  request.row_count = row_count;
  request.effective_srids = effective_srids.empty() ? nullptr : effective_srids.data();
  request.effective_srids_bytes = effective_srids.size_bytes();
  request.geometry_type = geometry_type;
  request.decimal_digits = decimal_digits;
  info_ = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_export_info>();
  return cugeo_geometry_cuda_geometry_export_arrow_device(context, geometry, &request, &schema_, &array_, &info_, nullptr,
                                            diagnostic);
}

cugeo_geometry_cuda_status geometry_export::enqueue_wkb(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry,
                                          uint32_t flags, uint64_t first_row, uint64_t row_count,
                                          CUstream stream, uint64_t* outcome,
                                         std::span<const int32_t> effective_srids,
                                          cugeo_geometry_cuda_diagnostic* diagnostic) {
  reset();
  context_ = context;
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
  request.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;
  request.flags = flags;
  request.first_row = first_row;
  request.row_count = row_count;
  request.effective_srids = effective_srids.empty() ? nullptr : effective_srids.data();
  request.effective_srids_bytes = effective_srids.size_bytes();
  request.stream = stream;
  request.outcome = outcome;
  info_ = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_export_info>();
  const auto status = cugeo_geometry_cuda_geometry_export_arrow_device(context, geometry, &request, &schema_, &array_, &info_,
                                                         nullptr, diagnostic);
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) outcome_ = outcome;
  return status;
}

wkb_export_spans geometry_export::written_wkb() const {
  if (outcome_ == nullptr || array_.array.release == nullptr)
    throw std::invalid_argument("written_wkb: no stream-ordered WKB export is held");
  const auto& array = array_.array;
  const bool narrow = schema_.format != nullptr && std::strcmp(schema_.format, "z") == 0;
  if (array.n_buffers != 3 || array.offset != 0 || array.length < 0 || array.buffers == nullptr ||
      (!narrow && (schema_.format == nullptr || std::strcmp(schema_.format, "Z") != 0)))
    throw std::runtime_error("unexpected SDK stream-ordered WKB Arrow layout");
  const auto base = reinterpret_cast<uintptr_t>(info_.allocation_base);
  const auto end = base + info_.allocation_bytes;
  const auto payload = reinterpret_cast<uintptr_t>(array.buffers[2]);
  const auto rows = uint64_t(array.length);
  wkb_export_spans spans;
  spans.buffers[0] = {array.buffers[0], (rows + 511) / 512 * 64, nullptr};
  spans.buffers[1] = {array.buffers[1], (rows + 1) * (narrow ? 4 : 8), nullptr};
  spans.buffers[2] = {array.buffers[2], payload <= end ? end - payload : 0,
                      outcome_ + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES};
  auto floor = base;
  for (const auto& span : spans.buffers) {
    const auto start = reinterpret_cast<uintptr_t>(span.data);
    if (start < floor || start > end || span.bytes > end - start)
      throw std::runtime_error(
          "the SDK's WKB buffers are not ordered, disjoint spans within its export allocation");
    floor = start + span.bytes;
  }
  spans.failure = outcome_ + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE;
  return spans;
}

::cudf::column_view export_wkb_view(const ArrowArray& array, ::cudf::type_id offsets_type) {
  const auto rows = static_cast<::cudf::size_type>(array.length);
  ::cudf::column_view offsets{::cudf::data_type{offsets_type}, rows + 1, array.buffers[1], nullptr, 0};
  return ::cudf::column_view{::cudf::data_type{::cudf::type_id::STRING}, rows, array.buffers[2], validity_of(array),
                           static_cast<::cudf::size_type>(array.null_count), 0, {offsets}};
}

::cudf::column_view export_bbox_view(const ArrowArray& array) {
  const auto rows = static_cast<::cudf::size_type>(array.length);
  const auto nulls = static_cast<::cudf::size_type>(array.null_count);
  std::vector<::cudf::column_view> children;
  for (int64_t k = 0; k < array.n_children; ++k) {
    const auto& child = *array.children[k];
    children.emplace_back(::cudf::data_type{::cudf::type_id::FLOAT64}, rows, child.buffers[1], validity_of(child), nulls);
  }
  return ::cudf::column_view{::cudf::data_type{::cudf::type_id::STRUCT}, rows, nullptr, validity_of(array), nulls, 0,
                           children};
}
} // namespace cugeo::geometry::cudf_interop

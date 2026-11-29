// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "text_offsets.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"

#include <cub/device/device_for.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/unary.hpp>
#include <rmm/device_buffer.hpp>

#include <cstdint>
#include <limits>
#include <utility>

#ifdef CUB_DETAIL_DEBUG_ENABLE_SYNC
#error "CUB_DETAIL_DEBUG_ENABLE_SYNC changes asynchronous query execution semantics"
#endif

namespace cugeo::geometry::cudf::detail {
namespace {

struct Narrow final {
  std::int64_t const* wide;
  std::int32_t* narrow;
  __device__ void operator()(::cudf::size_type i) const {
    narrow[i] = static_cast<std::int32_t>(wide[i]);
  }
};

}

::cudf::type_id text_offsets_width(std::int64_t chars) {
  return chars >= ::cudf::strings::get_offset64_threshold() ? ::cudf::type_id::INT64
                                                          : ::cudf::type_id::INT32;
}

TextOffsetsColumn text_offsets_column(rmm::device_uvector<std::int64_t>& offsets,
                                      std::int64_t chars, ::cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr) {
  if (offsets.is_empty() ||
      offsets.size() - 1 > static_cast<std::size_t>(std::numeric_limits<::cudf::size_type>::max())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "text column offsets");
  }
  auto const entries = static_cast<::cudf::size_type>(offsets.size());
  if (text_offsets_width(chars) == ::cudf::type_id::INT64) {
    return {std::make_unique<::cudf::column>(std::move(offsets), rmm::device_buffer{}, 0), nullptr};
  }
  auto column = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, entries,
                                              ::cudf::mask_state::UNALLOCATED, stream, mr);
  auto* narrow = column->mutable_view().data<std::int32_t>();
  return {std::move(column), narrow};
}

std::unique_ptr<::cudf::column> text_column(rmm::device_uvector<std::int64_t> offsets,
                                          rmm::device_buffer chars, ::cuda::stream_ref stream,
                                          rmm::device_async_resource_ref mr) {
  if (offsets.is_empty() ||
      offsets.size() - 1 > static_cast<std::size_t>(std::numeric_limits<::cudf::size_type>::max())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "text column offsets");
  }
  auto const rows = static_cast<::cudf::size_type>(offsets.size() - 1);
  std::unique_ptr<::cudf::column> offsets_column;
  if (text_offsets_width(static_cast<std::int64_t>(chars.size())) == ::cudf::type_id::INT64) {
    offsets_column = std::make_unique<::cudf::column>(std::move(offsets), rmm::device_buffer{}, 0);
  } else {
    offsets_column = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32},
                                                   rows + 1, ::cudf::mask_state::UNALLOCATED,
                                                   stream, mr);
    require_cuda(
        cub::DeviceFor::Bulk(rows + 1,
                             Narrow{offsets.data(),
                                    offsets_column->mutable_view().data<std::int32_t>()},
                             stream.get()),
        "text offsets");
  }
  return ::cudf::make_strings_column(rows, std::move(offsets_column), std::move(chars), 0, {});
}

std::unique_ptr<::cudf::column> with_text_offsets_width(std::unique_ptr<::cudf::column> column,
                                                      ::cudf::type_id width,
                                                      ::cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr) {
  if (width != ::cudf::type_id::INT32 && width != ::cudf::type_id::INT64) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "text offsets width");
  }
  if (column == nullptr || column->type().id() != ::cudf::type_id::STRING ||
      column->num_children() != 1 || column->child(0).type().id() == width) {
    return column;
  }
  auto const size = column->size();
  auto const null_count = column->null_count();
  if (width == ::cudf::type_id::INT32 &&
      ::cudf::strings_column_view{column->view()}.chars_size(stream) >
        std::int64_t{std::numeric_limits<std::int32_t>::max()}) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                      "a text column of more than 2^31 - 1 bytes has no Int32 offsets");
  }
  auto contents = column->release();
  auto offsets =
      ::cudf::cast(contents.children.at(0)->view(), ::cudf::data_type{width}, stream, mr);
  auto chars = contents.data == nullptr ? rmm::device_buffer{0, stream, mr}
                                        : std::move(*contents.data);
  auto mask = contents.null_mask == nullptr ? rmm::device_buffer{0, stream, mr}
                                            : std::move(*contents.null_mask);
  return ::cudf::make_strings_column(size, std::move(offsets), std::move(chars), null_count,
                                   std::move(mask));
}

}

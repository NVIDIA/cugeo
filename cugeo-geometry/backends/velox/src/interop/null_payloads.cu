// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: zeroing fixed-width payloads under NULL rows in place.
// Does not own: validity, value computation or allocation.
#include <cugeo/geometry/velox/interop/function_values.h>
#include <cudf/column/column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cstdint>

namespace cugeo::geometry::velox {
namespace {
template<class Word>
__global__ void zeroNullRows(Word* data, const ::cudf::bitmask_type* mask, ::cudf::size_type offset,
    ::cudf::size_type rows) {
  const auto stride=std::int64_t(gridDim.x)*blockDim.x;
  for (auto row=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x; row<rows; row+=stride)
    if (!::cudf::bit_is_set(mask,offset+::cudf::size_type(row))) data[offset+row]=Word{};
}
template<class Word>
void launch(::cudf::mutable_column_view column, ::cuda::stream_ref stream) {
  constexpr int threads=256;
  const auto blocks=int((std::int64_t(column.size())+threads-1)/threads);
  zeroNullRows<<<blocks,threads,0,stream.get()>>>(static_cast<Word*>(column.head()),
      column.null_mask(),column.offset(),column.size());
}
} // namespace

void zeroNullPayloads(::cudf::mutable_column_view column, ::cuda::stream_ref stream) {
  CUDF_EXPECTS(::cudf::is_fixed_width(column.type()),"zeroNullPayloads takes a fixed-width column");
  if (!column.nullable() || column.size()==0) return;
  // One aligned store per row: cuDF fixed-width elements are 1, 2, 4, 8 or 16 bytes.
  switch (::cudf::size_of(column.type())) {
    case 1: launch<std::uint8_t>(column,stream); break;
    case 2: launch<std::uint16_t>(column,stream); break;
    case 4: launch<std::uint32_t>(column,stream); break;
    case 8: launch<std::uint64_t>(column,stream); break;
    case 16: launch<uint4>(column,stream); break;
    default: CUDF_FAIL("zeroNullPayloads: unsupported element width");
  }
  CUDF_CHECK_CUDA(stream.get());
}
} // namespace cugeo::geometry::velox

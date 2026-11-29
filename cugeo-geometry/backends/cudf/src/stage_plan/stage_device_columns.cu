// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_row_flags.cuh"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "validity_bitmap.cuh"

#include <cub/device/device_for.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/atomic>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/valid_if.cuh>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <limits>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

struct GeometryLabel final {
  std::uint8_t const* states;
  std::int32_t const* labels;
  std::int32_t uniform;
  std::int32_t* output;
  __device__ void operator()(std::int64_t row) const {
    output[row]=states[row]==0 ? 0 : labels ? labels[row] : uniform;
  }
};

struct NonNullRow final {
  std::uint8_t const* states;
  bool* output;
  __device__ void operator()(std::int64_t row) const { output[row] = states[row] != 0; }
};

struct alignas(16) Bytes16 final {
  std::uint64_t low;
  std::uint64_t high;
};

template <typename T>
struct Fill final {
  T* output;
  T value;
  __device__ void operator()(std::int64_t row) const { output[row] = value; }
};

template <typename T>
struct Broadcast final {
  T* output;
  T const* value;
  __device__ void operator()(std::int64_t row) const { output[row] = *value; }
};

struct RepeatBytes final {
  char* output;
  char const* value;
  std::int64_t size;
  __device__ void operator()(std::int64_t byte) const { output[byte] = value[byte % size]; }
};

struct StrideOffsets final {
  std::int32_t* output;
  std::int32_t stride;
  __device__ void operator()(std::int64_t row) const {
    output[row] = static_cast<std::int32_t>(row) * stride;
  }
};

template <typename T>
struct Offset final {
  std::uint64_t const* ids;
  T* output;
  std::uint64_t base;
  __device__ void operator()(std::int64_t row) const {
    output[row] = static_cast<T>(ids[row] - base);
  }
};

// The sort key of a row's label: the label when it is in [0, groups), else
// `groups`, which orders after every kept row.
struct LabelKey final {
  std::int32_t const* labels;
  std::uint32_t groups;
  std::uint32_t* keys;
  std::int32_t* positions;
  __device__ void operator()(std::int64_t row) const {
    auto const label = labels[row];
    keys[row] = label >= 0 && static_cast<std::uint32_t>(label) < groups
                    ? static_cast<std::uint32_t>(label)
                    : groups;
    positions[row] = static_cast<std::int32_t>(row);
  }
};

struct Shift final {
  std::int32_t const* input;
  std::int32_t* output;
  std::int32_t delta;
  __device__ void operator()(std::int64_t row) const { output[row] = input[row] + delta; }
};

struct ProductRows final {
  std::uint64_t first;
  std::uint64_t inner_rows;
  std::int32_t* outer;
  std::int32_t* inner;
  __device__ void operator()(std::int64_t row) const {
    auto const position = first + static_cast<std::uint64_t>(row);
    outer[row] = static_cast<std::int32_t>(position / inner_rows);
    inner[row] = static_cast<std::int32_t>(position % inner_rows);
  }
};

struct FlagRows final {
  std::int32_t const* rows;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;
  std::uint8_t* flags;
  ::cudf::size_type count;
  __device__ void operator()(std::int64_t entry) const {
    if (mask != nullptr && !::cudf::bit_is_set(mask, offset + static_cast<::cudf::size_type>(entry))) {
      return;
    }
    auto const row = rows[entry];
    if (row < 0 || row >= count) return;
    // Entries may repeat a row.
    flag_row(flags, row);
  }
};

struct FirstOfId final {
  std::uint64_t const* ids;
  std::uint8_t* flags;
  __device__ void operator()(std::int64_t row) const {
    flags[row] = row == 0 || ids[row] != ids[row - 1] ? 1 : 0;
  }
};

struct BooleanPresent final {
  bool const* values;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;
  __device__ bool operator()(::cudf::size_type row) const {
    auto const index = offset + row;
    return (mask == nullptr || ::cudf::bit_is_set(mask, index)) && values[index];
  }
};

struct PresentOne final {
  BooleanPresent present;
  __device__ std::int32_t operator()(::cudf::size_type row) const { return present(row) ? 1 : 0; }
};

struct BooleanCodes final {
  bool const* values;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;
  bool const* present;
  std::uint8_t if_false, if_true;
  std::uint8_t* codes;
  __device__ void operator()(::cudf::size_type row) const {
    auto const valid = (mask == nullptr || ::cudf::bit_is_set(mask, offset + row)) &&
                       (present == nullptr || present[row]);
    codes[row] = valid ? (values[offset + row] ? if_true : if_false) : std::uint8_t{0};
  }
};

struct AndMasks final {
  ::cudf::bitmask_type const* left;
  ::cudf::bitmask_type const* right;
  ::cudf::bitmask_type* output;
  __device__ void operator()(std::int64_t word) const {
    output[word] = (left == nullptr ? ~::cudf::bitmask_type{0} : left[word]) &
                   (right == nullptr ? ~::cudf::bitmask_type{0} : right[word]);
  }
};

// A valid row's value; zero under a NULL row, whose value is never read.
template <typename T>
struct CopyValid final {
  T const* input;
  std::uint8_t const* mask;
  std::int64_t offset;
  T* output;
  __device__ void operator()(std::int64_t row) const {
    output[row] = bitmap_bit(mask, static_cast<std::uint64_t>(offset + row)) ? input[row] : T{};
  }
};

// Valid bits of word `word` among the first `rows` bits.
struct ValidBits final {
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type rows;
  __device__ std::uint32_t operator()(std::int64_t word) const {
    auto bits = mask[word];
    auto const first = word * 32;
    if (first + 32 > rows) bits &= (::cudf::bitmask_type{1} << (rows - first)) - 1;
    return static_cast<std::uint32_t>(__popc(bits));
  }
};

struct Sequence32 final {
  std::uint32_t* output;
  __device__ void operator()(std::int64_t row) const {
    output[row] = static_cast<std::uint32_t>(row);
  }
};

struct GatherKeyed final {
  std::uint32_t const* order;
  std::uint32_t const* sources;
  std::uint64_t const* rows;
  std::uint32_t* sources_out;
  std::uint64_t* rows_out;
  __device__ void operator()(std::int64_t row) const {
    sources_out[row] = sources[order[row]];
    rows_out[row] = rows[order[row]];
  }
};

template <typename Op>
void bulk(::cudf::size_type rows, Op op, ::cuda::stream_ref stream, char const* subject) {
  if (rows == 0) return;
  require_cuda(cub::DeviceFor::Bulk(static_cast<std::int64_t>(rows), op, stream.get()), subject);
}

template <typename T>
void fill(void* output, std::uint64_t value, ::cudf::size_type rows, ::cuda::stream_ref stream) {
  bulk(rows, Fill<T>{static_cast<T*>(output), static_cast<T>(value)}, stream,
       "fill a constant column");
}

template <typename T>
void broadcast(void* output, void const* value, ::cudf::size_type rows, ::cuda::stream_ref stream) {
  bulk(rows, Broadcast<T>{static_cast<T*>(output), static_cast<T const*>(value)}, stream,
       "broadcast a scalar");
}

template <typename T>
void copy_valid(::cudf::column_view view, void* output, ::cuda::stream_ref stream) {
  bulk(view.size(),
       CopyValid<T>{static_cast<T const*>(view.head()) + view.offset(),
                    reinterpret_cast<std::uint8_t const*>(view.null_mask()), view.offset(),
                    static_cast<T*>(output)},
       stream, "copy valid values");
}

// The device address of a fixed-width scalar's value (null otherwise).
struct ScalarData final {
  template <typename T>
  void const* operator()(::cudf::scalar const& value) const {
    if constexpr (::cudf::is_fixed_width<T>()) {
      return static_cast<::cudf::scalar_type_t<T> const&>(value).data();
    } else {
      return nullptr;
    }
  }
};

std::int32_t read_count(std::int32_t const* count, ::cuda::stream_ref stream, char const* subject) {
  std::int32_t host{};
  require_cuda(
      cudaMemcpyAsync(&host, count, sizeof(host), cudaMemcpyDeviceToHost, stream.get()),
      subject);
  require_cuda(cudaStreamSynchronize(stream.get()), subject);
  return host;
}

std::unique_ptr<::cudf::column> owned(::cudf::data_type type, ::cudf::size_type rows,
                                    rmm::device_buffer&& data, ::cuda::stream_ref stream) {
  data.resize(static_cast<std::size_t>(rows) * ::cudf::size_of(type), stream);
  return std::make_unique<::cudf::column>(type, rows, std::move(data), rmm::device_buffer{}, 0);
}

void require_ids(::cudf::column_view ids, char const* subject) {
  if (ids.type().id() != ::cudf::type_id::UINT64 || ids.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, subject);
  }
}

}

std::unique_ptr<::cudf::column> constant_column(::cudf::data_type type, std::uint64_t value,
                                              ::cudf::size_type rows, ::cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr) {
  if (!(::cudf::is_integral(type) || ::cudf::is_floating_point(type)) ||
      (::cudf::is_boolean(type) && value > 1)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "constant column type");
  }
  auto column = ::cudf::make_numeric_column(type, rows, ::cudf::mask_state::UNALLOCATED, stream, mr);
  auto* data = column->mutable_view().head();
  switch (::cudf::size_of(type)) {
    case 1: fill<std::uint8_t>(data, value, rows, stream); break;
    case 2: fill<std::uint16_t>(data, value, rows, stream); break;
    case 4: fill<std::uint32_t>(data, value, rows, stream); break;
    case 8: fill<std::uint64_t>(data, value, rows, stream); break;
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "constant column width");
  }
  return column;
}

std::unique_ptr<::cudf::column> null_text_column(::cudf::size_type rows, ::cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr) {
  auto offsets = constant_column(::cudf::data_type{::cudf::type_id::INT32}, 0, rows + 1, stream, mr);
  return ::cudf::make_strings_column(
      rows, std::move(offsets), rmm::device_buffer{0, stream, mr}, rows,
      ::cudf::create_null_mask(rows, ::cudf::mask_state::ALL_NULL, stream, mr));
}

std::unique_ptr<::cudf::column> broadcast_scalar(::cudf::scalar const& value, bool valid,
                                               ::cudf::size_type rows, ::cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr) {
  auto const type = value.type();
  if (type.id() == ::cudf::type_id::STRING && !valid) return null_text_column(rows, stream, mr);
  if (type.id() == ::cudf::type_id::STRING) {
    // The scalar's byte count is host-known; its bytes stay on the device.
    auto const& text = static_cast<::cudf::string_scalar const&>(value);
    auto const size = static_cast<std::int64_t>(text.size());
    auto const bytes = size * rows;
    if (bytes > std::numeric_limits<std::int32_t>::max()) return nullptr;
    auto offsets = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, rows + 1,
                                                 ::cudf::mask_state::UNALLOCATED, stream, mr);
    require_cuda(cub::DeviceFor::Bulk(static_cast<std::int64_t>(rows) + 1,
                                      StrideOffsets{offsets->mutable_view().data<std::int32_t>(),
                                                    static_cast<std::int32_t>(size)},
                                      stream.get()),
                 "broadcast text offsets");
    rmm::device_buffer chars{static_cast<std::size_t>(bytes), stream, mr};
    if (bytes > 0) {
      require_cuda(cub::DeviceFor::Bulk(bytes,
                                        RepeatBytes{static_cast<char*>(chars.data()), text.data(),
                                                    size},
                                        stream.get()),
                   "broadcast text bytes");
    }
    return ::cudf::make_strings_column(rows, std::move(offsets), std::move(chars), 0,
                                     rmm::device_buffer{0, stream, mr});
  }
  if (!::cudf::is_fixed_width(type)) return nullptr;
  if (!valid) {
    auto column = ::cudf::make_fixed_width_column(type, rows, ::cudf::mask_state::ALL_NULL, stream, mr);
    require_cuda(cudaMemsetAsync(column->mutable_view().head(), 0,
                                 static_cast<std::size_t>(rows) * ::cudf::size_of(type),
                                 stream.get()),
                 "zero all-NULL payload");
    return column;
  }
  auto const* source = ::cudf::type_dispatcher(type, ScalarData{}, value);
  if (source == nullptr) return nullptr;
  auto column = ::cudf::make_fixed_width_column(type, rows, ::cudf::mask_state::UNALLOCATED, stream, mr);
  auto* data = column->mutable_view().head();
  switch (::cudf::size_of(type)) {
    case 1: broadcast<std::uint8_t>(data, source, rows, stream); break;
    case 2: broadcast<std::uint16_t>(data, source, rows, stream); break;
    case 4: broadcast<std::uint32_t>(data, source, rows, stream); break;
    case 8: broadcast<std::uint64_t>(data, source, rows, stream); break;
    case 16: broadcast<Bytes16>(data, source, rows, stream); break;
    default: return nullptr;
  }
  return column;
}

std::unique_ptr<::cudf::column> copy_column(::cudf::column_view view, ::cuda::stream_ref stream,
                                          rmm::device_async_resource_ref mr) {
  if (!view.nullable() || !::cudf::is_fixed_width(view.type())) {
    return std::make_unique<::cudf::column>(view, stream, mr);
  }
  // libcudf's copy reads the values under NULL rows and, at offset zero, the
  // whole padded mask allocation: bytes no producer has to write.
  auto const rows = view.size();
  rmm::device_buffer data(static_cast<std::size_t>(rows) * ::cudf::size_of(view.type()), stream,
                          mr);
  rmm::device_buffer mask(::cudf::bitmask_allocation_size_bytes(rows), stream, mr);
  switch (::cudf::size_of(view.type())) {
    case 1: copy_valid<std::uint8_t>(view, data.data(), stream); break;
    case 2: copy_valid<std::uint16_t>(view, data.data(), stream); break;
    case 4: copy_valid<std::uint32_t>(view, data.data(), stream); break;
    case 8: copy_valid<std::uint64_t>(view, data.data(), stream); break;
    case 16: copy_valid<Bytes16>(view, data.data(), stream); break;
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "copy column width");
  }
  bulk(static_cast<::cudf::size_type>(mask.size() / sizeof(::cudf::bitmask_type)),
       RepackWord<::cudf::bitmask_type>{reinterpret_cast<std::uint8_t const*>(view.null_mask()),
                                     static_cast<std::uint64_t>(view.offset()), rows,
                                     static_cast<::cudf::bitmask_type*>(mask.data())},
       stream, "copy a validity mask");
  return std::make_unique<::cudf::column>(view.type(), rows, std::move(data), std::move(mask),
                                        view.null_count());
}

std::unique_ptr<::cudf::column> offset_ids(::cudf::column_view ids, std::uint64_t base,
                                         ::cudf::data_type type, ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr) {
  require_ids(ids, "offset ids input");
  auto column =
      ::cudf::make_numeric_column(type, ids.size(), ::cudf::mask_state::UNALLOCATED, stream, mr);
  auto const* input = ids.data<std::uint64_t>();
  switch (type.id()) {
    case ::cudf::type_id::UINT64:
      bulk(ids.size(),
           Offset<std::uint64_t>{input, column->mutable_view().data<std::uint64_t>(), base},
           stream, "offset ids");
      break;
    case ::cudf::type_id::INT32:
      bulk(ids.size(),
           Offset<std::int32_t>{input, column->mutable_view().data<std::int32_t>(), base},
           stream, "offset ids");
      break;
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "offset ids type");
  }
  return column;
}

std::unique_ptr<::cudf::column> lower_bound_ids(::cudf::column_view ids,
                                              ::cudf::column_view needles,
                                              ::cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr) {
  require_ids(ids, "lower bound ids input");
  require_ids(needles, "lower bound needles input");
  if (ids.is_empty())
    return constant_column(::cudf::data_type{::cudf::type_id::UINT64}, 0, needles.size(), stream, mr);
  auto column = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT64}, needles.size(),
                                          ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (!needles.is_empty()) {
    thrust::lower_bound(rmm::exec_policy_nosync{stream, mr}, ids.begin<std::uint64_t>(),
                        ids.end<std::uint64_t>(), needles.begin<std::uint64_t>(),
                        needles.end<std::uint64_t>(), column->mutable_view().data<std::uint64_t>());
  }
  return column;
}

std::unique_ptr<::cudf::column> shift_positions(::cudf::column_view positions, std::int32_t delta,
                                              ::cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr) {
  if (positions.type().id() != ::cudf::type_id::INT32 || positions.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "shift positions input");
  }
  auto column = ::cudf::make_numeric_column(positions.type(), positions.size(),
                                          ::cudf::mask_state::UNALLOCATED, stream, mr);
  bulk(positions.size(),
       Shift{positions.data<std::int32_t>(), column->mutable_view().data<std::int32_t>(), delta},
       stream, "shift positions");
  return column;
}

ProductRowPairs product_row_pairs(std::uint64_t first, ::cudf::size_type rows,
                                  ::cudf::size_type outer_rows, ::cudf::size_type inner_rows,
                                  ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto const total = static_cast<std::uint64_t>(std::max(outer_rows, 0)) *
                     static_cast<std::uint64_t>(std::max(inner_rows, 0));
  if (rows < 0 || outer_rows < 0 || inner_rows <= 0 || first > total ||
      static_cast<std::uint64_t>(rows) > total - first) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "product row pairs input");
  }
  auto const int32 = ::cudf::data_type{::cudf::type_id::INT32};
  ProductRowPairs pairs{
      ::cudf::make_numeric_column(int32, rows, ::cudf::mask_state::UNALLOCATED, stream, mr),
      ::cudf::make_numeric_column(int32, rows, ::cudf::mask_state::UNALLOCATED, stream, mr)};
  bulk(rows,
       ProductRows{first, static_cast<std::uint64_t>(inner_rows),
                   pairs.outer->mutable_view().data<std::int32_t>(),
                   pairs.inner->mutable_view().data<std::int32_t>()},
       stream, "product row pairs");
  return pairs;
}

rmm::device_buffer cleared_row_flags(::cudf::size_type count, ::cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr) {
  if (count < 0) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "row flags count");
  constexpr std::size_t kWord = sizeof(std::uint32_t);
  auto const bytes = (static_cast<std::size_t>(count) + kWord - 1) / kWord * kWord;
  rmm::device_buffer data(bytes, stream, mr);
  if (bytes > 0) {
    require_cuda(cudaMemsetAsync(data.data(), 0, bytes, stream.get()), "clear row flags");
  }
  return data;
}

std::unique_ptr<::cudf::column> row_flag_column(rmm::device_buffer flags, ::cudf::size_type count) {
  return std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::BOOL8}, count,
                                        std::move(flags), rmm::device_buffer{}, 0);
}

std::unique_ptr<::cudf::column> row_flags(::cudf::column_view rows, ::cudf::size_type count,
                                        ::cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr) {
  if (rows.type().id() != ::cudf::type_id::INT32 || count < 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "row flags input");
  }
  auto data = cleared_row_flags(count, stream, mr);
  bulk(rows.size(),
       FlagRows{rows.data<std::int32_t>(), rows.nullable() ? rows.null_mask() : nullptr,
                rows.offset(), static_cast<std::uint8_t*>(data.data()), count},
       stream, "flag rows");
  return row_flag_column(std::move(data), count);
}

std::pair<rmm::device_buffer, ::cudf::size_type> boolean_mask(
    ::cudf::column_view values, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr,
    std::optional<::cudf::size_type> set_bits) {
  if (values.type().id() != ::cudf::type_id::BOOL8) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Boolean mask input type");
  }
  auto mask = ::cudf::create_null_mask(values.size(), ::cudf::mask_state::UNINITIALIZED, stream, mr);
  if (values.size() == 0) return {std::move(mask), 0};
  rmm::device_uvector<::cudf::size_type> count(1, stream, mr);
  // Only the completed count needs host memory; its initializer is device-side.
  require_cuda(cudaMemsetAsync(count.data(), 0, sizeof(::cudf::size_type), stream.get()),
               "initialize Boolean mask count");
  constexpr ::cudf::size_type block_size = 256;
  ::cudf::detail::grid_1d const grid{values.size(), block_size};
  ::cudf::detail::valid_if_kernel<block_size><<<grid.num_blocks, grid.num_threads_per_block,
                                             0, stream.get()>>>(
      static_cast<::cudf::bitmask_type*>(mask.data()),
      thrust::make_counting_iterator<::cudf::size_type>(0), values.size(),
      BooleanPresent{values.head<bool>(), values.has_nulls() ? values.null_mask() : nullptr,
                     values.offset()}, count.data());
  require_cuda(cudaGetLastError(), "build Boolean mask");
  if (set_bits.has_value()) return {std::move(mask), values.size() - *set_bits};
  ::cudf::size_type valid{};
  require_cuda(cudaMemcpyAsync(&valid, count.data(), sizeof(valid), cudaMemcpyDeviceToHost,
                                stream.get()), "read Boolean mask count");
  require_cuda(cudaStreamSynchronize(stream.get()), "read Boolean mask count");
  return {std::move(mask), values.size() - valid};
}

std::unique_ptr<::cudf::column> boolean_codes(
    ::cudf::column_view values, ::cudf::column_view const* present, std::uint8_t if_false,
    std::uint8_t if_true, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  if (values.type().id() != ::cudf::type_id::BOOL8 ||
      (present != nullptr && (present->type().id() != ::cudf::type_id::BOOL8 ||
                              present->size() != values.size() || present->nullable()))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Boolean code input");
  }
  auto codes = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT8}, values.size(),
                                         ::cudf::mask_state::UNALLOCATED, stream, mr);
  bulk(values.size(),
       BooleanCodes{values.head<bool>(), values.nullable() ? values.null_mask() : nullptr,
                    values.offset(), present != nullptr ? present->data<bool>() : nullptr,
                    if_false, if_true,
                    codes->mutable_view().data<std::uint8_t>()},
       stream, "build Boolean codes");
  return codes;
}

rmm::device_buffer and_null_masks(::cudf::bitmask_type const* left,
                                  ::cudf::bitmask_type const* right, ::cudf::size_type rows,
                                  std::uint32_t* valid_count, ::cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr) {
  auto const words = static_cast<::cudf::size_type>(::cudf::num_bitmask_words(rows));
  rmm::device_buffer mask(::cudf::bitmask_allocation_size_bytes(rows), stream, mr);
  auto* output = static_cast<::cudf::bitmask_type*>(mask.data());
  bulk(words, AndMasks{left, right, output}, stream, "and null masks");
  if (words == 0) {
    require_cuda(cudaMemsetAsync(valid_count, 0, sizeof(std::uint32_t), stream.get()),
                 "count valid bits");
    return mask;
  }
  auto const counts = thrust::make_transform_iterator(thrust::make_counting_iterator(std::int64_t{0}),
                                                      ValidBits{output, rows});
  std::size_t bytes{};
  require_cuda(cub::DeviceReduce::Sum(nullptr, bytes, counts, valid_count, words, stream.get()),
               "size valid bit count");
  rmm::device_buffer scratch(bytes, stream, mr);
  require_cuda(
      cub::DeviceReduce::Sum(scratch.data(), bytes, counts, valid_count, words, stream.get()),
      "count valid bits");
  return mask;
}

std::unique_ptr<::cudf::column> sorted_distinct_ids(::cudf::column_view ids, ::cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr) {
  require_ids(ids, "distinct ids input");
  auto const type = ::cudf::data_type{::cudf::type_id::UINT64};
  auto const rows = ids.size();
  if (rows == 0) return ::cudf::make_empty_column(type);
  rmm::device_uvector<std::uint64_t> sorted(static_cast<std::size_t>(rows), stream, mr);
  std::size_t bytes{};
  require_cuda(cub::DeviceRadixSort::SortKeys(nullptr, bytes, ids.data<std::uint64_t>(),
                                              sorted.data(), rows, 0, 64, stream.get()),
               "size distinct ids sort");
  rmm::device_buffer scratch(bytes, stream, mr);
  require_cuda(cub::DeviceRadixSort::SortKeys(scratch.data(), bytes, ids.data<std::uint64_t>(),
                                              sorted.data(), rows, 0, 64, stream.get()),
               "sort distinct ids");
  rmm::device_buffer out(static_cast<std::size_t>(rows) * sizeof(std::uint64_t), stream, mr);
  rmm::device_buffer count(sizeof(std::int32_t), stream, mr);
  auto* selected = static_cast<std::int32_t*>(count.data());
  bytes = 0;
  require_cuda(cub::DeviceSelect::Unique(nullptr, bytes, sorted.data(),
                                         static_cast<std::uint64_t*>(out.data()), selected, rows,
                                         stream.get()),
               "size distinct ids selection");
  scratch = rmm::device_buffer(bytes, stream, mr);
  require_cuda(cub::DeviceSelect::Unique(scratch.data(), bytes, sorted.data(),
                                         static_cast<std::uint64_t*>(out.data()), selected, rows,
                                         stream.get()),
               "select distinct ids");
  auto const distinct = read_count(selected, stream, "count distinct ids");
  return owned(type, distinct, std::move(out), stream);
}

DistinctKeyed merge_first_of_each_id(std::vector<KeyedPart> const& parts,
                                     ::cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr) {
  std::size_t total{};
  for (auto const& part : parts) {
    require_ids(part.ids, "keyed ids input");
    require_ids(part.rows, "keyed rows input");
    if (part.sources.type().id() != ::cudf::type_id::UINT32 || part.sources.has_nulls() ||
        part.sources.size() != part.ids.size() || part.rows.size() != part.ids.size()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "keyed sources input");
    }
    total += static_cast<std::size_t>(part.ids.size());
  }
  if (total > static_cast<std::size_t>(std::numeric_limits<::cudf::size_type>::max())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "merged ids rows");
  }
  auto const n = static_cast<::cudf::size_type>(total);
  // The parts in order, one after another.
  rmm::device_uvector<std::uint64_t> ids(total, stream, mr);
  rmm::device_uvector<std::uint32_t> sources(total, stream, mr);
  rmm::device_uvector<std::uint64_t> rows(total, stream, mr);
  std::size_t at{};
  for (auto const& part : parts) {
    auto const size = static_cast<std::size_t>(part.ids.size());
    if (size == 0) continue;
    auto copy = [&](void* to, void const* from, std::size_t bytes) {
      require_cuda(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, stream.get()),
                   "concatenate keyed parts");
    };
    copy(ids.data() + at, part.ids.data<std::uint64_t>(), size * sizeof(std::uint64_t));
    copy(sources.data() + at, part.sources.data<std::uint32_t>(), size * sizeof(std::uint32_t));
    copy(rows.data() + at, part.rows.data<std::uint64_t>(), size * sizeof(std::uint64_t));
    at += size;
  }
  // A stable sort by id is the k-way merge of the ascending parts (equal
  // ids stay in part order).
  auto const sorted_parts =
      std::count_if(parts.begin(), parts.end(), [](KeyedPart const& part) {
        return part.ids.size() != 0;
      }) <= 1;
  if (!sorted_parts) {
    rmm::device_uvector<std::uint32_t> order(total, stream, mr);
    bulk(n, Sequence32{order.data()}, stream, "keyed part positions");
    rmm::device_uvector<std::uint64_t> sorted_ids(total, stream, mr);
    rmm::device_uvector<std::uint32_t> sorted_order(total, stream, mr);
    std::size_t bytes{};
    require_cuda(cub::DeviceRadixSort::SortPairs(nullptr, bytes, ids.data(), sorted_ids.data(),
                                                 order.data(), sorted_order.data(), n, 0, 64,
                                                 stream.get()),
                 "size keyed merge");
    rmm::device_buffer scratch(bytes, stream, mr);
    require_cuda(cub::DeviceRadixSort::SortPairs(scratch.data(), bytes, ids.data(),
                                                 sorted_ids.data(), order.data(),
                                                 sorted_order.data(), n, 0, 64, stream.get()),
                 "merge keyed parts");
    rmm::device_uvector<std::uint32_t> moved_sources(total, stream, mr);
    rmm::device_uvector<std::uint64_t> moved_rows(total, stream, mr);
    bulk(n,
         GatherKeyed{sorted_order.data(), sources.data(), rows.data(), moved_sources.data(),
                     moved_rows.data()},
         stream, "gather merged keyed parts");
    ids = std::move(sorted_ids);
    sources = std::move(moved_sources);
    rows = std::move(moved_rows);
  }
  rmm::device_uvector<std::uint8_t> flags(total, stream, mr);
  bulk(n, FirstOfId{ids.data(), flags.data()}, stream, "flag first ids");
  rmm::device_buffer count(sizeof(std::int32_t), stream, mr);
  auto* selected = static_cast<std::int32_t*>(count.data());
  auto select = [&](auto const* input, std::size_t width) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(input)>>;
    rmm::device_buffer out(total * width, stream, mr);
    if (n == 0) return out;
    std::size_t bytes{};
    require_cuda(cub::DeviceSelect::Flagged(nullptr, bytes, input, flags.data(),
                                            static_cast<T*>(out.data()), selected, n,
                                            stream.get()),
                 "size first-id selection");
    rmm::device_buffer scratch(bytes, stream, mr);
    require_cuda(cub::DeviceSelect::Flagged(scratch.data(), bytes, input, flags.data(),
                                            static_cast<T*>(out.data()), selected, n,
                                            stream.get()),
                 "select first ids");
    return out;
  };
  auto out_ids = select(ids.data(), sizeof(std::uint64_t));
  auto out_sources = select(sources.data(), sizeof(std::uint32_t));
  auto out_rows = select(rows.data(), sizeof(std::uint64_t));
  auto const kept = n == 0 ? 0 : read_count(selected, stream, "count first ids");
  return {owned(::cudf::data_type{::cudf::type_id::UINT64}, kept, std::move(out_ids), stream),
          owned(::cudf::data_type{::cudf::type_id::UINT32}, kept, std::move(out_sources), stream),
          owned(::cudf::data_type{::cudf::type_id::UINT64}, kept, std::move(out_rows), stream)};
}

namespace {

struct RangeFold final {
  std::int32_t low;
  std::int32_t high;
  std::uint32_t valid;
};

struct RowRange final {
  std::int32_t const* values;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;
  bool const* present;
  __device__ RangeFold operator()(::cudf::size_type row) const {
    if ((mask != nullptr && !::cudf::bit_is_set(mask, offset + row)) ||
        (present != nullptr && !present[row])) {
      return {INT32_MAX, INT32_MIN, 0};
    }
    return {values[row], values[row], 1};
  }
};

struct WidenRange final {
  __device__ RangeFold operator()(RangeFold a, RangeFold b) const {
    return {a.low < b.low ? a.low : b.low, a.high > b.high ? a.high : b.high, a.valid | b.valid};
  }
};

}

LabelOrder label_order(::cudf::column_view labels, ::cudf::size_type groups,
                       ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  if (labels.type().id() != ::cudf::type_id::INT32 || labels.has_nulls() || groups < 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "label order input");
  }
  auto const rows = labels.size();
  auto const bound = static_cast<std::uint32_t>(groups);
  LabelOrder out;
  out.offsets = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT64}, groups + 1,
                                          ::cudf::mask_state::UNALLOCATED, stream, mr);
  auto* const offsets = out.offsets->mutable_view().data<std::uint64_t>();
  if (rows == 0) {
    fill<std::uint64_t>(offsets, 0, groups + 1, stream);
    out.rows = ::cudf::make_empty_column(::cudf::type_id::INT32);
    return out;
  }
  auto const count = static_cast<std::size_t>(rows);
  rmm::device_uvector<std::uint32_t> keys(count, stream, mr);
  rmm::device_uvector<std::uint32_t> sorted(count, stream, mr);
  rmm::device_buffer positions(count * sizeof(std::int32_t), stream, mr);
  rmm::device_buffer ordered(count * sizeof(std::int32_t), stream, mr);
  bulk(rows,
       LabelKey{labels.data<std::int32_t>(), bound, keys.data(),
                static_cast<std::int32_t*>(positions.data())},
       stream, "label order keys");
  // Keys reach `groups` itself, so the sort covers its bit width.
  auto const bits = std::max(1, static_cast<int>(std::bit_width(bound)));
  cub::DoubleBuffer<std::uint32_t> key_buffers{keys.data(), sorted.data()};
  cub::DoubleBuffer<std::int32_t> row_buffers{static_cast<std::int32_t*>(positions.data()),
                                              static_cast<std::int32_t*>(ordered.data())};
  std::size_t bytes{};
  require_cuda(cub::DeviceRadixSort::SortPairs(nullptr, bytes, key_buffers, row_buffers,
                                               static_cast<std::int64_t>(rows), 0, bits,
                                               stream.get()),
               "size label order sort");
  {
    rmm::device_buffer scratch(bytes, stream, mr);
    require_cuda(cub::DeviceRadixSort::SortPairs(scratch.data(), bytes, key_buffers, row_buffers,
                                                 static_cast<std::int64_t>(rows), 0, bits,
                                                 stream.get()),
                 "sort label order");
  }
  thrust::lower_bound(rmm::exec_policy_nosync{stream, mr}, key_buffers.Current(),
                      key_buffers.Current() + count, thrust::counting_iterator<std::uint32_t>(0),
                      thrust::counting_iterator<std::uint32_t>(bound + 1), offsets);
  std::uint64_t kept{};
  require_cuda(cudaMemcpyAsync(&kept, offsets + groups, sizeof(kept), cudaMemcpyDeviceToHost,
                               stream.get()),
               "label order kept rows");
  require_cuda(cudaStreamSynchronize(stream.get()), "label order kept rows");
  auto& result = row_buffers.selector == 0 ? positions : ordered;
  out.rows = owned(::cudf::data_type{::cudf::type_id::INT32}, static_cast<::cudf::size_type>(kept),
                   std::move(result), stream);
  return out;
}

std::unique_ptr<::cudf::column> true_positions(::cudf::column_view condition,
                                               ::cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr) {
  if (condition.type().id() != ::cudf::type_id::BOOL8) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "true positions of a non-Boolean column");
  }
  auto const rows = condition.size();
  if (rows == 0) {
    return std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::INT32}, 0,
                                            rmm::device_buffer{}, rmm::device_buffer{}, 0);
  }
  // The kept count first, so the positions take exactly their size: no
  // frame-sized buffer is allocated and freed per selection.
  rmm::device_buffer count(sizeof(std::int32_t), stream, mr);
  auto* const kept_count = static_cast<std::int32_t*>(count.data());
  BooleanPresent const present{condition.head<bool>(),
                               condition.nullable() ? condition.null_mask() : nullptr,
                               condition.offset()};
  auto const flags = thrust::make_transform_iterator(
      thrust::make_counting_iterator<::cudf::size_type>(0), present);
  auto const ones = thrust::make_transform_iterator(
      thrust::make_counting_iterator<::cudf::size_type>(0), PresentOne{present});
  auto const input = thrust::make_counting_iterator<std::int32_t>(0);
  std::size_t reduce_bytes{};
  std::size_t select_bytes{};
  require_cuda(
      cub::DeviceReduce::Sum(nullptr, reduce_bytes, ones, kept_count, rows, stream.get()),
      "size true positions count");
  require_cuda(cub::DeviceSelect::Flagged(nullptr, select_bytes, input, flags,
                                          static_cast<std::int32_t*>(nullptr), kept_count, rows,
                                          stream.get()),
               "size true positions");
  rmm::device_buffer scratch(std::max(reduce_bytes, select_bytes), stream, mr);
  require_cuda(cub::DeviceReduce::Sum(scratch.data(), reduce_bytes, ones, kept_count, rows,
                                      stream.get()),
               "count true positions");
  auto const kept = read_count(kept_count, stream, "count true positions");
  rmm::device_buffer out(static_cast<std::size_t>(kept) * sizeof(std::int32_t), stream, mr);
  if (kept != 0) {
    require_cuda(cub::DeviceSelect::Flagged(scratch.data(), select_bytes, input, flags,
                                            static_cast<std::int32_t*>(out.data()), kept_count,
                                            rows, stream.get()),
                 "select true positions");
  }
  return std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::INT32}, kept,
                                          std::move(out), rmm::device_buffer{}, 0);
}

std::vector<std::optional<Int32Range>> int32_ranges(std::span<Int32Rows const> columns,
                                                    ::cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr) {
  std::vector<std::optional<Int32Range>> ranges(columns.size());
  if (columns.empty()) return ranges;
  for (auto const& [values, present] : columns) {
    if (values.type().id() != ::cudf::type_id::INT32 ||
        (present && (present->type().id() != ::cudf::type_id::BOOL8 ||
                     present->size() != values.size() || present->has_nulls()))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "INT32 range rows");
    }
  }
  rmm::device_buffer folds(columns.size() * sizeof(RangeFold), stream, mr);
  auto* const out = static_cast<RangeFold*>(folds.data());
  RangeFold const none{INT32_MAX, INT32_MIN, 0};
  for (std::size_t i = 0; i < columns.size(); ++i) {
    auto const& [values, present] = columns[i];
    auto const rows = thrust::make_transform_iterator(
        thrust::counting_iterator<::cudf::size_type>(0),
        RowRange{values.data<std::int32_t>(), values.null_mask(), values.offset(),
                 present ? present->data<bool>() : nullptr});
    std::size_t bytes{};
    require_cuda(cub::DeviceReduce::Reduce(nullptr, bytes, rows, out + i, values.size(),
                                           WidenRange{}, none, stream.get()),
                 "size INT32 range");
    rmm::device_buffer scratch(bytes, stream, mr);
    require_cuda(cub::DeviceReduce::Reduce(scratch.data(), bytes, rows, out + i, values.size(),
                                           WidenRange{}, none, stream.get()),
                 "INT32 range");
  }
  std::vector<RangeFold> host(columns.size());
  require_cuda(cudaMemcpyAsync(host.data(), out, folds.size(), cudaMemcpyDeviceToHost,
                               stream.get()),
               "read INT32 ranges");
  require_cuda(cudaStreamSynchronize(stream.get()), "read INT32 ranges");
  for (std::size_t i = 0; i < host.size(); ++i) {
    if (host[i].valid != 0) ranges[i] = Int32Range{host[i].low, host[i].high};
  }
  return ranges;
}

std::uint8_t max_byte(std::uint8_t const* values, std::size_t count, ::cuda::stream_ref stream,
                      rmm::device_async_resource_ref mr) {
  if (count == 0) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "maximum of no bytes");
  rmm::device_buffer largest(sizeof(std::uint8_t), stream, mr);
  auto* const out = static_cast<std::uint8_t*>(largest.data());
  std::size_t bytes{};
  require_cuda(cub::DeviceReduce::Max(nullptr, bytes, values, out, count, stream.get()),
               "size byte maximum");
  rmm::device_buffer scratch(bytes, stream, mr);
  require_cuda(cub::DeviceReduce::Max(scratch.data(), bytes, values, out, count, stream.get()),
               "byte maximum");
  std::uint8_t host{};
  require_cuda(cudaMemcpyAsync(&host, out, sizeof(host), cudaMemcpyDeviceToHost, stream.get()),
               "read byte maximum");
  require_cuda(cudaStreamSynchronize(stream.get()), "read byte maximum");
  return host;
}

namespace {

struct RowBytes final {
  std::int64_t const* offsets;
  __device__ std::uint64_t operator()(std::size_t row) const {
    return static_cast<std::uint64_t>(offsets[row + 1] - offsets[row]);
  }
};

}

std::uint64_t longest_row_bytes(std::int64_t const* offsets, std::size_t rows,
                                ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  if (rows == 0) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "longest of no rows");
  rmm::device_buffer longest(sizeof(std::uint64_t), stream, mr);
  auto* const out = static_cast<std::uint64_t*>(longest.data());
  auto const sizes =
      thrust::make_transform_iterator(thrust::counting_iterator<std::size_t>{0}, RowBytes{offsets});
  std::size_t bytes{};
  require_cuda(cub::DeviceReduce::Max(nullptr, bytes, sizes, out, rows, stream.get()),
               "size longest row");
  rmm::device_buffer scratch(bytes, stream, mr);
  require_cuda(cub::DeviceReduce::Max(scratch.data(), bytes, sizes, out, rows, stream.get()),
               "longest row");
  std::uint64_t host{};
  require_cuda(cudaMemcpyAsync(&host, out, sizeof(host), cudaMemcpyDeviceToHost, stream.get()),
               "read longest row");
  require_cuda(cudaStreamSynchronize(stream.get()), "read longest row");
  return host;
}

namespace {

// Position `i` when row i is present (not NULL) and of another family than
// `family`, else the largest position.
struct OtherFamilyPosition final {
  std::uint8_t const* states;
  std::uint8_t const* families;
  std::uint8_t family;
  __device__ std::uint64_t operator()(std::uint64_t i) const {
    return states[i] != 0 && families[i] != family ? i
                                                   : ~std::uint64_t{0};
  }
};

}

std::uint64_t first_present_family_other_than(std::uint8_t const* states,
                                              std::uint8_t const* families, std::size_t count,
                                              std::uint8_t family, ::cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr) {
  if (count == 0) return 0;
  rmm::device_buffer first(sizeof(std::uint64_t), stream, mr);
  auto* const out = static_cast<std::uint64_t*>(first.data());
  auto const positions = thrust::make_transform_iterator(
      thrust::counting_iterator<std::uint64_t>(0), OtherFamilyPosition{states, families, family});
  std::size_t bytes{};
  require_cuda(cub::DeviceReduce::Min(nullptr, bytes, positions, out, count, stream.get()),
               "size first other family");
  rmm::device_buffer scratch(bytes, stream, mr);
  require_cuda(
      cub::DeviceReduce::Min(scratch.data(), bytes, positions, out, count, stream.get()),
      "first other family");
  std::uint64_t host{};
  require_cuda(cudaMemcpyAsync(&host, out, sizeof(host), cudaMemcpyDeviceToHost, stream.get()),
               "read first other family");
  require_cuda(cudaStreamSynchronize(stream.get()), "read first other family");
  return std::min<std::uint64_t>(host, count);
}

std::unique_ptr<::cudf::column> geometry_labels(
    std::uint8_t const* states,std::int32_t const* labels,std::int32_t uniform,
    ::cudf::size_type rows,::cuda::stream_ref stream,rmm::device_async_resource_ref mr) {
  auto result=::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32},rows,
                                       ::cudf::mask_state::UNALLOCATED,stream,mr);
  require_cuda(cub::DeviceFor::Bulk(rows,GeometryLabel{states,labels,uniform,
      result->mutable_view().data<std::int32_t>()},stream.get()),"read geometry labels");
  return result;
}

std::unique_ptr<::cudf::column> non_null_rows(std::uint8_t const* states, ::cudf::size_type rows,
                                            ::cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr) {
  auto result = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8}, rows,
                                          ::cudf::mask_state::UNALLOCATED, stream, mr);
  require_cuda(cub::DeviceFor::Bulk(rows, NonNullRow{states, result->mutable_view().data<bool>()},
                                    stream.get()),
               "read geometry row presence");
  return result;
}

}

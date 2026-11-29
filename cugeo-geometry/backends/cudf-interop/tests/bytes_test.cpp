// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the byte-layout contract of cudf-interop over libcudf columns: the
// span of STRING and binary LIST columns, sliced and with Int32 or Int64
// offsets, the faults of ill-typed layouts, validity bitmap extents and the
// zero offsets of zero-row text columns.
// Does not own: WKB decoding or any SDK call.
// Expected values come from the host rows and offsets the fixtures upload.
#include "test_support.hpp"
#include <cugeo/geometry/cudf_interop/interop/bytes.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/table/table.hpp>
#include <rmm/cuda_stream.hpp>
#include <cugeo/geometry/cuda/api.hpp>
#include <functional>
#include <memory>
#include <tuple>
#include <utility>

namespace {
namespace interop = cugeo::geometry::cudf_interop;
using namespace interop_test;

template <class T>
std::vector<T> download(const void* device, size_t count, cudaStream_t stream) {
  std::vector<T> host(count);
  check_runtime(cudaMemcpyAsync(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  check_runtime(cudaStreamSynchronize(stream));
  return host;
}

interop::byte_span span_of(::cudf::column_view column, bool binary, cudaStream_t stream) {
  interop::byte_span span;
  require(interop::view_bytes(column, binary, stream, &span) == interop::byte_span_fault::none,
          "the column has a byte layout");
  interop::byte_span layout;
  require(interop::view_layout(column, binary, &layout) == interop::byte_span_fault::none,
          "the column's layout is described without a read");
  const auto string = column.type().id() == ::cudf::type_id::STRING;
  require(layout.offsets == span.offsets && layout.offsets_bytes == span.offsets_bytes &&
              layout.offset_width == span.offset_width && layout.chars == span.chars &&
              layout.chars_bytes == (string ? 0 : span.chars_bytes),
          "the layout is the span's, without a STRING column's read character count");
  return span;
}

// A binary LIST of UINT8 over the byte rows, with Int32 or Int64 offsets.
std::unique_ptr<::cudf::column> binary_list(const std::vector<std::string>& rows, bool wide, cudaStream_t stream) {
  std::string payload;
  std::vector<int64_t> offsets{0};
  for (const auto& row : rows) { payload += row; offsets.push_back(int64_t(payload.size())); }
  auto offset_column = wide ? upload_numeric(offsets, ::cudf::data_type{::cudf::type_id::INT64}, stream)
                            : upload_numeric(std::vector<int32_t>(offsets.begin(), offsets.end()),
                                             ::cudf::data_type{::cudf::type_id::INT32}, stream);
  auto chars = upload_numeric(std::vector<uint8_t>(payload.begin(), payload.end()),
                              ::cudf::data_type{::cudf::type_id::UINT8}, stream);
  return ::cudf::make_lists_column(::cudf::size_type(rows.size()), std::move(offset_column), std::move(chars), 0,
                                 rmm::device_buffer{});
}

// A slice starts at its first row's offset, over the whole allocation's chars.
void sliced_string_span(bool wide) {
  rmm::cuda_stream stream;
  auto column = bytes({"ab", "cde", "f", "ghij"}, {true, true, true, true}, wide, stream.value());
  const auto sliced = ::cudf::slice(column->view(), {1, 3})[0];
  const auto span = span_of(sliced, false, stream.value());
  const uint32_t width = wide ? 8 : 4;
  require(span.offset_width == width, "the offset width is published");
  require(span.offsets_bytes == 3 * width, "a slice of 2 rows has 3 offsets");
  require(span.chars_bytes == 10, "chars span the whole allocation the offsets address");
  std::vector<int64_t> offsets;
  if (wide) {
    offsets = download<int64_t>(span.offsets, 3, stream.value());
  } else {
    const auto narrow = download<int32_t>(span.offsets, 3, stream.value());
    offsets.assign(narrow.begin(), narrow.end());
  }
  require(offsets == std::vector<int64_t>({2, 5, 6}), "the slice's offsets are rows 1 to 3 of the column's");
  const auto chars = download<char>(span.chars, 10, stream.value());
  require(std::string(chars.begin(), chars.end()) == "abcdefghij", "chars is the allocation base");
}

void binary_list_span(bool wide) {
  rmm::cuda_stream stream;
  auto column = binary_list({"ab", "cde", "f"}, wide, stream.value());
  const auto sliced = ::cudf::slice(column->view(), {1, 3})[0];
  const auto span = span_of(sliced, true, stream.value());
  const uint32_t width = wide ? 8 : 4;
  require(span.offset_width == width && span.offsets_bytes == 3 * width, "LIST offsets are published with their width");
  require(span.chars_bytes == 6, "chars_bytes is the bytes child's size");
  const auto chars = download<char>(span.chars, 6, stream.value());
  require(std::string(chars.begin(), chars.end()) == "abcdef", "chars is the bytes child");
  interop::byte_span none;
  require(interop::view_bytes(sliced, false, stream.value(), &none) == interop::byte_span_fault::none &&
              none.offsets == nullptr, "a LIST is no byte layout unless binary");
}

// The offsets child of a hand-built column starts `lead` entries into its
// allocation: the span begins at the child's own offset plus the parent's.
void child_offset_span(bool wide, bool list) {
  rmm::cuda_stream stream;
  const std::vector<std::string> rows{"ab", "cde", "f", "ghij"};
  auto column = with_child_offset(rows, {true, true, true, true}, wide, list, 3, stream.value());
  require(column.view.child(0).offset() == 3, "the fixture's offsets child is offset by 3");
  const uint32_t width = wide ? 8 : 4;
  const auto read = [&](const interop::byte_span& span, size_t count) {
    require(span.offset_width == width && span.offsets_bytes == count * width,
            "the offsets are published with their width");
    std::vector<int64_t> values;
    if (wide) {
      values = download<int64_t>(span.offsets, count, stream.value());
    } else {
      const auto narrow = download<int32_t>(span.offsets, count, stream.value());
      values.assign(narrow.begin(), narrow.end());
    }
    return values;
  };
  require(read(span_of(column.view, list, stream.value()), 5) == column.offsets,
          "an unsliced column publishes the uploaded offsets, not the decoys before the child's offset");
  const auto sliced = ::cudf::slice(column.view, {1, 3})[0];
  require(read(span_of(sliced, list, stream.value()), 3) == std::vector<int64_t>({2, 5, 6}),
          "a slice adds its own offset to the child's");
  require(interop::offsets_origin(column.view.child(0)) ==
              static_cast<const uint8_t*>(column.view.child(0).head()) + 3 * width,
          "the origin of an offsets child is its first element after the child's offset");
}

void faults() {
  rmm::cuda_stream stream;
  interop::byte_span span;
  auto offsets = upload_numeric(std::vector<int16_t>{0, 1, 2}, ::cudf::data_type{::cudf::type_id::INT16}, stream.value());
  auto good = upload_numeric(std::vector<uint8_t>{1, 2}, ::cudf::data_type{::cudf::type_id::UINT8}, stream.value());
  ::cudf::column_view narrow{::cudf::data_type{::cudf::type_id::LIST}, 2, nullptr, nullptr, 0, 0,
                           {offsets->view(), good->view()}};
  require(interop::view_bytes(narrow, true, stream.value(), &span) == interop::byte_span_fault::offsets_type &&
              span.offsets == nullptr, "INT16 LIST offsets are a fault and leave the span empty");
  auto list = binary_list({"a", "b"}, false, stream.value());
  auto floats = upload_numeric(std::vector<float>{1, 2}, ::cudf::data_type{::cudf::type_id::FLOAT32}, stream.value());
  ::cudf::column_view not_bytes{::cudf::data_type{::cudf::type_id::LIST}, 2, nullptr, nullptr, 0, 0,
                              {list->view().child(0), floats->view()}};
  require(interop::view_bytes(not_bytes, true, stream.value(), &span) == interop::byte_span_fault::list_bytes,
          "a FLOAT32 bytes child is a fault");
  auto nullable_bytes = std::make_unique<::cudf::column>(good->view(), stream.value(), fixture_resource());
  nullable_bytes->set_null_mask(upload_bitmap({true, false}, stream.value()), 1, stream.value());
  ::cudf::column_view with_nulls{::cudf::data_type{::cudf::type_id::LIST}, 2, nullptr, nullptr, 0, 0,
                               {list->view().child(0), nullable_bytes->view()}};
  require(interop::view_bytes(with_nulls, true, stream.value(), &span) == interop::byte_span_fault::list_bytes,
          "a nullable bytes child is a fault");
  require(interop::view_bytes(good->view(), true, stream.value(), &span) == interop::byte_span_fault::no_layout,
          "a binary UINT8 column has no layout");
  require(interop::view_bytes(good->view(), false, stream.value(), &span) == interop::byte_span_fault::none &&
              span.offsets == nullptr && span.chars == nullptr, "a non-binary numeric column is an empty span");
  for (const auto& [column, binary, fault] :
       {std::tuple{narrow, true, interop::byte_span_fault::offsets_type},
        std::tuple{not_bytes, true, interop::byte_span_fault::list_bytes},
        std::tuple{with_nulls, true, interop::byte_span_fault::list_bytes},
        std::tuple{good->view(), true, interop::byte_span_fault::no_layout},
        std::tuple{good->view(), false, interop::byte_span_fault::none}}) {
    require(interop::view_layout(column, binary, &span) == fault && span.offsets == nullptr && span.chars == nullptr,
            "a layout faults as the span does and leaves it empty");
  }
}

void validity_extent() {
  rmm::cuda_stream stream;
  auto plain = upload_numeric(std::vector<int32_t>{1, 2}, ::cudf::data_type{::cudf::type_id::INT32}, stream.value());
  require(!plain->nullable(), "the fixture column has no mask");
  auto none = interop::column_validity(plain->view());
  require(none.bits == nullptr && none.bytes == 0 && none.bit_offset == 0, "a column without nulls has no bitmap");
  std::vector<std::string> rows(20, "x");
  std::vector<bool> valid(20, true);
  valid[3] = false;
  auto nullable = bytes(rows, valid, false, stream.value());
  auto whole = interop::column_validity(nullable->view());
  require(whole.bits == reinterpret_cast<const uint8_t*>(nullable->view().null_mask()) && whole.bytes == 3 &&
              whole.bit_offset == 0, "20 rows need 3 bytes");
  const auto sliced = ::cudf::slice(nullable->view(), {5, 17})[0];
  auto part = interop::column_validity(sliced);
  require(part.bytes == 3 && part.bit_offset == 5, "bits 5 to 16 need 3 bytes from the mask's first");
}

void zero_offset_column() {
  rmm::cuda_stream stream;
  std::unique_ptr<::cudf::column> zero;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require(interop::zero_offsets(stream.value(), fixture_resource(), &zero, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS && zero,
          "zero offsets are made");
  require(zero->type().id() == ::cudf::type_id::INT32 && zero->size() == 1 && zero->null_count() == 0,
          "one non-null INT32");
  require(download<int32_t>(zero->view().head(), 1, stream.value()) == std::vector<int32_t>{0}, "the offset is 0");
}

void empty_text_offsets() {
  rmm::cuda_stream stream;
  std::vector<std::unique_ptr<::cudf::column>> childless;
  childless.push_back(std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::STRING}, 0, rmm::device_buffer{},
                                                     rmm::device_buffer{}, 0));
  childless.push_back(std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::STRING}, 0, rmm::device_buffer{},
      rmm::device_buffer{64, stream.value(), fixture_resource()}, 0));
  childless.push_back(upload_numeric(std::vector<int32_t>{}, ::cudf::data_type{::cudf::type_id::INT32}, stream.value()));
  require(childless[0]->num_children() == 0 && childless[1]->nullable(), "fixture columns are childless and nullable");
  const auto nullable_mask = childless[1]->view().null_mask();
  auto table = std::make_unique<::cudf::table>(std::move(childless));
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require(interop::attach_empty_text_offsets(&table, stream.value(), fixture_resource(), &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
              table, "offsets attach");
  require(table->num_rows() == 0 && table->num_columns() == 3, "the table keeps its shape");
  for (int index : {0, 1}) {
    const auto view = table->view().column(index);
    require(view.type().id() == ::cudf::type_id::STRING && view.size() == 0 && view.num_children() == 1,
            "a zero-row STRING column gains its offsets child");
    const auto span = span_of(view, false, stream.value());
    require(span.offset_width == 4 && span.offsets_bytes == 4 && span.chars_bytes == 0, "rows + 1 = 1 offset");
    require(download<int32_t>(span.offsets, 1, stream.value()) == std::vector<int32_t>{0}, "the offset is 0");
  }
  require(!table->view().column(0).nullable() && table->view().column(1).nullable() &&
              table->view().column(1).null_mask() == nullable_mask, "nullability and the mask buffer are kept");
  require(table->view().column(2).num_children() == 0, "other columns pass through");

  require(interop::attach_empty_text_offsets(&table, stream.value(), fixture_resource(), &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
              table && table->view().column(0).num_children() == 1 && table->view().column(1).num_children() == 1,
          "a second attach leaves the offsets as they are");

  std::vector<std::unique_ptr<::cudf::column>> rows;
  rows.push_back(bytes({"a"}, {true}, false, stream.value()));
  auto with_rows = std::make_unique<::cudf::table>(std::move(rows));
  const auto kept = with_rows.get();
  require(interop::attach_empty_text_offsets(&with_rows, stream.value(), fixture_resource(), &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
              with_rows.get() == kept, "a table with rows is untouched");
  std::unique_ptr<::cudf::table> null_table;
  require(interop::attach_empty_text_offsets(&null_table, stream.value(), fixture_resource(), &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
              !null_table, "a null table passes through");
}
} // namespace

int main() {
  try {
    init_device();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  const std::vector<std::pair<const char*, std::function<void()>>> cases{
      {"sliced_string_span_int32_offsets", [] { sliced_string_span(false); }},
      {"sliced_string_span_int64_offsets", [] { sliced_string_span(true); }},
      {"binary_list_span_int32_offsets", [] { binary_list_span(false); }},
      {"binary_list_span_int64_offsets", [] { binary_list_span(true); }},
      {"child_offset_string_span_int32_offsets", [] { child_offset_span(false, false); }},
      {"child_offset_string_span_int64_offsets", [] { child_offset_span(true, false); }},
      {"child_offset_list_span_int32_offsets", [] { child_offset_span(false, true); }},
      {"child_offset_list_span_int64_offsets", [] { child_offset_span(true, true); }},
      {"faults", faults},
      {"validity_extent", validity_extent},
      {"zero_offset_column", zero_offset_column},
      {"empty_text_offsets", empty_text_offsets},
  };
  return run_cases(cases);
}

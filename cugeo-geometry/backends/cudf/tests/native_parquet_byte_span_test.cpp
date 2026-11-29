// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "parquet_column_view.hpp"

#include "api_boundary.hpp"
#include "support/expect_status.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>

#include <array>
#include <cassert>
#include <cstdint>
#include <utility>

namespace {

using cugeo::geometry::cudf::test::expect_status;

void copy_to_device(void* target, void const* source, std::size_t bytes) {
  assert(cudaMemcpy(target, source, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
}

void copy_to_host(void* target, void const* source, std::size_t bytes) {
  assert(cudaMemcpy(target, source, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
}

std::array<std::int64_t, 4> wide_values(
    cugeo::geometry::cudf_interop::byte_span const& span, std::size_t count) {
  std::array<std::int64_t, 4> values{-1, -1, -1, -1};
  assert(span.offset_width == sizeof(std::int64_t));
  assert(span.offsets_bytes == count * sizeof(std::int64_t));
  assert(reinterpret_cast<std::uintptr_t>(span.offsets) %
             sizeof(std::int64_t) ==
         0);
  copy_to_host(values.data(), span.offsets, span.offsets_bytes);
  return values;
}

// libcudf large strings and large binary LISTs carry INT64 offsets. The byte
// span publishes them with width 8 (never as pairs of Int32 values), sliced
// views start at the slice's first offset, and any other offset type is
// refused.
void wide_offsets_publish_their_width() {
  std::array<std::int64_t, 4> const wide_offsets{0, 2, 5, 6};
  std::array<std::uint8_t, 6> const host_chars{10, 11, 20, 21, 22, 30};
  auto offsets = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::INT64}, 4);
  copy_to_device(offsets->mutable_view().data<std::int64_t>(),
                 wide_offsets.data(), sizeof(wide_offsets));
  rmm::device_buffer chars{host_chars.size(), ::cudf::get_default_stream(),
                           ::cudf::get_current_device_resource_ref()};
  copy_to_device(chars.data(), host_chars.data(), host_chars.size());
  auto strings = ::cudf::make_strings_column(3, std::move(offsets),
                                           std::move(chars), 0,
                                           rmm::device_buffer{});
  assert(::cudf::strings_column_view{strings->view()}.offsets().type().id() ==
         ::cudf::type_id::INT64);
  for (bool const binary : {false, true}) {
    auto const span = cugeo::geometry::cudf::detail::parquet_byte_span(
        strings->view(), binary, ::cudf::get_default_stream());
    assert(wide_values(span, 4) == wide_offsets);
    assert(span.chars_bytes == host_chars.size());
  }
  auto const sliced = cugeo::geometry::cudf::detail::parquet_byte_span(
      ::cudf::slice(strings->view(), {1, 3}).front(), true,
      ::cudf::get_default_stream());
  assert((wide_values(sliced, 3) ==
          std::array<std::int64_t, 4>{2, 5, 6, -1}));
  std::array<std::uint8_t, 6> copied_chars{};
  copy_to_host(copied_chars.data(), sliced.chars, copied_chars.size());
  assert(copied_chars == host_chars);

  auto list_offsets = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::INT64}, 4);
  copy_to_device(list_offsets->mutable_view().data<std::int64_t>(),
                 wide_offsets.data(), sizeof(wide_offsets));
  auto list_bytes = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::UINT8}, 6);
  copy_to_device(list_bytes->mutable_view().data<std::uint8_t>(),
                 host_chars.data(), host_chars.size());
  ::cudf::column_view const wide_list{
      ::cudf::data_type{::cudf::type_id::LIST}, 3, nullptr, nullptr, 0, 0,
      {list_offsets->view(), list_bytes->view()}};
  auto const list_span = cugeo::geometry::cudf::detail::parquet_byte_span(
      wide_list, true, ::cudf::get_default_stream());
  assert(wide_values(list_span, 4) == wide_offsets);
  assert(list_span.chars_bytes == host_chars.size());

  auto narrow_offsets = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::INT16}, 4);
  ::cudf::column_view const hostile_list{
      ::cudf::data_type{::cudf::type_id::LIST}, 3, nullptr, nullptr, 0, 0,
      {narrow_offsets->view(), list_bytes->view()}};
  expect_status(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, [&] {
    (void)cugeo::geometry::cudf::detail::parquet_byte_span(hostile_list, true,
                                                  ::cudf::get_default_stream());
  });
}

// Each fault of the shared byte-span view reaches the caller as
// CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH with the Parquet message, whatever the fault.
void faults_are_type_mismatches() {
  auto list_offsets = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32}, 3);
  std::array<std::int32_t, 3> const offsets{0, 1, 2};
  copy_to_device(list_offsets->mutable_view().data<std::int32_t>(), offsets.data(), sizeof(offsets));
  auto floats = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::FLOAT32}, 2);
  ::cudf::column_view const float_list{::cudf::data_type{::cudf::type_id::LIST}, 2, nullptr, nullptr, 0, 0,
                                     {list_offsets->view(), floats->view()}};
  expect_status(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, [&] {
    (void)cugeo::geometry::cudf::detail::parquet_byte_span(float_list, true,
                                                  ::cudf::get_default_stream());
  });

  auto bytes = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT8}, 2,
                                         ::cudf::mask_state::ALL_VALID);
  ::cudf::column_view const nullable_list{::cudf::data_type{::cudf::type_id::LIST}, 2, nullptr, nullptr, 0, 0,
                                        {list_offsets->view(), bytes->view()}};
  expect_status(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, [&] {
    (void)cugeo::geometry::cudf::detail::parquet_byte_span(nullable_list, true,
                                                  ::cudf::get_default_stream());
  });

  auto plain = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT8}, 2);
  expect_status(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, [&] {
    (void)cugeo::geometry::cudf::detail::parquet_byte_span(plain->view(), true,
                                                  ::cudf::get_default_stream());
  });
  auto const not_binary = cugeo::geometry::cudf::detail::parquet_byte_span(
      plain->view(), false, ::cudf::get_default_stream());
  assert(not_binary.offsets == nullptr);
}

}

int main() {
  faults_are_type_mismatches();
  auto offsets = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32}, 4);
  std::array<std::int32_t, 4> host_offsets{0, 2, 5, 6};
  copy_to_device(offsets->mutable_view().data<std::int32_t>(),
                 host_offsets.data(), sizeof(host_offsets));
  auto chars = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT8}, 6);
  std::array<std::uint8_t, 6> host_chars{10, 11, 20, 21, 22, 30};
  copy_to_device(chars->mutable_view().data<std::uint8_t>(), host_chars.data(),
                 sizeof(host_chars));
  auto lists = ::cudf::make_lists_column(3, std::move(offsets), std::move(chars), 0,
                                       rmm::device_buffer{});

  auto slices = ::cudf::slice(lists->view(), {1, 3});
  assert(slices.size() == 1);
  auto span = cugeo::geometry::cudf::detail::parquet_byte_span(
      slices.front(), true, ::cudf::get_default_stream());
  assert(span.offsets != nullptr);
  assert(span.offset_width == sizeof(std::int32_t));
  assert(span.offsets_bytes == 3 * sizeof(std::int32_t));
  assert(span.chars != nullptr);
  assert(span.chars_bytes == host_chars.size());

  std::array<std::int32_t, 3> sliced_offsets{};
  copy_to_host(sliced_offsets.data(), span.offsets, sizeof(sliced_offsets));
  assert((sliced_offsets == std::array<std::int32_t, 3>{2, 5, 6}));
  std::array<std::uint8_t, 6> copied_chars{};
  copy_to_host(copied_chars.data(), span.chars, sizeof(copied_chars));
  assert(copied_chars == host_chars);

  auto string_offsets = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::INT32}, 4);
  copy_to_device(string_offsets->mutable_view().data<std::int32_t>(),
                 host_offsets.data(), sizeof(host_offsets));
  rmm::device_buffer string_chars{host_chars.size(), ::cudf::get_default_stream(),
                                  ::cudf::get_current_device_resource_ref()};
  copy_to_device(string_chars.data(), host_chars.data(), host_chars.size());
  auto strings = ::cudf::make_strings_column(
      3, std::move(string_offsets), std::move(string_chars), 0,
      rmm::device_buffer{});
  auto string_slices = ::cudf::slice(strings->view(), {1, 3});
  span = cugeo::geometry::cudf::detail::parquet_byte_span(
      string_slices.front(), true, ::cudf::get_default_stream());
  assert(span.offset_width == sizeof(std::int32_t));
  assert(span.offsets_bytes == 3 * sizeof(std::int32_t));
  copy_to_host(sliced_offsets.data(), span.offsets, sizeof(sliced_offsets));
  assert((sliced_offsets == std::array<std::int32_t, 3>{2, 5, 6}));
  assert(span.chars_bytes == host_chars.size());
  copy_to_host(copied_chars.data(), span.chars, sizeof(copied_chars));
  assert(copied_chars == host_chars);

  auto empty_offsets = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::INT32}, 1);
  std::int32_t const zero{};
  copy_to_device(empty_offsets->mutable_view().data<std::int32_t>(), &zero,
                 sizeof(zero));
  auto empty_strings = ::cudf::make_strings_column(
      0, std::move(empty_offsets), rmm::device_buffer{}, 0,
      rmm::device_buffer{});
  span = cugeo::geometry::cudf::detail::parquet_byte_span(
      empty_strings->view(), true, ::cudf::get_default_stream());
  assert(span.offsets != nullptr);
  assert(span.offsets_bytes == sizeof(std::int32_t));
  std::int32_t empty_offset = -1;
  copy_to_host(&empty_offset, span.offsets, sizeof(empty_offset));
  assert(empty_offset == 0);
  assert(span.chars_bytes == 0);

  wide_offsets_publish_their_width();
}

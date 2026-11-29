// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_device_columns.hpp"

#include "api_boundary.hpp"
#include "support/host_io.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/join/join.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/bit.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <cmath>
#include <optional>
#include <string>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <span>
#include <vector>

namespace stage = cugeo::geometry::cudf::detail::stage;

namespace {

using cugeo::geometry::cudf::test::download;

int g_checks{};

#define CHECK(condition, ...)                                         \
  do {                                                                \
    ++g_checks;                                                       \
    if (!(condition)) {                                               \
      std::fprintf(stderr, "CHECK FAILED %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                              \
      std::fprintf(stderr, "\n");                                     \
      std::abort();                                                   \
    }                                                                 \
  } while (false)

void runtime(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
    std::abort();
  }
}

struct Device final {
  rmm::cuda_stream stream;
  rmm::mr::cuda_memory_resource resource;
  [[nodiscard]] ::cuda::stream_ref ref() const { return ::cuda::stream_ref{stream.value()}; }
};

// The values of `view` (from its offset) on the host, copied on the device's
// stream.
template <typename T>
std::vector<T> column_values(Device& device, ::cudf::column_view view) {
  return cugeo::geometry::cudf::test::download<T>(view.data<T>(), static_cast<std::size_t>(view.size()),
                                         device.stream.value());
}

template <typename T>
std::unique_ptr<::cudf::column> upload(Device& device, ::cudf::type_id type,
                                     std::vector<T> const& values) {
  auto column = ::cudf::make_numeric_column(::cudf::data_type{type},
                                          static_cast<::cudf::size_type>(values.size()),
                                          ::cudf::mask_state::UNALLOCATED, device.ref(),
                                          device.resource);
  if (!values.empty()) {
    runtime(cudaMemcpyAsync(column->mutable_view().data<T>(), values.data(),
                            values.size() * sizeof(T), cudaMemcpyHostToDevice,
                            device.stream.value()));
  }
  runtime(cudaStreamSynchronize(device.stream.value()));
  return column;
}

void constants(Device& device) {
  for (::cudf::size_type rows : {0, 1, 7, 1000}) {
    auto ints = stage::constant_column(::cudf::data_type{::cudf::type_id::INT32},
                                       static_cast<std::uint32_t>(-1), rows,
                                       device.ref(), device.resource);
    CHECK(ints->size() == rows && !ints->nullable(), "INT32 constant shape");
    for (auto v : column_values<std::int32_t>(device, ints->view())) CHECK(v == -1, "INT32 -1");
    auto ids = stage::constant_column(::cudf::data_type{::cudf::type_id::UINT64},
                                      std::numeric_limits<std::uint64_t>::max(), rows,
                                      device.ref(), device.resource);
    for (auto v : column_values<std::uint64_t>(device, ids->view())) {
      CHECK(v == std::numeric_limits<std::uint64_t>::max(), "UINT64 max");
    }
    auto sources = stage::constant_column(::cudf::data_type{::cudf::type_id::UINT32}, 5, rows,
                                          device.ref(), device.resource);
    for (auto v : column_values<std::uint32_t>(device, sources->view())) CHECK(v == 5, "UINT32 5");
    auto zeros = stage::constant_column(::cudf::data_type{::cudf::type_id::FLOAT64}, 0, rows,
                                        device.ref(), device.resource);
    for (auto v : column_values<double>(device, zeros->view())) CHECK(v == 0.0, "FLOAT64 0.0");
    auto falses = stage::constant_column(::cudf::data_type{::cudf::type_id::BOOL8}, 0, rows,
                                         device.ref(), device.resource);
    for (auto v : download<std::uint8_t>(falses->view().data<std::uint8_t>(),
                                         static_cast<std::size_t>(rows), device.stream.value())) {
      CHECK(v == 0, "BOOL8 false");
    }
  }
}

void broadcasts(Device& device) {
  auto const stream = device.ref();
  for (::cudf::size_type rows : {0, 1, 33}) {
    ::cudf::numeric_scalar<std::int64_t> big{-1234567890123LL, true, stream, device.resource};
    auto column = stage::broadcast_scalar(big, true, rows, stream, device.resource);
    CHECK(column != nullptr && column->size() == rows && column->null_count() == 0,
          "valid INT64 broadcast shape");
    for (auto v : column_values<std::int64_t>(device, column->view())) {
      CHECK(v == -1234567890123LL, "valid INT64 broadcast value");
    }
    ::cudf::fixed_point_scalar<numeric::decimal128> decimal{
        (__int128_t{1} << 100) + 7, numeric::scale_type{-3}, true, stream, device.resource};
    auto wide = stage::broadcast_scalar(decimal, true, rows, stream, device.resource);
    CHECK(wide != nullptr && wide->type() == decimal.type(), "DECIMAL128 broadcast type");
    for (auto v : column_values<__int128_t>(device, wide->view())) {
      CHECK(v == (__int128_t{1} << 100) + 7, "DECIMAL128 broadcast value");
    }
    ::cudf::numeric_scalar<bool> yes{true, true, stream, device.resource};
    auto flags = stage::broadcast_scalar(yes, true, rows, stream, device.resource);
    for (auto v : download<std::uint8_t>(flags->view().data<std::uint8_t>(),
                                         static_cast<std::size_t>(rows), device.stream.value())) {
      CHECK(v == 1, "BOOL8 broadcast value");
    }
    ::cudf::numeric_scalar<double> null_double{0.0, false, stream, device.resource};
    auto nulls = stage::broadcast_scalar(null_double, false, rows, stream, device.resource);
    CHECK(nulls != nullptr && nulls->size() == rows && nulls->null_count() == rows &&
              (rows == 0 || nulls->nullable()),
          "NULL FLOAT64 broadcast");
    auto const mask = download<::cudf::bitmask_type>(
        nulls->view().null_mask(),
        rows == 0 ? 0 : static_cast<std::size_t>(::cudf::num_bitmask_words(rows)),
        device.stream.value());
    for (::cudf::size_type i = 0; i < rows; ++i) {
      CHECK(!::cudf::bit_is_set(mask.data(), i), "NULL FLOAT64 broadcast bit");
    }
    ::cudf::string_scalar null_text{"", false, stream, device.resource};
    auto text = stage::broadcast_scalar(null_text, false, rows, stream, device.resource);
    CHECK(text != nullptr && text->type().id() == ::cudf::type_id::STRING &&
              text->size() == rows && text->null_count() == rows,
          "NULL TEXT broadcast");
    if (rows != 0) {
      ::cudf::strings_column_view const strings{text->view()};
      auto const offsets = column_values<std::int32_t>(device, strings.offsets());
      CHECK(offsets.size() == static_cast<std::size_t>(rows) + 1, "NULL TEXT offsets");
      for (auto v : offsets) CHECK(v == 0, "NULL TEXT offset value");
    }
    for (std::string const& value : {std::string{"a\xc3\xa9\xe6\x97\xa5"}, std::string{}}) {
      ::cudf::string_scalar valid_text{value, true, stream, device.resource};
      auto copies = stage::broadcast_scalar(valid_text, true, rows, stream, device.resource);
      CHECK(copies != nullptr && copies->type().id() == ::cudf::type_id::STRING &&
                copies->size() == rows && copies->null_count() == 0,
            "valid TEXT broadcast shape");
      if (rows == 0) continue;
      ::cudf::strings_column_view const strings{copies->view()};
      auto const offsets = column_values<std::int32_t>(device, strings.offsets());
      CHECK(offsets.size() == static_cast<std::size_t>(rows) + 1, "valid TEXT offsets");
      for (std::size_t i = 0; i < offsets.size(); ++i) {
        CHECK(offsets[i] == static_cast<std::int32_t>(i * value.size()), "valid TEXT offset value");
      }
      auto const bytes = static_cast<std::size_t>(rows) * value.size();
      CHECK(strings.chars_size(device.ref()) == static_cast<std::int64_t>(bytes),
            "valid TEXT byte count");
      auto const chars = download<char>(strings.chars_begin(device.ref()), bytes,
                                        device.stream.value());
      for (std::size_t i = 0; i < bytes; ++i) {
        CHECK(chars[i] == value[i % value.size()], "valid TEXT bytes");
      }
    }
  }
  // Past 2^31 - 1 bytes in all, refused before any allocation.
  ::cudf::string_scalar three{"abc", true, stream, device.resource};
  CHECK(stage::broadcast_scalar(three, true, std::numeric_limits<::cudf::size_type>::max() / 2,
                                stream, device.resource) == nullptr,
        "TEXT broadcast past the INT32 byte range");
}

void offsets_and_shifts(Device& device, std::mt19937_64& random) {
  for (std::size_t rows : {0u, 1u, 513u}) {
    std::vector<std::uint64_t> ids(rows);
    for (auto& id : ids) id = 1000 + random() % 100000;
    auto const column = upload(device, ::cudf::type_id::UINT64, ids);
    auto wide = stage::offset_ids(column->view(), 1000, ::cudf::data_type{::cudf::type_id::UINT64},
                                  device.ref(), device.resource);
    auto narrow = stage::offset_ids(column->view(), 1000, ::cudf::data_type{::cudf::type_id::INT32},
                                    device.ref(), device.resource);
    auto const w = column_values<std::uint64_t>(device, wide->view());
    auto const n = column_values<std::int32_t>(device, narrow->view());
    for (std::size_t i = 0; i < rows; ++i) {
      CHECK(w[i] == ids[i] - 1000 && n[i] == static_cast<std::int32_t>(ids[i] - 1000),
            "offset id %zu", i);
    }
    std::vector<std::int32_t> positions(rows);
    for (auto& p : positions) p = static_cast<std::int32_t>(random() % 1000);
    auto const input = upload(device, ::cudf::type_id::INT32, positions);
    auto shifted = stage::shift_positions(input->view(), 77, device.ref(),
                                          device.resource);
    auto const s = column_values<std::int32_t>(device, shifted->view());
    for (std::size_t i = 0; i < rows; ++i) CHECK(s[i] == positions[i] + 77, "shift %zu", i);
  }
}

void id_lower_bounds(Device& device, std::mt19937_64& random) {
  for (::cudf::size_type rows : {0, 1, 33, 513}) {
    std::vector<std::uint64_t> ids(rows);
    for (auto& id : ids) id = random() % 23;
    if (rows > 1) ids.back() = std::numeric_limits<std::uint64_t>::max();
    std::sort(ids.begin(), ids.end());
    for (::cudf::size_type count : {0, 1, 37}) {
      std::vector<std::uint64_t> needles(count);
      for (auto& needle : needles) needle = random() % 29;
      if (count > 1) {
        needles.front() = 0;
        needles.back() = std::numeric_limits<std::uint64_t>::max();
      }
      std::vector<std::uint64_t> expected;
      for (auto needle : needles)
        expected.push_back(std::count_if(ids.begin(), ids.end(),
                                          [needle](auto id) { return id < needle; }));
      for (::cudf::size_type offset : {0, 1}) {
        std::vector<std::uint64_t> padded_ids(offset, std::numeric_limits<std::uint64_t>::max());
        padded_ids.insert(padded_ids.end(), ids.begin(), ids.end());
        padded_ids.push_back(0);
        std::vector<std::uint64_t> padded_needles(offset, 0);
        padded_needles.insert(padded_needles.end(), needles.begin(), needles.end());
        padded_needles.push_back(std::numeric_limits<std::uint64_t>::max());
        auto const haystack = upload(device, ::cudf::type_id::UINT64, padded_ids);
        auto const input = upload(device, ::cudf::type_id::UINT64, padded_needles);
        auto const haystack_view = ::cudf::slice(haystack->view(), {offset, offset + rows}, device.ref()).front();
        auto const input_view = ::cudf::slice(input->view(), {offset, offset + count}, device.ref()).front();
        auto result = stage::lower_bound_ids(haystack_view, input_view, device.ref(), device.resource);
        CHECK(result->type().id() == ::cudf::type_id::UINT64 && !result->nullable(),
              "id insertion positions are non-null UINT64");
        CHECK(column_values<std::uint64_t>(device, result->view()) == expected,
              "id lower bounds (%d ids, %d needles, offset %d)", rows, count, offset);
      }
    }
  }
}

void distinct(Device& device, std::mt19937_64& random) {
  for (std::size_t rows : {0u, 1u, 2u, 100u, 5000u}) {
    for (std::uint64_t range : {std::uint64_t{3}, std::uint64_t{1} << 62}) {
      std::vector<std::uint64_t> ids(rows);
      for (auto& id : ids) id = random() % range;
      if (rows > 1) ids[0] = std::numeric_limits<std::uint64_t>::max();
      auto const column = upload(device, ::cudf::type_id::UINT64, ids);
      auto result = stage::sorted_distinct_ids(column->view(), device.ref(),
                                               device.resource);
      std::set<std::uint64_t> const expected(ids.begin(), ids.end());
      auto const got = column_values<std::uint64_t>(device, result->view());
      CHECK(std::vector<std::uint64_t>(expected.begin(), expected.end()) == got,
            "sorted distinct ids (%zu rows)", rows);
    }
  }
}

// label_order against a host counting sort: rows of each label in [0, groups)
// in row order, labels outside it (JoinNoMatch, negative, past the groups)
// left out, empty groups bounded by equal offsets.
void label_orders(Device& device, std::mt19937_64& random) {
  for (::cudf::size_type rows : {0, 1, 7, 4099}) {
    for (::cudf::size_type groups : {0, 1, 5, 1000, 70000}) {
      std::vector<std::int32_t> labels(rows);
      for (auto& label : labels) {
        auto const draw = random() % 10;
        label = draw == 0   ? ::cudf::JoinNoMatch
                : draw == 1 ? groups + static_cast<std::int32_t>(random() % 3)
                : draw == 2 ? -1 - static_cast<std::int32_t>(random() % 3)
                            : static_cast<std::int32_t>(random() % (groups + 1)) - 1;
      }
      std::vector<std::vector<std::int32_t>> members(static_cast<std::size_t>(groups));
      for (::cudf::size_type row = 0; row < rows; ++row) {
        if (labels[row] >= 0 && labels[row] < groups) members[labels[row]].push_back(row);
      }
      std::vector<std::int32_t> expected_rows;
      std::vector<std::uint64_t> expected_offsets;
      for (auto const& group : members) {
        expected_offsets.push_back(expected_rows.size());
        expected_rows.insert(expected_rows.end(), group.begin(), group.end());
      }
      expected_offsets.push_back(expected_rows.size());
      auto const column = upload(device, ::cudf::type_id::INT32, labels);
      auto const ordered = stage::label_order(column->view(), groups, device.ref(), device.resource);
      CHECK(ordered.rows->type().id() == ::cudf::type_id::INT32 && !ordered.rows->nullable() &&
                ordered.offsets->type().id() == ::cudf::type_id::UINT64 &&
                !ordered.offsets->nullable(),
            "label order types (%d rows, %d groups)", rows, groups);
      CHECK(column_values<std::int32_t>(device, ordered.rows->view()) == expected_rows,
            "rows by label, stable (%d rows, %d groups)", rows, groups);
      CHECK(column_values<std::uint64_t>(device, ordered.offsets->view()) == expected_offsets,
            "label offsets (%d rows, %d groups)", rows, groups);
    }
  }
}

void keyed_merge(Device& device, std::mt19937_64& random) {
  for (int trial = 0; trial < 40; ++trial) {
    auto const parts_count = 1 + static_cast<int>(random() % 6);
    std::vector<std::vector<std::uint64_t>> ids(parts_count);
    std::vector<std::vector<std::uint32_t>> sources(parts_count);
    std::vector<std::vector<std::uint64_t>> rows(parts_count);
    struct Row final {
      std::uint64_t id;
      std::uint32_t source;
      std::uint64_t row;
    };
    std::vector<Row> all;
    for (int p = 0; p < parts_count; ++p) {
      auto const size = trial % 7 == 0 ? 0 : random() % 50;
      std::set<std::uint64_t> part;
      while (part.size() < size) part.insert(random() % 80);
      for (auto id : part) {
        ids[p].push_back(id);
        sources[p].push_back(static_cast<std::uint32_t>(p));
        rows[p].push_back(random());
        all.push_back({id, static_cast<std::uint32_t>(p), rows[p].back()});
      }
    }
    std::stable_sort(all.begin(), all.end(),
                     [](Row const& a, Row const& b) { return a.id < b.id; });
    std::vector<Row> expected;
    for (auto const& row : all) {
      if (expected.empty() || expected.back().id != row.id) expected.push_back(row);
    }
    std::vector<std::unique_ptr<::cudf::column>> holds;
    std::vector<stage::KeyedPart> parts;
    for (int p = 0; p < parts_count; ++p) {
      holds.push_back(upload(device, ::cudf::type_id::UINT64, ids[p]));
      holds.push_back(upload(device, ::cudf::type_id::UINT32, sources[p]));
      holds.push_back(upload(device, ::cudf::type_id::UINT64, rows[p]));
      auto const n = holds.size();
      parts.push_back({holds[n - 3]->view(), holds[n - 2]->view(), holds[n - 1]->view()});
    }
    auto merged = stage::merge_first_of_each_id(parts, device.ref(), device.resource);
    auto const got_ids = column_values<std::uint64_t>(device, merged.ids->view());
    auto const got_sources = column_values<std::uint32_t>(device, merged.sources->view());
    auto const got_rows = column_values<std::uint64_t>(device, merged.rows->view());
    CHECK(got_ids.size() == expected.size() && got_sources.size() == expected.size() &&
              got_rows.size() == expected.size(),
          "keyed merge size (trial %d)", trial);
    for (std::size_t i = 0; i < expected.size(); ++i) {
      CHECK(got_ids[i] == expected[i].id && got_sources[i] == expected[i].source &&
                got_rows[i] == expected[i].row,
            "keyed merge row %zu (trial %d)", i, trial);
    }
  }
}

void maxima(Device& device, std::mt19937_64& random) {
  for (std::size_t count : {1u, 2u, 255u, 4097u}) {
    for (std::uint8_t ceiling : {std::uint8_t{1}, std::uint8_t{3}, std::uint8_t{255}}) {
      std::vector<std::uint8_t> values(count);
      for (auto& v : values) v = static_cast<std::uint8_t>(random() % ceiling);
      rmm::device_buffer data(values.data(), count, device.ref(), device.resource);
      auto const got = stage::max_byte(static_cast<std::uint8_t const*>(data.data()), count,
                                       device.ref(), device.resource);
      CHECK(got == *std::max_element(values.begin(), values.end()), "byte maximum (%zu)", count);
    }
  }
}

void masks(Device& device, std::mt19937_64& random) {
  for (::cudf::size_type rows : {0, 1, 31, 32, 33, 64, 1000}) {
    for (int nulls = 0; nulls < 3; ++nulls) {  // left null, right null, neither
      auto const words = static_cast<std::size_t>(::cudf::num_bitmask_words(rows));
      std::vector<::cudf::bitmask_type> left(words), right(words);
      for (auto& w : left) w = static_cast<::cudf::bitmask_type>(random());
      for (auto& w : right) w = static_cast<::cudf::bitmask_type>(random());
      rmm::device_buffer left_d(left.data(), words * sizeof(::cudf::bitmask_type),
                                device.ref(), device.resource);
      rmm::device_buffer right_d(right.data(), words * sizeof(::cudf::bitmask_type),
                                 device.ref(), device.resource);
      rmm::device_buffer count(sizeof(std::uint32_t), device.ref(), device.resource);
      auto const* l = nulls == 0 ? nullptr : static_cast<::cudf::bitmask_type const*>(left_d.data());
      auto const* r = nulls == 1 ? nullptr : static_cast<::cudf::bitmask_type const*>(right_d.data());
      auto out = stage::and_null_masks(l, r, rows, static_cast<std::uint32_t*>(count.data()),
                                       device.ref(), device.resource);
      auto const got = download<::cudf::bitmask_type>(out.data(), words, device.stream.value());
      auto const valid = download<std::uint32_t>(count.data(), 1, device.stream.value()).front();
      std::uint32_t expected_valid{};
      for (::cudf::size_type i = 0; i < rows; ++i) {
        auto const a = l == nullptr || ::cudf::bit_is_set(left.data(), i);
        auto const b = r == nullptr || ::cudf::bit_is_set(right.data(), i);
        CHECK(::cudf::bit_is_set(got.data(), i) == (a && b), "mask bit %d of %d", i, rows);
        expected_valid += (a && b) ? 1 : 0;
      }
      CHECK(valid == expected_valid, "valid count %u, expected %u (%d rows)", valid,
            expected_valid, rows);
    }
  }
}

// `values` with row i NULL where `nulls[i]` (a mask only when some row is).
template <typename T>
std::unique_ptr<::cudf::column> upload_nullable(Device& device, ::cudf::data_type type,
                                              std::vector<T> const& values,
                                              std::vector<bool> const& nulls) {
  auto const rows = static_cast<::cudf::size_type>(values.size());
  auto column =
      ::cudf::make_fixed_width_column(type, rows, ::cudf::mask_state::UNALLOCATED, device.ref(),
                                    device.resource);
  if (rows != 0) {
    runtime(cudaMemcpyAsync(column->mutable_view().head(), values.data(),
                            values.size() * sizeof(T), cudaMemcpyHostToDevice,
                            device.stream.value()));
  }
  auto const null_count =
      static_cast<::cudf::size_type>(std::count(nulls.begin(), nulls.end(), true));
  if (null_count != 0) {
    std::vector<::cudf::bitmask_type> words(::cudf::num_bitmask_words(rows), 0);
    for (::cudf::size_type i = 0; i < rows; ++i) {
      if (!nulls[i]) ::cudf::set_bit_unsafe(words.data(), i);
    }
    rmm::device_buffer mask(::cudf::bitmask_allocation_size_bytes(rows), device.ref(),
                            device.resource);
    runtime(cudaMemcpyAsync(mask.data(), words.data(), words.size() * sizeof(words[0]),
                            cudaMemcpyHostToDevice, device.stream.value()));
    column->set_null_mask(std::move(mask), null_count);
  }
  runtime(cudaStreamSynchronize(device.stream.value()));
  return column;
}

// Per geometry row, whether its state is not CUGEO_GEOMETRY_CUDA_NULL (0).
void non_null_rows(Device& device, std::mt19937_64& random) {
  for (::cudf::size_type rows : {0, 1, 33, 4097}) {
    std::vector<std::uint8_t> states(static_cast<std::size_t>(rows));
    for (auto& state : states) state = static_cast<std::uint8_t>(random() % 3);
    rmm::device_buffer data(states.data(), states.size(), device.ref(), device.resource);
    auto const flags = stage::non_null_rows(static_cast<std::uint8_t const*>(data.data()), rows,
                                            device.ref(), device.resource);
    CHECK(flags->type().id() == ::cudf::type_id::BOOL8 && flags->size() == rows &&
              !flags->nullable(),
          "presence column shape (%d rows)", rows);
    auto const got = column_values<std::uint8_t>(device, flags->view());
    for (::cudf::size_type i = 0; i < rows; ++i) {
      CHECK(got[i] == (states[i] != 0 ? 1 : 0), "presence of row %d (state %u)", i, states[i]);
    }
  }
}

// Each column's least and greatest counted value, from a host model, in one
// call: a row counts when it is valid and, with presence given, present.
// NULL and absent payloads sit outside the counted range, so a reduction
// that reads them widens or invents a range.
void int32_ranges(Device& device, std::mt19937_64& random) {
  std::vector<std::unique_ptr<::cudf::column>> owned;
  std::vector<stage::Int32Rows> columns;
  std::vector<std::optional<stage::Int32Range>> expected;
  auto add = [&](std::vector<std::int32_t> values, std::vector<bool> nulls,
                 ::cudf::size_type offset, std::optional<std::vector<bool>> present = {}) {
    auto const rows = static_cast<::cudf::size_type>(values.size());
    owned.push_back(upload_nullable(device, ::cudf::data_type{::cudf::type_id::INT32}, values, nulls));
    stage::Int32Rows column{::cudf::slice(owned.back()->view(), {offset, rows}).front(), {}};
    if (present) {
      std::vector<std::uint8_t> bytes(present->begin(), present->end());
      owned.push_back(upload<std::uint8_t>(device, ::cudf::type_id::BOOL8, bytes));
      column.present = ::cudf::slice(owned.back()->view(), {offset, rows}).front();
    }
    std::optional<stage::Int32Range> range;
    for (::cudf::size_type i = offset; i < rows; ++i) {
      if (nulls[i] || (present && !(*present)[i])) continue;
      if (!range) range = stage::Int32Range{values[i], values[i]};
      range->low = std::min(range->low, values[i]);
      range->high = std::max(range->high, values[i]);
    }
    columns.push_back(column);
    expected.push_back(range);
  };
  constexpr auto low = std::numeric_limits<std::int32_t>::min();
  constexpr auto high = std::numeric_limits<std::int32_t>::max();
  add({}, {}, 0);
  add({4326, 0, 4326, 0}, {false, true, false, true}, 0);
  add({0, 0, 0}, {true, true, true}, 0);
  add({7, 7, 7}, {false, false, false}, 0);
  add({-5, 4326, 3857, 99}, {true, false, false, true}, 1);
  add({low, high, 1}, {false, false, true}, 0);
  add({high, 0, low}, {true, false, true}, 0);
  add({}, {}, 0, std::vector<bool>{});
  add({4326, 0, 4326, 0}, {false, false, false, false}, 0, {{true, false, true, false}});
  add({0, 0, 0}, {false, false, false}, 0, {{false, false, false}});
  add({0, 0, 9}, {false, false, false}, 0, {{true, true, true}});
  add({-5, 4326, 3857, 99, 4326}, {false, false, true, false, false}, 1,
      {{true, true, true, false, true}});
  for (::cudf::size_type rows : {33, 1000, 70000}) {
    std::vector<std::int32_t> values(static_cast<std::size_t>(rows));
    std::vector<bool> nulls(values.size());
    std::vector<bool> present(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      nulls[i] = random() % 3 == 0;
      present[i] = random() % 4 != 0;
      values[i] = nulls[i] || !present[i] ? (random() % 2 ? low : high)
                                          : 2000 + static_cast<int>(random() % 50);
    }
    add(values, nulls, rows / 7);
    add(values, nulls, rows / 5, present);
  }
  auto const got = stage::int32_ranges(columns, device.ref(), device.resource);
  CHECK(got.size() == expected.size(), "range count %zu", got.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    CHECK(got[i].has_value() == expected[i].has_value(), "range presence of column %zu", i);
    if (!got[i]) continue;
    CHECK(got[i]->low == expected[i]->low && got[i]->high == expected[i]->high,
          "range of column %zu: [%d, %d], expected [%d, %d]", i, got[i]->low, got[i]->high,
          expected[i]->low, expected[i]->high);
  }
  CHECK(stage::int32_ranges({}, device.ref(), device.resource).empty(), "no columns");
  auto const refuses = [&](stage::Int32Rows const& column) {
    try {
      (void)stage::int32_ranges(std::span{&column, 1}, device.ref(), device.resource);
    } catch (std::exception const&) {
      return true;
    }
    return false;
  };
  auto const wide = upload<std::int64_t>(device, ::cudf::type_id::INT64, {1});
  auto const two = upload<std::int32_t>(device, ::cudf::type_id::INT32, {1, 2});
  auto const flags = upload<std::uint8_t>(device, ::cudf::type_id::BOOL8, {1});
  auto const null_flags =
      upload_nullable<std::uint8_t>(device, ::cudf::data_type{::cudf::type_id::BOOL8}, {1, 1},
                                    {false, true});
  CHECK(refuses({wide->view(), {}}), "non-INT32 column refused");
  CHECK(refuses({two->view(), flags->view()}), "presence of another size refused");
  CHECK(refuses({two->view(), two->view()}), "non-BOOL8 presence refused");
  CHECK(refuses({two->view(), null_flags->view()}), "presence with NULLs refused");
}

// Validity per row (all valid without a mask).
std::vector<bool> validity(Device& device, ::cudf::column_view view) {
  std::vector<bool> out(static_cast<std::size_t>(view.size()), true);
  if (!view.nullable() || view.size() == 0) return out;
  auto const words =
      download<::cudf::bitmask_type>(view.null_mask(),
                                   ::cudf::num_bitmask_words(view.offset() + view.size()),
                                   device.stream.value());
  for (::cudf::size_type i = 0; i < view.size(); ++i) {
    out[i] = ::cudf::bit_is_set(words.data(), view.offset() + i);
  }
  return out;
}

// A stock downstream copy reads the whole published allocation. The source
// leaves NULL payloads and validity padding unwritten so initcheck
// catches any read of those bytes before publication.
void fixed_width_copies(Device& device) {
  auto const stream = device.ref();
  auto const types = std::array{::cudf::data_type{::cudf::type_id::BOOL8},
                                ::cudf::data_type{::cudf::type_id::INT16},
                                ::cudf::data_type{::cudf::type_id::FLOAT32},
                                ::cudf::data_type{::cudf::type_id::FLOAT64},
                                ::cudf::data_type{::cudf::type_id::TIMESTAMP_MICROSECONDS},
                                ::cudf::data_type{::cudf::type_id::DECIMAL128, -3}};
  for (auto const type : types) {
    auto const width = ::cudf::size_of(type);
    for (::cudf::size_type const rows : {0, 1, 3, 25, 33, 65, 300}) {
      for (::cudf::size_type const offset : {0, 1, 7, 33}) {
        auto const total = offset + rows;
        auto source = ::cudf::make_fixed_width_column(type, total, ::cudf::mask_state::UNINITIALIZED,
                                                    stream, device.resource);
        auto* data = static_cast<std::uint8_t*>(source->mutable_view().head());
        std::vector<std::uint8_t> values(static_cast<std::size_t>(total) * width);
        std::vector<std::uint8_t> bits((static_cast<std::size_t>(total) + 7) / 8);
        ::cudf::size_type nulls{};
        for (::cudf::size_type i = 0; i < total; ++i) {
          if (i % 3 == 1 || i % 7 == 3) {
            nulls += i >= offset ? 1 : 0;
            continue;
          }
          bits[i / 8] |= std::uint8_t(1u << (i % 8));
          for (std::size_t byte = 0; byte < width; ++byte) {
            values[i * width + byte] = type.id() == ::cudf::type_id::BOOL8
                                           ? std::uint8_t(i % 2)
                                           : std::uint8_t(i * 13 + byte * 7 + 1);
          }
          runtime(cudaMemcpyAsync(data + i * width, values.data() + i * width, width,
                                  cudaMemcpyHostToDevice, stream.get()));
        }
        if (!bits.empty()) {
          runtime(cudaMemcpyAsync(source->mutable_view().null_mask(), bits.data(), bits.size(),
                                  cudaMemcpyHostToDevice, stream.get()));
        }
        ::cudf::column_view const view{type, rows, source->view().head(),
                                     source->view().null_mask(), nulls, offset};
        auto copy = stage::copy_column(view, stream, device.resource);
        auto const downstream = std::make_unique<::cudf::column>(copy->view(), stream, device.resource);
        copy.reset();
        source.reset();
        auto const published = downstream->view();
        CHECK(published.type() == type && published.size() == rows && published.offset() == 0,
              "copy type, scale and size");
        CHECK(published.null_count() == nulls && published.nullable() == (rows != 0),
              "copy null count");
        if (rows == 0) {
          runtime(cudaStreamSynchronize(stream.get()));
          continue;
        }
        auto const actual = download<std::uint8_t>(published.head(),
                                                   static_cast<std::size_t>(rows) * width,
                                                   stream.get());
        auto const mask = download<std::uint8_t>(published.null_mask(), (rows + 7) / 8,
                                                 stream.get());
        for (::cudf::size_type row = 0; row < rows; ++row) {
          auto const i = offset + row;
          auto const valid = (bits[i / 8] >> (i % 8) & 1) != 0;
          CHECK(((mask[row / 8] >> (row % 8) & 1) != 0) == valid, "copy validity of row %d", row);
          if (!valid) continue;
          CHECK(std::equal(actual.begin() + row * width, actual.begin() + (row + 1) * width,
                           values.begin() + i * width),
                "copy value of valid row %d", row);
        }
      }
    }
  }
  // Non-nullable fixed-width values use the stock column copy.
  std::vector<std::int64_t> const ints{5, -7, 9};
  auto const plain = upload(device, ::cudf::type_id::INT64, ints);
  auto const plain_copy = stage::copy_column(plain->view(), stream, device.resource);
  CHECK(!plain_copy->nullable() &&
            column_values<std::int64_t>(device, plain_copy->view()) == ints,
        "non-nullable copy");
}

// true_positions over a borrowed nullable BOOL8 view, as a FILTER reads a
// Boolean field it does not own. NULL rows alternate between a payload left
// unwritten, which initcheck catches if read, and a written TRUE byte,
// which must still not keep the row; the mask is written in whole words.
void borrowed_true_positions(Device& device) {
  auto const stream = device.ref();
  for (cudf::size_type const rows : {0, 1, 33, 300}) {
    for (cudf::size_type const offset : {0, 5, 33}) {
      auto const total = offset + rows;
      rmm::device_buffer payload(static_cast<std::size_t>(std::max(total, 1)), stream,
                                 device.resource);
      auto const words = cudf::num_bitmask_words(std::max(total, 1));
      std::vector<cudf::bitmask_type> mask(static_cast<std::size_t>(words), 0);
      std::vector<std::int32_t> expected;
      cudf::size_type nulls{};
      for (cudf::size_type i = 0; i < total; ++i) {
        auto* byte = static_cast<std::uint8_t*>(payload.data()) + i;
        if (i % 3 == 1) {
          nulls += i >= offset ? 1 : 0;
          if (i % 2 == 0) {
            static constexpr std::uint8_t kTrue = 1;
            runtime(cudaMemcpyAsync(byte, &kTrue, 1, cudaMemcpyHostToDevice, stream.get()));
          }
          continue;
        }
        mask[static_cast<std::size_t>(i / 32)] |= cudf::bitmask_type{1} << (i % 32);
        static constexpr std::uint8_t kValues[2] = {0, 1};
        auto const value = (i * 7) % 5 < 3;
        runtime(cudaMemcpyAsync(byte, &kValues[value ? 1 : 0], 1, cudaMemcpyHostToDevice,
                                stream.get()));
        if (value && i >= offset) expected.push_back(i - offset);
      }
      rmm::device_buffer bits(mask.size() * sizeof(cudf::bitmask_type), stream, device.resource);
      runtime(cudaMemcpyAsync(bits.data(), mask.data(), bits.size(), cudaMemcpyHostToDevice,
                              stream.get()));
      runtime(cudaStreamSynchronize(stream.get()));
      cudf::column_view const condition{cudf::data_type{cudf::type_id::BOOL8}, rows,
                                        payload.data(),
                                        static_cast<cudf::bitmask_type const*>(bits.data()),
                                        nulls, offset};
      auto const positions = stage::true_positions(condition, stream, device.resource);
      CHECK(positions->type().id() == cudf::type_id::INT32 && !positions->nullable() &&
                positions->size() == static_cast<cudf::size_type>(expected.size()),
            "true positions shape, %d rows at offset %d", rows, offset);
      CHECK(column_values<std::int32_t>(device, positions->view()) == expected,
            "true positions, %d rows at offset %d", rows, offset);
    }
  }
}

// true_positions allocates the positions at the kept size: over 2^20 rows of
// which every 16th is TRUE, its peak allocation stays below the 4 bytes per
// row a frame-sized position buffer would take.
void kept_sized_true_positions(Device& device) {
  constexpr ::cudf::size_type rows = 1 << 20;
  std::vector<std::uint8_t> flags(rows, 0);
  for (::cudf::size_type i = 0; i < rows; i += 16) flags[static_cast<std::size_t>(i)] = 1;
  auto const condition = upload(device, ::cudf::type_id::BOOL8, flags);
  rmm::mr::statistics_resource_adaptor stats{device.resource};
  auto const positions = stage::true_positions(condition->view(), device.ref(), stats);
  CHECK(positions->size() == rows / 16, "kept-sized true positions: %d kept", positions->size());
  auto const peak = stats.get_bytes_counter().peak;
  CHECK(peak < static_cast<std::int64_t>(rows) * 4 / 2,
        "kept-sized true positions: peak %lld bytes for %d rows", static_cast<long long>(peak),
        rows);
}

void nullable_text_copy(Device& device) {
  auto const stream = device.ref();
  ::cudf::string_scalar const word{"ab", true, stream, device.resource};
  auto text = ::cudf::make_column_from_scalar(word, 3, stream, device.resource);
  text->set_null_mask(::cudf::create_null_mask(3, ::cudf::mask_state::ALL_VALID, stream,
                                             device.resource), 0);
  ::cudf::set_null_mask(text->mutable_view().null_mask(), 1, 2, false, stream);
  text->set_null_count(1);
  auto const text_copy = stage::copy_column(::cudf::slice(text->view(), {1, 3}, stream).front(),
                                            stream, device.resource);
  CHECK(text_copy->type().id() == ::cudf::type_id::STRING && text_copy->size() == 2 &&
            text_copy->null_count() == 1 &&
            validity(device, text_copy->view()) == (std::vector<bool>{false, true}),
        "nullable text copy");
}

void boolean_masks(Device& device, std::mt19937_64& random) {
  for (::cudf::size_type rows : {0, 1, 31, 32, 33, 64, 65, 256, 257, 1024}) {
    for (::cudf::size_type offset : {0, 3, 33}) {
      for (int pattern = 0; pattern < 4; ++pattern) {
        auto const size = static_cast<std::size_t>(offset + rows + 2);
        std::vector<std::uint8_t> values(size);
        std::vector<bool> nulls(size);
        for (std::size_t i = 0; i < size; ++i) {
          values[i] = pattern == 0 ? 1 : pattern == 1 ? 0 : random() % 2;
          nulls[i] = pattern == 3 || (pattern == 2 && i % 7 == 1);
        }
        auto column = upload_nullable(device, ::cudf::data_type{::cudf::type_id::BOOL8}, values,
                                        nulls);
        auto const slices = ::cudf::slice(column->view(), {offset, offset + rows}, device.ref());
        auto [mask, null_count] =
            stage::boolean_mask(slices.front(), device.ref(), device.resource);
        auto const bits = download<::cudf::bitmask_type>(
            mask.data(), ::cudf::num_bitmask_words(rows), device.stream.value());
        ::cudf::size_type expected_nulls{};
        for (::cudf::size_type row = 0; row < rows; ++row) {
          auto const index = static_cast<std::size_t>(offset + row);
          bool const expected = !nulls[index] && values[index] != 0;
          CHECK(::cudf::bit_is_set(bits.data(), row) == expected,
                "Boolean mask row %d of %d at offset %d", row, rows, offset);
          expected_nulls += expected ? 0 : 1;
        }
        CHECK(null_count == expected_nulls, "Boolean mask null count %d, expected %d",
              null_count, expected_nulls);
        auto [known, known_nulls] = stage::boolean_mask(slices.front(), device.ref(),
                                                        device.resource, rows - expected_nulls);
        auto const known_bits = download<::cudf::bitmask_type>(
            known.data(), ::cudf::num_bitmask_words(rows), device.stream.value());
        for (::cudf::size_type row = 0; row < rows; ++row) {
          CHECK(::cudf::bit_is_set(known_bits.data(), row) == ::cudf::bit_is_set(bits.data(), row),
                "Boolean mask with a known count, row %d of %d", row, rows);
        }
        CHECK(known_nulls == expected_nulls, "Boolean mask known null count %d, expected %d",
              known_nulls, expected_nulls);
      }
    }
  }
}

// boolean_codes over a BOOL8 slice with NULL rows, alone and gated by a
// non-null BOOL8 presence slice at another offset, against a host model.
void boolean_code_maps(Device& device, std::mt19937_64& random) {
  for (::cudf::size_type rows : {0, 1, 33, 257}) {
    for (::cudf::size_type offset : {0, 5}) {
      auto const size = static_cast<std::size_t>(offset + rows + 7);
      std::vector<std::uint8_t> values(size);
      std::vector<bool> nulls(size);
      std::vector<std::uint8_t> presence(size);
      for (std::size_t i = 0; i < size; ++i) {
        values[i] = random() % 2;
        nulls[i] = i % 7 == 2;
        presence[i] = i % 5 != 1;
      }
      auto column =
          upload_nullable(device, ::cudf::data_type{::cudf::type_id::BOOL8}, values, nulls);
      auto gate = upload(device, ::cudf::type_id::BOOL8, presence);
      auto const slice = ::cudf::slice(column->view(), {offset, offset + rows}, device.ref());
      auto const gate_slice =
          ::cudf::slice(gate->view(), {offset + 2, offset + 2 + rows}, device.ref());
      for (bool gated : {false, true}) {
        auto const codes = stage::boolean_codes(slice.front(), gated ? &gate_slice.front() : nullptr,
                                                7, 9, device.ref(), device.resource);
        CHECK(codes->type().id() == ::cudf::type_id::UINT8 && !codes->nullable() &&
                  codes->size() == rows,
              "Boolean codes shape");
        auto const got = column_values<std::uint8_t>(device, codes->view());
        for (::cudf::size_type row = 0; row < rows; ++row) {
          auto const index = static_cast<std::size_t>(offset + row);
          auto const present = !nulls[index] && (!gated || presence[index + 2] != 0);
          std::uint8_t const expected = present ? (values[index] ? 9 : 7) : 0;
          CHECK(got[static_cast<std::size_t>(row)] == expected,
                "Boolean code row %d of %d at offset %d, gated %d", row, rows, offset, int(gated));
        }
      }
    }
  }
}

// row_flags over row lists read at view offset 3 of a longer column, with
// repeated rows and with NULL entries (whose rows stay unflagged unless a
// non-null entry names them), against a host model.
void row_flag_maps(Device& device, std::mt19937_64& random) {
  constexpr ::cudf::size_type kOffset = 3;
  for (::cudf::size_type count : {0, 1, 33, 1000}) {
    for (::cudf::size_type entries : {0, 1, 2 * count}) {
      if (count == 0 && entries != 0) continue;
      std::vector<std::int32_t> rows(static_cast<std::size_t>(kOffset + entries), -1);
      std::vector<bool> nulls(rows.size(), true);
      for (auto i = static_cast<std::size_t>(kOffset); i < rows.size(); ++i) {
        rows[i] = static_cast<std::int32_t>(random() % static_cast<std::uint64_t>(count));
        nulls[i] = random() % 4 == 0;
      }
      for (bool nullable : {false, true}) {
        std::vector<std::uint8_t> want(static_cast<std::size_t>(count), 0);
        ::cudf::size_type null_count{};
        for (auto i = static_cast<std::size_t>(kOffset); i < rows.size(); ++i) {
          if (!nullable || !nulls[i]) want[static_cast<std::size_t>(rows[i])] = 1;
          if (nullable && nulls[i]) ++null_count;
        }
        auto const column =
            upload_nullable(device, ::cudf::data_type{::cudf::type_id::INT32}, rows,
                            nullable ? nulls : std::vector<bool>(rows.size(), false));
        auto const whole = column->view();
        ::cudf::column_view const view{whole.type(), entries, whole.head(), whole.null_mask(),
                                     null_count, kOffset};
        auto const flags = stage::row_flags(view, count, device.ref(), device.resource);
        CHECK(flags->type().id() == ::cudf::type_id::BOOL8 && flags->size() == count &&
                  !flags->nullable(),
              "row flags shape (%d rows, %d entries)", count, entries);
        auto const got = download<std::uint8_t>(flags->view().data<std::uint8_t>(),
                                                static_cast<std::size_t>(count),
                                                device.stream.value());
        CHECK(got == want, "row flags (%d rows, %d entries, %s)", count, entries,
              nullable ? "nullable" : "non-null");
      }
    }
  }
  // A negative row count is a broken caller invariant (stage_device_columns.hpp).
  auto const rows = upload_nullable(device, ::cudf::data_type{::cudf::type_id::INT32},
                                    std::vector<std::int32_t>{0}, std::vector<bool>{false});
  std::optional<cugeo_geometry_cudf_status> status;
  try {
    (void)stage::row_flags(rows->view(), -1, device.ref(), device.resource);
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    status = error.status();
  }
  CHECK(status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "row flags of a negative count: INTERNAL_FAILURE");
}

// product_row_pairs windows against k -> (k / inner, k % inner): whole and
// partial products, empty windows, and a window of a product of more than
// 2^31 pairs ending at its last pair; a window leaving the product or an
// empty inner side is refused.
void product_pairs(Device& device) {
  struct Window final {
    ::cudf::size_type outer;
    ::cudf::size_type inner;
    std::uint64_t first;
    ::cudf::size_type rows;
  };
  constexpr ::cudf::size_type kWide = 70'000;
  constexpr std::uint64_t kWideTotal = std::uint64_t{kWide} * kWide;
  for (auto const& window :
       {Window{1, 1, 0, 1}, Window{3, 5, 0, 15}, Window{3, 5, 4, 7}, Window{3, 5, 15, 0},
        Window{0, 4, 0, 0}, Window{1000, 3, 1234, 1766},
        Window{kWide, kWide, kWideTotal - 5000, 5000}}) {
    auto const pairs = stage::product_row_pairs(window.first, window.rows, window.outer,
                                                window.inner, device.ref(), device.resource);
    CHECK(pairs.outer->type().id() == ::cudf::type_id::INT32 &&
              pairs.inner->type().id() == ::cudf::type_id::INT32 &&
              pairs.outer->size() == window.rows && pairs.inner->size() == window.rows &&
              !pairs.outer->nullable() && !pairs.inner->nullable(),
          "product row pairs shape (%d x %d from %llu)", window.outer, window.inner,
          static_cast<unsigned long long>(window.first));
    auto const outer = column_values<std::int32_t>(device, pairs.outer->view());
    auto const inner = column_values<std::int32_t>(device, pairs.inner->view());
    for (::cudf::size_type row = 0; row < window.rows; ++row) {
      auto const k = window.first + static_cast<std::uint64_t>(row);
      CHECK(outer[row] == static_cast<std::int32_t>(k / window.inner) &&
                inner[row] == static_cast<std::int32_t>(k % window.inner),
            "product row pair %llu of %d x %d", static_cast<unsigned long long>(k), window.outer,
            window.inner);
    }
  }
  for (auto const& window : {Window{3, 5, 14, 2}, Window{3, 5, 16, 0}, Window{3, 0, 0, 0},
                             Window{3, 5, 0, -1}}) {
    std::optional<cugeo_geometry_cudf_status> status;
    try {
      (void)stage::product_row_pairs(window.first, window.rows, window.outer, window.inner,
                                     device.ref(), device.resource);
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      status = error.status();
    }
    CHECK(status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
          "product row pairs outside %d x %d (from %llu, %d rows): INTERNAL_FAILURE",
          window.outer, window.inner, static_cast<unsigned long long>(window.first), window.rows);
  }
}

// row_flags where many entries name the same rows (every entry one of three
// rows, so whole warps store to one flag) and entries outside [0, count)
// (-1, count, INT32_MAX), which write nothing.
void row_flag_repeats(Device& device) {
  constexpr ::cudf::size_type kCount = 70;
  constexpr std::int32_t kNamed[] = {0, 37, kCount - 1};
  constexpr std::int32_t kOutside[] = {-1, kCount, std::numeric_limits<std::int32_t>::max()};
  for (bool outside : {false, true}) {
    std::vector<std::int32_t> rows;
    for (std::size_t i = 0; i < 100'000; ++i) {
      rows.push_back(outside && i % 5 == 0 ? kOutside[i % 3] : kNamed[i % 3]);
    }
    std::vector<std::uint8_t> want(static_cast<std::size_t>(kCount), 0);
    for (auto const row : kNamed) want[static_cast<std::size_t>(row)] = 1;
    auto const column = upload_nullable(device, ::cudf::data_type{::cudf::type_id::INT32}, rows,
                                        std::vector<bool>(rows.size(), false));
    auto const flags = stage::row_flags(column->view(), kCount, device.ref(), device.resource);
    auto const got = download<std::uint8_t>(flags->view().data<std::uint8_t>(),
                                            static_cast<std::size_t>(kCount),
                                            device.stream.value());
    CHECK(got == want, "row flags over repeated entries%s",
          outside ? " and entries outside the rows" : "");
  }
}

// The two results agree: type, size, null count, validity, and the value
// bytes of every valid row. Both may instead refuse the operation.
void same_result(Device& device, std::optional<std::unique_ptr<::cudf::column>> const& expected,
                 std::optional<std::unique_ptr<::cudf::column>> const& got, char const* what) {
  CHECK(expected.has_value() == got.has_value(), "%s: one form refused", what);
  if (!expected.has_value()) return;
  auto const a = (*expected)->view();
  auto const b = (*got)->view();
  CHECK(a.type() == b.type() && a.size() == b.size(), "%s: shape", what);
  CHECK(a.null_count() == b.null_count(), "%s: null count %d vs %d", what, a.null_count(),
        b.null_count());
  auto const va = validity(device, a);
  auto const vb = validity(device, b);
  CHECK(va == vb, "%s: validity", what);
  auto const width = static_cast<std::size_t>(::cudf::size_of(a.type()));
  auto const da = download<std::uint8_t>(a.head(), a.size() * width, device.stream.value());
  auto const db = download<std::uint8_t>(b.head(), b.size() * width, device.stream.value());
  for (::cudf::size_type i = 0; i < a.size(); ++i) {
    if (!va[i]) continue;
    CHECK(std::memcmp(da.data() + i * width, db.data() + i * width, width) == 0,
          "%s: value of row %d", what, i);
  }
}

// `column` OP `value` (or `value` OP `column`) with the scalar operand, and
// with the scalar broadcast to a column of known validity.
void binop_forms(Device& device, ::cudf::column_view column, ::cudf::scalar const& value,
                 std::vector<::cudf::binary_operator> const& ops, ::cudf::data_type output,
                 std::string const& what) {
  auto const stream = device.ref();
  auto const valid = value.is_valid(stream);
  auto broadcast = stage::broadcast_scalar(value, valid, column.size(), stream, device.resource);
  CHECK(broadcast != nullptr, "%s: broadcast", what.c_str());
  for (auto const op : ops) {
    for (bool const scalar_left : {false, true}) {
      auto const run = [&](bool as_column) -> std::optional<std::unique_ptr<::cudf::column>> {
        try {
          if (as_column) {
            return scalar_left ? ::cudf::binary_operation(broadcast->view(), column, op, output,
                                                        stream, device.resource)
                               : ::cudf::binary_operation(column, broadcast->view(), op, output,
                                                        stream, device.resource);
          }
          return scalar_left
                     ? ::cudf::binary_operation(value, column, op, output, stream, device.resource)
                     : ::cudf::binary_operation(column, value, op, output, stream, device.resource);
        } catch (std::exception const&) {
          return std::nullopt;
        }
      };
      auto const label = what + " op " + std::to_string(static_cast<int>(op)) +
                         (scalar_left ? " scalar-left" : " scalar-right");
      same_result(device, run(false), run(true), label.c_str());
    }
  }
}

void broadcast_binops(Device& device) {
  using op = ::cudf::binary_operator;
  auto const stream = device.ref();
  auto const boolean = ::cudf::data_type{::cudf::type_id::BOOL8};
  std::vector<op> const comparisons{op::EQUAL, op::NOT_EQUAL,     op::LESS,
                                    op::GREATER, op::LESS_EQUAL, op::GREATER_EQUAL,
                                    op::NULL_EQUALS};
  for (std::size_t rows : {0u, 1u, 37u}) {
    std::vector<bool> nulls(rows);
    for (std::size_t i = 0; i < rows; ++i) nulls[i] = i % 3 == 1;
    std::vector<bool> const none(rows, false);

    std::vector<std::int64_t> ints(rows);
    for (std::size_t i = 0; i < rows; ++i) {
      ints[i] = i % 5 == 0 ? std::numeric_limits<std::int64_t>::min()
                           : static_cast<std::int64_t>(i) * 86'400'000'000LL - 7;
    }
    auto const int64 = ::cudf::data_type{::cudf::type_id::INT64};
    for (auto const& mask : {nulls, none}) {
      auto const column = upload_nullable(device, int64, ints, mask);
      for (bool const valid : {true, false}) {
        ::cudf::numeric_scalar<std::int64_t> const day{86'400'000'000LL, valid, stream,
                                                     device.resource};
        binop_forms(device, column->view(), day, comparisons, boolean, "INT64");
        binop_forms(device, column->view(), day, {op::DIV, op::SUB, op::MUL}, int64,
                    "INT64 arithmetic");
      }
    }

    std::vector<double> const specials{std::nan(""), -0.0, 0.0,
                                       std::numeric_limits<double>::infinity(),
                                       -std::numeric_limits<double>::infinity(), 1.5, -2.25};
    std::vector<double> doubles(rows);
    for (std::size_t i = 0; i < rows; ++i) doubles[i] = specials[i % specials.size()];
    auto const float64 = ::cudf::data_type{::cudf::type_id::FLOAT64};
    auto const floats = upload_nullable(device, float64, doubles, nulls);
    for (double const s : {0.0, -0.0, std::nan(""), 1.5}) {
      for (bool const valid : {true, false}) {
        ::cudf::numeric_scalar<double> const value{s, valid, stream, device.resource};
        binop_forms(device, floats->view(), value, comparisons, boolean, "FLOAT64");
      }
    }

    std::vector<std::uint8_t> flags(rows);
    for (std::size_t i = 0; i < rows; ++i) flags[i] = i % 2;
    auto const bools = upload_nullable(device, boolean, flags, nulls);
    for (bool const s : {true, false}) {
      for (bool const valid : {true, false}) {
        ::cudf::numeric_scalar<bool> const value{s, valid, stream, device.resource};
        binop_forms(device, bools->view(), value,
                    {op::NULL_LOGICAL_AND, op::NULL_LOGICAL_OR, op::EQUAL}, boolean, "BOOL8");
      }
    }

    std::vector<std::int64_t> cents(rows);
    for (std::size_t i = 0; i < rows; ++i) cents[i] = static_cast<std::int64_t>(i) * 37 - 500;
    auto const decimal64 = upload_nullable(
        device, ::cudf::data_type{::cudf::type_id::DECIMAL64, -2}, cents, nulls);
    std::vector<__int128_t> wide(rows);
    for (std::size_t i = 0; i < rows; ++i) wide[i] = (__int128_t{cents[i]} << 70) + 3;
    auto const decimal128 = upload_nullable(
        device, ::cudf::data_type{::cudf::type_id::DECIMAL128, -3}, wide, nulls);
    auto const timestamps = upload_nullable(
        device, ::cudf::data_type{::cudf::type_id::TIMESTAMP_MICROSECONDS}, ints, nulls);
    for (bool const valid : {true, false}) {
      ::cudf::fixed_point_scalar<numeric::decimal64> const d64{
          std::int64_t{148}, numeric::scale_type{-2}, valid, stream, device.resource};
      binop_forms(device, decimal64->view(), d64, comparisons, boolean, "DECIMAL64");
      ::cudf::fixed_point_scalar<numeric::decimal128> const d128{
          (__int128_t{148} << 70) + 3, numeric::scale_type{-3}, valid, stream,
          device.resource};
      binop_forms(device, decimal128->view(), d128, comparisons, boolean, "DECIMAL128");
      ::cudf::timestamp_scalar<::cudf::timestamp_us> const at{
          ::cudf::duration_us{86'400'000'000LL * 3 - 7}, valid, stream, device.resource};
      binop_forms(device, timestamps->view(), at, comparisons, boolean, "TIMESTAMP");
    }

    // A NULL TEXT operand (valid text is not broadcast on the device).
    ::cudf::string_scalar const word{"ab", true, stream, device.resource};
    auto const text = ::cudf::make_column_from_scalar(word, static_cast<::cudf::size_type>(rows),
                                                    stream, device.resource);
    ::cudf::string_scalar const null_text{"", false, stream, device.resource};
    binop_forms(device, text->view(), null_text, comparisons, boolean, "NULL TEXT");
  }
}

}

int main(int argc, char** argv) {
  std::string const only = argc == 2 ? argv[1] : "";
  if (argc > 2 || (argc == 2 && only != "fixed_width_copies" && only != "true_positions")) {
    std::fprintf(stderr, "Usage: %s [fixed_width_copies | true_positions]\n", argv[0]);
    return 2;
  }
  Device device;
  if (only == "fixed_width_copies") {
    fixed_width_copies(device);
    std::printf("stage device columns (fixed-width copies): %d checks PASS\n", g_checks);
    return 0;
  }
  if (only == "true_positions") {
    borrowed_true_positions(device);
    kept_sized_true_positions(device);
    std::printf("stage device columns (true positions): %d checks PASS\n", g_checks);
    return 0;
  }
  std::mt19937_64 random{20261003};
  constants(device);
  broadcasts(device);
  offsets_and_shifts(device, random);
  id_lower_bounds(device, random);
  distinct(device, random);
  label_orders(device, random);
  keyed_merge(device, random);
  maxima(device, random);
  masks(device, random);
  non_null_rows(device, random);
  int32_ranges(device, random);
  product_pairs(device);
  row_flag_maps(device, random);
  row_flag_repeats(device);
  boolean_masks(device, random);
  borrowed_true_positions(device);
  kept_sized_true_positions(device);
  boolean_code_maps(device, random);
  broadcast_binops(device);
  fixed_width_copies(device);
  nullable_text_copy(device);
  std::printf("stage device columns (host model): %d checks PASS\n", g_checks);
  return 0;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_executor_support.hpp"
#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "stage_plan/stage_exact_numeric.hpp"
#include "stage_plan/stage_numeric_keys.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "support/host_io.hpp"
#include "text_offsets.hpp"

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cub/version.cuh>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/null_mask.hpp>
#include <rmm/cuda_stream.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cuda/stream_ref>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <numeric>
#include <utility>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>
#include <unistd.h>

namespace {

using cugeo::geometry::cudf::test::download;

void build_text_order(StageProgramBuilder& b, bool top_k) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kVendor}));
  if (top_k) {
    // ORDER BY vendor COLLATE "C" (ASC NULLS LAST), id DESC LIMIT 20.
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    b.result(b.top_k(read,
                     {{b.field_in(read, trip::kVendor), false, false},
                      {b.field_in(read, trip::kId), true, true}},
                     20));
    return;
  }
  // ORDER BY vendor COLLATE "C" DESC NULLS FIRST, id.
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.sort(read, {{b.field_in(read, trip::kVendor), true, true},
                         {b.field_in(read, trip::kId), false, false}}));
}

enum class NumericOrder : std::uint8_t { kAsc, kDesc, kTopK };

// READ trip (vendor, big) [-> FILTER vendor IS NOT NULL] -> AGGREGATE
// AVG(big) by vendor -> SORT / TOP_K by the NUMERIC average, then vendor.
void build_numeric_order(StageProgramBuilder& b, NumericOrder order, bool filtered) {
  auto relation = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kVendor, trip::kBig}));
  if (filtered) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    relation = b.filter(relation, sb::not_(b, sb::is_null(b, b.field_in(relation, trip::kVendor))));
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const aggregate =
      b.aggregate(relation, {b.field_in(relation, trip::kVendor)},
                  {{AggKind::AVG, b.field_in(relation, trip::kBig), sb::numeric(true)}},
                  {{330, "vendor", sb::text(true)},
                   {331, "a", sb::numeric(true)}});
  auto const stage = order == NumericOrder::kTopK ? CUGEO_GEOMETRY_CUDF_IMPL_TOP_K : CUGEO_GEOMETRY_CUDF_IMPL_SORT;
  b.begin_stage(stage, order == NumericOrder::kTopK ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K : CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const vendor = b.field_in(aggregate, 330);
  auto const average = b.field_in(aggregate, 331);
  switch (order) {
    case NumericOrder::kAsc:
      b.result(b.sort(aggregate, {{average, false, false}, {vendor, false, false}}));
      return;
    case NumericOrder::kDesc:
      b.result(b.sort(aggregate, {{average, true, true}, {vendor, true, true}}));
      return;
    case NumericOrder::kTopK:
      b.result(b.top_k(aggregate, {{average, false, false}, {vendor, false, false}}, 2));
      return;
  }
}

void sort_keys(Executor& ex, Tables& t) {
  for (bool const streamed : {false, true}) {
    auto* chunks = streamed ? &t.chunks : nullptr;
    auto const suffix = std::string(streamed ? "_streamed" : "");
    compare_case("text_sort_desc_nulls_first" + suffix,
                 execute(ex, [](auto& b) { build_text_order(b, false); }, trip_only(t), chunks),
                 find_case("text_sort_desc_nulls_first"));
    compare_case("text_top_k_asc" + suffix,
                 execute(ex, [](auto& b) { build_text_order(b, true); }, trip_only(t), chunks),
                 find_case("text_top_k_asc"));
    // 'a' (exactly 1e18 + 1/8) and 'c' (exactly 1e18) print 1000000000000000000:
    // they tie and the vendor key decides, in both directions and under TOP_K.
    compare_case("numeric_sort_tie" + suffix,
                 execute(ex, [](auto& b) { build_numeric_order(b, NumericOrder::kAsc, true); },
                         trip_only(t), chunks),
                 find_case("numeric_sort_tie"));
    compare_case("numeric_sort_tie_desc" + suffix,
                 execute(ex, [](auto& b) { build_numeric_order(b, NumericOrder::kDesc, true); },
                         trip_only(t), chunks),
                 find_case("numeric_sort_tie_desc"));
    compare_case("numeric_top_k_tie" + suffix,
                 execute(ex, [](auto& b) { build_numeric_order(b, NumericOrder::kTopK, true); },
                         trip_only(t), chunks),
                 find_case("numeric_top_k_tie"));
    // With the NULL vendor (1/8 at scale 20) beside 1e18: each row keys on
    // its own value, so the rows order as PostgreSQL's (5 rows) whichever
    // rows share a batch.
    compare_case("numeric_sort_wide" + suffix,
                 execute(ex, [](auto& b) { build_numeric_order(b, NumericOrder::kAsc, false); },
                         trip_only(t), chunks),
                 find_case("numeric_sort_wide"));
  }
}

// ORDER BY tip, fare the other way, id LIMIT k, resident and streamed (trip
// chunks of 17, 0, 13 and 18 rows). The limits cut tip ties whose rows lie in
// one chunk and in several, NULL groups first and last, and reach and pass the
// input. A limit without its own stored answer takes the first k rows of the
// stored LIMIT 60 answer, which holds every row in a total order (id is
// unique), so LIMIT k keeps exactly those rows. A streamed limit below the
// largest chunk (18 rows) selects that chunk's candidates (top_k_selections,
// a path guard) where CCCL 3.4+ provides the selector.
void top_k_rank(Executor& ex, Tables& t) {
  namespace runtime = cugeo::geometry::cudf::detail::stage;
  for (bool const descending : {false, true}) {
    for (bool const first : {false, true}) {
      auto const prefix =
          "top_k_rank_" + std::to_string(descending) + "_" + std::to_string(first) + "_";
      auto const& total = find_case(prefix + "60");
      for (std::uint64_t const limit :
           {0, 1, 2, 3, 5, 6, 7, 11, 12, 15, 16, 20, 29, 46, 47, 48, 60}) {
        auto const name = prefix + std::to_string(limit);
        auto const stored = limit == 0 || limit == 1 || limit == 7 || limit == 48 || limit == 60;
        auto expected = stored ? find_case(name) : total;
        if (!stored) expected.rows = limit;
        for (bool const streamed : {false, true}) {
          runtime::StageRuntimeTestHooks hooks;
          runtime::set_stage_runtime_test_hooks(&hooks);
          auto const run = execute(ex, [&](auto& b) {
            auto const read = b.read(sb::kTrip, sb::kTripRows,
                sb::trip_fields({trip::kId, trip::kTip, trip::kFare, trip::kVendor}));
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
            b.result(b.top_k(read, {{b.field_in(read, trip::kTip), descending, first},
                                    {b.field_in(read, trip::kFare), !descending, !first},
                                    {b.field_in(read, trip::kId), false, false}}, limit));
          }, trip_only(t), streamed ? &t.chunks : nullptr);
          runtime::set_stage_runtime_test_hooks(nullptr);
          auto const label = name + (streamed ? "_streamed" : "");
          compare_case(label, run, expected);
          if (CUB_VERSION >= 300400 && streamed && limit != 0 && limit < 18) {
            CHECK(hooks.top_k_selections != 0, "[%s] no boundary selection", label.c_str());
          }
        }
      }
    }
  }
}

// READ trip (id, pickup) -> SORT, or TOP_K 20, by ST_GeomFromWKB(pickup)
// then id -> PROJECT id.
void build_geometry_order(StageProgramBuilder& b, bool top_k) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  if (top_k) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  } else {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  }
  auto const pickup = sb::geom_from_wkb(b, b.field_in(read, trip::kPickupWkb), sb::kPointFamily);
  std::vector<sb::KeySpec> keys{{pickup, false, false}, {b.field_in(read, trip::kId), false, false}};
  auto const ordered = top_k ? b.top_k(read, keys, 20) : b.sort(read, keys);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(ordered, {b.field_in(ordered, trip::kId)}, {{340, "id", sb::int64(false)}}));
}

void geometry_key_bounds(Executor& ex, Tables& t) {
  namespace runtime = cugeo::geometry::cudf::detail::stage;
  for (bool const streamed : {false, true}) {
    for (bool const top_k : {false, true}) {
      auto const label =
          std::string(top_k ? "geometry_top_k" : "geometry_sort") + (streamed ? "_streamed" : "");
      auto const run = [&](runtime::StageRuntimeTestHooks* hooks) {
        runtime::set_stage_runtime_test_hooks(hooks);
        auto out = execute(ex, [top_k](auto& b) { build_geometry_order(b, top_k); }, trip_only(t),
                           streamed ? &t.chunks : nullptr);
        runtime::set_stage_runtime_test_hooks(nullptr);
        return out;
      };
      auto const narrow = run(nullptr);
      compare_case(label, narrow, find_case(top_k ? "geometry_top_k" : "geometry_sort"));
      runtime::StageRuntimeTestHooks wide;
      wide.order_key_int32_payload = 1;
      same_result(label + " Int64 offsets", run(&wide), narrow);
      CHECK(wide.order_key_int64_columns > 0, "[%s] no key column kept Int64 offsets",
            label.c_str());
      runtime::StageRuntimeTestHooks bounded;
      bounded.order_key_int32_payload = 1;
      bounded.order_key_length_bound = 33;
      auto const refused = run(&bounded);
      ++g_checks;
      CHECK(refused.status == CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED &&
                refused.message.find("34 bytes exceeds the 33-byte bound") != std::string::npos,
            "[%s] per-key bound: status %d %s", label.c_str(), refused.status,
            refused.message.c_str());
      ++g_checks;
      CHECK(bounded.order_key_int64_columns == 0,
            "[%s] a refused key copy counted %llu kept Int64 columns", label.c_str(),
            static_cast<unsigned long long>(bounded.order_key_int64_columns));
      bounded.order_key_length_bound = 34;
      same_result(label + " at the per-key bound", run(&bounded), narrow);
    }
  }
}

// numeric_order_keys directly: mixed row scales, signs, NULLs, sliced
// views, values past 38 digits, the 154-digit bound and malformed text.
std::unique_ptr<::cudf::column> host_strings(
    std::vector<char const*> const& rows,
    ::cuda::stream_ref stream = ::cudf::get_default_stream()) {
  auto const mr = ::cudf::get_current_device_resource_ref();
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  // Host staging as large as the padded device mask (both copies use its size).
  std::vector<::cudf::bitmask_type> mask(
      ::cudf::bitmask_allocation_size_bytes(static_cast<::cudf::size_type>(rows.size())) /
              sizeof(::cudf::bitmask_type) +
          1,
      0);
  ::cudf::size_type nulls{};
  for (std::size_t i = 0; i < rows.size(); ++i) {
    if (rows[i] == nullptr) {
      ++nulls;
    } else {
      chars += rows[i];
      mask[i / 32] |= ::cudf::bitmask_type{1} << (i % 32);
    }
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  auto const count = static_cast<::cudf::size_type>(rows.size());
  auto offset_column = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::INT32}, count + 1, ::cudf::mask_state::UNALLOCATED, stream, mr);
  rmm::device_buffer char_buffer{chars.size(), stream, mr};
  rmm::device_buffer null_mask{::cudf::bitmask_allocation_size_bytes(count), stream, mr};
  CHECK(cudaMemcpyAsync(offset_column->mutable_view().head<void>(), offsets.data(),
                        offsets.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                        stream.get()) == cudaSuccess &&
            (chars.empty() ||
             cudaMemcpyAsync(char_buffer.data(), chars.data(), chars.size(),
                             cudaMemcpyHostToDevice, stream.get()) == cudaSuccess) &&
            cudaMemcpyAsync(null_mask.data(), mask.data(), null_mask.size(),
                            cudaMemcpyHostToDevice, stream.get()) == cudaSuccess &&
            cudaStreamSynchronize(stream.get()) == cudaSuccess,
        "upload strings");
  return ::cudf::make_strings_column(count, std::move(offset_column), std::move(char_buffer),
                                   nulls, std::move(null_mask));
}

void repeated_row_order() {
  rmm::cuda_stream action_stream{rmm::cuda_stream::flags::non_blocking};
  ::cuda::stream_ref const stream = action_stream;
  auto const mr = ::cudf::get_current_device_resource_ref();
  std::vector<char const*> const text{
      "collinear", "dup", "", "mixed", "nulls", "dup", "tri", nullptr,
      "dup2", "square", nullptr, "dup"};
  std::vector<std::int64_t> const payload{7, 2, 0, 3, 4, 1, 6, 8, 2, 9, 1, 2};
  auto strings = host_strings(text, stream);
  auto numbers = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, text.size(),
                                            ::cudf::mask_state::UNALLOCATED, stream, mr);
  CHECK(cudaMemcpyAsync(numbers->mutable_view().data<std::int64_t>(), payload.data(),
                          payload.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                          stream.get()) == cudaSuccess &&
            cudaStreamSynchronize(stream.get()) == cudaSuccess,
        "[repeated_row_order] payload upload");
  auto const keys = ::cudf::table_view{{strings->view(), numbers->view()}};
  for (bool descending : {false, true}) {
    for (bool nulls_first : {false, true}) {
      for (bool secondary_descending : {false, true}) {
        std::vector<::cudf::size_type> expected(text.size());
        std::iota(expected.begin(), expected.end(), 0);
        std::sort(expected.begin(), expected.end(), [&](auto left, auto right) {
          auto const* a = text[left];
          auto const* b = text[right];
          if ((a == nullptr) != (b == nullptr)) return (a == nullptr) == nulls_first;
          if (a != nullptr && b != nullptr) {
            auto const comparison = std::strcmp(a, b);
            if (comparison != 0) return descending ? comparison > 0 : comparison < 0;
          }
          return secondary_descending ? payload[left] > payload[right]
                                      : payload[left] < payload[right];
        });
        std::vector<::cudf::order> const directions{
            descending ? ::cudf::order::DESCENDING : ::cudf::order::ASCENDING,
            secondary_descending ? ::cudf::order::DESCENDING : ::cudf::order::ASCENDING};
        auto const precedence = nulls_first != descending ? ::cudf::null_order::BEFORE
                                                         : ::cudf::null_order::AFTER;
        std::vector<::cudf::null_order> const nulls{precedence, ::cudf::null_order::AFTER};
        for (int iteration = 0; iteration < 16; ++iteration) {
          auto order = cugeo::geometry::cudf::detail::cudf_compat::sorted_order(
              keys, directions, nulls, stream, mr, mr);
          std::vector<::cudf::size_type> positions(text.size());
          CHECK(cudaMemcpyAsync(positions.data(), order->view().data<::cudf::size_type>(),
                                  positions.size() * sizeof(::cudf::size_type),
                                  cudaMemcpyDeviceToHost, stream.get()) == cudaSuccess &&
                    cudaStreamSynchronize(stream.get()) == cudaSuccess,
                "[repeated_row_order] map completion");
          for (std::size_t row = 0; row < positions.size(); ++row) {
            auto const actual = positions[row];
            CHECK(actual >= 0 && static_cast<std::size_t>(actual) < text.size(),
                  "[repeated_row_order] row domain at row %zu", row);
            auto const wanted = expected[row];
            CHECK((text[actual] == nullptr) == (text[wanted] == nullptr) &&
                      (text[actual] == nullptr || std::strcmp(text[actual], text[wanted]) == 0) &&
                      payload[actual] == payload[wanted],
                  "[repeated_row_order] iteration %d row %zu DESC %d NULLS FIRST %d secondary DESC %d",
                  iteration, row, descending, nulls_first, secondary_descending);
          }
          std::sort(positions.begin(), positions.end());
          for (std::size_t row = 0; row < positions.size(); ++row) {
            CHECK(positions[row] == static_cast<::cudf::size_type>(row),
                  "[repeated_row_order] preserves every input row");
          }
        }
      }
    }
  }
}

// (sign and exponent, leading 38 digits, tail text); the tail is empty
// when the call produced two columns.
using Key = std::tuple<std::int32_t, __int128_t, std::string>;

struct Keys final {
  cugeo_geometry_cudf_status status{CUGEO_GEOMETRY_CUDF_SUCCESS};
  std::size_t columns{0};
  std::vector<std::optional<Key>> values;
};

// The rows of a STRING column (offsets INT32 or INT64, no offset into its
// parent).
std::vector<std::string> download_text(::cudf::column_view column) {
  std::vector<std::string> out(static_cast<std::size_t>(column.size()));
  if (column.size() == 0) return out;
  ::cudf::strings_column_view const strings{column};
  auto const width = strings.offsets().type().id();
  CHECK((width == ::cudf::type_id::INT32 || width == ::cudf::type_id::INT64) && column.offset() == 0,
        "text offsets");
  std::vector<std::int64_t> offsets(static_cast<std::size_t>(column.size()) + 1);
  auto const offsets_view = strings.offsets();
  if (width == ::cudf::type_id::INT64) {
    offsets = download<std::int64_t>(offsets_view.data<std::int64_t>(), offsets_view.size());
  } else {
    auto const narrow =
        download<std::int32_t>(offsets_view.data<std::int32_t>(), offsets_view.size());
    std::copy(narrow.begin(), narrow.end(), offsets.begin());
  }
  std::string chars(static_cast<std::size_t>(offsets.back()), '\0');
  if (!chars.empty()) {
    CHECK(cudaMemcpy(chars.data(), strings.chars_begin(::cudf::get_default_stream()), chars.size(),
                     cudaMemcpyDeviceToHost) == cudaSuccess,
          "download text chars");
  }
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = chars.substr(static_cast<std::size_t>(offsets[i]),
                          static_cast<std::size_t>(offsets[i + 1] - offsets[i]));
  }
  return out;
}

std::vector<::cudf::bitmask_type> download_mask(::cudf::column_view column, ::cudf::size_type rows) {
  std::vector<::cudf::bitmask_type> mask(
      ::cudf::bitmask_allocation_size_bytes(rows) / sizeof(::cudf::bitmask_type) + 1, ~0u);
  if (column.nullable()) {
    CHECK(cudaMemcpy(mask.data(), column.null_mask(), ::cudf::bitmask_allocation_size_bytes(rows),
                     cudaMemcpyDeviceToHost) == cudaSuccess,
          "download key mask");
  }
  return mask;
}

Keys numeric_keys(::cudf::column_view text) {
  ::cuda::stream_ref const stream{::cudf::get_default_stream()};
  Keys out;
  try {
    auto const keys = cugeo::geometry::cudf::detail::stage::numeric_order_keys(
        text, stream, ::cudf::get_current_device_resource_ref());
    out.columns = keys.size();
    CHECK((keys.size() == 2 || keys.size() == 3) && keys[0]->size() == text.size() &&
              keys[1]->size() == text.size() &&
              keys[0]->type() == ::cudf::data_type(::cudf::type_id::INT32) &&
              keys[1]->type() == ::cudf::data_type(::cudf::type_id::DECIMAL128, 0) &&
              (keys.size() == 2 || (keys[2]->size() == text.size() &&
                                    keys[2]->type() == ::cudf::data_type(::cudf::type_id::STRING))),
          "key columns");
    auto const high = download<std::int32_t>(keys[0]->view().data<std::int32_t>(), keys[0]->size());
    auto const low = download<__int128_t>(keys[1]->view().data<__int128_t>(), keys[1]->size());
    auto const tail = keys.size() == 3 ? download_text(keys[2]->view())
                                       : std::vector<std::string>(high.size());
    // NULL rows are NULL in every column.
    auto const mask = download_mask(keys[0]->view(), text.size());
    for (auto const& key : keys) {
      CHECK(key->null_count() == keys[0]->null_count() &&
                download_mask(key->view(), text.size()) == mask,
            "key masks");
    }
    for (std::size_t i = 0; i < high.size(); ++i) {
      if ((mask[i / 32] >> (i % 32)) & 1u) {
        out.values.emplace_back(Key{high[i], low[i], tail[i]});
      } else {
        out.values.emplace_back(std::nullopt);
      }
    }
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    out.status = error.status();
  }
  return out;
}

// Each group's rows are equal values (at other scales); groups ascend. Every
// pair of rows orders as its values, in the full column and in slices; the
// call's key has `columns` columns.
void expect_ascending(std::string const& name,
                      std::vector<std::vector<std::string>> const& ascending,
                      std::size_t columns) {
  std::vector<std::string> storage;
  std::vector<std::size_t> group;
  for (std::size_t g = 0; g < ascending.size(); ++g) {
    for (auto const& row : ascending[g]) {
      storage.push_back(row);
      group.push_back(g);
    }
  }
  std::vector<char const*> rows;
  for (auto const& row : storage) rows.push_back(row.c_str());
  auto const column = host_strings(rows);
  auto const n = static_cast<::cudf::size_type>(rows.size());
  for (::cudf::size_type begin : {0, 3, 7}) {
    auto const keys = numeric_keys(::cudf::slice(column->view(), {begin, n}).front());
    ++g_checks;
    bool ordered = keys.status == CUGEO_GEOMETRY_CUDF_SUCCESS && keys.columns == columns &&
                   keys.values.size() == static_cast<std::size_t>(n - begin);
    for (std::size_t i = 0; ordered && i < keys.values.size(); ++i) {
      for (std::size_t j = 0; ordered && j < keys.values.size(); ++j) {
        auto const a = group[begin + i];
        auto const b = group[begin + j];
        ordered = keys.values[i].has_value() && keys.values[j].has_value() &&
                  ((a < b) == (*keys.values[i] < *keys.values[j])) &&
                  ((a == b) == (*keys.values[i] == *keys.values[j]));
        if (!ordered) {
          std::fprintf(stderr, "misordered: %s vs %s\n", rows[begin + i], rows[begin + j]);
        }
      }
    }
    CHECK(ordered, "[numeric_order_key_unit] %s from row %d (status %d, %zu columns)",
          name.c_str(), begin, keys.status, keys.columns);
  }
}

void numeric_order_key_unit() {
  std::vector<std::vector<std::string>> const ascending{
      {"-99999999999999999999999999999999999999"},
      {"-10.125"},
      {"-1.5", "-1.50", "-1.500000000000000000000000000000000000"},
      {"-0.25"},
      {"-0.00000000000000000000000000000000000000000000000001"},
      {"0", "-0", "0.000", "-0.0"},
      {"0.00000000000000000000000000000000000000000000000001"},
      {"0.1", "0.10"},
      {"0.99999999999999999999999999999999999999"},
      {"1", "1.0"},
      {"2"},
      {"10.125"},
      {"1000000000000000000"},
      {"1000000000000000000.125"},
      {"99999999999999999999999999999999999999"}};
  expect_ascending("narrow", ascending, 2);

  // Past 38 digits: values equal in their leading 38 digits order by the
  // tail, positive and negative, beside narrow rows.
  std::string const e38 = "1" + std::string(38, '0');  // 10^38
  std::string const nines = std::string(154, '9');
  std::vector<std::vector<std::string>> wide{
      {"-" + nines},
      {"-" + e38 + "1"},
      {"-" + e38.substr(0, 38) + "1"},  // -(10^38 + 1)
      {"-" + e38 + ".5", "-" + e38 + ".50"},
      {"-" + e38, "-" + e38 + ".000"},
      {"-" + std::string(38, '9') + ".00000000000000000000000000000000000000000000000001"}};
  for (auto const& group : ascending) wide.push_back(group);
  // Insert a 41-digit value between 0.1 and 0.99..9 (both narrow).
  wide.insert(wide.begin() + 6 + 8, {"0.10000000000000000000000000000000000000001"});
  for (std::vector<std::string> group :
       {std::vector<std::string>{std::string(38, '9') + ".5"},
        {e38, e38 + ".00"},
        {e38 + ".000000000000000000000000000000000000000000000000000000001"},
        {e38 + ".5"},
        {e38.substr(0, 38) + "1"},
        {e38 + "0"},
        {nines}}) {
    wide.push_back(group);
  }
  expect_ascending("wide", wide, 3);

  // NULL rows are NULL in every column.
  auto const nulls = numeric_keys(host_strings({"1.5", nullptr, "-2"})->view());
  auto const wide_nulls = numeric_keys(host_strings({nullptr, e38.c_str(), "-2"})->view());
  ++g_checks;
  CHECK(nulls.status == CUGEO_GEOMETRY_CUDF_SUCCESS && nulls.values.size() == 3 &&
            nulls.values[0].has_value() && !nulls.values[1].has_value() &&
            *nulls.values[2] < *nulls.values[0] && wide_nulls.status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
            wide_nulls.columns == 3 && !wide_nulls.values[0].has_value() &&
            *wide_nulls.values[2] < *wide_nulls.values[1],
        "[numeric_order_key_unit] NULL rows");
  // 155 digits do not fit the 154-digit tier; PostgreSQL orders them.
  for (auto const& too_wide : {std::string(155, '9'), "1." + std::string(154, '0')}) {
    auto const keys = numeric_keys(host_strings({"1", too_wide.c_str()})->view());
    ++g_checks;
    CHECK(keys.status == CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, "[numeric_order_key_unit] %s: status %d",
          too_wide.c_str(), keys.status);
  }
  for (auto const* bad : {"1e5", "", "-", "1.", ".5", "1.2.3", "NaN"}) {
    auto const malformed = numeric_keys(host_strings({"1", bad})->view());
    auto const wide_malformed = numeric_keys(host_strings({e38.c_str(), bad})->view());
    ++g_checks;
    CHECK(malformed.status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE &&
              wide_malformed.status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
          "[numeric_order_key_unit] '%s': status %d, %d", bad, malformed.status,
          wide_malformed.status);
  }
  auto const empty = numeric_keys(host_strings({})->view());
  auto const all_null = numeric_keys(host_strings({nullptr, nullptr})->view());
  ++g_checks;
  CHECK(empty.status == CUGEO_GEOMETRY_CUDF_SUCCESS && empty.values.empty() &&
            all_null.status == CUGEO_GEOMETRY_CUDF_SUCCESS && all_null.values.size() == 2 &&
            !all_null.values[0].has_value() && !all_null.values[1].has_value(),
        "[numeric_order_key_unit] empty and all-NULL");
}

std::vector<bool> row_validity(::cudf::column_view column) {
  auto const mask = download_mask(column, column.size());
  std::vector<bool> valid(static_cast<std::size_t>(column.size()));
  for (std::size_t i = 0; i < valid.size(); ++i) valid[i] = (mask[i / 32] >> (i % 32)) & 1u;
  return valid;
}

// LIBCUDF_LARGE_STRINGS_THRESHOLD at `bytes` while it lives, then as before.
class LargeStringsThreshold final {
 public:
  explicit LargeStringsThreshold(std::int64_t bytes) {
    if (auto const* value = std::getenv(kName)) saved_ = value;
    CHECK(::setenv(kName, std::to_string(bytes).c_str(), 1) == 0 &&
              ::cudf::strings::get_offset64_threshold() == bytes,
          "large-strings threshold %lld", static_cast<long long>(bytes));
  }
  ~LargeStringsThreshold() {
    CHECK((saved_ ? ::setenv(kName, saved_->c_str(), 1) : ::unsetenv(kName)) == 0,
          "restore large-strings threshold");
  }
  LargeStringsThreshold(LargeStringsThreshold const&) = delete;
  LargeStringsThreshold& operator=(LargeStringsThreshold const&) = delete;

 private:
  static constexpr char const* kName = "LIBCUDF_LARGE_STRINGS_THRESHOLD";
  std::optional<std::string> saved_;
};

std::unique_ptr<::cudf::column> decimal64(std::vector<std::int64_t> const& coefficients,
                                        std::int32_t scale) {
  auto column = ::cudf::make_fixed_point_column(
      ::cudf::data_type{::cudf::type_id::DECIMAL64, scale},
      static_cast<::cudf::size_type>(coefficients.size()), ::cudf::mask_state::UNALLOCATED,
      ::cudf::get_default_stream(), ::cudf::get_current_device_resource_ref());
  CHECK(cudaMemcpy(column->mutable_view().data<std::int64_t>(), coefficients.data(),
                   coefficients.size() * sizeof(std::int64_t),
                   cudaMemcpyHostToDevice) == cudaSuccess,
        "upload Decimal");
  return column;
}

// A STRING column `make` builds from Int64 offsets has Int32 offsets with its
// bytes below libcudf's large-strings threshold and Int64 offsets at and
// above it, with the same rows and NULLs. Returns its rows.
std::vector<std::string> expect_offsets_widths(
    std::string const& name, std::function<std::unique_ptr<::cudf::column>()> const& make) {
  auto const stream = ::cudf::get_default_stream();
  std::unique_ptr<::cudf::column> narrow;
  {
    LargeStringsThreshold const unlowered{std::numeric_limits<std::int32_t>::max()};
    narrow = make();
  }
  auto const bytes = ::cudf::strings_column_view{narrow->view()}.chars_size(stream);
  auto const rows = download_text(narrow->view());
  auto const validity = row_validity(narrow->view());
  ++g_checks;
  CHECK(bytes > 1 && ::cudf::strings_column_view{narrow->view()}.offsets().type().id() ==
                         ::cudf::type_id::INT32,
        "[numeric_text_offsets] %s: %lld bytes", name.c_str(), static_cast<long long>(bytes));
  for (auto const threshold : {bytes + 1, bytes, bytes - 1}) {
    LargeStringsThreshold const lowered{threshold};
    auto const column = make();
    auto const width = ::cudf::strings_column_view{column->view()}.offsets().type().id();
    ++g_checks;
    CHECK(width == (threshold > bytes ? ::cudf::type_id::INT32 : ::cudf::type_id::INT64) &&
              column->null_count() == narrow->null_count() &&
              row_validity(column->view()) == validity &&
              download_text(column->view()) == rows,
          "[numeric_text_offsets] %s: %lld bytes at threshold %lld: offsets type %d",
          name.c_str(), static_cast<long long>(bytes), static_cast<long long>(threshold),
          static_cast<int>(width));
  }
  return rows;
}

// The stage's NUMERIC text columns built from Int64 offsets (the third
// order and equality key column, NUMERIC arithmetic text) below, at and above
// libcudf's large-strings threshold, and float8 of text whose strtod rows
// have Int64 offsets.
void numeric_text_offsets() {
  namespace stage = cugeo::geometry::cudf::detail::stage;
  auto const stream = ::cudf::get_default_stream();
  auto const mr = ::cudf::get_current_device_resource_ref();
  std::string const e38 = "1" + std::string(38, '0');
  std::vector<std::string> const wide{e38 + ".5", "-" + e38 + "1", "2.25",
                                      e38 + ".000000000000000000000000000000000000000001"};
  auto const text = host_strings({wide[0].c_str(), nullptr, wide[1].c_str(), wide[2].c_str(),
                                  wide[3].c_str()});
  expect_offsets_widths("order key tails", [&] {
    return std::move(stage::numeric_order_keys(text->view(), stream, mr).at(2));
  });
  expect_offsets_widths("equality key tails", [&] {
    return std::move(stage::numeric_equality_keys(text->view(), stream, mr).at(2));
  });
  // numeric(15,5) / numeric(15,5): PostgreSQL's numeric_div text.
  auto const p = decimal64({999999999999999, -750000, 100000, 0, 250000, -1, 12345678}, -5);
  auto const q = decimal64({1, 200000, 300000, -3, 40000, 999999999999999, -12345678}, -5);
  auto const quotients = expect_offsets_widths("numeric text", [&] {
    return stage::numeric_arithmetic(stage::NumericOp::kDivide, p->view(), q->view(),
                                     ::cudf::data_type{::cudf::type_id::STRING}, 0, nullptr,
                                     stream, mr);
  });
  ++g_checks;
  CHECK(quotients == std::vector<std::string>({"999999999999999.00000", "-3.7500000000000000",
                                               "0.33333333333333333333", "0.000000000000",
                                               "6.2500000000000000",
                                               "-0.00000000000000100000000000000100",
                                               "-1.00000000000000000000"}),
        "[numeric_text_offsets] numeric text rows");
  // float8 of NUMERIC text: row 0's scale passes 38 (strtod on the host).
  // PostgreSQL's numeric_float8 values.
  std::string const beyond = "-0.00000000000000000000000010000000000000020000";
  std::vector<double> const expected{-1.000000000000002e-25, 0.1111111111111111, 15.625, 0.0};
  auto const values = host_strings({beyond.c_str(), "0.11111111111111111111",
                                    "15.6250000000000000", nullptr});
  auto const strtod_bytes = static_cast<std::int64_t>(beyond.size());
  for (auto const input_width : {::cudf::type_id::INT32, ::cudf::type_id::INT64}) {
    auto const input = cugeo::geometry::cudf::detail::with_text_offsets_width(
        std::make_unique<::cudf::column>(values->view(), stream, mr), input_width, stream, mr);
    for (auto const threshold : {strtod_bytes + 1, strtod_bytes, strtod_bytes - 1}) {
      LargeStringsThreshold const lowered{threshold};
      auto const floats = stage::exact_float64(input->view(), stream, mr);
      auto const got = download<double>(floats->view().data<double>(), floats->size());
      ++g_checks;
      CHECK(floats->null_count() == 1 && got.size() == expected.size() &&
                std::memcmp(got.data(), expected.data(), 3 * sizeof(double)) == 0,
            "[numeric_text_offsets] float8 over Int%d input text at threshold %lld: %.17g %.17g "
            "%.17g",
            input_width == ::cudf::type_id::INT64 ? 64 : 32, static_cast<long long>(threshold),
            got.at(0), got.at(1), got.at(2));
    }
  }
}
}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables = import_tables(context);
  {
    Executor executor{context};
    sections("sort_keys", [&] {
      repeated_row_order();
      sort_keys(executor, tables);
      top_k_rank(executor, tables);
      geometry_key_bounds(executor, tables);
    });
  }
  sections("numeric_order_key_unit", [&] { numeric_order_key_unit(); });
  sections("numeric_text_offsets", [&] { numeric_text_offsets(); });
  sections.finish();
  release_tables(tables);
  std::cout << "Sort keys: " << g_checks << " checks: PASS\n";
  return 0;
}

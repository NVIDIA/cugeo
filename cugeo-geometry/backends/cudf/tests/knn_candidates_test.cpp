// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// KnnCandidates (src/stage_plan/stage_knn_candidates.hpp) against a
// brute-force model over the input records: after every merge, each query's
// first k records of the tiles so far in KNN_JOIN's pair order
// (contracts/knn-join.md), payload included. Tiles are target partitions,
// empty ones included, and shuffled records in tiles of one row up; k runs
// from 0 past the target count; identity bits above 31 decide some ties.
// Each tile is overwritten and freed after its merge; the explicit resource
// sees every allocation on the merger's stream and returns to its baseline.
// A merge failed at any explicit allocation leaves the retained candidates.
// Argument `default-stream` runs everything on libcudf's default stream, for
// initcheck: there libcudf uploads its descriptors with cudaMemcpyAsync,
// whose writes initcheck records (tests/libcudf_defect_reproducers.cpp).
// Argument `sampled`, for the merge-tier sanitizer runs, runs each split at
// two of the k values with one rank order, alternating across the splits,
// so that the splits together meet every k and both orders; the refusals
// and rollbacks run in full.

#include "api_boundary.hpp"
#include "stage_plan/stage_knn_candidates.hpp"
#include "support/expect_status.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/aligned.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <new>
#include <random>
#include <string_view>
#include <string>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::stage::KnnCandidates;

constexpr std::uint64_t kHigh = std::uint64_t{1} << 32;
std::uint64_t checks = 0;

void expect(bool condition, char const* what, int line) {
  ++checks;
  if (!condition) {
    std::fprintf(stderr, "knn_candidates_test:%d: %s\n", line, what);
    std::exit(1);
  }
}
#define EXPECT(condition, what) expect((condition), (what), __LINE__)

void cuda(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "knn_candidates_test: %s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

struct Record final {
  std::int32_t query{};
  std::optional<double> distance;
  std::optional<std::uint64_t> geometry;
  std::uint64_t frame{};
  std::optional<std::string> label;

  bool operator==(Record const& other) const {
    auto const bits = [](std::optional<double> v) {
      return v ? std::optional{std::bit_cast<std::uint64_t>(*v)} : std::nullopt;
    };
    return query == other.query && bits(distance) == bits(other.distance) &&
           geometry == other.geometry && frame == other.frame && label == other.label;
  }
};

// The model: KNN_JOIN's pair order within a query.
bool ranks_before(Record const& a, Record const& b) {
  auto const group = [](Record const& r) { return r.distance ? 0 : r.geometry ? 2 : 1; };
  if (group(a) != group(b)) return group(a) < group(b);
  if (group(a) == 0 && *a.distance != *b.distance) return *a.distance < *b.distance;
  if (group(a) == 0 && *a.geometry != *b.geometry) return *a.geometry < *b.geometry;
  return a.frame < b.frame;
}

std::vector<Record> nearest(std::vector<Record> const& records, std::uint64_t k,
                            bool rank_absent_last) {
  std::map<std::int32_t, std::vector<Record>> by_query;
  for (auto const& record : records) {
    if (rank_absent_last || record.distance) by_query[record.query].push_back(record);
  }
  std::vector<Record> result;
  for (auto& [query, candidates] : by_query) {
    std::sort(candidates.begin(), candidates.end(), ranks_before);
    candidates.resize(std::min<std::uint64_t>(k, candidates.size()));
    result.insert(result.end(), candidates.begin(), candidates.end());
  }
  return result;
}

// Each query's record of each target. The first eight targets pin ties that
// bits above 31 decide: geometries 2^32 + 1 and 2 at equal distance, geometry
// 5 at frames 2^33 + 1 and 9, absent targets at frames 2^32 + 11 and 12, and
// query 0's NULL distances to geometries 8 and 9 at frames 2^34 and 13 (by
// frame, not geometry). Query 5 is NULL or EMPTY: every distance is NULL.
std::vector<Record> records(std::size_t targets, std::mt19937_64& random) {
  std::vector<std::pair<std::uint64_t, std::optional<std::uint64_t>>> all{
      {7, kHigh + 1},       {kHigh + 2, 2},     {(kHigh << 1) + 1, 5}, {9, 5},
      {kHigh + 11, std::nullopt}, {12, std::nullopt}, {kHigh << 2, 8},  {13, 9}};
  std::uint64_t const geometries[] = {2, 3, 4, 5, 8, kHigh + 1, (std::uint64_t{1} << 40) + 7};
  while (all.size() < targets) {
    auto const pick = random() % 8;
    all.emplace_back((random() & ((std::uint64_t{1} << 48) - 1)) | 64,
                     pick == 7 ? std::nullopt : std::optional{geometries[pick]});
  }
  double const pool[] = {0.0, -0.0, 4.9e-324, 1.0, 1.0, 2.5, 2.5, 7.0};
  std::vector<Record> result;
  for (std::int32_t const query : {0, 2, 3, 5, 8}) {
    std::map<std::uint64_t, std::optional<double>> distance;
    for (auto const geometry : geometries) {
      auto const pick = random() % 9;
      distance[geometry] = pick == 8 ? std::nullopt : std::optional{pool[pick]};
    }
    distance[kHigh + 1] = distance[2];
    if (query == 0) distance[8] = distance[9] = std::nullopt;
    for (std::size_t index = 0; index < all.size(); ++index) {
      auto const [frame, geometry] = all[index];
      auto const id = std::int64_t{query} * 1000 + static_cast<std::int64_t>(index);
      Record record{query, std::nullopt, geometry, frame, std::nullopt};
      if (geometry && query != 5) record.distance = distance[*geometry];
      if (id % 5 != 1) record.label = "q" + std::to_string(query) + "t" + std::to_string(index);
      result.push_back(std::move(record));
    }
  }
  return result;
}

// The merger's stream and explicit resource, which counts live bytes and
// any allocation or release on another stream, and refuses its `fail_at`-th
// allocation (none at 0); tiles come from `upstream`.
struct Device final {
  explicit Device(bool default_stream)
      : selected(default_stream ? ::cuda::stream_ref{::cudf::get_default_stream()}.get()
                                : owned.value()) {}
  rmm::cuda_stream owned{rmm::cuda_stream::flags::non_blocking};
  cudaStream_t selected;
  rmm::mr::cuda_memory_resource upstream;
  std::int64_t live{};
  std::uint64_t foreign{};
  std::uint64_t fail_at{};
  rmm::mr::callback_memory_resource resource{
      [](std::size_t bytes, ::cuda::stream_ref on, void* self) {
        auto& armed = static_cast<Device*>(self)->fail_at;
        if (armed != 0 && --armed == 0) throw rmm::out_of_memory("injected allocation failure");
        auto& device = static_cast<Device*>(self)->note(on, static_cast<std::int64_t>(bytes));
        return rmm::device_async_resource_ref{device.upstream}.allocate(
            on, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
      },
      [](void* pointer, std::size_t bytes, ::cuda::stream_ref on, void* self) {
        auto& device = static_cast<Device*>(self)->note(on, -static_cast<std::int64_t>(bytes));
        rmm::device_async_resource_ref{device.upstream}.deallocate(
            on, pointer, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
      },
      this, this};
  Device& note(::cuda::stream_ref on, std::int64_t bytes) {
    foreign += on.get() != selected ? 1 : 0;
    live += bytes;
    return *this;
  }
  ::cuda::stream_ref ref() const { return selected; }
  cudaStream_t raw() const { return selected; }
};

rmm::device_buffer upload(Device& device, void const* data, std::size_t bytes) {
  rmm::device_buffer buffer{bytes, device.ref(), device.upstream};
  if (bytes != 0) {
    cuda(cudaMemcpyAsync(buffer.data(), data, bytes, cudaMemcpyHostToDevice, device.raw()));
  }
  return buffer;
}

// The validity mask of `values`, padding included, and its NULL count;
// none without NULLs.
template <class T>
std::pair<rmm::device_buffer, ::cudf::size_type> mask(Device& device,
                                                    std::vector<std::optional<T>> const& values) {
  auto const size = static_cast<::cudf::size_type>(values.size());
  std::vector<::cudf::bitmask_type> words(::cudf::bitmask_allocation_size_bytes(size) /
                                        sizeof(::cudf::bitmask_type));
  ::cudf::size_type nulls = 0;
  for (std::size_t row = 0; row < values.size(); ++row) {
    if (values[row]) words[row / 32] |= ::cudf::bitmask_type{1} << (row % 32);
    nulls += values[row] ? 0 : 1;
  }
  if (nulls == 0) return {rmm::device_buffer{}, 0};
  return {upload(device, words.data(), words.size() * sizeof(words.front())), nulls};
}

template <class T>
std::unique_ptr<::cudf::column> column(Device& device, ::cudf::type_id type,
                                     std::vector<std::optional<T>> const& values) {
  std::vector<T> data(values.size());
  for (std::size_t row = 0; row < values.size(); ++row) data[row] = values[row].value_or(T{});
  auto [null_mask, nulls] = mask(device, values);
  return std::make_unique<::cudf::column>(
      ::cudf::data_type{type}, static_cast<::cudf::size_type>(values.size()),
      upload(device, data.data(), data.size() * sizeof(T)), std::move(null_mask), nulls);
}

// A tile: the candidate columns, then a STRING payload.
std::unique_ptr<::cudf::table> tile(Device& device, std::vector<Record> const& rows) {
  std::vector<std::optional<std::int32_t>> queries;
  std::vector<std::optional<double>> distances;
  std::vector<std::optional<std::uint64_t>> geometries;
  std::vector<std::optional<std::uint64_t>> frames;
  std::vector<std::optional<std::string>> labels;
  std::vector<std::optional<::cudf::size_type>> offsets{0};
  std::string chars;
  for (auto const& row : rows) {
    queries.push_back(row.query);
    distances.push_back(row.distance);
    geometries.push_back(row.geometry);
    frames.push_back(row.frame);
    labels.push_back(row.label);
    chars += row.label.value_or("");
    offsets.push_back(static_cast<::cudf::size_type>(chars.size()));
  }
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(column(device, ::cudf::type_id::INT32, queries));
  columns.push_back(column(device, ::cudf::type_id::FLOAT64, distances));
  columns.push_back(column(device, ::cudf::type_id::UINT64, geometries));
  columns.push_back(column(device, ::cudf::type_id::UINT64, frames));
  auto [null_mask, nulls] = mask(device, labels);
  columns.push_back(::cudf::make_strings_column(
      static_cast<::cudf::size_type>(rows.size()), column(device, ::cudf::type_id::INT32, offsets),
      upload(device, chars.data(), chars.size()), nulls, std::move(null_mask)));
  cuda(cudaStreamSynchronize(device.raw()));
  return std::make_unique<::cudf::table>(std::move(columns));
}

// A partition owner's release: every byte of the tile is overwritten on
// the stream, then freed.
void scrub(Device& device, ::cudf::column::contents contents) {
  for (auto const* buffer : {contents.data.get(), contents.null_mask.get()}) {
    if (buffer != nullptr && buffer->size() != 0) {
      cuda(cudaMemsetAsync(const_cast<void*>(buffer->data()), 0xA5, buffer->size(), device.raw()));
    }
  }
  for (auto& child : contents.children) scrub(device, child->release());
}

void release(Device& device, std::unique_ptr<::cudf::table> owner) {
  for (auto& column : owner->release()) scrub(device, column->release());
  cuda(cudaStreamSynchronize(device.raw()));
}

// Per row of `column`: whether it is valid. Waits for the stream.
std::vector<bool> validity(Device& device, ::cudf::column_view column) {
  EXPECT(column.offset() == 0, "retained columns start at their first row");
  std::vector<::cudf::bitmask_type> words(
      static_cast<std::size_t>(::cudf::num_bitmask_words(column.size())));
  if (column.nullable() && !words.empty()) {
    cuda(cudaMemcpyAsync(words.data(), column.null_mask(), words.size() * sizeof(words.front()),
                         cudaMemcpyDeviceToHost, device.raw()));
  }
  cuda(cudaStreamSynchronize(device.raw()));
  std::vector<bool> result(static_cast<std::size_t>(column.size()), true);
  for (std::size_t row = 0; column.nullable() && row < result.size(); ++row) {
    result[row] = ((words[row / 32] >> (row % 32)) & 1U) != 0;
  }
  return result;
}

template <class T>
std::vector<std::optional<T>> download(Device& device, ::cudf::column_view column) {
  std::vector<T> data(static_cast<std::size_t>(column.size()));
  if (!data.empty()) {
    cuda(cudaMemcpyAsync(data.data(), column.data<T>(), data.size() * sizeof(T),
                         cudaMemcpyDeviceToHost, device.raw()));
  }
  auto const valid = validity(device, column);
  std::vector<std::optional<T>> result(data.size());
  for (std::size_t row = 0; row < data.size(); ++row) {
    if (valid[row]) result[row] = data[row];
  }
  return result;
}

std::vector<Record> download(Device& device, ::cudf::table_view table) {
  EXPECT(table.num_columns() == 5, "the retained candidates keep the tile's columns");
  std::vector<Record> result(static_cast<std::size_t>(table.num_rows()));
  if (result.empty()) return result;
  auto const queries = download<std::int32_t>(device, table.column(0));
  auto const distances = download<double>(device, table.column(1));
  auto const geometries = download<std::uint64_t>(device, table.column(2));
  auto const frames = download<std::uint64_t>(device, table.column(3));
  ::cudf::strings_column_view const labels{table.column(4)};
  auto const offsets = download<::cudf::size_type>(device, labels.offsets());
  std::string chars(static_cast<std::size_t>(*offsets.back()), '\0');
  if (!chars.empty()) {
    cuda(cudaMemcpyAsync(chars.data(), labels.chars_begin(device.ref()), chars.size(),
                         cudaMemcpyDeviceToHost, device.raw()));
  }
  auto const named = validity(device, table.column(4));
  for (std::size_t row = 0; row < result.size(); ++row) {
    EXPECT(queries[row] && frames[row], "query and frame position are never NULL");
    result[row] = Record{*queries[row], distances[row], geometries[row], *frames[row], {}};
    if (named[row]) {
      result[row].label = chars.substr(static_cast<std::size_t>(*offsets[row]),
                                       static_cast<std::size_t>(*offsets[row + 1] - *offsets[row]));
    }
  }
  return result;
}

constexpr char const* kNearest =
    "each query's first min(k, candidates) candidates and payload in KNN_JOIN pair order";

// Merges `tiles` in order, checking the retained candidates after each
// merge against the model over the records merged so far, then the
// ownership and accounting of the result.
void run(Device& device, std::vector<std::vector<Record>> const& tiles, std::uint64_t k,
         bool rank_absent_last) {
  auto const baseline = device.live;
  std::vector<Record> merged;
  std::vector<Record> want;
  std::unique_ptr<::cudf::table> result;
  {
    KnnCandidates candidates{k, rank_absent_last};
    for (auto const& rows : tiles) {
      auto owner = tile(device, rows);
      candidates.merge(owner->view(), device.ref(), device.resource);
      release(device, std::move(owner));
      merged.insert(merged.end(), rows.begin(), rows.end());
      want = nearest(merged, k, rank_absent_last);
      EXPECT(download(device, candidates.view()) == want, kNearest);
    }
    EXPECT(want.empty() || device.live > baseline,
           "the retained candidates are held in the explicit resource");
    result = candidates.release();
    EXPECT(candidates.view().num_columns() == 0, "release leaves the merger empty");
  }
  EXPECT(result != nullptr, "the retained candidates move out");
  EXPECT(want.empty() || device.live > baseline,
         "the released candidates stay in the explicit resource after the merger");
  EXPECT(download(device, result->view()) == want, kNearest);
  result.reset();
  cuda(cudaStreamSynchronize(device.raw()));
  EXPECT(device.live == baseline,
         "the explicit resource returns to its baseline after the last release");
}

// Target partitions in target order, `sizes` targets each (0: an empty
// partition), each tile holding its targets' records of every query.
std::vector<std::vector<Record>> partitions(std::vector<Record> const& all, std::size_t targets,
                                            std::vector<std::size_t> const& sizes) {
  std::vector<std::vector<Record>> result;
  std::size_t first = 0;
  for (auto const size : sizes) {
    auto& rows = result.emplace_back();
    for (std::size_t index = 0; index < all.size(); ++index) {
      if (index % targets >= first && index % targets < first + size) rows.push_back(all[index]);
    }
    first += size;
  }
  EXPECT(first == targets, "the partitions cover the targets");
  return result;
}

std::vector<std::vector<Record>> shuffled(std::vector<Record> all, std::size_t rows,
                                          std::mt19937_64& random) {
  std::shuffle(all.begin(), all.end(), random);
  std::vector<std::vector<Record>> result;
  for (std::size_t first = 0; first < all.size(); first += rows) {
    auto const last = all.begin() + static_cast<std::ptrdiff_t>(std::min(all.size(), first + rows));
    result.emplace_back(all.begin() + static_cast<std::ptrdiff_t>(first), last);
  }
  return result;
}

// A tile whose columns differ from the first tile's is refused by code, and
// a merge past 2^31 - 1 rows is refused before any work; either leaves the
// retained candidates as they were, and merging continues after it.
void refusals(Device& device, std::vector<Record> const& all) {
  using cugeo::geometry::cudf::test::expect_status;
  std::vector<Record> const first(all.begin(), all.begin() + 10);
  std::vector<Record> const both(all.begin(), all.begin() + 20);
  KnnCandidates candidates{3, true};
  auto owner = tile(device, first);
  candidates.merge(owner->view(), device.ref(), device.resource);
  release(device, std::move(owner));
  owner = tile(device, std::vector<Record>(all.begin() + 10, all.begin() + 20));
  auto const next = owner->view();
  auto const merge = [&](KnnCandidates& into, std::vector<::cudf::column_view> const& columns) {
    into.merge(::cudf::table_view{columns}, device.ref(), device.resource);
  };
  expect_status(
      CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      [&] {
        merge(candidates, {next.column(0), next.column(1), next.column(2), next.column(3),
                           next.column(1)});
      },
      "a tile whose payload types differ");
  std::vector<std::optional<std::int32_t>> queries(static_cast<std::size_t>(next.num_rows()), 0);
  std::vector<std::optional<std::uint64_t>> frames(queries.size(), 1);
  queries.back() = std::nullopt;
  frames.back() = std::nullopt;
  auto const null_query = column(device, ::cudf::type_id::INT32, queries);
  auto const null_frame = column(device, ::cudf::type_id::UINT64, frames);
  expect_status(
      CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      [&] {
        merge(candidates, {null_query->view(), next.column(1), next.column(2), next.column(3),
                           next.column(4)});
      },
      "a NULL query position");
  expect_status(
      CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      [&] {
        merge(candidates, {next.column(0), next.column(1), next.column(2), null_frame->view(),
                           next.column(4)});
      },
      "a NULL frame position");
  EXPECT(download(device, candidates.view()) == nearest(first, 3, true), kNearest);
  KnnCandidates bounded{3, false};
  merge(bounded, {next.column(0), next.column(1), next.column(2), next.column(3)});
  auto const held = bounded.view().num_rows();
  // Never read: the row count refuses the merge first.
  auto const wide = [&](::cudf::type_id type) {
    return ::cudf::column_view{::cudf::data_type{type}, std::numeric_limits<::cudf::size_type>::max(),
                             next.column(0).head(), nullptr, 0};
  };
  expect_status(
      CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
      [&] {
        merge(bounded, {wide(::cudf::type_id::INT32), wide(::cudf::type_id::FLOAT64),
                        wide(::cudf::type_id::UINT64), wide(::cudf::type_id::UINT64)});
      },
      "retained and tile rows past 2^31 - 1");
  EXPECT(held != 0 && bounded.view().num_rows() == held,
         "a refused tile leaves the retained candidates");
  candidates.merge(next, device.ref(), device.resource);
  release(device, std::move(owner));
  EXPECT(download(device, candidates.view()) == nearest(both, 3, true), kNearest);
}

// Each explicit allocation of one merge refused in turn until the merge
// succeeds: every failed merge leaves the retained candidates, payload
// included, and the explicit resource as they were.
void rollback(Device& device, std::vector<Record> const& all, bool rank_absent_last) {
  std::vector<Record> halves[2];
  for (std::size_t index = 0; index < all.size(); ++index) halves[index % 2].push_back(all[index]);
  KnnCandidates candidates{3, rank_absent_last};
  auto owner = tile(device, halves[0]);
  candidates.merge(owner->view(), device.ref(), device.resource);
  release(device, std::move(owner));
  auto const before = download(device, candidates.view());
  owner = tile(device, halves[1]);
  std::uint64_t failure = 1;
  for (;; ++failure) {
    auto const live = device.live;
    device.fail_at = failure;
    try {
      candidates.merge(owner->view(), device.ref(), device.resource);
    } catch (std::bad_alloc const&) {
      cuda(cudaStreamSynchronize(device.raw()));
      EXPECT(download(device, candidates.view()) == before,
             "a failed merge leaves the retained candidates as they were");
      EXPECT(device.live == live, "a failed merge releases what it allocated");
      continue;
    }
    break;
  }
  device.fail_at = 0;
  EXPECT(failure > 1, "a merge allocates from the explicit resource");
  release(device, std::move(owner));
  EXPECT(download(device, candidates.view()) == nearest(all, 3, rank_absent_last), kNearest);
}

}

int main(int argc, char** argv) {
  bool default_stream = false;
  bool sampled = false;
  for (int i = 1; i < argc; ++i) {
    auto const arg = std::string_view{argv[i]};
    if (arg == "default-stream" && !default_stream) {
      default_stream = true;
    } else if (arg == "sampled" && !sampled) {
      sampled = true;
    } else {
      std::fprintf(stderr, "usage: %s [default-stream] [sampled]\n", argv[0]);
      return 2;
    }
  }
  constexpr std::uint64_t seed = 870;
  constexpr std::size_t targets = 24;
  Device device{default_stream};
  std::mt19937_64 random{seed};
  auto const all = records(targets, random);
  std::vector<std::vector<std::vector<Record>>> splits{
      partitions(all, targets, {0, 1, 3, 0, 2, 5, 1, 0, 4, 8, 0})};
  for (auto const rows : {std::size_t{1}, std::size_t{4}, std::size_t{13}, all.size()}) {
    splits.push_back(shuffled(all, rows, random));
  }
  std::vector<std::uint64_t> const ks{0, 1, 2, 3, 6, targets + 7,
                                      std::numeric_limits<std::uint64_t>::max()};
  if (sampled) {
    for (std::size_t s = 0; s < splits.size(); ++s) {
      for (auto const j : {s, s + 3}) run(device, splits[s], ks[j % ks.size()], s % 2 == 1);
    }
  } else {
    for (bool const rank_absent_last : {false, true}) {
      for (auto const k : ks) {
        for (auto const& split : splits) run(device, split, k, rank_absent_last);
      }
    }
  }
  refusals(device, all);
  for (bool const rank_absent_last : {false, true}) rollback(device, all, rank_absent_last);
  EXPECT(device.foreign == 0, "every explicit allocation and release is on the merger's stream");
  std::printf("knn_candidates_test: %llu checks passed\n",
              static_cast<unsigned long long>(checks));
  return 0;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exact cross-chunk merge contracts for streamed aggregate state.
//
// The TopK-of-chunk-TopKs merge over grouped aggregates is exact only when no
// group key reaches two chunks: the chunk-key certificate must accept
// disjoint chunks (in any row order, adjacent or interleaved) and reject every
// shared key, including a shared NULL key. The reporting form must return
// exactly the keys each chunk shares with earlier chunks (host oracle) in
// both certificate modes, and the per-row id and membership helpers must
// follow libcudf group equality. Count merges must fail closed at the signed
// Int64 boundary instead of wrapping. The certificate picks bitmap or sorted
// keys by cost (a sparse timestamp key never sizes a range-wide bitmap), falls
// back to sorted keys when the bitmap cannot be allocated, grows the bitmap
// geometrically in either direction, gives its spare words back on request,
// and returns from sorted keys to a bitmap once the keys fill their range,
// with the same reports in every mode.
#include "streamed_key_disjointness.hpp"
#include "streamed_key_duplicates.hpp"
#include "streamed_merge.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda/stream_ref>

#include <cudf/table/table_view.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::StatusError;
using cugeo::geometry::cudf::detail::checked_signed_count_merge;
using cugeo::geometry::cudf::detail::kMaximumSignedCount;
using cugeo::geometry::cudf::detail::signed_count;

void expect(bool condition, char const* message)
{
  if (!condition) {
    std::cerr << "streamed_merge_test: " << message << '\n';
    std::exit(1);
  }
}

rmm::device_buffer buffer(void const* data, std::size_t bytes)
{
  if (bytes == 0) return rmm::device_buffer{};
  return rmm::device_buffer{data, bytes, ::cudf::get_default_stream()};
}

template <typename T>
std::unique_ptr<::cudf::column> fixed_column(
    ::cudf::type_id type, std::vector<std::optional<T>> const& keys)
{
  auto const rows = static_cast<::cudf::size_type>(keys.size());
  std::vector<T> values;
  std::vector<std::uint32_t> mask(
      ::cudf::bitmask_allocation_size_bytes(rows) / sizeof(std::uint32_t), 0);
  ::cudf::size_type nulls{};
  for (std::size_t row = 0; row < keys.size(); ++row) {
    values.push_back(keys[row].value_or(T{}));
    if (keys[row].has_value()) {
      mask[row / 32] |= 1U << (row % 32);
    } else {
      ++nulls;
    }
  }
  return std::make_unique<::cudf::column>(
      ::cudf::data_type{type}, rows,
      buffer(values.data(), values.size() * sizeof(T)),
      buffer(mask.data(), mask.size() * sizeof(std::uint32_t)), nulls);
}

std::unique_ptr<::cudf::column> key_column(
    std::vector<std::optional<std::int64_t>> const& keys)
{
  return fixed_column(::cudf::type_id::INT64, keys);
}

template <typename T>
std::vector<T> to_host(T const* device, std::size_t count)
{
  std::vector<T> host(count);
  if (count != 0 &&
      cudaMemcpy(host.data(), device, count * sizeof(T),
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    expect(false, "copy device values");
  }
  return host;
}

using Keys = std::vector<std::optional<std::int64_t>>;

// Whether the certificate admits `chunks` in order.
bool disjoint(std::vector<std::vector<std::optional<std::int64_t>>> const& chunks,
              rmm::device_async_resource_ref resource)
{
  cugeo::geometry::cudf::detail::StreamedKeyDisjointness certificate{resource};
  try {
    for (auto const& chunk : chunks) {
      auto const column = key_column(chunk);
      certificate.add_chunk(column->view(), ::cudf::get_default_stream());
    }
  } catch (StatusError const& error) {
    expect(error.status() == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
           "shared chunk keys are CONTRACT_MISMATCH");
    return false;
  }
  return true;
}

void key_disjointness(rmm::device_async_resource_ref resource)
{
  // Unique keys in any row order, including chunks that interleave; keys may
  // repeat inside one chunk, and the key range grows in both directions
  // across 64-bit word boundaries.
  expect(disjoint({Keys{3, 1, 2, 2}, Keys{40, 41, 7, 8}, Keys{4, 5, 6},
                   Keys{9, 39, 42}},
                  resource),
         "disjoint keys in any order");
  expect(disjoint({Keys{500, 7, 300}, Keys{-70, 1000, 6}, Keys{8, 301, 299},
                   Keys{-69, 5, 999}},
                  resource),
         "interleaved unique keys");
  expect(disjoint({Keys{std::nullopt, 1}, Keys{2}, Keys{}}, resource),
         "one NULL chunk and an empty chunk");
  expect(disjoint({Keys{std::numeric_limits<std::int64_t>::max() - 1},
                   Keys{std::numeric_limits<std::int64_t>::max()}},
                  resource),
         "keys at INT64_MAX");
  expect(disjoint({Keys{std::numeric_limits<std::int64_t>::min()},
                   Keys{std::numeric_limits<std::int64_t>::min() + 64}},
                  resource),
         "keys at INT64_MIN");
  expect(!disjoint({Keys{1, 5}, Keys{3, 5}}, resource), "shared key");
  expect(!disjoint({Keys{500, 7, 300}, Keys{-70, 1000, 6}, Keys{8, 7}},
                   resource),
         "key shared with an earlier chunk after the range grew");
  expect(!disjoint({Keys{std::nullopt}, Keys{1, std::nullopt}}, resource),
         "shared NULL key");
  // Keys spread wider than the bitmap bound move to the sorted certificate,
  // which keeps every recorded key, detects repeats across chunks from then
  // on, and still allows repeats inside one chunk.
  auto constexpr wide = static_cast<std::int64_t>(
      cugeo::geometry::cudf::detail::StreamedKeyDisjointness::kMaximumKeyRangeBits);
  auto constexpr lowest = std::numeric_limits<std::int64_t>::min();
  auto constexpr highest = std::numeric_limits<std::int64_t>::max();
  expect(disjoint({Keys{0}, Keys{wide}}, resource),
         "a key range wider than the bitmap bound is sorted");
  expect(disjoint({Keys{0, 5}, Keys{wide, wide}, Keys{7, 7, std::nullopt},
                   Keys{highest, lowest}, Keys{6}},
                  resource),
         "sorted keys repeat only inside a chunk");
  expect(!disjoint({Keys{0, 5}, Keys{wide}, Keys{5}}, resource),
         "a bitmap key repeated after the switch to sorted keys");
  expect(!disjoint({Keys{0}, Keys{wide, 7}, Keys{8, wide}}, resource),
         "a sorted key repeated in a later chunk");
  expect(!disjoint({Keys{lowest, 1}, Keys{highest}, Keys{2, lowest}},
                   resource),
         "sorted keys at both Int64 extremes");
  expect(!disjoint({Keys{std::nullopt, 1}, Keys{wide}, Keys{std::nullopt}},
                   resource),
         "a NULL key shared after the switch to sorted keys");
}

struct Reported final {
  std::vector<std::int64_t> keys;
  bool null_repeated{};
  bool operator==(Reported const&) const = default;
};

// Host oracle: per chunk, the distinct non-NULL keys an earlier chunk
// carried, and whether an earlier chunk also carried NULL.
std::vector<Reported> oracle(std::vector<Keys> const& chunks)
{
  std::set<std::int64_t> seen;
  bool null_seen{};
  std::vector<Reported> expected;
  for (auto const& chunk : chunks) {
    std::set<std::int64_t> repeated;
    bool has_null{};
    for (auto const& key : chunk) {
      if (!key.has_value()) {
        has_null = true;
      } else if (seen.count(*key) != 0) {
        repeated.insert(*key);
      }
    }
    expected.push_back({{repeated.begin(), repeated.end()},
                        has_null && null_seen});
    for (auto const& key : chunk) {
      if (key.has_value()) seen.insert(*key);
    }
    null_seen = null_seen || has_null;
  }
  return expected;
}

// The reports per chunk; *ranges receives range_bits() after each chunk,
// after release_spare() when `release`.
std::vector<Reported> reported(std::vector<Keys> const& chunks,
                               rmm::device_async_resource_ref resource,
                               bool* sorted_mode = nullptr,
                               std::vector<std::uint64_t>* ranges = nullptr,
                               bool release = false)
{
  cugeo::geometry::cudf::detail::StreamedKeyDisjointness certificate{resource};
  std::vector<Reported> actual;
  for (auto const& chunk : chunks) {
    auto const column = key_column(chunk);
    auto const duplicates = certificate.add_chunk_reporting(
        column->view(), ::cudf::get_default_stream());
    ::cuda::stream_ref{::cudf::get_default_stream()}.sync();
    actual.push_back({to_host(duplicates.keys.data(), duplicates.keys.size()),
                      duplicates.null_repeated});
    if (release) {
      static_cast<void>(certificate.release_spare(::cudf::get_default_stream()));
    }
    if (ranges != nullptr) ranges->push_back(certificate.range_bits());
  }
  if (sorted_mode != nullptr) *sorted_mode = certificate.range_bits() == 0;
  return actual;
}

void expect_reported(std::vector<Keys> const& chunks,
                     rmm::device_async_resource_ref resource,
                     bool expect_sorted, char const* message)
{
  bool sorted{};
  expect(reported(chunks, resource, &sorted) == oracle(chunks), message);
  expect(sorted == expect_sorted, "certificate mode");
}

// Deterministic chunks of `rows` keys over [0, range) scaled by `scale`,
// with every 97th row NULL.
std::vector<Keys> generated(std::size_t count, std::size_t rows,
                            std::uint64_t range, std::int64_t scale,
                            std::uint64_t seed)
{
  std::vector<Keys> chunks(count);
  auto state = seed;
  for (auto& chunk : chunks) {
    for (std::size_t row = 0; row < rows; ++row) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      if ((state >> 33) % 97 == 0) {
        chunk.push_back(std::nullopt);
      } else {
        chunk.push_back(static_cast<std::int64_t>((state >> 20) % range) *
                        scale);
      }
    }
  }
  return chunks;
}

void key_reporting(rmm::device_async_resource_ref resource)
{
  auto constexpr wide = static_cast<std::int64_t>(
      cugeo::geometry::cudf::detail::StreamedKeyDisjointness::kMaximumKeyRangeBits);
  auto constexpr lowest = std::numeric_limits<std::int64_t>::min();
  auto constexpr highest = std::numeric_limits<std::int64_t>::max();
  // Bitmap mode: key 42 in chunks 0, 1 and the last; in-chunk repeats alone
  // are never reported; NULL repeated in chunks 2 and 4.
  std::vector<Keys> const bitmap{Keys{42, 1, 1, 2}, Keys{3, 42, 42, 4},
                                 Keys{std::nullopt, 5, 2, 6},
                                 Keys{7, 8, 9}, Keys{std::nullopt, 42, 9}};
  expect_reported(bitmap, resource, false, "bitmap-mode repeats");
  auto const bitmap_reports = reported(bitmap, resource);
  expect(bitmap_reports[0].keys.empty() && !bitmap_reports[0].null_repeated,
         "first chunk repeats nothing");
  expect(bitmap_reports[1].keys == std::vector<std::int64_t>{42},
         "key repeated in chunk 1");
  expect(bitmap_reports[4].keys == std::vector<std::int64_t>({9, 42}) &&
             bitmap_reports[4].null_repeated,
         "keys and NULL repeated in the last chunk");
  // Sorted mode from the first chunk (a range wider than the bitmap), and a
  // switch from bitmap to sorted in the middle of the stream.
  expect_reported({Keys{0, wide, 42}, Keys{42, wide, 3, 3},
                   Keys{std::nullopt, lowest}, Keys{highest, 42},
                   Keys{lowest, std::nullopt, 3}},
                  resource, true, "sorted-mode repeats");
  expect_reported({Keys{42, 1}, Keys{2, 42, std::nullopt}, Keys{wide, 1},
                   Keys{wide, 42, std::nullopt}},
                  resource, true, "repeats across the switch to sorted keys");
  // A chunk of only NULLs, empty chunks and repeats of every key.
  expect_reported({Keys{}, Keys{std::nullopt, std::nullopt}, Keys{},
                   Keys{std::nullopt}, Keys{1, 2}, Keys{2, 1}},
                  resource, false, "NULL-only and empty chunks");
  // Larger deterministic streams: dense keys stay in the bitmap; keys
  // spread 2^34 apart are too sparse for it and force the sorted certificate.
  expect_reported(generated(6, 5000, 20000, 1, 7), resource, false,
                  "generated bitmap-mode stream");
  expect_reported(generated(6, 5000, 20000, std::int64_t{1} << 34, 11),
                  resource, true, "generated sorted-mode stream");
  // The throwing form is unchanged after the reporting form was added.
  expect(!disjoint(bitmap, resource), "throwing form still rejects repeats");
}

// Refuses the allocations of exactly `refused` bytes (the bitmap under
// test), any that would take its live bytes past `budget`, as a device limit
// does, and the ones refuse_later() arms, counting them in *refusals;
// everything else goes to `upstream`. It records the most live bytes, which
// gives a test its budget on the device that runs it: the library's scratch
// sizes vary by device. The counters are shared by the copies a resource
// reference may hold.
class RefusingResource final {
 public:
  // What a refusal throws: RMM's out-of-memory, a plain std::bad_alloc, or
  // the rmm::bad_alloc RMM throws for other CUDA allocation errors.
  enum class Refusal : std::uint8_t { kOutOfMemory, kBadAlloc, kDeviceError };

  RefusingResource(rmm::device_async_resource_ref upstream, std::size_t refused,
                   std::size_t* refusals,
                   std::size_t budget = std::numeric_limits<std::size_t>::max(),
                   Refusal refusal = Refusal::kOutOfMemory)
      : upstream_(upstream), refused_(refused), budget_(budget),
        refusals_(refusals), refusal_(refusal)
  {
  }
  RMM_CONSTEXPR_FRIEND void get_property(RefusingResource const&,
                                         ::cuda::mr::device_accessible) noexcept
  {
  }
  friend bool operator==(RefusingResource const& left,
                         RefusingResource const& right) noexcept
  {
    return &left == &right;
  }
  friend bool operator!=(RefusingResource const& left,
                         RefusingResource const& right) noexcept
  {
    return !(left == right);
  }
  // Refuses, once each, the allocation skipped[0] allocations from now, then
  // the one skipped[1] allocations after that refusal, and so on.
  void refuse_later(std::vector<std::size_t> const& skipped)
  {
    countdowns_->assign(skipped.rbegin(), skipped.rend());
  }
  // The most live bytes since construction or the last reset_peak().
  [[nodiscard]] std::size_t peak() const { return *peak_; }
  void reset_peak() { *peak_ = *used_; }
  // The armed refusals that have not happened yet.
  [[nodiscard]] std::size_t pending() const { return countdowns_->size(); }
  void disarm() { countdowns_->clear(); }
  void* allocate_sync(std::size_t bytes, std::size_t alignment)
  {
    reserve(bytes);
    return upstream_.allocate_sync(bytes, alignment);
  }
  void deallocate_sync(void* pointer, std::size_t bytes,
                       std::size_t alignment) noexcept
  {
    upstream_.deallocate_sync(pointer, bytes, alignment);
    *used_ -= bytes;
  }
  void* allocate(::cuda::stream_ref stream, std::size_t bytes,
                 std::size_t alignment)
  {
    reserve(bytes);
    return upstream_.allocate(stream, bytes, alignment);
  }
  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept
  {
    upstream_.deallocate(stream, pointer, bytes, alignment);
    *used_ -= bytes;
  }

 private:
  void reserve(std::size_t bytes)
  {
    auto armed = false;
    if (!countdowns_->empty() && countdowns_->back()-- == 0) {
      countdowns_->pop_back();
      armed = true;
    }
    if (armed || bytes == refused_ || bytes > budget_ - *used_) {
      ++*refusals_;
      if (refusal_ == Refusal::kBadAlloc) throw std::bad_alloc{};
      if (refusal_ == Refusal::kDeviceError) throw rmm::bad_alloc{"refused"};
      throw rmm::out_of_memory{"refused"};
    }
    *used_ += bytes;
    *peak_ = std::max(*peak_, *used_);
  }
  rmm::device_async_resource_ref upstream_;
  std::size_t refused_{};
  std::size_t budget_{};
  std::size_t* refusals_{};
  Refusal refusal_{};
  std::shared_ptr<std::size_t> used_{std::make_shared<std::size_t>()};
  std::shared_ptr<std::size_t> peak_{std::make_shared<std::size_t>()};
  std::shared_ptr<std::vector<std::size_t>> countdowns_{
      std::make_shared<std::vector<std::size_t>>()};
};

// Bitmap versus sorted keys by cost, and the sorted fallback when the bitmap
// cannot be allocated.
void key_cost_choice(rmm::device_async_resource_ref resource)
{
  using Certificate = cugeo::geometry::cudf::detail::StreamedKeyDisjointness;
  expect(Certificate::bitmap_affordable(Certificate::kMinimumBitmapBits, 1),
         "a small range is always a bitmap");
  expect(!Certificate::bitmap_affordable(Certificate::kMinimumBitmapBits * 2, 1),
         "a wide range for one key is sorted");
  expect(Certificate::bitmap_affordable(
             Certificate::kMinimumBitmapBits * 2,
             Certificate::kMinimumBitmapBits * 2 / Certificate::kBitmapBitsPerKey + 1),
         "a wide range dense enough in keys is a bitmap");
  expect(!Certificate::bitmap_affordable(Certificate::kMaximumKeyRangeBits,
                                         Certificate::kMaximumKeyRangeBits),
         "the bitmap never reaches its maximum range");
  // The range bound is the CCCL item count, not a memory budget: keys dense
  // over more than 2^33 values keep the bitmap, sparse ones do not.
  auto constexpr dense_span = (std::uint64_t{1} << 33) + 64;
  expect(Certificate::bitmap_affordable(
             dense_span, dense_span / Certificate::kBitmapBitsPerKey + 1),
         "dense keys over more than 2^33 values are a bitmap");
  expect(!Certificate::bitmap_affordable(dense_span, 48),
         "sparse keys over more than 2^33 values are sorted");
  auto constexpr widest = Certificate::kMaximumKeyRangeBits;
  auto constexpr most_keys = widest / Certificate::kBitmapBitsPerKey;
  expect(!Certificate::bitmap_affordable(widest - 128, most_keys) &&
             Certificate::bitmap_affordable(widest - 128, most_keys + 1),
         "the cost bound holds up to the range bound");
  // Timestamp(ms) keys: 48 rows over about 34 days (a range of about 2.9e9
  // bits) in four chunks, one key and NULL repeated. A range-sized bitmap
  // would be about 367 MB for 48 keys; the sorted keys hold 48.
  std::int64_t constexpr start = 1'700'000'000'000;
  std::int64_t constexpr day = 86'400'000;
  std::vector<Keys> timestamps(4);
  for (std::int64_t row = 0; row < 48; ++row) {
    timestamps[static_cast<std::size_t>(row / 12)].push_back(
        start + (row * 34 * day) / 47 + (row % 7) * 1013);
  }
  timestamps[2].push_back(timestamps[0][5]);
  timestamps[1].push_back(std::nullopt);
  timestamps[3].push_back(std::nullopt);
  expect_reported(timestamps, resource, true,
                  "sparse timestamp keys use the sorted certificate");
  expect(!disjoint(timestamps, resource),
         "a repeated sparse timestamp key is rejected");
  // Dense keys over 2^23 (a 1 MiB bitmap the cost rule keeps, asked for
  // exactly by the first chunk): refusing it moves the certificate to sorted
  // keys, with the same reports.
  auto dense = generated(4, 40000, std::uint64_t{1} << 23, 1, 5);
  dense[0].push_back(0);
  dense[0].push_back((std::int64_t{1} << 23) - 1);
  expect_reported(dense, resource, false, "dense keys keep the bitmap");
  std::size_t refusals{};
  RefusingResource no_exact{resource, std::size_t{1} << 20, &refusals};
  expect_reported(dense, no_exact, true,
                  "a refused bitmap falls back to sorted keys");
  expect(refusals != 0, "the bitmap allocation was refused");
}

// Whether the throwing form admits `chunks` exactly when the host oracle
// finds no key and no NULL in two chunks.
void expect_admitted_as_oracle(std::vector<Keys> const& chunks,
                               rmm::device_async_resource_ref resource,
                               char const* message)
{
  auto const reports = oracle(chunks);
  auto const repeats = std::any_of(
      reports.begin(), reports.end(), [](Reported const& report) {
        return !report.keys.empty() || report.null_repeated;
      });
  expect(disjoint(chunks, resource) == !repeats, message);
}

// Bitmap reallocations: changes of range_bits() over `ranges`.
std::size_t range_changes(std::vector<std::uint64_t> const& ranges)
{
  std::size_t changes{};
  std::uint64_t previous{};
  for (auto const range : ranges) {
    if (range != previous) ++changes;
    previous = range;
  }
  return changes;
}

// Bits of the 64-key words between the lowest and highest non-NULL key of
// chunks [0, count).
std::uint64_t spanned_bits(std::vector<Keys> const& chunks, std::size_t count)
{
  auto constexpr sign = std::uint64_t{1} << 63;
  auto low = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t high{};
  for (std::size_t chunk = 0; chunk < count; ++chunk) {
    for (auto const& key : chunks[chunk]) {
      if (!key.has_value()) continue;
      auto const word = (static_cast<std::uint64_t>(*key) ^ sign) / 64;
      low = std::min(low, word);
      high = std::max(high, word);
    }
  }
  return (high - low + 1) * 64;
}

// Keys arriving in key order, upward to INT64_MAX, downward to INT64_MIN,
// across zero both ways and 200 apart, and alternately above and below
// around zero and next to either Int64 extreme, in chunks of 129 keys (not
// whole words). The first bitmap spans exactly its keys' words and the next
// growth adds spare words. The bitmap stays within the cost bound for the
// keys seen and spans at most twice the words its keys span; release_spare()
// leaves exactly those words. After the first, exact, allocation, keys
// leaving one side extend the range by at least half again before the next
// growth, keys leaving both sides by double: from at least 5 words (two
// chunks) to at most 130, 2 + ceil(log1.5(130 / 5)) = 11 and
// 2 + ceil(log2(130 / 5)) = 7 allocations. Early keys and NULL repeated
// after the growth, with and without the spare words released, and again,
// with the lowest and highest keys, after a far key moves the keys and
// their spare words to the sorted certificate, are reported exactly.
void key_bitmap_growth(rmm::device_async_resource_ref resource)
{
  using Certificate = cugeo::geometry::cudf::detail::StreamedKeyDisjointness;
  auto constexpr lowest = std::numeric_limits<std::int64_t>::min();
  auto constexpr highest = std::numeric_limits<std::int64_t>::max();
  std::int64_t constexpr rows = 129;
  std::size_t constexpr count = 64;
  std::int64_t constexpr total = rows * static_cast<std::int64_t>(count);
  auto const grows = [&](std::vector<Keys> chunks, std::int64_t far,
                         std::size_t allocations) {
    chunks[0].push_back(std::nullopt);
    chunks.push_back(Keys{chunks[0][0], chunks[count / 2][5], std::nullopt,
                          chunks[0][0], chunks[count - 1][rows - 1]});
    for (bool const release : {false, true}) {
      std::vector<std::uint64_t> ranges;
      bool sorted{};
      expect(reported(chunks, resource, &sorted, &ranges, release) ==
                 oracle(chunks),
             "growing bitmap reports");
      expect(!sorted, "dense growing keys keep the bitmap");
      ranges.resize(count);
      for (std::size_t chunk = 0; chunk < count; ++chunk) {
        auto const spanned = spanned_bits(chunks, chunk + 1);
        expect(Certificate::bitmap_affordable(
                   ranges[chunk] - 1,
                   static_cast<std::uint64_t>(rows) * (chunk + 1)),
               "spare capacity stays within the cost bound");
        expect(ranges[chunk] <= 2 * spanned,
               "the bitmap spans at most twice its keys' words");
        expect(!release || ranges[chunk] == spanned,
               "released spare words leave the keys' words");
      }
      expect(ranges[0] == spanned_bits(chunks, 1),
             "the first bitmap spans exactly its keys' words");
      expect(release || ranges[1] > spanned_bits(chunks, 2),
             "the next growth adds spare words");
      expect(release || range_changes(ranges) <= allocations,
             "the bitmap grows geometrically in each direction");
    }
    chunks.push_back(Keys{far});
    auto const beside_far = far == lowest ? lowest + 1 : highest - 1;
    chunks.push_back(Keys{chunks[1][3], beside_far, chunks[count - 1][0],
                          chunks[0][0], chunks[count - 1][rows - 1],
                          chunks[count - 2][rows - 1]});
    expect_reported(chunks, resource, true,
                    "keys recorded with spare capacity move to sorted keys");
  };
  struct Direction final {
    std::int64_t start;
    std::int64_t step;
    std::int64_t far;
  };
  for (auto const& [start, step, far] :
       {Direction{highest - (total - 1), 1, lowest},
        Direction{lowest + (total - 1), -1, highest},
        Direction{-total / 2, 1, highest}, Direction{total / 2, -1, lowest},
        Direction{0, 200, lowest}}) {
    std::vector<Keys> chunks(count);
    for (std::size_t chunk = 0; chunk < count; ++chunk) {
      for (std::int64_t row = 0; row < rows; ++row) {
        chunks[chunk].push_back(
            start + step * (static_cast<std::int64_t>(chunk) * rows + row));
      }
    }
    grows(std::move(chunks), far,
          step * step == 1 ? 11 : std::numeric_limits<std::size_t>::max());
  }
  for (std::int64_t const middle :
       {std::int64_t{0}, lowest + total / 2, highest - total / 2 + 1}) {
    std::vector<Keys> chunks(count);
    auto low = middle;
    auto high = middle - 1;
    for (std::size_t chunk = 0; chunk < count; ++chunk) {
      auto const first = chunk % 2 == 0 ? high + 1 : low - rows;
      for (std::int64_t row = 0; row < rows; ++row) {
        chunks[chunk].push_back(first + row);
      }
      if (chunk % 2 == 0) {
        high += rows;
      } else {
        low -= rows;
      }
    }
    grows(std::move(chunks), middle > 0 ? lowest : highest, 7);
  }
}

// Files read out of key order can present a sparse prefix of a dense key
// domain: the certificate starts on sorted keys and returns to a bitmap once
// the keys fill enough of their range. Keys and NULL recorded before the
// return, including a key below the prefix's range in a chunk too sparse to
// return, are reported after it, in ascending and descending fill order, the
// throwing form admits and rejects the same streams, and a refused bitmap
// keeps the sorted keys with the same reports.
void key_bitmap_recovery(rmm::device_async_resource_ref resource)
{
  auto constexpr domain = std::int64_t{1} << 21;
  for (bool const descending : {false, true}) {
    std::vector<Keys> clean{Keys{std::nullopt, 0, domain - 1},
                            Keys{domain / 2, 7, 7, -64}, Keys{domain / 4}};
    for (std::int64_t chunk = 0; chunk < 24; ++chunk) {
      auto const first = 8 + (descending ? 23 - chunk : chunk) * 4096;
      Keys keys;
      for (std::int64_t row = 0; row < 4096; ++row) keys.push_back(first + row);
      clean.push_back(std::move(keys));
    }
    expect_admitted_as_oracle(clean, resource, "a disjoint sparse-then-dense stream");
    auto with = [&](std::vector<Keys> tail) {
      auto chunks = clean;
      chunks.insert(chunks.end(), tail.begin(), tail.end());
      return chunks;
    };
    for (auto const& tail :
         {std::vector<Keys>{Keys{7}}, std::vector<Keys>{Keys{std::nullopt}},
          std::vector<Keys>{Keys{-1, domain + 5}, Keys{8 + 4096 * 3 + 9}}}) {
      expect_admitted_as_oracle(with(tail), resource,
                                "the throwing form across the return to a bitmap");
    }
    // Repeats of prefix keys, NULL and one key of every dense chunk after
    // the return, then keys that widen the range below and above it.
    Keys repeats{-5000, -4999, std::nullopt, -64, 0,
                 domain - 1, 7, 7, domain / 2 + 1};
    for (std::int64_t key = 100; key < 8 + 24 * 4096; key += 4096) {
      repeats.push_back(key);
    }
    auto const chunks =
        with({repeats, Keys{domain + 70000, -5000, domain / 4, std::nullopt}});
    expect_reported(chunks, resource, false,
                    "sparse-then-dense keys return to the bitmap");
    // The bitmap over [-64, domain) is domain / 64 + 1 words.
    std::size_t refusals{};
    RefusingResource refusing{resource,
                              static_cast<std::size_t>(domain / 64 + 1) * 8,
                              &refusals};
    auto const refused = with({Keys{std::nullopt, 7, 9000, domain / 2}});
    expect_reported(refused, refusing, true,
                    "a refused return keeps the sorted keys");
    expect(refusals != 0, "the returning bitmap allocation was refused");
  }
  // The bitmap over [0, 2^21) is 32,768 words: it replaces exactly as many
  // sorted keys, never one fewer.
  for (std::int64_t const sorted : {32767, 32768}) {
    Keys dense;
    for (std::int64_t key = 1; key < sorted - 1; ++key) dense.push_back(key);
    expect_reported({Keys{0, domain - 1}, dense, Keys{40000, 5}},
                    resource, sorted == 32767,
                    "the bitmap returns once no larger than the sorted keys");
  }
}

// Spare capacity is optional: refusing it, as out-of-memory or as a plain
// std::bad_alloc, keeps an exact bitmap, and refusing the exact bitmap too
// moves the keys to the sorted certificate, with the same reports either
// way. Any other CUDA allocation error propagates. The first chunk takes an
// exact 1,000-word bitmap; the second needs 1,001 words and asks for 2,002.
void key_refused_growth(rmm::device_async_resource_ref resource)
{
  using Refusal = RefusingResource::Refusal;
  std::vector<Keys> const chunks{Keys{0, 63999, std::nullopt}, Keys{64000, 5},
                                 Keys{0, 64001, std::nullopt}, Keys{64000}};
  auto constexpr unlimited = std::numeric_limits<std::size_t>::max();
  for (auto const refusal : {Refusal::kOutOfMemory, Refusal::kBadAlloc}) {
    std::size_t spare{};
    RefusingResource no_spare{resource, 2002 * 8, &spare, unlimited, refusal};
    expect_reported(chunks, no_spare, false,
                    "a refused spare capacity keeps the exact bitmap");
    expect(spare != 0, "the spare capacity was refused");
    std::size_t exact{};
    spare = 0;
    RefusingResource no_exact{resource, 1001 * 8, &exact, unlimited, refusal};
    RefusingResource neither{no_exact, 2002 * 8, &spare, unlimited, refusal};
    expect_reported(chunks, neither, true,
                    "refused spare and exact bitmaps move to sorted keys");
    expect(spare != 0 && exact != 0, "both bitmap allocations were refused");
  }
  std::size_t errors{};
  RefusingResource failing{resource, 2002 * 8, &errors, unlimited,
                           Refusal::kDeviceError};
  bool propagated{};
  try {
    static_cast<void>(reported(chunks, failing));
  } catch (rmm::out_of_memory const&) {
  } catch (rmm::bad_alloc const&) {
    propagated = true;
  }
  expect(propagated && errors == 1,
         "a CUDA allocation error other than out-of-memory propagates");
}

// The most live bytes each call takes, in call order, while a certificate
// without a budget adds `chunks` through add_chunk_reporting and runs
// release_spare() before each chunk whose index `trim_before` lists.
std::vector<std::size_t> call_peaks(std::vector<Keys> const& chunks,
                                    rmm::device_async_resource_ref resource,
                                    std::vector<std::size_t> const& trim_before = {})
{
  auto const stream = ::cudf::get_default_stream();
  std::size_t refusals{};
  RefusingResource recording{resource, std::numeric_limits<std::size_t>::max(),
                             &refusals};
  cugeo::geometry::cudf::detail::StreamedKeyDisjointness certificate{recording};
  std::vector<std::size_t> peaks;
  for (std::size_t chunk = 0; chunk < chunks.size(); ++chunk) {
    if (std::find(trim_before.begin(), trim_before.end(), chunk) !=
        trim_before.end()) {
      recording.reset_peak();
      static_cast<void>(certificate.release_spare(stream));
      peaks.push_back(recording.peak());
    }
    auto const column = key_column(chunks[chunk]);
    recording.reset_peak();
    {
      auto const duplicates =
          certificate.add_chunk_reporting(column->view(), stream);
      ::cuda::stream_ref{stream}.sync();
      peaks.push_back(recording.peak());
    }
  }
  return peaks;
}

// A later allocation that fits beside the exact bitmap but not beside its
// spare words succeeds once release_spare() gives them back, and the
// reports are unchanged. The first chunk's exact 1,000 words grow to 2,002
// (16,016 bytes) over keys spanning 1,001 (8,008 bytes). The budget is the
// most any call takes on this device, and the later allocation fills it
// beside the exact bitmap.
void key_spare_release(rmm::device_async_resource_ref resource)
{
  auto const stream = ::cudf::get_default_stream();
  std::vector<Keys> const chunks{Keys{0, 63999, std::nullopt}, Keys{64000},
                                 Keys{5, 64001, std::nullopt, -64}, Keys{63999}};
  auto const peaks = call_peaks(chunks, resource, {2});
  auto const budget_bytes = *std::max_element(peaks.begin(), peaks.end());
  std::size_t refusals{};
  RefusingResource budget{resource, std::numeric_limits<std::size_t>::max(),
                          &refusals, budget_bytes};
  cugeo::geometry::cudf::detail::StreamedKeyDisjointness certificate{budget};
  auto const expected = oracle(chunks);
  std::vector<Reported> actual;
  auto const add = [&](Keys const& keys) {
    auto const column = key_column(keys);
    auto const duplicates =
        certificate.add_chunk_reporting(column->view(), stream);
    ::cuda::stream_ref{stream}.sync();
    actual.push_back({to_host(duplicates.keys.data(), duplicates.keys.size()),
                      duplicates.null_repeated});
  };
  add(chunks[0]);
  add(chunks[1]);
  expect(certificate.range_bits() == 2002 * 64, "the bitmap holds spare words");
  auto const fits = [&] {
    try {
      rmm::device_buffer later{budget_bytes - 1001 * 8, stream, budget};
      return true;
    } catch (rmm::out_of_memory const&) {
      return false;
    }
  };
  expect(!fits(), "the spare words leave no room for the later allocation");
  expect(certificate.release_spare(stream) == (2002 - 1001) * 8,
         "the spare words are released");
  expect(certificate.range_bits() == 1001 * 64, "the exact bitmap is kept");
  expect(fits(), "the later allocation fits beside the exact bitmap");
  expect(certificate.release_spare(stream) == 0,
         "an exact bitmap releases nothing");
  add(chunks[2]);
  add(chunks[3]);
  expect(refusals == 1, "only the later allocation beside spare words is refused");
  expect(actual == expected, "reports across a release of the spare words");
}

// A sparse first chunk spans a domain of 24 x 65,536 keys, and 24 chunks of
// 65,536 keys then fill it in key order. The certificate returns to the
// bitmap over the domain (192 KiB), so it runs within a budget below the
// sorted keys alone (12 MiB). The budget is the most any call takes on this
// device.
void key_budget_recovery(rmm::device_async_resource_ref resource)
{
  std::int64_t constexpr rows = 65536;
  std::int64_t constexpr domain = 24 * rows;
  std::vector<Keys> chunks{Keys{0, domain - 1, std::nullopt}};
  for (std::int64_t chunk = 0; chunk < 24; ++chunk) {
    Keys keys;
    for (std::int64_t key = std::max<std::int64_t>(chunk * rows, 1);
         key < std::min((chunk + 1) * rows, domain - 1); ++key) {
      keys.push_back(key);
    }
    chunks.push_back(std::move(keys));
  }
  Keys repeats{std::nullopt, domain - 1};
  for (std::int64_t chunk = 0; chunk < 24; ++chunk) {
    repeats.push_back(chunk * rows + 3);
  }
  chunks.push_back(std::move(repeats));
  auto const peaks = call_peaks(chunks, resource);
  auto const budget_bytes = *std::max_element(peaks.begin(), peaks.end());
  auto const sorted_bytes = static_cast<std::size_t>(domain) * 8;
  expect(budget_bytes < sorted_bytes,
         ("the calls take " + std::to_string(budget_bytes) +
          " bytes on this device, no less than the sorted keys alone (" +
          std::to_string(sorted_bytes) + ")")
             .c_str());
  std::size_t refusals{};
  RefusingResource budget{resource, std::numeric_limits<std::size_t>::max(),
                          &refusals, budget_bytes};
  try {
    expect_reported(chunks, budget, false,
                    "sparse-then-dense keys within the budget");
  } catch (std::bad_alloc const&) {
    expect(false, "the certificate fits the budget it took without one");
  }
}

void key_membership(rmm::device_async_resource_ref resource)
{
  ::cuda::stream_ref const stream{::cudf::get_default_stream()};
  auto const keys = key_column(
      Keys{5, std::nullopt, -3, 9, 5, std::numeric_limits<std::int64_t>::min(),
           7});
  std::vector<std::int64_t> const set{std::numeric_limits<std::int64_t>::min(),
                                      -3, 5, 8};
  rmm::device_uvector<std::int64_t> device_set(set.size(), stream, resource);
  cudaMemcpy(device_set.data(), set.data(), set.size() * sizeof(std::int64_t),
             cudaMemcpyHostToDevice);
  rmm::device_uvector<std::uint8_t> flags(7, stream, resource);
  for (bool const null_member : {false, true}) {
    cugeo::geometry::cudf::detail::mark_members(
        keys->view(), {device_set.data(), device_set.size()}, null_member,
        {flags.data(), flags.size()}, stream);
    stream.sync();
    std::vector<std::uint8_t> const expected{
        1, static_cast<std::uint8_t>(null_member), 1, 0, 1, 1, 0};
    expect(to_host(flags.data(), flags.size()) == expected,
           "membership flags");
  }
  // An empty set marks only NULL rows, and only when NULL is a member.
  cugeo::geometry::cudf::detail::mark_members(keys->view(), {}, true,
                                     {flags.data(), flags.size()}, stream);
  stream.sync();
  expect(to_host(flags.data(), flags.size()) ==
             std::vector<std::uint8_t>{0, 1, 0, 0, 0, 0, 0},
         "empty membership set");
}

std::vector<std::int64_t> row_ids(::cudf::table_view const& keys,
                                  rmm::device_async_resource_ref resource,
                                  bool expect_hashed,
                                  std::vector<bool>* valid = nullptr)
{
  ::cuda::stream_ref const stream{::cudf::get_default_stream()};
  cugeo::geometry::cudf::detail::GroupKeyRowIds const ids{keys, stream, resource};
  expect(ids.hashed() == expect_hashed, "row id derivation");
  auto const view = ids.view();
  expect(view.type().id() == ::cudf::type_id::INT64 &&
             view.size() == keys.num_rows(),
         "row id column shape");
  stream.sync();
  auto values = to_host(view.data<std::int64_t>(),
                        static_cast<std::size_t>(view.size()));
  if (valid != nullptr) {
    valid->assign(values.size(), true);
    if (view.nullable()) {
      auto const words = to_host(
          view.null_mask(), ::cudf::bitmask_allocation_size_bytes(
                                view.size() + view.offset()) /
                                sizeof(::cudf::bitmask_type));
      for (::cudf::size_type row = 0; row < view.size(); ++row) {
        auto const bit = row + view.offset();
        (*valid)[row] = ((words[bit / 32] >> (bit % 32)) & 1U) != 0;
      }
    }
  }
  return values;
}

void key_row_ids(rmm::device_async_resource_ref resource)
{
  // One INT64 key is its own id, NULL included.
  auto const int64 = key_column(Keys{4, std::nullopt, -9});
  std::vector<bool> valid;
  auto ids = row_ids(::cudf::table_view{{int64->view()}}, resource, false,
                     &valid);
  expect(ids[0] == 4 && ids[2] == -9 && valid == std::vector<bool>{true, false,
                                                                    true},
         "INT64 key ids");
  // Narrower integers widen exactly.
  auto const int32 = fixed_column<std::int32_t>(
      ::cudf::type_id::INT32, {std::int32_t{-7}, std::nullopt,
                             std::numeric_limits<std::int32_t>::max()});
  ids = row_ids(::cudf::table_view{{int32->view()}}, resource, false, &valid);
  expect(ids[0] == -7 && ids[2] == std::numeric_limits<std::int32_t>::max() &&
             !valid[1],
         "INT32 key ids");
  // FLOAT64 hashes: every NaN payload is one key and -0.0 equals +0.0, as
  // libcudf grouping (and PostgreSQL float8 equality) decides.
  auto const quiet = std::numeric_limits<double>::quiet_NaN();
  auto const payload = std::bit_cast<double>(
      std::bit_cast<std::uint64_t>(quiet) | 0x5ULL);
  auto const negative_nan = -quiet;
  auto const float64 = fixed_column<double>(
      ::cudf::type_id::FLOAT64,
      {quiet, payload, negative_nan, -0.0, 0.0, 1.5, std::nullopt,
       std::nullopt});
  ids = row_ids(::cudf::table_view{{float64->view()}}, resource, true, &valid);
  expect(std::isnan(payload) && ids[0] == ids[1] && ids[1] == ids[2],
         "NaN payloads share one id");
  expect(ids[3] == ids[4], "-0.0 and +0.0 share one id");
  expect(ids[0] != ids[3] && ids[3] != ids[5] && ids[6] == ids[7] &&
             ids[6] != ids[5],
         "distinct FLOAT64 keys; NULL is one id");
  expect(std::all_of(valid.begin(), valid.end(), [](bool v) { return v; }),
         "hashed ids are never NULL");
  // Multi-column tuples: equal tuples share an id, NULL positions matter.
  auto const left = fixed_column<std::int32_t>(
      ::cudf::type_id::INT32,
      {1, 1, std::nullopt, std::nullopt, std::nullopt, 2});
  auto const right = fixed_column<double>(
      ::cudf::type_id::FLOAT64,
      {-0.0, 0.0, std::nullopt, std::nullopt, 3.0, 3.0});
  ids = row_ids(::cudf::table_view{{left->view(), right->view()}}, resource,
                true);
  expect(ids[0] == ids[1], "equal tuples share an id");
  expect(ids[2] == ids[3], "all-NULL tuples share an id");
  expect(ids[4] != ids[5] && ids[2] != ids[4], "distinct tuples");
}

// Outcomes of the calls whose injected refusals all happened, by the
// number injected.
struct Refused final {
  // Calls that succeeded despite the refusals.
  std::size_t absorbed[2]{};
  // Calls that threw out-of-memory, after which the chunk was added again.
  std::size_t threw[2]{};
};

// Refuses, on a fresh certificate each time, the k-th allocation of the call
// that adds chunk c, for every chunk c and every k below the number of
// allocations that call makes; then, for each such k, also the j-th
// allocation after that refusal (the trim, the retry), for every j below the
// number the call makes after it. Allocations of `refused` bytes are refused
// throughout. A refused call either succeeds or throws out-of-memory, and
// then the same chunk is added again. Every report matches the oracle, and
// so does every report after it. With `release`, release_spare() runs after
// each chunk, so no spare words are held between calls.
Refused refusal_sweep(std::vector<Keys> const& chunks,
                      rmm::device_async_resource_ref resource,
                      std::size_t refused, bool release, char const* message)
{
  auto const stream = ::cudf::get_default_stream();
  auto const expected = oracle(chunks);
  Refused outcome;
  // The refusals of `skipped` that happened in the call adding `target`.
  auto const run = [&](std::size_t target,
                       std::vector<std::size_t> const& skipped) {
    std::size_t refusals{};
    RefusingResource refusing{resource, refused, &refusals};
    cugeo::geometry::cudf::detail::StreamedKeyDisjointness certificate{refusing};
    std::vector<Reported> actual;
    std::size_t fired{};
    for (std::size_t chunk = 0; chunk < chunks.size(); ++chunk) {
      auto const column = key_column(chunks[chunk]);
      auto const add = [&] {
        auto const duplicates =
            certificate.add_chunk_reporting(column->view(), stream);
        ::cuda::stream_ref{stream}.sync();
        actual.push_back(
            {to_host(duplicates.keys.data(), duplicates.keys.size()),
             duplicates.null_repeated});
      };
      if (chunk != target) {
        add();
      } else {
        refusing.refuse_later(skipped);
        auto threw = false;
        try {
          add();
        } catch (rmm::out_of_memory const&) {
          threw = true;
        }
        fired = skipped.size() - refusing.pending();
        refusing.disarm();
        expect(!threw || fired != 0, "only an injected refusal throws");
        if (fired == skipped.size() && threw) {
          ++outcome.threw[skipped.size() - 1];
        } else if (fired == skipped.size()) {
          ++outcome.absorbed[skipped.size() - 1];
        }
        if (threw) add();
      }
      if (release) {
        static_cast<void>(certificate.release_spare(stream));
      }
    }
    expect(actual == expected, message);
    return fired;
  };
  for (std::size_t target = 0; target < chunks.size(); ++target) {
    for (std::size_t first = 0; run(target, {first}) == 1; ++first) {
      for (std::size_t second = 0; run(target, {first, second}) == 2;
           ++second) {
      }
    }
  }
  return outcome;
}

// Chunks of 100 + 2 keys over 1,000 exact words, then one key just above
// them, whose growth adds spare words.
std::vector<Keys> spare_prefix()
{
  Keys first{0, 63999};
  for (std::int64_t key = 10; key < 110; ++key) first.push_back(key);
  return {first, Keys{64000}};
}

// The chunk after a bitmap grown to 2,002 words (16,016 bytes) over keys
// spanning 1,001 (8,008 bytes) is refused beside the spare words and fits
// beside the exact bitmap; the certificate gives the spare words back itself
// and keeps the exact bitmap. The budget is the most the calls, the trim and
// the chunk beside the exact bitmap take on this device, below what the
// chunk takes beside the spare words; a device where no budget separates
// them fails.
void key_spare_refusal(rmm::device_async_resource_ref resource)
{
  std::vector<Keys> const chunks{Keys{0, 63999}, Keys{64000},
                                 Keys(2003, std::int64_t{5})};
  auto const spare = call_peaks(chunks, resource);
  auto const exact = call_peaks(chunks, resource, {2});
  auto const budget_bytes = *std::max_element(exact.begin(), exact.end());
  expect(budget_bytes < spare[2],
         ("no budget separates the exact bitmap from the spare words on this "
          "device: " +
          std::to_string(budget_bytes) + " bytes beside the exact bitmap, " +
          std::to_string(spare[2]) + " beside the spare words")
             .c_str());
  std::size_t refusals{};
  RefusingResource budget{resource, std::numeric_limits<std::size_t>::max(),
                          &refusals, budget_bytes};
  std::vector<std::uint64_t> ranges;
  try {
    expect(reported(chunks, budget, nullptr, &ranges) == oracle(chunks),
           "reports beside spare words refused under a budget");
  } catch (std::bad_alloc const&) {
    expect(false, "the chunk fits beside the exact bitmap");
  }
  expect(refusals != 0, "the budget refused an allocation");
  expect(ranges == std::vector<std::uint64_t>{1000 * 64, 2002 * 64, 1001 * 64},
         "the retried chunk keeps the exact bitmap");
}

// A chunk whose first allocation is refused while the bitmap holds spare
// words is retried and answers as one call: its NULL key is the first, and
// its keys count once. Counted twice, chunk 2's 6,001 keys would make the
// 2,000,000-key span of chunk 3 a bitmap within the cost bound; counted
// once, they leave it sorted.
void key_refused_retry(rmm::device_async_resource_ref resource)
{
  auto const stream = ::cudf::get_default_stream();
  std::size_t refusals{};
  RefusingResource refusing{resource, std::numeric_limits<std::size_t>::max(),
                            &refusals};
  Keys keys{std::nullopt, 63999};
  for (std::int64_t key = 1; key <= 6000; ++key) keys.push_back(key);
  std::vector<Keys> const chunks{Keys{0, 63999}, Keys{64000}, keys,
                                 Keys{std::nullopt, 2000000}};
  cugeo::geometry::cudf::detail::StreamedKeyDisjointness certificate{refusing};
  std::vector<Reported> actual;
  try {
    for (std::size_t chunk = 0; chunk < chunks.size(); ++chunk) {
      if (chunk == 2) refusing.refuse_later({0});
      auto const column = key_column(chunks[chunk]);
      auto const duplicates =
          certificate.add_chunk_reporting(column->view(), stream);
      ::cuda::stream_ref{stream}.sync();
      actual.push_back({to_host(duplicates.keys.data(), duplicates.keys.size()),
                        duplicates.null_repeated});
    }
  } catch (std::bad_alloc const&) {
    expect(false, "the refused chunk is retried");
  }
  expect(refusals == 1, "one refusal");
  expect(actual == oracle(chunks), "reports across a retried chunk");
  expect(certificate.range_bits() == 0, "the retried chunk's keys count once");

  // Through add_chunk, the retried chunk's NULL key is the first one.
  cugeo::geometry::cudf::detail::StreamedKeyDisjointness throwing{refusing};
  auto const add = [&](Keys const& chunk) {
    auto const column = key_column(chunk);
    throwing.add_chunk(column->view(), stream);
    ::cuda::stream_ref{stream}.sync();
  };
  add(chunks[0]);
  add(chunks[1]);
  refusing.refuse_later({0});
  try {
    add(Keys{std::nullopt, 5});
  } catch (std::exception const&) {
    expect(false, "a refused chunk with the first NULL key is retried");
  }
  expect(refusals == 2, "one more refusal");
  bool rejected{};
  try {
    add(Keys{std::nullopt});
  } catch (StatusError const& error) {
    rejected = error.status() == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH;
  }
  expect(rejected, "a second NULL key after the retried chunk");

  // A retried chunk in the spare words above 1,001 exact words grows the
  // bitmap to the 1,094 words it needs and no further.
  cugeo::geometry::cudf::detail::StreamedKeyDisjointness growing{refusing};
  for (auto const& chunk : {chunks[0], chunks[1]}) {
    auto const column = key_column(chunk);
    static_cast<void>(growing.add_chunk_reporting(column->view(), stream));
  }
  refusing.refuse_later({0});
  try {
    auto const above = key_column(Keys{70000});
    static_cast<void>(growing.add_chunk_reporting(above->view(), stream));
  } catch (std::bad_alloc const&) {
    expect(false, "a refused chunk in the spare words is retried");
  }
  expect(refusals == 3 && growing.range_bits() == 1094 * 64,
         "the retry allocates no spare words");
}

// Moving to sorted keys after a bitmap of 1,001 exact words, when the bitmap
// over 3,126 words is refused with and without spare words. A refused
// sorted-key buffer (103 keys, 824 bytes) leaves the bitmap and its keys.
void key_sort_refusal(rmm::device_async_resource_ref resource)
{
  auto const stream = ::cudf::get_default_stream();
  std::size_t refusals{};
  RefusingResource no_exact{resource, 3126 * 8, &refusals};
  RefusingResource no_spare{no_exact, 6252 * 8, &refusals};
  RefusingResource no_sorted{no_spare, 103 * 8, &refusals};
  cugeo::geometry::cudf::detail::StreamedKeyDisjointness certificate{no_sorted};
  auto chunks = spare_prefix();
  for (auto const& chunk : chunks) {
    auto const column = key_column(chunk);
    static_cast<void>(certificate.add_chunk_reporting(column->view(), stream));
  }
  static_cast<void>(certificate.release_spare(stream));
  expect(certificate.range_bits() == 1001 * 64, "an exact bitmap");
  bool refused{};
  try {
    auto const column = key_column(Keys{200000, 5, std::nullopt, 63999});
    static_cast<void>(certificate.add_chunk_reporting(column->view(), stream));
  } catch (rmm::out_of_memory const&) {
    refused = true;
  }
  expect(refused && refusals == 3, "the sorted keys are refused");
  expect(certificate.range_bits() == 1001 * 64, "the bitmap is kept");
  chunks.push_back(Keys{63999, 6, std::nullopt});
  auto const column = key_column(chunks.back());
  auto const duplicates =
      certificate.add_chunk_reporting(column->view(), stream);
  ::cuda::stream_ref{stream}.sync();
  Reported const actual{
      to_host(duplicates.keys.data(), duplicates.keys.size()),
      duplicates.null_repeated};
  expect(actual == oracle(chunks).back(),
         "a recorded key repeated after the refused move to sorted keys");
}

// A call that throws puts back the key bounds: the storage it grew then
// holds only earlier keys, and release_spare() returns it. Before any key is
// recorded the storage is freed instead, and the next chunk starts its own
// bitmap. Chunks of 3 rows are refused at their probe flags (3 bytes), in
// the call and in its retry.
void key_failed_rollback(rmm::device_async_resource_ref resource)
{
  using cugeo::geometry::cudf::detail::StreamedKeyDisjointness;
  auto const stream = ::cudf::get_default_stream();
  std::size_t refusals{};
  RefusingResource refusing{resource, 3, &refusals};
  auto const report = [&](StreamedKeyDisjointness& certificate,
                          Keys const& chunk) {
    auto const column = key_column(chunk);
    auto const duplicates =
        certificate.add_chunk_reporting(column->view(), stream);
    ::cuda::stream_ref{stream}.sync();
    return Reported{to_host(duplicates.keys.data(), duplicates.keys.size()),
                    duplicates.null_repeated};
  };
  auto const refused = [&](StreamedKeyDisjointness& certificate,
                           Keys const& chunk) {
    try {
      static_cast<void>(report(certificate, chunk));
    } catch (rmm::out_of_memory const&) {
      return true;
    }
    return false;
  };

  StreamedKeyDisjointness grown{refusing};
  std::vector<Keys> chunks{Keys{0}};
  std::vector<Reported> actual{report(grown, chunks[0])};
  static_cast<void>(grown.release_spare(stream));
  expect(grown.range_bits() == 64, "one exact word");
  expect(refused(grown, Keys{1000000, 1000000, std::nullopt}) &&
             refusals == 2,
         "the chunk and its retry are refused");
  // The retry's exact bitmap over [0, 1000000] is 15,626 words.
  expect(grown.range_bits() == 15626 * 64, "the grown bitmap remains");
  expect(grown.release_spare(stream) == 15625 * 8,
         "the grown words are spare once the bounds are put back");
  expect(grown.range_bits() == 64, "the bitmap of the recorded key");
  chunks.push_back(Keys{1000000, 0, std::nullopt, 0});
  chunks.push_back(Keys{std::nullopt, 1000000});
  actual.push_back(report(grown, chunks[1]));
  actual.push_back(report(grown, chunks[2]));
  expect(actual == oracle(chunks), "reports after the failed call");

  StreamedKeyDisjointness fresh{refusing};
  expect(refused(fresh, Keys{5, 6, std::nullopt}), "the first chunk is refused");
  expect(fresh.range_bits() == 0 && fresh.release_spare(stream) == 0,
         "no storage remains without a recorded key");
  chunks = {Keys{std::int64_t{1} << 40}, Keys{std::nullopt, 6}};
  actual = {report(fresh, chunks[0])};
  expect(fresh.range_bits() != 0, "the next chunk starts its own bitmap");
  actual.push_back(report(fresh, chunks[1]));
  expect(actual == oracle(chunks), "reports after the failed first chunk");

  // A rejected chunk keeps its bitmap, with spare words and clamped to the
  // Int64 domain, as cover() grew it below, above and to either extreme of
  // the recorded key.
  auto constexpr lowest = std::numeric_limits<std::int64_t>::min();
  auto constexpr highest = std::numeric_limits<std::int64_t>::max();
  for (auto const& [recorded, far] :
       {std::pair<std::int64_t, std::int64_t>{1000000, 0},
        {0, 1000000},
        {lowest + 1000000, lowest},
        {highest - 1000000, highest}}) {
    StreamedKeyDisjointness certificate{resource};
    auto const add = [&](Keys const& chunk) {
      auto const column = key_column(chunk);
      certificate.add_chunk(column->view(), stream);
      ::cuda::stream_ref{stream}.sync();
    };
    auto const rejected = [&](Keys const& chunk) {
      try {
        add(chunk);
      } catch (StatusError const& error) {
        return error.status() == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH;
      }
      return false;
    };
    add(Keys{recorded});
    static_cast<void>(certificate.release_spare(stream));
    expect(rejected(Keys{far, recorded}), "a repeated key is rejected");
    auto const words = certificate.range_bits() / 64;
    expect(words > 15626, "the rejected chunk grew the bitmap");
    expect(certificate.release_spare(stream) == (words - 1) * 8 &&
               certificate.range_bits() == 64,
           "the grown words are spare once the bounds are put back");
    add(Keys{far});
    expect(rejected(Keys{recorded}) && rejected(Keys{far}),
           "keys recorded across the rejected chunk");
  }
}

// A call that returns sorted keys to a bitmap and then throws keeps that
// bitmap, and the bounds it puts back cover every key recorded before it, so
// release_spare() keeps them all and later reports find them. The prefix
// sorts [0, 2^21) and then a key outside that range, below or above it, in
// a chunk too sparse to return them to a bitmap; 32,768 keys inside follow,
// so the next chunk returns all 32,771 to the bitmap over their 32,769
// words. That 3-row chunk is refused at its probe flags (3 bytes) in the
// call and its retry, or is rejected through add_chunk as a repeat. With
// its first probe flags alone refused, a chunk that also widens the range by
// a word is retried after the trim and succeeds.
void key_recovery_rollback(rmm::device_async_resource_ref resource)
{
  using cugeo::geometry::cudf::detail::StreamedKeyDisjointness;
  auto constexpr domain = std::int64_t{1} << 21;
  auto const stream = ::cudf::get_default_stream();
  Keys dense;
  for (std::int64_t key = 1; key <= 32768; ++key) dense.push_back(key);
  auto const report = [&](StreamedKeyDisjointness& certificate,
                          Keys const& chunk) {
    auto const column = key_column(chunk);
    auto const duplicates =
        certificate.add_chunk_reporting(column->view(), stream);
    ::cuda::stream_ref{stream}.sync();
    return Reported{to_host(duplicates.keys.data(), duplicates.keys.size()),
                    duplicates.null_repeated};
  };
  auto const rejected = [&](StreamedKeyDisjointness& certificate,
                            Keys const& chunk) {
    auto const column = key_column(chunk);
    try {
      certificate.add_chunk(column->view(), stream);
      ::cuda::stream_ref{stream}.sync();
    } catch (StatusError const& error) {
      return error.status() == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH;
    }
    return false;
  };
  for (std::int64_t const outside : {std::int64_t{-64}, domain}) {
    std::vector<Keys> const prefix{Keys{0, domain - 1}, Keys{outside}, dense};
    auto const after_prefix = [&](Keys const& chunk) {
      auto chunks = prefix;
      chunks.push_back(chunk);
      return oracle(chunks).back();
    };
    Keys const later{outside, 5, std::nullopt, 40000};

    std::size_t refusals{};
    RefusingResource refusing{resource, 3, &refusals};
    StreamedKeyDisjointness refused{refusing};
    for (auto const& chunk : prefix) static_cast<void>(report(refused, chunk));
    expect(refused.range_bits() == 0, "the prefix keys are sorted");
    auto threw = false;
    try {
      static_cast<void>(report(refused, Keys{5, 6, 7}));
    } catch (rmm::out_of_memory const&) {
      threw = true;
    }
    expect(threw && refusals != 0, "the returning chunk is refused");
    expect(refused.release_spare(stream) == 0 &&
               refused.range_bits() == 32769 * 64,
           "the returned bitmap keeps the word of every recorded key");
    expect(report(refused, later) == after_prefix(later),
           "a key outside the sorted range repeated after a refused return");

    StreamedKeyDisjointness rejecting{resource};
    for (auto const& chunk : prefix) {
      auto const column = key_column(chunk);
      rejecting.add_chunk(column->view(), stream);
      ::cuda::stream_ref{stream}.sync();
    }
    expect(rejected(rejecting, Keys{5, 6, 7}),
           "the returning chunk is rejected");
    expect(rejecting.release_spare(stream) == 0 &&
               rejecting.range_bits() == 32769 * 64,
           "the bitmap a rejected chunk returned to keeps every recorded key");
    expect(rejected(rejecting, Keys{outside}),
           "a key outside the sorted range repeated after a rejected return");

    // The bounds, probe scratch and returned bitmap come first; the probe
    // flags are the call's fourth allocation.
    auto const beyond = outside < 0 ? outside - 64 : outside + 64;
    std::size_t once{};
    RefusingResource refusing_once{resource,
                                   std::numeric_limits<std::size_t>::max(),
                                   &once};
    StreamedKeyDisjointness retried{refusing_once};
    std::vector<Keys> chunks = prefix;
    std::vector<Reported> actual;
    for (auto const& chunk : prefix) actual.push_back(report(retried, chunk));
    chunks.push_back(Keys{beyond, 5, 6});
    refusing_once.refuse_later({3});
    try {
      actual.push_back(report(retried, chunks.back()));
    } catch (std::bad_alloc const&) {
      expect(false, "the refused chunk is retried after the trim");
    }
    expect(once == 1 && retried.range_bits() == 32770 * 64,
           "the retry records the chunk in an exact bitmap");
    chunks.push_back(Keys{outside, beyond, domain - 1, std::nullopt});
    actual.push_back(report(retried, chunks.back()));
    expect(actual == oracle(chunks), "reports across a retried return");
  }
}

// The refusal sweep over bitmap growth, the move to sorted keys, sorted
// keys and their return to a bitmap, each with and without spare words held
// between calls: spare words absorb refusals an exact bitmap propagates, and
// a second refusal reaches the trim and the retry.
void key_refusal_sweep(rmm::device_async_resource_ref resource)
{
  auto const none = std::numeric_limits<std::size_t>::max();
  auto in_bitmap = spare_prefix();
  in_bitmap.push_back(Keys{std::nullopt, 5, 63999, 70000});
  in_bitmap.push_back(Keys{std::nullopt, 70000, 6, 200000});
  auto const spare = refusal_sweep(in_bitmap, resource, none, false,
                                   "refusals beside spare words");
  auto const exact = refusal_sweep(in_bitmap, resource, none, true,
                                   "refusals beside an exact bitmap");
  expect(exact.threw[0] != 0 && spare.absorbed[0] > exact.absorbed[0],
         "spare words absorb refusals an exact bitmap propagates");
  expect(spare.threw[1] != 0, "a second refusal in the trim or the retry");

  auto to_sorted = spare_prefix();
  to_sorted.push_back(Keys{200000, 5, std::nullopt, 63999});
  to_sorted.push_back(Keys{63999, 200000, 7, std::nullopt});
  std::size_t refusals{};
  RefusingResource no_exact{resource, 3126 * 8, &refusals};
  auto const sorting = refusal_sweep(to_sorted, no_exact, 6252 * 8, false,
                                     "refusals moving to sorted keys");
  auto const exact_sorting =
      refusal_sweep(to_sorted, no_exact, 6252 * 8, true,
                    "refusals moving an exact bitmap to sorted keys");
  expect(exact_sorting.threw[0] != 0 &&
             sorting.absorbed[0] > exact_sorting.absorbed[0],
         "spare words absorb refusals while sorting");
  expect(sorting.threw[1] != 0, "a second refusal while sorting");

  auto constexpr wide = static_cast<std::int64_t>(
      cugeo::geometry::cudf::detail::StreamedKeyDisjointness::kMaximumKeyRangeBits);
  auto const sorted =
      refusal_sweep({Keys{0, wide}, Keys{5, std::nullopt, wide},
                     Keys{6, std::nullopt, 5}},
                    resource, none, false, "refusals among sorted keys");
  expect(sorted.threw[0] != 0, "sorted keys propagate refusals");

  // The exact bitmap over [0, 6400) (100 words) is refused, so two keys are
  // sorted; 120 more fill their range, and chunk 2, with the first NULL key,
  // returns them to a bitmap of 101 words. In the second stream a key below
  // that range arrives in a chunk too sparse to return the keys, and the
  // bitmap they return to spans 102 words.
  Keys filling;
  for (std::int64_t key = 1; key <= 120; ++key) filling.push_back(key);
  std::vector<Keys> const returning{Keys{0, 6399}, filling,
                                    Keys{std::nullopt, 6400, 5},
                                    Keys{std::nullopt, 7, 6400}};
  std::vector<Keys> const returning_below{Keys{0, 6399}, Keys{-64}, filling,
                                          Keys{std::nullopt, 6400, 5},
                                          Keys{std::nullopt, 7, -64}};
  RefusingResource no_bitmap{resource, 100 * 8, &refusals};
  for (auto const& chunks : {returning, returning_below}) {
    for (bool const release : {false, true}) {
      auto const recovery =
          refusal_sweep(chunks, no_bitmap, none, release,
                        "refusals returning sorted keys to a bitmap");
      expect(recovery.threw[0] != 0 && recovery.absorbed[0] != 0,
             "refusals around the return to a bitmap");
    }
  }
}

}

int main(int argc, char** argv)
{
  // An optional argument runs one certificate case alone; without one, every
  // case runs but the nightly ones.
  std::string_view constexpr cases[] = {
      "disjointness",   "reporting",       "cost_choice",
      "bitmap_growth",  "bitmap_recovery", "refused_growth",
      "spare_release",  "budget_recovery", "spare_refusal",
      "refused_retry",  "sort_refusal",    "failed_rollback",
      "recovery_rollback", "refusal_sweep", "membership",
      "row_ids"};
  // Cases the default run leaves to their own nightly entry.
  std::string_view constexpr nightly[] = {"refusal_sweep"};
  std::string_view const only = argc > 1 ? argv[1] : "";
  if (argc > 2 || (argc == 2 && std::find(std::begin(cases), std::end(cases),
                                          only) == std::end(cases))) {
    std::cerr << "usage: streamed_merge_test [case]\n";
    return 2;
  }
  std::size_t ran{};
  auto const run = [&](std::string_view name) {
    auto const selected =
        only.empty() ? std::find(std::begin(nightly), std::end(nightly),
                                 name) == std::end(nightly)
                     : only == name;
    ran += selected ? 1 : 0;
    return selected;
  };
  // Signed count merges fail closed at the Int64 boundary.
  expect(checked_signed_count_merge(kMaximumSignedCount - 1, 1, "merge") ==
             kMaximumSignedCount,
         "merge up to INT64_MAX");
  expect(checked_signed_count_merge(0, 0, "merge") == 0, "empty merge");
  for (auto const& [total, chunk] :
       {std::pair<std::uint64_t, std::uint64_t>{kMaximumSignedCount, 1},
        {1, kMaximumSignedCount},
        {kMaximumSignedCount + 1, 0},
        {0, kMaximumSignedCount + 1},
        {std::numeric_limits<std::uint64_t>::max(), 1}}) {
    bool rejected{};
    try {
      (void)checked_signed_count_merge(total, chunk, "merge");
    } catch (StatusError const& error) {
      rejected = error.status() == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE &&
                 std::string_view{error.what()} == "bigint out of range: merge";
    }
    expect(rejected, "merge beyond INT64_MAX is bigint out of range");
  }
  // A COUNT result is PostgreSQL's bigint: above INT64_MAX it is the
  // value-domain error, never a resource refusal a caller would retry.
  expect(signed_count(kMaximumSignedCount, "count") == INT64_MAX, "count INT64_MAX");
  for (auto const count : {kMaximumSignedCount + 1, std::numeric_limits<std::uint64_t>::max()}) {
    bool rejected{};
    try {
      (void)signed_count(count, "count");
    } catch (StatusError const& error) {
      rejected = error.status() == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE &&
                 std::string_view{error.what()} == "bigint out of range: count";
    }
    expect(rejected, "count beyond INT64_MAX is bigint out of range");
  }

  rmm::mr::cuda_memory_resource resource;
  if (run("disjointness")) key_disjointness(resource);
  if (run("reporting")) key_reporting(resource);
  if (run("cost_choice")) key_cost_choice(resource);
  if (run("bitmap_growth")) key_bitmap_growth(resource);
  if (run("bitmap_recovery")) key_bitmap_recovery(resource);
  if (run("refused_growth")) key_refused_growth(resource);
  if (run("spare_release")) key_spare_release(resource);
  if (run("budget_recovery")) key_budget_recovery(resource);
  if (run("spare_refusal")) key_spare_refusal(resource);
  if (run("refused_retry")) key_refused_retry(resource);
  if (run("sort_refusal")) key_sort_refusal(resource);
  if (run("failed_rollback")) key_failed_rollback(resource);
  if (run("recovery_rollback")) key_recovery_rollback(resource);
  if (run("refusal_sweep")) key_refusal_sweep(resource);
  if (run("membership")) key_membership(resource);
  if (run("row_ids")) key_row_ids(resource);
  expect(ran == (only.empty() ? std::size(cases) - std::size(nightly) : 1),
         "every selected case ran");
  std::cout << "streamed_merge_test: ok\n";
  return 0;
}

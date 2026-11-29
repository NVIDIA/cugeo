// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "streamed_key_disjointness.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"

#include <cub/device/device_for.cuh>
#include <cub/device/device_merge.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cudf/column/column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/error.hpp>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/utility>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <new>
#include <optional>

#ifdef CUB_DETAIL_DEBUG_ENABLE_SYNC
#error "CUB_DETAIL_DEBUG_ENABLE_SYNC changes asynchronous query execution semantics"
#endif

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr unsigned kThreads = 256;

// Words of 64 keys in the Int64 domain, numbered from INT64_MIN.
constexpr std::uint64_t kSignBit = std::uint64_t{1} << 63;
constexpr std::uint64_t kLastWord =
    std::numeric_limits<std::uint64_t>::max() / 64;

std::uint64_t word_of(std::int64_t key)
{
  return (static_cast<std::uint64_t>(key) ^ kSignBit) / 64;
}

std::int64_t first_key_of(std::uint64_t word)
{
  return static_cast<std::int64_t>((word * 64) ^ kSignBit);
}

unsigned blocks(std::uint64_t rows)
{
  return static_cast<unsigned>(
      std::min<std::uint64_t>((rows + kThreads - 1) / kThreads, 65535));
}

// (min, max) of the non-NULL keys; a NULL row contributes the identity pair.
struct KeyBounds final {
  std::int64_t const* keys{};
  ::cudf::bitmask_type const* mask{};
  ::cudf::size_type offset{};
  __device__ ::cuda::std::pair<std::int64_t, std::int64_t> operator()(
      ::cudf::size_type row) const
  {
    if (mask != nullptr && !::cudf::bit_is_set(mask, offset + row)) {
      return {::cuda::std::numeric_limits<std::int64_t>::max(),
              ::cuda::std::numeric_limits<std::int64_t>::min()};
    }
    return {keys[row], keys[row]};
  }
};

struct MergeBounds final {
  __device__ ::cuda::std::pair<std::int64_t, std::int64_t> operator()(
      ::cuda::std::pair<std::int64_t, std::int64_t> const& left,
      ::cuda::std::pair<std::int64_t, std::int64_t> const& right) const
  {
    return {left.first < right.first ? left.first : right.first,
            left.second > right.second ? left.second : right.second};
  }
};

// Phase one reads only earlier chunks' bits, so a key repeated inside this
// chunk is not a conflict; phase two records this chunk's keys. A reporting
// probe flags every row (NULL rows 0) instead of raising the conflict.
template <bool Record>
__global__ void visit_keys(std::int64_t const* keys,
                           ::cudf::bitmask_type const* mask,
                           ::cudf::size_type offset, ::cudf::size_type rows,
                           std::int64_t base, unsigned long long* bits,
                           unsigned* conflict, std::uint8_t* flags)
{
  auto const stride = static_cast<::cudf::size_type>(gridDim.x * blockDim.x);
  for (auto row = static_cast<::cudf::size_type>(blockIdx.x * blockDim.x +
                                               threadIdx.x);
       row < rows; row += stride) {
    if (mask != nullptr && !::cudf::bit_is_set(mask, offset + row)) {
      if (flags != nullptr) flags[row] = 0;
      continue;
    }
    auto const bit = static_cast<std::uint64_t>(keys[row]) -
                     static_cast<std::uint64_t>(base);
    auto const word = 1ULL << (bit % 64);
    if constexpr (Record) {
      atomicOr(bits + bit / 64, word);
    } else {
      auto const seen = (bits[bit / 64] & word) != 0;
      if (flags != nullptr) {
        flags[row] = seen ? 1 : 0;
      } else if (seen) {
        atomicExch(conflict, 1U);
      }
    }
  }
}

// Sets the bit of each sorted key; keys sharing a word race, hence atomicOr.
struct RecordKey final {
  std::int64_t base{};
  unsigned long long* bits{};
  __device__ void operator()(std::int64_t key) const
  {
    auto const bit = static_cast<std::uint64_t>(key) -
                     static_cast<std::uint64_t>(base);
    atomicOr(bits + bit / 64, 1ULL << (bit % 64));
  }
};

struct BitSet final {
  unsigned long long const* bits{};
  __device__ bool operator()(std::uint64_t bit) const
  {
    return (bits[bit / 64] >> (bit % 64)) & 1ULL;
  }
};

struct WordPopulation final {
  __device__ std::uint64_t operator()(unsigned long long word) const
  {
    return static_cast<std::uint64_t>(__popcll(word));
  }
};

struct RowValid final {
  ::cudf::bitmask_type const* mask{};
  ::cudf::size_type offset{};
  __device__ bool operator()(::cudf::size_type row) const
  {
    return mask == nullptr || ::cudf::bit_is_set(mask, offset + row);
  }
};

// Recorded bit positions become keys: base + position, ascending.
__global__ void rebase_keys(std::uint64_t* keys, std::uint64_t count,
                            std::int64_t base)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index < count) {
    keys[index] += static_cast<std::uint64_t>(base);
  }
}

// Flags any chunk key (sorted) already present in the recorded sorted keys:
// per key into flags when given, otherwise into the conflict scalar.
__global__ void probe_sorted_keys(std::int64_t const* fresh,
                                  std::uint64_t fresh_count,
                                  std::int64_t const* recorded,
                                  std::uint64_t recorded_count,
                                  unsigned* conflict, std::uint8_t* flags)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index >= fresh_count) return;
  auto const key = fresh[index];
  std::uint64_t first{};
  auto count = recorded_count;
  while (count > 0) {
    auto const half = count / 2;
    if (recorded[first + half] < key) {
      first += half + 1;
      count -= half + 1;
    } else {
      count = half;
    }
  }
  auto const seen = first < recorded_count && recorded[first] == key;
  if (flags != nullptr) {
    flags[index] = seen ? 1 : 0;
  } else if (seen) {
    atomicExch(conflict, 1U);
  }
}

unsigned wide_blocks(std::uint64_t rows)
{
  return static_cast<unsigned>((rows + kThreads - 1) / kThreads);
}

std::uint64_t read_count(void const* device, ::cuda::stream_ref stream,
                         char const* subject)
{
  std::uint64_t value{};
  require_cuda(cudaMemcpyAsync(&value, device, sizeof(value),
                               cudaMemcpyDeviceToHost, stream.get()),
               subject);
  require_cuda(cudaStreamSynchronize(stream.get()), subject);
  return value;
}

// The distinct flagged keys, ascending. `sorted` states that the input keys
// are already ascending, so only the duplicates need removing.
rmm::device_uvector<std::int64_t> distinct_flagged_keys(
    std::int64_t const* keys, std::uint8_t const* flags, std::uint64_t rows,
    bool sorted, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  rmm::device_buffer count{sizeof(std::uint64_t), stream, resource};
  auto* device_count = static_cast<std::uint64_t*>(count.data());
  rmm::device_uvector<std::int64_t> selected(rows, stream, resource);
  std::size_t bytes{};
  require_cuda(cub::DeviceSelect::Flagged(nullptr, bytes, keys, flags,
                                          selected.data(), device_count,
                                          static_cast<std::int64_t>(rows),
                                          stream.get()),
               "size repeated key selection");
  {
    rmm::device_buffer temporary{bytes, stream, resource};
    require_cuda(cub::DeviceSelect::Flagged(temporary.data(), bytes, keys,
                                            flags, selected.data(),
                                            device_count,
                                            static_cast<std::int64_t>(rows),
                                            stream.get()),
                 "select repeated keys");
  }
  auto const repeated =
      read_count(device_count, stream, "read repeated key count");
  rmm::device_uvector<std::int64_t> distinct(repeated, stream, resource);
  if (repeated == 0) return distinct;
  auto const* ascending = selected.data();
  rmm::device_uvector<std::int64_t> ordered(sorted ? 0 : repeated, stream,
                                            resource);
  if (!sorted) {
    bytes = 0;
    require_cuda(cub::DeviceRadixSort::SortKeys(
                     nullptr, bytes, selected.data(), ordered.data(),
                     static_cast<std::int64_t>(repeated), 0, 64,
                     stream.get()),
                 "size repeated key sort");
    rmm::device_buffer temporary{bytes, stream, resource};
    require_cuda(cub::DeviceRadixSort::SortKeys(
                     temporary.data(), bytes, selected.data(), ordered.data(),
                     static_cast<std::int64_t>(repeated), 0, 64,
                     stream.get()),
                 "sort repeated keys");
    ascending = ordered.data();
  }
  bytes = 0;
  require_cuda(cub::DeviceSelect::Unique(nullptr, bytes, ascending,
                                         distinct.data(), device_count,
                                         static_cast<std::int64_t>(repeated),
                                         stream.get()),
               "size distinct repeated keys");
  {
    rmm::device_buffer temporary{bytes, stream, resource};
    require_cuda(cub::DeviceSelect::Unique(temporary.data(), bytes, ascending,
                                           distinct.data(), device_count,
                                           static_cast<std::int64_t>(repeated),
                                           stream.get()),
                 "select distinct repeated keys");
  }
  distinct.resize(read_count(device_count, stream, "read distinct repeats"),
                  stream);
  return distinct;
}

// Whether `error` is a resource refusing an allocation. RMM reports CUDA
// errors other than out-of-memory as rmm::bad_alloc, which is not one.
bool refused(std::bad_alloc const& error)
{
  return dynamic_cast<rmm::out_of_memory const*>(&error) != nullptr ||
         dynamic_cast<rmm::bad_alloc const*>(&error) == nullptr;
}

// The buffer, or nothing when the resource refuses it.
std::optional<rmm::device_buffer> try_allocate(
    std::uint64_t bytes, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  try {
    return rmm::device_buffer{bytes, stream, resource};
  } catch (std::bad_alloc const& error) {
    if (!refused(error)) throw;
    return std::nullopt;
  }
}

}

std::uint64_t StreamedKeyDisjointness::bitmap_bit_limit(
    std::uint64_t keys_seen) noexcept
{
  auto const by_keys = keys_seen <= kMaximumKeyRangeBits / kBitmapBitsPerKey
                           ? keys_seen * kBitmapBitsPerKey
                           : kMaximumKeyRangeBits;
  return std::min(std::max(by_keys, kMinimumBitmapBits + 1),
                  kMaximumKeyRangeBits);
}

bool StreamedKeyDisjointness::bitmap_affordable(std::uint64_t span_bits,
                                                std::uint64_t keys_seen) noexcept
{
  return span_bits < bitmap_bit_limit(keys_seen);
}

StreamedKeyDisjointness::StreamedKeyDisjointness(
    rmm::device_async_resource_ref resource)
    : resource_(resource)
{
}

void StreamedKeyDisjointness::add_chunk(::cudf::column_view const& keys,
                                        ::cuda::stream_ref stream)
{
  add(keys, stream, nullptr);
}

ChunkDuplicates StreamedKeyDisjointness::add_chunk_reporting(
    ::cudf::column_view const& keys, ::cuda::stream_ref stream)
{
  ChunkDuplicates report{
      rmm::device_uvector<std::int64_t>{0, stream, resource_}, false};
  add(keys, stream, &report);
  return report;
}

void StreamedKeyDisjointness::add(::cudf::column_view const& keys,
                                  ::cuda::stream_ref stream,
                                  ChunkDuplicates* report)
{
  auto const null_seen = null_seen_;
  auto const keys_seen = keys_seen_;
  std::pair<std::int64_t, std::int64_t> prior{lowest_, highest_};
  auto const recorded = words_ != 0 || sorted_mode_;
  // Puts back the counters and the bounds of the keys recorded before the
  // chunk. Storage the call grew then holds only earlier keys, so its extra
  // words are spare; storage holding no recorded key at all is freed.
  // Returns the bytes freed.
  auto const restore = [&]() -> std::uint64_t {
    null_seen_ = null_seen;
    keys_seen_ = keys_seen;
    lowest_ = prior.first;
    highest_ = prior.second;
    if (recorded) return 0;
    auto const freed = bits_.size() + sorted_.size();
    bits_ = rmm::device_buffer{0, stream, resource_};
    sorted_ = rmm::device_buffer{0, stream, resource_};
    base_ = 0;
    words_ = 0;
    sorted_count_ = 0;
    sorted_mode_ = false;
    return freed;
  };
  try {
    add_once(keys, stream, report, true, prior);
    return;
  } catch (std::bad_alloc const& error) {
    auto freed = restore();
    if (!refused(error)) throw;
    // Every allocation precedes the chunk's record, and each buffer it
    // replaces is swapped in complete, so the keys recorded are intact here.
    freed += release_spare(stream);
    if (freed == 0) throw;
  } catch (...) {
    static_cast<void>(restore());
    throw;
  }
  if (report != nullptr) {
    report->keys = rmm::device_uvector<std::int64_t>{0, stream, resource_};
    report->null_repeated = false;
  }
  try {
    add_once(keys, stream, report, false, prior);
  } catch (...) {
    static_cast<void>(restore());
    throw;
  }
}

void StreamedKeyDisjointness::add_once(
    ::cudf::column_view const& keys, ::cuda::stream_ref stream,
    ChunkDuplicates* report, bool spare,
    std::pair<std::int64_t, std::int64_t>& prior)
{
  if (keys.type().id() != ::cudf::type_id::INT64 || keys.offset() < 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "streamed group key disjointness");
  }
  if (keys.null_count() != 0) {
    if (null_seen_) {
      if (report == nullptr) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                          "streamed input chunks share the NULL group key");
      }
      report->null_repeated = true;
    }
    null_seen_ = true;
  }
  auto const rows = keys.size();
  if (rows - keys.null_count() == 0) return;
  keys_seen_ += static_cast<std::uint64_t>(rows - keys.null_count());
  if (sorted_mode_) {
    // A chunk only widens the sorted keys' range, which lowest_ and highest_
    // lie within: when that already spans more words than there are sorted
    // keys, or more than the cost bound allows, the chunk cannot return them
    // to a bitmap and needs no bounds.
    auto const first_word = word_of(lowest_);
    auto const span = static_cast<std::uint64_t>(highest_) -
                      static_cast<std::uint64_t>(first_key_of(first_word));
    if (word_of(highest_) - first_word + 1 > sorted_count_ ||
        !bitmap_affordable(span, keys_seen_)) {
      add_sorted_chunk(keys, stream, report);
      return;
    }
  }
  auto const* values = keys.data<std::int64_t>();
  auto const* mask = keys.nullable() ? keys.null_mask() : nullptr;

  using Bounds = ::cuda::std::pair<std::int64_t, std::int64_t>;
  rmm::device_buffer device_bounds{sizeof(Bounds), stream, resource_};
  auto const input = thrust::make_transform_iterator(
      thrust::make_counting_iterator(::cudf::size_type{0}),
      KeyBounds{values, mask, keys.offset()});
  Bounds const identity{std::numeric_limits<std::int64_t>::max(),
                        std::numeric_limits<std::int64_t>::min()};
  std::size_t bytes{};
  require_cuda(cub::DeviceReduce::Reduce(nullptr, bytes, input,
                                         static_cast<Bounds*>(device_bounds.data()),
                                         rows, MergeBounds{}, identity,
                                         stream.get()),
               "size streamed key bounds");
  {
    rmm::device_buffer temporary{bytes, stream, resource_};
    require_cuda(cub::DeviceReduce::Reduce(temporary.data(), bytes, input,
                                           static_cast<Bounds*>(device_bounds.data()),
                                           rows, MergeBounds{}, identity,
                                           stream.get()),
                 "reduce streamed key bounds");
  }
  Bounds bounds{};
  require_cuda(cudaMemcpyAsync(&bounds, device_bounds.data(), sizeof(bounds),
                               cudaMemcpyDeviceToHost, stream.get()),
               "read streamed key bounds");
  Bounds recorded{lowest_, highest_};
  if (sorted_mode_ && sorted_count_ != 0) {
    auto const* sorted = static_cast<std::int64_t const*>(sorted_.data());
    require_cuda(cudaMemcpyAsync(&recorded.first, sorted, sizeof(std::int64_t),
                                 cudaMemcpyDeviceToHost, stream.get()),
                 "read lowest sorted key");
    require_cuda(cudaMemcpyAsync(&recorded.second, sorted + sorted_count_ - 1,
                                 sizeof(std::int64_t), cudaMemcpyDeviceToHost,
                                 stream.get()),
                 "read highest sorted key");
  }
  require_cuda(cudaStreamSynchronize(stream.get()),
               "synchronize streamed key bounds");
  // A bitmap recovered below outlives a failed call, so the bounds the call
  // puts back must cover every sorted key, not a range within them.
  if (sorted_mode_ && sorted_count_ != 0) {
    prior = {recorded.first, recorded.second};
  }

  // The 64-aligned range covering every key seen, and whether a bitmap over
  // it is affordable.
  auto const bounded = words_ != 0 || sorted_mode_;
  auto const low =
      bounded ? std::min(bounds.first, recorded.first) : bounds.first;
  auto const high =
      bounded ? std::max(bounds.second, recorded.second) : bounds.second;
  auto const first_word = word_of(low);
  auto const last_word = word_of(high);
  auto const span = static_cast<std::uint64_t>(high) -
                    static_cast<std::uint64_t>(first_key_of(first_word));
  auto const affordable = bitmap_affordable(span, keys_seen_);
  auto const add_sorted = [&] {
    lowest_ = low;
    highest_ = high;
    add_sorted_chunk(keys, stream, report);
  };
  if (sorted_mode_) {
    if (!affordable || !recover_bitmap(first_word, last_word, stream)) {
      add_sorted();
      return;
    }
  } else if (!affordable || !cover(first_word, last_word, spare, stream)) {
    sort_recorded_keys(stream);
    add_sorted();
    return;
  }
  lowest_ = low;
  highest_ = high;

  auto* bits = static_cast<unsigned long long*>(bits_.data());
  if (report != nullptr) {
    rmm::device_uvector<std::uint8_t> flags(static_cast<std::size_t>(rows),
                                            stream, resource_);
    visit_keys<false><<<blocks(rows), kThreads, 0, stream.get()>>>(
        values, mask, keys.offset(), rows, base_, bits, nullptr,
        flags.data());
    require_cuda(cudaGetLastError(), "launch streamed key probe");
    report->keys = distinct_flagged_keys(
        values, flags.data(), static_cast<std::uint64_t>(rows), false, stream,
        resource_);
  } else {
    rmm::device_buffer conflict{sizeof(unsigned), stream, resource_};
    require_cuda(cudaMemsetAsync(conflict.data(), 0, conflict.size(),
                                 stream.get()),
                 "initialize streamed key conflict");
    visit_keys<false><<<blocks(rows), kThreads, 0, stream.get()>>>(
        values, mask, keys.offset(), rows, base_, bits,
        static_cast<unsigned*>(conflict.data()), nullptr);
    require_cuda(cudaGetLastError(), "launch streamed key check");
    unsigned shared{};
    require_cuda(cudaMemcpyAsync(&shared, conflict.data(), sizeof(shared),
                                 cudaMemcpyDeviceToHost, stream.get()),
                 "read streamed key conflict");
    require_cuda(cudaStreamSynchronize(stream.get()),
                 "synchronize streamed key conflict");
    if (shared != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "streamed input chunks share a group key");
    }
  }
  visit_keys<true><<<blocks(rows), kThreads, 0, stream.get()>>>(
      values, mask, keys.offset(), rows, base_, bits, nullptr, nullptr);
  require_cuda(cudaGetLastError(), "launch streamed key record");
}

bool StreamedKeyDisjointness::cover(std::uint64_t first_word,
                                    std::uint64_t last_word, bool spare,
                                    ::cuda::stream_ref stream)
{
  auto const base_word = word_of(base_);
  if (first_word >= base_word && last_word - base_word < words_) return true;
  // The first bitmap is exact. A grown one spans at most twice the words the
  // keys span, within the cost bound, the spare split between both sides and
  // clamped to the Int64 domain. Unless the cost bound caps the spare, the
  // keys' range grows by at least half before the next reallocation, so
  // reallocations after the first are logarithmically many in it.
  auto const required = last_word - first_word + 1;
  auto const spare_words =
      spare && words_ != 0
          ? std::max(required, std::min(required * 2,
                                        bitmap_bit_limit(keys_seen_) / 64)) -
                required
          : 0;
  auto below = std::min(spare_words / 2, first_word);
  auto const above = std::min(spare_words - below, kLastWord - last_word);
  below = std::min(spare_words - above, first_word);
  auto grown =
      try_allocate((required + below + above) * sizeof(unsigned long long),
                   stream, resource_);
  if (!grown.has_value() && below + above != 0) {
    below = 0;
    grown = try_allocate(required * sizeof(unsigned long long), stream,
                         resource_);
  }
  if (!grown.has_value()) return false;
  require_cuda(cudaMemsetAsync(grown->data(), 0, grown->size(), stream.get()),
               "initialize streamed key bitmap");
  auto const grown_word = first_word - below;
  if (words_ != 0) {
    // Only the words holding recorded keys move; the rest are zero.
    auto const kept_word = word_of(lowest_);
    auto const kept_words = word_of(highest_) - kept_word + 1;
    require_cuda(
        cudaMemcpyAsync(
            static_cast<unsigned long long*>(grown->data()) +
                (kept_word - grown_word),
            static_cast<unsigned long long const*>(bits_.data()) +
                (kept_word - base_word),
            kept_words * sizeof(unsigned long long), cudaMemcpyDeviceToDevice,
            stream.get()),
        "grow streamed key bitmap");
  }
  words_ = grown->size() / sizeof(unsigned long long);
  bits_ = std::move(*grown);
  base_ = first_key_of(grown_word);
  return true;
}

bool StreamedKeyDisjointness::recover_bitmap(std::uint64_t first_word,
                                             std::uint64_t last_word,
                                             ::cuda::stream_ref stream)
{
  auto const words = last_word - first_word + 1;
  if (words > sorted_count_) return false;
  auto recovered =
      try_allocate(words * sizeof(unsigned long long), stream, resource_);
  if (!recovered.has_value()) return false;
  require_cuda(cudaMemsetAsync(recovered->data(), 0, recovered->size(),
                               stream.get()),
               "initialize recovered key bitmap");
  auto const base = first_key_of(first_word);
  require_cuda(cub::DeviceFor::ForEachN(
                   static_cast<std::int64_t const*>(sorted_.data()),
                   static_cast<std::int64_t>(sorted_count_),
                   RecordKey{base,
                             static_cast<unsigned long long*>(recovered->data())},
                   stream.get()),
               "record sorted keys in the bitmap");
  bits_ = std::move(*recovered);
  base_ = base;
  words_ = words;
  sorted_ = rmm::device_buffer{0, stream, resource_};
  sorted_count_ = 0;
  sorted_mode_ = false;
  return true;
}

std::uint64_t StreamedKeyDisjointness::release_spare(::cuda::stream_ref stream)
{
  if (words_ == 0) return 0;
  auto const first_word = word_of(lowest_);
  auto const words = word_of(highest_) - first_word + 1;
  if (words == words_) return 0;
  auto exact =
      try_allocate(words * sizeof(unsigned long long), stream, resource_);
  if (!exact.has_value()) return 0;
  require_cuda(
      cudaMemcpyAsync(exact->data(),
                      static_cast<unsigned long long const*>(bits_.data()) +
                          (first_word - word_of(base_)),
                      exact->size(), cudaMemcpyDeviceToDevice, stream.get()),
      "trim streamed key bitmap");
  auto const released = bits_.size() - exact->size();
  bits_ = std::move(*exact);
  base_ = first_key_of(first_word);
  words_ = words;
  return released;
}

// Moves the bitmap's recorded keys into an ascending sorted key array.
void StreamedKeyDisjointness::sort_recorded_keys(::cuda::stream_ref stream)
{
  if (words_ == 0) {
    sorted_mode_ = true;
    return;
  }
  // Only the words between the recorded bounds hold keys; spare words are
  // zero.
  auto const first_word = word_of(lowest_);
  auto const words = word_of(highest_) - first_word + 1;
  auto const* bits = static_cast<unsigned long long const*>(bits_.data()) +
                     (first_word - word_of(base_));
  rmm::device_buffer count{sizeof(std::uint64_t), stream, resource_};
  auto* device_count = static_cast<std::uint64_t*>(count.data());
  auto const populations = thrust::make_transform_iterator(bits, WordPopulation{});
  std::size_t bytes{};
  require_cuda(cub::DeviceReduce::Sum(nullptr, bytes, populations, device_count,
                                      static_cast<std::int64_t>(words),
                                      stream.get()),
               "size recorded key count");
  {
    rmm::device_buffer temporary{bytes, stream, resource_};
    require_cuda(cub::DeviceReduce::Sum(temporary.data(), bytes, populations,
                                        device_count,
                                        static_cast<std::int64_t>(words),
                                        stream.get()),
                 "count recorded keys");
  }
  auto const recorded = read_count(device_count, stream, "read recorded keys");
  rmm::device_buffer sorted{recorded * sizeof(std::int64_t), stream,
                            resource_};
  auto const positions = thrust::make_counting_iterator(std::uint64_t{0});
  auto const range = static_cast<std::int64_t>(words * 64);
  bytes = 0;
  require_cuda(cub::DeviceSelect::If(nullptr, bytes, positions,
                                     static_cast<std::uint64_t*>(sorted.data()),
                                     device_count, range, BitSet{bits},
                                     stream.get()),
               "size recorded key selection");
  {
    rmm::device_buffer temporary{bytes, stream, resource_};
    require_cuda(cub::DeviceSelect::If(
                     temporary.data(), bytes, positions,
                     static_cast<std::uint64_t*>(sorted.data()), device_count,
                     range, BitSet{bits}, stream.get()),
                 "select recorded keys");
  }
  if (recorded != 0) {
    rebase_keys<<<wide_blocks(recorded), kThreads, 0, stream.get()>>>(
        static_cast<std::uint64_t*>(sorted.data()), recorded,
        first_key_of(first_word));
    require_cuda(cudaGetLastError(), "launch recorded key rebase");
  }
  sorted_ = std::move(sorted);
  sorted_count_ = recorded;
  bits_ = rmm::device_buffer{0, stream, resource_};
  words_ = 0;
  sorted_mode_ = true;
}

// Sorts one chunk's non-NULL keys, rejects (or reports) any key already
// recorded, and merges the chunk into the recorded keys. Keys may repeat
// inside a chunk.
void StreamedKeyDisjointness::add_sorted_chunk(::cudf::column_view const& keys,
                                               ::cuda::stream_ref stream,
                                               ChunkDuplicates* report)
{
  auto const rows = static_cast<std::uint64_t>(keys.size());
  auto const* values = keys.data<std::int64_t>();
  auto const* mask = keys.nullable() ? keys.null_mask() : nullptr;
  rmm::device_buffer count{sizeof(std::uint64_t), stream, resource_};
  auto* device_count = static_cast<std::uint64_t*>(count.data());
  rmm::device_buffer valid{mask != nullptr ? rows * sizeof(std::int64_t) : 0,
                          stream, resource_};
  auto* valid_keys = static_cast<std::int64_t*>(valid.data());
  auto fresh_count = rows;
  std::int64_t const* unsorted = values;
  if (mask != nullptr) {
    auto const flags = thrust::make_transform_iterator(
        thrust::make_counting_iterator(::cudf::size_type{0}),
        RowValid{mask, keys.offset()});
    std::size_t bytes{};
    require_cuda(cub::DeviceSelect::Flagged(nullptr, bytes, values, flags,
                                            valid_keys, device_count,
                                            static_cast<std::int64_t>(rows),
                                            stream.get()),
                 "size valid chunk keys");
    rmm::device_buffer temporary{bytes, stream, resource_};
    require_cuda(cub::DeviceSelect::Flagged(temporary.data(), bytes, values,
                                            flags, valid_keys, device_count,
                                            static_cast<std::int64_t>(rows),
                                            stream.get()),
                 "select valid chunk keys");
    fresh_count = read_count(device_count, stream, "read valid chunk keys");
    unsorted = valid_keys;
  }
  rmm::device_buffer fresh{fresh_count * sizeof(std::int64_t), stream,
                           resource_};
  auto* fresh_keys = static_cast<std::int64_t*>(fresh.data());
  std::size_t bytes{};
  require_cuda(cub::DeviceRadixSort::SortKeys(
                   nullptr, bytes, unsorted, fresh_keys,
                   static_cast<std::int64_t>(fresh_count), 0, 64,
                   stream.get()),
               "size chunk key sort");
  {
    rmm::device_buffer temporary{bytes, stream, resource_};
    require_cuda(cub::DeviceRadixSort::SortKeys(
                     temporary.data(), bytes, unsorted, fresh_keys,
                     static_cast<std::int64_t>(fresh_count), 0, 64,
                     stream.get()),
                 "sort chunk keys");
  }
  valid = rmm::device_buffer{0, stream, resource_};

  auto const* recorded = static_cast<std::int64_t const*>(sorted_.data());
  if (sorted_count_ != 0 && fresh_count != 0 && report != nullptr) {
    rmm::device_uvector<std::uint8_t> flags(fresh_count, stream, resource_);
    probe_sorted_keys<<<wide_blocks(fresh_count), kThreads, 0,
                        stream.get()>>>(fresh_keys, fresh_count, recorded,
                                        sorted_count_, nullptr, flags.data());
    require_cuda(cudaGetLastError(), "launch sorted key probe");
    report->keys = distinct_flagged_keys(fresh_keys, flags.data(),
                                         fresh_count, true, stream, resource_);
  } else if (sorted_count_ != 0 && fresh_count != 0) {
    rmm::device_buffer conflict{sizeof(unsigned), stream, resource_};
    require_cuda(cudaMemsetAsync(conflict.data(), 0, conflict.size(),
                                 stream.get()),
                 "initialize sorted key conflict");
    probe_sorted_keys<<<wide_blocks(fresh_count), kThreads, 0,
                        stream.get()>>>(fresh_keys, fresh_count, recorded,
                                        sorted_count_,
                                        static_cast<unsigned*>(conflict.data()),
                                        nullptr);
    require_cuda(cudaGetLastError(), "launch sorted key probe");
    unsigned shared{};
    require_cuda(cudaMemcpyAsync(&shared, conflict.data(), sizeof(shared),
                                 cudaMemcpyDeviceToHost, stream.get()),
                 "read sorted key conflict");
    require_cuda(cudaStreamSynchronize(stream.get()),
                 "synchronize sorted key conflict");
    if (shared != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "streamed input chunks share a group key");
    }
  }

  auto const merged_count = sorted_count_ + fresh_count;
  rmm::device_buffer merged{merged_count * sizeof(std::int64_t), stream,
                            resource_};
  bytes = 0;
  require_cuda(cub::DeviceMerge::MergeKeys(
                   nullptr, bytes, recorded,
                   static_cast<std::int64_t>(sorted_count_), fresh_keys,
                   static_cast<std::int64_t>(fresh_count),
                   static_cast<std::int64_t*>(merged.data()),
                   ::cuda::std::less<std::int64_t>{}, stream.get()),
               "size sorted key merge");
  {
    rmm::device_buffer temporary{bytes, stream, resource_};
    require_cuda(cub::DeviceMerge::MergeKeys(
                     temporary.data(), bytes, recorded,
                     static_cast<std::int64_t>(sorted_count_), fresh_keys,
                     static_cast<std::int64_t>(fresh_count),
                     static_cast<std::int64_t*>(merged.data()),
                     ::cuda::std::less<std::int64_t>{}, stream.get()),
                 "merge sorted keys");
  }
  sorted_ = std::move(merged);
  sorted_count_ = merged_count;
}

}

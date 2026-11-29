// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <utility>

namespace cudf {
class column_view;
}

namespace cugeo::geometry::cudf::detail {

// Certificate that no INT64 group key (NULL is one key) occurs in two streamed
// input chunks. A TopK over per-group aggregates merges exactly as the TopK of
// the chunk TopKs under this condition: each group then lies wholly in one
// chunk, so its chunk aggregate is its complete aggregate, and every group
// outside a chunk's TopK is outranked by that chunk's TopK contenders. Keys
// may repeat inside one chunk.
//
// Every key seen so far is one bit of a device bitmap over a 64-aligned range
// covering them, so the check is exact and independent of the order rows
// arrive in. The bitmap is kept while it is cheap for the keys it holds: at
// most kBitmapBitsPerKey bits per non-NULL key seen over the range the keys
// span (any range up to kMinimumBitmapBits), and below kMaximumKeyRangeBits.
// The first bitmap covers exactly the words its keys span. A chunk whose keys
// leave the bitmap allocates one over at most twice the words the keys span,
// the spare words split between both sides, unless the cost bound stops it
// or the device refuses the spare words; only words holding keys are copied,
// and release_spare() gives the spare words back.
// Keys spread wider than the cost bound (sparse keys, timestamps, hashed
// ids), or a bitmap the device cannot allocate, move the certificate to a
// sorted device array of the keys seen, 8 bytes per key, which each chunk
// probes and then merges into. The sorted keys return to a bitmap over
// their range once it is within the cost bound and no larger than the sorted
// array, so the return never needs more memory than the merge it replaces; a
// refused allocation keeps the sorted keys. Through add_chunk, a key
// repeated across chunks, or a second chunk carrying NULL keys, fails closed
// with CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH; add_chunk_reporting instead returns the
// repeated keys and keeps recording. Both answer the same in every mode: the
// mode changes cost only. A call that throws records nothing of its chunk:
// later reports stay exact, the key counters are as before the call, and the
// key bounds cover every key recorded before it. Storage it grew, or a bitmap
// it returned the sorted keys to, may remain, holding only earlier keys, with
// spare words that release_spare() returns; storage of a certificate that has
// recorded no key is freed. When the device refuses an allocation the chunk
// needs while spare words are held, the call releases them and retries the
// chunk once without spare words; a second refusal propagates.

// The keys of one chunk that an earlier chunk already recorded.
struct ChunkDuplicates final {
  // Sorted ascending, each key once; never contains NULL.
  rmm::device_uvector<std::int64_t> keys;
  // This chunk and an earlier one both carry a NULL key.
  bool null_repeated{};
};

class StreamedKeyDisjointness final {
 public:
  // Bitmap positions are signed CCCL item counts: a range of whole words
  // below this stays under 2^63.
  static constexpr std::uint64_t kMaximumKeyRangeBits =
      (std::uint64_t{1} << 63) - 64;
  // Bitmap bits per key seen (32 bytes, a small multiple of the sorted
  // array's 8) beyond which the sorted keys are cheaper.
  static constexpr std::uint64_t kBitmapBitsPerKey = 256;
  // A range this small (128 KiB of bitmap) is always a bitmap.
  static constexpr std::uint64_t kMinimumBitmapBits = std::uint64_t{1} << 20;

  // Whether a bitmap of `span_bits` is kept for `keys_seen` non-NULL keys.
  [[nodiscard]] static bool bitmap_affordable(std::uint64_t span_bits,
                                              std::uint64_t keys_seen) noexcept;

  explicit StreamedKeyDisjointness(rmm::device_async_resource_ref resource);

  void add_chunk(::cudf::column_view const& keys, ::cuda::stream_ref stream);

  // Probes the chunk against every earlier chunk, then records it
  // unconditionally, in either certificate mode. Keys repeated inside this
  // chunk alone are not reported. The returned keys use the certificate's
  // resource.
  [[nodiscard]] ChunkDuplicates add_chunk_reporting(
      ::cudf::column_view const& keys, ::cuda::stream_ref stream);

  // Reallocates the bitmap over the words between the lowest and highest
  // keys recorded and returns the device bytes released: 0 while the keys
  // are sorted, when no word is spare, or when the device refuses the exact
  // bitmap, which leaves the certificate as it was. Reports are unchanged.
  std::uint64_t release_spare(::cuda::stream_ref stream);

  // Bits currently covered by the bitmap, spare words included (zero while
  // the keys are sorted).
  [[nodiscard]] std::uint64_t range_bits() const noexcept
  {
    return words_ * 64;
  }

 private:
  // With report == nullptr a key repeated across chunks throws; otherwise
  // the repeats are written to *report. Retries a refused chunk once after
  // release_spare().
  void add(::cudf::column_view const& keys, ::cuda::stream_ref stream,
           ChunkDuplicates* report);
  // One attempt at add(); a bitmap it grows has spare words only when
  // `spare`. `prior` holds the bounds a failed call puts back; while the keys
  // are sorted, an attempt that may return them to a bitmap sets it to the
  // sorted keys' ends.
  void add_once(::cudf::column_view const& keys, ::cuda::stream_ref stream,
                ChunkDuplicates* report, bool spare,
                std::pair<std::int64_t, std::int64_t>& prior);
  // Spans narrower than this are a bitmap for `keys_seen` keys.
  [[nodiscard]] static std::uint64_t bitmap_bit_limit(
      std::uint64_t keys_seen) noexcept;
  // Makes the bitmap cover Int64 domain words [first_word, last_word] (word
  // w holds keys INT64_MIN + 64w onward): exactly when the certificate holds
  // no bitmap, otherwise with spare words only when `spare`. False when the
  // device refuses it.
  [[nodiscard]] bool cover(std::uint64_t first_word, std::uint64_t last_word,
                           bool spare, ::cuda::stream_ref stream);
  // Moves the sorted keys into a bitmap over [first_word, last_word] when it
  // is no larger than they are. False, keeping them, otherwise or when the
  // device refuses it.
  [[nodiscard]] bool recover_bitmap(std::uint64_t first_word,
                                    std::uint64_t last_word,
                                    ::cuda::stream_ref stream);
  void sort_recorded_keys(::cuda::stream_ref stream);
  void add_sorted_chunk(::cudf::column_view const& keys, ::cuda::stream_ref stream,
                        ChunkDuplicates* report);

  rmm::device_async_resource_ref resource_;
  rmm::device_buffer bits_;
  std::int64_t base_{};
  std::uint64_t words_{};
  // Bounds of the non-NULL keys recorded while words_ != 0; while
  // sorted_mode_, a range within them (the sorted keys' ends are their
  // bounds).
  std::int64_t lowest_{};
  std::int64_t highest_{};
  rmm::device_buffer sorted_;
  std::uint64_t sorted_count_{};
  // Non-NULL keys received (with repeats), an upper bound of the distinct.
  std::uint64_t keys_seen_{};
  bool sorted_mode_{};
  bool null_seen_{};
};

}

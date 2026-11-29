// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "api_boundary.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/column/column.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/table/table.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
class SpillStore;
}

namespace cugeo::geometry::cudf::detail::stage {

class ZeroingResource;

// The least range limit (and so finish batch, split threshold and spill
// blob basis), whatever the headroom reads: a transiently tiny reading must
// not cut the state into thousands of ranges finished one by one.
inline constexpr std::uint64_t kRangeBytesFloor = std::uint64_t{8} << 20;

class KeyedSpool final {
 private:
  struct Piece final {
    // The resource that allocated `packed`'s buffer, if it was not the
    // query's; declared first, so it outlives the buffer.
    std::shared_ptr<ZeroingResource> zeroing;
    std::unique_ptr<::cudf::table> table;  // resident, owned
    ::cudf::packed_columns packed;         // resident, packed; or spilled metadata
    ::cudf::table_view view;               // resident rows
    std::uint64_t rows{};
    std::uint64_t bytes{};
    std::uint64_t offset{};  // spilled: the blob's SpillStore offset
    // Tables added or put that the piece concatenates (a spill combines).
    std::uint64_t parts{1};
    bool spilled{};
  };

 public:
  // The deepest range (the radix bucket kernel's limit).
  static constexpr std::uint32_t kMaximumDepth = 16;

  // An owner's reduction bookkeeping for one range: the rows its last
  // reduction kept, the multiplier of its reduction threshold, the resident
  // pieces and bytes its last reduction left when it reduced the range in
  // slices (0 after any other), and the resident bytes its last reduction
  // left.
  struct Marks final {
    std::uint64_t held{};
    std::uint64_t backoff{1};
    std::uint64_t held_pieces{};
    std::uint64_t held_bytes{};
    std::uint64_t merged_bytes{};
  };
  // A take() limit: whole pieces while both hold (at least one piece).
  struct Batch final {
    std::uint64_t rows{};
    std::uint64_t bytes{};
  };
  // The Env::Hulls counters an owner's bounded reductions count in
  // (reduce_resident): reductions of one range past their batch, the
  // batches they reduced, and the batches left unreduced.
  struct Counters final {
    std::uint64_t Env::Hulls::* batched;
    std::uint64_t Env::Hulls::* batches;
    std::uint64_t Env::Hulls::* skipped;
  };

 private:
  struct Range final {
    std::vector<Piece> pieces;
    std::uint64_t rows{};
    std::uint64_t bytes{};
    std::uint64_t resident_rows{};
    std::uint64_t resident_bytes{};
    std::uint32_t depth{};
    std::uint64_t prefix{};
    Marks marks;
    std::uint64_t split_floor{};
  };

 public:
  explicit KeyedSpool(std::size_t key_count);
  KeyedSpool(KeyedSpool&&) noexcept;
  KeyedSpool& operator=(KeyedSpool&&) noexcept;
  ~KeyedSpool();

  [[nodiscard]] std::size_t key_count() const noexcept { return key_count_; }
  [[nodiscard]] std::size_t ranges() const noexcept { return ranges_.size(); }
  [[nodiscard]] std::uint32_t depth(std::size_t range) const noexcept {
    return ranges_[range].depth;
  }
  // The first hash of `range`, and the last.
  [[nodiscard]] std::uint64_t first_hash(std::size_t range) const noexcept;
  [[nodiscard]] std::uint64_t last_hash(std::size_t range) const noexcept;

  // Rows routed to their ranges by stage() and not yet held, as the pieces
  // hold() stores. Valid while the spool's ranges stay as they were (a split
  // that returns makes it stale; one that fails does not).
  class Staged final {
   public:
    Staged();
    Staged(Staged&&) noexcept;
    Staged& operator=(Staged&&) noexcept;
    ~Staged();

   private:
    friend class KeyedSpool;
    // One piece list per routed part, one piece per range; or, for a spool
    // of one range, one list of the one piece of all of `source_`'s rows,
    // whose table hold() moves in.
    std::vector<std::vector<Piece>> parts_;
    ::cudf::table const* source_{};
    std::uint64_t layout_{};
    bool staged_{};
    bool whole_{};
  };
  // Routes `rows` (resident) to the ranges, in halves when routing them at
  // once is refused memory (rmm::out_of_memory, or the spatial SDK's
  // capacity refusal, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED), builds every piece hold() stores
  // and reserves room for them in their ranges' piece lists. When routing
  // fails, or a host allocation fails, the spool's ranges, rows, bytes and
  // pieces are as they were (the reserved room may stay).
  [[nodiscard]] Staged stage(Env& env, ::cudf::table const& rows);
  // Holds staged rows: `rows` is the table stage() was given (whose storage
  // a whole piece takes over; routed pieces copied it). Allocates no device
  // or host memory; a range's counters change only after its piece is
  // stored. StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE), with nothing held, when
  // `staged` is stale or for another table, or a range lacks the room
  // stage() reserved.
  void hold(Staged&& staged, std::unique_ptr<::cudf::table>&& rows);
  // stage() then hold(). When routing fails the spool is as it was and
  // `rows` stays the caller's.
  void add(Env& env, std::unique_ptr<::cudf::table>&& rows);
  // Splits `range` into 2^k ranges k bits deeper (no deeper than
  // kMaximumDepth), in hash order; a keyless spool, or a range kMaximumDepth
  // deep, is left as it is. One piece at a time, each piece is read back
  // if spilled, routed, and replaced by its parts (spilled again if it was),
  // so only one piece is held twice on the device. A new range's marks
  // count its resident rows as held and keep the old back-off. A split that
  // fails (out of device memory, or the host store refuses) leaves the
  // spool's ranges, with their marks and split floors, and the rows and
  // resident rows of each as they were; the pieces it had routed stay in
  // the range as their parts, and the host bytes of a spilled piece it had
  // routed stay in the store, unreferenced.
  void split(Env& env, std::size_t range, std::uint32_t k);
  // split() of `range` in each of `spools` (the same ranges), one spool at a
  // time. When one fails, those split before it are merged back,
  // so every spool holds the ranges and rows it held, as split() leaves its
  // own.
  static void split(Env& env, std::vector<KeyedSpool*> const& spools, std::size_t range,
                    std::uint32_t k);

  // Rows and device bytes of a range (resident and spilled), and of all.
  [[nodiscard]] std::uint64_t rows(std::size_t range) const noexcept;
  [[nodiscard]] std::uint64_t bytes(std::size_t range) const noexcept;
  [[nodiscard]] std::uint64_t resident_rows(std::size_t range) const noexcept;
  [[nodiscard]] std::uint64_t resident_bytes(std::size_t range) const noexcept;
  [[nodiscard]] std::uint64_t rows() const noexcept;
  [[nodiscard]] std::uint64_t resident_bytes() const noexcept;
  [[nodiscard]] std::uint64_t resident_pieces(std::size_t range) const noexcept;
  [[nodiscard]] Marks& marks(std::size_t range) noexcept { return ranges_[range].marks; }
  // Bytes a range must pass before splitting it again is worth trying (a
  // split that left nearly every byte in one part sets it).
  [[nodiscard]] std::uint64_t split_floor(std::size_t range) const noexcept {
    return ranges_[range].split_floor;
  }
  void set_split_floor(std::size_t range, std::uint64_t bytes) noexcept {
    ranges_[range].split_floor = bytes;
  }

  // Replaces the resident rows of `ranges` (ascending) by `reduce` of them,
  // which must lie in ranges [ranges.front(), ranges.back()]. When `ranges`
  // is one range whose resident rows pass `batch` (rows, or bytes as the
  // range counts them), no table reduced passes `batch` (rows, or bytes_of):
  // the rows are copied in row slices of its pieces, in order
  // (copy_resident), and folded as fold() bounded by `batch` folds them; the
  // kept parts replace the rows, one piece each, unless they removed no row,
  // when the range is left as it was. A batch's copy whose
  // allocation the memory resource refuses (rmm::out_of_memory) is taken
  // again over half its rows. A batch that still passes
  // `batch` (a single row wider than it, which no slice can cut) is not
  // reduced: it stays as it is, a part of its own, counted in
  // `counters.skipped`. Otherwise the resident rows are reduced as one
  // table: their one piece, or the concatenation of their pieces, which
  // fits `batch` as the ranges count their bytes but can pass it by
  // bytes_of. A packed piece counts its packed buffer and an owned table its
  // bytes_of, so the concatenation passes the pieces' bytes by at most the
  // allocation alignment (rmm::CUDA_ALLOCATION_ALIGNMENT, 256 bytes) for
  // each of its buffers (a column's data and null mask, and its children's);
  // and by what ::cudf::concatenate adds: a column's null mask over every row
  // (a bit a row, at least 64 bytes) when one piece holds nulls and another
  // holds no mask, and 64-bit string offsets once the chars pass libcudf's
  // large-strings threshold. The rows stay held until the reduced rows are
  // routed: when device memory runs out (rmm::out_of_memory, or the spatial
  // SDK's capacity refusal, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED) the spool is as it was,
  // and nothing is returned. Counts `counters.batched` and
  // `counters.batches`. Returns the rows before and after; whether the rows
  // were reduced in slices; the most bytes one table `reduce` took held, as
  // the ranges count them unbatched and else bytes_of (`max_bytes`); and the
  // most bytes_of one table `reduce` took (`max_table_bytes`: of the
  // concatenation it reduced, or of the one piece it reduced as held).
  struct Reduction final {
    std::uint64_t before{};
    std::uint64_t after{};
    bool sliced{};
    std::uint64_t max_bytes{};
    std::uint64_t max_table_bytes{};
  };
  using Reduce = std::function<std::unique_ptr<::cudf::table>(Env&, ::cudf::table_view)>;
  [[nodiscard]] std::optional<Reduction> reduce_resident(
      Env& env, std::vector<std::size_t> const& ranges, Reduce const& reduce, Counters counters,
      Batch batch = {std::numeric_limits<std::uint64_t>::max(),
                     std::numeric_limits<std::uint64_t>::max()});
  // The device bytes `rows` counts as when held: its allocation, and the
  // allocation alignment for each of its buffers.
  [[nodiscard]] static std::uint64_t bytes_of(::cudf::table const& rows);
  // Rows that come in batches, folded into their reduction: `rows`, the
  // first batch, and each batch `next(room, more)` returns (at least one
  // row, and at most `room` unless that one row passes it; `more` reports
  // whether any remain) are reduced by `reduce`, which takes the table and
  // returns what it keeps of it, together with what it kept of the batches
  // before. Unbounded, a batch's room is at least what was kept (in rows, up
  // to half a column), so rows that barely reduce are re-reduced a
  // logarithmic number of times, and the result is one table. Bounded, a
  // batch's room is what the kept rows leave, and kept rows stand as a part
  // of their own when they leave less than half of it or when, with the
  // next batch, they would pass it; so no table handed to `reduce` passes
  // `batch` (rows, or bytes_of) unless it is a batch of a single row wider
  // than it, and kept rows never share a part with rows `reduce` did not
  // take. Returns the parts, the last one not yet reduced.
  template <class Next, class Fold>
  [[nodiscard]] static std::vector<std::unique_ptr<::cudf::table>> fold(
      Env& env, std::unique_ptr<::cudf::table> rows, bool more, Batch batch, bool bounded,
      Next&& next, Fold&& reduce) {
    constexpr auto kHalfColumn =
        static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max()) / 2;
    auto const passes = [](::cudf::table const& table, Batch limit) {
      return static_cast<std::uint64_t>(table.num_rows()) > limit.rows ||
             bytes_of(table) > limit.bytes;
    };
    std::vector<std::unique_ptr<::cudf::table>> parts;
    while (more) {
      auto kept = reduce(std::move(rows));
      auto room = batch;
      auto const kept_rows = static_cast<std::uint64_t>(kept->num_rows());
      if (!bounded) {
        room.rows = std::min(std::max(room.rows, kept_rows), kHalfColumn);
        room.bytes = std::max<std::uint64_t>(room.bytes, kept->alloc_size());
      } else if (auto const kept_bytes = bytes_of(*kept);
                 kept_bytes > batch.bytes / 2 || kept_rows > batch.rows / 2) {
        parts.push_back(std::move(kept));
      } else {
        room.rows -= kept_rows;
        room.bytes -= kept_bytes;
      }
      auto following = next(room, more);
      if (kept == nullptr) {
        rows = std::move(following);
        continue;
      }
      auto const concatenated = [&] {
        return ::cudf::concatenate(std::vector<::cudf::table_view>{kept->view(), following->view()},
                                 env.stream, env.mr);
      };
      if (!bounded) {
        rows = concatenated();
        continue;
      }
      // Kept rows and a batch that pass `batch` together would be left
      // unreduced, one part holding a key of each: they stay apart.
      std::unique_ptr<::cudf::table> both;
      if (!passes(*following, room)) both = concatenated();
      if (both == nullptr || passes(*both, batch)) {
        parts.push_back(std::move(kept));
        rows = std::move(following);
        continue;
      }
      rows = std::move(both);
    }
    parts.push_back(std::move(rows));
    return parts;
  }
  // Moves the resident rows of `range` to the host in blobs of about
  // `blob_bytes` at most: every resident piece is written before any leaves
  // the range. Returns the device bytes it freed. A spill that fails (out of
  // device memory, or the host store refuses) leaves the range as it was.
  std::uint64_t spill(Env& env, std::size_t range, std::uint64_t blob_bytes);
  // Pieces take() moved out of the spool, read back and concatenated, which
  // restore() puts back as they were (a spilled piece spilled again).
  class Taken final {
   public:
    Taken();
    Taken(Taken&&) noexcept;
    Taken& operator=(Taken&&) noexcept;
    ~Taken();

    // The rows of the last take (empty when there was none). Copies the
    // view's column vector on the host: throws std::bad_alloc when host
    // memory is exhausted.
    [[nodiscard]] ::cudf::table_view view() const { return view_; }
    [[nodiscard]] bool empty() const noexcept { return view_.num_columns() == 0; }
    // Rows of the range remain beyond the last take.
    [[nodiscard]] bool more() const noexcept { return more_; }
    // Added or put tables the last take concatenates.
    [[nodiscard]] std::size_t parts() const noexcept { return parts_; }
    // The rows of the last take owned without a copy: their concatenation,
    // or the one whole resident piece's table; nullptr (copy view()) for
    // one packed piece. Once it returns rows, nothing is left to restore.
    // Builds the view it keeps on the host before anything moves: throws
    // std::bad_alloc when host memory is exhausted, and the take is then as
    // it was, restorable.
    [[nodiscard]] std::unique_ptr<::cudf::table> release();
    // Whether release() returns rows.
    [[nodiscard]] bool releasable() const noexcept;
    // Keeps `next`'s pieces for restore() too, after this take's (its rows
    // are dropped).
    void absorb(Taken&& next);

   private:
    friend class KeyedSpool;
    struct Source final {
      std::size_t range{};
      Piece piece;
    };
    std::vector<Source> sources_;
    std::size_t last_{};  // sources_[last_, end) are the last take's
    std::unique_ptr<::cudf::table> concatenated_;
    ::cudf::table_view view_;
    std::size_t parts_{};
    bool more_{};
  };
  // Rows of ranges [first, last): whole pieces, in order, while `batch`
  // holds, and at least one; the spool no longer holds them until
  // restore(). Spilled pieces are read back and concatenated with the rest.
  [[nodiscard]] Taken take(Env& env, std::size_t first, std::size_t last, Batch batch);
  // As take(), as one owned table the spool no longer holds; nullptr when
  // there is none. `more` reports what remains and `pieces` how many added
  // or put tables the rows concatenate.
  [[nodiscard]] std::unique_ptr<::cudf::table> take(Env& env, std::size_t first, std::size_t last,
                                                  Batch batch, bool& more,
                                                  std::size_t* pieces = nullptr);
  // Puts what `taken` (and what it absorbed) moved out back at the front of
  // its ranges, in order. Allocates nothing: no piece has entered those
  // ranges since (their pieces' capacity still holds them).
  void restore(Taken&& taken) noexcept;

  // The hash (UINT64) of each row of `keys`, as ranges are cut from it.
  [[nodiscard]] static std::unique_ptr<::cudf::column> hashes(Env& env, ::cudf::table_view keys);

 private:
  // Stores `piece` in `range`, then counts its rows and bytes: a store that
  // fails to allocate leaves the range as it was.
  void hold(Range& range, Piece piece);
  // What a split changes of a range besides its pieces, and the spool's
  // depth and layout, for merging the split back.
  struct Shape final {
    std::uint32_t depth{};
    std::uint64_t prefix{};
    Marks marks;
    std::uint64_t split_floor{};
    std::uint32_t max_depth{};
    std::uint64_t layout{};
  };
  // split() of one spool, by k > 0.
  void split_range(Env& env, std::size_t range, std::uint32_t k);
  // Merges the 2^k ranges a split_range() of `range` made back into the
  // range `shape` describes, their pieces in order, so rows staged before
  // the split hold as they would have. Allocates nothing (the split
  // reserved the room).
  void unsplit(std::size_t range, std::uint32_t k, Shape const& shape) noexcept;
  // A resident piece of all of `rows`.
  [[nodiscard]] static Piece whole(std::unique_ptr<::cudf::table> rows);
  // A resident piece of all of `rows` that views them and does not own them
  // (whole() of the table moved in).
  [[nodiscard]] static Piece whole_view(::cudf::table const& rows);
  // `rows`, which all lie in ranges [first, last), as one piece per range.
  [[nodiscard]] std::vector<Piece> pieces(Env& env, std::size_t first, std::size_t last,
                                          std::unique_ptr<::cudf::table> rows) const;
  // Takes the resident pieces of `range` out of it.
  [[nodiscard]] std::vector<Piece> drop_resident(Range& range);
  // The resident rows of `ranges` left in place: `view` is the one resident
  // piece, or the concatenation `owned` holds; `bytes` is the piece's bytes
  // as held, or bytes_of `owned`.
  struct Resident final {
    std::unique_ptr<::cudf::table> owned;
    ::cudf::table_view view;
    std::uint64_t rows{};
    std::uint64_t bytes{};
  };
  [[nodiscard]] Resident resident(Env& env, std::vector<std::size_t> const& ranges) const;
  // Replaces the resident rows of `ranges` by `parts`, each routed before
  // any piece is dropped.
  void replace_resident(Env& env, std::vector<std::size_t> const& ranges,
                        std::vector<std::unique_ptr<::cudf::table>> parts);
  // A position in the resident rows of one range, in piece order: its
  // resident pieces (valid while the range's pieces stay as they are), the
  // piece the position lies in, and that piece's rows before it.
  struct ResidentCursor final {
    std::vector<Piece const*> held;
    std::size_t piece{};
    std::uint64_t skip{};
  };
  // The position of the first resident row of `range`.
  [[nodiscard]] ResidentCursor resident_cursor(std::size_t range) const;
  // Moves `at` past `rows` rows.
  static void advance(ResidentCursor& at, std::uint64_t rows) noexcept;
  // Copies resident rows from `at` on (at least one must remain), in piece
  // order: at least one, and as many as `room` holds (rows, and bytes_of the
  // copy) but for a single row past it. A copy whose allocation the memory
  // resource refuses (rmm::out_of_memory) is taken again over half its rows,
  // down to one row, whose refusal escapes; any other error escapes at once.
  [[nodiscard]] std::unique_ptr<::cudf::table> copy_resident(Env& env, ResidentCursor const& at,
                                                           Batch room) const;
  // Reads a spilled piece back into `buffer`; returns its rows there.
  [[nodiscard]] ::cudf::table_view read_back(Env& env, Piece const& piece,
                                           std::unique_ptr<rmm::device_buffer>& buffer) const;
  // Appends a resident packed piece's bytes to the host store; returns
  // their offset.
  [[nodiscard]] std::uint64_t append(Env& env, Piece const& piece);
  // Makes a resident packed piece the spilled piece at `offset`, freeing
  // its device bytes.
  static void spilled_at(Piece& piece, std::uint64_t offset) noexcept;
  // `rows` ordered by radix bucket at `depth` bits and split into one packed
  // piece per output: output i is buckets [starts[i], starts[i+1]) (the last
  // up to `end`); every row must fall in [starts[0], end).
  void route(Env& env, ::cudf::table_view rows, std::uint64_t parts, std::uint32_t depth,
             std::vector<std::uint64_t> const& starts, std::uint64_t end,
             std::vector<Piece>& out) const;
  // route(), in halves of `rows` when one routing is refused memory
  // (rmm::out_of_memory, or CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED), down to one row; one piece
  // list per part, in order.
  void route_halving(Env& env, ::cudf::table_view rows, std::uint64_t parts, std::uint32_t depth,
                     std::vector<std::uint64_t> const& starts, std::uint64_t end,
                     std::vector<std::vector<Piece>>& out) const;

  std::size_t key_count_{};
  std::uint32_t max_depth_{};
  // Counts changes of the ranges (Staged validity).
  std::uint64_t layout_{};
  std::vector<Range> ranges_;
  std::unique_ptr<SpillStore> spill_;
};

}

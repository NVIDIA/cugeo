// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the group bound's frame protocol (stage_knn_group_bound.hpp): the
// SHORTCUT, RECORD KEYS and PARTITIONED modes, the streamed key-disjointness
// certificate, the running TopK and its pruning floor, the held rows of its
// groups (spillable pieces of the AGGREGATE's input built from the exact
// search's pairs, or query rows past the pair budget), the replay pass's
// kept rows, and the delivery. Does not own the branch-and-bound call
// (stage_knn_group_bound_fast.cpp) or the key pieces
// (stage_knn_group_bound_replay.cpp).

#include "stage_plan/stage_knn_group_bound.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "point_region_knn_average_top_k.hpp"
#include "spill_store.hpp"
#include "stage_plan/stage_aggregate.hpp"
#include "stage_plan/stage_fused.hpp"
#include "stage_plan/stage_knn_group_bound_replay.hpp"
#include "stage_plan/stage_knn_join.hpp"
#include "stage_plan/stage_region_index.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <cudf/table/table.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <algorithm>
#include <limits>
#include <new>
#include <span>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

// Sets a flag for its lifetime.
struct Busy final {
  explicit Busy(bool& flag) noexcept : flag_(flag) { flag_ = true; }
  Busy(Busy const&) = delete;
  Busy& operator=(Busy const&) = delete;
  ~Busy() { flag_ = false; }
  bool& flag_;
};

void observe_path(Env& env, bool fast, Frame const& input) noexcept {
  ++(fast ? env.knn_top_k.fast_frames : env.knn_top_k.generic_frames);
  if (auto* hooks = stage_runtime_test_hooks(); hooks != nullptr) {
    hooks->observe_fused_frame(fast, input.rows);
  }
}

// The device bytes `column` owns: data, null mask and children.
std::uint64_t column_bytes(::cudf::column const& column, ::cuda::stream_ref stream) {
  auto const view = column.view();
  std::uint64_t bytes = column.nullable()
                            ? static_cast<std::uint64_t>(::cudf::bitmask_allocation_size_bytes(column.size()))
                            : 0;
  if (::cudf::is_fixed_width(column.type())) {
    bytes += static_cast<std::uint64_t>(column.size()) * ::cudf::size_of(column.type());
  } else if (column.type().id() == ::cudf::type_id::STRING) {
    bytes += static_cast<std::uint64_t>(::cudf::strings_column_view{view}.chars_size(stream));
  }
  for (::cudf::size_type i = 0; i < column.num_children(); ++i) {
    bytes += column_bytes(column.child(i), stream);
  }
  return bytes;
}

// One frame's held rows of its TopK groups in the AGGREGATE's input layout
// (owned), with each row's key id. Spilled, its column data lives in the
// strategy's SpillStore and `metadata` describes it.
struct Piece final {
  Frame rows;
  std::shared_ptr<::cudf::column> ids;
  std::unique_ptr<std::vector<std::uint8_t>> metadata;
  std::uint64_t offset{};
  std::uint64_t bytes{};
  bool row_ids{};
  bool distance{};
  // Spilled: which lineage entries were set.
  std::vector<bool> lineage;

  [[nodiscard]] bool spilled() const noexcept { return metadata != nullptr; }

  // The owned columns in spill order (values, row ids, distance, the set
  // lineage entries, key ids), or empty when a column is not plain owned
  // values (the piece then stays resident).
  [[nodiscard]] std::vector<std::shared_ptr<::cudf::column>*> slots() {
    std::vector<std::shared_ptr<::cudf::column>*> out;
    if (rows.row_errors != nullptr) return out;
    for (auto& column : rows.columns) {
      if (column.kind != Column::Kind::kValue || column.owned == nullptr ||
          column.lazy != nullptr || column.errors != nullptr ||
          column.view.head() != column.owned->view().head() ||
          column.view.size() != column.owned->size() || column.view.offset() != 0) {
        return {};
      }
      out.push_back(&column.owned);
    }
    if (rows.row_ids != nullptr) out.push_back(&rows.row_ids);
    if (rows.distance != nullptr) out.push_back(&rows.distance);
    for (auto& entry : rows.lineage) {
      if (entry != nullptr) out.push_back(&entry);
    }
    out.push_back(&ids);
    return out;
  }
};

}

struct KnnGroupBound::Impl final {
  enum class Mode : std::uint8_t {
    // Each frame's TopK merged into the running TopK (keys disjoint across
    // the chunks so far).
    kShortcut,
    // After a key repeated across chunks: the rest of the first pass only
    // records keys.
    kRecordKeys,
    // The replay pass: D rows kept for one SHORTCUT at finish (delivered
    // unpruned once they outgrow the largest chunk, or at once after a
    // first-pass chunk was delivered whole), the others SHORTCUT.
    kPartitioned,
  };

  StagePlan const& plan;
  std::size_t stage;
  KnnGroupBoundFacts facts;
  Relation const& top_k;
  std::size_t query_relation;
  // The relation of the AGGREGATE's input rows: the last PROJECT before it,
  // else the join.
  std::size_t input_relation;
  Mode mode{Mode::kShortcut};
  // The branch-and-bound's target index, held across frames.
  RegionIndex fast_targets;
  // The TopK of the frames the branch-and-bound selected so far (TOP_K input
  // layout). The rows of its groups: `pieces` (from the exact pairs), and
  // `held` (query rows, owned, of frames whose pairs passed the pair budget,
  // delivered through DEFAULT at finish), one entry per frame; each list is
  // compacted to the running TopK's groups whenever it doubles since its
  // last compaction.
  std::optional<Frame> running;
  std::vector<Piece> pieces;
  std::uint64_t piece_rows{};
  std::uint64_t compacted_piece_rows{};
  std::vector<Frame> held;
  std::uint64_t held_rows{};
  std::uint64_t compacted_rows{};
  std::unique_ptr<SpillStore> spill;
  // compact() or finish() walks the pieces: reclamation leaves them alone.
  bool pieces_busy{};
  std::unique_ptr<StreamedKeyDisjointness> certificate;
  RepeatedKeys repeated;
  // PARTITIONED: the D rows of the chunks so far (owned), kept while they
  // hold at most as many rows as the largest chunk: D's groups are complete
  // only after the last chunk, where one SHORTCUT over them prunes as any
  // frame does. Past that bound they and every later D row go to the sink.
  std::vector<Frame> kept;
  std::uint64_t kept_rows{};
  std::uint64_t largest_frame{};
  bool kept_overflow{};
  // The pass's chunk ordinal, and the first-pass chunks delivered whole,
  // which the replay pass skips.
  std::uint64_t chunk{};
  std::vector<bool> delivered_chunks;
  bool any_delivered_chunk{};
  // A zero-row slice of the query input (owned), for the empty page a pass
  // that delivers no pair still pages; whether a pair page was delivered.
  std::optional<Frame> no_rows;
  bool delivered{};
  bool chunked{};
  bool replaying{};
  bool replayed{};

  Impl(StagePlan const& p, std::size_t s, KnnGroupBoundFacts f)
      : plan(p),
        stage(s),
        facts(std::move(f)),
        top_k(p.relations()[facts.top_k]),
        query_relation(p.relations()[facts.knn.join].input),
        input_relation(facts.pre_projects.empty() ? facts.knn.join : facts.pre_projects.back()) {}

  std::uint64_t release_fast_targets() noexcept {
    auto const bytes = fast_targets.empty() || fast_targets.shared()
                           ? 0
                           : fast_targets.info().retained_device_bytes;
    fast_targets.reset();
    return bytes;
  }

  // A pair page of the join in the AGGREGATE's input layout.
  Frame projected(Env& env, Frame const& page) const {
    if (facts.pre_projects.empty()) return page;
    auto rows = apply_project(env, plan.relations()[facts.pre_projects.front()], page);
    for (std::size_t i = 1; i < facts.pre_projects.size(); ++i) {
      rows = apply_project(env, plan.relations()[facts.pre_projects[i]], rows);
    }
    return rows;
  }

  // The aggregate a frame's groups must beat: the running TopK's limit-th
  // once it is full. A NULL or non-finite value never becomes a floor.
  double pruning_floor(Env& env) const {
    if (!running.has_value()) return -std::numeric_limits<double>::infinity();
    return limit_average(env, facts, *running);
  }

  // Whether `query`'s groups can outnumber the room left in the running
  // TopK, so a selection can drop some: a bound from its rows, then from
  // its key ids' span (`ids`, or computed here). Hashed ids may merge
  // groups, which only delivers a frame whole that a selection could have
  // reduced.
  bool reducible(Env& env, Frame const& query, KeyIds const* ids) const {
    auto const taken = running.has_value() ? static_cast<std::uint64_t>(running->rows) : 0;
    if (facts.limit <= taken) return true;
    auto const room = facts.limit - taken;
    if (static_cast<std::uint64_t>(query.rows) <= room) return false;
    std::optional<KeyIds> own;
    if (ids == nullptr) ids = &own.emplace(query_key_ids(env, facts, query));
    auto const view = ids->view();
    auto const nulls = static_cast<std::uint64_t>(view.null_count() != 0);
    auto const [low, high] = ::cudf::minmax(view, env.stream, env.mr);
    if (!low->is_valid(env.stream)) return nulls > room;
    auto const value = [&](::cudf::scalar const& bound) {
      return static_cast<std::uint64_t>(
          static_cast<::cudf::numeric_scalar<std::int64_t> const&>(bound).value(env.stream));
    };
    auto const span = value(*high) - value(*low);
    return span >= room || span + 1 + nulls > room;
  }

  // The key ids of the running TopK's groups.
  KeySet running_groups(Env& env) const {
    auto const ids = top_key_ids(env, facts, *running);
    return KeySet::of(env, ids.view());
  }

  // Holds the AGGREGATE input rows of `frame_top`'s groups from `pairs`, the
  // exact search's pairs over `query` (each query row's pairs, DEFAULT's in
  // DEFAULT's order), as one piece.
  void hold_pairs(Env& env, Frame const& query, Frame const& target, Frame const& frame_top,
                  PointRegionKnnPairs& pairs) {
    if (pairs.count == 0) return;
    auto const groups = KeySet::of(env, top_key_ids(env, facts, frame_top).view());
    auto const ids = query_key_ids(env, facts, query);
    auto const winners = groups.members(env, ids.view());
    if (winners == nullptr) return;
    auto const joined = [&](std::pmr::vector<std::unique_ptr<::cudf::column>>& parts) {
      if (parts.size() == 1) return std::move(parts.front());
      std::vector<::cudf::column_view> views;
      for (auto const& part : parts) views.push_back(part->view());
      auto whole = ::cudf::concatenate(views, env.stream, env.mr);
      parts.clear();
      return whole;
    };
    auto const queries = joined(pairs.query_rows);
    auto const targets = joined(pairs.target_rows);
    auto const distances = joined(pairs.distances);
    auto const per_pair = [&](::cudf::column_view values) {
      auto gathered = ::cudf::gather(::cudf::table_view{{values}}, queries->view(),
                                     ::cudf::out_of_bounds_policy::DONT_CHECK, env.stream, env.mr);
      return std::move(gathered->release().front());
    };
    auto const keep = per_pair(winners->view());
    auto const pair_ids = per_pair(ids.view());
    auto kept = cudf_compat::apply_retention_mask(
        ::cudf::table_view{{queries->view(), targets->view(), distances->view(), pair_ids->view()}},
        keep->view(), env.stream, env.mr);
    if (kept->num_rows() == 0) return;
    auto columns = kept->release();
    std::shared_ptr<::cudf::column> const kept_queries = std::move(columns[0]);
    std::shared_ptr<::cudf::column> const kept_targets = std::move(columns[1]);
    std::shared_ptr<::cudf::column> const kept_distances = std::move(columns[2]);
    std::optional<Frame> page;
    (void)KnnJoinState::emit_page(env, facts.knn.join, query, target, kept_queries, kept_targets,
                                  kept_distances, [&](Frame const& value) {
                                    page = value;
                                    return true;
                                  });
    if (!page.has_value()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN group bound pair page");
    }
    Piece piece;
    piece.rows = own_relation(env, projected(env, *page), input_relation);
    piece.ids = std::move(columns[3]);
    piece_rows += static_cast<std::uint64_t>(piece.rows.rows);
    pieces.push_back(std::move(piece));
  }

  // Merges `frame_top`, the TopK of `query`'s groups, into the running TopK
  // and holds the rows of its groups: from `pairs` when it kept every exact
  // pair, else `query`'s rows of those groups.
  void hold(Env& env, Frame const& query, Frame const& target, Frame const& frame_top,
            PointRegionKnnPairs& pairs) {
    if (frame_top.rows == 0) return;
    if (!pairs.overflowed) {
      hold_pairs(env, query, target, frame_top, pairs);
    } else if (auto rows = rows_of_groups(env, facts, query, frame_top); rows.has_value()) {
      held_rows += static_cast<std::uint64_t>(rows->rows);
      held.push_back(own_relation(env, *rows, query_relation));
    }
    merge_running(env, frame_top);
    compact(env);
  }

  // The running TopK of itself and `frame_top`, merged a slice of
  // `frame_top` at a time so no concatenation passes the frame-row bound.
  void merge_running(Env& env, Frame const& frame_top) {
    if (!running.has_value()) {
      running = frame_top;
      return;
    }
    auto const bound = frame_row_bound();
    for (::cudf::size_type first = 0; first < frame_top.rows;) {
      auto const room = std::max<::cudf::size_type>(1, bound - running->rows);
      auto const end = frame_top.rows - first > room ? first + room : frame_top.rows;
      auto const part =
          first == 0 && end == frame_top.rows
              ? frame_top
              : own_relation(env, slice_relation(env, frame_top, first, end, true), top_k.input);
      running = ordered(env, top_k,
                        concatenate(env, {*running, part}, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED),
                        facts.limit);
      first = end;
    }
  }

  // Drops the held rows of groups the running TopK no longer holds, entry
  // by entry, once a list doubled since its last compaction.
  void compact(Env& env) {
    auto const due = [](std::size_t entries, std::uint64_t rows, std::uint64_t compacted) {
      return entries > 1 && rows > 2 * compacted;
    };
    auto const piece_due = due(pieces.size(), piece_rows, compacted_piece_rows);
    auto const held_due = due(held.size(), held_rows, compacted_rows);
    if (!piece_due && !held_due) return;
    Busy const busy{pieces_busy};
    auto const groups = running_groups(env);
    if (piece_due) {
      std::vector<Piece> kept_pieces;
      piece_rows = 0;
      for (auto& piece : pieces) {
        if (!piece.spilled()) {
          auto const flags = groups.members(env, piece.ids->view());
          if (flags == nullptr) continue;
          narrow(env, piece, flags->view());
        }
        piece_rows += static_cast<std::uint64_t>(piece.rows.rows);
        kept_pieces.push_back(std::move(piece));
      }
      pieces = std::move(kept_pieces);
      compacted_piece_rows = piece_rows;
    }
    if (held_due) {
      std::vector<Frame> compacted;
      held_rows = 0;
      for (auto const& frame : held) {
        auto rows = rows_of_groups(env, facts, frame, *running);
        if (!rows.has_value()) continue;
        held_rows += static_cast<std::uint64_t>(rows->rows);
        compacted.push_back(rows->rows == frame.rows ? frame
                                                     : own_relation(env, *rows, query_relation));
      }
      held = std::move(compacted);
      compacted_rows = held_rows;
    }
  }

  // Keeps `piece`'s rows where `flags` (BOOL8, one per row) is true.
  void narrow(Env& env, Piece& piece, ::cudf::column_view flags) const {
    if (::cudf::column_view{flags}.size() == 0) return;
    auto rows = filter_relation(env, piece.rows, flags);
    if (rows.rows == piece.rows.rows) return;
    auto ids = cudf_compat::apply_retention_mask(::cudf::table_view{{piece.ids->view()}}, flags,
                                          env.stream, env.mr);
    piece.rows = own_relation(env, rows, input_relation);
    piece.ids = std::move(ids->release().front());
  }

  // Spills resident pieces until `bytes` left the device; the bytes freed.
  std::uint64_t spill_pieces(Env& env, std::uint64_t bytes) {
    std::uint64_t freed{};
    if (pieces_busy) return freed;
    for (auto& piece : pieces) {
      if (freed >= bytes) break;
      freed += spill_piece(env, piece);
    }
    return freed;
  }

  // Moves a resident piece's columns to the SpillStore and returns the device
  // bytes that left (its columns no other frame shares); 0, the piece as it
  // was, when packing it finds no device memory.
  std::uint64_t spill_piece(Env& env, Piece& piece) {
    if (piece.spilled()) return 0;
    auto slots = piece.slots();
    if (slots.empty()) return 0;
    std::vector<::cudf::column_view> views;
    for (auto const* slot : slots) views.push_back((*slot)->view());
    ::cudf::packed_columns packed;
    try {
      packed = ::cudf::pack(::cudf::table_view{views}, env.stream, env.mr);
    } catch (rmm::out_of_memory const&) {
      return 0;
    } catch (std::bad_alloc const&) {
      return 0;
    }
    if (spill == nullptr) spill = std::make_unique<SpillStore>();
    std::uint64_t freed{};
    for (auto const* slot : slots) {
      if (slot->use_count() == 1) freed += column_bytes(**slot, env.stream);
    }
    piece.bytes = packed.gpu_data->size();
    piece.offset = spill->append(packed.gpu_data->data(), piece.bytes, env.stream);
    piece.row_ids = piece.rows.row_ids != nullptr;
    piece.distance = piece.rows.distance != nullptr;
    piece.lineage.clear();
    for (auto const& entry : piece.rows.lineage) piece.lineage.push_back(entry != nullptr);
    piece.metadata = std::move(packed.metadata);
    for (auto* slot : slots) slot->reset();
    for (auto& column : piece.rows.columns) column.view = {};
    return freed;
  }

  // Reads a spilled piece's columns back.
  void restore(Env& env, Piece& piece) {
    if (!piece.spilled()) return;
    rmm::device_buffer buffer(piece.bytes, env.stream, env.mr);
    SpillStore::Segment const segment{piece.offset, piece.bytes, buffer.data()};
    spill->read(std::span<SpillStore::Segment const>{&segment, 1}, env.stream);
    auto const view = ::cudf::unpack(piece.metadata->data(),
                                     static_cast<std::uint8_t const*>(buffer.data()));
    auto columns = ::cudf::table{view, env.stream, env.mr}.release();
    std::size_t next = 0;
    for (auto& column : piece.rows.columns) {
      column.owned = std::move(columns.at(next++));
      column.view = column.owned->view();
    }
    if (piece.row_ids) piece.rows.row_ids = std::move(columns.at(next++));
    if (piece.distance) piece.rows.distance = std::move(columns.at(next++));
    for (std::size_t i = 0; i < piece.lineage.size(); ++i) {
      if (piece.lineage[i]) piece.rows.lineage[i] = std::move(columns.at(next++));
    }
    piece.ids = std::move(columns.at(next));
    piece.metadata.reset();
  }

  // The frame's TopK from the branch-and-bound (owned), with its exact
  // pairs in `pairs`, or nullopt where it declines (nothing done).
  std::optional<Frame> shortcut(Env& env, Frame const& query, Frame const& target,
                                PointRegionKnnPairs& pairs) {
    pairs.capacity = KnnJoinState::page_capacity(env, query, target);
    auto frame_top = knn_group_bound_fast(env, facts, query, target, fast_targets,
                                          pruning_floor(env), &pairs);
    if (frame_top.has_value()) observe_path(env, true, query);
    return frame_top;
  }

  // DEFAULT's pairs of `rows` to `sink`, `rows` moving (a chunk or owned
  // rows) or the complete resident input.
  void deliver(Env& env, Frame const& rows, Frame const& target, KnnJoinState& join,
               PairJoinState::PageSink const& sink, bool moving = true) {
    delivered = true;
    join.run(env, rows, target,
             moving ? PairJoinState::Streamed::kLeft : PairJoinState::Streamed::kNone, sink);
  }

  // A frame delivered whole: DEFAULT's pairs of its rows to `sink` now, the
  // one join over each row, in query order, over slices of the rows small
  // enough that a run emits about as many pairs as the frame has rows (k
  // pairs per row at most), so a whole frame's pairs are never live at
  // once. DEFAULT's join prepares its own index, which no allocation inside
  // a run can reclaim, so the branch-and-bound's goes first.
  void deliver_whole(Env& env, Frame const& query, Frame const& target, KnnJoinState& join,
                     PairJoinState::PageSink const& sink, bool moving) {
    observe_path(env, false, query);
    release_fast_targets();
    auto const nearest = static_cast<::cudf::size_type>(
        std::clamp<std::uint64_t>(std::min<std::uint64_t>(facts.knn.k, target.rows), 1,
                                  static_cast<std::uint64_t>(std::max(query.rows, 1))));
    if (nearest == 1) {
      deliver(env, query, target, join, sink, moving);
      return;
    }
    auto const step = (query.rows + nearest - 1) / nearest;
    for (::cudf::size_type first = 0; first < query.rows; first += step) {
      auto const end = query.rows - first > step ? first + step : query.rows;
      deliver(env, slice_relation(env, query, first, end), target, join, sink, moving);
    }
  }

  // One frame whose groups no unread frame adds to: selected and held, or,
  // when no selection can reduce it or the branch-and-bound declines,
  // delivered whole. Returns whether it was delivered whole.
  bool scored(Env& env, Frame const& query, Frame const& target, KnnJoinState& join,
              PairJoinState::PageSink const& sink, bool moving, KeyIds const* ids = nullptr) {
    if (query.rows == 0) return false;
    if (reducible(env, query, ids)) {
      PointRegionKnnPairs pairs;
      if (auto top = shortcut(env, query, target, pairs); top.has_value()) {
        hold(env, query, target, *top, pairs);
        return false;
      }
    }
    deliver_whole(env, query, target, join, sink, moving);
    return true;
  }

  void note_query(Env& env, Frame const& query) {
    if (!no_rows.has_value()) {
      no_rows = own_relation(env, slice_relation(env, query, 0, 0, true), query_relation);
    }
  }

  // Records the chunk's group keys; true when a key of this chunk repeats
  // one of an earlier chunk (the keys join D).
  bool certify(Env& env, KeyIds const& ids) {
    if (certificate == nullptr) certificate = std::make_unique<StreamedKeyDisjointness>(env.mr);
    auto duplicates = certificate->add_chunk_reporting(ids.view(), env.stream);
    auto const found = !duplicates.keys.is_empty() || duplicates.null_repeated;
    repeated.add(std::move(duplicates));
    return found;
  }

  static void count_delivered(Env& env, std::uint64_t rows) noexcept {
    env.knn_top_k.replay_folded_rows += rows;
    if (auto* hooks = stage_runtime_test_hooks(); hooks != nullptr) {
      hooks->knn_top_k_folded_rows += rows;
    }
  }

  void keep_repeated(Env& env, Frame const& rows, Frame const& target, KnnJoinState& join,
                     PairJoinState::PageSink const& sink) {
    auto const* hooks = stage_runtime_test_hooks();
    auto const cap = hooks != nullptr && hooks->knn_top_k_kept_rows_cap != 0
                         ? hooks->knn_top_k_kept_rows_cap
                         : largest_frame;
    auto const count = static_cast<std::uint64_t>(rows.rows);
    // After a first-pass chunk was delivered whole, D's groups may already
    // be partly delivered, so no TopK over the kept rows could rank them.
    if (!any_delivered_chunk && !kept_overflow && kept_rows + count <= cap) {
      kept.push_back(own_relation(env, rows, query_relation));
      kept_rows += count;
      return;
    }
    if (!kept_overflow) {
      kept_overflow = true;
      for (auto const& frame : kept) deliver(env, frame, target, join, sink);
      kept.clear();
      count_delivered(env, kept_rows);
      kept_rows = 0;
    }
    count_delivered(env, count);
    deliver(env, rows, target, join, sink);
  }

  void drop_selection() {
    running.reset();
    pieces.clear();
    piece_rows = 0;
    compacted_piece_rows = 0;
    held.clear();
    held_rows = 0;
    compacted_rows = 0;
  }

  void run_chunk(Env& env, Frame const& query, Frame const& target, KnnJoinState& join,
                 PairJoinState::PageSink const& sink) {
    chunked = true;
    note_query(env, query);
    largest_frame = std::max(largest_frame, static_cast<std::uint64_t>(query.rows));
    auto const ordinal = chunk++;
    if (!replaying) {
      auto const ids = query_key_ids(env, facts, query);
      if (certify(env, ids)) {
        // The TopK so far may hold incomplete groups; the replay recomputes
        // every chunk not delivered whole, so drop it and stop KNN work.
        mode = Mode::kRecordKeys;
        drop_selection();
      }
      if (mode == Mode::kRecordKeys) return;
      if (scored(env, query, target, join, sink, true, &ids)) {
        delivered_chunks.resize(ordinal + 1);
        delivered_chunks[ordinal] = true;
        any_delivered_chunk = true;
      }
      return;
    }
    if (ordinal < delivered_chunks.size() && delivered_chunks[ordinal]) return;
    if (mode != Mode::kPartitioned) {
      repeated.seal(env);
      mode = Mode::kPartitioned;
    }
    auto const split = repeated.split(env, facts, query);
    if (split.repeated.has_value()) keep_repeated(env, *split.repeated, target, join, sink);
    if (split.rest.has_value()) scored(env, *split.rest, target, join, sink, true);
  }

  void finish(Env& env, Frame const& target, KnnJoinState& join,
              PairJoinState::PageSink const& sink, AggregateState& aggregate) {
    if (mode == Mode::kRecordKeys || (replaying && mode != Mode::kPartitioned) ||
        (!replaying && repeated.any())) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN group bound finished before its replay");
    }
    if (!kept.empty()) {
      auto const rows = concatenate(env, kept, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
      kept.clear();
      env.knn_top_k.replay_kept_rows += kept_rows;
      if (auto* hooks = stage_runtime_test_hooks(); hooks != nullptr) {
        hooks->knn_top_k_kept_rows += kept_rows;
      }
      kept_rows = 0;
      scored(env, rows, target, join, sink, true);
    }
    if (!pieces.empty()) {
      Busy const busy{pieces_busy};
      auto const groups = running_groups(env);
      for (auto& piece : pieces) {
        restore(env, piece);
        auto const flags = groups.members(env, piece.ids->view());
        if (flags == nullptr) continue;
        narrow(env, piece, flags->view());
        ReclaimableState::Borrow folding{aggregate};
        aggregate.accumulate(env, piece.rows);
      }
      pieces.clear();
      piece_rows = 0;
      compacted_piece_rows = 0;
    }
    if (!held.empty()) {
      share_group_bound_targets(env, facts, target, fast_targets);
      for (auto const& frame : held) {
        if (auto rows = rows_of_groups(env, facts, frame, *running); rows.has_value()) {
          deliver(env, *rows, target, join, sink);
        }
      }
      held.clear();
      held_rows = 0;
      compacted_rows = 0;
    }
    release_fast_targets();
    // As a join run, the pass pages at least one, possibly empty, page.
    if (!delivered) {
      if (!no_rows.has_value()) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN group bound pass without a frame");
      }
      deliver(env, *no_rows, target, join, sink);
    }
    running.reset();
    no_rows.reset();
    delivered = false;
    chunked = false;
    chunk = 0;
  }
};

KnnGroupBound::KnnGroupBound(StagePlan const& plan, std::size_t stage, KnnGroupBoundFacts facts)
    : impl_(std::make_unique<Impl>(plan, stage, std::move(facts))) {}

KnnGroupBound::~KnnGroupBound() = default;

std::size_t KnnGroupBound::aggregate_stage() const noexcept {
  return impl_->facts.aggregate_stage;
}

void KnnGroupBound::run(Env& env, Frame const& query, Frame const& target, bool chunk,
                        KnnJoinState& join, PairJoinState::PageSink const& sink,
                        AggregateState& aggregate) {
  if (chunk) {
    impl_->run_chunk(env, query, target, join, sink);
    return;
  }
  if (impl_->chunked) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN group bound frame inside a pass");
  }
  impl_->note_query(env, query);
  impl_->scored(env, query, target, join, sink, false);
  impl_->finish(env, target, join, sink, aggregate);
}

bool KnnGroupBound::pending() const noexcept { return impl_->chunked; }

bool KnnGroupBound::wants_replay() const noexcept {
  return !impl_->replayed && impl_->repeated.any();
}

void KnnGroupBound::begin_replay() {
  if (!wants_replay()) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN group bound replay");
  impl_->replayed = true;
  impl_->replaying = true;
  impl_->chunk = 0;
}

void KnnGroupBound::finish(Env& env, Frame const& target, KnnJoinState& join,
                           PairJoinState::PageSink const& sink, AggregateState& aggregate) {
  impl_->finish(env, target, join, sink, aggregate);
}

std::uint64_t KnnGroupBound::spill_at_least(Env& env, std::uint64_t bytes) {
  auto freed = impl_->certificate != nullptr ? impl_->certificate->release_spare(env.stream) : 0;
  if (freed < bytes) freed += impl_->spill_pieces(env, bytes - freed);
  if (freed < bytes) freed += impl_->release_fast_targets();
  return freed;
}

std::uint64_t KnnGroupBound::spill_while_borrowed(Env& env, std::uint64_t bytes) {
  return impl_->spill_pieces(env, bytes);
}

}

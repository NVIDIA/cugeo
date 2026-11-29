// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the EQUI_JOIN page loop (see stage_equi_join.hpp), its key columns
// (each key pair's equality_key_columns), its NULL-safe keys, the pairs of a
// join with no key, a LEFT join's unmatched rows, a SEMI / ANTI join's
// matched / unmatched left rows, and its residuals' row errors deferred under
// a LIMIT (stage_row_errors.hpp).
// Does not own the condition split (stage_region_shape.cpp), the pair frame
// layout (stage_join.cpp pair_frame) or the match bytes
// (stage_match_state.hpp).

#include "stage_plan/stage_guarded_eval.hpp"

#include "stage_plan/stage_equi_join.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_match_state.hpp"
#include "stage_plan/stage_page_end.hpp"
#include "stage_plan/stage_guarded_eval.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/unary.hpp>
#include <cudf/join/filtered_join.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/join/mark_join.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <rmm/error.hpp>

#include <algorithm>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ColumnPtr = std::shared_ptr<::cudf::column>;

constexpr std::uint64_t kMaximumPage =
    static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());

// A device index vector as an INT32 column (moved, no copy).
ColumnPtr index_column(std::unique_ptr<rmm::device_uvector<::cudf::size_type>> indices) {
  auto const size = static_cast<::cudf::size_type>(indices->size());
  return std::make_shared<::cudf::column>(::cudf::data_type{::cudf::type_id::INT32}, size,
                                        indices->release(), rmm::device_buffer{}, 0);
}

}

struct EquiJoinState::Impl final {
  StagePlan const& plan;
  std::size_t stage;
  EquiJoinRegion const& region;
  // Strategy::kPositionalRankJoin: no key is evaluated and no table built.
  bool positional{};
  struct Preparation final {
    bool decided{};
    bool build_error{};
    bool build_left{};
    Frame const* frame{};
    ::cudf::size_type build_rows{};
    // The key columns outlive the hash tables that view them.
    std::vector<std::unique_ptr<::cudf::column>> build_keys;
    std::unique_ptr<::cudf::hash_join> table;
    // A SEMI / ANTI join without residuals matches keys only, through
    // libcudf's semi-join tables instead of pairs: the right input builds a
    // filtered_join the left input probes, or the left input builds a
    // mark_join each run's right input probes.
    std::unique_ptr<::cudf::filtered_join> filter;
    std::unique_ptr<::cudf::mark_join> marker;
  };
  std::shared_ptr<Preparation> prepared{std::make_shared<Preparation>()};
  bool right_has_membership_errors{};
  mutable bool generic_run{};
  // LEFT join: the right input's NULL template, and the match state of a
  // resident left input across the runs of one pass (pending: a run since
  // the last finish()).
  std::optional<Frame> null_right;
  std::unique_ptr<MatchState> matches;
  bool pending{};

  Impl(StagePlan const& value, std::size_t index, EquiJoinRegion const& join, bool by_position)
      : plan(value), stage(index), region(join), positional(by_position) {}

  // The key columns of one input's frame (resolved, row-aligned).
  std::vector<std::unique_ptr<::cudf::column>> keys(Env& env, Frame const& frame,
                                                  bool left) const {
    auto const view = operand_frame(frame, left, region.left_fields);
    auto const& expressions = left ? region.left_keys : region.right_keys;
    std::vector<std::unique_ptr<::cudf::column>> out;
    for (std::size_t k = 0; k < expressions.size(); ++k) {
      auto const value = evaluate(env, expressions[k], view);
      for (auto& column : equality_key_columns(env, value, plan.expressions()[expressions[k]].type,
                                               region.key_forms[k], frame.rows)) {
        out.push_back(std::move(column));
      }
    }
    return out;
  }

  static ::cudf::table_view key_view(std::vector<std::unique_ptr<::cudf::column>> const& columns) {
    std::vector<::cudf::column_view> views;
    for (auto const& column : columns) views.push_back(column->view());
    return ::cudf::table_view{views};
  }

  bool any_null_safe() const {
    return std::find(region.null_safe.begin(), region.null_safe.end(), true) !=
           region.null_safe.end();
  }

  // With a NULL-safe key the table matches NULL keys (null_equality::EQUAL,
  // one setting for every key column); an `=` key then still never matches
  // a NULL, because the probe rows with a NULL `=` key are dropped before
  // probing (probe_selection) and so meet no build row, NULL or not.
  void build(Env& env, Frame const& frame) {
    prepared->build_rows = frame.rows;
    prepared->frame = &frame;
    ++env.equi_join.builds;
    if (prepared->build_left) ++env.equi_join.left_builds;
    if (keyless()) return;
    prepared->build_keys = keys(env, frame, prepared->build_left);
    auto const nulls =
        any_null_safe() ? ::cudf::null_equality::EQUAL : ::cudf::null_equality::UNEQUAL;
    if (!keys_only()) {
      prepared->table = std::make_unique<::cudf::hash_join>(key_view(prepared->build_keys), nulls, env.stream, env.mr);
    } else if (prepared->build_left) {
      prepared->marker = cudf_compat::make_mark_join(key_view(prepared->build_keys), nulls, env.stream, env.mr);
    } else {
      prepared->filter = cudf_compat::make_filtered_join(key_view(prepared->build_keys), nulls, env.stream, env.mr);
    }
  }

  bool keyless() const noexcept { return region.left_keys.empty(); }
  bool filtering() const noexcept { return region.semi_join || region.anti_join; }
  // A SEMI / ANTI join with keys and no residual matches by the keys alone
  // (no pair is built).
  bool keys_only() const noexcept {
    return filtering() && region.residuals.empty() && !keyless();
  }

  // Marks the left rows some build row's keys equal in this run (a key-only
  // SEMI / ANTI join): the probe's semi-join rows.
  void mark_keys(Env& env, Frame const& left, Frame const& right) const {
    auto const& probe_frame = prepared->build_left ? right : left;
    if (probe_frame.rows == 0 || prepared->build_rows == 0) return;
    auto probe_keys = keys(env, probe_frame, !prepared->build_left);
    auto const selection = probe_selection(env, probe_keys, probe_frame.rows);
    if (selection != nullptr && selection->size() == 0) return;
    auto const probe = key_view(probe_keys);
    auto positions = index_column(prepared->build_left ? prepared->marker->semi_join(probe, env.stream, env.mr)
                                             : prepared->filter->semi_join(probe, env.stream, env.mr));
    if (!prepared->build_left && selection != nullptr) {
      // Narrowed probe positions -> left frame positions.
      auto mapped = ::cudf::gather(::cudf::table_view{{selection->view()}}, positions->view(),
                                 ::cudf::out_of_bounds_policy::DONT_CHECK, env.stream, env.mr);
      positions = ColumnPtr(std::move(mapped->release().front()).release());
    }
    env.equi_join.pairs += static_cast<std::uint64_t>(positions->size());
    matched->mark(positions->view(), env.stream);
  }

  // One run's matches into `matched` (a SEMI / ANTI or LEFT join), as pairs
  // to the sink unless the join only filters; false when the sink stopped.
  bool match(Env& env, Frame const& left, Frame const& right, PageSink const& sink) {
    if (!keys_only() || prepared->build_error || right_has_membership_errors) return pairs(env, left, right, sink);
    try {
      mark_keys(env, left, right);
      return true;
    } catch (StatusError const& error) {
      if (!is_row_error(error)) throw;
      generic_run = true;
      return product(env, left, right, page_capacity(env, left, right), sink);
    }
  }

  // The probe rows that can match when NULL-safe and `=` keys mix: those
  // whose every `=` key is present, as INT32 probe frame positions; the
  // probe keys are narrowed to them. Null when every row can match.
  ColumnPtr probe_selection(Env& env, std::vector<std::unique_ptr<::cudf::column>>& probe_keys,
                            ::cudf::size_type rows) const {
    if (!any_null_safe()) return nullptr;
    std::unique_ptr<::cudf::column> present;
    // A key pair's columns share its NULL rows; its first column stands for
    // it.
    std::size_t column = 0;
    for (std::size_t k = 0; k < region.null_safe.size(); ++k) {
      auto const first = column;
      column += equality_key_width(region.key_forms[k]);
      if (region.null_safe[k] || probe_keys[first]->null_count() == 0) continue;
      auto valid = ::cudf::is_valid(probe_keys[first]->view(), env.stream, env.mr);
      present = present == nullptr
                    ? std::move(valid)
                    : ::cudf::binary_operation(present->view(), valid->view(),
                                             ::cudf::binary_operator::LOGICAL_AND,
                                             ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
                                             env.mr);
    }
    if (present == nullptr) return nullptr;
    auto const all = ::cudf::sequence(rows, ::cudf::numeric_scalar<::cudf::size_type>(0, true, env.stream),
                                    env.stream, env.mr);
    auto kept = cudf_compat::apply_retention_mask(::cudf::table_view{{all->view()}},
                                                  present->view(), env.stream, env.mr);
    auto positions = ColumnPtr(std::move(kept->release().front()).release());
    auto narrowed = ::cudf::gather(key_view(probe_keys), positions->view(),
                                 ::cudf::out_of_bounds_policy::DONT_CHECK, env.stream, env.mr);
    probe_keys = narrowed->release();
    return positions;
  }

  std::uint64_t page_capacity(Env& env, Frame const& left, Frame const& right) const {
    if (env.spatial_join_page_capacity != 0) {
      return std::clamp<std::uint64_t>(env.spatial_join_page_capacity, 1, kMaximumPage);
    }
    // One page of this run is live at a time: two INT32 maps, the page's
    // UINT64 row id and lineage columns, and an allowance for what a
    // consumer gathers per pair. Env::page_bytes sizes the page; it never
    // refuses a join (an oversized probe is split, never rejected).
    auto const per_pair = 8 + 8 * (2 + left.lineage.size() + right.lineage.size()) + 64;
    return std::clamp<std::uint64_t>(env.page_bytes() / per_pair, 1, kMaximumPage);
  }

  // Applies the complete residual decision per pair. Possible pairs retain
  // their errors; known matches settle SEMI / ANTI membership.
  bool emit(Env& env, Frame const& left, Frame const& right, ColumnPtr left_map,
            ColumnPtr right_map, PageSink const& sink) const {
    ++env.equi_join.pages;
    env.equi_join.pairs += static_cast<std::uint64_t>(left_map->size());
    if (filtering() && region.residuals.empty() && !generic_run &&
        !right_has_membership_errors) {
      matched->mark(left_map->view(), env.stream);
      return true;
    }
    auto frame = pair_frame(env, left, right, left_map, right_map);
    if (region.residuals.empty() && !generic_run && !right_has_membership_errors) {
      if (matched != nullptr) matched->mark(left_map->view(), env.stream);
      return filtering() || sink(frame);
    }
    auto const items = generic_run
        ? std::vector<std::size_t>{plan.relations()[region.join].condition}
        : region.residuals;
    Column condition;
    if (items.empty()) {
      condition.kind = Column::Kind::kScalar;
      condition.scalar = std::make_shared<::cudf::numeric_scalar<bool>>(true, true, env.stream, env.mr);
    } else {
      condition = defer_column_errors(env, frame,
          [items, owner = region.join](Env& env, Frame const& rows) { return qual_mask(env, items, rows, owner); });
    }
    frame = demand_pairs(env, std::move(frame), std::move(condition), left, right,
                           left_map, right_map, matched);
    return filtering() || sink(frame);
  }

  // Emits the matches of probe rows [begin, end) (probe frame positions),
  // split so that each page holds at most `capacity` pairs. A range of
  // several rows whose count or retrieval runs out of device memory runs
  // again as two halves; nothing of it was emitted.
  bool probe(Env& env, Frame const& left, Frame const& right,
             std::vector<std::unique_ptr<::cudf::column>> const& probe_keys, ColumnPtr const& selection,
             ::cudf::size_type begin, ::cudf::size_type end, std::uint64_t capacity,
             PageSink const& sink) const {
    std::vector<::cudf::column_view> sliced;
    for (auto const& column : probe_keys) {
      sliced.push_back(::cudf::slice(column->view(), {begin, end}, env.stream).front());
    }
    ::cudf::table_view const slice{sliced};
    cudf_compat::join_pairs pairs;
    auto split = false;
    try {
      cudf_compat::inner_join_count const matches{*prepared->table, slice, env.stream};
      if (matches.size() == 0) return true;
      split = matches.size() > capacity && end - begin > 1;
      if (!split) pairs = matches.retrieve(env.mr);
    } catch (rmm::out_of_memory const&) {
      if (end - begin < 2) throw;
      ++env.equi_join.probe_splits;
      split = true;
    }
    if (split) {
      auto const middle = begin + (end - begin) / 2;
      return probe(env, left, right, probe_keys, selection, begin, middle, capacity, sink) &&
             probe(env, left, right, probe_keys, selection, middle, end, capacity, sink);
    }
    auto probe_map = index_column(std::move(pairs.first));
    auto build_map = index_column(std::move(pairs.second));
    if (begin != 0) {
      // Slice positions -> probe frame positions.
      probe_map = ColumnPtr(shift_positions(probe_map->view(), begin, env.stream, env.mr).release());
    }
    if (selection != nullptr) {
      // Narrowed probe positions -> probe frame positions.
      auto mapped = ::cudf::gather(::cudf::table_view{{selection->view()}}, probe_map->view(),
                                 ::cudf::out_of_bounds_policy::DONT_CHECK, env.stream, env.mr);
      probe_map = ColumnPtr(std::move(mapped->release().front()).release());
    }
    auto const total = static_cast<::cudf::size_type>(probe_map->size());
    auto const step = static_cast<::cudf::size_type>(std::min<std::uint64_t>(capacity, kMaximumPage));
    for (::cudf::size_type first = 0, last = 0; first < total; first = last) {
      last = page_end(first, step, total);
      auto page_probe = probe_map;
      auto page_build = build_map;
      if (first != 0 || last != total) {
        page_probe = std::make_shared<::cudf::column>(
            ::cudf::slice(probe_map->view(), {first, last}, env.stream).front(), env.stream,
            env.mr);
        page_build = std::make_shared<::cudf::column>(
            ::cudf::slice(build_map->view(), {first, last}, env.stream).front(), env.stream,
            env.mr);
      }
      auto const stop = prepared->build_left
                            ? !emit(env, left, right, page_build, page_probe, sink)
                            : !emit(env, left, right, page_probe, page_build, sink);
      if (stop) {
        ++env.equi_join.early_stops;
        return false;
      }
      ++emitted;
    }
    return true;
  }

  // Every (probe, build) pair of one run with no key, as pages of at most
  // `capacity` pairs; false when the sink stopped. Only one page's maps are
  // live at a time, so the product is never held whole.
  bool product(Env& env, Frame const& left, Frame const& right, std::uint64_t capacity,
               PageSink const& sink) const {
    if (filtering() && region.residuals.empty() && !generic_run) {
      // Both inputs have rows here, so every left row has a pair.
      matched->mark_all(env.stream);
      return true;
    }
    auto const& probe_frame = prepared->build_left ? right : left;
    auto const total =
        static_cast<std::uint64_t>(probe_frame.rows) * static_cast<std::uint64_t>(prepared->build_rows);
    auto const step = std::min<std::uint64_t>(capacity, kMaximumPage);
    for (std::uint64_t first = 0; first < total; first += step) {
      auto const rows = static_cast<::cudf::size_type>(std::min(step, total - first));
      auto pairs =
          product_row_pairs(first, rows, probe_frame.rows, prepared->build_rows, env.stream, env.mr);
      ColumnPtr const probe_map(std::move(pairs.outer));
      ColumnPtr const build_map(std::move(pairs.inner));
      auto const stop = prepared->build_left ? !emit(env, left, right, build_map, probe_map, sink)
                                   : !emit(env, left, right, probe_map, build_map, sink);
      if (stop) {
        ++env.equi_join.early_stops;
        return false;
      }
      ++emitted;
    }
    return true;
  }

  mutable std::uint64_t emitted{};
  // The LEFT match state the current run marks (null for an INNER join).
  mutable MatchState* matched{};

  // The left rows `state` never matched, null-extended, as pages of at most
  // the page capacity; false when the sink stopped.
  bool unmatched(Env& env, Frame const& left, MatchState const& state,
                 PageSink const& sink) const {
    auto pending_left = left;
    add_membership_errors(env, pending_left, state.unresolved_errors(env));
    if (filtering()) {
      // SEMI (ANTI): the left rows some (no) pair matched, once each.
      auto const rows = state.possible_rows(region.semi_join, env.stream, env.mr);
      ++env.equi_join.pages;
      return emit_left_rows(env, pending_left, rows->view(), page_capacity(env, left, left), sink);
    }
    auto const positions = state.possible_rows(false, env.stream, env.mr);
    auto const total = positions->size();
    if (total == 0) return true;
    auto const step = static_cast<::cudf::size_type>(std::min<std::uint64_t>(
        page_capacity(env, left, *null_right), static_cast<std::uint64_t>(total)));
    for (::cudf::size_type begin = 0, end = 0; begin < total; begin = end) {
      end = page_end(begin, step, total);
      auto const map = std::make_shared<::cudf::column>(
          ::cudf::slice(positions->view(), {begin, end}).front(), env.stream, env.mr);
      ++env.equi_join.pages;
      if (!sink(pair_frame(env, pending_left, *null_right, map, nullptr))) return false;
    }
    return true;
  }

  // Every pair of one run (and at least one, possibly empty, page); false
  // when the sink stopped the run.
  bool pairs(Env& env, Frame const& left, Frame const& right, PageSink const& sink) {
    auto const& probe_frame = prepared->build_left ? right : left;
    emitted = 0;
    generic_run = prepared->build_error || (filtering() && right_has_membership_errors);
    std::vector<std::unique_ptr<::cudf::column>> probe_keys;
    if (probe_frame.rows != 0 && prepared->build_rows != 0 && !keyless() && !generic_run) {
      try {
        probe_keys = keys(env, probe_frame, !prepared->build_left);
      } catch (StatusError const& error) {
        if (!is_row_error(error)) throw;
        generic_run = true;
      }
    }
    if (probe_frame.rows != 0 && prepared->build_rows != 0 && (keyless() || generic_run)) {
      if (!product(env, left, right, page_capacity(env, left, right), sink)) return false;
    } else if (probe_frame.rows != 0 && prepared->build_rows != 0) {
      auto const selection = probe_selection(env, probe_keys, probe_frame.rows);
      auto const rows = selection == nullptr ? probe_frame.rows
                                             : static_cast<::cudf::size_type>(selection->size());
      if (rows != 0 && !probe(env, left, right, probe_keys, selection, 0, rows,
                              page_capacity(env, left, right), sink)) {
        return false;
      }
    }
    if (emitted == 0) {
      auto empty = [] {
        return ColumnPtr(::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32}).release());
      };
      return emit(env, left, right, empty(), empty(), sink);
    }
    return true;
  }

  // Position i of `left` paired with position i of `right`, i < min(left
  // rows, right rows), as pages of at most the page capacity (at least one,
  // possibly empty, page); false when the sink stopped. Each input holds its
  // rank's rows in rank order, so these are the pairs of equal ranks.
  bool positional_pairs(Env& env, Frame const& left, Frame const& right,
                        PageSink const& sink) const {
    auto const total = std::min(left.rows, right.rows);
    auto const step = static_cast<::cudf::size_type>(page_capacity(env, left, right));
    ::cudf::size_type first = 0;
    do {
      auto const last = total == 0 ? 0 : page_end(first, step, total);
      ++env.equi_join.pages;
      env.equi_join.pairs += static_cast<std::uint64_t>(last - first);
      if (!sink(positional_pair_frame(env, left, right, first, last))) {
        ++env.equi_join.early_stops;
        return false;
      }
      first = last;
    } while (first < total);
    return true;
  }

  void run(Env& env, Frame const& left, Frame const& right, Streamed streamed,
           PageSink const& sink) {
    ++env.equi_join.runs;
    if (positional) {
      // Ranks are positions in a whole WINDOW output: both inputs resident.
      if (streamed != Streamed::kNone) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "positional rank join over a streamed input");
      }
      (void)positional_pairs(env, left, right, sink);
      return;
    }
    right_has_membership_errors = right.row_errors != nullptr &&
        any_marked(env, right.row_errors->view());
    if (!prepared->decided) {
      // The resident input builds; with both resident, the one with fewer
      // rows (the right one on a tie).
      prepared->build_left = streamed == Streamed::kRight ||
                   (streamed == Streamed::kNone && left.rows < right.rows);
      try {
        build(env, prepared->build_left ? left : right);
      } catch (StatusError const& error) {
        if (!is_row_error(error)) throw;
        prepared->build_error = true;
      }
      prepared->decided = true;
    } else if (streamed == (prepared->build_left ? Streamed::kLeft : Streamed::kRight)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "EQUI_JOIN build side moved between runs");
    }
    auto const& build_frame = prepared->build_left ? left : right;
    if (build_frame.rows != prepared->build_rows || &build_frame != prepared->frame) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "EQUI_JOIN build frame changed between runs");
    }
    if (!region.preserves_left()) {
      matched = nullptr;
      (void)pairs(env, left, right, sink);
      return;
    }
    if (region.left_join && !null_right.has_value()) null_right = null_columns(env, right);
    if (streamed == Streamed::kLeft) {
      // The left input moves (a streamed chunk or an upstream page) and
      // probes the whole right build here, so its match state is complete
      // at the end of the run and its unmatched rows are emitted now.
      MatchState local{left.rows, env.stream, env.mr};
      matched = &local;
      auto const go_on = match(env, left, right, sink);
      matched = nullptr;
      if (go_on) (void)unmatched(env, left, local, sink);
      return;
    }
    // A resident left input meets the moving side over many runs: its state
    // accumulates until finish() (after the stream, or at the end of the
    // root's pass).
    if (matches == nullptr) {
      matches = std::make_unique<MatchState>(left.rows, env.stream, env.mr);
    } else if (matches->rows() != left.rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "LEFT join preserved frame changed");
    }
    pending = true;
    matched = matches.get();
    auto const go_on = match(env, left, right, sink);
    matched = nullptr;
    if (go_on && filtering()) {
      // A SEMI / ANTI join's rows wait for finish(); the run's page is empty.
      auto const none = ::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32});
      (void)emit_left_rows(env, left, none->view(), 1, sink);
    }
  }

  bool finish(Env& env, Frame const& left, PageSink const& sink) {
    if (!pending) return true;
    pending = false;
    if (matches->rows() != left.rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "LEFT join preserved frame changed");
    }
    auto const done = unmatched(env, left, *matches, sink);
    matches->clear(env.stream);
    return done;
  }
};

EquiJoinState::EquiJoinState(StagePlan const& plan, std::size_t stage)
    : impl_(std::make_unique<Impl>(plan, stage, plan.equi_join(stage),
                                   plan.strategy(stage).strategy == Strategy::kPositionalRankJoin)) {}

EquiJoinState::EquiJoinState(StagePlan const& plan, std::size_t stage,
                             EquiJoinRegion const& region)
    : impl_(std::make_unique<Impl>(plan, stage, region, false)) {}

EquiJoinState::~EquiJoinState() = default;

std::unique_ptr<PairJoinState> EquiJoinState::new_pass() const {
  auto pass = std::make_unique<EquiJoinState>(impl_->plan, impl_->stage, impl_->region);
  pass->impl_->positional = impl_->positional;
  pass->impl_->prepared = impl_->prepared;
  pass->impl_->null_right = impl_->null_right;
  return pass;
}

void EquiJoinState::run(Env& env, Frame const& left, Frame const& right, Streamed streamed,
                        PageSink const& sink) {
  impl_->run(env, left, right, streamed, sink);
}

bool EquiJoinState::unmatched_pending() const noexcept { return impl_->pending; }

bool EquiJoinState::finish(Env& env, Frame const& left, PageSink const& sink) {
  return impl_->finish(env, left, sink);
}

}

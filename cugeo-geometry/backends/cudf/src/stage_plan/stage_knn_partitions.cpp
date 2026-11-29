// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_knn_partitions.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "cudf_compat.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_fused.hpp"
#include "stage_plan/stage_knn_join.hpp"
#include "stage_plan/stage_page_end.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <chrono>
#include <memory>
#include <type_traits>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ColumnPtr = std::shared_ptr<::cudf::column>;

static_assert(std::is_same_v<::cudf::size_type, std::int32_t>, "page_end bounds INT32 positions");

std::unique_ptr<::cudf::column> gather_one(Env& env, ::cudf::column_view values,
                                         ::cudf::column_view map) {
  auto gathered = cudf_compat::gather(::cudf::table_view{{values}}, map,
                                      ::cudf::out_of_bounds_policy::DONT_CHECK,
                                      ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                      env.mr, env.mr);
  return std::move(gathered->release().front());
}

ColumnPtr copied(Env& env, ::cudf::column_view column, ::cudf::size_type begin, ::cudf::size_type end) {
  return std::make_shared<::cudf::column>(::cudf::slice(column, {begin, end}).front(), env.stream,
                                        env.mr);
}

}

KnnTargetPartitions::KnnTargetPartitions(StagePlan const& plan, std::size_t stage,
                                         RowErrorScope* scope)
    : plan_(plan),
      stage_(stage),
      region_(plan.knn_join(stage)),
      target_relation_(plan.relations()[region_.join].right),
      scope_(scope),
      candidates_(region_.k, region_.rank_absent_last) {}

void KnnTargetPartitions::add(Env& env, Frame const& left, Frame const& right) {
  ++env.knn_join.target_partitions;
  auto const timed = env.knn_join.timed;
  using Clock = std::chrono::steady_clock;
  auto const elapsed_ns = [](Clock::time_point since) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - since).count());
  };
  // Timed runs drain the stream at each bound so a time is its own work's,
  // not the work queued before it.
  auto const drain = [&] {
    if (timed) require_cuda(cudaStreamSynchronize(env.stream.get()), "KNN partition timing");
  };
  drain();
  auto const searched = timed ? Clock::now() : Clock::time_point{};
  KnnJoinState join{plan_, stage_, scope_};
  std::unique_ptr<::cudf::column> absent;
  join.run_positions(env, left, right, [&](::cudf::column_view queries, ::cudf::column_view targets,
                                           ::cudf::column_view distances) {
    if (queries.size() == 0) return true;
    drain();
    auto const started = timed ? Clock::now() : Clock::time_point{};
    auto frames = gather_one(env, right.row_ids->view(), targets);
    std::unique_ptr<::cudf::column> geometry;
    if (region_.rank_absent_last) {
      // Only an absent target's pair has a NULL geometry identity, which
      // ranks it among the NULL-distance places before the present targets.
      if (absent == nullptr) absent = join.absent_targets(env, right);
      auto const at = gather_one(env, absent->view(), targets);
      ::cudf::numeric_scalar<std::uint64_t> const none{0, false, env.stream, env.mr};
      geometry = ::cudf::copy_if_else(none, frames->view(), at->view(), env.stream, env.mr);
    }
    ::cudf::table_view const tile{
        {queries, distances, geometry != nullptr ? geometry->view() : frames->view(),
         frames->view()}};
    auto rows = own_relation(env, gather_relation(env, right, targets), target_relation_);
    auto const kept = candidates_.merge(tile, env.stream, env.mr);
    auto const staged =
        targets_.has_value() ? concatenate(env, {*targets_, rows}, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED) : rows;
    targets_ = own_relation(env, gather_relation(env, staged, kept->view()), target_relation_);
    ++env.knn_join.candidate_merges;
    if (timed) {
      drain();
      env.knn_join.candidate_ns += elapsed_ns(started);
    }
    return true;
  });
  if (auto raised = join.errored_queries(); raised != nullptr) errored_ = std::move(raised);
  if (timed) {
    drain();
    env.knn_join.partition_ns += elapsed_ns(searched);
  }
}

bool KnnTargetPartitions::emit(Env& env, Frame const& left,
                               PairJoinState::PageSink const& sink) {
  auto selected = candidates_.release();
  auto targets = std::move(targets_);
  targets_.reset();
  auto const errored = std::move(errored_);
  errored_.reset();
  if (errored != nullptr && selected != nullptr && selected->num_rows() != 0) {
    if (!targets.has_value() || targets->rows != selected->num_rows()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN candidate target rows");
    }
    auto const raised =
        gather_one(env, errored->view(), selected->view().column(KnnCandidates::kQuery));
    auto const kept =
        ::cudf::unary_operation(raised->view(), ::cudf::unary_operator::NOT, env.stream, env.mr);
    selected = cudf_compat::apply_retention_mask(selected->view(), kept->view(), env.stream,
                                                 env.mr);
    targets = filter_relation(env, *targets, kept->view());
  }
  auto const total = selected == nullptr ? ::cudf::size_type{0} : selected->num_rows();
  auto const emit_page = [&](Frame const& right, ColumnPtr queries, ColumnPtr positions,
                             ColumnPtr distances) {
    return KnnJoinState::emit_page(env, region_.join, left, right, std::move(queries),
                                   std::move(positions), std::move(distances), sink);
  };
  if (total == 0) {
    auto const empty = [](::cudf::type_id type) {
      return ColumnPtr(::cudf::make_empty_column(::cudf::data_type{type}).release());
    };
    return emit_page(empty_relation(env, target_relation_), empty(::cudf::type_id::INT32),
                     empty(::cudf::type_id::INT32), empty(::cudf::type_id::FLOAT64));
  }
  if (!targets.has_value() || targets->rows != total) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN candidate target rows");
  }
  auto const view = selected->view();
  auto const step = static_cast<::cudf::size_type>(std::min<std::uint64_t>(
      KnnJoinState::page_capacity(env, left, *targets), static_cast<std::uint64_t>(total)));
  for (::cudf::size_type begin = 0, end = 0; begin < total; begin = end) {
    end = page_end(begin, step, total);
    ::cudf::numeric_scalar<::cudf::size_type> const first{begin, true, env.stream, env.mr};
    auto positions = ColumnPtr(::cudf::sequence(end - begin, first, env.stream, env.mr).release());
    if (!emit_page(*targets, copied(env, view.column(KnnCandidates::kQuery), begin, end),
                   std::move(positions),
                   copied(env, view.column(KnnCandidates::kDistance), begin, end))) {
      return false;
    }
  }
  return true;
}

}

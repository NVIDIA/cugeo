// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_region_pair_source.hpp"

#include "api_boundary.hpp"
#include "pair_lease.hpp"
#include "prepared_point_region_count_consumer.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_capped_resource.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/unary.hpp>
#include <rmm/error.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <algorithm>
#include <chrono>
#include <optional>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

std::unique_ptr<::cudf::column> empty_int32() {
  return ::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32});
}

// Adds the host time since `started` to env.region_pair_cursors.ms.
void add_cursor_time(Env& env, std::chrono::steady_clock::time_point started) {
  env.region_pair_cursors.ms +=
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

class RegionPairSource final : public PairSource {
 public:
  RegionPairSource(Env& env, cugeo_geometry_cuda_index* probe, cugeo_geometry_cuda_index_info const& probe_info,
                   cugeo_geometry_cuda_index* resident, cugeo_geometry_cuda_index_info const& resident_info,
                   std::uint32_t operation, bool join_owned, double radius, bool resident_first,
                   RegionPairs pairs, std::uint64_t refused_capacity, bool keyed)
      : reusable_lease_(sdk_device_lease(env.retained_leases)),
        join_owned_(join_owned),
        decline_refusals_(pairs == RegionPairs::kAllOrDecline) {
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_region_pair_request>();
    request.operation = operation;
    if (operation == CUGEO_GEOMETRY_CUDA_DWITHIN) {
      request.radius = radius;
      if (resident_first) request.flags = CUGEO_GEOMETRY_CUDA_REGION_PAIR_RIGHT_FIRST;
    }
    if (pairs == RegionPairs::kFirstMatch) request.flags |= CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH;
    request.key_relation = keyed ? CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING
                                 : CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
    if (keyed) {
      request.expected_key_version_hi = resident_info.key_version_hi;
      request.expected_key_version_lo = resident_info.key_version_lo;
    }
    request.left_offset = 0;
    request.left_count = probe_info.rows;
    request.expected_left_identity = probe_info.region_identity;
    request.expected_right_identity = resident_info.region_identity;
    rmm::device_async_resource_ref ids_mr = env.mr;
    if (env.faults != nullptr && env.faults->refused_ids_bytes != 0) {
      ids_mr = capped_.emplace(env.mr, env.faults->refused_ids_bytes,
                               "injected refused region-pair id allocation");
    }
    // The refused id arrays halve, down to one entry, while they or the
    // cursor beside them do not fit; a smaller capacity only means more
    // advances.
    auto entries = pairs == RegionPairs::kFirstMatch ? std::min(probe_info.rows, refused_capacity)
                                                     : 0;
    for (;; entries /= 2, ++env.spatial_join.capacity_retries) {
      refused_left_.reset();
      refused_right_.reset();
      if (entries != 0) {
        try {
          for (auto* ids : {&refused_left_, &refused_right_}) {
            *ids = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT64},
                                             static_cast<::cudf::size_type>(entries),
                                             ::cudf::mask_state::UNALLOCATED, env.stream, ids_mr);
          }
        } catch (rmm::out_of_memory const&) {
          if (entries == 1) throw;
          continue;
        }
        request.refused_left_ids = refused_left_->mutable_view().data<std::uint64_t>();
        request.refused_right_ids = refused_right_->mutable_view().data<std::uint64_t>();
        request.refused_ids_stream = reinterpret_cast<CUstream>(env.stream.get());
        request.refused_capacity = entries;
      }
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
      env.spatial_call("create spatial join region-pair cursor");
      auto const started = std::chrono::steady_clock::now();
      auto const status = cugeo_geometry_cuda_region_pair_cursor_create(env.spatial, probe, resident, &request,
                                                          &cursor_, &stats, &diagnostic);
      add_cursor_time(env, started);
      if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && cursor_ != nullptr) break;
      if (status != CUGEO_GEOMETRY_CUDA_CAPACITY || entries <= 1) {
        throw_spatial_failure(status, diagnostic, "create spatial join region-pair cursor");
      }
    }
  }

  ~RegionPairSource() override {
    if (cursor_ == nullptr) return;
    if (!done_) {
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      (void)cugeo_geometry_cuda_region_pair_cursor_cancel(cursor_, &diagnostic);
    }
    cugeo_geometry_cuda_region_pair_cursor_release(cursor_);
  }

  std::optional<RowPairs> next(Env& env, std::uint64_t& capacity) override {
    if (done_) return std::nullopt;
    cugeo_geometry_cuda_result* raw{};
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_status status{};
    // A page that does not fit (CUGEO_GEOMETRY_CUDA_CAPACITY, nothing published) is
    // retried at half the capacity while the cursor stays active.
    for (;;) {
      env.spatial_call("advance spatial join region-pair cursor");
      diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
      auto const started = std::chrono::steady_clock::now();
      status = Env::inject_pair_capacity(&env)
                   ? (raw = nullptr, CUGEO_GEOMETRY_CUDA_CAPACITY)
                   : cugeo_geometry_cuda_region_pair_cursor_next(cursor_, capacity, &raw, &stats, &diagnostic);
      add_cursor_time(env, started);
      // Under ST_Intersects a page fails CUGEO_GEOMETRY_CUDA_UNSUPPORTED only for a pair
      // outside the exact numeric envelope (cugeo_geometry_cuda_region_pair_request).
      if (status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && decline_refusals_) {
        declined_ = done_ = true;
        return std::nullopt;
      }
      if (status != CUGEO_GEOMETRY_CUDA_CAPACITY || raw != nullptr || capacity <= 1) break;
      auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
      auto info_diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      require_spatial_status(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor_, &info, &info_diagnostic),
                             "spatial join region-pair cursor capacity");
      if (info.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) break;
      capacity = std::max<std::uint64_t>(1, capacity / 2);
      ++env.spatial_join.capacity_retries;
    }
    cugeo::geometry::cuda::result batch{raw};
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "advance spatial join region-pair cursor");
    }
    if (!batch) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "missing spatial join region-pair batch");
    }
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    status = cugeo_geometry_cuda_result_get_info(batch.get(), &info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || info.kind != CUGEO_GEOMETRY_CUDA_RESULT_PAIRS || info.length > capacity) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed spatial join region-pair batch");
    }
    RowPairs pairs{empty_int32(), empty_int32(), std::nullopt};
    if (info.length != 0) {
      auto lease = std::move(reusable_lease_);
      env.spatial_call("borrow spatial join region pairs");
      auto const rows = borrow_pair_rows(
          lease, batch.get(), env.stream,
          {info.length, env.cuda_context, env.device_ordinal},
          "borrow spatial join region pairs", "malformed spatial join region-pair lease");
      auto const length = static_cast<::cudf::size_type>(rows.length);
      auto const as_rows = [&](std::uint64_t const* ids) {
        return ::cudf::cast(::cudf::column_view{::cudf::data_type{::cudf::type_id::UINT64}, length, ids,
                                            nullptr, 0},
                          ::cudf::data_type{::cudf::type_id::INT32}, env.stream, env.mr);
      };
      pairs.points = as_rows(rows.left_rows);
      pairs.regions = as_rows(rows.right_rows);
      // The casts are ordered on the stream; release blocks until it drains.
      lease.release("release spatial join region pairs");
      reusable_lease_ = std::move(lease);
    }
    if (refused_left_ != nullptr) {
      // This advance's refusals, at the head of the arrays until the next one.
      auto const total = telemetry(env).refused_left_rows;
      auto const count = static_cast<::cudf::size_type>(total - refused_seen_);
      refused_seen_ = total;
      if (count != 0) {
        auto const as_rows = [&](std::unique_ptr<::cudf::column> const& ids) {
          return ::cudf::cast(::cudf::slice(ids->view(), {0, count}).front(),
                            ::cudf::data_type{::cudf::type_id::INT32}, env.stream, env.mr);
        };
        refused_ = RowPairs{as_rows(refused_left_), as_rows(refused_right_), std::nullopt};
      }
    }
    auto cursor_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("inspect spatial join region-pair cursor");
    status = cugeo_geometry_cuda_region_pair_cursor_get_info(cursor_, &cursor_info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "inspect spatial join region-pair cursor");
    }
    if (cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
      auto const completed = telemetry(env);
      if (join_owned_) {
        env.spatial_join.add_pairs(completed.bbox_candidate_pairs, completed.refinement_pairs,
                                   completed.exact_match_pairs);
      }
      done_ = true;
    } else if (cursor_info.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
      throw StatusError(map_spatial_status(cursor_info.terminal_status),
                        "terminal spatial join region-pair cursor state");
    }
    return pairs;
  }

  [[nodiscard]] bool declined() const noexcept override { return declined_; }

  [[nodiscard]] std::optional<RowPairs> refused(Env&) override {
    return std::exchange(refused_, std::nullopt);
  }

  [[nodiscard]] cugeo_geometry_cuda_region_pair_cursor_telemetry telemetry(Env& env) const {
    auto out = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("inspect spatial join region-pair cursor telemetry");
    auto const status = cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor_, &out, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "inspect spatial join region-pair cursor telemetry");
    }
    return out;
  }

 private:
  ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease> reusable_lease_;
  cugeo_geometry_cuda_region_pair_cursor* cursor_{};
  bool join_owned_{};
  bool decline_refusals_{};
  bool declined_{};
  bool done_{};
  // Declared before the arrays it allocates (StageFaults::refused_ids_bytes).
  std::optional<CappedDeviceResource> capped_;
  // A first-match cursor's refused id arrays, which each advance starts over,
  // the refused rows it has reported, and the last advance's refusals.
  std::unique_ptr<::cudf::column> refused_left_, refused_right_;
  std::uint64_t refused_seen_{};
  std::optional<RowPairs> refused_;
};

}

std::unique_ptr<PairSource> region_pair_source(Env& env, cugeo_geometry_cuda_index* probe,
                                               cugeo_geometry_cuda_index_info const& probe_info,
                                               cugeo_geometry_cuda_index* resident,
                                               cugeo_geometry_cuda_index_info const& resident_info,
                                               std::uint32_t operation, bool join_owned, double radius,
                                               bool resident_first, RegionPairs pairs,
                                               std::uint64_t refused_capacity, bool keyed) {
  ++env.spatial_join.region_pair_runs;
  auto source = std::make_unique<RegionPairSource>(env, probe, probe_info, resident,
                                                   resident_info, operation, join_owned, radius,
                                                   resident_first, pairs, refused_capacity, keyed);
  count_region_pair_cursor(env, source->telemetry(env));
  return source;
}

void count_region_pair_cursor(Env& env, cugeo_geometry_cuda_region_pair_cursor_telemetry const& telemetry) {
  auto& cursors = env.region_pair_cursors;
  if (telemetry.candidate_strategy >= cursors.strategies.size() ||
      telemetry.candidate_decline >= cursors.declines.size() ||
      Env::RegionPairCursors::kDeclineNames[telemetry.candidate_decline] == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "unrecognized region-pair cursor candidate strategy or decline");
  }
  ++cursors.opened;
  ++cursors.strategies[telemetry.candidate_strategy];
  ++cursors.declines[telemetry.candidate_decline];
}

}

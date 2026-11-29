// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "cugeo/geometry/cudf/memory_coordinator.hpp"

#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <algorithm>
#include <exception>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf {
namespace memory_detail {

using counter_array =
  std::array<memory_counter_snapshot, static_cast<std::size_t>(memory_category::count)>;
using stage_array =
  std::array<memory_counter_snapshot, static_cast<std::size_t>(execution_stage::count)>;

constexpr auto category_index(memory_category value) noexcept
{
  return static_cast<std::size_t>(value);
}

constexpr auto stage_index(execution_stage value) noexcept
{
  return static_cast<std::size_t>(value);
}

inline std::uint64_t checked_add(std::uint64_t left,
                                 std::uint64_t right,
                                 execution_stage stage,
                                 memory_category category)
{
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    throw memory_error{
      memory_error_code::arithmetic_overflow, stage, category, right, 0};
  }
  return left + right;
}

inline void add_counter(memory_counter_snapshot& counter,
                        std::uint64_t amount,
                        execution_stage stage,
                        memory_category category)
{
  counter.live  = checked_add(counter.live, amount, stage, category);
  counter.total = checked_add(counter.total, amount, stage, category);
  counter.peak  = std::max(counter.peak, counter.live);
}

inline void subtract_counter(memory_counter_snapshot& counter, std::uint64_t amount) noexcept
{
  if (amount > counter.live) { std::terminate(); }
  counter.live -= amount;
}

inline void increment_saturating(std::uint64_t& value) noexcept
{
  if (value != std::numeric_limits<std::uint64_t>::max()) { ++value; }
}

inline void enter_terminal_stage(memory_counter_snapshot& counter) noexcept
{
  increment_saturating(counter.total);
  counter.peak = std::max<std::uint64_t>(counter.peak, 1);
}

inline std::uint64_t nonnegative(std::int64_t value, bool& valid) noexcept
{
  if (value < 0) {
    valid = false;
    return 0;
  }
  return static_cast<std::uint64_t>(value);
}

inline std::size_t checked_size(std::uint64_t value)
{
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw memory_error{memory_error_code::arithmetic_overflow,
                       execution_stage::admitted,
                       memory_category::query_relational,
                       value,
                       std::numeric_limits<std::size_t>::max()};
  }
  return static_cast<std::size_t>(value);
}

}

// The coordinator sources name these helpers and records unqualified.
using namespace memory_detail;

struct export_resource_lifetime {
  void created() noexcept
  {
    std::lock_guard lock{mutex};
    increment_saturating(live);
    increment_saturating(constructed);
  }

  void retired() noexcept
  {
    std::lock_guard lock{mutex};
    if (live == 0) std::terminate();
    --live;
    increment_saturating(destroyed);
  }

  [[nodiscard]] std::array<std::uint64_t, 3> snapshot() const noexcept
  {
    std::lock_guard lock{mutex};
    return {live, constructed, destroyed};
  }

  mutable std::mutex mutex;
  std::uint64_t live{};
  std::uint64_t constructed{};
  std::uint64_t destroyed{};
};

struct allocation_gate_state {
  explicit allocation_gate_state(rmm::mr::limiting_resource_adaptor& value) noexcept
    : upstream{&value}
  {
  }

  rmm::mr::limiting_resource_adaptor* upstream;
  mutable std::mutex mutex;
  bool sealed{};
};

class allocation_gate_resource final {
 public:
  explicit allocation_gate_resource(rmm::mr::limiting_resource_adaptor& upstream)
    : state_{std::make_shared<allocation_gate_state>(upstream)}
  {
  }

  RMM_CONSTEXPR_FRIEND void get_property(allocation_gate_resource const&,
                                         ::cuda::mr::device_accessible) noexcept
  {
  }

  friend bool operator==(allocation_gate_resource const& left,
                         allocation_gate_resource const& right) noexcept
  {
    return left.state_ == right.state_;
  }

  friend bool operator!=(allocation_gate_resource const& left,
                         allocation_gate_resource const& right) noexcept
  {
    return !(left == right);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment)
  {
    std::lock_guard lock{state_->mutex};
    if (state_->sealed) { throw std::bad_alloc{}; }
    return rmm::device_async_resource_ref{*state_->upstream}.allocate_sync(
      bytes, alignment);
  }

  void deallocate_sync(void* pointer,
                       std::size_t bytes,
                       std::size_t alignment) noexcept
  {
    std::lock_guard lock{state_->mutex};
    rmm::device_async_resource_ref{*state_->upstream}.deallocate_sync(
      pointer, bytes, alignment);
  }

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment)
  {
    std::lock_guard lock{state_->mutex};
    if (state_->sealed) { throw std::bad_alloc{}; }
    return rmm::device_async_resource_ref{*state_->upstream}.allocate(
      stream, bytes, alignment);
  }

  void deallocate(::cuda::stream_ref stream,
                  void* pointer,
                  std::size_t bytes,
                  std::size_t alignment) noexcept
  {
    std::lock_guard lock{state_->mutex};
    rmm::device_async_resource_ref{*state_->upstream}.deallocate(
      stream, pointer, bytes, alignment);
  }

  template <class Function>
  decltype(auto) inspect(Function&& function) const
  {
    std::lock_guard lock{state_->mutex};
    return std::forward<Function>(function)();
  }

  template <class Commit>
  void seal_for_promotion(Commit&& commit)
  {
    std::lock_guard lock{state_->mutex};
    if (state_->sealed) { throw std::bad_alloc{}; }
    commit();
    state_->sealed = true;
  }

 private:
  std::shared_ptr<allocation_gate_state> state_;
};

static_assert(::cuda::mr::resource_with<allocation_gate_resource,
                                     ::cuda::mr::device_accessible>);

struct query_resource_state {
  rmm::mr::statistics_resource_adaptor upstream_tracking;
  rmm::mr::limiting_resource_adaptor limit;
  std::uint64_t envelope_bytes;
  allocation_gate_resource gate;
  std::shared_ptr<export_resource_lifetime> export_lifetime{};

  query_resource_state(rmm_upstream_resource upstream,
                       std::uint64_t envelope,
                       std::size_t accounting_granularity = 256,
                       std::shared_ptr<export_resource_lifetime> lifetime = {})
    : upstream_tracking{std::move(upstream)},
      limit{rmm_upstream_resource{upstream_tracking}, checked_size(envelope),
            accounting_granularity},
      envelope_bytes{envelope},
      gate{limit},
      export_lifetime{std::move(lifetime)}
  {
    if (export_lifetime) {
      export_lifetime->created();
    }
  }

  ~query_resource_state()
  {
    if (export_lifetime) {
      export_lifetime->retired();
    }
  }

  [[nodiscard]] relational_memory_telemetry telemetry_unlocked() const noexcept
  {
    auto const bytes       = upstream_tracking.get_bytes_counter();
    auto const allocations = upstream_tracking.get_allocations_counter();
    bool counters_valid    = true;
    relational_memory_telemetry result{};
    result.envelope_bytes              = envelope_bytes;
    result.charged_live_bytes          = limit.get_allocated_bytes();
    result.upstream_live_bytes         = nonnegative(bytes.value, counters_valid);
    result.upstream_peak_bytes         = nonnegative(bytes.peak, counters_valid);
    result.upstream_total_bytes        = nonnegative(bytes.total, counters_valid);
    result.upstream_live_allocations   = nonnegative(allocations.value, counters_valid);
    result.upstream_peak_allocations   = nonnegative(allocations.peak, counters_valid);
    result.upstream_total_allocations  = nonnegative(allocations.total, counters_valid);
    result.within_envelope = counters_valid &&
                             result.charged_live_bytes <= result.envelope_bytes &&
                             result.upstream_live_bytes <= result.charged_live_bytes &&
                             result.upstream_peak_bytes <= result.envelope_bytes;
    result.fully_retired = result.charged_live_bytes == 0 &&
                           result.upstream_live_bytes == 0 &&
                           result.upstream_live_allocations == 0;
    return result;
  }

  [[nodiscard]] relational_memory_telemetry telemetry() const noexcept
  {
    return gate.inspect([&] { return telemetry_unlocked(); });
  }

  template <class Commit>
  void seal_for_promotion(Commit&& commit)
  {
    gate.seal_for_promotion([&] {
      auto const snapshot = telemetry_unlocked();
      commit(snapshot);
    });
  }
};

namespace memory_detail {

struct active_query_record {
  query_envelope envelope{};
  execution_stage stage{execution_stage::admitted};
  std::uint64_t spatial_live{};
  std::uint64_t spatial_peak{};
  bool published{};
  std::uint64_t retained_spatial{};
  std::uint64_t retained_relational{};
  std::uint64_t unique_relational_allocations{};
  std::uint64_t export_device_ceiling{};
};

struct active_export_record {
  std::uint64_t source_result_id{};
  std::uint64_t admitted_device_bytes{};
};

struct external_input_key {
  std::uintptr_t cuda_context{};
  std::uintptr_t allocation_base{};

  friend bool operator<(external_input_key const& left,
                        external_input_key const& right) noexcept
  {
    return std::tie(left.cuda_context, left.allocation_base) <
           std::tie(right.cuda_context, right.allocation_base);
  }
};

struct external_input_record {
  std::uint64_t allocation_bytes{};
  std::uintptr_t owner_key{};
  std::uint64_t references{};
};

struct active_input_record {
  std::uint64_t owned_device_bytes{};
  std::uint64_t external_device_bytes{};
  std::vector<external_input_key> external_allocations{};
};

struct coordinator_values {
  std::uint64_t admitted_device_bytes{};
  std::uint64_t peak_live_queries{};
  std::uint64_t admitted_queries{};
  std::uint64_t rejected_queries{};
  std::uint64_t peak_live_inputs{};
  std::uint64_t admitted_inputs{};
  std::uint64_t rejected_inputs{};
  std::uint64_t live_queries{};
  std::uint64_t live_results{};
  std::uint64_t peak_live_results{};
  std::uint64_t published_results{};
  std::uint64_t retired_results{};
  std::uint64_t live_exports{};
  std::uint64_t peak_live_exports{};
  std::uint64_t admitted_exports{};
  std::uint64_t rejected_exports{};
  std::uint64_t next_query_id{1};
  std::uint64_t next_input_id{1};
  std::uint64_t next_export_id{1};
  counter_array categories{};
  stage_array stages{};
  std::map<std::uint64_t, active_query_record> active{};
  std::map<std::uint64_t, active_input_record> active_inputs{};
  std::map<std::uint64_t, active_export_record> active_exports{};
  std::map<external_input_key, external_input_record> external_inputs{};
};

struct normalized_input_request {
  std::uint64_t owned_device_bytes{};
  std::uint64_t external_device_bytes{};
  std::vector<std::pair<external_input_key, external_input_record>> external{};
};

}

struct coordinator_state {
  explicit coordinator_state(bootstrap_envelope value,
                             memory_failure_injection injection)
    : bootstrap{value}, failure_injection{injection},
      export_lifetime{std::make_shared<export_resource_lifetime>()}
  {
    values.admitted_device_bytes = value.process_device_obligations_bytes;
    auto& process = values.categories[category_index(memory_category::process_device)];
    process.live = process.peak = process.total = value.process_device_obligations_bytes;
    auto& host = values.categories[category_index(memory_category::process_pinned_host)];
    host.live = host.peak = host.total = value.pinned_host_reserved_bytes;
  }

  [[nodiscard]] std::shared_ptr<export_resource_lifetime>
  export_resource_lifetime_handle() const noexcept
  {
    return export_lifetime;
  }

  [[nodiscard]] bool fail_export_resource_initialization()
  {
    std::lock_guard lock{mutex};
    increment_saturating(export_resource_initialization_attempts);
    return failure_injection.fail_export_resource_initialization_on_attempt != 0 &&
           export_resource_initialization_attempts ==
             failure_injection.fail_export_resource_initialization_on_attempt;
  }

  // Retained results can briefly leave admitted bytes above the cap, since
  // they are charged once they already exist.
  [[nodiscard]] std::uint64_t available_device_bytes() const noexcept
  {
    return values.admitted_device_bytes < bootstrap.device_cap_bytes
             ? bootstrap.device_cap_bytes - values.admitted_device_bytes
             : 0;
  }

  [[nodiscard]] std::uint64_t admit(query_envelope envelope);
  [[nodiscard]] std::uint64_t admit_input(normalized_input_request request);
  void transition(std::uint64_t id, execution_stage next);
  void reconcile_spatial(std::uint64_t id, spatial_reconciliation_input const& input);
  [[nodiscard]] active_query_record query(std::uint64_t id) const;
  void publish_result(std::uint64_t id,
                      relational_memory_telemetry const& relational,
                      std::uint64_t export_device_ceiling);
  [[nodiscard]] active_query_record result(std::uint64_t id) const;
  void reconcile_result_spatial(std::uint64_t id,
                                spatial_reconciliation_input const& input);
  [[nodiscard]] std::uint64_t admit_export(std::uint64_t result_id,
                                           export_request request);
  [[nodiscard]] active_export_record export_record(std::uint64_t id) const;
  void reject_export() noexcept;
  void release_export(std::uint64_t id) noexcept;
  [[nodiscard]] persistent_input_telemetry input(std::uint64_t id) const;
  void release_input_owned_bytes(std::uint64_t id, std::uint64_t bytes);
  void release_input(std::uint64_t id) noexcept;
  void release(std::uint64_t id, execution_stage final_stage) noexcept;
  void release_result(std::uint64_t id) noexcept;
  [[nodiscard]] coordinator_telemetry telemetry() const;

  bootstrap_envelope bootstrap;
  memory_failure_injection failure_injection;
  std::shared_ptr<export_resource_lifetime> export_lifetime;
  std::uint64_t export_resource_initialization_attempts{};
  std::uint64_t export_record_insertion_attempts{};
  mutable std::mutex mutex;
  coordinator_values values;
};

}

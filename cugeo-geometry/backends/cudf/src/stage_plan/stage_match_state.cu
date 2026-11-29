// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_match_state.hpp"

#include "cuda_failure.hpp"

#include <cub/device/device_for.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cudf/column/column_factories.hpp>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cuda_runtime_api.h>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

constexpr std::uint8_t kMatched = 1;
constexpr std::uint8_t kErrored = 2;

cudaStream_t raw(::cuda::stream_ref stream) noexcept { return stream.get(); }

// One kernel sets one bit, so the threads that share a row store the same
// byte.
struct SetBit final {
  std::int32_t const* positions;
  std::uint8_t* states;
  std::uint8_t bit;
  __device__ void operator()(std::int32_t i) const { states[positions[i]] |= bit; }
};

struct SetEvery final {
  std::uint8_t* states;
  std::uint8_t bit;
  __device__ void operator()(std::int32_t row) const { states[row] |= bit; }
};

struct Selected final {
  std::uint8_t const* states;
  bool matched;
  __device__ bool operator()(std::int32_t row) const {
    return matched ? states[row] != 0 : (states[row] & kMatched) == 0;
  }
};

struct SelectedCount final {
  Selected selected;
  __device__ std::int32_t operator()(std::int32_t row) const { return selected(row) ? 1 : 0; }
};

// A selected row in the low word, an errored row no match resolved in the
// high word.
struct SelectedAndUnresolvedCount final {
  Selected selected;
  __device__ std::int64_t operator()(std::int32_t row) const {
    auto const state = selected.states[row];
    return (selected(row) ? 1 : 0) +
           ((state & kErrored) != 0 && (state & kMatched) == 0 ? std::int64_t{1} << 32 : 0);
  }
};

// The sum of `flags` over [0, rows), read back to the host.
template <typename Sum, typename Flags>
Sum count(Flags flags, ::cudf::size_type rows, rmm::device_buffer& word, ::cuda::stream_ref stream,
          rmm::device_async_resource_ref mr) {
  auto* sum = static_cast<Sum*>(word.data());
  std::size_t bytes{};
  require_cuda(cub::DeviceReduce::Sum(nullptr, bytes, flags, sum, rows, raw(stream)),
               "size pair join match count");
  rmm::device_buffer scratch(bytes, stream, mr);
  require_cuda(cub::DeviceReduce::Sum(scratch.data(), bytes, flags, sum, rows, raw(stream)),
               "count pair join matched rows");
  Sum host{};
  require_cuda(cudaMemcpyAsync(&host, sum, sizeof(host), cudaMemcpyDeviceToHost, raw(stream)),
               "download pair join match count");
  require_cuda(cudaStreamSynchronize(raw(stream)), "complete pair join match count");
  return host;
}

}

MatchState::MatchState(::cudf::size_type rows, ::cuda::stream_ref stream,
                       rmm::device_async_resource_ref mr)
    : rows_(rows), states_(static_cast<std::size_t>(rows), stream, mr) {
  clear(stream);
}

void MatchState::clear(::cuda::stream_ref stream) {
  error_names_.reset();
  error_list_.reset();
  error_witnesses_.clear();
  error_witness_rows_ = maximum_error_append_ = 0;
  if (rows_ == 0) return;
  require_cuda(cudaMemsetAsync(states_.data(), 0, states_.size(), raw(stream)),
               "clear LEFT join match state");
}

std::uint64_t MatchState::spill(::cuda::stream_ref stream) {
  if (spilled_) return 0;
  host_states_.resize(states_.size());
  if (!host_states_.empty()) {
    require_cuda(cudaMemcpyAsync(host_states_.data(), states_.data(), states_.size(),
                                 cudaMemcpyDeviceToHost, raw(stream)),
                 "spill LEFT join match state");
    require_cuda(cudaStreamSynchronize(raw(stream)), "spill LEFT join match state");
  }
  auto const released = static_cast<std::uint64_t>(states_.size());
  states_ = rmm::device_buffer{0, stream, states_.memory_resource()};
  spilled_ = true;
  return released;
}

void MatchState::restore(::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  if (!spilled_) return;
  rmm::device_buffer states(host_states_.size(), stream, mr);
  if (!host_states_.empty()) {
    require_cuda(cudaMemcpyAsync(states.data(), host_states_.data(), host_states_.size(),
                                 cudaMemcpyHostToDevice, raw(stream)),
                 "restore LEFT join match state");
    require_cuda(cudaStreamSynchronize(raw(stream)), "restore LEFT join match state");
  }
  states_ = std::move(states);
  host_states_ = {};
  spilled_ = false;
}

void MatchState::mark_all(::cuda::stream_ref stream) {
  if (rows_ == 0) return;
  SetEvery const op{static_cast<std::uint8_t*>(states_.data()), kMatched};
  require_cuda(cub::DeviceFor::Bulk(rows_, op, raw(stream)), "mark every LEFT join row");
}

void MatchState::set(::cudf::column_view positions, std::uint8_t bit, ::cuda::stream_ref stream) {
  if (positions.size() == 0) return;
  if (positions.type().id() != ::cudf::type_id::INT32 || positions.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "LEFT join match positions");
  }
  SetBit const op{positions.data<std::int32_t>(), static_cast<std::uint8_t*>(states_.data()),
                  bit};
  require_cuda(cub::DeviceFor::Bulk(positions.size(), op, raw(stream)),
               "mark LEFT join matches");
}

void MatchState::mark(::cudf::column_view positions, ::cuda::stream_ref stream) {
  set(positions, kMatched, stream);
}

std::unique_ptr<::cudf::column> MatchState::possible_rows(bool matched, ::cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr,
                                                     std::int32_t* unresolved) const {
  auto const type = ::cudf::data_type{::cudf::type_id::INT32};
  if (unresolved != nullptr) *unresolved = 0;
  if (rows_ == 0) return ::cudf::make_empty_column(type);
  Selected const selected{static_cast<std::uint8_t const*>(states_.data()), matched};
  auto const rows = thrust::make_counting_iterator(std::int32_t{0});
  // Count, then select exactly that many positions (one scratch word holds
  // the count, then the number selected). Unresolved errors share the read.
  rmm::device_buffer word(sizeof(std::int64_t), stream, mr);
  std::int32_t host{};
  if (unresolved != nullptr && error_names_ != nullptr) {
    auto const both = count<std::int64_t>(
        thrust::make_transform_iterator(rows, SelectedAndUnresolvedCount{selected}), rows_, word,
        stream, mr);
    host = static_cast<std::int32_t>(both & 0xffffffff);
    *unresolved = static_cast<std::int32_t>(both >> 32);
  } else {
    host = count<std::int32_t>(thrust::make_transform_iterator(rows, SelectedCount{selected}),
                               rows_, word, stream, mr);
  }
  auto positions =
      ::cudf::make_numeric_column(type, host, ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (host == 0) return positions;
  std::size_t bytes{};
  auto* out = positions->mutable_view().data<std::int32_t>();
  auto* selected_count = static_cast<std::int32_t*>(word.data());
  require_cuda(cub::DeviceSelect::If(nullptr, bytes, rows, out, selected_count, rows_, selected,
                                     raw(stream)),
               "size pair join match selection");
  rmm::device_buffer selection(bytes, stream, mr);
  require_cuda(cub::DeviceSelect::If(selection.data(), bytes, rows, out, selected_count, rows_,
                                     selected, raw(stream)),
               "select pair join matched rows");
  return positions;
}

}

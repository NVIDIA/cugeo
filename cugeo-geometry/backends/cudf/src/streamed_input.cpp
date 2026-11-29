// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "streamed_input.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "execute_preflight.hpp"
#include "input_retirement.hpp"
#include "native_bound_field_resolver.hpp"
#include "process_identity.hpp"
#include "status_classes.hpp"
#include "table_records.hpp"

#include <cuda_runtime_api.h>
#include <cugeo/geometry/cuda/api.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iterator>
#include <limits>
#include <utility>

namespace cugeo::geometry::cudf::detail {
namespace {

// Signed Int64 COUNT/SUM results must be able to hold any streamed row count.
constexpr auto kMaximumStreamedRows =
    static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());

struct ReturnedChunk final {
  cugeo_geometry_cudf_table* table{};
  ~ReturnedChunk() {
    if (table != nullptr) release_table(table);
  }
};

}

std::pmr::vector<std::size_t> streamed_input_slots(
    ProgramTableBinding const& binding, cugeo_geometry_cudf_table const* table,
    std::pmr::memory_resource* resource) {
  std::pmr::vector<std::size_t> slots(resource);
  for (std::size_t slot = 0; slot < binding.inputs().size(); ++slot) {
    if (binding.inputs()[slot].table == table) slots.push_back(slot);
  }
  if (slots.empty()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "program does not stream the supplied input");
  }
  return slots;
}

void validate_chunk_stream(cugeo_geometry_cudf_execute_desc const& descriptor,
                           cugeo_geometry_cudf_table_chunk_stream const& stream) {
  require_header(stream, "streamed input ABI");
  if (!reserved_zero(stream.reserved, std::size(stream.reserved))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "streamed input reserved");
  }
  if (stream.reserved0 != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "streamed input reserved");
  }
  if (stream.next == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "streamed input producer");
  }
  bool const replay_consistent =
      (stream.replay == CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_FORWARD_ONLY && stream.rewind == nullptr) ||
      (stream.replay == CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE && stream.rewind != nullptr);
  if (!replay_consistent) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "streamed input replay");
  }
  if (descriptor.inputs == nullptr ||
      stream.input_ordinal >= descriptor.input_count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "streamed input ordinal");
  }
  if (stream.total_rows > kMaximumStreamedRows ||
      stream.first_source_row >
          std::numeric_limits<std::uint64_t>::max() - stream.total_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "streamed input row domain");
  }
}

StreamedInputFeed::StreamedInputFeed(
    std::unique_ptr<ProgramTableBinding> complete)
    : binding_(std::move(complete)) {
  if (binding_ == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "complete input binding");
  }
}

StreamedInputFeed::StreamedInputFeed(cugeo_geometry_cudf_context* context,
                                     cugeo_geometry_cudf_program* program,
                                     cugeo_geometry_cudf_execute_desc const& descriptor,
                                     cugeo_geometry_cudf_table_chunk_stream const& stream,
                                     std::unique_ptr<ProgramTableBinding> first,
                                     std::pmr::memory_resource* resource,
                                     StageProgramBinder const* stage_binder)
    : binding_(std::move(first)), context_(context), program_(program),
      descriptor_(descriptor), inputs_(resource), input_ids_(resource),
      stream_(&stream), resource_(resource), stage_binder_(stage_binder),
      ordinals_(resource), boundaries_(resource) {
  if (binding_ == nullptr || context_ == nullptr || program_ == nullptr ||
      resource_ == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "streamed input binding");
  }
  validate_chunk_stream(descriptor, stream);
  inputs_.assign(descriptor.inputs, descriptor.inputs + descriptor.input_count);
  // Later chunks are admitted after the producer has run; never depend on
  // caller-owned identifier bytes beyond the first admission.
  input_ids_.reserve(inputs_.size());
  for (auto& input : inputs_) {
    auto const* data = input.input_id.data;
    input_ids_.emplace_back(data, data + input.input_id.size);
    input.input_id.data = input_ids_.back().data();
  }
  descriptor_.inputs = inputs_.data();
  auto const* table = inputs_[static_cast<std::size_t>(stream.input_ordinal)].table;
  streamed_slot_ = streamed_input_slots(*binding_, table, resource_).front();
  for (std::size_t ordinal = 0; ordinal < inputs_.size(); ++ordinal) {
    if (inputs_[ordinal].table == table) ordinals_.push_back(ordinal);
  }
  first_source_row_ = stream.first_source_row;
  chunk_rows_ = binding_->inputs()[streamed_slot_].rows;
  total_rows_ = stream.total_rows;
  if (chunk_rows_ > total_rows_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "streamed input first chunk rows");
  }
  check_boundary();
}

namespace {

std::uint64_t saturating_add(std::uint64_t a, std::uint64_t b) noexcept {
  return a > std::numeric_limits<std::uint64_t>::max() - b
             ? std::numeric_limits<std::uint64_t>::max()
             : a + b;
}

// Device bytes a chunk table holds: its CUDA-resident column buffers and
// what the spatial SDK reports for each distinct geometry object (owned
// and borrowed). An object the SDK cannot describe counts nothing.
std::uint64_t chunk_device_bytes(cugeo_geometry_cudf_table const& table, void* spatial_context) noexcept {
  std::uint64_t bytes = 0;
  auto const& metadata = table.metadata();
  for (auto const& column : metadata.columns) {
    if (column.residency != CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA) continue;
    for (auto const part : {column.values_bytes, column.text_offsets_bytes,
                            column.text_chars_bytes, column.validity.byte_length}) {
      bytes = saturating_add(bytes, part);
    }
  }
  if (spatial_context == nullptr) return bytes;
  std::vector<std::uintptr_t> seen;
  for (auto const& geometry : metadata.geometries) {
    auto const handle = geometry.provider_object_handle;
    if (handle == 0 || std::find(seen.begin(), seen.end(), handle) != seen.end()) continue;
    seen.push_back(handle);
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    if (cugeo_geometry_cuda_geometry_get_info(static_cast<cugeo_geometry_cuda_context*>(spatial_context),
                                reinterpret_cast<cugeo_geometry_cuda_geometry*>(handle), &info,
                                &diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      continue;
    }
    bytes = saturating_add(bytes, info.owned_device_bytes);
  }
  return bytes;
}

}

void StreamedInputFeed::measure_chunks(void* spatial_context) {
  if (!streamed()) return;
  spatial_context_ = spatial_context;
  measure_current_chunk();
}

void StreamedInputFeed::measure_current_chunk() noexcept {
  if (!streamed() || binding_ == nullptr || streamed_slot_ >= binding_->inputs().size()) return;
  auto const* table = binding_->inputs()[streamed_slot_].table;
  if (table == nullptr) return;
  try {
    largest_chunk_bytes_ =
        std::max(largest_chunk_bytes_, chunk_device_bytes(*table, spatial_context_));
  } catch (...) {
    // A chunk that cannot be measured leaves the largest so far.
  }
}

StreamedInputFeed::~StreamedInputFeed() {
  if (binding_ == nullptr || quarantine_ == nullptr) return;
  if (cudaStreamSynchronize(retirement_stream_.get()) != cudaSuccess) {
    quarantine_(quarantine_state_);
    (void)binding_.release();
  }
}

void StreamedInputFeed::retire_on_failure(::cuda::stream_ref stream,
                                          void (*quarantine)(void*) noexcept,
                                          void* quarantine_state) noexcept {
  retirement_stream_ = stream;
  quarantine_ = quarantine;
  quarantine_state_ = quarantine_state;
}

ProgramTableBinding const& StreamedInputFeed::binding() const {
  if (binding_ == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "streamed input binding");
  }
  return *binding_;
}

void StreamedInputFeed::select_streamed_input(std::size_t input_index) {
  if (stream_ != nullptr) {
    if (binding_ == nullptr || input_index >= binding_->inputs().size() ||
        binding_->inputs()[input_index].table != binding_->inputs()[streamed_slot_].table) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "program does not stream the supplied input");
    }
    if (chunk_ == observed_prefix_) {
      if (observer_ != nullptr) observer_(observer_state_, chunk_rows_);
      ++observed_prefix_;
    }
    return;
  }
  if (binding_ == nullptr || input_index >= binding_->inputs().size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "complete input binding slot");
  }
  if (chunk_ != 0 || finished_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "complete input selection order");
  }
  streamed_slot_ = input_index;
  chunk_rows_ = binding_->inputs()[input_index].rows;
  total_rows_ = chunk_rows_;
  if (observer_ != nullptr) observer_(observer_state_, chunk_rows_);
}

bool StreamedInputFeed::advance(::cuda::stream_ref stream) {
  if (stream_ == nullptr || finished_) {
    finished_ = true;
    return false;
  }
  if (binding_ == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "streamed input binding");
  }
  // Every enqueued read of this chunk retires before its references drop, so
  // the producer may free the chunk before producing the next one.
  retire_input(stream, retained_, "retire streamed input chunk");
  if (chunk_rows_ > total_rows_ - consumed_rows_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "streamed input row coverage");
  }
  consumed_rows_ += chunk_rows_;
  auto const expected_first = first_source_row_ + chunk_rows_;
  // Before the declared rows are complete the current chunk is released
  // before pulling. Once they are, the last chunk stays bound for result
  // publication while the producer confirms the end of the stream.
  auto const complete = consumed_rows_ == total_rows_;
  if (!complete) binding_.reset();
  if (!pull(expected_first, complete)) {
    finished_ = true;
    check_pass_end();
    return false;
  }
  ++chunk_;
  check_boundary();
  return true;
}

void StreamedInputFeed::check_boundary() {
  if (chunk_ < boundaries_.size()) {
    if (boundaries_[chunk_] != chunk_rows_) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "rewound streamed input changed its chunk boundaries");
    }
    return;
  }
  if (boundaries_complete_ || chunk_ != boundaries_.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                      "rewound streamed input changed its chunk count");
  }
  boundaries_.push_back(chunk_rows_);
}

std::uint64_t StreamedInputFeed::restore(::cuda::stream_ref stream, Bookmark const& saved) {
  if (chunk_ == saved.chunk && first_source_row_ == saved.first &&
      chunk_rows_ == saved.rows && finished_ == saved.finished) return 0;
  rewind(stream);
  std::uint64_t admitted = 1;
  while (chunk_ < saved.chunk) {
    if (!advance(stream)) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "stream bookmark prefix");
    ++admitted;
  }
  if (chunk_ != saved.chunk || first_source_row_ != saved.first || chunk_rows_ != saved.rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "stream bookmark boundary");
  }
  if (saved.finished && advance(stream)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "stream bookmark end");
  }
  return admitted;
}

void StreamedInputFeed::check_pass_end() {
  if (boundaries_complete_ && chunk_ + 1 != boundaries_.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                      "rewound streamed input changed its chunk count");
  }
  boundaries_complete_ = true;
}

bool StreamedInputFeed::rewindable() const noexcept {
  return stream_ == nullptr || stream_->replay == CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE;
}

void StreamedInputFeed::rewind(::cuda::stream_ref stream) {
  if (stream_ == nullptr) {
    // The complete input is its own only chunk and stays bound.
    if (binding_ == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "complete input binding");
    }
    finished_ = false;
    return;
  }
  if (stream_->replay != CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "rewind of a forward-only input");
  }
  retire_input(stream, retained_, "retire streamed input chunk");
  binding_.reset();
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto const pull_started = std::chrono::steady_clock::now();
  auto const status = stream_->rewind(stream_->state, &diagnostic);
  if (advance_sink_ != nullptr) {
    *advance_sink_ += std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - pull_started)
                          .count();
  }
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    diagnostic.message[sizeof(diagnostic.message) - 1] = '\0';
    throw StatusError(status, diagnostic.message[0] == '\0'
                                  ? "streamed input rewind failed"
                                  : diagnostic.message);
  }
  consumed_rows_ = 0;
  chunk_ = 0;
  finished_ = false;
  ++rewinds_;
  if (!pull(stream_->first_source_row, total_rows_ == 0)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                      "rewound streamed input yielded no first chunk");
  }
  check_boundary();
}

bool StreamedInputFeed::pull(std::uint64_t expected_first, bool complete) {
  ReturnedChunk returned;
  std::uint64_t first{};
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  cugeo_geometry_cudf_status status{};
  for (;;) {
    diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto const pull_started = std::chrono::steady_clock::now();
    status = stream_->next(stream_->state, &returned.table, &first, &diagnostic);
    if (advance_sink_ != nullptr) {
      *advance_sink_ += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - pull_started)
                            .count();
    }
    // A producer that ran out of device memory (or whose cugeo-geometry-cuda decode
    // was refused past its capacity) has not advanced: free what the
    // consumer holds and pull the same chunk again, until nothing more can
    // be freed.
    if (!status_exhausts_resources(status) || returned.table != nullptr ||
        reclaim_ == nullptr || reclaim_(reclaim_state_) == 0) {
      break;
    }
    ++reclaims_;
  }
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    diagnostic.message[sizeof(diagnostic.message) - 1] = '\0';
    throw StatusError(status, diagnostic.message[0] == '\0'
                                  ? "streamed input producer failed"
                                  : diagnostic.message);
  }
  if (returned.table == nullptr) {
    if (!complete) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                        "streamed input ended before its declared rows");
    }
    return false;
  }
  if (returned.table->creator_pid() != current_process_id() ||
      returned.table->context() != context_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "streamed input chunk context");
  }
  if (first != expected_first) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                      "streamed input chunks are not contiguous");
  }
  for (auto const ordinal : ordinals_) {
    auto& input = inputs_[ordinal];
    input.table = returned.table;
    input.table_version = returned.table->metadata().table_version;
    input.table_owner = returned.table->metadata().table_owner;
  }
  auto preflight = validate_execute(context_, program_, &descriptor_, resource_,
                                    real_binding_native_ops(), stage_binder_);
  auto next = preflight->take_binding();
  if (next == nullptr || streamed_slot_ >= next->inputs().size() ||
      next->inputs()[streamed_slot_].table != returned.table) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "streamed input chunk binding");
  }
  if (next->inputs()[streamed_slot_].rows > total_rows_ - consumed_rows_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                      "streamed input exceeds its declared rows");
  }
  for (auto const ordinal : ordinals_) inputs_[ordinal].table = nullptr;
  binding_ = std::move(next);
  first_source_row_ = first;
  chunk_rows_ = binding_->inputs()[streamed_slot_].rows;
  measure_current_chunk();
  return true;
}

std::unique_ptr<ProgramTableBinding> StreamedInputFeed::take_binding() {
  if (binding_ == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "streamed input binding");
  }
  quarantine_ = nullptr;
  return std::move(binding_);
}

}

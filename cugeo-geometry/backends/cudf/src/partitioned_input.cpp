// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "partitioned_input.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "input_retirement.hpp"
#include "native_bound_field_resolver.hpp"
#include "partition_cache.hpp"
#include "process_identity.hpp"
#include "status_classes.hpp"
#include "table_records.hpp"

#include <cuda_runtime_api.h>

#include <rmm/error.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <utility>

namespace cugeo::geometry::cudf::detail {
namespace {

struct ReturnedPartition final {
  cugeo_geometry_cudf_table* table{};
  ~ReturnedPartition() {
    if (table != nullptr) release_table(table);
  }
};

// The binding slot of the descriptor input of Read `read_id`.
std::size_t slot_of(ProgramTableBinding const& binding, std::uint64_t read_id) {
  for (std::size_t index = 0; index < binding.inputs().size(); ++index) {
    if (binding.inputs()[index].read_id == read_id) return index;
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "execution input binding slot");
}

void add_elapsed(double* sink, std::chrono::steady_clock::time_point started) noexcept {
  if (sink == nullptr) return;
  *sink += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
               .count();
}

}

void validate_partition_streams(cugeo_geometry_cudf_execute_desc const& descriptor,
                                cugeo_geometry_cudf_table_chunk_stream const* stream,
                                std::span<cugeo_geometry_cudf_table_partition_stream const> partitions) {
  for (std::size_t i = 0; i < partitions.size(); ++i) {
    auto const& partition = partitions[i];
    require_header(partition, "partitioned input ABI");
    if (!reserved_zero(partition.reserved, std::size(partition.reserved))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "partitioned input reserved");
    }
    if (partition.next == nullptr || partition.rewind == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "partitioned input producer");
    }
    if (descriptor.inputs == nullptr || partition.input_ordinal >= descriptor.input_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "partitioned input ordinal");
    }
    if (partition.total_rows > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "partitioned input row domain");
    }
    // Inputs of several Reads may name one table, and a producer fills every
    // slot of its table: overlap is decided by table, not by ordinal.
    auto const* table = descriptor.inputs[partition.input_ordinal].table;
    if (stream != nullptr && stream->input_ordinal < descriptor.input_count &&
        descriptor.inputs[stream->input_ordinal].table == table) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "an input is both streamed and partitioned");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (descriptor.inputs[partitions[j].input_ordinal].table == table) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "an input is partitioned twice");
      }
    }
  }
}

PartitionedInput::PartitionedInput(cugeo_geometry_cudf_context* context, RetainedLeases retained_leases,
                                   cugeo_geometry_cudf_program* program,
                                   cugeo_geometry_cudf_execute_desc const& descriptor,
                                   cugeo_geometry_cudf_table_partition_stream const& partitions,
                                   ProgramTableBinding const& first,
                                   std::pmr::memory_resource* resource,
                                   StageProgramBinder const* stage_binder)
    : context_(context), retained_leases_(retained_leases), program_(program), descriptor_(descriptor), inputs_(resource),
      input_ids_(resource), slots_(resource), stream_(&partitions), resource_(resource),
      stage_binder_(stage_binder), ordinals_(resource), filled_(resource),
      boundaries_(resource) {
  if (context_ == nullptr || program_ == nullptr || resource_ == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partitioned input binding");
  }
  inputs_.assign(descriptor.inputs, descriptor.inputs + descriptor.input_count);
  // Partitions are admitted after producers ran; never depend on
  // caller-owned identifier bytes beyond the first admission.
  input_ids_.reserve(inputs_.size());
  for (auto& input : inputs_) {
    auto const* data = input.input_id.data;
    input_ids_.emplace_back(data, data + input.input_id.size);
    input.input_id.data = input_ids_.back().data();
  }
  descriptor_.inputs = inputs_.data();
  for (auto const& input : inputs_) slots_.push_back(slot_of(first, input.read_id));
  auto const* partitioned = inputs_[static_cast<std::size_t>(partitions.input_ordinal)].table;
  for (std::size_t ordinal = 0; ordinal < inputs_.size(); ++ordinal) {
    if (inputs_[ordinal].table != partitioned) continue;
    ordinals_.push_back(ordinal);
    filled_.push_back(slots_[ordinal]);
    if (first.inputs()[slots_[ordinal]].rows != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "a partitioned input's descriptor table has rows");
    }
  }
  slot_ = filled_.front();
  total_rows_ = partitions.total_rows;
  // No descriptor table is referenced past construction: each admission
  // binds the tables its consumer holds at that moment.
  for (auto& input : inputs_) input.table = nullptr;
}

PartitionedInput::~PartitionedInput() {
  if ((binding_ == nullptr && detached_ == nullptr) || quarantine_ == nullptr) return;
  if (cudaStreamSynchronize(retirement_stream_.get()) != cudaSuccess) {
    quarantine_(quarantine_state_);
    (void)binding_.release();
    detached_ = nullptr;
    return;
  }
  if (detached_ != nullptr) release_table(detached_);
}

void PartitionedInput::retire(::cuda::stream_ref stream) {
  if (binding_ == nullptr && detached_ == nullptr) return;
  retire_input(stream, retained_, "retire partitioned input");
  binding_.reset();
  if (detached_ != nullptr) release_table(std::exchange(detached_, nullptr));
}

void PartitionedInput::release(::cuda::stream_ref stream) {
  ++position_revision_;
  retire(stream);
  auto const* profile = std::getenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE");
  if (cache_ == nullptr || profile == nullptr || profile[0] != '1' || profile[1] != '\0') return;
  std::fprintf(stderr,
               "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"partition_cache\",\"partitions\":%llu,"
               "\"bytes\":%llu,\"host_bytes\":%llu,\"restores\":%llu,\"store_ms\":%.3f,"
               "\"restore_ms\":%.3f}\n",
               static_cast<unsigned long long>(cache_->partitions()),
               static_cast<unsigned long long>(cache_->bytes()),
               static_cast<unsigned long long>(cache_->host_bytes()),
               static_cast<unsigned long long>(cache_->restores()), cache_->store_ms(),
               cache_->restore_ms());
  std::fflush(stderr);
}

std::uint64_t PartitionedInput::restores() const noexcept {
  return cache_ != nullptr ? cache_->restores() : 0;
}

bool PartitionedInput::replayable() const noexcept {
  return cache_ != nullptr && boundaries_complete_ && cache_->partitions() == boundaries_.size();
}

void PartitionedInput::detach(::cuda::stream_ref stream) {
  if (binding_ == nullptr) return;
  retire_input(stream, retained_, "detach partitioned input");
  auto* table = binding_->inputs()[slot_].table;
  retain_table(table);
  binding_.reset();
  detached_ = table;
}

std::unique_ptr<ProgramTableBinding> PartitionedInput::bind_table(
    cugeo_geometry_cudf_table* table, ProgramTableBinding const& current) {
  for (std::size_t ordinal = 0; ordinal < inputs_.size(); ++ordinal) {
    auto& input = inputs_[ordinal];
    auto const partitioned =
        std::find(ordinals_.begin(), ordinals_.end(), ordinal) != ordinals_.end();
    input.table = partitioned ? table : current.inputs()[slots_[ordinal]].table;
    input.table_version = input.table->metadata().table_version;
    input.table_owner = input.table->metadata().table_owner;
  }
  std::unique_ptr<ProgramTableBinding> bound;
  try {
    auto preflight = validate_execute(context_, program_, &descriptor_, resource_,
                                      real_binding_native_ops(), stage_binder_);
    bound = preflight->take_binding();
  } catch (...) {
    for (auto& input : inputs_) input.table = nullptr;
    throw;
  }
  for (auto& input : inputs_) input.table = nullptr;
  if (bound == nullptr ||
      std::any_of(filled_.begin(), filled_.end(),
                  [&](std::size_t slot) { return bound->inputs()[slot].table != table; })) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partitioned input binding");
  }
  return bound;
}

void PartitionedInput::rebind_current(::cuda::stream_ref stream,
                                     ProgramTableBinding const& current) {
  detach(stream);
  if (detached_ == nullptr) return;
  auto bound = bind_table(detached_, current);
  release_table(std::exchange(detached_, nullptr));
  binding_ = std::move(bound);
}

void PartitionedInput::restore(::cuda::stream_ref stream, ProgramTableBinding const& current,
                               Bookmark const& saved) {
  if (position_revision_ == saved.revision) {
    if (saved.current && !saved.detached) rebind_current(stream, current);
    return;
  }
  begin_scan(stream);
  for (std::size_t p = 0; p < saved.pulled; ++p) {
    if (!next(stream, current)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "partition bookmark prefix");
    }
  }
  if (saved.pulled != 0 &&
      (index_ != saved.index || first_ != saved.first || rows_ != saved.rows)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "partition bookmark boundary");
  }
  if (saved.ended) {
    if (next(stream, current)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "partition bookmark end");
    }
  } else if (!saved.current) {
    release(stream);
  } else if (saved.detached) {
    detach(stream);
  }
}

ProgramTableBinding const& PartitionedInput::binding() const {
  if (binding_ == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partitioned input outside its partition");
  }
  return *binding_;
}

void PartitionedInput::begin_scan(::cuda::stream_ref stream) {
  ++position_revision_;
  retire(stream);
  replaying_ = replayable();
  if (!replaying_ && producer_pulled_) {
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto const started = std::chrono::steady_clock::now();
    auto const status = stream_->rewind(stream_->state, &diagnostic);
    add_elapsed(advance_sink_, started);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      diagnostic.message[sizeof(diagnostic.message) - 1] = '\0';
      throw StatusError(status, diagnostic.message[0] == '\0' ? "partitioned input rewind failed"
                                                              : diagnostic.message);
    }
    producer_pulled_ = false;
  }
  scanned_rows_ = 0;
  pulled_ = 0;
  ended_ = false;
}

cugeo_geometry_cudf_table* PartitionedInput::pull(::cuda::stream_ref stream, std::uint64_t& first,
                                   cugeo_geometry_cudf_status& status, cugeo_geometry_cudf_diagnostic& diagnostic) {
  if (replaying_) {
    if (pulled_ == boundaries_.size()) return nullptr;
    first = cache_->first_row(pulled_);
    return restore(stream);
  }
  cugeo_geometry_cudf_table* table{};
  for (;;) {
    diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto const started = std::chrono::steady_clock::now();
    status = stream_->next(stream_->state, &table, &first, &diagnostic);
    producer_pulled_ = true;
    add_elapsed(advance_sink_, started);
    if (!status_exhausts_resources(status) || table != nullptr || reclaim_ == nullptr ||
        reclaim_(reclaim_state_) == 0) {
      break;
    }
    ++reclaims_;
  }
  return table;
}

// A restore that runs out of device memory, or whose table the input
// envelope refuses, is retried while the consumer frees some, as a
// producer's refused pull is.
cugeo_geometry_cudf_table* PartitionedInput::restore(::cuda::stream_ref stream) {
  for (;;) {
    auto const started = std::chrono::steady_clock::now();
    cugeo_geometry_cudf_status refused{};
    try {
      auto* table = cache_->restore(pulled_, stream);
      add_elapsed(advance_sink_, started);
      return table;
    } catch (rmm::out_of_memory const&) {
      refused = CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    } catch (StatusError const& error) {
      if (!status_exhausts_resources(error.status())) throw;
      refused = error.status();
    }
    add_elapsed(advance_sink_, started);
    if (reclaim_ == nullptr || reclaim_(reclaim_state_) == 0) {
      throw StatusError(refused, "restore a cached partition");
    }
    ++reclaims_;
  }
}

void PartitionedInput::store(::cuda::stream_ref stream) {
  if (!cache_enabled_ || !rescans_expected_ || replaying_) return;
  if (cache_ == nullptr) {
    if (index_ != 0) return;
    cache_ = std::make_unique<PartitionCache>(context_, retained_leases_);
  }
  if (index_ != cache_->partitions()) return;
  auto const started = std::chrono::steady_clock::now();
  bool stored = false;
  try {
    stored = cache_->store(binding_->inputs()[slot_].table, first_, stream);
  } catch (StatusError const& error) {
    if (!status_exhausts_resources(error.status())) throw;
  } catch (std::bad_alloc const&) {
  }
  add_elapsed(advance_sink_, started);
  if (!stored) {
    cache_.reset();
    cache_enabled_ = false;
  }
}

bool PartitionedInput::next(::cuda::stream_ref stream, ProgramTableBinding const& current) {
  ++position_revision_;
  if (ended_) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partitioned input past its scan");
  retire(stream);
  ReturnedPartition returned;
  std::uint64_t first{};
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  cugeo_geometry_cudf_status status{};
  returned.table = pull(stream, first, status, diagnostic);
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    diagnostic.message[sizeof(diagnostic.message) - 1] = '\0';
    throw StatusError(status, diagnostic.message[0] == '\0' ? "partitioned input producer failed"
                                                            : diagnostic.message);
  }
  if (returned.table == nullptr) {
    if (scanned_rows_ != total_rows_) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "partitioned input ended before its declared rows");
    }
    if (boundaries_complete_ && pulled_ != boundaries_.size()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "rewound partitioned input changed its partition count");
    }
    boundaries_complete_ = true;
    ended_ = true;
    ++scans_;
    return false;
  }
  if (returned.table->creator_pid() != current_process_id() ||
      returned.table->context() != context_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "partitioned input context");
  }
  if (first != scanned_rows_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "partitioned input partitions are not contiguous");
  }
  auto bound = bind_table(returned.table, current);
  auto const rows = bound->inputs()[slot_].rows;
  if (rows > total_rows_ - scanned_rows_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "partitioned input exceeds its declared rows");
  }
  if (pulled_ < boundaries_.size()) {
    if (boundaries_[pulled_] != rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "rewound partitioned input changed its partition boundaries");
    }
  } else if (boundaries_complete_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                      "rewound partitioned input changed its partition count");
  } else {
    boundaries_.push_back(rows);
  }
  binding_ = std::move(bound);
  index_ = pulled_++;
  first_ = first;
  rows_ = rows;
  scanned_rows_ += rows;
  ++pulls_;
  store(stream);
  return true;
}

}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "pinned_staging_router.hpp"

#include <cudf/io/datasource.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cuda/stream_ref>
#include <cuda_runtime_api.h>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail {
inline constexpr std::uint64_t kFileStagingChunkBytes = std::uint64_t{64} << 20;
// Copies byte ranges of one datasource to device memory in submission order
// on `stream`: directly when the datasource prefers device reads (KvikIO),
// otherwise through two pinned host buffers from libcudf's pinned resource so
// the next disk read overlaps the previous transfer (pageable memory when
// pinned memory is unavailable, except on a thread bound to a context's host
// allocator, whose refusal is the call's). Each range is at most `largest`
// bytes. finish() waits for every transfer and throws StatusError
// (CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) when one cannot be shown complete. A pinned buffer
// goes back to its resource only once its transfers are complete; otherwise
// it is kept for the process. `disjoint` requires nonoverlapping destinations
// allocated before the first copy, with no intervening reads on `stream`;
// `reused` orders each direct write after prior work on `stream`.
class FileStager final {
 public:
  enum class Destination { reused, disjoint };
  FileStager(::cudf::io::datasource& source, std::uint64_t largest, bool host_staging,
         ::cuda::stream_ref stream, char const* subject, Destination destination)
      : source_(source), stream_(stream), largest_(largest), subject_(subject),
        reused_(destination == Destination::reused),
        direct_(!host_staging && largest != 0 &&
                source.is_device_read_preferred(static_cast<std::size_t>(largest))) {
    if (direct_ || largest == 0) return;
    try {
      resource_.emplace(::cudf::get_pinned_memory_resource());
      for (auto& buffer : pinned_) {
        buffer = static_cast<std::uint8_t*>(
            resource_->allocate_sync(static_cast<std::size_t>(largest), 64));
      }
      for (auto& event : events_)
        require_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                     subject_);
    } catch (...) {
      release();
      if (host_staging_bound()) throw;
      pageable_.resize(static_cast<std::size_t>(largest));
    }
  }
  FileStager(FileStager const&) = delete;
  FileStager& operator=(FileStager const&) = delete;
  ~FileStager() { release(); }

  void copy(std::uint64_t offset, std::uint64_t size, std::uint8_t* destination) {
    if (size == 0) return;
    if (size > largest_) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, std::string(subject_) + " staging range");
    if (direct_) {
      // External writes must follow allocation/prior work; a reused chunk
      // must also wait for its preceding reader before each overwrite.
      if (reused_ || !direct_started_) {
        require_cuda(cudaStreamSynchronize(stream_.get()), subject_);
        direct_started_ = true;
      }
      std::size_t read = 0;
      try {
        read = source_.device_read(offset, size, destination, stream_);
      } catch (std::bad_alloc const&) {
        throw;
      } catch (...) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, std::string("device read: ") + subject_);
      }
      if (read != size)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, std::string("short device read: ") + subject_);
      return;
    }
    if (!pageable_.empty()) {
      // A pageable source is consumed before cudaMemcpyAsync returns.
      host_read(offset, size, pageable_.data());
      require_cuda(cudaMemcpyAsync(destination, pageable_.data(), size,
                                   cudaMemcpyHostToDevice, stream_.get()),
                   subject_);
      return;
    }
    auto const slot = next_;
    next_ ^= 1u;
    // The slot's previous transfer must finish before its buffer is refilled.
    require_cuda(retire(slot), subject_);
    host_read(offset, size, pinned_[slot]);
    // A failed submission may still have queued the copy.
    pending_[slot] = Pending::stream;
    require_cuda(cudaMemcpyAsync(destination, pinned_[slot], size,
                                 cudaMemcpyHostToDevice, stream_.get()),
                 subject_);
    require_cuda(cudaEventRecord(events_[slot], stream_.get()),
                 subject_);
    pending_[slot] = Pending::event;
  }

  void finish() {
    for (unsigned slot = 0; slot < 2; ++slot)
      require_cuda(retire(slot), subject_);
  }

 private:
  void host_read(std::uint64_t offset, std::uint64_t size, std::uint8_t* out) {
    std::size_t read{};
    try { read = source_.host_read(offset, size, out); }
    catch (std::bad_alloc const&) { throw; }
    catch (...) { throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, std::string("read: ") + subject_); }
    if (read != size) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, std::string("short read: ") + subject_);
  }
  // How a slot's last transfer is shown complete: by its event, or, when
  // the event could not be recorded after the copy was submitted, by the
  // stream.
  enum class Pending : std::uint8_t { none, event, stream };

  cudaError_t retire(unsigned slot) noexcept {
    auto status = cudaSuccess;
    if (pending_[slot] == Pending::event) status = cudaEventSynchronize(events_[slot]);
    if (pending_[slot] == Pending::stream) status = cudaStreamSynchronize(stream_.get());
    if (status == cudaSuccess) pending_[slot] = Pending::none;
    return status;
  }

  void release() noexcept {
    for (unsigned slot = 0; slot < 2; ++slot) {
      auto const retired = retire(slot) == cudaSuccess;
      if (events_[slot] != nullptr) {
        (void)cudaEventDestroy(events_[slot]);
        events_[slot] = nullptr;
      }
      if (pinned_[slot] != nullptr && retired) {
        resource_->deallocate_sync(pinned_[slot], static_cast<std::size_t>(largest_), 64);
      }
      pinned_[slot] = nullptr;
      pending_[slot] = Pending::none;
    }
  }

  ::cudf::io::datasource& source_;
  ::cuda::stream_ref stream_;
  std::uint64_t largest_{};
  char const* subject_;
  bool reused_{}, direct_started_{};
  bool direct_{};
  std::optional<rmm::host_device_async_resource_ref> resource_;
  std::uint8_t* pinned_[2]{};
  cudaEvent_t events_[2]{};
  Pending pending_[2]{};
  unsigned next_{};
  std::vector<std::uint8_t> pageable_;
};

}

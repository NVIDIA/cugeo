// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: event-based producer-to-consumer stream ordering, the wait on unwind
// and stream-ordered retention.
// Does not own: the streams or the work on them.
#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <exception>
#include <utility>

namespace cugeo::geometry::cudf_interop {
void wait_for(::cuda::stream_ref consumer, ::cuda::stream_ref producer) {
  CUevent event = nullptr;
  check_cuda(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING));
  auto recorded = cuEventRecord(event, producer.get());
  auto waited = recorded == CUDA_SUCCESS ? cuStreamWaitEvent(consumer.get(), event, 0) : recorded;
  auto destroyed = cuEventDestroy(event);
  check_cuda(waited == CUDA_SUCCESS ? destroyed : waited);
}

wait_on_unwind::wait_on_unwind(::cuda::stream_ref stream) noexcept
    : stream_{stream}, exceptions_{std::uncaught_exceptions()} {}

wait_on_unwind::~wait_on_unwind() {
  if (std::uncaught_exceptions() > exceptions_) (void)cudaStreamSynchronize(stream_.get());
}

namespace {
// An owner that work may still read after a failed wait: never released.
void keep_forever(std::shared_ptr<const void> owner) noexcept {
  (void)new std::shared_ptr<const void>(std::move(owner));
}
} // namespace

stream_retention::~stream_retention() {
  for (auto& entry : held_) {
    auto const waited = cuEventSynchronize(entry.event);
    (void)cuEventDestroy(entry.event);
    if (waited != CUDA_SUCCESS) keep_forever(std::move(entry.owner));
  }
}

void stream_retention::retain(::cuda::stream_ref stream, std::shared_ptr<const void> owner) noexcept {
  release_completed();
  if (!owner) return;
  CUevent event = nullptr;
  auto status = cuEventCreate(&event, CU_EVENT_DISABLE_TIMING);
  if (status == CUDA_SUCCESS) status = cuEventRecord(event, stream.get());
  if (status == CUDA_SUCCESS) {
    // A copy: when the push throws, owner is still held for the wait below.
    try {
      held_.push_back({event, owner});
      return;
    } catch (...) {
    }
  }
  if (event != nullptr) (void)cuEventDestroy(event);
  if (cuStreamSynchronize(stream.get()) != CUDA_SUCCESS) keep_forever(std::move(owner));
}

void stream_retention::release_completed() noexcept {
  while (!held_.empty()) {
    auto const queried = cuEventQuery(held_.front().event);
    if (queried == CUDA_ERROR_NOT_READY) return;
    auto const waited = queried == CUDA_SUCCESS ? cuEventSynchronize(held_.front().event) : queried;
    (void)cuEventDestroy(held_.front().event);
    if (waited != CUDA_SUCCESS) keep_forever(std::move(held_.front().owner));
    held_.pop_front();
  }
}
} // namespace cugeo::geometry::cudf_interop

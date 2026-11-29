// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Under the query profile (Env::Hulls::timed), the time of one step of the
// keyed hull and aggregate state: events recorded on the execution stream
// where the scope starts and where it ends, by return or by unwinding, the
// time between them added to one Env::Hulls counter when the spans are
// settled (settle_hull_spans). Recording waits for nothing; settling waits
// once for the stream to reach the last span's end. Without the profile it
// does nothing.

#include "stage_plan/stage_values.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// The recorded spans of one execution, owned: events not settled are
// destroyed with it.
class HullSpanEvents final {
 public:
  HullSpanEvents() = default;
  HullSpanEvents(HullSpanEvents const&) = delete;
  HullSpanEvents& operator=(HullSpanEvents const&) = delete;
  ~HullSpanEvents() {
    for (auto const& span : spans_) destroy(span);
  }

  // An event recorded on `stream`, or nullptr when one cannot be.
  [[nodiscard]] static cudaEvent_t record(cudaStream_t stream) noexcept {
    cudaEvent_t event{};
    if (cudaEventCreate(&event) != cudaSuccess) return nullptr;
    if (cudaEventRecord(event, stream) == cudaSuccess) return event;
    static_cast<void>(cudaEventDestroy(event));
    return nullptr;
  }
  // Keeps the span from `start` to `end` for `counter`; a span it cannot
  // keep is dropped.
  void add(std::uint64_t Env::Hulls::* counter, cudaEvent_t start, cudaEvent_t end) noexcept {
    Span const span{counter, start, end};
    try {
      spans_.push_back(span);
    } catch (...) {
      destroy(span);
    }
  }
  // Adds each kept span's time to its counter of `hulls`, after waiting for
  // the last span's end; keeps none.
  void settle(Env::Hulls& hulls) noexcept {
    if (spans_.empty()) return;
    static_cast<void>(cudaEventSynchronize(spans_.back().end));
    for (auto const& span : spans_) {
      float ms = 0;
      if (cudaEventElapsedTime(&ms, span.start, span.end) == cudaSuccess) {
        hulls.*span.counter += static_cast<std::uint64_t>(static_cast<double>(ms) * 1e6);
      }
      destroy(span);
    }
    spans_.clear();
  }

 private:
  struct Span final {
    std::uint64_t Env::Hulls::* counter;
    cudaEvent_t start;
    cudaEvent_t end;
  };
  static void destroy(Span const& span) noexcept {
    static_cast<void>(cudaEventDestroy(span.start));
    static_cast<void>(cudaEventDestroy(span.end));
  }
  // In the order their ends were recorded, on one stream: the last ends last.
  std::vector<Span> spans_;
};

// Adds the spans recorded so far to their counters (HullSpanEvents::settle).
inline void settle_hull_spans(Env& env) noexcept {
  if (env.hull.span_events != nullptr) env.hull.span_events->settle(env.hull);
}

class HullSpan final {
 public:
  HullSpan(Env& env, std::uint64_t Env::Hulls::* counter) noexcept
      : events_(env.hull.timed ? env.hull.span_events.get() : nullptr),
        stream_(env.stream.get()),
        counter_(counter) {
    if (events_ != nullptr) start_ = HullSpanEvents::record(stream_);
  }
  HullSpan(HullSpan const&) = delete;
  HullSpan& operator=(HullSpan const&) = delete;
  ~HullSpan() {
    if (start_ == nullptr) return;
    auto const end = HullSpanEvents::record(stream_);
    if (end == nullptr) {
      static_cast<void>(cudaEventDestroy(start_));
      return;
    }
    events_->add(counter_, start_, end);
  }

 private:
  HullSpanEvents* events_;
  cudaStream_t stream_;
  std::uint64_t Env::Hulls::* counter_;
  cudaEvent_t start_{};
};

}  // namespace cugeo::geometry::cudf::detail::stage

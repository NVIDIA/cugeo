// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A driver's spatial operation table (PointPairMetricSpatialOps) routed
// through the stage Env, so every provider
// call a stage driver makes is counted and can be failed by
// StageFaults::fail_spatial_call like the stage's direct calls.

#include "stage_plan/stage_values.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <cstdint>
#include <type_traits>

namespace cugeo::geometry::cudf::detail::stage {

// StageFaults' retryable-capacity windows.
enum class Capacity : std::uint8_t {
  kNone,
  kAdvance,  // pair_capacity_first / count, over cursor advances
};

template <typename Ops>
class InjectedOps final {
 public:
  InjectedOps(Env& env, Ops const& real) : env_(&env), real_(&real), ops_(real) {
    ops_.state = this;
  }
  InjectedOps(InjectedOps const&) = delete;
  InjectedOps& operator=(InjectedOps const&) = delete;

  // Routes member `Member` (a function pointer taking the state first).
  template <auto Member, bool Counted, Capacity Window = Capacity::kNone>
  void route() {
    ops_.*Member = &Forward<decltype(Member)>::template call<Member, Counted, Window>;
  }

  [[nodiscard]] Ops const& ops() const noexcept { return ops_; }
  // After a driver threw: the injected failure, if one was taken.
  void rethrow_injected(char const* subject) const {
    if (failed_) Env::injected_failure(subject);
  }

 private:
  template <typename T>
  struct Forward;
  template <typename C, typename R, typename... A>
  struct Forward<R (*C::*)(void*, A...) noexcept> {
    template <auto Member, bool Counted, Capacity Window>
    static R call(void* state, A... args) noexcept {
      auto* self = static_cast<InjectedOps*>(state);
      if constexpr (Window == Capacity::kAdvance) {
        if (Env::inject_pair_capacity(self->env_)) return CUGEO_GEOMETRY_CUDA_CAPACITY;
      }
      if constexpr (Counted && !std::is_void_v<R>) {
        if (self->env_->spatial_call_fails()) {
          self->failed_ = true;
          self->env_->faults->failed_provider_call =
              reinterpret_cast<void const*>(self->real_->*Member);
          return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
        }
      }
      return (self->real_->*Member)(self->real_->state, args...);
    }
  };

  Env* env_;
  Ops const* real_;
  Ops ops_;
  bool failed_{};
};

}

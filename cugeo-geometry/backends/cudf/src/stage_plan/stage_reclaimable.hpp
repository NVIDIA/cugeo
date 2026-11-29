// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "stage_plan/stage_values.hpp"

#include <cstdint>

namespace cugeo::geometry::cudf::detail::stage {

class ReclaimableState {
 public:
  virtual ~ReclaimableState() = default;
  class Borrow final {
   public:
    explicit Borrow(ReclaimableState& state) noexcept : state_(state) { ++state_.borrows_; }
    Borrow(Borrow const&) = delete;
    Borrow& operator=(Borrow const&) = delete;
    ~Borrow() { --state_.borrows_; }
   private:
    ReclaimableState& state_;
  };
  std::uint64_t external_spill(Env& env, std::uint64_t bytes) {
    return borrows_ == 0 ? spill_at_least(env, bytes) : spill_while_borrowed(env, bytes);
  }

  // Moves about `bytes` of the state's device memory to the host, or
  // releases device memory the state holds unused, and returns the device
  // bytes that left: 0 for a state that holds none it can move or release.
  // Never fails for want of device memory: what cannot move stays as it was
  // (SpoolSet::spill_at_least).
  virtual std::uint64_t spill_at_least(Env& env, std::uint64_t bytes) = 0;

 protected:
  virtual std::uint64_t spill_while_borrowed(Env&, std::uint64_t) { return 0; }
  ReclaimableState() = default;
  ReclaimableState(ReclaimableState const&) = default;
  ReclaimableState(ReclaimableState&&) = default;
  ReclaimableState& operator=(ReclaimableState const&) = default;
  ReclaimableState& operator=(ReclaimableState&&) = default;

 private:
  std::uint32_t borrows_{};
};

// A TopK's selection workspace, kept across its chunks while memory permits:
// reclamation frees it whenever no selection borrows it.
class ReclaimableSelectionScratch final : public ReclaimableState {
 public:
  [[nodiscard]] BoundaryOrderedLimitScratch& scratch() noexcept { return scratch_; }
  std::uint64_t spill_at_least(Env&, std::uint64_t) override { return scratch_.release(); }

 private:
  BoundaryOrderedLimitScratch scratch_;
};

}

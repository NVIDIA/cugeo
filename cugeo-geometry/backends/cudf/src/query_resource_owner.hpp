// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/memory_coordinator.hpp"

#include <memory>
#include <utility>

namespace cugeo::geometry::cudf::detail {

// Keeps the physical context alive until its query reservation retires.
// Query-backed allocations must be destroyed before their last owner of this
// anchor, including allocations retained by a failed provider lease.
struct QueryResourceOwner final {
  std::shared_ptr<void> context;
  query_reservation query;

  QueryResourceOwner(std::shared_ptr<void> parent, query_reservation reservation) noexcept
      : context(std::move(parent)), query(std::move(reservation)) {}
};

}

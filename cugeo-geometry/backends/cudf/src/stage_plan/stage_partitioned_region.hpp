// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Retain partition match state until unmatched rows are emitted.

#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cstddef>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// Per stage: the partitioned input (its `owners` entry) a SPATIAL_JOIN
// reads as its grid or region side or a KNN_JOIN as its target side
// (kNone otherwise), from
// classify_stages' roles and partition slots.
// `partitioned_slots` lists every binding slot a partitioned input fills and
// `owners` the partitioned input of each.
std::vector<std::size_t> region_partition_inputs(
    std::vector<StageRole> const& roles, std::vector<std::size_t> const& slots,
    std::vector<std::size_t> const& partitioned_slots, std::vector<std::size_t> const& owners);

}

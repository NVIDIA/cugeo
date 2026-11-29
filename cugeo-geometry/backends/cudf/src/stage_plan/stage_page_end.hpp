// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include <cstdint>

namespace cugeo::geometry::cudf::detail::stage {

// The end of the page of at most `step` rows that starts at `begin` of
// `total` rows, for 0 <= begin < total and step >= 1. It never passes
// `total`, so a loop that advances `begin` to it stays within INT32 for every
// total up to INT32_MAX.
constexpr std::int32_t page_end(std::int32_t begin, std::int32_t step,
                                std::int32_t total) noexcept {
  return total - begin <= step ? total : begin + step;
}

}

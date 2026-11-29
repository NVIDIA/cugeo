// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device/StagingPool.h"

#include <atomic>
#include <stdexcept>

namespace cugeo_proj_usd::detail
{

StagingPool::StagingPool(std::size_t maximumRows)
    : m_points(std::make_shared<PinnedPointSlot>(maximumRows)),
      m_ids(std::make_shared<PinnedIdSlot>(maximumRows))
{
}

const std::shared_ptr<PinnedPointSlot>& StagingPool::points() const noexcept
{
    return m_points;
}

const std::shared_ptr<PinnedIdSlot>& StagingPool::ids() const noexcept
{
    return m_ids;
}

void StagingPool::requireAvailable() const
{
    if (m_points->leased.load(std::memory_order_acquire) ||
        m_ids->leased.load(std::memory_order_acquire))
    {
        throw std::logic_error("the pinned point slot is still leased by OpenUSD");
    }
}

void StagingPool::verifyReleased() const
{
    if (m_points->leased.load(std::memory_order_acquire) ||
        m_ids->leased.load(std::memory_order_acquire))
    {
        throw std::runtime_error("OpenUSD retained the pinned point slot after stage teardown");
    }
}

} // namespace cugeo_proj_usd::detail

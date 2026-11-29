// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "device/PinnedArraySource.h"

#include <cstddef>
#include <memory>

namespace cugeo_proj_usd::detail
{

class StagingPool final
{
public:
    explicit StagingPool(std::size_t maximumRows);

    const std::shared_ptr<PinnedPointSlot>& points() const noexcept;
    const std::shared_ptr<PinnedIdSlot>& ids() const noexcept;
    void requireAvailable() const;
    void verifyReleased() const;

private:
    std::shared_ptr<PinnedPointSlot> m_points;
    std::shared_ptr<PinnedIdSlot> m_ids;
};

} // namespace cugeo_proj_usd::detail

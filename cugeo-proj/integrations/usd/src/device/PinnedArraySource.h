// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <pxr/base/vt/array.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace cugeo_proj_usd::detail
{

struct PinnedPointSlot final
{
    explicit PinnedPointSlot(std::size_t maximumRows);
    ~PinnedPointSlot();

    PinnedPointSlot(const PinnedPointSlot&) = delete;
    PinnedPointSlot& operator=(const PinnedPointSlot&) = delete;

    float* data = nullptr;
    std::atomic<bool> leased{ false };
};

struct PinnedIdSlot final
{
    explicit PinnedIdSlot(std::size_t maximumRows);
    ~PinnedIdSlot();

    PinnedIdSlot(const PinnedIdSlot&) = delete;
    PinnedIdSlot& operator=(const PinnedIdSlot&) = delete;

    std::int64_t* data = nullptr;
    std::atomic<bool> leased{ false };
};

class PinnedPointArraySource final : public pxr::Vt_ArrayForeignDataSource
{
public:
    explicit PinnedPointArraySource(std::shared_ptr<PinnedPointSlot> slot);

private:
    static void detached(pxr::Vt_ArrayForeignDataSource* source);
    std::shared_ptr<PinnedPointSlot> m_slot;
};

class PinnedIdArraySource final : public pxr::Vt_ArrayForeignDataSource
{
public:
    explicit PinnedIdArraySource(std::shared_ptr<PinnedIdSlot> slot);

private:
    static void detached(pxr::Vt_ArrayForeignDataSource* source);
    std::shared_ptr<PinnedIdSlot> m_slot;
};

} // namespace cugeo_proj_usd::detail

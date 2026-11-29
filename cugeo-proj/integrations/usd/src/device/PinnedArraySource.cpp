// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device/PinnedArraySource.h"

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace cugeo_proj_usd::detail
{
namespace
{

void checkCuda(cudaError_t error, const char* operation)
{
    if (error != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(error)
        );
    }
}

} // namespace

PinnedPointSlot::PinnedPointSlot(std::size_t maximumRows)
{
    checkCuda(
        cudaHostAlloc(
            reinterpret_cast<void**>(&data),
            maximumRows * 3 * sizeof(float),
            cudaHostAllocPortable
        ),
        "cudaHostAlloc(points)"
    );
}

PinnedPointSlot::~PinnedPointSlot()
{
    cudaFreeHost(data);
}

PinnedIdSlot::PinnedIdSlot(std::size_t maximumRows)
{
    checkCuda(
        cudaHostAlloc(
            reinterpret_cast<void**>(&data),
            maximumRows * sizeof(std::int64_t),
            cudaHostAllocPortable
        ),
        "cudaHostAlloc(ids)"
    );
}

PinnedIdSlot::~PinnedIdSlot()
{
    cudaFreeHost(data);
}

PinnedPointArraySource::PinnedPointArraySource(std::shared_ptr<PinnedPointSlot> slot)
    : pxr::Vt_ArrayForeignDataSource(&detached), m_slot(std::move(slot))
{
    if (m_slot->leased.exchange(true, std::memory_order_acq_rel))
    {
        throw std::logic_error("pinned point slot already has an OpenUSD lease");
    }
}

void PinnedPointArraySource::detached(pxr::Vt_ArrayForeignDataSource* source)
{
    auto* self = static_cast<PinnedPointArraySource*>(source);
    self->m_slot->leased.store(false, std::memory_order_release);
    delete self;
}

PinnedIdArraySource::PinnedIdArraySource(std::shared_ptr<PinnedIdSlot> slot)
    : pxr::Vt_ArrayForeignDataSource(&detached), m_slot(std::move(slot))
{
    if (m_slot->leased.exchange(true, std::memory_order_acq_rel))
    {
        throw std::logic_error("pinned ID slot already has an OpenUSD lease");
    }
}

void PinnedIdArraySource::detached(pxr::Vt_ArrayForeignDataSource* source)
{
    auto* self = static_cast<PinnedIdArraySource*>(source);
    self->m_slot->leased.store(false, std::memory_order_release);
    delete self;
}

} // namespace cugeo_proj_usd::detail

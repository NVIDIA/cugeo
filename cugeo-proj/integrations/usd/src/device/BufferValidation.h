// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/proj.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace cugeo_proj_usd::detail
{

template <typename T>
void validateTypedBuffer(
    const cugeo_proj_buffer& buffer,
    std::size_t count,
    const char* name,
    const char* typeDescription
)
{
    if (buffer.abi_size != sizeof(cugeo_proj_buffer) || buffer.count != count)
    {
        throw std::invalid_argument(std::string(name) + " has an invalid descriptor or count");
    }
    if (count == 0)
    {
        return;
    }
    if (buffer.data == nullptr || buffer.stride_bytes < sizeof(T) ||
        buffer.stride_bytes % alignof(T) != 0 ||
        buffer.offset_bytes % alignof(T) != 0)
    {
        throw std::invalid_argument(
            std::string(name) + " must describe aligned " + typeDescription + " device values"
        );
    }
    if (buffer.offset_bytes > buffer.extent_bytes ||
        buffer.extent_bytes - buffer.offset_bytes < sizeof(T))
    {
        throw std::invalid_argument(std::string(name) + " descriptor exceeds its allocation extent");
    }
    const std::size_t availableAfterFirstValue =
        buffer.extent_bytes - buffer.offset_bytes - sizeof(T);
    if (count - 1 > availableAfterFirstValue / buffer.stride_bytes)
    {
        throw std::invalid_argument(std::string(name) + " descriptor exceeds its allocation extent");
    }
}

} // namespace cugeo_proj_usd::detail

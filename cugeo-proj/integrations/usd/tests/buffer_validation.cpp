// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device/BufferValidation.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace
{

cugeo_proj_buffer descriptor(
    void* data,
    std::size_t extent,
    std::size_t offset,
    std::size_t stride,
    std::size_t count
)
{
    return cugeo_proj_buffer{
        sizeof(cugeo_proj_buffer),
        0,
        data,
        extent,
        offset,
        stride,
        count,
    };
}

template <typename Function>
void requireInvalid(Function&& function, const char* name)
{
    try
    {
        function();
    }
    catch (const std::invalid_argument&)
    {
        return;
    }
    throw std::runtime_error(std::string("validator accepted ") + name);
}

} // namespace

int main()
{
    try
    {
        double values[3]{};
        const cugeo_proj_buffer exact = descriptor(values, sizeof(values), 0, sizeof(double), 3);
        cugeo_proj_usd::detail::validateTypedBuffer<double>(exact, 3, "x", "fp64");

        cugeo_proj_buffer sliced = exact;
        sliced.offset_bytes = sizeof(double);
        sliced.count = 2;
        cugeo_proj_usd::detail::validateTypedBuffer<double>(sliced, 2, "x", "fp64");

        const cugeo_proj_buffer empty = descriptor(nullptr, 0, 0, 0, 0);
        cugeo_proj_usd::detail::validateTypedBuffer<double>(empty, 0, "x", "fp64");

        requireInvalid(
            [&] {
                cugeo_proj_buffer invalid = exact;
                invalid.offset_bytes =
                    std::numeric_limits<std::size_t>::max() - (alignof(double) - 1);
                cugeo_proj_usd::detail::validateTypedBuffer<double>(invalid, 3, "x", "fp64");
            },
            "an aligned offset that wraps address arithmetic"
        );
        requireInvalid(
            [&] {
                cugeo_proj_buffer invalid = exact;
                invalid.extent_bytes = sizeof(double) - 1;
                cugeo_proj_usd::detail::validateTypedBuffer<double>(invalid, 3, "x", "fp64");
            },
            "an extent shorter than the first value"
        );
        requireInvalid(
            [&] {
                cugeo_proj_buffer invalid = exact;
                invalid.extent_bytes = sizeof(values) - 1;
                cugeo_proj_usd::detail::validateTypedBuffer<double>(invalid, 3, "x", "fp64");
            },
            "a final value beyond the extent"
        );
        requireInvalid(
            [&] {
                cugeo_proj_buffer invalid = exact;
                invalid.stride_bytes =
                    std::numeric_limits<std::size_t>::max() - (alignof(double) - 1);
                cugeo_proj_usd::detail::validateTypedBuffer<double>(invalid, 3, "x", "fp64");
            },
            "a stride that cannot reach the second value"
        );
        requireInvalid(
            [&] {
                cugeo_proj_buffer invalid = exact;
                invalid.offset_bytes = 1;
                cugeo_proj_usd::detail::validateTypedBuffer<double>(invalid, 3, "x", "fp64");
            },
            "a misaligned offset"
        );
        requireInvalid(
            [&] {
                cugeo_proj_buffer invalid = exact;
                invalid.abi_size = 0;
                cugeo_proj_usd::detail::validateTypedBuffer<double>(invalid, 3, "x", "fp64");
            },
            "an ABI-size mismatch"
        );

        std::int64_t ids[2]{};
        const cugeo_proj_buffer idDescriptor =
            descriptor(ids, sizeof(ids), 0, sizeof(std::int64_t), 2);
        cugeo_proj_usd::detail::validateTypedBuffer<std::int64_t>(
            idDescriptor, 2, "ids", "int64"
        );
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "cugeo-proj-usd buffer validation failure: " << error.what() << '\n';
        return 1;
    }
}

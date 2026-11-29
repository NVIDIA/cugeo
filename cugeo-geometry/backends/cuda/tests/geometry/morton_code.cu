// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/geometry/morton_code.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace morton = cugeo_geometry_cuda::geometry::morton_code;

namespace {

void expect(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__host__ __device__ constexpr uint32_t admitted_mask(uint32_t depth) {
    return depth == 32 ? UINT32_MAX
                       : static_cast<uint32_t>(morton::low_mask(depth));
}

__host__ __device__ constexpr uint32_t shift_right(uint32_t value,
                                                   uint32_t shift) {
    return shift == 32 ? 0 : value >> shift;
}

__global__ void device_properties(uint32_t* failure) {
    const uint32_t value = blockIdx.x * blockDim.x + threadIdx.x;
    if (value >= 65536) return;
    const uint32_t x = value;
    const uint32_t y = uint32_t(value * 40503u + 17u);
    const auto code = morton::encode(x, y);
    const auto decoded = morton::decode(code);
    if (decoded.x != x || decoded.y != y) atomicOr(failure, 1u);

    // Normalize both the tested code and every prefix to the same admitted
    // coordinate domain. Exercise every supported maximum depth so a masking
    // mismatch at one width cannot be hidden by the full-u32 round trip above.
    for (uint32_t maximum_depth = 0; maximum_depth <= 32; ++maximum_depth) {
        const uint32_t mask = admitted_mask(maximum_depth);
        const uint32_t admitted_x = x & mask;
        const uint32_t admitted_y = y & mask;
        const uint64_t admitted_code = morton::encode(admitted_x, admitted_y);
        const auto admitted_decoded = morton::decode(admitted_code);
        if (admitted_decoded.x != admitted_x ||
            admitted_decoded.y != admitted_y)
            atomicOr(failure, 2u);

        for (uint32_t depth = 0; depth <= maximum_depth; ++depth) {
            const uint32_t shift = maximum_depth - depth;
            const uint64_t prefix = morton::encode(
                shift_right(admitted_x, shift),
                shift_right(admitted_y, shift));
            const auto range =
                morton::prefix_range(prefix, depth, maximum_depth);
            if (!morton::contains(range, admitted_code))
                atomicOr(failure, 4u);
            if (depth) {
                const uint64_t ancestor = morton::encode(
                    shift_right(admitted_x, shift + 1),
                    shift_right(admitted_y, shift + 1));
                if (morton::parent(prefix) != ancestor)
                    atomicOr(failure, 8u);
            }
        }
    }
}

}  // namespace

int main() {
    try {
        expect(morton::valid_depth(0) && morton::valid_depth(32) &&
                   !morton::valid_depth(33),
               "Morton depth boundary changed");
        expect(morton::encode(0, 0) == 0 &&
                   morton::encode(UINT32_MAX, UINT32_MAX) == UINT64_MAX,
               "Morton endpoint encoding changed");
        expect(morton::decode(0).x == 0 && morton::decode(0).y == 0 &&
                   morton::decode(UINT64_MAX).x == UINT32_MAX &&
                   morton::decode(UINT64_MAX).y == UINT32_MAX,
               "Morton endpoint decoding changed");
        expect(morton::prefix_range(0, 0, 32).first == 0 &&
                   morton::prefix_range(0, 0, 32).last == UINT64_MAX,
               "depth-32 root range overflowed");
        expect(morton::prefix_range(1, 2, 1).first >
                   morton::prefix_range(1, 2, 1).last,
               "invalid prefix range was not empty");

        // Explicit full-width cases catch high-bit loss independently of the
        // exhaustive smaller-domain prefix checks below.
        constexpr uint32_t full_width_values[] = {
            0,
            1,
            UINT32_C(0x0000ffff),
            UINT32_C(0x00010000),
            UINT32_C(0x55555555),
            UINT32_C(0xaaaaaaaa),
            UINT32_C(0x80000000),
            UINT32_MAX,
        };
        for (uint32_t x : full_width_values) {
            for (uint32_t y : full_width_values) {
                const auto decoded = morton::decode(morton::encode(x, y));
                expect(decoded.x == x && decoded.y == y,
                       "full-u32 host Morton round trip failed");
            }
        }

        // Exercise every admitted coordinate width, including the zero-bit
        // root and the full 32-bit domain, with consistently normalized input.
        constexpr uint32_t depth_x = UINT32_C(0xd3a59c67);
        constexpr uint32_t depth_y = UINT32_C(0x6cb128fe);
        for (uint32_t maximum_depth = 0; maximum_depth <= 32;
             ++maximum_depth) {
            const uint32_t mask = admitted_mask(maximum_depth);
            const uint32_t x = depth_x & mask;
            const uint32_t y = depth_y & mask;
            const uint64_t code = morton::encode(x, y);
            for (uint32_t depth = 0; depth <= maximum_depth; ++depth) {
                const uint32_t shift = maximum_depth - depth;
                const uint64_t prefix = morton::encode(
                    shift_right(x, shift), shift_right(y, shift));
                expect(morton::contains(
                           morton::prefix_range(prefix, depth,
                                                maximum_depth),
                           code),
                       "admitted-depth host prefix lost a descendant");
            }
        }

        // Exhaust a complete 8-bit X/Y domain and every ancestor depth.
        for (uint32_t x = 0; x < 256; ++x) {
            for (uint32_t y = 0; y < 256; ++y) {
                const auto code = morton::encode(x, y);
                const auto decoded = morton::decode(code);
                expect(decoded.x == x && decoded.y == y,
                       "host Morton round trip failed");
                for (uint32_t depth = 0; depth <= 8; ++depth) {
                    const uint32_t shift = 8 - depth;
                    const uint64_t prefix =
                        morton::encode(x >> shift, y >> shift);
                    expect(morton::contains(
                               morton::prefix_range(prefix, depth, 8), code),
                           "host prefix range lost a descendant");
                    if (depth) {
                        const uint32_t quadrant =
                            ((x >> shift) & 1u) |
                            (((y >> shift) & 1u) << 1);
                        const uint64_t ancestor = morton::encode(
                            x >> (shift + 1), y >> (shift + 1));
                        expect(morton::child(ancestor, quadrant) == prefix &&
                                   morton::parent(prefix) == ancestor,
                               "Morton parent/child relation changed");
                    }
                }
            }
        }

        uint32_t* failure = nullptr;
        check(cudaMalloc(&failure, sizeof(uint32_t)));
        check(cudaMemset(failure, 0, sizeof(uint32_t)));
        device_properties<<<256, 256>>>(failure);
        check(cudaDeviceSynchronize());
        uint32_t host_failure = UINT32_MAX;
        check(cudaMemcpy(&host_failure, failure, sizeof(host_failure),
                         cudaMemcpyDeviceToHost));
        check(cudaFree(failure));
        expect(host_failure == 0,
               "device Morton round-trip/prefix properties failed");
        std::cout << "Morton encode/decode/parent/child/prefix properties pass"
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

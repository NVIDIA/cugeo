// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/geometry/proximity_morton.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

void expect(bool value) {
    if (!value) std::abort();
}

uint32_t quantize_down(double value, double lower, double upper) {
    if (value <= lower || !(upper > lower)) return 0;
    if (value >= upper) return UINT32_MAX;
    const auto scaled = (value - lower) / (upper - lower) * UINT32_MAX;
    if (!(scaled > 0.)) return 0;
    if (scaled >= double(UINT32_MAX)) return UINT32_MAX;
    return static_cast<uint32_t>(std::floor(scaled));
}

uint32_t quantize_up(double value, double lower, double upper) {
    if (value <= lower || !(upper > lower)) return 0;
    if (value >= upper) return UINT32_MAX;
    const auto scaled = (value - lower) / (upper - lower) * UINT32_MAX;
    if (!(scaled > 0.)) return 0;
    if (scaled >= double(UINT32_MAX)) return UINT32_MAX;
    return static_cast<uint32_t>(std::ceil(scaled));
}

// BIGMIN against brute force: every code of every rectangle's key
// interval on `bits`-bit axes; `step` thins the rectangles of larger grids.
void verify_bigmin(uint32_t bits, uint32_t step) {
    using cugeo_geometry_cuda::geometry::morton_code::decode;
    using cugeo_geometry_cuda::geometry::morton_code::encode;
    namespace pm = cugeo_geometry_cuda::proximity_morton;
    const uint32_t side = 1u << bits;
    for (uint32_t xmin = 0; xmin < side; xmin += step)
        for (uint32_t xmax = xmin; xmax < side; xmax += step)
            for (uint32_t ymin = 0; ymin < side; ymin += step)
                for (uint32_t ymax = ymin; ymax < side; ymax += step) {
                    const auto low = encode(xmin, ymin);
                    const auto high = encode(xmax, ymax);
                    // Walking down from high: the least in-box code above z.
                    uint64_t next = UINT64_MAX;
                    for (uint64_t z = high + 1; z-- > low;) {
                        const auto c = decode(z);
                        const bool inside = c.x >= xmin && c.x <= xmax &&
                                            c.y >= ymin && c.y <= ymax;
                        expect(pm::code_in_box(z, low, high) == inside);
                        if (!inside) expect(pm::bigmin(z, low, high) == next);
                        else next = z;
                    }
                }
}

}  // namespace

int main() {
    using cugeo_geometry_cuda::geometry::morton_code::encode;

    verify_bigmin(4, 1);
    verify_bigmin(6, 5);

    // Exhaust every four-bit rectangle and every point inside it. Morton is
    // not rectangle-contiguous, but its disjoint bit planes are monotone in
    // each coordinate, so the endpoint interval is a complete superset.
    for (uint32_t xmin = 0; xmin < 16; ++xmin)
        for (uint32_t xmax = xmin; xmax < 16; ++xmax)
            for (uint32_t ymin = 0; ymin < 16; ++ymin)
                for (uint32_t ymax = ymin; ymax < 16; ++ymax)
                    for (uint32_t x = xmin; x <= xmax; ++x)
                        for (uint32_t y = ymin; y <= ymax; ++y)
                            expect(encode(xmin, ymin) <= encode(x, y) &&
                                   encode(x, y) <= encode(xmax, ymax));

    // Signed source coordinates and outward floor/ceil quantization retain
    // the same ordering proof, including clamped and zero-span extents.
    constexpr double lower = -19.25;
    constexpr double upper = 37.75;
    for (int low_step = -4; low_step <= 60; ++low_step)
        for (int high_step = low_step; high_step <= 64; ++high_step) {
            const auto low = lower + low_step;
            const auto high = lower + high_step;
            const auto low_key = encode(quantize_down(low, lower, upper),
                                        quantize_down(low, lower, upper));
            const auto high_key = encode(quantize_up(high, lower, upper),
                                         quantize_up(high, lower, upper));
            for (int step = low_step; step <= high_step; ++step) {
                const auto value = lower + step;
                const auto point_key =
                    encode(quantize_down(value, lower, upper),
                           quantize_down(value, lower, upper));
                expect(low_key <= point_key && point_key <= high_key);
            }
        }
    expect(quantize_down(1., 2., 2.) == 0 &&
           quantize_up(1., 2., 2.) == 0);
    const auto almost_upper = std::nextafter(upper, lower);
    expect(quantize_down(almost_upper, lower, upper) <= UINT32_MAX &&
           quantize_up(almost_upper, lower, upper) <= UINT32_MAX &&
           quantize_down(std::nextafter(lower, upper), lower, upper) <=
               quantize_up(std::nextafter(lower, upper), lower, upper));
    expect(cugeo_geometry_cuda::proximity_morton::admit_span(0, 1000));
    expect(cugeo_geometry_cuda::proximity_morton::admit_span(64, 128));
    expect(!cugeo_geometry_cuda::proximity_morton::admit_span(65, 128));
}

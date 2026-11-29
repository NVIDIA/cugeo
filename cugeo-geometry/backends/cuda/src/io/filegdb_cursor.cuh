// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "filegdb_decode.h"
#include <cuda_runtime.h>
#include <climits>

namespace cugeo_geometry_cuda::filegdb {
struct Cursor {
    const uint8_t* data;
    uint64_t pos, end;
    RowStatus status = RowStatus::ok;
    __device__ bool good() const { return status == RowStatus::ok; }
    __device__ uint64_t integer(unsigned bits, bool signed_value = false, bool* negative = nullptr) {
        uint64_t value = 0;
        unsigned shift = 0, index = 0;
        bool sign = false;
        while (good()) {
            if (pos == end) { status = RowStatus::truncated; break; }
            const unsigned byte = data[pos++];
            const unsigned payload = byte & ((signed_value && index == 0) ? 63u : 127u);
            if (index == 0 && signed_value) sign = (byte & 64u) != 0;
            if (shift >= bits || uint64_t(payload) > (UINT64_MAX >> (64 - bits) >> shift)) {
                status = RowStatus::varint_overflow; break;
            }
            value |= uint64_t(payload) << shift;
            if (!(byte & 128)) {
                if (index && payload == 0) status = RowStatus::overlong;
                if (signed_value && sign && value == 0) status = RowStatus::overlong;
                if (negative) *negative = sign;
                return value;
            }
            shift += (signed_value && index == 0) ? 6u : 7u;
            ++index;
        }
        return 0;
    }
    __device__ int64_t delta(int64_t previous) {
        bool negative = false;
        const uint64_t magnitude = integer(64, true, &negative);
        const uint64_t limit = uint64_t(INT64_MAX) + uint64_t(negative);
        if (!good()) return 0;
        if (magnitude > limit) { status = RowStatus::varint_overflow; return 0; }
        const int64_t value = negative ? (magnitude == (uint64_t{1} << 63) ? INT64_MIN : -int64_t(magnitude))
                                       : int64_t(magnitude);
        if ((value > 0 && previous > INT64_MAX - value) ||
            (value < 0 && previous < INT64_MIN - value)) {
            status = RowStatus::coordinate_overflow; return 0;
        }
        return previous + value;
    }
};
__device__ inline double ordinate(int64_t value, const Column& c, unsigned axis) {
    return __dadd_rn(__ddiv_rn(double(value), c.scale[axis]), c.origin[axis]);
}
__device__ inline double point_ordinate(uint64_t value, const Column& c, unsigned axis) {
    return value ? __dadd_rn(__ddiv_rn(double(value - 1), c.scale[axis]), c.origin[axis])
                 : __longlong_as_double(0x7ff8000000000000ll);
}
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: str_order of str_order.cuh. Each pass is one device-wide LSD radix
// sort over every group at once, so one large group and many small ones
// both fill the device: the high word of the key holds the item's group
// (first pass) or its slice's first position (second pass), the low word
// the ordered bits of the axis key. LSD radix sort is stable, which gives
// the input-order tie rule.
// Does not own: the keys or their consumers.
#include "str_order.cuh"

#include "primitives.cuh"

#include <cub/device/device_for.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cuda/functional>
#include <cuda/std/bit>
#include <cuda/std/tuple>

namespace cugeo_geometry_cuda::segments {
namespace {

struct Key {
    uint64_t high, low;
};

struct KeyWords {
    __host__ __device__ cuda::std::tuple<uint64_t&, uint64_t&> operator()(Key& key) const {
        return {key.high, key.low};
    }
};

// Unsigned bits that order as the binary64 values do, -0 mapped to +0 and
// every NaN to one value above +Inf.
__device__ __forceinline__ uint64_t ordered_bits(double value) {
    constexpr uint64_t kSign = uint64_t(1) << 63, kInfinity = 0x7ff0000000000000ull;
    constexpr uint64_t kNaN = 0x7ff8000000000000ull;
    uint64_t bits = uint64_t(__double_as_longlong(value));
    const uint64_t magnitude = bits & ~kSign;
    bits = magnitude == 0 ? 0 : bits;
    bits = magnitude > kInfinity ? kNaN : bits;
    return bits & kSign ? ~bits : bits | kSign;
}

// Marks each nonempty group's first item with the group; a maximum scan over
// the marks (zero elsewhere) then gives every item its group.
struct GroupStarts {
    const uint64_t* first;
    uint64_t* group_of;
    __device__ void operator()(uint64_t g) const {
        if (first[g] < first[g + 1]) group_of[first[g]] = g;
    }
};

template <class Index>
struct ByX {
    const double* x;
    const uint64_t* group_of;
    Key* keys;
    Index* items;
    __device__ void operator()(uint64_t i) const {
        keys[i] = {group_of[i], ordered_bits(x[i])};
        items[i] = Index(i);
    }
};

// keys[j].high, the group after the first pass, becomes the first position
// of the slice that holds position j.
template <class Index>
struct ByY {
    const double* y;
    const uint64_t* first;
    Key* keys;
    const Index* items;
    __device__ void operator()(uint64_t j) const {
        const uint64_t start = first[keys[j].high], n = first[keys[j].high + 1] - start;
        const uint64_t slices = str_slices(n), per = (n + slices - 1) / slices;
        keys[j] = {start + (j - start) / per * per, ordered_bits(y[items[j]])};
    }
};

template <class Index>
struct Widen {
    const Index* items;
    uint64_t* order;
    __device__ void operator()(uint64_t j) const { order[j] = items[j]; }
};

struct Scratch {
    Workspace& ws;
    void* keys = nullptr;
    void* items = nullptr;
    ~Scratch() {
        if (items) ws.release(items);
        if (keys) ws.release(keys);
    }
};

template <class Op>
int bulk(uint64_t n, Op op, Workspace& ws) {
    const cudaError_t status = cub::DeviceFor::Bulk(int64_t(n), op, ws.stream);
    if (status == cudaSuccess) ++ws.primitive_calls;
    return int(status);
}

template <class Index>
int sort(cub::DoubleBuffer<Key>& keys, cub::DoubleBuffer<Index>& items, uint64_t n, int high_bits,
         Workspace& ws) {
    return cub_call(ws, [&](void* temp, size_t& bytes) {
        return cub::DeviceRadixSort::SortPairs(temp, bytes, keys, items, int64_t(n), KeyWords{}, 0,
                                               64 + high_bits, ws.stream);
    });
}

template <class Index>
int str_order(const double* x, const double* y, const uint64_t* first, uint64_t groups,
              uint64_t n, uint64_t* order, Workspace& ws) {
    Scratch scratch{ws};
    scratch.keys = ws.allocate(2 * n * sizeof(Key));
    scratch.items = ws.allocate(2 * n * sizeof(Index));
    auto* key = static_cast<Key*>(scratch.keys);
    auto* item = static_cast<Index*>(scratch.items);
    cub::DoubleBuffer<Key> keys(key, key + n);
    cub::DoubleBuffer<Index> items(item, item + n);
    // The alternate key buffer is free until the first sort writes it.
    auto* group_of = reinterpret_cast<uint64_t*>(keys.Alternate());
    if (cudaError_t s = cudaMemsetAsync(group_of, 0, n * sizeof(uint64_t), ws.stream)) return int(s);
    if (int s = bulk(groups, GroupStarts{first, group_of}, ws)) return s;
    if (int s = inclusive_scan(group_of, n, cuda::maximum<uint64_t>{}, ws)) return s;
    if (int s = bulk(n, ByX<Index>{x, group_of, keys.Current(), items.Current()}, ws)) return s;
    if (int s = sort(keys, items, n, cuda::std::bit_width(groups - 1), ws)) return s;
    if (int s = bulk(n, ByY<Index>{y, first, keys.Current(), items.Current()}, ws)) return s;
    if (int s = sort(keys, items, n, cuda::std::bit_width(n - 1), ws)) return s;
    return bulk(n, Widen<Index>{items.Current(), order}, ws);
}

}  // namespace

int str_order(const double* x, const double* y, const uint64_t* first, uint64_t groups,
              uint64_t items, uint64_t* order, Workspace& workspace) {
    if (!items) return 0;
    return items <= (uint64_t(1) << 32)
               ? str_order<uint32_t>(x, y, first, groups, items, order, workspace)
               : str_order<uint64_t>(x, y, first, groups, items, order, workspace);
}

}  // namespace cugeo_geometry_cuda::segments

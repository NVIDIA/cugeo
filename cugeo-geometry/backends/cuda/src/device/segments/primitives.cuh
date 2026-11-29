// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the segment-parallel helpers the device passes share (layer L1 of
// the geometry engine): grid sizing and thread indices for grid-stride
// loops, the search of an offsets array (which segment holds an item), the
// two-phase CUB device calls with their temporary storage taken from a
// workspace (any type with allocate(bytes), release(pointer),
// download(host, device, bytes), and stream and primitive_calls members, as
// Workspace has).
// Does not own: any pass, the Workspace contract and the host-callable
// offset sums (segments/workspace.h) or device memory policy.

#include "workspace.h"

#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/iterator>
#include <cuda_runtime.h>
#include <stdint.h>

#include <stddef.h>

namespace cugeo_geometry_cuda::segments {

constexpr int kThreads = 256;

// Blocks of a grid-stride loop over `items` items, `per_block` items a
// block: at least one block, at most 2^16.
inline int grid(uint64_t items, uint64_t per_block = kThreads) {
    const uint64_t blocks = (items + per_block - 1) / per_block;
    constexpr uint64_t limit = 1u << 16;
    return static_cast<int>(blocks == 0 ? 1 : (blocks < limit ? blocks : limit));
}

#ifdef __CUDACC__
// The calling thread's index in a one-dimensional grid, and the number of
// threads in it (a grid-stride loop's step).
__device__ __forceinline__ uint64_t thread_index() {
    return uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
}
__device__ __forceinline__ uint64_t thread_count() { return uint64_t(gridDim.x) * blockDim.x; }
#endif

// Offset position p if it leaves the monotone [0, rows] membership domain,
// else UINT64_MAX. The first and last endpoints are 0 and rows.
struct BadGroupOffset {
    const uint64_t* offsets;
    uint64_t groups, rows;
    __host__ __device__ uint64_t operator()(uint64_t p) const {
        const auto offset = offsets[p];
        const bool bad = offset > rows || (p == 0 && offset != 0) ||
                         (p > 0 && offset < offsets[p - 1]) ||
                         (p == groups && offset != rows);
        return bad ? p : UINT64_MAX;
    }
};

// The last i in [0, count) with offsets[i] <= value (offsets ascending,
// offsets[0] <= value): the segment holding item `value` when offsets[i] is
// segment i's first item.
__host__ __device__ __forceinline__ uint64_t last_at_most(const uint64_t* offsets,
                                                          uint64_t count, uint64_t value) {
    uint64_t low = 0, high = count;
    while (high - low > 1) {
        const uint64_t mid = low + (high - low) / 2;
        if (offsets[mid] <= value) low = mid;
        else high = mid;
    }
    return low;
}

// The first i in [low, high) with key_of(i) >= key (key_of ascending), or
// high when there is none.
template <class KeyOf>
__host__ __device__ __forceinline__ uint64_t first_at_least(uint64_t low, uint64_t high,
                                                            uint64_t key, KeyOf key_of) {
    while (low < high) {
        const uint64_t mid = low + (high - low) / 2;
        if (key_of(mid) < key) low = mid + 1;
        else high = mid;
    }
    return low;
}

// A two-phase CUB device call: call(nullptr, bytes) sizes its temporary
// storage, then call(temp, bytes) runs with `temp` from the workspace,
// released (stream-ordered) once it is queued. Returns a cudaError_t;
// counts a primitive call when it succeeds.
template <class Workspace, class Call>
int cub_call(Workspace& ws, Call&& call) {
    size_t bytes = 0;
    cudaError_t status = call(static_cast<void*>(nullptr), bytes);
    if (status != cudaSuccess) return int(status);
    void* temp = ws.allocate(bytes ? bytes : 1);
    status = call(temp, bytes);
    ws.release(temp);
    if (status == cudaSuccess) ++ws.primitive_calls;
    return int(status);
}

// values[i] = op(values[0], ..., values[i]) in place.
template <class Workspace, class T, class Op>
int inclusive_scan(T* values, uint64_t count, Op op, Workspace& ws) {
    return cub_call(ws, [&](void* temp, size_t& bytes) {
        return cub::DeviceScan::InclusiveScan(temp, bytes, values, values, op, int64_t(count),
                                              ws.stream);
    });
}

// values[i] = op(init, values[0], ..., values[i - 1]) in place (a scan of
// several counts at once, with a componentwise op).
template <class Workspace, class T, class Op>
int exclusive_scan(T* values, uint64_t count, Op op, T init, Workspace& ws) {
    return cub_call(ws, [&](void* temp, size_t& bytes) {
        return cub::DeviceScan::ExclusiveScan(temp, bytes, values, values, op, init,
                                              int64_t(count), ws.stream);
    });
}

// Each select below writes the number of items it selected into *selected
// (device); the forms with host_selected also download it
// (a host round trip), the others leave it for a later batched read
// (segments/readback.h).

// The items of `in` whose flag is nonzero, in order, into `out`.
template <class Workspace, class In, class Flags, class Out>
int select_flagged(In in, Flags flags, uint64_t count, Out out, uint64_t* selected,
                   Workspace& ws) {
    return cub_call(ws, [&](void* temp, size_t& bytes) {
        return cub::DeviceSelect::Flagged(temp, bytes, in, flags, out, selected, int64_t(count),
                                          ws.stream);
    });
}
template <class Workspace, class In, class Flags, class Out>
int select_flagged(In in, Flags flags, uint64_t count, Out out, uint64_t* selected,
                   Workspace& ws, uint64_t& host_selected) {
    const int status = select_flagged(in, flags, count, out, selected, ws);
    if (status != 0) return status;
    ws.download(&host_selected, selected, sizeof(uint64_t));
    return 0;
}

// The items of `in` that pass `keep`, in order, into `out`.
template <class Workspace, class In, class Out, class Keep>
int select_if(In in, uint64_t count, Keep keep, Out out, uint64_t* selected, Workspace& ws) {
    return cub_call(ws, [&](void* temp, size_t& bytes) {
        return cub::DeviceSelect::If(temp, bytes, in, out, selected, int64_t(count), keep,
                                     ws.stream);
    });
}
template <class Workspace, class In, class Out, class Keep>
int select_if(In in, uint64_t count, Keep keep, Out out, uint64_t* selected, Workspace& ws,
              uint64_t& host_selected) {
    const int status = select_if(in, count, keep, out, selected, ws);
    if (status != 0) return status;
    ws.download(&host_selected, selected, sizeof(uint64_t));
    return 0;
}

// The first item of each run of equal items of `in` (equal to the item before
// it under operator==), in order, into `out`; with `in` sorted, each distinct
// item once.
template <class Workspace, class In, class Out>
int select_unique(In in, uint64_t count, Out out, uint64_t* selected, Workspace& ws) {
    return cub_call(ws, [&](void* temp, size_t& bytes) {
        return cub::DeviceSelect::Unique(temp, bytes, in, out, selected, int64_t(count),
                                         ws.stream);
    });
}
template <class Workspace, class In, class Out>
int select_unique(In in, uint64_t count, Out out, uint64_t* selected, Workspace& ws,
                  uint64_t& host_selected) {
    const int status = select_unique(in, count, out, selected, ws);
    if (status != 0) return status;
    ws.download(&host_selected, selected, sizeof(uint64_t));
    return 0;
}

// The indices i in [0, count) that pass `keep`, ascending.
template <class Workspace, class Index, class Keep>
int select_indices(uint64_t count, Keep keep, Index* out, uint64_t* selected, Workspace& ws) {
    return select_if(cuda::counting_iterator<Index>{0}, count, keep, out, selected, ws);
}
template <class Workspace, class Index, class Keep>
int select_indices(uint64_t count, Keep keep, Index* out, uint64_t* selected, Workspace& ws,
                   uint64_t& host_selected) {
    return select_if(cuda::counting_iterator<Index>{0}, count, keep, out, selected, ws,
                     host_selected);
}

}  // namespace cugeo_geometry_cuda::segments

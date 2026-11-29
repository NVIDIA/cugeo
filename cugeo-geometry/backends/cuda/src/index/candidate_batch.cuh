// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared many-query paging for candidate-index strategies.
//
// A page covers a chunk of consecutive queries: a count pass sizes each
// query's remaining candidate sequence (clipped at capacity + 1, which is
// enough to locate the page boundary), a CCCL exclusive scan (through the
// primitive bridge) assigns page slots in query order, and a scatter pass
// traverses only queries whose slots start inside the page. The unique query
// whose slot range straddles the page capacity records the exact
// continuation (query, skip) and saves its suspended traversal state, so the
// next page resumes that query in O(1) instead of re-walking its first
// `skip` candidates. Strategies choose how many lanes walk one query
// (CandidateBatchSchedule); lane groups only use full-warp collectives
// inside warp-uniform loops.
//
// Planned paging (CandidateBatchPaging::Planned) instead counts each query's
// whole sequence once per plan of at most chunk_limit queries, selects the
// queries with candidates and scans their starts; the host reads only the
// plan's total. A planned page then
// covers fixed slots [base, base + rows) of the plan's sequence: each thread
// or lane group finds its query by a search of the starts, so a page needs no
// count pass, scan or read, and the straddling query's walk alternates
// between the two resume records by page parity.

#include "../geometry/morton_code.h"
#include "../primitives/bridge.h"
#include "candidate_index.h"
#include "kernel_launch.cuh"
#include "primitive_status.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace cugeo_geometry_cuda::index::batch {

inline constexpr std::uint64_t chunk_limit = candidate_batch_plan_limit;
inline constexpr unsigned threads = 256;
inline constexpr std::uint64_t alignment = 256;
inline constexpr std::uint32_t morton_key_bits = 32;

// Under planned paging a plan leaves its total in `emitted` and its count of
// queries with candidates in `skip`.
struct Control {
    std::uint64_t emitted;
    std::uint64_t next_query;
    std::uint64_t skip;
    std::uint32_t error;
    std::uint32_t reserved;
};

struct Layout {
    // Continuation: per chunk entry. Planned: per plan query, plus one.
    std::uint64_t counts = 0;
    std::uint64_t offsets = 0;
    std::uint64_t cache = 0;
    std::uint64_t cache_rows = 0;
    std::uint64_t entries = 0;
    std::uint64_t entry_bytes = 0;
    std::uint64_t resume_read = 0;
    std::uint64_t resume_write = 0;
    std::uint64_t resume_bytes = 0;
    std::uint64_t keys[2]{};
    std::uint64_t order[2]{};
    // Planned only: the plan's queries with candidates and their count.
    std::uint64_t active = 0;
    std::uint64_t selected = 0;
    std::uint64_t scan = 0;
    std::uint64_t scan_bytes = 0;
    std::uint64_t bytes = 0;
    std::uint64_t chunk = 0;
};

struct Spans {
    Layout layout{};
    Control* control = nullptr;
    std::uint64_t* counts = nullptr;
    std::uint64_t* offsets = nullptr;
    // Up to layout.cache_rows leading candidates per chunk entry, recorded
    // by the count pass (null when the strategy keeps no cache).
    std::uint64_t* cache = nullptr;
    // layout.entry_bytes of strategy state per chunk entry (null if none).
    void* entries = nullptr;
    // Suspended traversal of the continuation query: read by this page,
    // written by this page's straddling query (double buffered).
    void* resume_read = nullptr;
    void* resume_write = nullptr;
    std::uint64_t* keys[2]{};
    std::uint64_t* order_buffers[2]{};
    // Processing permutation of this page's chunk, or null for identity.
    const std::uint64_t* order = nullptr;
    cugeo_geometry_cuda_primitive_span scan{};
    std::uint64_t* active = nullptr;
    std::uint64_t* selected = nullptr;
};

// Domain used to quantize query centers: a device box (read by the key
// kernel) or, when null, `value`.
struct Domain {
    const CandidateBox* device = nullptr;
    CandidateBox value{};
};

inline std::uint64_t align_up(std::uint64_t value) {
    return (value + alignment - 1) / alignment * alignment;
}

// Storage: control block, per-query counts and offsets for one chunk, an
// optional per-query candidate cache (`cache_rows` rows per chunk entry),
// optional strategy state (`entry_bytes` per chunk entry), two
// strategy-defined resume records, Morton order buffers and the scan
// scratch. Planned paging instead sizes counts and offsets (the starts) for
// the queries of one plan, at most chunk_limit, and one more, strategy state
// for each of them, and replaces the cache and order buffers by the active
// list and its count. Capacity when the sizes overflow or a count is past the
// primitive's limits; otherwise the status of a failed primitive size query
// (primitive_status): BadView when the primitive does not accept the device
// or context, DeviceError when a CUDA call fails, a query of the current
// device or context included.
inline CandidateStatus layout(std::int32_t device, void* cuda_context,
                   std::uint64_t queries, std::uint64_t resume_bytes,
                   Layout* out, std::uint64_t cache_rows = 0,
                   std::uint64_t entry_bytes = 0,
                   CandidateBatchPaging paging =
                       CandidateBatchPaging::Continuation) noexcept {
    const bool planned = paging == CandidateBatchPaging::Planned;
    if (planned) cache_rows = 0;
    const auto plan = std::min(queries, chunk_limit);
    const auto chunk = planned ? plan + 1 : std::max<std::uint64_t>(1, plan);
    cugeo_geometry_cuda_primitive_context context{sizeof(cugeo_geometry_cuda_primitive_context),
                                    CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,
                                    CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER,
                                    device,
                                    0,
                                    cuda_context,
                                    nullptr};
    cugeo_geometry_cuda_primitive_request request{};
    request.struct_size = sizeof(request);
    request.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64;
    request.count = chunk;
    cugeo_geometry_cuda_primitive_requirements needs{};
    const auto queried = [&] {
        return primitive_status(cugeo_geometry_cuda_primitive_query(&context, &request, &needs));
    };
    if (const auto status = queried(); status != CandidateStatus::Success)
        return status;
    auto scratch = needs.scratch_bytes;
    if (planned) {
        request.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64;
        request.count = plan;
    } else {
        request.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64;
        request.begin_bit = 0;
        request.end_bit = morton_key_bits;
    }
    if (const auto status = queried(); status != CandidateStatus::Success)
        return status;
    scratch = std::max(scratch, needs.scratch_bytes);
    if (scratch > UINT64_MAX / 2) return CandidateStatus::Capacity;
    out->counts = align_up(sizeof(Control));
    out->offsets = align_up(out->counts + chunk * sizeof(std::uint64_t));
    out->cache = align_up(out->offsets + chunk * sizeof(std::uint64_t));
    out->cache_rows = cache_rows;
    out->entries =
        align_up(out->cache + chunk * cache_rows * sizeof(std::uint64_t));
    out->entry_bytes = entry_bytes;
    out->resume_read =
        align_up(out->entries + (planned ? plan : chunk) * entry_bytes);
    out->resume_write = align_up(out->resume_read + resume_bytes);
    out->resume_bytes = resume_bytes;
    auto next = align_up(out->resume_write + resume_bytes);
    if (planned) {
        out->active = next;
        out->selected = align_up(next + plan * sizeof(std::uint64_t));
        next = align_up(out->selected + sizeof(std::uint64_t));
    } else {
        for (int i = 0; i < 2; ++i) {
            out->keys[i] = next;
            next = align_up(next + chunk * sizeof(std::uint64_t));
            out->order[i] = next;
            next = align_up(next + chunk * sizeof(std::uint64_t));
        }
    }
    out->scan = next;
    out->scan_bytes = scratch;
    out->bytes = out->scan + scratch;
    out->chunk = chunk;
    return CandidateStatus::Success;
}

inline Spans spans(void* storage, const Layout& layout) noexcept {
    auto* base = static_cast<std::uint8_t*>(storage);
    return {layout, reinterpret_cast<Control*>(base),
            reinterpret_cast<std::uint64_t*>(base + layout.counts),
            reinterpret_cast<std::uint64_t*>(base + layout.offsets),
            layout.cache_rows
                ? reinterpret_cast<std::uint64_t*>(base + layout.cache)
                : nullptr,
            layout.entry_bytes ? base + layout.entries : nullptr,
            base + layout.resume_read, base + layout.resume_write,
            {reinterpret_cast<std::uint64_t*>(base + layout.keys[0]),
             reinterpret_cast<std::uint64_t*>(base + layout.keys[1])},
            {reinterpret_cast<std::uint64_t*>(base + layout.order[0]),
             reinterpret_cast<std::uint64_t*>(base + layout.order[1])},
            nullptr,
            {base + layout.scan, layout.scan_bytes},
            layout.active
                ? reinterpret_cast<std::uint64_t*>(base + layout.active)
                : nullptr,
            layout.selected
                ? reinterpret_cast<std::uint64_t*>(base + layout.selected)
                : nullptr};
}

// Exact integer image of a double's order: for every non-NaN a and b,
// a <= b iff ordered(a) <= ordered(b) (-0 and +0 map to the same key).
// Traversals compare boxes through it because FP64 comparisons issue at a
// small fraction of the integer rate on many GPUs.
__device__ __forceinline__ long long ordered(double value) {
    const long long bits = __double_as_longlong(value);
    return bits < 0 ? (bits ^ 0x7fffffffffffffffll) + 1 : bits;
}

struct OrderedBox {
    long long xmin;
    long long ymin;
    long long xmax;
    long long ymax;
};

__device__ __forceinline__ OrderedBox ordered(CandidateBox box) {
    return {ordered(box.xmin), ordered(box.ymin), ordered(box.xmax),
            ordered(box.ymax)};
}

// The double predicate `present(query) && present(box) && closed overlap`
// for a present query.
__device__ __forceinline__ bool overlaps(const OrderedBox& query,
                                         const OrderedBox& box) {
    return box.xmin <= box.xmax && box.ymin <= box.ymax &&
           query.xmin <= box.xmax && query.xmax >= box.xmin &&
           query.ymin <= box.ymax && query.ymax >= box.ymin;
}

__device__ inline bool valid_query(CandidateBox box) {
    return isfinite(box.xmin) && isfinite(box.ymin) && isfinite(box.xmax) &&
           isfinite(box.ymax) && box.xmin <= box.xmax && box.ymin <= box.ymax;
}

static __global__ void validate_queries(const CandidateBox* queries,
                                 std::uint64_t count, Control* control) {
    for (std::uint64_t i = std::uint64_t(blockIdx.x) * blockDim.x +
                           threadIdx.x;
         i < count; i += std::uint64_t(gridDim.x) * blockDim.x)
        if (!valid_query(queries[i])) control->error = 1;
}

__device__ inline std::uint32_t quantize(double value, double low,
                                         double high) {
    if (!(high > low)) return 0;
    const double unit = (value - low) / (high - low);
    if (!(unit > 0)) return 0;
    if (unit >= 1) return 0xffffu;
    return static_cast<std::uint32_t>(unit * 65535.0);
}

static __global__ void morton_order_keys(const CandidateBox* queries,
                                         std::uint64_t first,
                                         std::uint64_t chunk, Domain domain,
                                         std::uint64_t* keys,
                                         std::uint64_t* order) {
    const auto box = domain.device ? *domain.device : domain.value;
    for (std::uint64_t t = std::uint64_t(blockIdx.x) * blockDim.x +
                           threadIdx.x;
         t < chunk; t += std::uint64_t(gridDim.x) * blockDim.x) {
        const auto query = queries[first + t];
        const double x = 0.5 * query.xmin + 0.5 * query.xmax;
        const double y = 0.5 * query.ymin + 0.5 * query.ymax;
        keys[t] = geometry::morton_code::encode(
            quantize(x, box.xmin, box.xmax), quantize(y, box.ymin, box.ymax));
        order[t] = t;
    }
}

// Chunk entry processed by thread slot `t` of a page.
__device__ inline std::uint64_t entry(const std::uint64_t* order,
                                      std::uint64_t t) {
    return order ? order[t] : t;
}

// Counting stops at capacity + 1 remaining candidates: any larger count
// straddles the page boundary at the same place.
__device__ inline std::uint64_t count_limit(std::uint64_t capacity) {
    return capacity + 1;
}

// Scatter-pass prologue. Publishes the page size and continuation owned by
// this entry and returns false when the entry has nothing to write.
// `*straddles` marks the unique entry that must save its suspended walk.
__device__ inline bool page_slot(std::uint64_t i, std::uint64_t chunk,
                                 std::uint64_t first, std::uint64_t skip,
                                 const std::uint64_t* counts,
                                 const std::uint64_t* offsets,
                                 std::uint64_t capacity, Control* control,
                                 std::uint64_t* start,
                                 std::uint64_t* query_skip,
                                 bool* straddles, bool writer = true) {
    *start = offsets[i];
    const auto count = counts[i];
    *query_skip = i ? 0 : skip;
    *straddles = false;
    if (i + 1 == chunk && writer) {
        const auto total = *start + count;
        control->emitted = total < capacity ? total : capacity;
        if (total <= capacity) {
            control->next_query = first + chunk;
            control->skip = 0;
        }
    }
    if (*start <= capacity && count > capacity - *start) {
        // The unique entry whose slots straddle the page boundary.
        if (writer) {
            control->next_query = first + i;
            control->skip = *query_skip + (capacity - *start);
        }
        *straddles = *start < capacity;
    }
    return *start < capacity && count;
}

// A planned page as its scatter kernel reads it. Plan query i (cursor query
// first + i) holds slots [starts[i], starts[i] + counts[i]) of the plan's
// sequence; `active` lists the plan queries with candidates in ascending
// order, *selected of them. `starts` is null under continuation paging.
struct Plan {
    const std::uint64_t* counts = nullptr;
    const std::uint64_t* starts = nullptr;
    const std::uint64_t* active = nullptr;
    const std::uint64_t* selected = nullptr;
    std::uint64_t base = 0;
};

// Scatter-pass prologue of planned page entry `t` (page slots [base, base +
// rows)): its plan query `*i`, first page slot `*start`, candidates published
// by earlier pages `*query_skip`, and one past its last page slot `*end`.
// `*straddles` marks the entry whose sequence continues on the next page.
// False when the page holds fewer entries. At most `rows` active queries meet
// a page, as each takes one of its slots.
__device__ inline bool plan_slot(const Plan& plan, std::uint64_t t,
                                 std::uint64_t rows, std::uint64_t* i,
                                 std::uint64_t* start,
                                 std::uint64_t* query_skip,
                                 std::uint64_t* end, bool* straddles) {
    const auto selected = *plan.selected;
    // One past the last active query whose sequence starts at or before
    // `base`: that query holds slot `base`, as no query between two active
    // ones has a candidate.
    std::uint64_t low = 0, high = selected;
    while (low < high) {
        const auto middle = low + (high - low) / 2;
        if (plan.starts[plan.active[middle]] <= plan.base)
            low = middle + 1;
        else
            high = middle;
    }
    if (!low || t >= selected - (low - 1)) return false;
    *i = plan.active[low - 1 + t];
    const auto from = plan.starts[*i];
    const auto to = from + plan.counts[*i];
    const auto limit = plan.base + rows;
    if (from >= limit) return false;
    const auto at = from > plan.base ? from : plan.base;
    *start = at - plan.base;
    *query_skip = at - from;
    *end = (to < limit ? to : limit) - plan.base;
    *straddles = to > limit;
    return true;
}

// Writes one query's candidates, in traversal order, into page slots below
// `bound`; slots from `bound` to `capacity` are counted but not written.
struct ScatterSink {
    std::uint64_t slot;
    std::uint64_t capacity;
    std::uint64_t query;
    std::uint64_t* query_output;
    std::uint64_t* row_output;
    std::uint64_t bound = UINT64_MAX;

    // Returns false once the page is full.
    __device__ bool operator()(std::uint64_t row) {
        if (slot < bound) {
            query_output[slot] = query;
            row_output[slot] = row;
        }
        return ++slot < capacity;
    }

    // Thread form: the candidates rows[bit] for each set bit of `mask`, in
    // bit order. Returns false once the page is full; `*resume` is then one
    // past the bit that filled it.
    __device__ bool emit(unsigned mask, const std::uint64_t* rows,
                         unsigned* resume) {
        while (mask) {
            const unsigned bit = __ffs(mask) - 1;
            mask &= mask - 1;
            if (slot < bound) {
                query_output[slot] = query;
                row_output[slot] = rows[bit];
            }
            if (++slot >= capacity) {
                *resume = bit + 1;
                return false;
            }
        }
        return true;
    }

    // Group forms: every lane of the query's lane group holds this sink's
    // identical state and calls with identical arguments (see the lane
    // group contract below). One candidate per set bit of `mask`, in bit
    // order; group member L supplies the row for bit L. Returns how many
    // leading candidates were taken.
    __device__ unsigned warp_mask(unsigned mask, unsigned lane,
                                  std::uint64_t row) {
        const auto room = capacity - slot;
        const unsigned total = __popc(mask);
        const unsigned taken = total < room ? total : unsigned(room);
        const unsigned rank = __popc(mask & ((1u << lane) - 1u));
        if (((mask >> lane) & 1u) && rank < taken && slot + rank < bound) {
            query_output[slot + rank] = query;
            row_output[slot + rank] = row;
        }
        slot += taken;
        return taken;
    }
    // A contiguous run rows[first, last); returns rows taken.
    __device__ std::uint64_t warp_run(const std::uint64_t* rows,
                                      std::uint64_t first, std::uint64_t last,
                                      unsigned lane) {
        const auto room = capacity - slot;
        const auto taken = last - first < room ? last - first : room;
        for (std::uint64_t i = lane; i < taken && slot + i < bound; i += 32) {
            query_output[slot + i] = query;
            row_output[slot + i] = rows[first + i];
        }
        slot += taken;
        return taken;
    }
    __device__ bool full() const { return slot >= capacity; }
};

// The sink of a scatter entry writing page slots [start, end). A planned
// entry that does not straddle the page walks on past `end` without writing,
// so it ends at slot `end` exactly when its walk yields the candidates its
// plan counted: fewer end below it, more end at `end + 1`.
__device__ inline ScatterSink entry_sink(const Plan& plan, std::uint64_t start,
                                         std::uint64_t end, bool straddles,
                                         std::uint64_t query,
                                         std::uint64_t* query_output,
                                         std::uint64_t* row_output) {
    return {start, plan.starts && !straddles ? end + 1 : end, query,
            query_output, row_output, end};
}

// Counts candidates up to `limit`; returns false once the limit is reached.
// With a cache, the first `cache_rows` candidates are also recorded, so a
// scatter pass can publish a short sequence without walking again.
struct CountSink {
    std::uint64_t count;
    std::uint64_t limit;
    std::uint64_t* cache = nullptr;
    std::uint64_t cache_rows = 0;

    __device__ bool operator()(std::uint64_t row) {
        if (count < cache_rows) cache[count] = row;
        return ++count < limit;
    }
    __device__ bool emit(unsigned mask, const std::uint64_t* rows,
                         unsigned*) {
        for (auto bits = mask; bits; bits &= bits - 1) {
            const auto slot = count + __popc(mask & ~bits);
            if (slot >= cache_rows) break;
            cache[slot] = rows[__ffs(bits) - 1];
        }
        return add(__popc(mask));
    }
    __device__ bool add(std::uint64_t rows) {
        count = rows < limit - count ? count + rows : limit;
        return count < limit;
    }
    __device__ unsigned warp_mask(unsigned mask, unsigned lane,
                                  std::uint64_t row) {
        const unsigned rank = __popc(mask & ((1u << lane) - 1u));
        if (((mask >> lane) & 1u) && count + rank < cache_rows)
            cache[count + rank] = row;
        const unsigned total = __popc(mask);
        add(total);
        return total;
    }
    __device__ std::uint64_t warp_run(const std::uint64_t* rows,
                                      std::uint64_t first, std::uint64_t last,
                                      unsigned lane) {
        for (std::uint64_t i = lane; i < last - first && count + i < cache_rows;
             i += 32)
            cache[count + i] = rows[first + i];
        add(last - first);
        return last - first;
    }
    __device__ bool full() const { return count >= limit; }
};

// Scatter-pass shortcut: a query whose whole remaining sequence lies inside
// the page (it does not straddle) and fits the count pass's cache publishes
// the cached rows instead of walking. `member`/`width` split the copy.
__device__ inline bool publish_cached(const Spans& page, std::uint64_t i,
                                      std::uint64_t start, bool straddles,
                                      std::uint64_t query,
                                      std::uint64_t* query_output,
                                      std::uint64_t* row_output,
                                      unsigned member, unsigned width) {
    const auto rows = page.cache ? page.layout.cache_rows : 0;
    const auto count = page.counts[i];
    if (straddles || count > rows) return false;
    const auto* cached = page.cache + i * rows;
    for (auto k = std::uint64_t(member); k < count; k += width) {
        query_output[start + k] = query;
        row_output[start + k] = cached[k];
    }
    return true;
}

// Lane group contract. A cooperative walk gives each query a group of lanes
// (a whole warp, or an aligned sub-warp tile): all lanes of a group hold an
// identical copy of the query's walk state and derive every decision from
// same-address loads and full-mask (0xffffffff) ballots/shuffles. Every loop
// that contains a collective is warp uniform (it continues while any group
// of the warp is live; finished groups contribute identity), so every
// collective is reached by the whole warp. Lanes only split the independent
// tests of one node (children, leaf slots) or the probes of one search. The
// walk state and resume record are identical to the thread walk's, so a
// query suspended by either form resumes in the other.
inline constexpr unsigned full_mask = 0xffffffffu;

// The resident lanes L (multiprocessors × threads per multiprocessor) and
// the L2 bytes of `device` (an ordinal) that the default schedules read; a
// property is 0 when a driver query it reads fails or gives a value that is
// not positive, which leaves no runtime error pending. An L of 0 gives packed
// STR, the plain quadtree walk and the directory's leaf superset a
// cooperative limit of 0, so they walk one thread per query; the directory's
// exact and cell limits read no L. An L2 of 0 reads as holding every working
// set, so packed STR's limit stays lane_scale(L) and a planned plain
// quadtree page's stays batch_cooperative_limit. The cursors read L per page,
// so each of the first 64 ordinals keeps its first complete read; both
// properties are fixed for the process.
struct Hardware {
    std::uint64_t lanes = 0;
    double l2 = 0;
};

inline Hardware hardware(int device) noexcept {
    static std::atomic<std::uint64_t> known_lanes[64], known_l2[64];
    const bool kept = device >= 0 && device < 64;
    if (kept) {
        const auto lanes = known_lanes[device].load(std::memory_order_acquire);
        if (lanes)
            return {lanes, double(known_l2[device].load(std::memory_order_relaxed))};
    }
    Hardware h{};
    CUdevice handle = 0;
    if (cuDeviceGet(&handle, device) == CUDA_SUCCESS) {
        const auto read = [handle](CUdevice_attribute attribute) {
            int value = 0;
            return cuDeviceGetAttribute(&value, attribute, handle) == CUDA_SUCCESS &&
                           value > 0
                       ? std::uint64_t(value)
                       : std::uint64_t{0};
        };
        h.lanes = read(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) *
                  read(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR);
        h.l2 = double(read(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE));
    }
    if (kept && h.lanes > 0 && h.l2 > 0) {
        known_l2[device].store(std::uint64_t(h.l2), std::memory_order_relaxed);
        known_lanes[device].store(h.lanes, std::memory_order_release);
    }
    return h;
}

// Defaults behind CandidateBatchSchedule's zero fields. Chunks at least
// `sort_threshold` queries long are traversed in Morton order of their
// centers (a processing permutation only; slots stay in query-index order),
// so nearby queries share tree paths within a warp.
inline std::uint64_t sort_threshold(const CandidateBatchSchedule& schedule,
                                    std::uint64_t fallback) noexcept {
    return schedule.sort_threshold ? schedule.sort_threshold : fallback;
}

// Whether a page of `chunk` queries runs the cooperative (lane group per
// query) walk.
inline bool cooperative(const CandidateBatchSchedule& schedule,
                        std::uint64_t chunk,
                        std::uint64_t fallback_limit) noexcept {
    switch (schedule.walk) {
        case CandidateBatchWalk::Thread:
            return false;
        case CandidateBatchWalk::Cooperative:
            return true;
        case CandidateBatchWalk::Automatic:
            break;
    }
    return chunk <= (schedule.cooperative_limit ? schedule.cooperative_limit
                                                : fallback_limit);
}

inline bool valid_schedule(const CandidateBatchSchedule& schedule) noexcept {
    return !schedule.reserved &&
           (schedule.walk == CandidateBatchWalk::Automatic ||
            schedule.walk == CandidateBatchWalk::Thread ||
            schedule.walk == CandidateBatchWalk::Cooperative);
}

__device__ inline unsigned lane_id() { return threadIdx.x & 31u; }

// Launches `kernel` through launch_kernel on `ctas` CTAs of `threads`
// threads on `stream`; whether the runtime accepted it. `work` counts it
// when it did.
template <class... Params, class... Args>
bool launch(CandidateWork* work, void (*kernel)(Params...), unsigned ctas,
            cudaStream_t stream, Args... args) noexcept {
    if (launch_kernel(kernel, ctas, threads, stream, args...) != cudaSuccess)
        return false;
    ++work->kernel_launches;
    return true;
}

// Runs one primitive; `work` counts it as attempted unless execute refused it
// as CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID (CandidateWork). Requires spans from the batch
// layout, which sizes each for the request (scratch from the sizing query at
// the layout's largest count), so execute's span checks reject no span as too
// small: after a passing sizing query, CAPACITY comes from dispatch, and a
// CUDA status from execute's own query of the current device, context and
// stream, a span's pointer query or dispatch. Either fails the call.
inline bool executed(const cugeo_geometry_cuda_primitive_context& context,
                     const cugeo_geometry_cuda_primitive_request& request,
                     cugeo_geometry_cuda_primitive_span scratch, std::uint32_t* selected,
                     CandidateWork* work) noexcept {
    cugeo_geometry_cuda_primitive_requirements needs{};
    if (cugeo_geometry_cuda_primitive_query(&context, &request, &needs)) return false;
    const auto status =
        cugeo_geometry_cuda_primitive_execute(&context, &request, scratch, selected);
    if (status != CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID) ++work->primitive_calls;
    return status == CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
}

// Reads the control block after draining the stream; false on failure.
inline bool read_control(const Spans& spans, Control* host,
                         cudaStream_t stream, CandidateWork* work) noexcept {
    if (cudaMemcpyAsync(host, spans.control, sizeof(*host),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess)
        return false;
    ++work->scalar_reads;
    work->d2h_bytes += sizeof(*host);
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

// Host side of one page. `launch_count(first, chunk, skip, spans, stream,
// work)` and `launch_scatter(first, chunk, skip, capacity, query_output,
// row_output, spans, stream, work)` submit the strategy's kernels, each
// through launch(work, ...), and return false when the runtime rejected one;
// chunks of at least `sort_from` queries get a Morton processing order.
// Adds the page's work to `*work`.
template <class LaunchCount, class LaunchScatter>
CandidateStatus next_page(const cugeo_geometry_cuda_primitive_context& context,
                          const Spans& spans, std::uint64_t query_count,
                          CandidateBatchContinuation* continuation,
                          std::uint64_t* query_output,
                          std::uint64_t* row_output, std::uint64_t capacity,
                          std::uint64_t* output_count,
                          const CandidateBox* queries, Domain domain,
                          std::uint64_t sort_from,
                          LaunchCount launch_count,
                          LaunchScatter launch_scatter,
                          CandidateWork* work) noexcept {
    auto stream = static_cast<cudaStream_t>(context.stream);
    const auto first = continuation->next_query;
    const auto skip = continuation->skip;
    auto chunk = continuation->chunk ? continuation->chunk : capacity;
    chunk = std::min({chunk, spans.layout.chunk, query_count - first});
    // No reset: validation left `error` zero (any later error ends the
    // cursor), and the chunk's last entry rewrites `emitted` and, with the
    // straddling entry, `next_query` and `skip` on every page.
    // The previous page's straddling query saved its walk; resume from it.
    if (skip && cudaMemcpyAsync(spans.resume_read, spans.resume_write,
                                spans.layout.resume_bytes,
                                cudaMemcpyDeviceToDevice, stream) !=
                    cudaSuccess) {
        cudaStreamSynchronize(stream);
        return CandidateStatus::DeviceError;
    }
    Spans page = spans;
    if (chunk >= sort_from) {
        const auto grid = static_cast<unsigned>(std::min<std::uint64_t>(
            65535, (chunk + threads - 1) / threads));
        if (!launch(work, morton_order_keys, grid, stream, queries, first,
                    chunk, domain, spans.keys[0], spans.order_buffers[0])) {
            cudaStreamSynchronize(stream);
            return CandidateStatus::DeviceError;
        }
        cugeo_geometry_cuda_primitive_request sort{};
        sort.struct_size = sizeof(sort);
        sort.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64;
        sort.count = chunk;
        sort.input = {spans.keys[0], chunk * sizeof(std::uint64_t)};
        sort.output = {spans.keys[1], chunk * sizeof(std::uint64_t)};
        sort.values_input = {spans.order_buffers[0],
                             chunk * sizeof(std::uint64_t)};
        sort.values_output = {spans.order_buffers[1],
                              chunk * sizeof(std::uint64_t)};
        sort.begin_bit = 0;
        sort.end_bit = morton_key_bits;
        std::uint32_t selected = 0;
        if (!executed(context, sort, spans.scan, &selected, work)) {
            cudaStreamSynchronize(stream);
            return CandidateStatus::DeviceError;
        }
        page.order = spans.order_buffers[selected ? 1 : 0];
    }
    if (!launch_count(first, chunk, skip, page, stream, work)) {
        cudaStreamSynchronize(stream);
        return CandidateStatus::DeviceError;
    }
    cugeo_geometry_cuda_primitive_request scan{};
    scan.struct_size = sizeof(scan);
    scan.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64;
    scan.count = chunk;
    scan.input = {spans.counts, chunk * sizeof(std::uint64_t)};
    scan.output = {spans.offsets, chunk * sizeof(std::uint64_t)};
    if (!executed(context, scan, spans.scan, nullptr, work)) {
        cudaStreamSynchronize(stream);
        return CandidateStatus::DeviceError;
    }
    if (!launch_scatter(first, chunk, skip, capacity, query_output, row_output,
                        page, stream, work))
        return CandidateStatus::DeviceError;
    Control host{};
    if (!read_control(spans, &host, stream, work))
        return CandidateStatus::DeviceError;
    if (host.error) return CandidateStatus::BadQuery;
    if (host.emitted > capacity || host.next_query < first ||
        host.next_query > first + chunk ||
        (host.next_query == first && host.skip <= skip) ||
        (host.next_query == first + chunk && host.skip))
        return CandidateStatus::DeviceError;
    // Grow the chunk while pages drain it; otherwise follow what one page
    // actually consumed so counting stays near the page's own queries.
    const auto consumed = host.next_query - first;
    const auto next_chunk =
        host.next_query == first + chunk
            ? std::min(spans.layout.chunk, chunk * 2)
            : std::min(spans.layout.chunk, consumed * 2 + 1);
    *continuation = {host.next_query, host.skip, next_chunk};
    *output_count = host.emitted;
    if (host.next_query == query_count) return CandidateStatus::Done;
    return host.emitted ? CandidateStatus::Success
                        : CandidateStatus::Progress;
}

// Host side of one plan of queries [first, first + count): `launch_count(
// first, count, spans, stream, work)` submits the strategy's kernels that
// write each query's whole candidate count to spans.counts[0, count), each
// through launch(work, ...), and returns false when the runtime rejected one.
// Then selects the queries with candidates, scans the starts and reads
// the total and the selected count with the control block (in its `emitted`
// and `skip`), the plan's one read. Returns Success, BadQuery (a query failed
// validation, or `count` exceeds the layout's plan) or DeviceError; adds its
// work to `*work`.
template <class LaunchCount>
CandidateStatus plan(const cugeo_geometry_cuda_primitive_context& context,
                     const Spans& spans, std::uint64_t first,
                     std::uint64_t count, std::uint64_t* total,
                     std::uint64_t* selected, LaunchCount launch_count,
                     CandidateWork* work) noexcept {
    auto stream = static_cast<cudaStream_t>(context.stream);
    const auto failed = [&] {
        cudaStreamSynchronize(stream);
        return CandidateStatus::DeviceError;
    };
    if (count >= spans.layout.chunk) return CandidateStatus::BadQuery;
    if (count && !launch_count(first, count, spans, stream, work))
        return failed();
    if (cudaMemsetAsync(spans.counts + count, 0, sizeof(std::uint64_t),
                        stream) != cudaSuccess)
        return failed();
    if (count) {
        cugeo_geometry_cuda_primitive_request select{};
        select.struct_size = sizeof(select);
        select.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64;
        select.count = count;
        select.input = {spans.counts, count * sizeof(std::uint64_t)};
        select.output = {spans.active, count * sizeof(std::uint64_t)};
        select.values_output = {spans.selected, sizeof(std::uint64_t)};
        if (!executed(context, select, spans.scan, nullptr, work))
            return failed();
    } else if (cudaMemsetAsync(spans.selected, 0, sizeof(std::uint64_t),
                               stream) != cudaSuccess) {
        return failed();
    }
    cugeo_geometry_cuda_primitive_request scan{};
    scan.struct_size = sizeof(scan);
    scan.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64;
    scan.count = count + 1;
    scan.input = {spans.counts, (count + 1) * sizeof(std::uint64_t)};
    scan.output = {spans.offsets, (count + 1) * sizeof(std::uint64_t)};
    if (!executed(context, scan, spans.scan, nullptr, work) ||
        cudaMemcpyAsync(&spans.control->emitted, spans.offsets + count,
                        sizeof(std::uint64_t), cudaMemcpyDeviceToDevice,
                        stream) != cudaSuccess ||
        cudaMemcpyAsync(&spans.control->skip, spans.selected,
                        sizeof(std::uint64_t), cudaMemcpyDeviceToDevice,
                        stream) != cudaSuccess)
        return failed();
    Control host{};
    if (!read_control(spans, &host, stream, work))
        return CandidateStatus::DeviceError;
    if (host.error) return CandidateStatus::BadQuery;
    *total = host.emitted;
    *selected = host.skip;
    return CandidateStatus::Success;
}

// The planned page's kernel view and its resume records: page `index` reads
// the record the previous page's straddling query wrote and writes the other.
inline Plan planned_page(const Spans& spans, const CandidateBatchPage& page,
                         void** resume_read, void** resume_write) noexcept {
    const bool odd = page.index & 1;
    *resume_read = odd ? spans.resume_write : spans.resume_read;
    *resume_write = odd ? spans.resume_read : spans.resume_write;
    return {spans.counts, spans.offsets, spans.active, spans.selected,
            page.base};
}

// Entries a planned page launches: at most one per page slot and per query
// with candidates.
inline std::uint64_t planned_entries(const CandidateBatchPage& page) noexcept {
    return std::min(page.rows, page.selected);
}

// Queries a planned page is expected to walk at the plan's mean candidates
// per query, plus the one it shares with its neighbour: the query count a
// strategy's walk-form policy reads.
inline std::uint64_t planned_queries(const CandidateBatchPage& page) noexcept {
    const auto mean = double(page.rows) * double(page.selected) /
                      double(page.total ? page.total : 1);
    return std::min(planned_entries(page), std::uint64_t(mean) + 1);
}

// Validates every query box once; returns Success, BadQuery or DeviceError.
// Planned paging leaves the result for the first plan's read. Adds its work
// to `*work`.
inline CandidateStatus validate(const Spans& spans,
                                CandidateBatchQueries queries,
                                cudaStream_t stream,
                                CandidateWork* work) noexcept {
    if (cudaMemsetAsync(spans.control, 0, sizeof(Control), stream) !=
        cudaSuccess)
        return CandidateStatus::DeviceError;
    if (queries.count) {
        const auto grid = static_cast<unsigned>(std::min<std::uint64_t>(
            65535, (queries.count + threads - 1) / threads));
        if (!launch(work, validate_queries, grid, stream, queries.boxes,
                    queries.count, spans.control)) {
            cudaStreamSynchronize(stream);
            return CandidateStatus::DeviceError;
        }
    }
    if (queries.paging == CandidateBatchPaging::Planned)
        return CandidateStatus::Success;
    Control host{};
    if (!read_control(spans, &host, stream, work))
        return CandidateStatus::DeviceError;
    return host.error ? CandidateStatus::BadQuery : CandidateStatus::Success;
}

}  // namespace cugeo_geometry_cuda::index::batch

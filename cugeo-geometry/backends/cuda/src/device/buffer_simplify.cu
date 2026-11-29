// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the simplification of every ring and line slot's sequence at once,
// round by round (contracts/region-union.md, "Buffer curves"), each round
// parallel over the live vertices of every unfinished sequence.
// A round tests every triple of vertices consecutive among the live ones at
// its start whose first vertex has live rank >= 1 (curve::deletable, which
// depends only on the triple), and in every maximal run of consecutive
// deletable triples deletes the middles of the run's first, third, fifth,
// ... triple. The live vertices are kept compacted per sequence; a sequence
// whose round deleted nothing is finished (another round would delete
// nothing again), and rounds repeat until every sequence is finished.
// Does not own: the triple test (geometry/buffer_curve.cuh) or which slots
// exist (buffer_rings.cu).
#include "buffer_internal.cuh"

#include <cub/device/device_scan.cuh>

#include <utility>

namespace cugeo_geometry_cuda::buffer::detail {
namespace {

// A slot's jobs (a ring one, a line one per side) and their elements (n
// each); scanned, a slot's first job and first element.
struct Tally {
    uint64_t jobs, elements;
};
struct AddTally {
    __device__ Tally operator()(const Tally& a, const Tally& b) const {
        return {a.jobs + b.jobs, a.elements + b.elements};
    }
};

__global__ void job_counts_kernel(const Slot* slots, uint64_t count, Tally* tally) {
    for (uint64_t s = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; s <= count;
         s += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t jobs =
            s == count ? 0 : (slots[s].kind == kRing ? 1 : (slots[s].kind == kLine ? 2 : 0));
        tally[s] = {jobs, jobs ? jobs * slots[s].n : 0};
    }
}

// Every job, and begin[j] its first element (begin[job_count] = elements).
__global__ void jobs_kernel(const Slot* slots, uint64_t count, const Tally* tally, Job* jobs,
                            uint64_t job_count, uint64_t* begin) {
    for (uint64_t s = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; s < count;
         s += uint64_t(gridDim.x) * blockDim.x) {
        if (s == 0) begin[job_count] = tally[count].elements;
        const Slot slot = slots[s];
        const uint64_t j = tally[s].jobs, e = tally[s].elements;
        if (slot.kind == kRing) {
            jobs[j] = {slot.in, slot.n, slot.out, s, slot.tolerance, 0, 0};
            begin[j] = e;
        } else if (slot.kind == kLine) {
            jobs[j] = {slot.in, slot.n, slot.out, s, slot.tolerance, 0, 0};
            jobs[j + 1] = {slot.in, slot.n, slot.out + slot.n, s, -slot.tolerance, 1, 0};
            begin[j] = e;
            begin[j + 1] = e + slot.n;
        }
    }
}

// Every job's elements: its input positions in order (job sizes >= 2).
__global__ void elements_kernel(const Job* jobs, uint64_t job_count, const uint64_t* begin,
                                uint64_t elements, uint64_t* at, uint8_t* active) {
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < elements;
         e += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t j = last_at_most(begin, job_count, e);
        at[e] = jobs[j].in + (e - begin[j]);
        if (e == begin[j]) active[j] = 1;
    }
}

// deleting[e]: the live triple starting at element e deletes its middle;
// run[e] = e + 1 where it does not (0 where it does), for the max-scan that
// finds each element's run start. Every job's first element does not.
__global__ void triples_kernel(const Job* jobs, uint64_t job_count, const uint64_t* begin,
                               uint64_t elements, const uint64_t* at, const uint8_t* active,
                               const Point* in, uint8_t* deleting, uint64_t* run) {
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < elements;
         e += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t j = last_at_most(begin, job_count, e);
        const uint64_t k = e - begin[j], live = begin[j + 1] - begin[j];
        bool deletes = false;
        if (active[j] && k >= 1 && k + 2 < live) {
            const double tolerance = jobs[j].tolerance;
            deletes = curve::deletable(in, at[e], at[e + 1], at[e + 2], fabs(tolerance),
                                       tolerance < 0 ? curve::kRight : curve::kLeft);
        }
        deleting[e] = deletes;
        run[e] = deletes ? 0 : e + 1;
    }
}

struct Max {
    __device__ uint64_t operator()(uint64_t a, uint64_t b) const { return a > b ? a : b; }
};

// keep[e] = 0 for the middles the scan deletes: element e - 1 deletes and
// is met by the scan (an even distance from its run's start).
__global__ void keep_kernel(uint64_t job_count, const uint64_t* begin, uint64_t elements,
                            const uint8_t* deleting, const uint64_t* run_start, uint64_t* keep,
                            uint8_t* changed) {
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e <= elements;
         e += uint64_t(gridDim.x) * blockDim.x) {
        if (e == elements) {
            keep[e] = 0;
            continue;
        }
        const uint64_t j = last_at_most(begin, job_count, e);
        const bool dropped =
            e > begin[j] && deleting[e - 1] && ((e - 1 - run_start[e - 1]) & 1) == 0;
        keep[e] = !dropped;
        if (dropped) changed[j] = 1;
    }
}

__global__ void compact_kernel(uint64_t elements, const uint64_t* keep, const uint64_t* at,
                               uint64_t* next_at) {
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < elements;
         e += uint64_t(gridDim.x) * blockDim.x)
        if (keep[e + 1] != keep[e]) next_at[keep[e]] = at[e];
}

// New job offsets (job_count + 1 entries, in place: each entry reads only
// itself); the jobs that changed stay active.
__global__ void rebase_kernel(uint64_t job_count, const uint64_t* keep, uint64_t* begin,
                              uint8_t* active, uint8_t* changed) {
    for (uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; j <= job_count;
         j += uint64_t(gridDim.x) * blockDim.x) {
        begin[j] = keep[begin[j]];
        if (j == job_count) continue;
        active[j] = changed[j];
        changed[j] = 0;
    }
}

// The output drops a live vertex equal to the previous live one.
__global__ void output_flags_kernel(uint64_t job_count, const uint64_t* begin, uint64_t elements,
                                    const uint64_t* at, const Point* in, uint64_t* keep) {
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e <= elements;
         e += uint64_t(gridDim.x) * blockDim.x) {
        if (e == elements) {
            keep[e] = 0;
            continue;
        }
        const uint64_t j = last_at_most(begin, job_count, e);
        keep[e] = e == begin[j] || !planar::same(in[at[e]], in[at[e - 1]]);
    }
}

__global__ void output_kernel(const Job* jobs, uint64_t job_count, const uint64_t* begin,
                              uint64_t elements, const uint64_t* at, const Point* in,
                              const uint64_t* rank, Point* out) {
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < elements;
         e += uint64_t(gridDim.x) * blockDim.x) {
        if (rank[e + 1] == rank[e]) continue;
        const uint64_t j = last_at_most(begin, job_count, e);
        out[jobs[j].out + rank[e] - rank[begin[j]]] = in[at[e]];
    }
}

__global__ void counts_kernel(const Job* jobs, uint64_t job_count, const uint64_t* begin,
                              const uint64_t* rank, Slot* slots) {
    for (uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; j < job_count;
         j += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t count = rank[begin[j + 1]] - rank[begin[j]];
        Slot& slot = slots[jobs[j].slot];
        if (jobs[j].which == 0) slot.first = count;
        else slot.second = count;
    }
}

int inclusive_max(uint64_t* values, uint64_t items, Workspace& workspace) {
    return segments::inclusive_scan(values, items, Max{}, workspace);
}

}  // namespace

int simplify_slots(Slot* slots, uint64_t slot_count, const Point* deduplicated, Point* simplified,
                   Workspace& workspace, uint64_t* passes) {
    *passes = 0;
    if (!slot_count) return 0;
    const cudaStream_t stream = workspace.stream;
    uint64_t& launches = workspace.launches;
    Scope scope(workspace);
    // The jobs and their elements counted in one scan and read together.
    auto* tally = scope.get<Tally>(slot_count + 1);
    job_counts_kernel<<<grid(slot_count + 1), kThreads, 0, stream>>>(slots, slot_count, tally);
    ++launches;
    int status = int(cudaGetLastError());
    if (status == 0)
        status = segments::exclusive_scan(tally, slot_count + 1, AddTally{}, Tally{0, 0},
                                          workspace);
    Tally total{0, 0};
    if (status == 0) workspace.download(&total, tally + slot_count, sizeof(Tally));
    const uint64_t job_count = total.jobs;
    uint64_t elements = total.elements;
    if (status != 0 || !job_count) return status;

    auto* jobs = scope.get<Job>(job_count);
    auto* begin = scope.get<uint64_t>(job_count + 1);
    jobs_kernel<<<grid(slot_count), kThreads, 0, stream>>>(slots, slot_count, tally, jobs,
                                                           job_count, begin);
    ++launches;
    if ((status = int(cudaGetLastError())) != 0) return status;

    auto* at = scope.get<uint64_t>(elements);
    auto* next_at = scope.get<uint64_t>(elements);
    auto* deleting = scope.get<uint8_t>(elements);
    auto* run = scope.get<uint64_t>(elements);
    auto* keep = scope.get<uint64_t>(elements + 1);
    auto* active = scope.get<uint8_t>(job_count);
    auto* changed = scope.get<uint8_t>(job_count);
    status = int(cudaMemsetAsync(changed, 0, job_count, stream));
    if (status != 0) return status;
    elements_kernel<<<grid(elements), kThreads, 0, stream>>>(jobs, job_count, begin, elements, at,
                                                             active);
    ++launches;
    if ((status = int(cudaGetLastError())) != 0) return status;
    for (;; ++*passes) {
        triples_kernel<<<grid(elements), kThreads, 0, stream>>>(
            jobs, job_count, begin, elements, at, active, deduplicated, deleting, run);
        ++launches;
        if ((status = int(cudaGetLastError())) != 0 ||
            (status = inclusive_max(run, elements, workspace)) != 0)
            return status;
        keep_kernel<<<grid(elements + 1), kThreads, 0, stream>>>(job_count, begin, elements,
                                                                 deleting, run, keep, changed);
        ++launches;
        uint64_t live = 0;
        if ((status = int(cudaGetLastError())) != 0 ||
            (status = exclusive_sum(keep, elements + 1, workspace, live)) != 0)
            return status;
        if (live == elements) break;
        compact_kernel<<<grid(elements), kThreads, 0, stream>>>(elements, keep, at, next_at);
        rebase_kernel<<<grid(job_count + 1), kThreads, 0, stream>>>(job_count, keep, begin,
                                                                    active, changed);
        launches += 2;
        if ((status = int(cudaGetLastError())) != 0) return status;
        std::swap(at, next_at);
        elements = live;
    }
    output_flags_kernel<<<grid(elements + 1), kThreads, 0, stream>>>(job_count, begin, elements,
                                                                     at, deduplicated, keep);
    ++launches;
    if ((status = int(cudaGetLastError())) != 0 ||
        (status = exclusive_sum(keep, elements + 1, workspace)) != 0)
        return status;
    output_kernel<<<grid(elements), kThreads, 0, stream>>>(jobs, job_count, begin, elements, at,
                                                           deduplicated, keep, simplified);
    counts_kernel<<<grid(job_count), kThreads, 0, stream>>>(jobs, job_count, begin, keep, slots);
    launches += 2;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::buffer::detail

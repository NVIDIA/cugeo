// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_knn_bound.h"
#include "point_region_knn_bound.cuh"
#include "point_region_knn_witness.cuh"

#include "../geometry/proximity_index.cuh"
#include "../geometry/tree_bounds.cuh"
#include "../primitives/cccl_policy.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cub/device/device_for.cuh>
#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/transform_iterator.h>
#include <cub/block/block_reduce.cuh>

#include <cuda/stream>
#include <cuda/std/functional>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <limits>

namespace {

using cugeo_geometry_cuda::geometry::Box;
using namespace cugeo_geometry_cuda::knn_bound;

constexpr int kThreads = 128;

// Finite certificates are the rows proved without an exact fallback.
struct FiniteCount {
    __device__ uint64_t operator()(double upper) const {
        return isfinite(upper) ? 1 : 0;
    }
};

// Eligible targets are the NONEMPTY rows, as for the exact nearest cursor.
struct EligibleCount {
    __device__ uint64_t operator()(uint8_t state) const {
        return state == CUGEO_GEOMETRY_CUDA_NONEMPTY ? 1 : 0;
    }
};

struct UnprovedRow {
    CertificatePage page;
    double value;
    uint64_t* query_rows;
    double* certificates;
    __device__ void operator()(uint64_t row) const {
        query_rows[row] = page.query(row);
        certificates[row] = value;
    }
};

__device__ __forceinline__ double bbox_lower(double x, double y,
                                              Box box) {
    const double dx = fmax(0.0, fmax(double(box.xmin) - x,
                                     x - double(box.xmax)));
    const double dy = fmax(0.0, fmax(double(box.ymin) - y,
                                     y - double(box.ymax)));
    return hypot(dx, dy);
}

// Ascending insertion network over a register array; every index is a
// compile-time constant, so the witnesses never leave registers.
template <int KMax>
__device__ __forceinline__ void sort_witnesses(uint64_t (&witness)[KMax]) {
#pragma unroll
    for (int i = 1; i < KMax; ++i) {
#pragma unroll
        for (int j = i; j > 0; --j) {
            const auto low = witness[j - 1] < witness[j] ? witness[j - 1]
                                                         : witness[j];
            const auto high = witness[j - 1] < witness[j] ? witness[j]
                                                          : witness[j - 1];
            witness[j - 1] = low;
            witness[j] = high;
        }
    }
}

template <int KMax>
__device__ __forceinline__ double certificate_from_sorted_bounds(
    const uint64_t (&witness)[KMax], uint64_t k) {
    double sum = 0.0;
    double sum_squares = 0.0;
    bool proved = true;
#pragma unroll
    for (int rank = 0; rank < KMax; ++rank) {
        if (uint64_t(rank) < k && proved) {
            const double bound = witness_value(witness[rank]);
            proved = bound >= 0.0 && isfinite(bound);
            if (proved) {
                sum = __dadd_ru(sum, bound);
                proved = isfinite(sum);
            }
            if (proved && rank) {
                // PostgreSQL float8_accum updates Sxx with
                // (value*N-Sx)^2/(N*(N-1)).  Its rounded temporary can be
                // slightly negative near equality, so bound its absolute
                // value by max(RU(value*N), RU(Sx)).  A finite directed-up
                // recurrence then proves the actual sequential RN transition
                // cannot report finite-input overflow.
                const double n = double(rank + 1);
                const double product = __dmul_ru(bound, n);
                const double magnitude = fmax(product, sum);
                const double square = __dmul_ru(magnitude, magnitude);
                const double denominator = double(rank * (rank + 1));
                const double contribution = __ddiv_ru(square, denominator);
                sum_squares = __dadd_ru(sum_squares, contribution);
                proved = isfinite(product) && isfinite(magnitude) &&
                         isfinite(square) && isfinite(contribution) &&
                         isfinite(sum_squares);
            }
        }
    }
    if (!proved) return INFINITY;
    const double upper = __ddiv_ru(sum, double(k));
    return upper >= 0.0 && isfinite(upper) ? upper : INFINITY;
}

// Witnesses at most 2^500 keep the PostgreSQL Sxx recurrence finite: with
// k <= 32, RU(value*N) and RU(Sx) stay <= 2^505, their RU squares <= 2^1010,
// and the at most 31 RU contributions sum below 2^1015 < DBL_MAX. The proof
// loop above can then only succeed, so the certificate is just RU(Sx)/k over
// the same sorted witnesses, bit for bit, without its FP64 divisions.
constexpr double kSxxFiniteWitness = 0x1p500;

template <int KMax>
__device__ __forceinline__ double average_certificate(
    const uint64_t (&witness)[KMax], uint64_t k, uint64_t largest_witness) {
    if (largest_witness > witness_bits(kSxxFiniteWitness))
        return certificate_from_sorted_bounds(witness, k);
    double sum = 0.0;
#pragma unroll
    for (int rank = 0; rank < KMax; ++rank)
        if (uint64_t(rank) < k)
            sum = __dadd_ru(sum, witness_value(witness[rank]));
    return __ddiv_ru(sum, double(k));
}

// The sorted witnesses bound the sorted exact outputs rank by rank, so the
// directed-up ascending sum dominates PostgreSQL's ascending RN float8 SUM
// (RN and RU additions are monotone), the first witness bounds the MIN and
// the k-th bounds the MAX. A nonfinite k-th witness means fewer than k
// witnesses, which leaves every kind unproved.
template <int KMax>
__device__ __forceinline__ double certificate(const uint64_t (&witness)[KMax],
                                              uint64_t k,
                                              uint64_t largest_witness,
                                              uint32_t aggregate) {
    if (aggregate == CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG)
        return average_certificate(witness, k, largest_witness);
    double sum = 0.0;
    double kth = INFINITY;
#pragma unroll
    for (int rank = 0; rank < KMax; ++rank) {
        if (uint64_t(rank) < k)
            sum = __dadd_ru(sum, witness_value(witness[rank]));
        if (uint64_t(rank) + 1 == k) kth = witness_value(witness[rank]);
    }
    if (!isfinite(kth)) return INFINITY;
    if (aggregate == CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN) return witness_value(witness[0]);
    if (aggregate == CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX) return kth;
    return isfinite(sum) ? sum : INFINITY;
}

// A seed candidate orders by (score bits, target): nonnegative scores and
// +INFINITY order like their bits, and the target breaks ties so the chosen
// cell seeds are deterministic.
struct SeedCandidate {
    uint64_t score;
    uint64_t target;
};

__device__ __forceinline__ bool seed_before(SeedCandidate left,
                                            SeedCandidate right) {
    return left.score < right.score ||
           (left.score == right.score && left.target < right.target);
}

struct SeedMinimum {
    __device__ __forceinline__ SeedCandidate
    operator()(SeedCandidate left, SeedCandidate right) const {
        return seed_before(right, left) ? right : left;
    }
};

constexpr int kSeedThreads = 256;

// The k targets nearest (by bbox lower distance) to each of the 256 grid-cell
// centres of `extent`, one block per cell. Each thread keeps its KMax best in
// registers while striding the targets; k block-wide minimum rounds then
// merge them, the winning thread popping its head each round. Beyond
// k = KMax a thread can run out of kept targets, so the seeds are then k
// distinct near targets rather than exactly the k nearest; every consumer
// accepts any k distinct targets. Every thread
// runs every round, so the block collectives are uniform. Cells with fewer
// than k scoreable targets keep +INFINITY-scored targets, and fewer than k
// targets leave UINT64_MAX (an out-of-range seed the certificate ignores).
template <int KMax>
__device__ __forceinline__ void cell_seeds(
    const Box* bounds, const uint8_t* states, uint64_t rows, Box extent,
    bool admitted, uint64_t k, uint64_t* seed_targets) {
    using BlockReduce = cub::BlockReduce<SeedCandidate, kSeedThreads>;
    __shared__ typename BlockReduce::TempStorage reduce_storage;
    __shared__ SeedCandidate winner;

    const uint64_t cell = blockIdx.x;
    const uint64_t ix = cell % CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_SIDE;
    const uint64_t iy = cell / CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_SIDE;
    const double width = double(extent.xmax) - double(extent.xmin);
    const double height = double(extent.ymax) - double(extent.ymin);
    const double cx = double(extent.xmin) +
        width * (double(ix) + 0.5) /
            double(CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_SIDE);
    const double cy = double(extent.ymin) +
        height * (double(iy) + 0.5) /
            double(CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_SIDE);

    SeedCandidate best[KMax];
#pragma unroll
    for (int rank = 0; rank < KMax; ++rank)
        best[rank] = {UINT64_MAX, UINT64_MAX};
    for (uint64_t target = threadIdx.x; target < rows;
         target += kSeedThreads) {
        double score = INFINITY;
        if (admitted && states[target] == CUGEO_GEOMETRY_CUDA_NONEMPTY &&
            finite_box(bounds[target]))
            score = bbox_lower(cx, cy, bounds[target]);
        const SeedCandidate candidate{
            witness_bits(isfinite(score) ? score : INFINITY), target};
        if (seed_before(candidate, best[KMax - 1])) {
            auto incoming = candidate;
#pragma unroll
            for (int rank = 0; rank < KMax; ++rank) {
                const auto retained = best[rank];
                const bool before = seed_before(incoming, retained);
                best[rank] = before ? incoming : retained;
                incoming = before ? retained : incoming;
            }
        }
    }

    for (uint64_t round = 0; round < k; ++round) {
        const auto chosen =
            BlockReduce(reduce_storage).Reduce(best[0], SeedMinimum{});
        if (threadIdx.x == 0) {
            winner = chosen;
            seed_targets[cell * k + round] = chosen.target;
        }
        __syncthreads();
        if (best[0].score == winner.score &&
            best[0].target == winner.target && winner.target != UINT64_MAX) {
#pragma unroll
            for (int rank = 0; rank + 1 < KMax; ++rank)
                best[rank] = best[rank + 1];
            best[KMax - 1] = {UINT64_MAX, UINT64_MAX};
        }
        __syncthreads();
    }
}

template <int KMax>
__global__ void __launch_bounds__(kSeedThreads) select_cell_seeds(
    cugeo_geometry_cuda_prepared_view view, const uint8_t* index_flags, uint64_t k,
    uint64_t* seed_targets) {
    cell_seeds<KMax>(static_cast<const Box*>(view.bounds),
                     view.regions.states, view.regions.rows, root_box(view),
                     admitted_index(view, index_flags), k, seed_targets);
}

template <int KMax>
__global__ void __launch_bounds__(kSeedThreads) select_cell_seeds_for_test(
    const Box* bounds, const uint8_t* states, uint64_t rows, Box extent,
    uint64_t k, uint64_t* seed_targets) {
    cell_seeds<KMax>(bounds, states, rows, extent, true, k, seed_targets);
}

// The KMax distinct targets with the smallest witness bound seen so far,
// ascending by the bound's bits (nonnegative or +INFINITY, so the bits order
// like the values). Distinct targets matter: the certificate compares the
// i-th smallest witness with the i-th nearest target.
template <int KMax>
struct WitnessCandidates {
    uint64_t score[KMax];
    uint64_t target[KMax];

    __device__ __forceinline__ WitnessCandidates() {
#pragma unroll
        for (int rank = 0; rank < KMax; ++rank) {
            score[rank] = witness_bits(INFINITY);
            target[rank] = UINT64_MAX;
        }
    }

    __device__ __forceinline__ bool held(uint64_t candidate) const {
        bool seen = false;
#pragma unroll
        for (int rank = 0; rank < KMax; ++rank)
            seen = seen || target[rank] == candidate;
        return seen;
    }

    __device__ __forceinline__ void offer(uint64_t candidate_score,
                                          uint64_t candidate) {
        if (!(candidate_score < score[KMax - 1])) return;
        score[KMax - 1] = candidate_score;
        target[KMax - 1] = candidate;
#pragma unroll
        for (int rank = KMax - 1; rank > 0; --rank) {
            if (score[rank] < score[rank - 1]) {
                const auto s = score[rank];
                score[rank] = score[rank - 1];
                score[rank - 1] = s;
                const auto t = target[rank];
                target[rank] = target[rank - 1];
                target[rank - 1] = t;
            }
        }
    }
};

// The float rank of one eligible target's witness; only the kept
// candidates pay for the FP64 witness (point_region_knn_witness.cuh).
__device__ __forceinline__ uint64_t target_rank(
    const cugeo_geometry_cuda_prepared_view& view, uint64_t target, double x, double y) {
    return __float_as_uint(witness_estimate(
        view, target, static_cast<const Box*>(view.bounds)[target], x, y));
}

// One thread owns one query. Witness candidates are the k seeds of the
// query's grid cell plus the targets of the BVH subtree (at most KMax
// leaves) reached by descending toward the nearer child from the root, so
// the witnesses stay local to the query wherever the targets are dense.
// The k distinct candidates with the smallest float witness estimates are
// kept; their directed-up FP64 witnesses are then sorted ascending in
// registers, which establishes the upper-bound occurrence order required by
// the PostgreSQL Float8 monotonicity proof.
// Ranks >= k hold +INFINITY and sort last, so they never reach the fold.
template <int KMax>
__global__ void __launch_bounds__(kThreads, 1) emit_certificates(
    cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_prepared_view view, CertificatePage page,
    uint64_t k, uint32_t aggregate, bool coordinate_compatible,
    const uint8_t* index_flags, const uint64_t* seed_targets,
    uint64_t* query_rows, double* upper_bounds) {
    const auto extent = root_box(view);
    const bool index_admitted = admitted_index(view, index_flags);
    const auto* bounds = static_cast<const Box*>(view.bounds);
    const auto* internal = static_cast<const Box*>(view.tree);
    const auto leaves = view.tree_leaves;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;

    for (uint64_t position = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         position < page.rows; position += stride) {
        const auto output = page.output(position);
        const auto query = page.query(output);
        bool query_admitted = coordinate_compatible && index_admitted &&
                              points.states[points.operand_rows.slot(query)] == CUGEO_GEOMETRY_CUDA_NONEMPTY;
        double x = 0.0;
        double y = 0.0;
        if (query_admitted) {
            x = points.coordinates[4 * points.operand_rows.slot(query)];
            y = points.coordinates[4 * points.operand_rows.slot(query) + 1];
        }
        // Coordinates inside the FP32 range keep every exact distance finite
        // (below 2^130) against targets the admitted index encloses; a root
        // within reach keeps every target eligible.
        query_admitted =
            query_admitted &&
            (cugeo_geometry_cuda::proximity_index::point_policies(x, y) &
             cugeo_geometry_cuda::proximity_index::finite_bounds) &&
            every_target_eligible(x, y, extent);
        WitnessCandidates<KMax> candidates;
        if (query_admitted) {
            const auto xf = float(x);
            const auto yf = float(y);
            const auto ix = grid_axis(x, double(extent.xmin),
                                      double(extent.xmax));
            const auto iy = grid_axis(y, double(extent.ymin),
                                      double(extent.ymax));
            const auto base =
                (iy * CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_SIDE + ix) * k;
            for (uint64_t rank = 0; rank < k; ++rank) {
                const auto target = seed_targets[base + rank];
                if (witness_target(view, bounds, target) &&
                    !candidates.held(target))
                    candidates.offer(target_rank(view, target, x, y),
                                     target);
            }
            uint64_t node = 1;
            uint64_t span = leaves;
            while (span > uint64_t(KMax)) {
                const auto left = 2 * node;
                const auto near_left = cugeo_geometry_cuda::geometry::approx_near_squared(
                    xf, yf,
                    cugeo_geometry_cuda::geometry::tree_box(internal, bounds, view.order,
                                              leaves, left));
                const auto near_right = cugeo_geometry_cuda::geometry::approx_near_squared(
                    xf, yf,
                    cugeo_geometry_cuda::geometry::tree_box(internal, bounds, view.order,
                                              leaves, left + 1));
                node = near_right < near_left ? left + 1 : left;
                span /= 2;
            }
            for (uint64_t leaf = node * span; leaf < (node + 1) * span;
                 ++leaf) {
                const auto target = view.order[leaf - leaves];
                if (witness_target(view, bounds, target) &&
                    !candidates.held(target))
                    candidates.offer(target_rank(view, target, x, y),
                                     target);
            }
        }
        uint64_t witness[KMax];
        uint64_t largest = 0;
#pragma unroll
        for (int rank = 0; rank < KMax; ++rank) {
            witness[rank] =
                query_admitted && uint64_t(rank) < k &&
                        candidates.target[rank] != UINT64_MAX
                    ? witness_bits(upper_witness<false>(
                          view, candidates.target[rank],
                          bounds[candidates.target[rank]], x, y, INFINITY))
                    : witness_bits(INFINITY);
            if (uint64_t(rank) < k && witness[rank] > largest)
                largest = witness[rank];
        }
        sort_witnesses(witness);
        const double upper = query_admitted
            ? certificate(witness, k, largest, aggregate)
            : INFINITY;
        query_rows[output] = query;
        upper_bounds[output] = upper;
    }
}

// Folds up to 32 witnesses with the production register sort. Unsorted mode
// folds the caller's order so the regression can show why sorting matters.
__global__ void fold_for_test(const double* input, uint64_t k,
                              uint32_t aggregate, bool sort,
                              double* output) {
    constexpr int kFoldMax = int(CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_SEEDED_MAX_K);
    uint64_t witness[kFoldMax];
    uint64_t largest = 0;
#pragma unroll
    for (int rank = 0; rank < kFoldMax; ++rank) {
        double value = uint64_t(rank) < k ? input[rank] : INFINITY;
        // Production witnesses are +0, positive or +INFINITY. Map NaN and
        // negative inputs to +INFINITY (the fold fails closed on them either
        // way) and -0 to +0 so the integer sort keeps value order.
        if (!(value >= 0.0)) value = INFINITY;
        if (value == 0.0) value = 0.0;  // canonical +0 bits
        witness[rank] = witness_bits(value);
        if (uint64_t(rank) < k && witness[rank] > largest)
            largest = witness[rank];
    }
    if (sort) sort_witnesses(witness);
    *output = certificate(witness, k, largest, aggregate);
}

// One thread per query; the cap keeps well over one resident wave on any
// current device while the grid-stride loop covers larger pages.
unsigned blocks_for_queries(uint64_t rows) {
    return static_cast<unsigned>(std::max<uint64_t>(
        1, std::min<uint64_t>(8192, (rows + kThreads - 1) / kThreads)));
}

bool kernel_uses_local_memory(const void* kernel, cudaError_t* status) {
    cudaFuncAttributes attributes{};
    *status = cudaFuncGetAttributes(&attributes, kernel);
    return *status != cudaSuccess || attributes.localSizeBytes != 0;
}

}  // namespace

// Only the request's instantiations must keep their witnesses in registers.
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_ready(uint64_t k, int emit) {
    const auto rank = k <= 8 ? 0 : k <= 16 ? 1 : 2;
    const void* kernels[] = {
        reinterpret_cast<const void*>(emit_certificates<8>),
        reinterpret_cast<const void*>(emit_certificates<16>),
        reinterpret_cast<const void*>(emit_certificates<32>),
        reinterpret_cast<const void*>(select_cell_seeds<8>),
        reinterpret_cast<const void*>(select_cell_seeds<16>),
        reinterpret_cast<const void*>(select_cell_seeds<32>)};
    const int slots[] = {rank + 3, rank};
    for (int index = 0; index < (emit ? 2 : 1); ++index) {
        cudaError_t status = cudaSuccess;
        if (kernel_uses_local_memory(kernels[slots[index]], &status))
            return int(status == cudaSuccess ? cudaErrorInvalidConfiguration
                                             : status);
    }
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_reduce_temp_bytes(
    uint64_t page_rows, void* stream, uint64_t* bytes) {
    if (!stream || !bytes || page_rows > cugeo_geometry_cuda::cccl::wide_count_limit)
        return int(cudaErrorInvalidValue);
    *bytes = 0;
    if (!page_rows) return 0;
    size_t required = 0;
    auto* bounds = reinterpret_cast<const double*>(uintptr_t{256});
    auto* count = reinterpret_cast<uint64_t*>(uintptr_t{512});
    const auto status = cub::DeviceReduce::Sum(
        nullptr, required,
        thrust::make_transform_iterator(bounds, FiniteCount{}), count,
        page_rows, static_cast<cudaStream_t>(stream));
    *bytes = required;
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_count_temp_bytes(
    uint64_t target_rows, void* stream, uint64_t* bytes) {
    if (!stream || !bytes || target_rows > cugeo_geometry_cuda::cccl::wide_count_limit)
        return int(cudaErrorInvalidValue);
    *bytes = 0;
    if (!target_rows) return 0;
    size_t required = 0;
    auto* states = reinterpret_cast<const uint8_t*>(uintptr_t{256});
    auto* count = reinterpret_cast<uint64_t*>(uintptr_t{512});
    const auto status = cub::DeviceReduce::Sum(
        nullptr, required,
        thrust::make_transform_iterator(states, EligibleCount{}), count,
        target_rows, static_cast<cudaStream_t>(stream));
    *bytes = required;
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_count_eligible(
    const uint8_t* target_states, uint64_t target_rows, uint64_t* count,
    void* temp_storage, uint64_t temp_storage_bytes, void* stream) {
    if (!stream || !count || (target_rows && (!target_states || !temp_storage)))
        return int(cudaErrorInvalidValue);
    auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (!target_rows)
        return int(cudaMemsetAsync(count, 0, sizeof(*count), cuda_stream));
    size_t available = temp_storage_bytes;
    return int(cub::DeviceReduce::Sum(
        temp_storage, available,
        thrust::make_transform_iterator(target_states, EligibleCount{}),
        count, target_rows, cuda_stream));
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_emit_unproved(
    const CertificatePage* page, uint32_t direction, uint64_t* query_rows,
    double* certificates, void* stream) {
    if (!stream || !page ||
        (page->rows && (!query_rows || !certificates)) ||
        (direction != CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER &&
         direction != CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER))
        return int(cudaErrorInvalidValue);
    if (!page->rows) return 0;
    const double value =
        direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER ? INFINITY : -INFINITY;
    return int(cub::DeviceFor::Bulk(
        page->rows, UnprovedRow{*page, value, query_rows, certificates},
        static_cast<cudaStream_t>(stream)));
}

// One launch selects every grid cell's seeds (one block per cell).
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_build(
    const cugeo_geometry_cuda_prepared_view* view, uint64_t k,
    const uint8_t* index_flags, uint64_t* seed_targets, void* stream) {
    if (!view || !stream || !k ||
        k > CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_SEED_DIRECTORY_MAX_K ||
        !seed_targets)
        return int(cudaErrorInvalidValue);
    auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto seed_count =
        CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_CELLS * k;
    auto status = cudaMemsetAsync(seed_targets, 0xff,
                                  seed_count * sizeof(*seed_targets),
                                  cuda_stream);
    if (status != cudaSuccess || !view->regions.rows) return int(status);
    const auto cells =
        unsigned(CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_CELLS);
    if (k <= 8)
        select_cell_seeds<8><<<cells, kSeedThreads, 0, cuda_stream>>>(
            *view, index_flags, k, seed_targets);
    else if (k <= 16)
        select_cell_seeds<16><<<cells, kSeedThreads, 0, cuda_stream>>>(
            *view, index_flags, k, seed_targets);
    else
        select_cell_seeds<32><<<cells, kSeedThreads, 0, cuda_stream>>>(
            *view, index_flags, k, seed_targets);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_seeds_for_test(
    const void* bounds, const uint8_t* states, uint64_t rows,
    const float* extent, uint64_t k, uint64_t* seed_targets,
    void* stream) {
    if (!stream || !k || k > CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_SEEDED_MAX_K ||
        !seed_targets || !extent || (rows && (!bounds || !states)))
        return int(cudaErrorInvalidValue);
    auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto seed_count =
        CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_CELLS * k;
    auto status = cudaMemsetAsync(seed_targets, 0xff,
                                  seed_count * sizeof(*seed_targets),
                                  cuda_stream);
    if (status != cudaSuccess || !rows) return int(status);
    const Box box{extent[0], extent[1], extent[2], extent[3]};
    const auto* boxes = static_cast<const Box*>(bounds);
    const auto cells =
        unsigned(CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_CELLS);
    if (k <= 8)
        select_cell_seeds_for_test<8><<<cells, kSeedThreads, 0,
                                        cuda_stream>>>(
            boxes, states, rows, box, k, seed_targets);
    else if (k <= 16)
        select_cell_seeds_for_test<16><<<cells, kSeedThreads, 0,
                                         cuda_stream>>>(
            boxes, states, rows, box, k, seed_targets);
    else
        select_cell_seeds_for_test<32><<<cells, kSeedThreads, 0,
                                         cuda_stream>>>(
            boxes, states, rows, box, k, seed_targets);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_emit(
    const cugeo_geometry_cuda_rt_points* points, const cugeo_geometry_cuda_prepared_view* view,
    const CertificatePage* page, uint64_t k, uint32_t aggregate,
    int coordinate_compatible, const uint8_t* index_flags,
    const uint64_t* seed_targets, uint64_t* query_rows,
    double* upper_bounds, void* stream) {
    if (!points || !view || !page || !stream || !k ||
        aggregate < CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG || aggregate > CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX ||
        k > CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_SEEDED_MAX_K || !seed_targets ||
        (page->rows && (!query_rows || !upper_bounds)))
        return int(cudaErrorInvalidValue);
    if (!page->rows) return 0;
    auto launch = [&](auto kernel) {
        kernel<<<blocks_for_queries(page->rows), kThreads, 0,
                 static_cast<cudaStream_t>(stream)>>>(
            *points, *view, *page, k, aggregate, coordinate_compatible != 0,
            index_flags, seed_targets, query_rows, upper_bounds);
    };
    if (k <= 8)
        launch(emit_certificates<8>);
    else if (k <= 16)
        launch(emit_certificates<16>);
    else
        launch(emit_certificates<32>);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_reduce_finite(
    const double* upper_bounds, uint64_t rows, uint64_t* finite_count,
    void* temp_storage, uint64_t temp_storage_bytes, void* stream) {
    if (!stream || !finite_count ||
        (rows && (!upper_bounds || !temp_storage)))
        return int(cudaErrorInvalidValue);
    auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (!rows)
        return int(cudaMemsetAsync(finite_count, 0,
                                   sizeof(*finite_count), cuda_stream));
    size_t available = temp_storage_bytes;
    return int(cub::DeviceReduce::Sum(
        temp_storage, available,
        thrust::make_transform_iterator(upper_bounds, FiniteCount{}),
        finite_count, rows, cuda_stream));
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_fold_for_test(
    const double* bounds, uint64_t k, uint32_t aggregate, int sort,
    double* output, void* stream) {
    if (!bounds || !output || !stream || !k ||
        k > CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_SEEDED_MAX_K ||
        aggregate < CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG || aggregate > CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX)
        return int(cudaErrorInvalidValue);
    fold_for_test<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        bounds, k, aggregate, sort != 0, output);
    return int(cudaGetLastError());
}

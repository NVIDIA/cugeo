// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_PRIVATE_PRIMITIVES_H
#define CUGEO_GEOMETRY_CUDA_PRIVATE_PRIMITIVES_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Private, C11-compatible provider bridge. No CUDA/CCCL types cross this ABI.
 * Span capacities are bytes, not item counts. All pointers denote device memory
 * owned by the supplied current context. Every live span and scratch slice must
 * be disjoint except an exact in-place scan; all owners must survive completion
 * on the supplied stream. Radix sort may overwrite both key buffers and, for
 * the pairs operation, both value buffers.
 * A NULL stream explicitly selects the legacy default stream of this context.
 */
#define CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI 1u
#define CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER UINT64_C(0x5343554441435050)
/* INVALID: a request, span or context this bridge refuses (a mismatched
 * device, context, stream or pointer owner included). CAPACITY: memory
 * exhaustion, a count past the bridge's limits or a span smaller than the
 * request needs. CUDA: a failed CUDA call,
 * a query of the current device, context, stream or pointer included.
 * PROVIDER: a context of another provider. */
enum cugeo_geometry_cuda_primitive_status {
    CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK=0, CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID=1,
    CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY=2, CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA=3,
    CUGEO_GEOMETRY_CUDA_PRIMITIVE_PROVIDER=4
};
enum cugeo_geometry_cuda_primitive_op {
    CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64=1,
    CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64=2,
    CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64=3,
    CUGEO_GEOMETRY_CUDA_PRIMITIVE_REDUCE_CHECKED_U64=4,
    CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64=5,
    CUGEO_GEOMETRY_CUDA_PRIMITIVE_SEQUENCE_U64=6
};
typedef struct cugeo_geometry_cuda_primitive_context {
    uint32_t struct_size, abi_version;
    uint64_t provider;
    int32_t device;
    uint32_t reserved;
    void *context, *stream;
} cugeo_geometry_cuda_primitive_context;
typedef struct cugeo_geometry_cuda_primitive_span { void* data; uint64_t bytes; } cugeo_geometry_cuda_primitive_span;
typedef struct cugeo_geometry_cuda_primitive_request {
    uint32_t struct_size, operation;
    uint64_t count;
    cugeo_geometry_cuda_primitive_span input, output, values_input, values_output;
    uint32_t begin_bit, end_bit;
    uint64_t first;
} cugeo_geometry_cuda_primitive_request;
typedef struct cugeo_geometry_cuda_primitive_requirements {
    uint64_t scratch_bytes, scratch_alignment, maximum_count;
} cugeo_geometry_cuda_primitive_requirements;
typedef struct cugeo_geometry_cuda_checked_sum { uint64_t value, overflow; } cugeo_geometry_cuda_checked_sum;

/* Radix: stable ascending unsigned keys; pairs additionally carry caller values.
 *        All supplied buffers are mutable; current_buffer is required and
 *        receives the host-known CUB selector (0=input, 1=output), without a
 *        device read/fence.
 * Scan: exclusive uint64 scan of caller-proven nonnegative values; count must
 *       stay under cugeo_geometry_cuda_primitive_query's returned maximum_count, a CUB
 *       tile-count-derived ceiling. Select/Radix/Reduce use the allocation
 *       ceiling instead (see bridge.cu).
 * Select: input uint64 counters -> output original indices, values_output holds
 *         one uint64 selected count (full 64-bit, never truncated); output
 *         capacity must cover count items. count shares the same
 *         memory-derived ceiling as Radix and Reduce (maximum_count).
 * Reduce: nonnegative counts -> cugeo_geometry_cuda_checked_sum, saturated at INT64_MAX with
 *         overflow=1 if any value or sum exceeds INT64_MAX (associative).
 * Sequence: output[i] = first + i (mod 2^64) for count uint64 items; reads no
 *           input and needs no scratch. first must be 0 for every other
 *           operation.
 * Query never accesses spans and accepts NULL pointers/capacities. Execute
 * rechecks requirements, device/context, aliases and capacities before launch.
 * Neither call allocates device memory, synchronizes, or uses a hidden stream.
 * Success is submission only; async errors surface at caller completion wait.
 * Pending errors: a call refused by the request and context checks (struct,
 * ABI, provider, operation, count, bits, device, context and stream owner,
 * which execute repeats first through query) leaves a pending CUDA error
 * pending. Past them, the bridge consumes it (cudaGetLastError) before each
 * CCCL call, whose host entry would otherwise consume it and fail. A
 * recoverable error is never blamed: its owner received it as its own failing
 * call's return value. A sticky one fails query and execute with
 * CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA and stays pending. Execute's selector, alias and span
 * refusals follow its sizing query, so the earlier error is consumed when
 * they refuse. A context broken by an error drained before the call passes
 * query, which runs no device work; execute reports it only when it reaches
 * CUDA work that observes the failure (a zero-count Sequence reaches none).
 * CCCL >=3.3,<4 supplies stable DeviceRadixSort DoubleBuffers, DeviceScan,
 * DeviceSelect over counting iterators and DeviceReduce over transformed
 * checked sums and DeviceFor::Bulk for Sequence. Logical extents are int64_t,
 * never padded tree capacities.
 * Scan is capped at INT_MAX*512 items; other operations at UINT64_MAX/64.
 * Scratch is 256-byte aligned; live data spans are 8-byte aligned. Execute
 * repeats the scratch query and rejects insufficient or overlapping storage.
 * Sequential operations may reuse the maximum queried scratch; concurrent
 * operations require disjoint slices. CUB debug synchronization is forbidden.
 */
int cugeo_geometry_cuda_primitive_query(const cugeo_geometry_cuda_primitive_context*,const cugeo_geometry_cuda_primitive_request*,cugeo_geometry_cuda_primitive_requirements*);
int cugeo_geometry_cuda_primitive_execute(const cugeo_geometry_cuda_primitive_context*,const cugeo_geometry_cuda_primitive_request*,cugeo_geometry_cuda_primitive_span scratch,uint32_t* current_buffer);
#ifdef __cplusplus
}
#endif
#endif

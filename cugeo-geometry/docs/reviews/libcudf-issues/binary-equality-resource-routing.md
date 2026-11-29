<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Binary equality resource and validity constraints

At libcudf commit `b181934555d271dc59cc783417c30a633dfcebbe`, the stable
`cudf::binary_operation` API accepts an explicit resource for its result,
but compiled fixed-width equality device views and Thrust scratch use the
current resource. The
[equality patch](../../../backends/cudf/patches/cudf-26.12-binary-equality-explicit-resources.patch)
routes those allocations explicitly while preserving the public header and
legacy overloads. Its
[validator](../../../backends/cudf/tools/validate_equality_resource_patch.py)
checks pinned preimages, seven-file scope, postimages, reverse application and
mutation rejection.

## Asynchronous validity helper

The same immutable patch adds `cudf::detail::bitmask_and_async`. Its local
pageable vectors of mask pointers and offsets feed `make_device_uvector_async`.
On CUDA 13 the resulting `cudaMemcpyBatchAsync` uses stream-ordered source
access: the helper destroys those vectors before the stream is guaranteed to
read them. Removing the synchronous counter read removes the wait that kept
the source metadata alive. Explicit allocation routing does not repair this
host-source lifetime.

cugeo-geometry-cudf must not consume this helper. The
[terminal result owner](../../../backends/cudf/src/native_result_state.hpp)
states the restriction on views used for Arrow publication.

## Null counts

cuDF 26.12 owning columns have no composable unknown-null-count state.
`column_view::has_nulls()` tests whether `null_count() > 0`; storing `-1`
therefore reports no nulls to downstream operators. Keep asynchronous validity
separate from owning columns until an exact count is available. The
[nullable-logic patch](../../../backends/cudf/patches/cudf-26.12-nullable-logic-explicit-resources.patch)
provides independently owned data and mask buffers on the supplied stream and
resource, with scalar broadcast and checked sliced-mask offsets. Both buffers
must survive stream completion; empty input allocates and enqueues nothing.

Arrow permits `-1` for an unknown null count. The backend may use such a view
only for its terminal Arrow bridge; it must not pass it to arbitrary cuDF
operators. The private `selected_table_view()` contract states that restriction.
The [patch inventory](../../../backends/cudf/patches/README.md) owns the
removal conditions; these contracts make no dependency qualification claim.

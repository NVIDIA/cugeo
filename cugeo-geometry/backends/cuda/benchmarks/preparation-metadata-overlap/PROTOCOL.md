<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

This isolated experiment changes scheduling inside an import microcall only.
It does not modify production, the frozen v2 prepared index, numerical kernels,
or either failed metadata/SIMD prerequisite archive.

Three arms use identical source bytes, stream, physical allocations and scratch:
raw uploads the original metadata; sequential recognizes losslessly after all
coordinate uploads; cooperative performs the same recognition slices between
each projection enqueue and the following coordinate upload. Sequential and
cooperative perform exactly the same total recognition and GPU work, with
matching per-slice timing/NVTX wrappers. Their
comparison attributes scheduling; raw remains the original import control.

The coordinate sequence remains nineteen 8MiB H2D chunks and one 616448-byte
final chunk, each followed by the unchanged bitwise XY projection kernel on the
legacy default stream used by frozen host preparation. The staging view
occupies the first 8MiB of the same 16MiB scratch
reservation. No recognition function touches staging or changes stream order.
All users drain before any buffer can retire. There are no helper threads,
pinning, added physical allocations, global caches or numerical changes.

All six metadata source/output spans are preflighted before reading any value.
Each recognition slice reads at most 1MiB, preserving the original full-span
unsigned XOR/OR checks and modular affine recurrence. Slices resume through field
boundaries; mismatches still require the complete original scan and raw fallback.
Keys and key validity remain unchanged ordinary H2D uploads and are never read
by recognition. The same total set of slices runs in sequential and cooperative.
Any unfinished recognition completes before metadata materialization/upload.

The four predeclared cases remain original_1m, heterogeneous_1m,
last_mismatch_1m and original_1k_prefix from the frozen metadata experiment.
They retain the 64KiB recognition threshold. The three full cases have exact
original 160MB coordinates and 27,000,024 metadata bytes; original keys/validity
add 9MB. The 1K control retains the same full coordinate sequence with leading
metadata/key spans and is a byte-layout control, not an admitted geometry claim.

Five fresh processes each run one first-after-readiness sample and 30 warm
samples per case and arm. Order is rotated/reversed by process and iteration.
The timer includes full coordinate H2D+projection, all recognition, metadata
fill/fallback and unchanged keys/validity upload, and final stream drain.
Common allocation/readiness, full output readback/comparison and cleanup are
separate reported costs. Physical reservations equal v2:184MiB retained plus
16MiB scratch under the unchanged2GiB total-residency cap; unused index capacity
remains reserved and is never read. Host payload remains within512MiB.

Primary prerequisite remains at least0.8ms complete-phase median saving for
cooperative versus raw on original_1m, with positive savings in every process.
Cooperative must also improve over sequential in every process. All fallback,
small and first-after-readiness outcomes remain visible. This microprobe cannot
satisfy the full preparation gate or authorize production promotion. No summed
pending-device intervals or earlier isolated savings are credited as results.

Contracts include exact descriptor parity against frozen recognition for slices
and unaligned/boundary/wrapped inputs, short/overflow/aliased span rejection,
partial final coordinate chunks, complete XY/metadata/key byte preservation,
inactive canaries and injected failures after queued copy/projection/recognition.
Normal and private CUDA sanitizer results have explicit scope. Measurements and
compilation wait for coordinated checkpoints.

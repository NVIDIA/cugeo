<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

This host-only feasibility experiment does not change production source or the
frozen failed metadata microproof. Extract the host types and recognize function
verbatim from the frozen encoder; compile the same recognition.cpp twice, with
SSE2/no AVX and with AVX2. The dispatcher/harness uses the baseline ISA and must
check CPU AVX2 support before calling the AVX2 object. Unsupported hardware is an
explicit unavailable experiment, never a passing differential execution.

The four cases remain original_1m, heterogeneous_1m, last_mismatch_1m and
original_1k_prefix, with the same original bytes, mutations and 64KiB recognition
threshold as the frozen metadata microproof. All descriptor outputs, accounting
and errors must match exactly. No key or undefined payload is inspected.
Full-span affine/constant recognition is unchanged, including unsigned wrap and
unaligned-safe loads. Source/destination extent preflight precedes every read.

Five fresh processes each run one first-after-readiness pair and 30 warm pairs
per case and cache policy. The paired variant order reverses by process,
iteration and order. Policy stream_prefix copies the original 160MB coordinate
array into a preallocated host buffer before each measured recognition. Policy
immediate_repeat runs an untimed identical recognition immediately before the
measured call. Both policies and their preparation costs are recorded. These are
explicit working-set treatments, not claims of guaranteed cache residency or
actual CUDA H2D behavior. Source/control/prefix allocations and cleanup are
separate common costs. Total host reserved payload stays within 512MiB.

The primary host prerequisite is original_1m under stream_prefix: AVX2 pooled
warm median complete recognition <=0.60ms, with positive median improvement in
each process. Complete recognition includes span/alias preflight and all six
field checks; per-field scan times are also reported. First-after-readiness
samples are separate from warm samples and are not called cold SDK calls.
The eventual >=0.8ms complete metadata-call saving remains unchanged; passing
this host-only feasibility check merely permits proposing that separate GPU
experiment. Preserve all results if either prerequisite fails.

Normal host contracts cover count0/1, threshold boundaries, unaligned sources,
affine wrap, heterogeneous and last-element mismatch, malformed source/output
spans, overflow, output alias and late-field rejection before reading pointer1.
No GPU, CUDA allocation, hardware compiler-flag change, or production promotion
is part of this experiment. Build and CPU timing windows are coordinated.

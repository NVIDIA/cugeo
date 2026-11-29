<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Structured observability and static guards

cugeo-raster keeps typed plans and receipts as the diagnostic source of truth.
Device-read executions additionally expose an opt-in `chronology_json()` view
(`execution.chronology()` in Python and
`cugeo_raster_device_read_execution_chronology_v1` in C). The view orders six
phases—plan, codec prepare, submit, decode, conversion/layout, and completion—
and embeds the authoritative receipt plus ordered request results. Formatting
and process-local operation-ID assignment are on demand and perform no CUDA
query, synchronization, transfer, allocation probe, or NVTX emission. The ID
is diagnostic correlation only and is not a reusable handle; executions that
never request chronology incur neither JSON formatting nor the global atomic
ID operation.

`tools/check-no-hidden-transfers.py` is the host-lane guard for recognizable
device-to-host-to-device round trips, host materialization in loops,
device-return materialization, ambiguous unqualified `asarray`, and broad
exception handlers that invoke a host fallback. It also pins native sentinels
for unknown nvTIFF foreign allocation, explicit-only device-read policy,
default-stream rejection, and chronology translation. A narrow inline
annotation must name a rule and a reason; whole-file exclusions and accepted
baseline debt are unsupported.

The guard is a regression rail, not proof of zero-copy execution. Runtime
receipts and approved-GPU profiler evidence remain authoritative for actual
movement and allocation. nvTIFF exposes no prospective scratch-size bound, so
public `foreign_device_bytes` and `foreign_pinned_bytes` are unknown for it,
and no automatic device-read selection chooses nvTIFF.

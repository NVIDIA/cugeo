<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Streaming groupby descriptor ownership

In libcudf 26.08.00 commit `ff5b362d7c06ae5837fd7a7337e2ae20895f324d`,
streaming groupby releases the factory owner of its cached mutable table device
view and substitutes a deleter that calls only `destroy()`. The factory's
original deleter also owns the descriptor's backing device buffer. Discarding
it leaks that allocation when the groupby is destroyed.
Stock libcudf 26.08.01 retains this ownership defect.

The [allocator probe](../../../backends/cudf/probes/allocator_routing.cpp)
uses two Int64 SUM batches, checks `{1:4, 2:2}`, synchronizes and destroys the
groupby, and requires both the explicit and current resources to retire to zero.
It owns and restores the current resource solely for diagnostic tracking;
embedded code must preserve an application's current resource.

The [patch inventory](../../../backends/cudf/patches/README.md)
identifies the ownership fix. A passing ownership probe
establishes neither complete allocation routing nor a query-wide memory cap.
The [pinned-host pool](pinned-host-pool-process-lifetime.md) has a separate
process lifetime.

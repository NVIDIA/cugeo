<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Lazy proximity-index selection

The C++ provider implements this optional strategy without transferring
historical qualification. The metadata byte carries the fixed 1/32 lattice
policy within +/-2^19 and the conservative general finite expanded-bbox policy
defined in proximity-index-proof.md. Policy bits are ANDed independently at
every leaf and parent, so an ineligible descendant only disables that policy for
its containing subtree.

Generic index preparation and all non-DWithin operations build no optional
metadata. The first prepared DWithin cursor may construct it only after descriptor,
owner, geometry/key version, selected-domain, strict NULL, negative radius and
CRS checks. NaN, radius at or above FLT_MAX, and domains with at most one selected
region do not trigger metadata construction. Existing cached metadata remains
safe for a later singleton slice. The operation-specific
M7 arithmetic and all accepted input families are unchanged.

Mandatory result and query workspace are allocated first. The resumable lane
reuses the numerical state's current-zone field and remains80bytes, preserving
the original mandatory-workspace VMM boundaries even when pruning is unavailable. Optional admission then
checks the sum of the physical VMM-rounded flags buffer and cursor/control buffer
(which also holds the CUB scratch of the one-pass construction below) against the remaining owned budget and free device memory. Insufficient
room retains exact traversal of the prepared region structure, without a
materialized Cartesian pair domain, and permits a later retry. If an
allocation-stage CAPACITY rejection occurs after flags allocation, all optional
local storage is released before fallback. Device failures, cancellation and
post-launch failures are errors; they are never converted into a successful
fallback result.

Construction computes every leaf's eligibility, in original BVH leaf order, as
one CUB segmented AND over the leaf row's immutable prepared coordinates (empty
segments for padding and NULL/EMPTY rows keep the preset value), then
propagates AND eligibility to the parents. A per-row scan in bounded work units
(`work_per_launch` vertices per row per launch) remains for leaf counts above
`INT_MAX`; it needed one launch and host read per chunk of the largest row,
2,699 of them for a 345,508-vertex county. Every submission has a
cancellation checkpoint. Local buffers remain unpublished and drain before error
cleanup. Only completed scans and parent propagation publish an overlay. If every
nonempty feature is ineligible for both policies, the completed negative result
is cached without retaining a flags buffer, avoiding repeated scans. Unproven points and nodes
continue through the original numerical helper and conservative fallback.

Public context serialization already covers cursor creation/iteration, index
information and index destruction. Cursors retain the index envelope until
release. The private overlay and its readiness flag use that serialization;
there is no new cross-context lock, worker thread or public resource layout.

A successfully constructed overlay remains owned and physically charged to its
index until index release. Later allocations therefore see the reduced remaining
context budget. This implementation provides no eviction cache and does not claim
admission equivalence for later allocations after acceleration has been retained.
Stats report the retained overlay, simultaneous construction/query scratch and
context-owned peaks. Independent contexts do not charge each other's ownership.

Future qualification must include first-call and warm complete boundaries, cap
fallback and partial-allocation cleanup, cancellation during construction and
iteration, capacity retry with a pending hit, early caller-handle release,
all-unproven and singleton controls, and independent PostGIS pair-bag oracles.

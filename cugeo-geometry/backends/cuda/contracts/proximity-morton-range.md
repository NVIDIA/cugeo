<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Prepared proximity Morton range

The proximity Morton overlay is an optional candidate enumerator on one
canonical prepared region index, enumerated by the DWithin pair cursor's
per-Point lanes. It
neither replaces the prepared BVH nor implements distance or topology. Every
surviving physical region row enters the sole `geometry::proximity::step`
evaluator. Over proximity flags and a spatial Point order, the dense
point-to-region reducer and the pair cursor do not enumerate it: they walk the
BVH once per Point group
([prepared Point-to-Region reductions](prepared-point-region-reduction.md)).
The cursor's per-Point lanes run when the order is omitted or declined, and
only a cursor that runs them builds the overlay.

## Completeness

For unsigned coordinates, bit interleaving is monotone in each component: the
most-significant differing bit of one source coordinate remains the
most-significant differing bit on that coordinate's disjoint Morton bit plane.
Consequently, for every point `(x, y)` in an integer rectangle,

`M(xmin, ymin) <= M(x, y) <= M(xmax, ymax)`.

The interval can contain many values outside the rectangle; the existing
outward-bbox rejection and exact evaluator remove them. It may not omit an
inside value. Prepared FP32 boxes are already outward bounds. The overlay
stores each box center in FP64 and retains four directed-up maxima:
`center-xmin`, `xmax-center`, `center-ymin`, and `ymax-center`. Per-point query
bounds use directed subtraction/addition followed by `nextafter` toward
infinity. Lower coordinates quantize downward and upper coordinates upward.
Zero-span axes clamp to zero. Nonfinite/unordered metadata never publishes.

The overlay is published only when every nonempty physical region has the
existing `finite_bounds` proof. Empty rows sort as invalid sentinels and are
never evaluated. A point outside that numeric policy uses the canonical BVH.

## Admission and fallback

Preparation starts only for a generic minimum region cardinality. It uses the
private CCCL stable 64-bit radix-pairs primitive with caller-owned input,
output, and scratch storage on the context stream. Capacity is checked before
the first overlay launch. Allocation-stage capacity decline publishes nothing
and leaves exact BVH traversal available. Cancellation and every device or
post-launch failure propagate after stream drain; they are not converted into
fallback.

At traversal time an allocation-free libcudacxx lower/upper bound finds one
conservative interval per size class. Within it, a key whose decoded cell
lies outside the class window's rectangle (a masked compare per bit plane)
is not loaded further: the lane jumps to the first key at or after the
window's BIGMIN (Tropf and Herzog), the least in-rectangle code above it,
found by an exponential probe and a binary search. Every skipped key is
outside the rectangle, so its row's center is outside the window and, by the
completeness argument above, the row has no match; the interval scan would
have evaluated it only to reject it. The window's corner keys are cached in
the 80-byte lane state while it enumerates. `tests/sdk/proximity_morton.cpp`
checks BIGMIN and the rectangle test against brute force. Empty intervals complete immediately. Intervals wider
than the generic admitted fraction/floor use the BVH, because a complete
single Morton interval can still be a poor candidate set. This choice is based
only on physical cardinality, never query identity or schema names.

## Ownership and telemetry

The immutable overlay is owned by the same `Index` as the BVH and proximity
flags. The first DWithin pair cursor that runs per-Point lanes over proximity
flags builds it, once those lanes are admitted; a cursor that walks Point
groups never builds it.
Construction is serialized by the owning context and publishes
only a complete header and selected CUB double buffer. Retained and temporary
physical page unions are deduplicated in provider accounting.

`CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_MORTON_RANGE` reports that the prepared
overlay is available to per-Point lanes; individual points may still choose
BVH. A cursor that walks Point groups reports
`CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS` whether or not the overlay is
retained. The historical
`edge_visits` and `edge_skips` counters retain their documented meaning and
remain zero for prepared DWithin. Candidate, refinement, match, NULL/empty,
duplicate/overlap, source-lineage, cursor resume, cancellation, and bounded-
output semantics remain those of the shared proximity traversal.

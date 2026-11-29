<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Indexes

`src/index/` holds the candidate indexes a prepared index serves beside its
BVH, their builds, cursors and batch passes, and the one choice of which of
them answers a query.

## Design rule

Every choice between the candidate strategies of a query, and of the point
`ST_DWithin` Morton ranges, is made by `selection.h`, as a declared rule
table: each row names the facts it reads, the strategy that runs, the
decline the cursor reports and the refusal class of that decline. A provider
gathers the inputs, supplies the steps a row may ask for (the right index's
facts, a footprint, a build) and runs what the entry point returns; it
chooses nothing of its own. A rule reads the request (operation, left rows),
the index (rows, family, the overlays it holds) and what preparation already
reduced; it reads no device identity, timing or per-device constant. A new
strategy, or a new reason to run one, is a new row with its test in
`tests/index/selection.cpp`, and its contract in `contracts/`.

A simple selection method stands unless a more complex one shows a
measurable and reliable improvement: measured on held-out data, registered
before the measurement, across devices, and beating the declared simple rule
on a fresh draw by a margin stated in advance.

## Strategy map

| Strategy | Code | Chosen | Contract |
| --- | --- | --- | --- |
| Binary BVH | prepared by `src/runtime/`, walked by `src/device/region_pair_cursor.cu` | every query no other row takes | `contracts/candidate-index-selection.md` |
| Packed STR overlay | `packed_str*` | the right index holds it, or `ST_DWithin` with `q·α ≥ n` and admitted | `contracts/candidate-index-selection.md` |
| Point quadtree overlay | `quadtree*` | forced by `CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE` only, over Points | `contracts/quadtree-candidate-index.md` |
| Point ST_DWithin Morton ranges | `src/geometry/proximity_morton.h` | the index holds them, or its proximity flags, a finite radius and at least `minimum_index_rows` rows, until a build's proof finds none | `contracts/proximity-morton-range.md` |

`candidate_index.h` is the seam every candidate strategy sits behind: view
identity, bounded cursor progress, capacity and terminal states,
cancellation checkpoints and telemetry.

## Not chosen here

These choices have other owners; each stays there for the reason given.

- **Walk forms, paging, page sizes, tree constants and the BVH's auxiliary
  layouts.** Owned by the strategy that runs the kernels: the batch walk
  form and chunk (`CandidateBatchSchedule`, `candidate_index.h`), a cursor's
  CTA window (`cursor_grid.cuh`), paging, workspace, refinement batch and
  the smaller-page retry (`src/providers/region_pair_cursor.cpp`), packed
  STR's fanout and the quadtree's depth and leaf capacity. They tune how one
  strategy runs, read the device's resident lanes and L2 to do so
  (`hardware`, `candidate_batch.cuh`), and never change which index answers
  or what it returns.
- **The BVH every prepared index carries, and the lazy proximity flags.**
  Owned by preparation (`src/runtime/query.cu`) and by the first
  `ST_DWithin` cursor over the index (`src/providers/cursor.cpp`, under its
  own admission, `contracts/proximity-index-selection.md`). They are
  auxiliary builds, not a choice between strategies.
- **KNN and nearest.** Exact nearest search, the KNN bound walk and the
  consumers that walk the BVH inside their own kernels (point/region
  queries, reductions, classification) use the BVH by construction, so
  there is no choice to make (`contracts/point-region-nearest.md`,
  `contracts/point-region-knn-bound.md`).
- **The SQL join path.** Owned by cugeo-geometry-cudf's join planning
  (`../cudf/src/stage_plan/stage_join.cpp`). It dispatches on operand
  families: each family pair has one path, and a decline falls back by
  capability, not by price. That is dispatch on meaning.
- **What moves a choice here.** A choice between paths by cost, such as a
  point-quadtree point-in-polygon path against classification, moves into
  `selection.h` when it lands, as a row with its test and contract.

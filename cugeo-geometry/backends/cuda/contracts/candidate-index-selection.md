<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Candidate-index selection contract

The prepared Region pair cursor (`cugeo_geometry_cuda_region_pair_cursor_create`) chooses,
once at creation, which candidate strategy of its right index produces its
candidate pairs: `BINARY_BVH`, the index's prepared tree; `PACKED_STR`; or,
when a test forces it and every right row is a Point, `QUADTREE`
(`contracts/quadtree-candidate-index.md`). Every strategy feeds the same
candidate screen and exact refinement and emits the same pairs, so the choice
changes only speed and the bytes the index retains. The cursor's telemetry
reports the strategy that ran and the decline reason (`api.h`,
`cugeo_geometry_cuda_candidate_strategy` and `cugeo_geometry_cuda_candidate_decline`).

No other consumer consults the selector. Point/region queries, reductions and
classification and proximity traverse the prepared BVH inside their own
kernels. Exact nearest search (`cugeo_geometry_cuda_point_region_nearest_cursor`,
`contracts/point-region-nearest.md`) chooses between its BVH searches and
filter-then-refine over its index's Morton leaf overlay by its own rule, and
reports the choice in the same telemetry values (`BINARY_BVH`,
`MORTON_LEAVES`). The KNN bound walk (`cugeo_geometry_cuda_point_region_knn_bound_cursor`,
`contracts/point-region-knn-bound.md`) runs the BVH by construction: its
resumable lanes and certificates are stated over the retained prepared BVH
and its proximity evidence.

## The rule

`src/index/selection.h` is the one entry point and states the full table,
each row with its decline and refusal class. In order:

| When | Runs |
| --- | --- |
| a test forces a strategy (Test controls) | that strategy |
| the right index holds a packed STR overlay | `PACKED_STR` |
| `ST_DWithin` and `q·α ≥ n`, and packed STR is admitted | `PACKED_STR`, built |
| otherwise | `BINARY_BVH` |

`q` is the cursor's left rows (`left_count`), NULL and EMPTY rows included,
`n` the right index's rows and `α = 4` (`packed_str_build_alpha`). The rule
reads no cost model, device property or timing: `q·α ≥ n` says that a call of
`q` probes repays a packed STR build over `n` rows, and an overlay the index
holds costs nothing more to use. A topology predicate's cold cursor runs the
BVH whatever `q`, and the quadtree runs only when forced. A row that needs
nothing beyond `q`, `n` and whether the index holds packed STR adds no kernel,
stream wait or device-to-host read to the cursor. That is why `q` counts NULL
and EMPTY left rows: counting only present ones would take a device reduction
and a device-to-host read before selection. A left domain of mostly NULL or
EMPTY rows can therefore build packed STR for few probes, which costs the
build's time and retained bytes and changes no result.

`α` is the rule's one fitted constant. It was fitted on the
`pooled-device` rows (`benchmarks/index-traversal/cost-model/rows.parquet`,
Measurement) of two devices, the RTX 6000 Ada (the deep and crossing grids)
and the GB10 (the crossing grid), timed with the BVH's widened node test.
A device's score is the summed time of the strategy the rule picks over its
cold `ST_DWithin` cells, relative to the summed time of the faster strategy
(chosen/best). `α = 4` minimizes the sum of the two devices'
scores: the Ada's is 1.0010 and the GB10's 1.0084. On the GB10 alone, `α`
of 2 and 3 score lower, at 1.0050. The grids' `n/q` are powers of two, so
every `α` from 4 to 7 makes the same picks on these rows. Warm cells, where
packed STR runs, are within 5% of the faster strategy on each device.
`tools/candidate_cost_rows.py check` reads `α` from `selection.h` and holds
the `pooled-device` rows to 5%; it passes at `α` and fails at `α/16` and at
`16α` on both devices. The gate also holds the crossing grid's
`pooled-device` cells of five devices `α` was not fitted on, the GB300 MIG
1g.31gb, the L40, the A30, the A16 and Thor, so its pass on them is out of
sample: their cold scores at `α = 4` are 1.0020 to 1.0164, the A30's
1.0146. The GB10's cells pool a later run of the same shapes beside the
fit's. The `none` rows of seven
devices, timed with no allocator and before the widened node test, are
reported and not gated.

## Guards

Before packed STR runs, unforced, selection reads the facts the right
index's preparation reduced: its present rows, their bounds and how many of
their prepared binary32 boxes reach the binary32 clamp. Preparation runs that
reduction as the pass whose bounds place the BVH's leaf keys, so the facts
add no launch to preparation. Selection copies them to the host once per
index, with one stream synchronization, and keeps them with the index until
release.

| Guard | Decline |
| --- | --- |
| no present right row | `EMPTY` |
| under `ST_DWithin`, a present right box at the clamp, or a radius that is NaN or at least `FLT_MAX` | `NONFINITE` |
| the right bounds have zero width or zero height | `DEGENERATE_EXTENT` |

The guards hold for a packed STR overlay the index holds too. A left box at
the clamp, and left rows without a valid key under `STRICT_ASCENDING`, do not
decline: packed STR serves them with the BVH's pairs.

## Admission

Admission reads the context's room `A` (`cap()`: the owned budget bounded by
free device memory) after the cursor's own storage exists, and only when the
rule would build packed STR. Packed STR is admitted when its retained bytes
are at most `A/2` and its build peak, workspace and batch at most `A`. The
footprints count only the buffers the build and the cursor allocate: the
overlay, the build's staging and scratch, the workspace of query boxes,
planned batch-cursor storage and one page of pairs, and the refinement batch
every strategy allocates after its count pass. Each is priced as the context
commits it: a dry run of the context's own placement, in the build's order,
from the context's live pages as they stand, so a buffer that takes a slot of
a shared page costs nothing new and one that opens a page costs the page. The
retained bytes are the overlay's charge as the index counts it. The batch is
priced at its share of the room the workspace leaves: an eighth of it, at most
the context's `output_rows` candidates and at least one, with the candidates,
their matches and flags, and the refinement's scratch. That is the batch
creation allocates when the left rows hold at least that many candidates and
no row holds more; the count, which comes after the choice, can only shrink
it, by fewer candidates, or widen it, to the widest left row. A batch cursor
requirement query or build size query whose sizes overflow, or whose count is
past a primitive's limits, gives no footprint, and packed STR is not admitted:
it declines with `CAPACITY`. Any other failure of those queries is not a
decline: a failed CUDA call, a primitive's size query or a query of the
current device or context included, or a device or context the primitive does
not accept, fails creation with `CUGEO_GEOMETRY_CUDA_DEVICE_ERROR` and keeps nothing. A
declined strategy runs the BVH, which needs nothing beyond the cursor's
storage and its own batch, so a decline never refuses a query that fits. When
the batch's allocation is refused with `CUGEO_GEOMETRY_CUDA_CAPACITY` after packed STR or
the quadtree counted, as a widened batch's can be, creation releases that
strategy's workspace, storage and any overlay it built, and reruns the
storage, count and batch with `BINARY_BVH`, reporting `CAPACITY`; no row has
been emitted yet. A refused BVH batch fails the cursor with `CUGEO_GEOMETRY_CUDA_CAPACITY`.

The workspace's first page is an eighth of the room beside its query boxes
and storage, at most the context's `output_rows` pairs. Admission plans it
from `A` less what the build leaves committed. A workspace that does not fit
when allocated halves its page, not below the smaller of that page and the
right side's rows, before it declines with `CAPACITY`.

## Fallback and declines

Every decline but `NONE` runs `BINARY_BVH`. Refusal classes are those of
`contracts/status-classes.toml`.

| Decline | When | Refusal class |
| --- | --- | --- |
| `NONE` | the rule's strategy runs, or the rule picks the BVH; and a forced quadtree over right rows that are not all Points, which runs the BVH | none; missing capability for the forced quadtree |
| `EMPTY` | the right index has no present row | missing capability |
| `NONFINITE` | the `ST_DWithin` guard above, or (with a forced overlay) a right box at the clamp under `ST_DWithin` | missing capability |
| `DEGENERATE_EXTENT` | the right bounds have zero width or height | missing capability |
| `CAPACITY` | packed STR is not admitted, or its build, workspace or refinement batch, or a forced strategy's, does not fit when allocated, or the batch cursor requirement query for its workspace has sizes that overflow or a count past a primitive's limits | resource limit |
| `CONSTRUCTION_FAILED` | the build refused, and the context then synchronizes without error: a kernel launch the build reports failed (its own launch error, which it consumes), a request, span or context a primitive refuses, a build plan it refuses, or a build error it detects. A failed CUDA call of the build or its size query (a copy, a memset, a synchronize, a primitive's or CUB call's status, or a query of the current device, context, stream or a pointer), an allocator failure status, any other device error and cancellation are not caught. The build absorbs one failed query, its cursor window's device query: a recoverable failure gives a window of one CTA and the build goes on | missing capability |

A failed allocation or build releases everything the call built; an overlay
an earlier cursor built stays with the index. Cancellation and device errors
propagate as `CUGEO_GEOMETRY_CUDA_CANCELLED` and `CUGEO_GEOMETRY_CUDA_DEVICE_ERROR` and never fall back.
A built overlay stays with its index, charged to its context and counted in
its retained bytes, until the index is released; later cursors reuse it at no
build cost.

## Test controls

Two environment variables, read at each cursor creation, exist for tests and
measurement only:

- `CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE=binary_bvh|packed_str|quadtree` forces that
  strategy past the rule, the guards and admission; it runs when it can
  execute (the quadtree only over Points, else the BVH with `NONE`; neither
  overlay under `ST_DWithin` with a clamped right box) and fits when
  allocated. Any other value fails creation with `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`.
- `CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE=packed_str|quadtree` fails that
  strategy's build after its allocations; `quadtree_launch` refuses the
  quadtree build's first kernel launch, which the build reports as its own
  launch failure.

## Measurement

`cugeo_geometry_cuda_candidate_cost_rows` (`benchmarks/index-traversal/`) times every
strategy the knob forces over a shape grid: its crossing grid places `q·α`
around `n` for F1 boxes and F2 Points at two index sizes. `tools/candidate_cost_rows.py
ingest` adds its rows to `rows.parquet`, and `check` scores the rule against
them, as `benchmarks/index-traversal/cost-model/README.md` describes. A change
to a strategy's build or traversal that may move the crossing reruns the
crossing grid on the devices it may move and checks the rule against the new
rows.

Each run times its cursors in a context under one allocator configuration
(`--allocators`), recorded in every row as `allocators`:

| `allocators` | The context installs |
| --- | --- |
| `none` | no allocator: the provider maps its own device memory and pins its own host staging |
| `pooled-device` | a device allocator on a private memory pool of its own, and no pinned allocator |

The `pooled-device` pool is created with the properties cugeo-geometry-cudf gives
its per-device pool: device memory, a maximum size of the device's total
memory and an unbounded release threshold. A cold cursor starts an
execution, so the pool's reserve is trimmed to its live allocations before
each cold row, outside the timed region, and the run fails when a second
trim there would release more; the warm cursor that follows reuses the
reserve the cold one built. When the context is released, the pool is
synchronized, trimmed to zero and destroyed, so no reserve passes from one
shape's context to the next. The pool is the instrument's own, a model of
cugeo-geometry-cudf's policy built from its code, not cugeo-geometry-cudf's allocator.
Its idle reserve is reported as available, never exceeds the pool's maximum
size, and is released by the driver when an allocation outside the pool
would otherwise be refused; within the context, the provider allocates
only from the pool, so the reserve serves its own allocations.
`index_cost_allocators_lifecycle`, `index_cost_allocators_pressure` and the
leak-checked memcheck of the `pooled-device` smoke test these properties.

`check` grades the rule on `pooled-device` rows and reports the others
without gating them, because the rule is graded on what the default
production host pays: cugeo-geometry-cudf with no host allocator installs a device
allocator on such a pool, no pinned allocator, and releases the pool's idle
reserve at the end of each execution. Without a device allocator, an allocation of
at least the context's granularity, such as packed STR's overlay workspace,
maps a fresh device range at each cursor create and unmaps it at release;
at large `n` that mapping can cost more than packed STR's own work, a cost a
pooled host does not pay.

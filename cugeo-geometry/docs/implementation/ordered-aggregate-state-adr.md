<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ADR: Bounded ORDERED aggregate group state

The state is `OrderedGroups` (`src/stage_plan/stage_ordered_groups.{hpp,cpp}`)
and its use in `AggregateState` (`src/stage_plan/stage_aggregate.cpp`). Paths
are under `backends/cudf/` unless they start with `docs/`.

## Context

A generic `AGGREGATE` with an ORDERED Float8 AVERAGE
([stage contract](../../backends/cudf/contracts/ordered-average.md#ordered-float8-average-cugeo_geometry_cudf_average_ordered_float8))
folds each group's values into PostgreSQL's `float8_accum` state
`{N, Sx, Sxx}` one value at a time, in the stage's input order, frame after
frame. The state is carried, never merged, so the result has PostgreSQL's
bits.

The accumulator this decision replaced, `AggregateState::accumulate_ordered`,
kept every group of the Aggregate in one device table, `running_`: the
grouping keys, the mergeable states of the other aggregates (COUNT, SUM, MIN,
MAX and NUMERIC key scales) and the carried `{N, Sx, Sxx}` columns. For each
frame it:

1. groups the frame's rows (`chunk`);
2. concatenates `running_` with the frame's groups and regroups all of them
   (`merged`), which copies and sorts every group held so far;
3. replaces the NULL carried columns of new groups with `{0, 0, 0}`;
4. labels each frame row with its group by joining the frame's keys with all
   groups (`equal_row_labels`);
5. folds the frame's values into the new table (`fold_ordered_float8`) and
   replaces `running_` with it.

Steps 2 to 4 read or copy all G groups held before the frame, so a frame of F
rows costs O(G + F) and a stream of n frames O(n G + rows). A smaller memory
budget gives smaller frames and more of them, and the cost grows with their
number while the input stays the same. A measurement with the timing probe
`tests/stage_ordered_aggregate_timing.cpp` shows it for both shapes of
input: a fixed set of groups recurring in every frame, and new groups in each
frame, as a KNN average keyed by the query row produces.

The input order, the PostgreSQL bits, the public ownership and lifetime, the
explicit stream and resource and the failure-atomic replacement stay as the
stage contract states them.

## Decision

### State ownership

`AggregateState` keeps each kind of state with the owner that already bounds
its cost:

- The mergeable states of every aggregate, keyed by the grouping keys, go to
  the `MergingSpool` `groups_`, as for an Aggregate without an ORDERED
  aggregate. Each frame adds its groups' partial states, and the spool merges
  them by its own amortized policy. `groups_` stays one device-resident range,
  partitioned and spilled by no spool set, as the side tables do.
- The exact Float64 and NUMERIC side tables stay in their spools.
- The carried `{N, Sx, Sxx}` columns move to an ordered group state that
  `AggregateState` owns: three FLOAT64 device buffers per ORDERED aggregate,
  indexed by a group id, and the key index that maps grouping keys to group
  ids. These buffers are the only state that cannot be merged, so only they
  stay outside the spools.

The ordered group state stays resident on the device, as the running table
does, and the Aggregate finishes as one range. Every allocation uses the
`Env`'s stream, and every allocation the stage makes itself uses its resource,
including each level's `cudf::distinct_hash_join` hash table, which lives as
long as the level.

### Group-key mapping

A group's id is assigned when its key first appears and does not change until
the state is finished. The ids are dense: the first frame's groups take
`[0, g₁)`, the next frame's new groups `[g₁, g₁ + g₂)`, and so on.

The key index is a list of immutable levels. Each level owns the grouping-key
columns of a contiguous id range, in id order, and a `cudf::distinct_hash_join`
built over them with `null_equality::EQUAL`. A probe of a level returns, for
each key, its row in the level (its id less the level's first id) or no
match. The keys are the columns the frame's group-by uses (`grouping_column`:
Float64 as total-order keys, NUMERIC as canonical text), so two keys share an
id exactly when the group-by puts them in one group, NULL keys included. A key
belongs to exactly one level.

A frame's new keys form a new level. A merge of two adjacent levels is due
while the newer holds at least half as many rows as the older; the newest due
pair merges first, replaced by one level over their concatenated keys, the
older first, with a new hash table. With every due merge run, level sizes more
than double from the newest level to the oldest, so G groups need at most
B(G) = ⌊log₂ G⌋ + 1 levels, and each key is copied into O(log G) levels in
all. Checking every adjacent pair, not only the newest, matters after a
skipped merge: a smaller new level can make the newest pair not due while the
pair the skip left stays due, and the level count would then pass 2 B(G).

A due merge that runs out of device memory is skipped while the frame leaves
at most 2 B(G) levels (G counting the frame's new groups). A frame that would
leave more runs every due merge as a required step of its preparation, so its
out-of-memory goes to `with_room` as any other preparation's does. The level
count therefore never exceeds 2 B(G), and a probe reads at most 2 B(G)
levels. A merge reads at most G keys, which is less than the G + g rows the
running table regroups per frame. Merges run only in a frame that adds a
level, which also runs those an earlier skipped merge left due: a frame whose
groups all recur adds no level and runs no merge, so it never repeats a merge
that ran out of memory, and its level count stays within the bound of the
last frame that added one.

### Append and update

For a frame of F rows with g groups, of which n are new:

1. `chunk` groups the frame: g key rows and their mergeable partial states.
2. Each level is probed with the g keys. A key with no match in any level is
   new; the n new keys are gathered into a new level with ids `[G, G + n)`.
3. Each frame row is labeled with its frame group by joining the frame's keys
   with the g group keys (`equal_row_labels`), which reads O(F + g) rows
   instead of O(F + G).
4. A g-row scratch state is gathered from the carried buffers at the frame
   groups' ids, with `{0, 0, 0}` for new ids, and `fold_ordered_float8` folds
   the frame's values into it, rows of a group in frame order. A group whose
   values in the frame are all NULL keeps its state.
5. The scratch rows are written back to the carried buffers at their ids, and
   the frame's mergeable states join `groups_`.

Steps 1 to 5 read and write O(F + g · L) rows, where L ≤ 2 B(G) is the number
of levels, plus the amortized level merges, buffer growth and `groups_`'
amortized spool merges, which regroup only the mergeable states. A frame whose
groups all recur adds no level, merges no level unless an earlier merge was
skipped, and copies no carried state of a group outside the frame.

### Failure-atomic allocation sequence

A frame folds whole or not at all, inside the existing
`SpoolSet::with_room` retry. Everything that allocates runs before anything
that changes the state:

1. `chunk` allocates the frame's groups.
2. `groups_` and the side tables stage the frame's rows. `KeyedSpool::stage`
   builds every piece the hold stores, the whole-table piece of a one-range
   spool and its view included, and reserves room in each target range's piece
   list for them. `KeyedSpool::hold` then only moves the pieces into reserved
   room and updates the range's counters after each piece is stored; it
   allocates no device or host memory. The non-ORDERED `commit` uses the same
   pair.
3. The ordered update is prepared: the level probes, the new level and its
   hash table, the merges due under the level policy, the frame-row labels,
   the gathered scratch state, the fold's sort buffers and overflow word, and
   room in the level list for the levels the commit installs. When G + n
   exceeds the carried buffers' capacity C, buffers of
   max(G + n, 2 C) rows are allocated, sized in 64-bit arithmetic and capped
   at the largest `cudf::size_type` row count, and the G existing rows copied
   into them; when those run out of device memory, buffers of G + n rows are
   tried before the frame fails. The old buffers stay the state. The first frame's buffers hold
   its g groups. G + n above the largest `cudf::size_type` row count raises
   `CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED`, the class of the stage's other row-count limits.
4. The fold runs on the scratch state and reads its overflow word. Finite
   values that overflow raise `CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE` with nothing
   committed.
5. Commit, with no device or host allocation. One kernel writes the g scratch
   rows into the carried buffers that will be the state (the larger ones when
   they grew) at their ids; it launches first, and a launch error is
   `CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE` with nothing else committed. Then, with no step
   that can fail, the spools hold their staged pieces, the larger buffers
   replace the old ones, and the new or merged levels replace the levels they
   cover.

An `rmm::out_of_memory`, or `CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED` from the spatial SDK, in
steps 1 to 4 leaves the state as it was, and `with_room` spills and retries the
frame; with nothing left to spill the frame folds in halves, in row order, as
`AggregateState::fold` does. A skipped level merge leaves the frame to commit
with those levels unmerged, under the level policy above.

### Finish

The finish takes `groups_` and the side tables as one range under
`with_room` and merges them as it does for any Aggregate. It probes the levels
with the merged keys, gathers the carried columns at the ids it finds and
places them where the finalized layout expects the ORDERED states. A merged key
with no id is `CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE`. A failed finish puts the spools' rows
back, and the ordered group state is read, not changed, until the finish
returns.

## Alternatives

- **One keyed table for every state, updated in place.** Every state column
  would be indexed by group id and the touched rows merged with the frame's
  groups. A MIN or MAX over Text is a strings column, which cannot be written
  in place, so each frame would rebuild it for all groups. The touched-row
  merge would also add a second implementation of the merge rules beside
  `MergingSpool`'s.
- **Sorted keys with `cudf::lower_bound`.** The probe is a few times slower
  than a hash probe on the timing probe's workload and takes more synchronizations.
  Inserting new keys needs a merge of sorted runs, and cugeo-geometry-cudf does not
  call `cudf::merge`
  ([host sources of device reads](../../backends/cudf/AGENTS.md#host-sources-of-device-reads)).
- **`cudf::key_remapping`.** Its ids are unspecified, so a level would need a
  second map from its ids to rows.
- **One hash table rebuilt over all keys.** Each frame with new keys would copy
  and rehash all G keys, O(G) per frame on the new-group input.
- **Immutable state chunks with the latest version of each group.** Each frame
  would append the touched groups' new states, and a compaction would drop
  older versions. It writes each update into new storage and needs a
  latest-version lookup across chunks; in-place writes of three FLOAT64
  columns need neither.

## Consequences

- The cost of a frame depends on its rows, its groups and the number of key
  levels (at most 2 B(G)), not on the groups held before it, apart from the
  amortized level merges, buffer growth and spool merges.
- The mergeable states of an ORDERED Aggregate stay device-resident in
  `groups_`, one range that is merged but not spilled, as the side tables do;
  neither can the carried buffers and key levels spill.
- Device memory holds each key twice, in `groups_` and in a level, plus each
  level's hash table and up to twice the carried buffers' rows. The running
  table and the per-frame copy of it are gone.
- Under an application device allocator the levels' hash tables are not
  counted toward the context's limit, as the semi and anti join tables are
  not.
- The input order, the transition, the PostgreSQL bits, the error timing and
  the failure-atomic commit do not change, and no public interface changes.

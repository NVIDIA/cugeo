<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Stage materialization

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## Materialized stages (every implementation)

A stage record's `flags` word holds `CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED` (bit 0) or
nothing; any other bit, or the flag on the RESULT stage, is
`CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT` ("stage flags", `program_validation.cpp`). The flag
is a delivery property of the stage's output relation: every consumer reads
that output whole. It is part of the program digest.

- **Roles.** A materialized stage that would page (a pair join, or a
  row-local stage over pages) or stream becomes a breaker
  (`stage_roles.cpp` classify_stages, `collected`). A pair join still drives
  its own page loop; the collection is final after the root's pass (resident
  root) or after the stream (stream-driven root), with the multi-pass page
  loop of [Resident side over the root's own
  pairs](equi-join.md#execution-and-resources) running a consumer driven from the same
  root once it is. A materialized stage that is already resident, or a
  breaker, is unchanged. A partitioned stage is never materialized (25, "a
  partitioned stage is never materialized").
- **Consumers.** Every consumer type benefits without code of its own: a
  SPATIAL_JOIN region side, an EQUI_JOIN build side, a KNN_JOIN target, a
  keyless Point x Point join's grid side, a CONSTANT_JOIN constant side, and
  any fused stage, read the collected frame as a resident input. A consumer
  that also reads the stream runs a later pass when the input is rewindable;
  a forward-only input cannot supply that pass.
- **Semantics.** The collected frame is the concatenation of the pages in
  page order (`stage_runtime_breakers.cpp`): every pair is kept with its
  multiplicity, NULL and EMPTY rows are kept as the pages hold them, and an
  empty collection is the output schema with no rows. Materialization changes
  no ordering contract: a pair join's output has none.
- **Which inputs Select materializes** (`select/materialize.rs`, re-planned
  to a fixed point in `select/analysis.rs`): the region side of a
  point×region SPATIAL_JOIN; a KNN_JOIN target; the zero-or-one side of a
  CONSTANT_JOIN; the right input of an EQUI_JOIN, or of a join of two
  decided region or two decided Point sides, when both inputs page. A
  Region/Region SPATIAL_JOIN with one computed operand collects that operand
  when its input pages. With two computed operands, either side can probe
  the other's resident index; when both inputs page, the right input is
  collected. SEMI and ANTI joins preserve the left occurrences. Collection
  uses the same allocation behavior below, without an orientation retry or
  fit guarantee. Under a join whose families the stage observes, a paged
  side unless its operand is a decided Point or the other operand a decided
  region (of two paged sides, the right one when the left may move, else the
  left one when the right may, else both). A materialized relation ends a
  stream's flow as a breaker does (`lineage.rs` streams_to_every_consumer).
  A paged input that a chained join can drive (a Point side, region rows
  probing a resident region index, an EQUI_JOIN probe side) is never
  materialized.
- **Memory.** The collected pages are device memory held like SORT's kept
  rows until the consumer's last pass: they are not spilled and have no
  retry of their own (the AGGREGATE and hull breakers keep their spill and
  retry paths). Each page is produced under the join's page capacity and
  capacity retry, as without the flag; finishing copies the pages once into
  one frame (a single page is kept without a copy), so the peak is about
  twice the collected bytes. The cost against paging is the whole relation
  resident at once instead of one page, and its consumers that could page
  read it whole. Nothing refuses on a size estimate: a collection that does
  not fit fails as the allocation it is, like SORT's.

## Conditional inputs

`stage_roles.cpp` identifies the row side of a CONSTANT_JOIN attached to
SCALARIZE, and the left side of a SEMI/ANTI join, as the body's guard. An
empty guard pulls no body. A relation proved exactly-one, including a keyless
aggregate and its row-local PROJECTs, supplies no empty-row guard. A FILTER
can remove that row and remains conditional. Other consumers retain
their demand. Static program and binding validation applies to every input.

`stage_runtime_plan.cpp` unions consumer demand. A resident-driven guard runs
through its root's passes with only the guard's dependencies pulled. A paged
guard stops at its first nonempty page; an empty guard exhausts its pages.
Demanded consumers replay the resident root through the same bounded page
loop, reusing its indexes and finalized breakers. Pair producers keep paging.
`streamed_input.cpp` replaces every execution input naming the streamed table
on advancement and rewind, and revalidates each Read's own fields and source
facts through the complete execute preflight. Descriptor ordinals and binding
slots may differ. Reads naming other tables stay resident, including other
Reads of the same source. Every grouped Read sees the same contiguous chunk
and rewind boundaries; chunk retirement and producer ownership are shared.

For a rewindable streamed input, `stage_runtime.cpp` completes each active
pass's dependencies before resolving guards and activating demanded bodies.
An early empty chunk is not a completed guard. Newly demanded consumers read
another pass; completed independent consumers keep their state without folding
again. `stage_runtime_joins.cpp` runs selected roots through their bounded page
loops and finishes unmatched rows before their consumers complete. KNN's
internal replay and `stage_partitioned_region.cpp`'s partition continuations
complete before a dependent guard reads their outputs. Aggregate finish parts
still flow through their sole consumers without whole-output materialization:
a FILTER, PROJECT or AGGREGATE over a generic AGGREGATE, and a resident TOP_K
over a generic AGGREGATE, directly or through FILTER and PROJECT stages that
are each the only reader of the stage below.

For independent Reads of a forward-only stream, a row side attached to an
EOF-dependent constant is collected before attachment. A shared streamed Read
keeps the cyclic-input refusal. Conditional inputs that both need EOF collect
the source READ under the memory contract above. Collection validates and owns its retained
columns; it does not evaluate dependent row expressions. Operator build sides
and explicitly materialized outputs retain their whole-input requirements.
There is no universal bounded-history or isolation guarantee.

`stage_runtime_plan.cpp` reuses demand storage. The runtime refreshes guarded
demand at binding and completion transitions; an unguarded input does not
rebuild demand per chunk. `stage_runtime.cpp` finalizes completed breakers on
demand and publishes the declared empty shape for an absent body.
`stage_runtime_joins.cpp` enforces guarded join execution. SCALARIZE retains
empty-to-NULL and cardinality errors when demanded. A FILTER above the
attachment does not move its predicate into the attachment's row guard.

A scalar attachment carries its actual SCALARIZE provider through identity
fields. Copying, gathering, sorting or concatenating that field preserves the
provider without evaluating it. A LEFT join's absent side carries absent
presence, which becomes SQL NULL without reading the provider. The first present
semantic field access synchronously computes the provider's concrete value;
later accesses reuse that value. The scalar evaluator carries row faults from
the visit in the consuming row domain until result demand is known. AND FALSE
and OR TRUE absorb either operand's row fault; CASE and COALESCE retain their
selective value domains. A required fault keeps its original status, including
division and scalar cardinality errors. Other visit failures terminate
execution. Result publication resolves every demanded field before allocating
or retrying a batch.

The nested visit keeps the suspended visit's operand frames, join cursors,
matches, root passes and partition frames. Visits share prepared indexes and
committed consumer prefixes. A nested pass skips each consumer's committed
chunks and completed phases, then restores the suspended input's validated
chunk and partition boundaries before returning its value. Conditional
providers over a forward-only stream retain the raw Read through the existing
collection owner; retained columns do not evaluate the provider. Reclaim does
not move borrowed mutable state; an aggregate finishing parts can reclaim its
untouched suffix. These are execution-private carriers and visits, with no
additional program operation or subplan identity.

## Order of preparation (every implementation)

A stage program prepares its derived inputs one at a time, on the one thread
that runs the execution, and enqueues the device work it launches itself on
the execution's one stream (`Env::stream`, `src/stage_plan/stage_values.hpp`).
A stage computes an input when it first reads it, in the order it reads its
inputs, and a resident stage keeps that output for every later read
(`StageRuntime::output`, `src/stage_plan/stage_runtime.cpp`).
`StageRuntime::finish` then completes each ready pulled breaker not yet finalized,
in stage order, before it reads the RESULT stage. Two derived branches that
meet only in a common consumer are therefore prepared one after the other,
never concurrently, and a branch nothing pulls is not prepared
([LIMIT 0](limit.md#semantics)).

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Source-only feasibility: sequential recognition plus joined allocation

The two mechanisms can compose on frozen projection v2, but not with identical
post-preparation physical lifetimes: a joined handle retains **200 MiB instead
of 184 MiB** until index release. No composition has been built or measured.
Neither failed prerequisite is changed, and their isolated timings are not
added as evidence of a combined win.

There is a useful distinction in the existing allocation evidence. Its failed
0.421643 ms saving measures a whole lifecycle, including final index release.
The preparation gate includes allocation and scratch retirement at return, but
reports index release separately. Computing allocation-plus-scratch-retirement
for each original warm sample before taking medians gives 1.745992 ms for two
handles and 1.094433 ms for one. Final release medians worsen from 0.310044 to
0.550699 ms. This supports testing the actual preparation boundary; it does not
establish how the saving changes when real import, validation and CUB kernels
intervene, nor permit adding it to the sequential metadata import difference.

The sequential import control is already measured on the same frozen bytes:
raw 10.339575 ms versus sequential 10.022867 ms, including coordinates,
recognition, materialization/raw fallback, keys and drain. It avoids the failed
cooperative scheduling mechanism. Its recognition, transfer and runtime costs
can still change when allocation geometry and subsequent validators change.

## Ownership and accounting

Compute all existing retained and scratch layout sizes with the same checked
arithmetic and allocation granularity before selecting an implementation. For
the 1M fixture, the first 184 MiB of a 200 MiB reservation covers the existing
retained layout; a separately bounded non-owning view covers the final 16 MiB.
The original 8 MiB projection staging view is within that latter range. Typed
retained allocations must be bounded by 184 MiB rather than accidentally using
the owner's full capacity. Scratch typed allocations must likewise be bounded
by their own 16 MiB view.

Only the session owns the physical handle and address reservation. The scratch
view has no map, handle, allocation, free or ownership responsibility. Charge
the complete 200 MiB once for the entire index lifetime. Preparation's physical
retained statistic must be 200 MiB, with no additional physically owned scratch
charge; report the 16 MiB workspace and 8 MiB staging views separately in private
diagnostics. Query admission and subsequent retained statistics must use the
actual 200 MiB. No partial unmap or physical-handle release is permitted. A
single-handle destructor must roll back reserve/create/map/access failures and
release the whole handle only after the existing stream drain.

At fixed 2 GiB the target still commits the same 200 MiB during preparation,
but now keeps all of it afterward. Selection requires both exact admission of
that rounded allocation and `rounded_XY_retained + rounded_scratch <=
rounded_original_four_slot_retained`. The target satisfies 200 <= 260 MiB. Small
shapes that fail that inequality retain v2's two-handle route. This preserves
the old four-slot baseline's retained headroom without changing the cap.

It does **not** preserve every future tight-cap query admitted with v2's 184 MiB
index. Future query scratch needs are not known at preparation, so checking only
the preparation cap cannot prove that equivalence. The comparison must report
the 16 MiB retained tradeoff and tighter-cap behavior explicitly. If retaining
v2's exact post-preparation headroom is a requirement, this single-handle
composition is ineligible; it cannot be fixed by hiding the tail's accounting.

## Data ordering and interference

- Keep original identity/pointer/extent/arithmetic and memory admission checks
  in their existing order. Span checks before CPU recognition do not replace
  original GPU semantic validation or reinterpret keys/undefined payloads.
- Preserve all 160 MB four-slot coordinate copies, the exact 20 chunks, final
  19,264 vertices, integer XY projection, default stream and launch dimensions.
  Public geometry, original dimensions/metadata, private stride and row identities
  remain unchanged. Device-input preparation retains its existing path.
- Preallocate the same retained metadata slices, then run complete sequential
  recognition after the coordinate enqueue loop. Materialize only exactly
  recognized fields, upload raw fallback fields, and upload keys/validity
  unchanged. The 26 slices and 240-byte materialization arguments remain bounded;
  no thread, pinning, extra allocation or cooperative slice schedule is added.
- Queue materialization, keys, validators and CUB on the same stream. A later
  scratch clear or CUB operation cannot execute before projection consumes its
  staging data. Scratch pointer suballocation itself does not access device
  bytes. Recognition reads only host metadata and materialization writes only
  retained metadata, disjoint from the scratch view.
- Reuse the outer preparation drain. The microprobe's final standalone drain
  marks its import timer; blindly calling that helper inside preparation would
  add a new synchronization checkpoint. An enqueue-only internal adaptation
  must preserve the original validation/download synchronization and ensure all
  exceptions drain before the single owner retires.
- Keep all GPU structural/finite validation, bounds, sorting/grouping work and
  successful bags unchanged. Changed physical mapping can affect permission,
  transfer and kernel behavior, and CPU recognition changes cache/host sequencing.
  Those are reasons to measure a complete call rather than sum microtimings.

## Conditional comparison design

One separately authorized complete-preparation comparison could meaningfully
test this composition. It would be a new full-call test of interacting mechanisms,
not a relabeling of either failed prerequisite. Before such measurement, an
isolated candidate would need exact XY/metadata/key and grouped-bag proofs;
same-stream projection-to-CUB reuse and partial chunks; normal/unaligned/0/1/
heterogeneous/late-mismatch paths; exact rounded cap selection/fallback; query
headroom behavior; null/empty/extreme geometry; and allocation/map/access,
enqueue, cancellation and cleanup rollback with one full owner release.

If those pass, freeze the candidate, source/driver/runtime/fixture closure and
protocol before running the original matched 100K/128 and 1M/1024 fixture extents,
the original input/key/geometry/reorder states, the same 2 GiB cap and work/tile
settings, five fresh processes and six warm samples per state (30 total). Run
the historical qualified sorting-network baseline and frozen v2 as contemporaneous
controls, retaining the original DB control if required by the existing runner.
Do not replace the historical baseline with v2 for the 0.75 ratio. Preserve all
existing cold/warm correctness, budget, regression and preparation speed gates,
and report complete prepare, retained-index execute, index release and total
lifecycle separately. Reuse controls expose the extra 16 MiB retained lifetime;
nonaffine metadata controls expose the known scan fallback cost.

The result may fail. The evidence currently establishes technical compatibility
subject to the stated retention contract and a meaningful measurement boundary,
not a predicted passing ratio or an authorized build/GPU run.

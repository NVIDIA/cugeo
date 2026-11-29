<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Private prepared bounds tree

The C++ provider stores one immutable bounds record per region and only the
internal nodes of its complete binary tree. The `tree_leaves` power-of-two extent
is at least one. The tree allocation has that many `Box` slots: slot zero is
unused, and internal nodes occupy `[1, tree_leaves)`. Logical leaf nodes in
`[tree_leaves, 2 * tree_leaves)` resolve through the immutable sorted `order`
array into the canonical per-region bounds. A padded `UINT64_MAX` row resolves
to the existing empty bounds without dereferencing a region.

Part envelopes are the min/max over each part's directed-rounded fp32 vertex
envelopes, and row envelopes the min/max over each present row's part
envelopes (`src/preparation/region_bounds.cuh`). Min/max over these envelopes
is exact and order independent, so a row's envelope equals the one over its
vertices; `preparation_bounds_grouping` compares it bitwise with a serial
per-row reduction, and `preparation_region_bounds_oracle` compares row and
part envelopes bitwise with a CUB segmented reduction over the vertices.

Leaves are ordered by the order-32 Hilbert index (`src/geometry/hilbert_code.h`)
of each envelope centre, quantized to 32 bits per axis inside the union of all
row envelopes (a CUB reduction over the row envelopes; no host read). Absent
envelopes keep key `UINT64_MAX` and sort last; rows with equal keys keep row
order. Every subtree holds a run of consecutive keys, and a Hilbert run is a
chain of edge-adjacent cells, so subtree boxes stay compact where a Morton run
jumps across quadrant boundaries. Every internal box is still the exact union
of its children, so which results a query returns (its rows, pairs and match
counts) and every documented order guarantee are independent of leaf order.
Outputs the public headers leave open may change with it:

- Within one left row, the region-pair cursor (`cugeo_geometry_cuda_region_pair_cursor` in
  `include/cugeo/geometry/cuda/api.h`) emits right rows in a sequence built from the
  right index's leaf order: each of up to 32 warp lanes walks one subtree in
  leaf order, and each round emits the lanes' finds in lane order. That
  sequence changes with the leaf order; the pairs and their left-row order do
  not.
- Prepared point/region classification
  (`cugeo_geometry_cuda_cuda_point_region_classification_result_view` in
  `include/cugeo/geometry/cuda/cuda_interop/leases.h`): the match bag, which regions
  match each Point and its `match_counts`, does not depend on leaf order.
  `first_regions` holds one TRUE region, the first the traversal meets, so for
  a Point with more than one match that representative may change with the
  leaf order. A Point's `multi_regions` are in no specified order, and that
  order may change too.
- Orders that `api.h` leaves unspecified (point/region and proximity pairs)
  and KNN-bound UPPER certificate values, which `api.h` fixes only as bounds.


`tree_box` is the shared private accessor for construction, private Intersects,
prepared point/region consumers and indexed proximity. Internal parent reduction
keeps the profile's merge order and bounds representation.
Zero and singleton region domains need no stored
root bound: their logical root is a leaf resolved by the same accessor.

Admission allocates and charges the smaller tree extent before submission. Bounds,
order and tree remain owned by the same prepared session until its final release;
no input buffer is borrowed for leaf storage. The device input and host input
paths use the same representation. Public descriptors, ABI exports and provider
contracts expose no tree layout. Cross-provider handles are noninterchangeable.

## Grouping and primitive workspace

The private C11 bridge in `src/primitives/bridge.h`,
`cugeo_geometry_cuda_primitive_query` and `cugeo_geometry_cuda_primitive_execute`, owns the CCCL operation,
span, stream and completion contract. Both radix key buffers and both row-ID
buffers are charged allocations. Retained arrays may serve as temporary
buffers before their final representation is written. The CUB two-call query
includes its intermediate arrays; sequential primitives reuse the maximum
scratch requirement. Tree padding never contributes to a logical extent.

Grouping sorts sign-transformed Int64 keys with original row IDs, then stably
sorts by the independent validity bit. NULL payloads are not read. NULL forms
one partition, distinct from every valid signed value, including both extrema.
Run equality compares payloads only for valid rows. The group code is
`exclusive_scan(heads)[i] + head(i) - 1`; scatter restores the original row map.
Run heads are reduced before an in-place scan replaces them. The checked sum
saturates at `INT64_MAX` and carries an overflow bit; this bounds preparation's
logical group count, not the sum of separately valid query groups.

`scatter_groups` recomputes heads from immutable original keys/validity and
sorted original row IDs in scratch. Predecessor reads never touch the retained
group-key output. A selector-dependent D2D copy keeps sorted row IDs disjoint
from the inverse-map destination. Capacity-sized retained keys/validity have a
separate logical group count. Query output selects nonzero dense counters on
device and gathers only those keys and counts.

Dictionary sampling in `src/preparation/group_domain.h`,
`cugeo_geometry_cuda_group_dictionary::sample`, examines at most 128 validated host rows and
proposes at most 16 nullable signed keys. `encode` checks every device row with
a CUB block reduction. Sampling or device rejection uses full signed-key
grouping with its admitted scratch. The C++ SDK supplies a call-scoped proposal
to `cugeo_geometry_cuda::preparation::prepare_device`; `encode_verified` additionally requires
every proposed member to occur. Malformed proposals and stale subsets or
supersets use full grouping. No dictionary or host-key pointer survives the
call. The public raw-device entry supplies no proposal.

`cugeo_geometry_cuda_radix_range::interval` selects the varying bit interval of complete
spatial keys, reduced during key generation. Equal keys retain stable original
row order without sorting. Full-sort workspace remains admitted, and CUB
rechecks the selected interval's requirements. Signed group-key sorting uses
the full signed-key domain.

## Prepared input ownership

`cugeo_geometry_cuda_geometry` and `cugeo_geometry_cuda_index` handles support reuse only within their
owning process and context. Children retain the context until their final release;
releasing the caller's context reference does not invalidate live children.

The [prepared-restoration benchmark](../benchmarks/prepared-restoration/README.md)
is an experiment. The public C API has no call to save or restore these handles.

`cugeo_geometry_cuda::preparation::project_host_xy` and `project_device_xy` copy exact XY bits
from four-slot public coordinates into private two-slot storage. Host input
uses bounded chunks in build scratch; device input projects directly into the
new owner on the caller's stream. Kernel traffic is not explicit memcpy
telemetry. Public geometry descriptors and source buffers remain unchanged.
`project_xy_bits` is defined in `src/preparation/xy_projection_kernel.cuh`,
which only `src/runtime/query.cu` includes; clients linking the SDK objects
include `src/preparation/xy_projection.cuh` alone.

`cugeo_geometry_cuda::preparation::metadata::Recognition` checks every host value before
materializing affine offsets or constant metadata on device. Device input
bypasses host recognition and copies explicit metadata. Original geometry and
prepared storage have independent ownership.

Disjoint `ArenaView` extents share one physical owner when compact payload plus
build scratch fits the four-slot retained budget. The whole owner, including
the build tail, stays charged until index release. Otherwise scratch has a
separate owner. All queued work uses the same stream and drains before owner
destruction on success, failure or cancellation. These layouts and thresholds
are private to the C++ provider.

The preparation tests compare grouping with independent host maps, exercise
stale hints and nullable signed extrema, compare spatial-key ordering with a
full sort, and check projection, metadata and ownership. The primitive tests
cover empty/irregular extents, stable ordering, scan boundaries, selection,
saturating reduction, scratch exhaustion, overlap and context mismatch.
`cugeo_geometry_cuda_primitives --profile` warms four operation families before capture,
then submits them with one explicit caller completion fence.
`cugeo_geometry_cuda_cpp_primitive_telemetry` reports CUB calls
and maximum admitted scratch separately from custom-kernel launch counts.
These tests and profiling boundaries do not establish release qualification.
`cugeo_geometry_cuda_primitives` exercises the private bridge directly; its CMake
targets register no sanitizer runs. Running it under a sanitizer does not
establish whole-query sanitizer coverage or change native budget admission.

## Edge ranges and the optional per-part Y directory

Every prepared session retains outward fp32 Y bounds for each 32-edge block of
the global coordinate array and for each 1,024-edge
superblock (the exact union of 32 blocks). Fixed traversal tests the superblock
first at superblock and ring starts, then the block; each skip is capped by the
current ring's remaining edges.

The optional Y directory is admitted per part. A part with `E` directed edges
receives `E / edges_per_bin` Y bins (at least 8, at most 2^20) over its exact Y
extent, with density tiers of 32 to 512 edges per bin. Preparation publishes the
finest tier whose exact build peak fits the session budget and whose retained
bytes use at most half of the remaining room; otherwise it reports a capacity
decline and fixed ranges remain. Parts below `minimum_indexed_part_edges`
(1,000,000) keep fixed ranges: on SF1 zones with persistent pair lanes and the
fused reducer, the directory traversal was slower than two-level fixed ranges
at every tested floor up to the largest part (~345K edges). Validation publishes
the largest part edge count, so inputs without a qualifying part decline
without directory work.

Soundness: bin selection is one shared function that is monotone in Y and uses
explicit `_rn` intrinsics, so the edge (preparation) and point (query)
evaluations are identical. An edge that the exact evaluator can use satisfies
`min(ay,by) <= py <= max(ay,by)`; its membership range
`[bin(down(min)), bin(up(max))]` therefore contains the single bin of any point
envelope whose ends share a bin. Envelopes straddling a bin boundary take fixed
ranges for that part, decided once per (point, part). The
`preparation_point_region_y_adversarial` proof checks memberships directly and
compares every (point, row) location with and without the directory on
bin-boundary vertices and horizontal edges, holes, multipart rows and boundary
points.

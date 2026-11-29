# Region pair predicates

## XY topology

The prepared Region cursor and `cugeo_geometry_cuda_evaluate_selected_region_pairs_device`
use these exact DE-9IM rules for valid, present, nonempty operands within their
admitted numeric domains. The selected-pair API admits only Intersects and
Contains; the cursor also admits Covers/CoveredBy, Touches and Within.
Z/M do not affect topology; SRID is carrier identity, without conversion.

- Intersects: any common point, boundary contact included.
- Covers/CoveredBy: no point of the right/left operand lies in the exterior
  of the left/right operand. A geometry covers itself and the lines and
  Points on its boundary.
- Touches: the operands intersect and their interiors do not. Two Points
  never touch. A Point touches an areal row on its boundary and an unclosed
  LineString at an endpoint; a closed LineString has no boundary. Two
  LineStrings touch when every common point is an endpoint of at least one
  unclosed line; a common collinear run never touches. A LineString touches
  an areal row when they meet and no part of the line lies in the row's
  interior. Two areal rows touch when they share only boundary points
  (edges or vertices).
- Contains/Within: Covers/CoveredBy, with intersecting interiors. An areal
  row contains exactly the areal rows it covers; it does not contain a
  LineString or Point lying only on its boundary. A LineString does not
  contain its own endpoints when unclosed. Nothing areal is covered by a
  LineString or Point; a Point covers and contains only an equal Point.

A zero-length LineString (every vertex equal) is the point it repeats under
every operation, Intersects included. This differs from the pinned reference,
which answers such invalid lines inconsistently: the line intersects a
Polygon or Point holding its point and an equal copy of itself, but not a
LineString through it. Near-degenerate input can also differ from the
reference's rounded point-in-polygon shortcut: these predicates are exact.
Invalid polygons use the point-set construction in [validity](validity.md).

## Selected occurrences

`cugeo_geometry_cuda_evaluate_selected_region_pairs_device` returns an owned nullable Boolean for
each occurrence `left_rows[i] operation right_rows[i]`.
Order, duplicates, self pairs and operand orientation are preserved. Both
immutable handles belong to the context. Contains requires Region layout;
Intersects also accepts Point storage. Callers normalize WKB with
`CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND` before this call. Executable row families are Point, LineString, Polygon and MultiPolygon
(1, 2, 3, 6), read independently for each occurrence.

The existing selection descriptor has zero flags and reserved fields. Its
two aligned device maps each contain exactly `count` uint64 entries, with
checked byte extent `8*count`; UINT64_MAX denotes a missing operand. Every
range of a supported layout is validated before result admission or row-body
work, including a missing counterpart. The earliest invalid occurrence wins, left first at a
tie. Missing or SQL NULL suppresses the other operand's body and yields NULL.
Two present rows validate family before SRID; differing SRIDs fail even for
typed EMPTY. Equal-SRID EMPTY yields valid FALSE. Only demanded nonempty
pairs enter the shared exact refinement engine. No deterministic selection
among body errors is promised.

Zero count reads no map or geometry row, permits null pointers with zero
extents, and still validates handles, descriptor, context and an explicit
nondefault same-context producer stream. Every supplied pointer is aligned.
The blocking call waits for its entry event on that stream, retires all work
using borrowed inputs on success and unwind, and restores the caller's CUDA
context. Maps stay on device, and the call copies nothing from host to
device. Scratch is batched, context-accounted storage. Host reads of
control state, which `stats.scalar_reads` counts, do not grow with the
number of refinement windows: one read validates the map ranges, then each
attempt reads once after planning and once after refinement. A capacity
retry is a new attempt.

Success publishes `CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS` of length exactly count. Every
failure leaves `*out` null: malformed descriptors/spans/ranges use
`CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`; foreign ownership uses `CUGEO_GEOMETRY_CUDA_WRONG_OWNER`; unsupported
operations/layouts/families/numerics use `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`; absent provider support
uses `CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION`; SRID mismatch uses
`CUGEO_GEOMETRY_CUDA_CRS_MISMATCH`; checked overflow or device/allocator exhaustion uses
`CUGEO_GEOMETRY_CUDA_CAPACITY`; host allocation failure uses `CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED`;
other driver failures use `CUGEO_GEOMETRY_CUDA_DEVICE_ERROR`.
NULL payload bytes are unspecified. Host copy and device leases use the
existing Boolean result interfaces. Parent handles/maps may release on return;
a lease remains readable after result/context release until its blocking
consumer-stream release. Final retirement returns accounting to baseline.

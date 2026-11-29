# Selected DE-9IM relations

`cugeo_geometry_cuda_evaluate_selected_relate_device` returns nine row-major ASCII cells
(`F`, `0`, `1`, `2`) for each selected occurrence, or nullable Boolean matches
against nine canonical allowed-cell sets. For example, equal nonempty Points
produce `0FFFFFFF2`; a Point strictly inside a polygon produces `0FFFFF212`.
Both outputs use the same cell evaluator.

## Admission and dimensions

Operands use completed Point or Region storage. Each demanded pair has at
least one Point family; the other is Point, Polygon or MultiPolygon. Region
storage preserves its actual row families; Intersects images are unsupported.
Every demanded row is XY with finite coordinates. MISSING, VALID and INVALID
assurance tags leave the result unchanged. Normalized row facts, rather than
whole-column masks, establish each demanded pair's families and dimensions.

Point equality compares the original binary64 X and Y, treating signed zeros
as equal. Point/polygon location uses exact orientation on original coordinates,
including shell and hole boundaries. Existing named predicates keep their
separate numerical contracts. No cell is derived from a Boolean predicate.

For a nonempty Point and polygonal pair, E(P) intersect I(A), B(A) and E(A)
have the reference dimensions 2, 1 and 2. This rule uses the pinned reference's
nominal areal dimension, including collapsed or invalid rings; it does not
establish valid topology from a family or XY tag. GEOS 3.14.1
[`RelateGeometry::getDimensionReal`](https://github.com/libgeos/geos/blob/3.14.1/src/operation/relateng/RelateGeometry.cpp#L150-L163)
assigns area to a nonempty polygonal row;
[`TopologyComputer::initExteriorDims`](https://github.com/libgeos/geos/blob/3.14.1/src/operation/relateng/TopologyComputer.cpp#L44-L105)
sets these Point/area and EMPTY interactions. Area vertex evaluation excludes
Point targets, and a Point has no edges, so no other areal strata modify them.
The Point has no boundary; its interior contributes dimension 0 to exactly
one of I(A), B(A) and E(A).

Location tests the shell by exact even-odd parity, preserving zero-length
edges. A shell Boundary returns Boundary; a shell Exterior skips its holes.
An interior shell tests holes in stored order: Boundary returns Boundary,
a containing hole makes the part Exterior. The first non-Exterior part wins.
This follows the pinned
[shell and part rule](https://github.com/libgeos/geos/blob/3.14.1/src/algorithm/locate/SimplePointInAreaLocator.cpp#L45-L104)
without using its engine or calling a host geometry library.
The reverse order transposes the cells. Equal Points have II=0 and EE=2;
distinct Points have IE=EI=0 and EE=2.

An EMPTY operand has empty interior and boundary. Against a nonempty Point,
only the exterior intersection with that Point has dimension 0. Against
nonempty polygonal geometry, its interior and boundary have dimensions 2 and
1. EE is always 2; two EMPTY operands produce `FFFFFFFF2`. These rules apply
to Point/Point, Point/polygonal and polygonal/Point family pairs, with either
operand EMPTY. Polygonal/polygonal pairs remain unsupported.

## Selection, errors and ownership

The existing `cugeo_geometry_cuda_cuda_region_pair_selection_desc` supplies two same-context
device maps, exactly count aligned uint64 IDs each; `UINT64_MAX` means missing.
An out-of-range entry takes priority over evaluation and result-allocation errors
across the whole batch, earliest occurrence and left first at a tie. Each pair
passes both range checks before either row body is read. Output has count rows
in map order, retaining repeats. Missing or
NULL suppresses both row bodies. Present rows validate families, XY and SRID
before EMPTY evaluation. Different SRIDs return `CUGEO_GEOMETRY_CUDA_CRS_MISMATCH`, including
EMPTY. Admission applies only to demanded rows. A zero-row call still validates
handles, descriptors, context, spans and producer stream.

`cugeo_geometry_cuda_relate_request.result_kind` is `CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS` or
`CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS`. Boolean mode takes nine four-bit sets, with bits
1, 2, 4, 8 admitting F, 0, 1, 2 respectively. Zero admits no cell. High bits
are `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`; matrix mode requires zero requirements. Text parsing
and dialect policy belong to the caller.

The call waits for the producer stream and completes borrowed work before
returning on success or failure. A nonempty batch returns range and evaluation
failures in one combined control read with one checked wait; a zero-row call
waits for the producer without reading control data. Output is failure atomic and clears *out.
Results own context-accounted device buffers. Host copies take capacity in
rows; relation values require 9*capacity bytes and validity capacity bytes.
`cugeo_geometry_cuda_result_borrow_device` exposes immutable packed cells, byte validity and
a packed Arrow validity bitmap. Its consumer-stream lease retains the result
and context after the originating handles release. Blocking lease release is
retryable on failure.

`cugeo_geometry_cuda_result_export_relate_arrow_device` waits on an explicit consumer stream
and returns Arrow FixedSizeBinary(9), format `w:9`, with packed validity.
It retains the result until array release; schema release is independent.
The blocking export needs no sync event. Failed exports leave released outputs.

Malformed spans, maps and descriptors return `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`; foreign
owners return `CUGEO_GEOMETRY_CUDA_WRONG_OWNER`. Unsupported families, axes or nonfinite coordinates
return `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`, a capability gap.
Real allocation exhaustion returns `CUGEO_GEOMETRY_CUDA_CAPACITY`; host allocation failure
returns `CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED`; CUDA failure returns `CUGEO_GEOMETRY_CUDA_DEVICE_ERROR`.
Missing provider implementation returns `CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION`.

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Geometry engine architecture

The polygon geometry engine shares noding, topology and assembly across overlay,
buffer, grouped-union and pair-area operations. Operations supply curves and a
depth rule; `region_union::run` produces geometry or per-row areas through an
`OutputSink`.
The [operation contracts](README.md#contracts) define supported inputs, results,
refusals and qualification limits. This architecture grants no capability
or qualification beyond those contracts.

## 1. Scope

The [SDK contributor guide](AGENTS.md) owns ABI, stream, lifetime, resource and
validation rules. This document owns the engine's include layers, intermediate
contracts, precision, ordering and extension rules. Paths beginning with `src/`
or `contracts/` are relative to this SDK; paths beginning with `backends/`,
`crates/`, `docs/` or `tools/` are relative to `cugeo-geometry/`.

## 2. Engine map

### 2.1 Map

The layer column is the assignment in `engine-layers.toml`, and the table lists
every engine file: `tools/engine_layers.py` fails on a row whose layer differs
from the table's, a file the table does not list, or a listed file the map
leaves out.

| Layer | File | Owns |
|---|---|---|
| O collect | `src/device/geometry_collect_groups.h`, `src/device/geometry_collect_groups.cu` | grouped collection membership checks, segmented family/presence reductions and lossless WKB assembly |
| P | `src/providers/geometry_collect_groups.cpp` | grouped collection validation, member normalization and owned WKB publication |
| O boundary | `src/device/geometry_boundary.h` | Boundary pass contract |
| O boundary | `src/device/geometry_boundary.cu` | Boundary row counts, headers and copied vertices |
| P | `src/providers/geometry_boundary.cpp` | Boundary allocation and publication |
| O make-line | `src/device/geometry_make_line.h`, `src/device/geometry_make_line.cu` | ordered Point-pair row validation, exact WKB sizing and LineString assembly |
| P | `src/providers/geometry_make_line.cpp` | MakeLine span/SRID validation, allocation and owned WKB publication |
| O constructors | `src/device/geometry_constructors.h` | coordinate constructor count/scan/write interface |
| O constructors | `src/device/geometry_constructors.cu` | exact nullable device Point/Envelope WKB production |
| P | `src/providers/geometry_constructors.cpp` | constructor validation, allocation, sequencing and shared WKB adoption |
| P | `src/api/geometry_geography.cpp` | geography construction validation, routing to the relabel copy and operand-gate publication |
| P | `src/providers/geometry_relabel.cpp` | stream-ordered relabel and Geography copies of validated storage, publishing its evidence without readback |
| O geography-cast | `src/io/wkb_geography.h`, `src/io/wkb_geography.cu` | WKB Geography XY folding of a validated record into a copy of equal extent |
| O geography-cast | `src/device/geography_cast.h`, `src/device/geography_cast.cu` | geographic XY range folding of active Point and packed Region vertices |
| L0 | `include/cugeo/geometry/cuda/device/ring_classification.cuh` | separately rounded binary64 closed-ring boundary and crossing parity through a coordinate accessor |
| L0 | `src/geometry/geography_normalize.cuh` | geographic XY range folding shared by storage layouts |
| L0 | `src/geometry/point_geography.cuh` | WGS84 Point sphere and spheroid inverse distance in meters |
| L0 | `src/geometry/point_axis_threshold.cuh` | exact integer comparison for spherical and ellipsoidal axis paths |
| L0 | `src/geometry/point_threshold_ellipsoid.cuh` | enclosed WGS84 analytic arcs, local metric and canonical inverse threshold refinement |
| L0 | `src/geometry/point_threshold_numeric.cuh` | enclosed double-double arithmetic, residual-certified elementary functions and spherical threshold factors |
| L0 | `src/geometry/spheroid_arc_precision.cuh` | enclosed angular minor-arc coordinates from exact binary64 fractions |
| L0 | `src/geometry/point_within.cuh` | certified mathematical Point threshold decisions and explicit refinement |
| L0 numerics | `src/geometry/double_double.cuh` | error-free transformations (TwoSum, TwoDiff, TwoProduct by FMA) with their exactness conditions, and double-double arithmetic |
| L0 numerics | `src/geometry/planar_numerics.cuh` | unfused binary64 operations, orientation of possibly non-finite points over the exact sign, segment intersection and crossings, ring orientation, ray crossings, point equality |
| L0 | `src/geometry/midpoint_predicates.cuh` | exact midpoint-ray signs |
| L0 | `src/geometry/region_region.cuh` | the exact orientation sign (for Region/Region `orient` a range-guarded filter, the expansion and an absolute-error filter outside its window, refusing where neither decides; for every other caller `orient_finite` an fma filter decided on exponents, then the integer tail, deciding every finite input), point location, region Intersects |
| L0 | `src/geometry/region_region_ordered.cuh` | region Intersects of a pair with an out-of-band coordinate on one warp, in the sequential classifier's unpruned order: its first hit or numeric refusal |
| L0 | `src/geometry/region_region_warp.cuh` | region Intersects of a pair whose coordinates are all in band on one warp or in slices over several, by pruned segment and edge-block traversal and ring probes batched over part boxes, with region_region::intersects' answer |
| L0 | `src/geometry/edge_block_size.h` | the edge block (32 edges) and superblock (1,024 edges) sizes of the region topologies' edge-block traversal |
| L0 | `src/geometry/profile_bounds.cuh` | binary32 boxes outward-rounded from binary64 coordinates, clamped to the binary32 range |
| L0 | `src/geometry/serialized_box.cuh` | a box side rounded outward to the binary32 box PostGIS's serialized geometry stores (directed binary64-to-binary32 conversion), clamped to the binary32 range, a NaN side kept NaN |
| L0 | `src/geometry/unbounded_orientation.cuh` | exact orientation over the whole binary64 range in 128-bit integers, and the filters' integer range guard |
| L0 | `src/geometry/rounded_trig.cuh` | correctly rounded sin, cos, atan2 |
| L0 | `src/geometry/spheroid_arc.cuh` | bounded global WGS84 minimum over spherical minor arcs ([contract](contracts/spheroid-arcs.md)) |
| L0 | `src/geometry/spheroid_axis_threshold.cuh` | Attained equatorial-axis witnesses, meridian meter bounds, nested-meridian gap bounds and exact reductions of WGS84 arc radius membership to the Point comparator |
| L0 | `src/geometry/spherical_arc.cuh` | certified minor-arc topology and ordered closest spherical locations ([contract](contracts/spherical-arcs.md)) |
| L0 | `src/geometry/spherical_arc_threshold.cuh` | enclosed mathematical spherical arc threshold comparisons |
| L0 | `src/geometry/spherical_ring.cuh` | directed spherical shell and hole containment over geometry column rings ([contract](contracts/spherical-rings.md)) |
| L0 | `src/geometry/ring_area.cuh` | a ring's area within the AREA tolerance (`contracts/geometry-functions.md`, "Area"), by a warp per ring or one thread, and the fold of ring areas into a row's, shared by the row measures, the engine's area output and the grouped Point hull area |
| L0 | `src/geometry/monotone_hull.cuh` | an exact planar convex hull from points sorted by X, then Y, as its lower and upper chains: the sort key of that order, Andrew's monotone chain of a range with repeats skipped, the merge of two consecutive ranges' chains (tangents found by binary search), the lowest vertex and the clockwise ring from it; every hull of the grouped Point hull and the CONVEX_HULL derivation |
| L0 | `src/geometry/region_row_measure.cuh` | a row's `ST_Area` (its rings, each ring's area by a warp, the row's fold of them by a thread) and XY bounds by a warp (the pair-area source areas and the per-row measures) |
| L0 | `src/geometry/sphere.cuh` | the unit-sphere central angle of two longitude/latitude Points, for the point-pair metric's SPHERE mode (`ST_DistanceSphere`) |
| L0 | `src/geometry/segment_length.cuh` | the binary64 length of one segment, for the point-pair metric (`ST_Length(ST_MakeLine(a, b))`) and the centroid's line weights; the LENGTH and PERIMETER measures compute their own (`contracts/geometry-functions.md`) |
| L0 column views | `src/geometry/geometry_column.h` | `GeometryColumn`, the operations' operand view |
| L0 | `src/geometry/region_view.cuh` | `RegionView`, the relate predicates' view: a `GeometryColumn` plus a coordinate stride |
| L0 | `src/geometry/grid_predicates.cuh` | snap-rounding grid arithmetic, exact on integers: a row's power-of-two unit, half-open pixels, closed segment against pixel, the pixel of a proper crossing (128-bit orientations, 192-bit numerators) |
| L1 primitives | `src/device/segments/workspace.h`, `src/device/segments/primitives.cuh`, `src/device/segments/primitives.cu` | the `Workspace` contract, grid sizing, offset search, two-phase CUB scans and selects over a workspace (selects with or without their count's download) |
| L1 | `src/device/segments/readback.h` | `Readback`: device words (counts, totals, failure words, masks) that passes write and one download reads |
| L1 | `src/device/segments/ring_facts.cuh`, `src/device/segments/ring_facts.cu` | `RingFacts` of a column's rings (box, peak and orientation, distinct points, 32-point chunk and chunk-group boxes) by warp reductions, the most stored points of a ring; repeated-point-free ring copies |
| L1 | `src/device/segments/chunk_list.cuh`, `src/device/segments/chunk_list.cu` | `ChunkList`: the items a pass lists as too long for one thread each, split into 32-point chunks for a warp each, each item's slot and first chunk from one atomic add |
| L1 | `src/device/segments/ring_clip.cuh`, `src/device/segments/ring_clip.cu` | the overlay's ring clip ([clip box](contracts/geometry-overlay.md#clip-box)): one pass over a ring's stored segments, each cut by the regions around the box it passes, decided exactly, with the corners passed net between an exit and the next entry; `clip_ring` one ring in one thread (rings of at most `kStreamPoints`, 64, stored points by default), `clip_count` and `clip_write` a batch of (ring, box) items a warp per piece of their segments, far chunk groups and chunks skipped by their boxes and the pieces' effects combined by an associative summary, the same bits as one thread; and the cut the certificate replays |
| L1 | `src/device/segments/str_order.cuh`, `src/device/segments/str_order.cu` | STR order of items in groups (slice count, then two stable device-wide radix sorts on group or slice and axis key; equal keys keep input order), shared by the scalar cascade and the grouped union |
| L1 | `src/device/segments/convex_hulls.h`, `src/device/segments/convex_hulls.cu` | the exact convex hull of each segment of sorted points, parallel within a segment: one thread chains each chunk of a warp's size, consecutive chains merge pairwise level by level, and a scatter writes each ring in PostGIS's order; shared by the grouped Point hull and the CONVEX_HULL derivation |
| C engine contracts | `src/device/region_union.h` | `Curves`, `Output`/`OutputSink` (a column, or `row_areas`: each row's `ST_Area` without the column), `Rule`, `ProbedEdges`, `EdgeObserver`, `Failure`, `RowStatus`, `OrderingPolicy`, `Options`, `Result`, `run` (uses the L1 `Workspace`) |
| C | `src/device/region_union_internal.cuh` | records and stage launchers shared by the passes, polyline view, index widths |
| C | `src/device/workspace_scope.h` | stage allocations and scoped Workspace delegation |
| L2 candidates | `src/device/region_union_index.cuh`, `src/device/region_union_index.cu` | per-row segment tree (Karras LBVH over outward-rounded float boxes relative to each row's origin), over a polyline set's segments or given segments |
| L2 | `src/device/region_union_pairs.cu` | candidate segment pairs of a row from its tree, in fixed-size chunks |
| L3 noding | `src/device/region_union_noder.cuh`, `src/device/region_union_noder.cu`, `src/device/region_union_tolerance.cuh` | curves to noded, certified edges; tree or block strategy; world-tolerance representatives and events; binary and decimal snapping with whole-run/source/frame retention |
| L3 | `src/device/region_union_noding.cu` | noding over candidate pairs or row-aligned 32-segment blocks by the noding rules of `contracts/region-union.md` |
| L3 | `src/device/region_union_certify.cu` | edges meeting another edge of their row away from a shared end |
| L3 | `src/device/region_union_snap.cuh`, `src/device/region_union_snap.cu` | the snap-rounding noder's records and sequence: each row's frame, curves rounded to its units, snapped curves (hot pixel centres in the order each segment meets them, in units), ring points taken back from units |
| L3 | `src/device/region_union_pixels.cu` | binary hot pixels and decimal exact row/grid keys; original-coordinate event preparation, duplicate/event/incidence activation and whole-run splits through existing segment indexes |
| L4 topology | `src/device/region_union_depth.cu` | depth of edges by exact rays (a warp per ray over blocks, or one to eight warps per ray through the tree) |
| L4 | `src/device/region_union_ray_bounds.cuh` | conservative ray-box pruning from midpoint enclosures |
| L4 | `src/device/region_union_propagate.cu` | depth propagation along certified edges from ray seeds |
| L4 | `src/device/region_union_stars.cuh`, `src/device/region_union_stars.cu` | shared node-star views, angular sorting and row-chunk boundaries |
| L4 | `src/device/region_union_operand_sides.cuh`, `src/device/region_union_operand_sides.cu` | paired operand roles, side consistency and disconnected locations |
| L5 assembly | `src/device/region_union_rings.cu` | edge ends around nodes, maximal and minimal rings, ring points from the chosen start edges |
| L5 | `src/device/region_union_polygons.cu` | maximal ring shells, holes placed by their maximal ring, ring order (the policy's sort keys), output rows |
| L5 | `src/device/region_union_areas.cu` | the area output and the paired operand areas: each ring measured by a warp per ring, then each row's rings folded in ring order by a thread per row, as `CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA` measures them (`ring_area.cuh`) |
| L5 | `src/device/region_union_holes.cu` | free hole placement: a per-row box tree of the shells (the L2 index over box diagonals), candidate (hole, shell) pairs in shell order by one radix sort and in chunks of whole holes of at most `Options::chunk_pairs` pairs (a hole with more is a chunk of its own), the placement rule's containment tests a warp per pair over the shell's useful 32-point chunks, its fold per hole; shells come from maximal rings, so they need no nesting of their own |
| L5 | `src/device/region_union_order.cu` | the ordering policies' ring decisions: each minimal ring's start edge and the ring order (edge order, or the reference overlay's by list ranking along the maximal rings and one radix sort) |
| D driver | `src/device/region_union.cu` | the Runner: stage sequencing on one stream, the noder choice, row statuses, batched reads of sizes and failure checks |
| D | `src/device/region_union_ranges.cu` | `run`: whole-row ranges under the index width, output appended in row order |
| D | `src/device/region_union_renode.cu` | `Options::renode`: a run dropping failing rows, then those rows alone under the snap-rounding noder, merged back by row |
| D | `src/device/region_union_paired.cuh`, `src/device/region_union_paired.cu` | original-pair precision, failed-row world-tolerance retries, strict areal self-overlay/recomposition and final decimal retry with original scale/row association |
| D | `src/device/region_union_rows.cuh`, `src/device/region_union_rows.cu` | row plumbing between runs: workspace output pieces, chosen rows' curves gathered, output rows of up to three columns paired as operands, a column's rows replaced by another's, rows gathered from one or several columns, per-row values scattered |
| O union | `src/device/grouped_region_union.h` | grouped polygon union passes |
| O union | `src/device/grouped_region_union.cu` | member checks, lone parts, ring weights and curve preparation, engine invocation, levels of STR-ordered chunks for groups over the fan-in, lone placement, EMPTY typing |
| O union | `src/device/grouped_region_union_cascade.cu` | scalar cascades: leaves in the shared stable STR order of `segments/str_order.cuh` (equal keys keep input order), merge-tree levels of every group run as one paired-engine run with one host read each, each level's roots gathered and the output assembled once in group order |
| O overlay | `src/device/region_overlay.h` | operation codes, the overlay's ordering policy, plans, refusals, operand facts, pass declarations, `intersection_areas` |
| O overlay | `src/device/region_overlay_rows.cu` | ring facts of referenced rows, row boxes, plans (and the area plan), clip boxes, `rule_of` |
| O overlay | `src/device/region_overlay_curves.cu` | each (row, ring) curve dropped, copied whole, clipped in one thread (short rings) or clipped in one L1 clip batch, weights, curve layout |
| O overlay | `src/device/region_overlay_clip.cuh` | clip box margin, segment and box tests, crossing certificate, ring dispositions |
| O overlay | `src/device/region_overlay_lower.cu` | `LowerParts`, the `EdgeObserver` collecting the reference overlay's result lines and points per row from each merged edge's label (a row observed again keeps its latest observation), ordered by row |
| O overlay | `src/device/region_overlay_wkb.cu` | the WKB output: the assembled rows and their lines and points, a warp per row |
| O overlay | `src/device/region_overlay_assemble.cu` | EMPTY, verbatim and engine rows into one region column |
| O overlay | `src/device/region_overlay_areas.cu` | `intersection_areas`: `ST_Area(ST_Intersection)` per row through the engine's area output, failing rows dropped, the lowest failing row before any row over the index width |
| O buffer | `src/geometry/buffer_curve.cuh` | per-item offset-curve units (joins, line ends, circles, copies as pieces counted in closed form, arc points by one sine and cosine), the simplifier's deletable middle, ring erosion, area orientation and the inversion test |
| O unary-union | `src/device/unary_union_routes.h`, `src/device/unary_union_routes.cu` | per-row areal unary union routes: suppressed, NULL, copied, unioned and unsupported rows as the cascade's member states and the gather's row and source maps |
| O buffer | `src/device/geometry_buffer.h`, `src/device/geometry_buffer.cu` | buffer interface (its `Operand` reads a `GeometryColumn`) and its pass sequencing |
| O buffer | `src/device/buffer_internal.cuh`, `src/device/buffer_points.cu`, `src/device/buffer_rings.cu`, `src/device/buffer_simplify.cu`, `src/device/buffer_rows.cu` | shared records, point and ring curves (ring boxes, peaks and twice-area terms from a fold of each ring's stored vertices, by fixed-width tiles for a column of many short rings or of a few long ones, else a block per ring or per fixed-width segment of a long ring, joined per ring, the area orientation from the fold's sum where `fold_orientation`'s error bound proves its sign and from the orientation kernel's own compensated recount of the fan terms elsewhere, a thread per ring choosing its curves, a thread per item planning its piece and a thread per candidate writing it, inverted ring curves dropped), input simplification, row plans and gathered selections |
| O makevalid | `src/device/make_valid.h` | default-linework MakeValid interface: request, refusal classes, outcome, WKB output spans and the run |
| O makevalid | `src/device/make_valid_internal.cuh` | records and launchers the passes share: row plans, subjects, their rings and curves, noded edges, directed edges, per-subject facts |
| O makevalid | `src/device/make_valid.cu` | the run's pass sequence: plans, subjects, noding and certification, the validity check, area-building rounds, the even-odd fill of removed edges by the region union, remaining lines, collapsed points, WKB rows; refusals by lowest row |
| O makevalid | `src/device/make_valid_subjects.cu` | row plans (NULL, undemanded, EMPTY, subject; family, dimension and row id refusals), subject rings without repeated points, first coordinates, curves |
| O makevalid | `src/device/make_valid_edges.cu` | noded edges without coincident copies (the first copy kept), their certification, directed edges, cut-point first coordinates |
| O makevalid | `src/device/make_valid_validity.cu` | the validity check from the noded arrangement: ring sizes, crossings, self-touches, hole and shell nesting, one interior face per polygon |
| O makevalid | `src/device/make_valid_rounds.cu` | area building per round: linking, bridge deletion, hole assignment, face parents, kept faces and removed edges |
| O makevalid | `src/device/make_valid_results.cu` | removed edges for the area fill, remaining lines in first-copy direction, collapsed points ordered by x, then y |
| O makevalid | `src/device/make_valid_wkb.cu` | output rows as little-endian ISO WKB: sizes, then a warp per row; valid rows from the column, the Multi wrap of `ST_MakeValid` |
| O pair-area | `src/device/region_pair_area.h`, `src/device/region_pair_area.cu` | `REGION_PAIR_AREAS` row and SRID validation, source areas once per distinct row, published columns but the overlap |
| O filegdb | `src/io/filegdb_bridge.h`, `src/io/filegdb_bridge.cu` | public span/validity adaptation, CUB evidence reduction and normalized fill copy |
| O filegdb | `src/io/filegdb_decode.h`, `src/io/filegdb_cursor.cuh`, `src/io/filegdb_decode.cu` | bounded raw geometry validation, checked counts and delta decoding into provider ring sequences |
| O filegdb | `src/device/filegdb_polygons.h`, `src/device/filegdb_polygons.cu` | polygon ring assembly using the L2 box index and shared binary64 ring classifier; rounded reference probes and source-order parts and holes |
| P | `src/providers/filegdb_decode.cpp` | bounded FileGDB decode, existing context workspace and geometry fill publication |
| P | `src/api/wkb_private.hpp` | private WKB adoption, gather and Arrow publication with retained context lifetime |
| P | `src/runtime/runtime.h`, `src/runtime/query.cu`, `src/runtime/query_internal.h` | private provider descriptors, allocation, streams, cancellation and prepared execution |
| P | `src/runtime/query_kernels.cuh` | file-local validation, bounds, grouping and point-region query kernels included by the private runtime |
| P providers | `src/providers/geometry_overlay.cpp` | ABI validation, pass sequencing, refusals, publication |
| P providers | `src/providers/geometry_make_valid.cpp` | ABI validation, demanded rows normalized to the region layout, the run, refusals by class, WKB publication after structural validation |
| P providers | `src/providers/geometry_union_groups.cpp` | grouped union validation, lone-part splice, EMPTY typing, refusals, publication |
| P | `src/providers/geometry_gather.cpp`, `src/providers/geometry_gather.hpp` | normalized and private WKB gather validation, allocation, pass sequencing and owned geometry publication |
| P | `src/providers/geometry_unary_union.cpp`, `src/providers/geometry_unary_union.hpp` | per-row areal unary union: routes, scope refusal, the scalar cascade on context buffers and publication through the region gather ([contract](contracts/areal-unary-union.md)) |
| P | `src/providers/geometry_buffer.cpp`, `src/providers/geometry_buffer.hpp`, `src/providers/buffer_operand.hpp`, `src/providers/region_union_workspace.hpp` | ABI glue (the buffer operand of a function source) and the engine workspace |
| P | `src/providers/region_pair_area.cpp` | `REGION_PAIR_AREAS`: the pair-area scan composed with the overlay's `intersection_areas`, failures by lowest pair position |
| P | `src/providers/region_pair_topology.hpp` | topology storage slot sizing and binding in caller-owned Buffer storage |
| O relate | `src/device/selected_relate.h`, `src/device/selected_relate.cu` | selected finite XY Point/Point and Point/polygonal cells, exact shell-first parity and common canonical matcher |
| P | `src/providers/selected_relate.cpp` | selected relation map validation, accounted results and borrowed-work completion |
| P | `src/providers/selected_region_pairs.cpp` | Selected Region predicate validation, accounted scratch and Boolean publication |
| P | `src/device/selected_region_pairs.h` | Borrowed selected-occurrence CUDA bridge contract |
| P | `src/device/selected_region_pairs.cu` | Demanded-row preflight, CCCL occurrence mapping and existing bounds forwarding |

Outside the engine table:

| Component | Path | Owns |
|---|---|---|
| C ABI | `backends/cuda/include/cugeo/geometry/cuda/cuda_interop/geometry_operations.h`, included by `cugeo/geometry/cuda/cuda_interop.h` | `cugeo_geometry_cuda_geometry_overlay_device`, `cugeo_geometry_cuda_geometry_make_valid_device`, `cugeo_geometry_cuda_geometry_collection_extract_device`, `cugeo_geometry_cuda_geometry_union_groups_device` and their descriptors |
| cugeo-geometry-cudf stage | `backends/cudf/src/stage_plan/stage_geometry_overlay.cpp` | per-row overlay over a relation; contacts for area and emptiness consumers |
| cugeo-geometry-cudf admission | `backends/cudf/src/stage_plan/stage_plan_expressions.cpp` | expression admission (the overlay calls' `geometry overlay types` requirement) |
| Rust semantics | `crates/plan/src/functions.rs` | typing of `ST_Buffer` and the overlays |
| Rust selection | `crates/execution/src/planning/physical/select/analysis.rs` (`is_overlay`), `region_pair.rs`, `solver.rs`, `mod.rs` | overlay and region-pair selection, decision evidence |

The union engine's index, certification, propagation, noder contract and
row ranges, and the buffer's split passes, are in the table above; the
strategies that choose among them give the same output bits (contract:
`contracts/region-union.md`).

### 2.2 Dependency edges

Each engine file with its layer and the engine files its own `#include`
directives name, paths relative to `backends/cuda`. The block is
generated: change it with `uv run python tools/engine_layers.py --write-doc`,
and `tools/engine_layers.py` fails while it is stale.

<!-- begin include edges: generated by tools/engine_layers.py --write-doc -->
```text
L0               include/cugeo/geometry/cuda/device/ring_classification.cuh: -
L0               src/geometry/double_double.cuh: -
L0               src/geometry/edge_block_size.h: -
L0               src/geometry/geography_normalize.cuh: -
L0               src/geometry/geometry_column.h: -
L0               src/geometry/grid_predicates.cuh: src/geometry/planar_numerics.cuh
L0               src/geometry/midpoint_predicates.cuh: src/geometry/double_double.cuh, src/geometry/region_region.cuh
L0               src/geometry/monotone_hull.cuh: src/geometry/region_region.cuh
L0               src/geometry/planar_numerics.cuh: src/geometry/double_double.cuh, src/geometry/region_region.cuh, src/geometry/unbounded_orientation.cuh
L0               src/geometry/point_axis_threshold.cuh: -
L0               src/geometry/point_geography.cuh: -
L0               src/geometry/point_threshold_ellipsoid.cuh: src/geometry/point_threshold_numeric.cuh
L0               src/geometry/point_threshold_numeric.cuh: src/geometry/point_geography.cuh, src/geometry/rounded_trig.cuh
L0               src/geometry/point_within.cuh: src/geometry/point_axis_threshold.cuh, src/geometry/point_threshold_numeric.cuh, src/geometry/point_threshold_ellipsoid.cuh
L0               src/geometry/profile_bounds.cuh: -
L0               src/geometry/region_region.cuh: include/cugeo/geometry/cuda/device/ring_classification.cuh, src/geometry/double_double.cuh, src/geometry/region_view.cuh, src/geometry/unbounded_orientation.cuh
L0               src/geometry/region_region_ordered.cuh: src/geometry/region_region.cuh, src/geometry/region_region_warp.cuh
L0               src/geometry/region_region_warp.cuh: src/geometry/edge_block_size.h, src/geometry/profile_bounds.cuh, src/geometry/region_region.cuh
L0               src/geometry/region_row_measure.cuh: src/geometry/region_view.cuh, src/geometry/ring_area.cuh
L0               src/geometry/region_view.cuh: src/geometry/geometry_column.h
L0               src/geometry/ring_area.cuh: src/geometry/double_double.cuh
L0               src/geometry/rounded_trig.cuh: -
L0               src/geometry/segment_length.cuh: -
L0               src/geometry/serialized_box.cuh: -
L0               src/geometry/sphere.cuh: -
L0               src/geometry/spherical_arc.cuh: src/geometry/point_threshold_numeric.cuh, src/geometry/rounded_trig.cuh
L0               src/geometry/spherical_arc_threshold.cuh: src/geometry/point_within.cuh, src/geometry/spherical_arc.cuh
L0               src/geometry/spherical_ring.cuh: src/geometry/spherical_arc.cuh
L0               src/geometry/spheroid_arc.cuh: src/geometry/point_geography.cuh, src/geometry/point_threshold_ellipsoid.cuh, src/geometry/spherical_arc.cuh, src/geometry/spherical_arc_threshold.cuh, src/geometry/spheroid_arc_precision.cuh, src/geometry/spheroid_axis_threshold.cuh
L0               src/geometry/spheroid_arc_precision.cuh: src/geometry/spherical_arc_threshold.cuh
L0               src/geometry/spheroid_axis_threshold.cuh: src/geometry/point_within.cuh
L0               src/geometry/unbounded_orientation.cuh: -
L1               src/device/segments/chunk_list.cu: src/device/segments/chunk_list.cuh
L1               src/device/segments/chunk_list.cuh: src/device/segments/ring_facts.cuh, src/device/segments/primitives.cuh
L1               src/device/segments/convex_hulls.cu: src/device/segments/convex_hulls.h, src/geometry/monotone_hull.cuh, src/device/segments/primitives.cuh
L1               src/device/segments/convex_hulls.h: -
L1               src/device/segments/primitives.cu: src/device/segments/primitives.cuh
L1               src/device/segments/primitives.cuh: src/device/segments/workspace.h
L1               src/device/segments/readback.h: src/device/segments/workspace.h
L1               src/device/segments/ring_clip.cu: src/device/segments/ring_clip.cuh, src/device/segments/primitives.cuh
L1               src/device/segments/ring_clip.cuh: src/device/segments/ring_facts.cuh, src/device/segments/workspace.h, src/geometry/planar_numerics.cuh
L1               src/device/segments/ring_facts.cu: src/device/segments/ring_facts.cuh, src/device/segments/primitives.cuh
L1               src/device/segments/ring_facts.cuh: src/device/segments/workspace.h, src/geometry/planar_numerics.cuh
L1               src/device/segments/str_order.cu: src/device/segments/str_order.cuh, src/device/segments/primitives.cuh
L1               src/device/segments/str_order.cuh: src/device/segments/workspace.h
L1               src/device/segments/workspace.h: -
C                src/device/region_union.h: src/device/segments/workspace.h
C                src/device/region_union_internal.cuh: src/device/region_union.h, src/device/segments/primitives.cuh, src/device/segments/ring_facts.cuh, src/device/workspace_scope.h, src/geometry/planar_numerics.cuh
C                src/device/workspace_scope.h: src/device/region_union.h
L2               src/device/region_union_index.cu: src/device/region_union_index.cuh
L2               src/device/region_union_index.cuh: src/device/region_union_internal.cuh
L2               src/device/region_union_pairs.cu: src/device/region_union_index.cuh
L3               src/device/region_union_certify.cu: src/device/region_union_noder.cuh, src/geometry/region_region.cuh
L3               src/device/region_union_noder.cu: src/device/region_union_noder.cuh, src/device/segments/readback.h, src/device/region_union_tolerance.cuh, src/device/region_union_snap.cuh
L3               src/device/region_union_noder.cuh: src/device/region_union_index.cuh, src/geometry/grid_predicates.cuh
L3               src/device/region_union_noding.cu: src/device/region_union_noder.cuh, src/device/segments/chunk_list.cuh
L3               src/device/region_union_pixels.cu: src/device/region_union_snap.cuh, src/device/region_union_noder.cuh
L3               src/device/region_union_snap.cu: src/device/region_union_noder.cuh, src/device/region_union_snap.cuh
L3               src/device/region_union_snap.cuh: src/device/region_union_index.cuh, src/geometry/grid_predicates.cuh
L3               src/device/region_union_tolerance.cuh: src/device/region_union_noder.cuh, src/device/segments/readback.h
L4               src/device/region_union_depth.cu: src/device/region_union_index.cuh, src/device/region_union_ray_bounds.cuh
L4               src/device/region_union_operand_sides.cu: src/device/region_union_operand_sides.cuh, src/device/region_union_stars.cuh, src/geometry/grid_predicates.cuh
L4               src/device/region_union_operand_sides.cuh: src/device/region_union_noder.cuh
L4               src/device/region_union_propagate.cu: src/device/region_union_index.cuh, src/device/region_union_stars.cuh
L4               src/device/region_union_ray_bounds.cuh: src/geometry/midpoint_predicates.cuh
L4               src/device/region_union_stars.cu: src/device/region_union_stars.cuh
L4               src/device/region_union_stars.cuh: src/device/region_union_internal.cuh, src/geometry/region_region.cuh
L5               src/device/region_union_areas.cu: src/device/region_union_internal.cuh, src/geometry/ring_area.cuh
L5               src/device/region_union_holes.cu: src/device/region_union_index.cuh
L5               src/device/region_union_order.cu: src/device/region_union_internal.cuh
L5               src/device/region_union_polygons.cu: src/device/region_union_internal.cuh, src/device/region_union_noder.cuh
L5               src/device/region_union_rings.cu: src/device/region_union_internal.cuh, src/device/segments/chunk_list.cuh
D                src/device/region_union.cu: src/device/region_union_noder.cuh, src/device/region_union_operand_sides.cuh, src/device/segments/readback.h
D                src/device/region_union_paired.cu: src/device/region_union_paired.cuh, src/device/region_union_rows.cuh
D                src/device/region_union_paired.cuh: src/device/region_union.h, src/device/workspace_scope.h
D                src/device/region_union_ranges.cu: src/device/region_union_rows.cuh, src/device/region_union_paired.cuh
D                src/device/region_union_renode.cu: src/device/region_union_rows.cuh, src/device/region_union_paired.cuh
D                src/device/region_union_rows.cu: src/device/region_union_rows.cuh
D                src/device/region_union_rows.cuh: src/device/region_union_internal.cuh
O:boundary       src/device/geometry_boundary.cu: src/device/geometry_boundary.h, src/device/segments/primitives.cuh
O:boundary       src/device/geometry_boundary.h: src/geometry/geometry_column.h, src/device/segments/workspace.h
O:buffer         src/device/buffer_internal.cuh: src/device/geometry_buffer.h, src/device/segments/primitives.cuh, src/device/segments/ring_facts.cuh, src/device/workspace_scope.h, src/geometry/buffer_curve.cuh
O:buffer         src/device/buffer_points.cu: src/device/buffer_internal.cuh
O:buffer         src/device/buffer_rings.cu: src/device/buffer_internal.cuh
O:buffer         src/device/buffer_rows.cu: src/device/buffer_internal.cuh
O:buffer         src/device/buffer_simplify.cu: src/device/buffer_internal.cuh
O:buffer         src/device/geometry_buffer.cu: src/device/buffer_internal.cuh
O:buffer         src/device/geometry_buffer.h: src/device/region_union.h, src/geometry/geometry_column.h
O:buffer         src/geometry/buffer_curve.cuh: src/device/segments/ring_facts.cuh, src/geometry/planar_numerics.cuh
O:collect        src/device/geometry_collect_groups.cu: src/device/geometry_collect_groups.h, src/device/segments/primitives.cuh
O:collect        src/device/geometry_collect_groups.h: src/device/segments/workspace.h
O:constructors   src/device/geometry_constructors.cu: src/device/geometry_constructors.h, src/device/segments/primitives.cuh
O:constructors   src/device/geometry_constructors.h: -
O:filegdb        src/device/filegdb_polygons.cu: src/device/filegdb_polygons.h, src/device/region_union_index.cuh, src/geometry/region_region.cuh
O:filegdb        src/device/filegdb_polygons.h: src/io/filegdb_decode.h, src/device/segments/workspace.h
O:filegdb        src/io/filegdb_bridge.cu: src/io/filegdb_bridge.h, src/device/segments/primitives.cuh
O:filegdb        src/io/filegdb_bridge.h: src/io/filegdb_decode.h, src/device/segments/workspace.h
O:filegdb        src/io/filegdb_cursor.cuh: src/io/filegdb_decode.h
O:filegdb        src/io/filegdb_decode.cu: src/io/filegdb_cursor.cuh, src/device/segments/primitives.cuh
O:filegdb        src/io/filegdb_decode.h: -
O:geography-cast src/device/geography_cast.cu: src/device/geography_cast.h, src/geometry/geography_normalize.cuh
O:geography-cast src/device/geography_cast.h: -
O:geography-cast src/io/wkb_geography.cu: src/io/wkb_geography.h, src/geometry/geography_normalize.cuh
O:geography-cast src/io/wkb_geography.h: -
O:make-line      src/device/geometry_make_line.cu: src/device/geometry_make_line.h, src/device/segments/primitives.cuh
O:make-line      src/device/geometry_make_line.h: src/device/segments/workspace.h
O:makevalid      src/device/make_valid.cu: src/device/make_valid_internal.cuh, src/device/region_union_noder.cuh
O:makevalid      src/device/make_valid.h: src/geometry/geometry_column.h, src/device/region_union.h
O:makevalid      src/device/make_valid_edges.cu: src/device/make_valid_internal.cuh
O:makevalid      src/device/make_valid_internal.cuh: src/device/make_valid.h, src/device/region_union_index.cuh, src/device/region_union_internal.cuh, src/device/segments/primitives.cuh, src/device/workspace_scope.h
O:makevalid      src/device/make_valid_results.cu: src/device/make_valid_internal.cuh
O:makevalid      src/device/make_valid_rounds.cu: src/device/make_valid_internal.cuh
O:makevalid      src/device/make_valid_subjects.cu: src/device/make_valid_internal.cuh
O:makevalid      src/device/make_valid_validity.cu: src/device/make_valid_internal.cuh
O:makevalid      src/device/make_valid_wkb.cu: src/device/make_valid_internal.cuh
O:overlay        src/device/region_overlay.h: src/geometry/geometry_column.h, src/device/region_union.h, src/device/segments/readback.h, src/device/segments/ring_clip.cuh, src/device/segments/ring_facts.cuh
O:overlay        src/device/region_overlay_areas.cu: src/device/region_overlay.h, src/device/segments/primitives.cuh, src/device/segments/readback.h
O:overlay        src/device/region_overlay_assemble.cu: src/device/region_overlay.h, src/device/segments/primitives.cuh
O:overlay        src/device/region_overlay_clip.cuh: src/geometry/planar_numerics.cuh, src/device/segments/ring_clip.cuh, src/device/segments/ring_facts.cuh
O:overlay        src/device/region_overlay_curves.cu: src/device/region_overlay.h, src/device/region_overlay_clip.cuh, src/device/segments/primitives.cuh, src/device/segments/readback.h, src/device/segments/ring_clip.cuh
O:overlay        src/device/region_overlay_lower.cu: src/device/region_overlay.h, src/geometry/grid_predicates.cuh, src/device/segments/primitives.cuh
O:overlay        src/device/region_overlay_rows.cu: src/device/region_overlay.h, src/geometry/planar_numerics.cuh, src/device/region_overlay_clip.cuh, src/device/segments/primitives.cuh, src/device/segments/readback.h
O:overlay        src/device/region_overlay_wkb.cu: src/device/region_overlay.h, src/device/segments/primitives.cuh
O:pair-area      src/device/region_pair_area.cu: src/device/region_pair_area.h, src/geometry/region_row_measure.cuh, src/geometry/region_view.cuh, src/device/segments/primitives.cuh
O:pair-area      src/device/region_pair_area.h: src/geometry/geometry_column.h
O:relate         src/device/selected_relate.cu: src/device/selected_relate.h, src/geometry/region_region.cuh
O:relate         src/device/selected_relate.h: src/geometry/region_view.cuh
O:unary-union    src/device/unary_union_routes.cu: src/device/unary_union_routes.h
O:unary-union    src/device/unary_union_routes.h: src/geometry/geometry_column.h
O:union          src/device/grouped_region_union.cu: src/device/grouped_region_union.h, src/device/region_union_rows.cuh, src/geometry/grid_predicates.cuh, src/device/segments/primitives.cuh, src/device/segments/ring_facts.cuh, src/device/segments/str_order.cuh, src/device/workspace_scope.h
O:union          src/device/grouped_region_union.h: src/device/region_union.h, src/geometry/geometry_column.h
O:union          src/device/grouped_region_union_cascade.cu: src/device/grouped_region_union.h, src/device/region_union_rows.cuh, src/device/segments/primitives.cuh, src/device/segments/readback.h, src/device/segments/ring_facts.cuh, src/device/segments/str_order.cuh, src/device/workspace_scope.h
P                src/api/geometry_geography.cpp: -
P                src/api/wkb_private.hpp: src/providers/geometry_gather.hpp
P                src/device/selected_region_pairs.cu: src/device/selected_region_pairs.h
P                src/device/selected_region_pairs.h: -
P                src/providers/buffer_operand.hpp: src/device/geometry_buffer.h
P                src/providers/filegdb_decode.cpp: src/providers/region_union_workspace.hpp, src/io/filegdb_bridge.h, src/device/filegdb_polygons.h
P                src/providers/geometry_boundary.cpp: src/device/geometry_boundary.h, src/providers/region_union_workspace.hpp
P                src/providers/geometry_buffer.cpp: src/providers/geometry_buffer.hpp, src/device/geometry_buffer.h, src/providers/buffer_operand.hpp, src/device/region_union.h, src/providers/region_union_workspace.hpp
P                src/providers/geometry_buffer.hpp: -
P                src/providers/geometry_collect_groups.cpp: src/providers/region_union_workspace.hpp, src/device/geometry_collect_groups.h, src/device/segments/readback.h
P                src/providers/geometry_constructors.cpp: src/device/geometry_constructors.h
P                src/providers/geometry_gather.cpp: src/providers/geometry_gather.hpp
P                src/providers/geometry_gather.hpp: -
P                src/providers/geometry_make_line.cpp: src/providers/region_union_workspace.hpp, src/device/geometry_make_line.h
P                src/providers/geometry_make_valid.cpp: src/device/make_valid.h, src/providers/region_union_workspace.hpp
P                src/providers/geometry_overlay.cpp: src/device/region_overlay.h, src/device/segments/readback.h, src/providers/region_union_workspace.hpp
P                src/providers/geometry_relabel.cpp: src/device/geography_cast.h, src/io/wkb_geography.h
P                src/providers/geometry_unary_union.cpp: src/providers/geometry_unary_union.hpp, src/device/grouped_region_union.h, src/device/unary_union_routes.h, src/providers/geometry_gather.hpp, src/providers/region_union_workspace.hpp
P                src/providers/geometry_unary_union.hpp: -
P                src/providers/geometry_union_groups.cpp: src/device/grouped_region_union.h, src/device/segments/readback.h, src/providers/region_union_workspace.hpp
P                src/providers/region_pair_area.cpp: src/device/region_overlay.h, src/device/region_pair_area.h, src/device/segments/readback.h, src/providers/region_union_workspace.hpp
P                src/providers/region_pair_topology.hpp: -
P                src/providers/region_union_workspace.hpp: src/device/region_union.h
P                src/providers/selected_region_pairs.cpp: src/providers/region_pair_topology.hpp, src/providers/geometry_gather.hpp, src/device/selected_region_pairs.h
P                src/providers/selected_relate.cpp: src/device/selected_relate.h
P                src/runtime/query.cu: src/runtime/query_internal.h, src/geometry/profile_bounds.cuh, src/runtime/query_kernels.cuh
P                src/runtime/query_internal.h: src/runtime/runtime.h, src/geometry/profile_bounds.cuh
P                src/runtime/query_kernels.cuh: -
P                src/runtime/runtime.h: src/geometry/geometry_column.h
```
<!-- end include edges -->

`RegionView` is a `GeometryColumn` plus a coordinate stride. Private row keys
and identity, which the prepared index and the keyed pair cursors read, are
in `ZonesView` (`src/geometry/zones_view.h`, outside the table), a
`RegionView` that only the providers, preparation and the predicate drivers
use. Buffer reads its operand through `buffer::Operand`, a `GeometryColumn`
with a selection; the provider builds it from the function-source
descriptor (`src/providers/buffer_operand.hpp`).

## 3. Engine rules

### 3.1 Layers

A file may include only its own layer or lower ones. Operations sit on top
and may include any engine layer but not another operation; no engine layer
includes an operation. Providers translate the C ABI and may include
anything below them.

```
 P  Providers    ABI validation, workspace, publication; no geometry logic
 O  Operations   overlay (4 ops) | buffer | grouped union | pair area
                 each: admission -> shortcuts -> curves + rule -> engine -> sink
 ----------------------------------------------------------------------------------
 D  Driver       stage sequencing (region_union::run), row status, chunking
 L5 Assembly     edge rings -> shells/holes (indexed nesting) -> parts -> output
                 ordering policy applied here only
 L4 Topology     node stars (sector sort) -> depths (propagate / rays) -> Rule selection
 L3 Noding       Noder contract: Curves -> NodedEdges + certification + RowStatus
                 (floating noder; snap-rounding noder for rows it fails)
 L2 Candidates   per-row segment index (BVH), candidate pairs in fixed chunks
 C  Contracts    engine interface and records shared by L2-L5 (region_union.h)
 L1 Segment-parallel primitives (CCCL): offset search, segmented reductions
                 (RingFacts), count -> scan -> write emitters, segmented dedupe
 L0 Numerics     named predicates: exact orientation, segment intersection,
                 point-on-segment, ring orientation, midpoint rays; column views
```

The engine contracts (C) rank below L2 because every engine pass reads
them; they hold data layouts and declarations, not stage logic. Include
direction is enforced independently of directory names. Returning
lower-dimensional geometry belongs to L5; the overlay reads the engine's
labelled edges through `EdgeObserver` and returns its lines and points with the
polygonal parts
([overlay contract](contracts/geometry-overlay.md#lower-dimension-parts)).

### 3.2 Internal contracts

Contracts are data layouts plus invariants, passed as plain structs of
device pointers and counts (as `Curves` and `ProbedEdges` are). Every
contract states its row identity and order.

| Contract | Producer | Consumer | Content and invariants |
|---|---|---|---|
| `GeometryColumn` (`src/geometry/geometry_column.h`) | decode, assembly | operations | 4 doubles per vertex; row, part, ring offsets; per-row state, family, dimension |
| `RingFacts` | L1, once per input column | clip, weights, shortcuts, nesting | per ring: box, orientation (`counterclockwise`), vertex count; segmented reductions, never inside a per-pair loop |
| `Curves` | operations | L2-L3 | points, curve offsets, row offsets, weight per curve, row states |
| `for_each_pair_chunk` (`src/device/region_union_index.cuh`) | L2 | L3, certification | row-local candidates in bounded chunks, sorted-position major and in traversal order |
| `NodedEdges` | L3 | L4 | runs with source curve and segment, nodes ordered along each curve as the region-union contract states, coincident copies grouped |
| `ProbedEdges` | L4 | L5, observers | left and right depth per edge, result direction |
| `detail::Ring` (`src/device/region_union_internal.cuh`) | L5 | L5 | ring labels, shell or hole, row |
| `RowStatus` | every layer | driver, operation | per row: `kRowOk`, or a `Failure` with its stage; `Result` also reports the lowest failure |
| `OrderingPolicy` | operation | L5 | ring start and part order (section 3.7) |

### 3.3 Operations

An operation is a small driver that

1. checks native admission (families, axes, CRS, row states) and reports
   unsupported inputs explicitly, never by silently changing semantics;
   engine passes record row failures through `RowStatus`;
2. applies its shortcuts (3.4);
3. builds `Curves` and a `Rule`;
4. calls the engine with a noder choice and an `OrderingPolicy`;
5. writes through an `OutputSink`, merging shortcut rows and engine rows.

| Operation | Curves | Rule | Notes |
|---|---|---|---|
| Intersection, difference, union, sym-difference | operand rings, clipped to the row's clip box ([overlay contract](contracts/geometry-overlay.md), "Clip box"), weights from ring orientation and operand | depth interval per operation (`rule_of`) | polygonal geometry with the reference's lines and points (`region_overlay_lower.cu`) |
| Buffer | offset curves (`src/geometry/buffer_curve.cuh`) | depth >= 1 | `buffer::make_curves` |
| Grouped region union | rings of all members of one group as one engine row | depths [1, INT32_MAX] | XY Polygon/MultiPolygon members; PostGIS `ST_Union(geometry)` aggregate per group ([contract](contracts/grouped-region-union.md)) |
| Grouped scalar cascade | the outputs of a merge's two halves as one paired row | operand-side union | a level of every group's merge tree per engine run ([contract](contracts/grouped-region-union.md#scalar-cascades)) |
| Pair overlap area | operand rings of each pair, clipped as the intersection's | intersection rule | `intersection_areas` (overlay operation) through the engine's area output |

`cugeo_geometry_cuda_geometry_union_groups_device` validates the offsets and members and
orders nothing: the host engine orders members by group and owns the keys.
Output row `g` is group ordinal `g`; the
[contract](contracts/grouped-region-union.md) states NULL, typed EMPTY and
lone-polygon rows.

The same layer boundaries govern extensions such as dissolve, rectangle clip
and make-valid; these have no entry points here. A rectangle clip uses the L1
clipper only under a declared contract that does not node, as `ST_ClipByBox2D` does; intersection with a box uses overlay.
Make-valid requires its declared even-odd or winding rule and the same noder,
never post-hoc repair of another operation's output.

### 3.4 Shortcuts (fast paths)

A shortcut answers some rows without the engine.

- It lives in the operation layer, in one table per operation with its
  admission proof, its output and a decline counter.
- Its admission is a proof over prepared facts (`RingFacts`, boxes,
  candidate pairs, an exact point-in-ring test), never a tolerance. Examples:
  disjoint boxes (the "boxes that do not meet" rule of
  `cugeo_geometry_cuda_geometry_overlay_device`); one operand's boundary
  meets no segment of the other and one point is inside (containment).
- It produces the same bytes as the engine under the same ordering policy,
  or its contract documents the difference and the planner can see it. A
  differential test runs the engine on the same rows with the shortcut off.
- It never edits engine state or engine output structures.

### 3.5 Precision and robustness

- L0 names each predicate by its semantic: exact orientation, segment
  intersection classified by exact orientations with a binary64 or an
  extended-precision crossing point (`planar::Crossing`). Callers choose by
  name; a new tolerance constant is a design change, not a local edit.
- The default noder is the floating noder (every pair of a row's segments
  whose boxes overlap, nodes in segment order), plus certification. A row that fails certification is a `RowStatus`
  failure; it never widens a tolerance or loops.
- The snap-rounding noder (`Options::noder`,
  `region_union_snap.cu`, `region_union_pixels.cu`, L0
  `grid_predicates.cuh`) is a second noder behind the same contract. It
  answers what the reference answers through its snapping retries by its
  own method (the reference's tolerance snapping and decimal fixed-precision
  scales are sequential retry heuristics): each row gets a power-of-two grid from
  its largest ordinate (unit 2^(e-53), pixels 2^(e-46), the binary
  counterpart of the reference's 14-digit decimal scale), hot pixels are its
  vertices and its exact proper crossings, every segment becomes the
  centres of the hot pixels it meets, and the snapped curves, integers in
  units, are noded, probed and assembled exactly, then scaled back. The
  driver selects it per row by status (`Options::renode`,
  `region_union_renode.cu`, `region_union_rows.cu`): one run dropping failing
  rows, then only those rows alone, merged back by row; with no failing row
  the first run is the call. The overlay, the buffer and the pair areas
  (`intersection_areas`) set it. A row that passes the first run keeps its
  bytes, and a rerun row has the bytes of that row snap-rounded alone. The
  answer contract (grid, validity, agreement with PostGIS up to the snapping
  precision, the rows it still refuses) is `contracts/region-union.md`.
- Invalid operands are detected by the rule (`Rule::valid_depths`) and
  reported per row. Make-valid semantics belong to a separate operation,
  not a repair step inside other operations.

### 3.6 Row status, batching and the C ABI

- Every pass that can fail writes a per-row status. The driver then
  decides, by operation contract, between failing the call naming the
  lowest failure under `Result`'s stage/row ordering (the C ABI behavior),
  dropping failed rows with `OnFailure::kDropRows`, or rerunning only those
  rows with another noder. Failed rows carry explicit statuses rather than
  silently substituted answers. An operation that delegates failed rows to
  another executor reports them as unsupported. Row ranges merge statuses
  by stage and row, which keeps chunked runs deterministic.
- Batching is by whole rows, in row order, decided by the driver from exact
  count passes and fixed caps. A single large row is parallel inside the
  engine (per-row index, thread or warp per candidate pair, warps per ray);
  the driver never splits a row into host-planned pages. Implemented for
  the segment index width: `run` in `src/device/region_union_ranges.cu` runs a
  column whose curve or noded points exceed `Options::max_points` (at most 2^31 - 1) by
  ranges of whole rows; only a single row over it is a resource limit.
- Device memory comes from the `Workspace`; the host reads only sizes and
  statuses, and it reads them in batches: passes write counts, totals,
  failure words and masks to an L1 `segments::Readback` block that one
  download fetches when the next size is needed. The Runner checks a
  stage's failure words with the next size it reads (passes queued in
  between are safe on failed rows) and settles them in order before using
  that size; the overlay reads its two operand columns' chunk totals with
  their longest ring (and a caller's words, such as the pair-area fault
  word), its plan control with the curve total, its curve points total
  (and, only when a ring longer than `kStreamPoints` is clipped, the
  batch's segment count first) and its output totals with masks and the lowest
  contact row, each in one read. Rings of at most `stream_points` points (by
  default `kStreamPoints`) are clipped one per thread without a host read; whole rings are copied
  one item per curve. A size never comes from a bound that would grow
  scratch past the exact need, so batching changes no capacity decision:
  the noder's split offsets are scanned speculatively into the memory of
  the sorted nodes, dead once they are unique, and kept only when no noded
  point collapsed.
- The C ABI exposes one entry per operation family with an operation code,
  borrowed row spans and optional per-row outputs such as `contacts`.
  Operation contracts specify ordering and noder behavior. Admission checks
  declared capabilities; ordering is not a separate advertised capability.

### 3.7 Ordering policy

The order of a row's output (each ring's start vertex, the order of
polygons and of each polygon's holes) is a declared parameter of the
engine, applied only by assembly (L5). Direction is not part of it: shells
are clockwise and holes counter-clockwise under every policy.

```cpp
namespace cugeo_geometry_cuda::region_union {
enum class OrderingPolicy : uint8_t {
    kEdgeOrder = 0,       // each ring from its least edge, rings in edge order (default)
    kReferenceOrder = 1,  // the reference overlay's ring and polygon order
};
}
```

- Interface: `Options::ordering`, passed to `run`; the driver hands it only
  to L5. L2-L4 never see it. The overlay sets it from
  `overlay::kOrdering` (`region_overlay.h`); buffer and the union kernels
  keep `kEdgeOrder`.
- Where it is applied: `region_union_order.cu` owns the two decisions.
  `select_ring_starts` picks each minimal ring's start edge and
  `order_ring_starts` orders the rings; `write_ring_points`
  (`region_union_rings.cu`) starts each ring at the start edge's first or
  second point; the ring sort keys of `region_union_polygons.cu` and the
  free-hole fold of `region_union_holes.cu` place holes, as `4 * shell +
  kind` with kind 0 for the shell, 1 for a hole of the shell's own maximal
  ring and 1 (edge order) or 2 (`kReferenceOrder`) for a free hole.
- `kEdgeOrder`: each minimal ring starts at its least noded edge's first
  point; rings, and so polygons, come in the order of their least edges;
  a shell's holes come in ring order (`contracts/region-union.md`).
- `kReferenceOrder` reproduces the reference overlay's ring and polygon order
  ([overlay order](contracts/geometry-overlay.md#order)), checked against
  the reference's output by `region_union_ordering` and
  `sdk_geometry_overlay_order`:
  - the noded edges must come in the reference's insertion order, which they
    do when the curves are added left operand, then right, per polygon its
    shell, then its holes, because the noder keeps curve order and reports a
    coincident edge by its first copy. GEOS 3.9.1 and later order coincident
    edges by insertion; 3.9.0 orders them differently and is not this
    policy;
  - each maximal ring starts at its least edge, and each minimal ring starts
    at its first edge on that maximal ring's walk; the walk positions come
    from list ranking by pointer jumping over the maximal ring links, and
    the starts are ordered by (maximal ring, position) with one CUB radix
    sort;
  - a ring's points start at its start edge's second point;
  - shells come in maximal ring order; a shell's holes are its own maximal
    ring's holes in walk order, then the free holes placed in it, in
    free-hole order.
  Vertices are the noder's: input vertices bit for bit, crossings in
  binary64 within the overlay contract's 4 eps x S of the reference's
  ([overlay numerics](contracts/geometry-overlay.md#numerics)). The order
  matches the reference's.
- Clipping keeps each ring's cyclic order: the overlay clips rings to the
  row's clip box with the L1 clip, which keeps the stored segments' pieces
  in stored order from the image of the ring's first point
  (`segments/ring_clip.cuh`).
- Tests: `region_union_ordering` (engine curves in the reference's
  insertion order against the reference's rings in order, crossings within the tolerance, with
  row ranges and dropped rows; both policies give the same polygons),
  `sdk_geometry_overlay_order` (all four operations through the C ABI,
  rings and areas against the GEOS 3.13.1 fixture, whose answers equal
  3.14.1's), `tools/geometry_overlay_order_oracle.py` (fixture and corpus
  comparisons against any GEOS shapely runs).
- Not implemented: the reference buffer's ring order. It follows the
  reference's buffer graph: subgraphs sorted by their rightmost coordinate,
  nodes in coordinate order, each subgraph's directed edges in a
  depth-first order from its nodes. The engine has no node map in
  coordinate order or per-subgraph traversal; Buffer keeps `kEdgeOrder`. A
  buffer ordering policy requires an L5 implementation and an oracle that
  compares starts, not only rings up to rotation; a policy value is added
  only with that oracle. The union aggregate's order depends on the
  reference's merge tree and is likewise not a policy.
- Planning: order is semantic. `cugeo-geometry-plan` records whether a consumer is
  order-sensitive (text or binary output, `ST_PointN`, `ST_GeometryN`) or
  not (`ST_Area`, `ST_IsEmpty`); no capability states the overlay's order,
  and admission does not match on it. The overlay's area bits
  follow from its rings, so `ST_Area(ST_Intersection(a, b))` matches the
  contract area formula over the reference's rings.

### 3.8 Planning and admission

- Rust (`cugeo-geometry-plan`, `cugeo-geometry-execution`) owns meaning: function,
  operand types, NULL and EMPTY rules, result dimension, ordering contract,
  precision model, error behavior. It selects native strategies only through
  declared capabilities and records the decision evidence.
- cugeo-geometry-cudf owns relation work (gathers, joins, group keys) and calls the
  SDK per stage; it never computes geometry.
- Native admission checks layout, capacity and per-row support, and reports
  refusals as unsupported meaning, missing capability or resource limit.
  Shortcuts and engine strategies are result-identical native
  optimizations; Rust may observe them but does not gate on them.
- One quantity has one engine: an area of an intersection is computed by
  the same topology whichever plan asks for it.

### 3.9 Size budgets and the check

- A file that must reproduce a reference result states the reference
  behavior and its contract in its file comment, not an upstream source. The
  layer table, not a file comment, assigns each file its layer.
- Budget: about 800 lines per file; split before 1,500. One kernel family
  per file. A driver over 400 lines is a sign that a shortcut or strategy
  belongs in its own file.
- Shared device helpers (offset search, grid sizing, CUB wrappers, ring
  orientation) exist once, in L0 or L1.

[`engine-layers.toml`](engine-layers.toml) is the one layer table: the
ordered layers, a layer for every engine file, coverage patterns that every
new engine file must be listed under, allowed and forbidden includes, and
reviewed exceptions. `tools/engine_layers.py` (`uv run python
tools/engine_layers.py`) fails when

- a file includes a file of a higher layer, or an operation includes
  another operation's file;
- a file of a strict layer (L0 to D) includes a package header that is
  neither in the table nor allowed (`cugeo/geometry/cuda/api.h`, the ABI's state
  and family codes);
- a file outside the providers reaches `src/runtime/` (the private runtime)
  or `cugeo/geometry/cuda/device_arena.hpp` (the private device arena), regardless of
  the include's spelling;
- a file has more than 1,500 lines without a size exception, or more than
  its exception's recorded size;
- a file matching a coverage pattern, or any source file that includes a
  file of the engine contracts, L2 to D or an operation, has no layer, so a
  new operation is listed whatever its name;
- an exception no longer applies (the list may only shrink).
- the include edges of section 2.2 differ from what
  `tools/engine_layers.py --write-doc` writes (rerun it after an include
  change or a new, deleted or moved engine file);
- the map is not the one rendered `Layer | File | Owns` table of the
  document, inside the one section titled `2.1 Map`, with every row's
  cells filled, or a row gives a file another layer than the table, names a
  file that the table does not list, that does not exist or that another row
  names, or the map leaves out an engine file that exists.

Files over 800 lines warn. Listed files that do not exist are notes, so the
table can name files a pending change adds; the map of section 2.1 names
only files that exist. The check reads quoted and
angle-bracket includes outside comments, resolves them as the compiler does
(so a relative path to a public header is judged by its public name), and
follows includes of unlisted headers, so a rule cannot be bypassed through
an intermediate header. It does not evaluate the preprocessor: an include
in a disabled branch still counts.
`tests/documentation/test_engine_layers.py`
tests each rule and runs the check on the tree, so the documentation suite
(`uv run python -m unittest discover -s tests/documentation`) enforces it.

The layer table has no exceptions.

### 3.10 Adding an operation

1. Write its semantic contract (`contracts/<operation>.md`): GEOS or PostGIS
   reference, NULL and EMPTY, dimension, ordering, errors.
2. Express it as curves plus a rule; if that is impossible, extend L4 or L5
   by a new contract field, reviewed as an engine change that lands first,
   separately, with engine-level tests.
3. Add its files to `engine-layers.toml` as `O:<operation>` and its driver
   under the operations layer, reusing `RingFacts`, `Curves` builders and
   the sink.
4. Add shortcuts only with a proof and a differential.
5. Register its capability bit and ABI entry; mirror admission in Rust.
6. Add tests at every layer it touches (3.11).

### 3.11 Test layers

| Layer | Oracle | Examples |
|---|---|---|
| L0 | exact dyadic or rational models on the host | `planar_numerics` (orientation, intersection classification and crossings, ring orientation, order along a segment and ray crossings against exact models), `unbounded_orientation` |
| L1 | CPU reference over random and adversarial offsets; a host model of the ring clip's contract with exact orientations (`tests/geometry/ring_clip_model.hpp`) | segmented `RingFacts`, emitters with empty and huge segments; `ring_clip_differential` (every clipped ring against the clip model, which rejects mutated rings; the one-thread and batch clips' bits at several piece sizes; the ring facts' boxes, ccw and distinct points against the per-ring code), `buffer_ring_orientation` (the buffer's fold against `ring_chunk_facts`, bit for bit) |
| L2-L3 | GEOS noder output and certification; strategy equality; exact rationals and snap-rounding validity | index versus block noding bytes; `grid_predicates` (grid arithmetic against rational and sampling oracles), `region_union_snap` (snapped rows valid on their grid, within the area bound, rerun rows equal to the row alone) |
| L4 | exact ray depth per edge | propagation versus rays |
| L5 | the reference's ring and hole assignment; per-policy order; `ST_Area` of the column | nested islands, many free holes, shared vertices; `hole_placement_oracle` (each hole's placement against an exact CPU model of the placement rule over every shell of the row) and `region_union_holes` (engine-level hole placement); `region_union_ordering` (the reference overlay's order, policy differential); `region_union_areas` (the area output against `ST_Area` of the column written) |
| Operation | PostGIS/GEOS bytes, modulo declared ordering differences | `overlay_curves_differential` (the overlay's curve inputs to the engine against one-thread passes, whole curves byte for byte and clipped ones against the clip model), `sdk_geometry_overlay`, `sdk_geometry_overlay_order` (exact order), `region_union_oracle`, `buffer_curves_oracle`, `sdk_region_pair_area_overlay` (pair overlaps against the overlay's `ST_Area`), `sdk_geometry_union_groups` (the grouped union against PostGIS's `ST_Union` aggregate corpus) |
| Shortcut | engine with the shortcut disabled | containment, disjoint boxes, rectangles |
| Scale | GEOS and previous engine times | single-row stars, county-scale rings, many holes, zone unions |
| Sanitizers | compute-sanitizer memcheck, racecheck | every kernel or ownership change |

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Point-pair LineString construction

`cugeo_geometry_cuda_geometry_make_line_device` constructs planar XY LineStrings from
Point pairs. For example, Points (1 2) and (3 4) produce LINESTRING(1 2,3 4).
Device Uint64 row maps select the ordered occurrences independently on each
side; absent maps select corresponding row positions. UINT64_MAX selects
NULL. Reordered rows and duplicate occurrences retain their associations.

A NULL endpoint gives NULL before family, axes or SRID evaluation. A present
pair requires XY Points with the same SRID. EMPTY endpoints contribute no
vertices: one EMPTY gives a one-vertex LineString and two give LINESTRING
EMPTY. Equal nonempty endpoints remain two vertices. Coordinates copy bit
for bit, including signed zero, subnormals and nonfinite values. Units and
SRID are inherited; no coordinate transformation or arithmetic occurs.
PER_VALUE operands compare each present pair's labels, and a PER_VALUE
output carries each row's inherited label.

The output uses the existing immutable SDK-owned WKB carrier with Int64
offsets and authoritative row states. Private WKB walks preserve singleton
LineStrings so gather, export and downstream consumers retain the reference's
construction. Private normalized operands also retain singleton lines in
indexes. Ordinary input decoding and public normalized upload/fill retain
their two-vertex minimum. No
validity assurance is inferred. Each consumer keeps its own supported domain.

The blocking call waits for the supplied producer stream and owns its output
independently of inputs on return. Descriptor or row-range defects return
CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR; non-Point or non-XY present operands return
CUGEO_GEOMETRY_CUDA_UNSUPPORTED. Mixed SRIDs return CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, including EMPTY
pairs, with the stored reference diagnostic. Context, allocation and CUDA
failures use the existing SDK status classes. Failure publishes no output.

The SQL stage evaluator supplies its demanded row domain, preserves its row
error ownership and returns ordinary geometry values. Constants broadcast;
filters, joins, reorders and guarded expressions retain row associations.
`ST_Length(ST_MakeLine(a,b))` retains the point-pair metric implementation.
The stored external reference is in
[`tests/fixtures/make-line`](../../../tests/fixtures/make-line).

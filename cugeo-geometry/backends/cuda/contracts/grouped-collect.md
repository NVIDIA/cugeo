<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Grouped geometry collection

`cugeo_geometry_cuda_geometry_collect_groups_device` assembles each group's members as
`ST_Collect(geometry)` does. Group offsets partition all rows of the immutable
member geometry. Output row g corresponds to
`[group_offsets[g], group_offsets[g + 1])`; repeated offsets give NULL.

NULL members are omitted. Every other member is retained, including duplicates
and typed EMPTY members. A group containing only simple Points, LineStrings or
Polygons gives the corresponding Multi geometry. Every other present group
gives a GeometryCollection, retaining Multi members without flattening them.
A group with no present member is NULL. Member order follows the supplied
membership order; relational aggregates need not supply a particular order.
Coordinates are copied exactly, with the members' SRID. XY members of families
Point through MultiPolygon are supported. GeometryCollection members and Z/M
members raise `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`; collecting them is a missing capability.

The output owns complete WKB storage. It remains readable after release of
the members, offsets and context handle. Consumers retain their own family
capabilities: collection assembly does not grant an algorithm over a
GeometryCollection. A collection's validity is unchecked; valid individual
polygons do not imply a valid MultiPolygon.

The call blocks until all borrowed device spans have retired. Offsets are
aligned Uint64 device memory with exactly `group_count + 1` entries, start at
zero, never decrease and end at the member row count. Descriptor violations
raise `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`. The members and the output carry one UNIFORM
SRID: a `PER_VALUE` output identity raises `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`, and
`PER_VALUE` members or a different output SRID raise `CUGEO_GEOMETRY_CUDA_CRS_MISMATCH`.
The output identity must request unchecked assurance.
Flags and reserved fields are zero. A WKB member count beyond Uint32 or an
allocation that cannot fit raises `CUGEO_GEOMETRY_CUDA_CAPACITY`.

Assembly uses segmented reductions for group presence and family, and parallel
copies of member records. Storage is O(serialized bytes + groups); scratch is
O(groups) plus the normalization
and serialization of the member column. No hull or bounds reduction replaces
observable collection members.

For contiguous native members, sizing, membership failures and output inventory
share one host readback per batch. Assembly then retires the borrowed spans
before returning. Private WKB members first pay their operand normalization;
that normalization owns its evidence readback.

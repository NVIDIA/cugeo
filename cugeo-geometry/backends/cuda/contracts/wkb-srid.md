<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# WKB SRID policy

Device decode, host decode and the device row-state scan select the SRID
through `cugeo_geometry_cuda_wkb_flags` in the existing column descriptor.

By default, a root EWKB SRID must equal `identity.srid`. A record without
one inherits `identity.srid`; with `CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID` it instead has
SRID 0. A differing SRID produces `CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH` and
`CUGEO_GEOMETRY_CUDA_CRS_MISMATCH`.

With `CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID`, every present record uses `identity.srid`,
including zero. This flag takes precedence over `CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID`.
Root EWKB SRID bytes are consumed and overridden. The caller supplies an
already valid geometry identity; the SDK performs no SRID normalization or
coordinate transformation.

Coordinates, dimensions, row order, NULL and EMPTY, family admission,
structural validation and failure priority follow the WKB header contract
in `include/cugeo/geometry/cuda/cuda_interop/wkb.h`. Embedded member SRIDs retain
`CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_SRID` and `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`. Unknown flag bits
fail with `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`.

For rows admitted by the scan, `row_srid` and the report's SRID bounds
use the effective output SRID. This includes full-decode rows later rejected
by the ring or coordinate pass, and states-only rows rejected for ring
closure. The states-only scan does not check coordinate finiteness.

An `SRID_MISMATCH` row reports the record's SRID in `row_srid` (0 for a
record without one under `CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID`) but does not contribute
to the bounds. NULL rows and other structural-scan rejections have row SRID
0 and do not contribute to the bounds. These rejections include MultiPoint
member-coordinate failures in full decode. With no admitted row the bounds
are `INT32_MAX` and `INT32_MIN`. Descriptor and column failures leave
per-row outputs unspecified when `row_statuses_final` is zero.

The calls retain their blocking stream and ownership contracts: device
inputs are ordered after `producer_stream`; decoding returns provider-owned
geometry; the row-state scan returns no geometry. Host decode stages its
inputs on the device and releases that staging before returning.

## Export labels

EWKB export of normalized and `CUGEO_GEOMETRY_CUDA_WKB` storage accepts
`cugeo_geometry_cuda_cuda_geometry_export_desc.effective_srids`, an
optional device Int32 span of `row_count` labels. Entry i labels geometry row
`first_row+i`; it overrides `identity.srid` only in that row's root header.
Zero omits the SRID flag and word; every other Int32 writes its supplied bits.
Both blocking and stream-ordered calls use the labels. The SDK performs no
normalization or coordinate transformation. NULL geometry
reads no label. A nullable label must already have made its geometry NULL.

A null pointer with zero bytes retains the uniform identity. A present span
requires exactly `row_count*4` bytes, four-byte alignment and EWKB encoding.
With zero rows an aligned nonnull pointer with zero bytes is also accepted
and unread. Descriptor errors return `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`; device ownership
follows the existing device-span checks. Blocking inputs must be ready before
the call and remain borrowed through return; stream-ordered inputs use the
caller's stream and remain borrowed through export completion. The exported
EWKB schema carries no uniform CRS metadata. Output release and accounting
follow the geometry-export descriptor's existing contract.

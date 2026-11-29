<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Raster CRS contract

cugeo-raster reexports the immutable, unhashable `cugeo.proj.CRS` class.
Default native builds use cugeo-proj for CRS interpretation without CUDA.
The writer validates complete definitions before encoding EPSG GeoKeys.
Coordinate-operation inputs normalize through `CRS.from_user_input` and carry
complete WKT2_2019 definitions to native planning. Parsing a CRS does not
promise that an operation or residency can execute it.

## Shared authority

cugeo-raster depends on cugeo-proj, which depends on PROJ. Raster calls
cugeo-proj's public interfaces and makes no direct PROJ calls. The
[shared CRS contract](../../cugeo-proj/docs/crs-contract.md) owns construction,
inspection, export, equality, lifetime and typed interpretation failures.
Calls that query one CRS value, including writer preparation and comparisons,
require caller serialization. Copied immutable metadata can be read concurrently.

`cugeo.raster.crs.CRS is cugeo.raster.CRS is cugeo.proj.CRS`. Raster defines no competing descriptor,
parser, kind override or EPSG-range classification. The combined Python
installation requires NumPy 2 and the cugeo-proj Python package. Native CRS
interpretation is available in default builds, independently of CUDA. System
PROJ/database provisioning follows cugeo-proj's packaging contract. Native
loading uses the same cugeo-proj authority as its Python class; raster does not
bundle another native copy with a separate loader/database selection.

## Raster boundaries

| Boundary | Required mapping |
| --- | --- |
| Dataset metadata and ordinary `crs` | Canonical CRS for an interpretable definition; `None` only for absent CRS |
| SAFE grid metadata and RPC grid proposals | Canonical CRS derived from the native producer's complete CRS definition |
| Write profile | Normalize admitted user inputs through `CRS.from_user_input`, then apply native writer admission |
| Reprojection, RPC grid and orthorectification CRS inputs | Normalize once through `CRS.from_user_input`, then transport complete WKT2_2019; native planning owns operation admission |
| Native metadata unavailable or unsupported | Explicit typed failure when interpretation is requested; no invented CRS or conversion to absence |

Metadata adapters use a complete native definition when present. An authoritative
stored EPSG identifier can be resolved through cugeo-proj, but a container's
declared kind never overrides the resolved CRS kind. Contradictory stored
kind/code metadata follows GDAL's independently qualified interpretation;
no contradiction may make the public object classify a geographic CRS as
projected. A user-defined GeoKey record that
the native reader cannot express as a complete CRS remains unsupported; its
citation is not assumed to be WKT.

An absent CRS and a valid local/engineering CRS are different states. Reader
diagnostics retain raw native metadata and support status; the ordinary CRS
property does not conceal unsupported georeferencing as `None`. Reading pixels
does not itself grant georeferencing capability. CRS values already returned
remain usable after reader closure.

Raster execution uses traditional X/Y order: easting/longitude then
northing/latitude, with units determined by the admitted native operation.
That execution mapping does not mutate the CRS's declared authority axes or
make axis-order variants equal. Grid affine coefficients and pixel-corner
conventions retain their separate owners. No CRS method reorders pixel arrays
or changes coordinate values.

## Writer and operation admission

The existing GeoTIFF/COG writer represents geographic or projected EPSG CRSs
whose code fits a nonzero, non-user-defined uint16. Shared parsing does not
expand that representation. Before choosing GeoTIFF model type or CRS keys,
native validation resolves the definition through cugeo-proj and verifies
equivalence to the full EPSG definition it intends to serialize. A confidence
match or a horizontal predicate alone is insufficient. For geographic CRSs this
format-specific comparison permits traditional raster X/Y axis mapping: it
uses PROJ's equivalent-except-geographic-axis-order criterion. OGC:CRS84 can
therefore serialize with EPSG:4326 geographic keys, matching GDAL's raster
convention, while the two CRS values remain unequal under public axis-aware
equality. No datum, dimension or component difference is ignored.
Geographic 3D, vertical,
compound, bound or custom definitions that lose meaning through the existing
keys receive `UNSUPPORTED` before publication. Existing destinations remain
unchanged on failure. Other formats retain their existing native restrictions.

Geographic EPSG:6318 requires geographic model type and GeographicTypeGeoKey;
projected EPSG:32631 requires projected model type and ProjectedCSTypeGeoKey.
Neither the Python argument nor a native kind/code descriptor may authorize
incorrect keys. Rust, C and C++ callers pass through the same native validation.

Reprojection accepts complete two-dimensional geographic or projected CRSs,
including equivalent catalog WKT and existing non-EPSG projection profiles.
Native planning validates both complete values before an identity bypass.
Nonidentity execution uses cugeo-proj's existing supported profiles and their
parameter, unit, datum, domain and runtime requirements. A different datum,
unit, dimension or component is never replaced with an authority candidate.
Valid unavailable meanings receive `UNSUPPORTED`; malformed definitions remain
invalid. Unavailable operations never trigger a CPU retry.

Terrain and destination grids own their complete definitions. Orthometric
terrain supplies a complete geographic-horizontal plus metre-vertical compound
CRS to the existing 3D resolver, together with the explicit resource directory
and supplied or absent observation epoch. The native CRS service inspects its
horizontal component for terrain lookup. The explicit compound declaration
retains the file workflow's horizontal override. Orthometric terrain requires
degree angular units and the Greenwich prime meridian. Projected orthometric
terrain remains unsupported; destination grids may use a supported projected
CRS through the destination-to-terrain coordinate operation.
Terrain height units, vertical reference and strict
contributor rules are independent of the CRS input protocol.

The ordinary and reusable Python boundaries accept canonical values, EPSG
integers, strings, mappings and foreign `to_wkt()` values through the same
normalizer. A foreign method is called once; its exceptions propagate. Python
keeps encoded definitions alive through native creation, and native plans own
their definitions afterward. CUDA enqueue reuses retained native plans and
keeps coordinates on the device. RPC proposals return the canonical complete destination CRS
and preserve their fixed-height envelope and automatic UTM policy.

Direct calls to the shared Python CRS interface raise cugeo-proj's exception
types. When interpretation occurs inside a raster native call, the raster
boundary uses its existing code mapping instead:

| cugeo-proj interpretation result | Raster native code | Python exception from raster native call |
| --- | --- | --- |
| `INVALID_ARGUMENT`, `INVALID_CRS` | `INVALID_ARGUMENT` (1) | `CRSError` at an established CRS boundary; otherwise `CugeoRasterError`, code 1 |
| `UNSUPPORTED`, `MISSING_RESOURCE`, `PROJ_VERSION_REQUIRED` | `UNSUPPORTED` (2) | Raster `UnsupportedError`, code 2 |
| `PROJ_ERROR`, including unavailable database | `IO_ERROR` (4) | `CugeoRasterError`, code 4 |
| `BUFFER_ERROR` | `BUFFER_ERROR` (3) | `CugeoRasterError`, code 3 |
| `OUT_OF_MEMORY` | `RESOURCE_LIMIT` (8) | `ResourceLimitError`, code 8 |
| Unexpected internal failure | `INTERNAL_ERROR` (255) | `CugeoRasterError`, code 255 |

Well-formed stored authority codes that the database cannot resolve retain
their raw facts and raise raster `UnsupportedError`, code 2. JP2 and SAFE
metadata defer interpretation failures until `.crs` access, using the same
raster exception classes and codes; they retain no exception traceback.

Malformed stored CRS definitions belong to the raster metadata boundary and
use raster code 1. They do not become shared `InvalidCrsError` after that
mapping. Python never reconstructs a cugeo-proj subtype from raster error
message text. Unsupported metadata/serialization has the missing-capability
class. Existing CUDA and other operation/resource errors keep their owning
mapping; adapters dispatch on codes, never messages.
Existing operation-specific Python exceptions may refine the table's raster
base classes, while retaining the same native code.

## Compatibility subset

The shared contract's constructor/export matrix is the finite value interface.
Raster adds canonical values at every boundary above, preserves metadata
absence, and leaves execution and writer restrictions explicit. Canonical
values are immutable and unhashable. Foreign Rasterio/pyproj values enter only
through their `to_wkt()` protocol; neither package is a runtime dependency.

Qualification compares the pinned Rasterio CRS behavior separately from the
GDAL 3.8.4 pixel/file oracle and records each GDAL, PROJ and database version.
Semantic round trips do not promise stable WKT text across versions. A design
contract, a parseable CRS and a successful build each establish different facts;
none alone qualifies a raster write or coordinate operation.

---
myst:
  all_links_external: true
---
<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Supported coordinate operations

The registry index below covers the coordinate operations declared by the current registry. Search it by profile ID, source or target CRS, method ID or alias, and direction. A method alias can match several candidates. Select the row for the exact CRS pair and direction. Unsupported scopes remain in the index so that a search can distinguish a declared refusal from an absent match.

The index covers 66 projection profiles across 24 families: 62 supported scopes and four unsupported scopes. It also covers four Helmert profiles, four geocentric profiles, and one frame-composition profile. UTM coverage includes the applicable zones and hemispheres. A family name does not imply support for every CRS pair in that family.

## Reading the index

Each row separates authority area metadata from directional implementation admission bounds. It also identifies the dtype, executor, minimum CUDA PROJ version, implementation scope, numerical target, source artifacts, qualification lanes, and qualification records. A numerical target or an implementation declaration is not itself an accuracy qualification. To determine whether a qualification record applies to a particular build, see [Build capabilities and qualification records](build-capabilities-and-qualification-records.html).

## Look up an operation

For an EPSG:4326 to EPSG:6933 transformation, search for the source and target or for profile `epsg-6933-ellipsoidal-cea`. The profile uses method EPSG:9835 and float64, declares forward and inverse implementations, and requires CUDA PROJ 9.8.0 or later. Check the direction-specific bounds as well as the authority area: forward admission includes latitudes within ±86°, while inverse admission uses the authalic extent and includes numerical checks at the exact poles.

The profile's scope is **implemented-unqualified**. Its row identifies a source artifact manifest, while its qualification lanes and records are empty. Those fields describe the evidence present in the registry. They do not establish an accuracy approval.

## Typed profiles

Typed profiles have their own input and interface fields. Frame composition takes three ordinates. Geocentric profiles use an explicit height or, where the selected promoted profile permits it, supply height zero. Helmert profiles specify a parameter convention and static or dynamic epoch admission. Check these fields for the exact profile and direction. Typed Python Arrow Device entry points reject N-D layout.

The registry is defined in {repo}`operations.json <registry/operations.json>`, and its exported field families are described in {repo}`contract-fields.json <registry/contract-fields.json>`. The generated lookup follows this introduction.

## Separate native features

UTM meridian convergence is a separate C host/CUDA and Rust scalar feature, rather than a projection profile or Python `Transformer` method.

| Field | Contract |
| --- | --- |
| Zone | 1–60 |
| Hemisphere | 0 or 1 |
| Longitude | −180° to 180° |
| Latitude | −80° to 84° |
| Result branch | −180° to 180° |
| Failed output | NaN |
| Comparison tolerance | 1e−7° against PROJ factors |
| CUDA execution | A single prepared WGS84 UTM stage on a caller-owned nondefault stream. Graph capture is permitted. |

See the {repo}`UTM convergence declarations <include/cugeo/proj/convergence.h>` for the interfaces.

The native WGS84 ENU helper is also separate. It prepares a local frame from an origin longitude, latitude, and height, then converts in the local or ECEF direction. Look up the direction and units in the {repo}`local-frame declarations <include/cugeo/proj/local_frame.h>`.

```{include} _generated/operation-registry.md
```

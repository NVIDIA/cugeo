<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Analytic orthorectification fixtures

These tiny fixtures are a redistributable, offline oracle package for the
RPC00B and raster-terrain path. They are not satellite imagery and contain no
personal, customer, location, or third-party source data.

## Provenance and license

- Origin: programmatically specified analytic data created for cuRaster.
- Created: 2026-09-12.
- Generation recipe: the closed-form RPC, grid, pixel, and tiling equations in
  this document; random seed is not applicable because no RNG is used.
- External inputs: none; no download, GDAL output, model output, or copied
  third-party fixture was used.
- License: Apache-2.0, matching the repository `LICENSE`.
- Redistribution: intended to be tracked and redistributed with source and
  binary test packages.
- Immutable byte digests: `SHA256SUMS` in this directory.

The expectations are derived symbolically below, rather than produced by the
cuRaster implementation. GDAL can be used later as an optional additional
external oracle; it is not needed to read or execute these cases.

## RPC fixture format and oracle

Each `.rpc` file is a sparse, human-readable definition of the 92 doubles in
GeoTIFF RPCCoefficientTag order. Unspecified coefficients, `ERR_BIAS`, and
`ERR_RAND` are zero. The ten declared offsets/scales fill tag positions 2--11.
Coefficient keys use this RPC00B term order:

```text
1, L, P, H, LP, LH, PH, L2, P2, H2, LPH,
L3, LP2, LH2, L2P, P3, PH2, L2H, P2H, H3
```

`identity.rpc` defines sample-centre `s = L` and line-centre `r = P`.
`height_sensitive.rpc` defines `s = L + H/4` and `r = P - H/8`.
`cubic_terms.rpc` defines `s = L^3` and `r = P^3`, deliberately isolating the
two easily misplaced cubic coefficients. All normalization offsets are zero
and scales are one. `sensor_expectations.csv` stores the independently reduced
pixel-corner results `(s + 0.5, r + 0.5)`.

## Terrain and end-to-end analytic case

`dem_i16.csv` is a 4 x 3 terrain raster with a relief ramp and one `-9999`
nodata cell. `terrain_bilinear_expectations.csv` uses DEM pixel-corner
coordinates. Bilinear sampling subtracts `0.5`, and every nonzero-weight
contributor must be in coverage and valid. It includes exact centres, interior
averages, a zero-weight edge, strict nodata, and strict coverage failures.

The end-to-end case uses:

- the sparse `ortho_height.rpc` model, with `s = L + H/4` and `r = P`;
- destination size 5 x 4 and destination centre mapping
  `longitude = column`, `latitude = row` (a corner transform of `[-0.5, 1, 0,
  -0.5, 0, 1]`);
- destination and DEM horizontal CRS EPSG:4326;
- the DEM on the same corner transform, sampled bilinearly;
- WGS84 ellipsoidal metres, scale 1, offset 0, nodata `-9999`;
- the 6 x 3 UInt16 source in `source_u16.csv`;
- nearest image sampling and output fill `65535`.

Because destination centres land exactly on DEM centres, relief moves source
columns through `sample-centre = longitude + height/4`, while the line remains
`latitude`. This separate pipeline profile keeps height sensitivity while
preventing row shifts from obscuring the ROI examples.
`ortho_nearest_expectations.csv` records terrain outcome, geometry, selected
source pixel, final value, and public status for every destination pixel.
`ortho_expected_u16.csv` and `ortho_expected_status.csv` are the corresponding
whole-image row-major outputs. Status `1` is outside source and status `4` is a
terrain coverage/nodata failure.

`tile_expectations.csv` partitions the 5 x 4 destination into nominal 3 x 2
tiles, including partial final-column tiles. Each source window is the minimal
clipped image ROI required by pixels expected to sample valid source coverage;
the final tile needs no source pixels. Mosaicking the four tile outputs must be
byte-for-byte identical to the whole output. The whole logical destination
validity bitmap is LSB-first `6f1d00`.

A future orthorectification API test should load `ortho_height.rpc` unchanged,
then compare directly to the stored coordinates, pixels, status, validity, and
windows.

## Manual integrity check

From this directory, run:

```console
sha256sum -c SHA256SUMS
```

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Real Landsat temporal fixture

This directory contains a compact, immutable real-data fixture for temporal
compositing. It is an adapted subset of three Landsat 8 Collection 2 Level-2
Surface Reflectance products over WRS-2 path 047, row 026. The scenes are in
chronological ordinal order and deliberately include clear, fully cloudy, and
snow-heavy observations.

## License and attribution

USGS states that Landsat data are public domain, may be used or redistributed
without restriction, and requests source acknowledgement. The source notice
for every crop in this directory is:

> USGS/NASA Landsat Program

The authoritative policy is
<https://www.usgs.gov/faqs/are-there-any-restrictions-use-or-redistribution-landsat-data>.
The official Collection 2 catalog and the exact STAC item for every scene are
recorded in `SOURCE_MANIFEST.json`. The source assets are mirrored by Microsoft
Planetary Computer only to make anonymous byte-range access reproducible; the
product identity, metadata, license, and source multihashes come from USGS.

## Contents and contract

Each scene contributes a 256 x 256, UInt16, uncompressed tiled crop of red
surface reflectance, near-infrared surface reflectance, and `QA_PIXEL`. Source
pixel windows are intentionally identical rather than map-aligned. The first
scene's source grid begins 1,800 metres east of the latter two, so the fixture
exercises mapped overlap rather than pretending all acquisitions share one
array origin.

The independent oracle aligns the common interior to a 192 x 192 EPSG:32610
grid with GDAL nearest-neighbour warping, then uses NumPy to evaluate the
candidate sequence. A candidate is valid when `QA_PIXEL` bits 0 through 5 are
all zero (not fill, dilated cloud, cirrus, cloud, shadow, or snow) and both
reflectance samples are nonzero. The stored products cover `first_valid`,
`last_valid`, valid-observation count, public status, and scene-ordinal
provenance. No-observation status is 1 and no-provenance is UInt16 65535.

The selected target contains 36,864 pixels: 145 have no valid observation,
24,914 select ordinal 0 for `last_valid`, and 11,805 select ordinal 2. The
fully cloudy ordinal 1 is retained because a real rejected scene is important
for streaming, memory, QA, and provenance tests.

## Reproduction and integrity

Generation requires Python 3, NumPy, and GDAL's Python bindings with GTiff,
VRT, and network support. GDAL is an offline fixture generator/oracle only; it
is not a cugeo-raster dependency or runtime fallback.

```console
python3 scripts/generate_real_temporal_fixtures.py \
  --output /tmp/cugeo-raster-temporal-fixture
(cd /tmp/cugeo-raster-temporal-fixture && \
  sha256sum -c "$OLDPWD/tests/data/temporal_landsat/SHA256SUMS")
(cd tests/data/temporal_landsat && sha256sum -c SHA256SUMS)
```

The committed source crops can also regenerate and read back every derived
oracle without network access. This mode copies those immutable inputs into a
separate output directory; it never uses them as a cugeo-raster runtime fallback.

```console
python3 scripts/generate_real_temporal_fixtures.py \
  --output /tmp/cugeo-raster-temporal-fixture-offline \
  --reuse-source-crops tests/data/temporal_landsat
```

Generation validates status, count, first/last provenance, and no-observation
sentinels before writing, then reopens every oracle and compares its pixels.
Nodata is assigned before block writes so an all-zero valid-provenance tile
cannot be elided and subsequently reinterpreted as nonzero nodata.

The generator requests short-lived anonymous SAS URLs from Planetary Computer.
Neither those tokens nor redirected USGS login URLs are stored. The committed
manifest records unsigned mirror URLs, official USGS URLs, source SHA-512
multihashes, exact source windows, target grid, QA rule, generator version, and
SHA-256 for every adapted artifact.

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

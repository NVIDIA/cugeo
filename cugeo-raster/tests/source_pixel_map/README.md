<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Explicit source-coordinate sampling oracle

The merge-tier `warp` test samples stored pixel-corner coordinates through the
public host affine API. The on-demand source-pixel-map CUDA suite samples the
same coordinates with BIP, BSQ and pitched storage, non-default streams, partial
tiles, status aliasing and release-before-wait. Coordinates are supplied directly;
these checks do not depend on a geolocation inverse or its tolerance.

`scripts/generate_source_pixel_map_oracle.py` writes the encoded source data,
coordinates, expected samples and manifest under `tests/data/source_pixel_map/`.
It compares an exact-rational input-weight model with GDAL 3.8.4 and stores the
GDAL samples. Source alpha encodes the union of the bitmap and any-band nodata,
as required by cugeo-raster's pixel contract. Integer expectations round GDAL's
Float64 result ties to even; Float32 bounds include binary64 accumulation and
normalization plus Float32 conversion. Masks and statuses compare exactly.

From the library directory, regenerate or check the fixtures with:

```console
uv run python scripts/generate_source_pixel_map_oracle.py
uv run python scripts/generate_source_pixel_map_oracle.py --check
cargo test --locked --test warp
```

The existing `tools/test-gpu.sh --source-pixel-map-only` entry runs the CUDA
suite and its memcheck and initcheck qualification.
Use the repository's GPU admission wrapper when running that entry.

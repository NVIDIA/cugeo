<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dataset coordinate reference

`scripts/generate_dataset_coordinates_reference.py` owns `reference.json`.
The synthetic numeric inputs and observations use the repository's Apache-2.0
license. The generator records its SHA-256, all inputs and outputs, Rasterio
1.4.4 and that interpreter's linked GDAL. Native raster fixtures retain their
separate GDAL 3.8.4 pin.

Regenerate or check from the raster uv project, selecting an isolated
Rasterio 1.4.4 interpreter:

```console
uv run python scripts/generate_dataset_coordinates_reference.py --reference-python /path/to/reference/python
uv run python scripts/generate_dataset_coordinates_reference.py --reference-python /path/to/reference/python --check
```

The merge-tier `python_tests.test_dataset_coordinates` suite checks input
completeness and generator identity offline, then exercises the public reader
against every observation. Test inputs encode GeoTIFF matrices independently
of cuGeo's affine adapter. Computed coordinates use absolute tolerance
`1e-12`; indexes are exact. Empty inputs assert shape and dtype explicitly.
Analytic cases also check all offsets and full coefficient order. Native
admission, unavailable-affine cases and Python integer results beyond int64
follow the dataset contract rather than Rasterio's broader admission or
fixed-width default rounding.

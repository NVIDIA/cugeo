<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dataset mask fixtures

`oracles.json` records GDAL 3.8.4 GTiff source pixels, band mask bytes,
mask flags, color interpretations and directory facts. Pixel planes in
`pixels_hex` are little-endian bytes in band order; `"NaN"` denotes a NaN
nodata declaration. Mask flags are GDAL's numeric bit flags. The directory
records name image and mask associations, bit depth, compression and block
geometry. `native.h` and `native.rs` contain generated mask, dataset-mask and
flag arrays from the same independent observations for native consumers.
The one-bit cases include none, LZW, Deflate and LSB-first storage for all three
codecs. Multi-block 37×23 masks use 16×16 tiles or five-row strips, exercising
row padding and partial edge blocks with each codec. A sidecar's directories
are recorded separately.

`dataset_mask` comes from Rasterio 1.3.10 linked to GDAL 3.8.4. The dataset
combination rules are checked against the source band masks independently of
that wrapper. Rasterio 1.4.4 defines the contract's ordinary fill behavior;
these fixtures do not record that wrapper's fill results.

From the raster directory, verify source data and the dataset-mask model with
GDAL 3.8.4 and NumPy available to Python:

```console
uv run --no-project --python /usr/bin/python3 -m unittest -v python_tests.test_dataset_mask_fixtures
```

The optional full regeneration check needs a separate Python environment with
Rasterio 1.3.10 linked to GDAL 3.8.4. Set
`CUGEO_RASTERIO_MASK_PYTHON` to its interpreter to run that check as part of
the test; without it the test reports a skip. To regenerate all artifacts,
run `scripts/generate_dataset_mask_fixtures.py --rasterio-python <python>`
with the GDAL reference interpreter. Add `--check` to compare without writing.

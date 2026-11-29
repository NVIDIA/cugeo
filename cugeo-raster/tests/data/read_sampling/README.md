<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scalar TIFF sampling fixtures

[`SOURCE_MANIFEST.json`](SOURCE_MANIFEST.json) records the encoded sources.
From the raster directory, regenerate them with
`uv run python scripts/generate_read_sampling_reference.py`, or append
`--check` to verify an unchanged generation. Generation requires Rasterio
1.4.4 linked to GDAL 3.8.4, matching osgeo GDAL 3.8.4, and Affine 3.0.1.
The offline consumers require neither Rasterio nor GDAL. The companion
`reference.json` retains complete synthetic inputs, rational center maps,
pixels, geometric coverage, donor ROIs and ordinary GTiff read observations.
`manifest.json` additionally checks the generator and the complete file set.

The independent oracle combines GDAL Warp with exact rational point sampling.
Bilinear validity is an any-band union encoded as alpha. Integer conversion
uses ties to even; Float32 and Float64 absolute tolerances are respectively
2e-5 and 1e-10, with zero relative tolerance. Legacy integer bilinear reductions
use the documented point sampler; wider Warp reduction outputs remain separate
observations. Ordinary Rasterio boundless placement, bilinear half ties and
whole-source singleton conventions can differ, as documented in the
[window](../../../docs/window-contract.md) and [pixel](../../../docs/pixel-contract.md)
contracts. These fixtures establish no unrestricted RasterIO filter or mask
equivalence.

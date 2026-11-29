---
myst:
  all_links_external: true
---
<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Qualify a new decoder or storage route

Qualification connects a support claim to controlled inputs, comparisons and refusals for a specific build and route. Choose the probe that tests the claim you need to make.

## Choose the probe for the support claim

| Claim | Required controls | Evidence to retain |
| --- | --- | --- |
| JPEG2000 component decoding | Select the SDK or wheel and record its linkage. Compare decoded samples with controls and check negative release statuses. | Build and input identities, sample comparisons, expected refusals and the report. |
| Sentinel-2 physical geometry | Use a controlled manifest and independently validated physical evidence, and check units and registration. | Manifest, independent evidence, comparisons and any control refinements. The core capability still reports `qualified=false`. |
| TIFF GDS transfer | Use the dedicated transfer probe with its required input and configuration. | Exact test input, configuration, route restrictions and probe result. |

## Work through JPEG2000 component decoding

From a checkout containing {repo}`cugeo-raster/tools/qualify-jpeg2000-components.py`, run the component qualification probe. It requires the public release wheel, its installed SDK and an explicit CUDA toolkit. Set these variables to the paths for your build and the directory where you want to retain the output.

```{code-block} bash
:class: docs-illustrative-paths-and-placeholders-supplied-by-the-reader

SDK_PREFIX="$HOME/cugeo-sdk"
SDK_WHEEL="$HOME/wheels/cugeo_raster.whl"
CUDA_ROOT="/usr/local/cuda"
OUTPUT_DIRECTORY="$HOME/qualification/jpeg2000"

python3 cugeo-raster/tools/qualify-jpeg2000-components.py \
  --sdk-prefix "$SDK_PREFIX" \
  --sdk-wheel "$SDK_WHEEL" \
  --cuda-root "$CUDA_ROOT" \
  --output "$OUTPUT_DIRECTORY"
```

The probe generates controlled fixtures and compares decoded samples with their oracle data. It also exercises negative cases, including a release callback failure. Check a sample comparison and an expected release refusal in the result report against the same build and fixture identities. Retain the identity and result reports, compiler log and fixture manifests, including the selected SDK or wheel identity and linkage.

## Check the scope of other routes

For Sentinel-2 physical geometry, document any refinement of the controls beside the result and keep the core capability’s `qualified=false` status with it.

For TIFF GDS, use the dedicated {repo}`transfer probe <cugeo-raster/tools/qualify-tiff-gds.py>`. A successful ordinary TIFF read establishes file readability. It does not establish the GDS transfer route.

## Record the scope of the result

Identify the precise build, dependencies, inputs, configuration and route covered by the evidence.

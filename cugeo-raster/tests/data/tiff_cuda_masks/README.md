<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# TIFF CUDA mask source fixtures

The generator records original pixels and per-band byte validity from GDAL
3.8.4. External shared and per-band masks use independent none/LZW/Deflate
storage in strips and tiles. Their UInt16 C3 uncompressed image pixels include
zero nodata; explicit masks override it, including a valid zero-valued sample
and invalid nonzero samples. Gray-alpha and RGBA sources include UInt8/UInt16
intermediate alpha on each codec. Sizes cross block boundaries and have odd
physical edges.

`oracles.json` stores source-dtype little-endian pixel planes, byte mask
planes, flags and GDAL image metadata. Dataset validity follows an independent
combination model over the observed masks: a shared mask passes through,
otherwise a Red-leading four-band image uses band four, otherwise logical OR
normalizes to 0/255. These source observations establish no ordinary fill,
CUDA codec admission, runtime or performance qualification.

From the raster directory, regenerate with the installed GDAL 3.8.4 reference:

```console
uv run --no-project --python /usr/bin/python3 python scripts/generate_tiff_cuda_mask_fixtures.py
uv run --no-project --python /usr/bin/python3 python scripts/generate_tiff_cuda_mask_fixtures.py --check
uv run --no-project --python /usr/bin/python3 python -m unittest python_tests.test_tiff_cuda_mask_fixtures -v
```

`SOURCE_MANIFEST.json` hashes encoded images, sidecars, oracle, generator and
license. The merge-tier test verifies every recorded source and regeneration,
and deliberately corrupts original samples, validity and encoded mask bytes.
Real device consumers must compare pixels and masks separately and report any
unqualified source/codec row as incomplete.

An uncompressed little-endian UInt16 C3 all-valid input qualifies the ordinary
mask path together with its existing native image decoder. The byte/alpha
source fixtures do not imply image or mask codec eligibility.

An additional UInt16 C3 input contains an uncompressed internal one-bit mask,
with odd row widths and several strips. The generator constructs its two TIFF
directories and packed rows; GDAL independently reopens the pixels, validity,
flags and physical mask storage. Explicit validity overrides zero nodata.
The native retained-preparation tests use it for the separate GPU unpack stage,
without claiming ordinary pixel/mask composition or SDK mask decoding.
A matching admitted image with a Deflate internal one-bit mask establishes
the separate pre-submission capability refusal and untouched-output case.

Equal-layout replacement inputs contain different samples in every band.
The retained SDK binding tests compare the original UInt16 C3 strip pixels
and internal masks separately after replacement or unlink, then exercise
pooled rebind, a truncated-file failure, retry and descriptor release/reuse.
A UInt16 C1 tiled Deflate/predictor-2 pair checks the other admitted direct
pixel profile with full and cropped reads. These checks establish source
identity for those profiles; they add no mask codec admission.

Separate-plane external masks cover both strips and tiles. GDAL independently
records integer and fractional nearest crops with resized masks and source
pixels in `nearest_probes`. An equal-layout image/sidecar replacement pair has
different pixel and byte-mask values. Native device tests use these inputs
for the external NONE stage, including intermediate values, source retention,
resource budgets, failed reads and partial row-copy failure. Compressed byte
storage and ordinary reader integration need their own qualification.

A larger LSB-first internal mask occupies one 129-row strip with an odd row
width. Its image uses three-row strips; both block shapes are observed directly
by GDAL without logical strip splitting. Tight device and pinned arenas make
its stored bit bytes distinct from host decoder bit-reversal workspace in
exact-budget qualification. The generated oracle stores every mask byte.

Two external shared-byte fixtures have native image overviews. One also has a
matching mask overview; the other retains only the base mask. GDAL observes
both selected-resolution pixel arrays and mask-grid samples. Base-image probes
open with `OVERVIEW_LEVEL=NONE` so automatic GDAL overview selection cannot
replace the explicitly selected source domain. The ordinary CUDA tests compare
selected IFD pixels, masks and dataset presentation against these arrays.

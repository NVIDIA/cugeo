<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Tiled UInt16 C1 Deflate fixtures

First-party deterministic images for tiled, contiguous, BlackIsZero UInt16 C1
Deflate reads: the scalar/prepared direct nvTIFF cell and the batched nvCOMP
Deflate reader. They contain no third-party data.

Regenerate the images, the GDAL window hashes in `oracle_windows_v1.json`, and
`SOURCE_MANIFEST.json` with GDAL 3.8.4:

```console
python3 scripts/generate_nvtiff_c1_fixtures.py
```

The set includes 16- and 256-pixel tiles with partial edge tiles, a
Compression=32946 tag variant, a tile with zeroed compressed bytes, a BigTIFF
with 64 x 32 tiles, and predictor-1, LZW, and MinIsWhite images. The
predictor-1 and BigTIFF images are outside the nvTIFF cell but inside the
nvCOMP reader's.

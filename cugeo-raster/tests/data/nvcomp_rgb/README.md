<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Raw UInt8 RGB Deflate TIFF inputs

`SOURCE_MANIFEST.json` records first-party analytic source pixels, pinned GDAL
3.8.4 GTiff reads, actual TIFF tags, metadata, raw BIP selection bytes and
SHA-256 hashes. The images and arrays are generated under the repository's
Apache-2.0 license. They contain no third-party imagery.

Use an existing uv environment with NumPy 1.26 and importable GDAL 3.8.4
Python bindings. If GDAL is installed outside that environment, expose its
bindings through `PYTHONPATH`. The linked libtiff version is recorded as
generation provenance; the checker verifies each frozen file against its
recorded SHA-256 and compares decoded pixels and TIFF tags while allowing
Deflate bytes and physical offsets to differ. From the repository root,
regenerate or check the closed set offline:

```console
UV_OFFLINE=1 uv run --project cugeo-raster --no-sync --offline python cugeo-raster/scripts/generate_nvcomp_rgb_fixtures.py
UV_OFFLINE=1 uv run --project cugeo-raster --no-sync --offline python cugeo-raster/scripts/generate_nvcomp_rgb_fixtures.py --check
```

The positive inputs include predictor 1 and 2, classic TIFF and BigTIFF,
Compression 8 and 32946, and a stored overview whose selected window crosses
the physical tile boundary. A single sparse image has a readable disjoint
window and a window touching a zero-offset tile. Capability-gap inputs are
separate from corrupt tile inputs. The manifest's mixed batch names existing
UInt16 C1 and new RGB inputs with independently decoded destination bytes.

These are CPU-generated inputs and oracles. The current nvCOMP reader accepts
UInt16 C1 only; this corpus does not qualify UInt8 RGB GPU reads.

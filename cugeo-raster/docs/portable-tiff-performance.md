<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Portable compressed-TIFF performance

These are development measurements of cugeo-raster's native host LZW/Deflate
TIFF decode (owned parser plus `weezl`/`miniz_oxide`, no GDAL or libtiff at
runtime), recorded 2026-09-17. They are not a release benchmark.

## Representative corpus

Four classic-TIFF UInt16 C3 fixtures, generated with GDAL 3.8.4 from a
deterministic integer hash of x, y, and band:

| Lane | Geometry | Compression | Organization | Endian | Predictor |
| --- | ---: | --- | --- | --- | ---: |
| `lzw-strip-256-be-p1` | 256×256 | LZW | strip 256×32 | big | 1 |
| `lzw-tile-1024-le-p2` | 1024×1024 | LZW | tile 256×256 | little | 2 |
| `deflate-strip-1024-be-p2` | 1024×1024 | Deflate | strip 1024×32 | big | 2 |
| `deflate-tile-2048-le-p2` | 2048×2048 | Deflate | tile 256×256 | little | 2 |

## Results

Each lane ran twice on one host, with five cold samples, five excluded
warmups, and 30 warm samples. The OS page cache was hot and the cugeo-raster
source cache disabled.

Warm caller-visible medians were stable across the two runs:

| Lane | Run 1 median | Run 2 median | Decoded MiB/s range |
| --- | ---: | ---: | ---: |
| LZW strip 256 | 1.738 ms | 1.717 ms | 215.8–218.4 |
| LZW tile 1024 | 28.758 ms | 28.095 ms | 208.6–213.6 |
| Deflate strip 1024 | 5.794 ms | 5.774 ms | 1035.5–1039.1 |
| Deflate tile 2048 | 14.645 ms | 14.451 ms | 1638.8–1660.8 |

These are measurements of different compressed byte streams and block shapes,
not a codec-versus-codec speed comparison. No external performance comparator,
speedup, recommended-route, or automatic-routing claim is made.

## Memory

No host-device transfers occur. The exact minimum retained budgets are
963,953 bytes for the 256 LZW strip, 14,944,390 bytes for the 1024 LZW tile,
12,644,608 bytes for the 1024 Deflate strip, and 50,411,584 bytes for the
2048 Deflate tile. Each lane runs at its minimum and rejects one byte below it
before writing the caller's destination.

## Scope and limits

The measurements cover only these LZW/Deflate portable host cells. Compressed
BigTIFF, other scalar types or band counts, predictor 3, other codecs, remote
storage, device decode, and zero-copy/GDS are outside them.

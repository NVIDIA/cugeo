<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# F1 frozen codec corpus

This directory is the compact, checked-in half of the F1 GeoTIFF/JPEG2000
corpus. `SOURCE_MANIFEST.json` is closed by `f1-corpus-v1.schema.json` and by
the stricter semantic checker in `tools/check-f1-corpus.py`.

The bytes are first-party deterministic test data under the repository's
Apache-2.0 license. They were produced with seed `20260917` by
`scripts/generate_f1_corpus.py` using Python 3.12.3, NumPy 1.26.4, GDAL 3.8.4,
GTiff backed by libtiff 4.5.1, and explicitly selected JP2OpenJPEG. GDAL is an
offline fixture/oracle tool only; it is not a cugeo-raster runtime backend,
fallback, package dependency, or shipped artifact.

The compact positive matrix covers:

- classic TIFF and BigTIFF, little/big endian, strip/tile,
  contiguous/separate planar configuration, UInt8 C1/C3/C4, UInt16 C1/C3/C4,
  Float32 C1, none/LZW/Deflate, and predictors 1/2/3;
- JP2 and raw J2K, reversible UInt8/UInt16 C1/C3/C4, five progression orders,
  multiple physical tiles/code blocks/resolutions, plus one explicitly
  tolerance-qualified irreversible lane; and
- full, odd, edge, physical-boundary-crossing, explicit TIFF overview, and
  explicit JPEG2000 resolution selections.

Every lossless selection stores exact native-band, little-endian BIP bytes
decoded through the required GDAL driver. A separately evaluated first-party
coordinate formula must produce the same SHA-256, so a self-consistent driver
or artifact substitution does not pass unnoticed. Metadata expectations keep
transform/CRS, area/point, nodata, scale/offset, color interpretation, mask
flags, and native band order separate from pixels; none are silently applied.
The lossy lanes store both the source reference and driver-decoded oracle.
The checker recomputes and enforces their frozen maximum-absolute,
full-scale-relative, and PSNR budgets rather than accepting declared numbers
or claiming byte equality.

Three additional GeoTIFF fixtures probe ZSTD, PackBits, and JPEG as
`qualified-candidate` evidence, not required portable support. The pinned
GTiff/libtiff toolchain does not advertise `COMPRESS=JPEG2000`; that exact
generator blocker is closed in the manifest and no substitute or fabricated
TIFF-JPEG2000 fixture is used.

Negative cases cover TIFF/JPEG2000 truncation, corrupt TIFF byte counts,
unsupported TIFF compression, malformed JP2 boxes, signed/mixed-precision/
mixed-dimension/subsampled JPEG2000 components, and out-of-bounds selection.
Each mutation records its exact source and byte offsets with before/after
values (or its exact truncation boundary). Each case names an open/parse/plan
failure and requires the destination to remain unchanged.

The scalable half is described by
`benchmarks/data/f1-scalable-corpus-v1.json`. Its six generated artifacts
(small/medium/large for both formats) live under the ignored
`benchmarks/data/generated/f1-corpus-v1/` tree. Exact artifact hashes,
structure, recipe/options, tool identity, and compact centered 32-square,
edge 48-square, and odd 33x47 oracle windows are tracked here. The separately
frozen access contract still requires 256/512/1024 and odd 513x769 workloads.
JPEG2000's large lane is explicitly a 4096
product-native equivalent; it crosses 64 physical 512-square tiles and does
not imply an 8192 fixture was measured.

Regenerate on the pinned toolchain:

```console
python3 scripts/generate_f1_corpus.py --compact --scalable
python3 tools/check-f1-corpus.py --require-scalable-artifacts
```

Regeneration deliberately does **not** update the immutable review anchors in
`tools/check-f1-corpus.py`. A byte, recipe, metadata, failure contract, scale
classification, selection, or hash change must make the checker fail with an
`immutable ... review anchor drift` error. To accept an intentional corpus
change, a reviewer must inspect every regenerated artifact/oracle and manifest
diff, rerun the pinned GDAL oracle comparison plus the offline adversarial
tests, compute `semantic_digest()` for both complete documents and every
per-ID record, and edit `CANONICAL_DOCUMENT_DIGESTS`,
`COMPACT_CASE_DIGESTS`, and `SCALABLE_LANE_DIGESTS` by hand in a separately
reviewable checker diff. Never add anchor output to the generator or copy new
digests before reviewing the bytes and semantics they authorize.

Verify from a source checkout without GDAL, a network, a GPU, or generated
large artifacts (the development-only `jsonschema` module is required):

```console
python3 tools/check-f1-corpus.py
python3 -m unittest -v python_tests.test_f1_corpus
```

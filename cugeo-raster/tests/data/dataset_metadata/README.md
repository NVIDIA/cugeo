<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Embedded metadata fixtures

These synthetic first-party fixtures use the repository's Apache-2.0 license.
`scripts/generate_dataset_metadata.py` owns every fixture, the manifest,
digests and catalog text snapshots. It encodes compact TIFF directories
directly and uses GDAL 3.8.4 with OpenJPEG 2.5.0 for JP2. Expected metadata
comes from GDAL's GTiff and JP2OpenJPEG drivers with PAM disabled. No pixels
are decoded during catalog comparison. Catalog text uses UTF-8 hex, `~` for
an empty string and `-` for a missing key or text value.

Rust, C++ and Python compare the same `.catalog.txt` expectations, including
band descriptions and units. `oracle.json` retains provenance, fixture and
snapshot hashes, negative outcomes and deliberate-divergence annotations.
Geotransforms and per-image/band numeric scale and offset arrays remain in
that manifest because the catalog snapshots do not contain them. Python
renders native records to the snapshot format without importing expected
catalog values from the generator.

The merge-tier Rust, C/C++ and Python inspection tests compare domain order,
raw and decoded strings, dataset/band scope, empty and absent values,
duplicate keys and descriptions, roles, Unicode, XML escaping, source
directories and rotated/missing georeferencing. XML tests include raw and
structured domains, namespaces, comments, CDATA and mixed content. Numeric
role duplicates and malformed XML/text retain the native contract's I/O-error
classification; the manifest records GDAL's observation separately. Invalid
sample associations retain explicit unsupported facts. Opaque JP2 UUID data
keeps discovery unavailable. Raw text fixtures include GDAL-written NUL-terminated
JP2 metadata, opaque XML/XMP, non-UTF-8 bytes and multi-string TIFF text.
Case and punctuation fixtures check domain identity, XML storage and GDAL's
native item order. JPEG/sub-byte TIFF and JP2 coding override expectations are
explicit `native_divergence` annotations, never selected by a fixture filename.
COG overviews check that layout belongs only to the main image.

JP2 catalog cases retain listed empty domains and a queryable empty default
domain, and distinguish groups inside one metadata box from first-box authority.
Nested structured catalogs do not consume top-level catalog authority, in
either box order or with ordinary and GML association labels.
Multiline XML cases pin GDAL's text, attribute, comment, processing-instruction,
and mixed-content serialization directly; expected payloads are never handwritten.
Literal attribute whitespace, namespace declarations and text after structural
children retain GDAL's source decoding and indentation behavior.
Text-piece cases pin empty CDATA content and leading-whitespace trimming of
each character-data run around CDATA in structured text.
Formatting variants share `jp2_xml_formatting.jp2` with a distinct XML domain
for each input. Source-level association, authority and malformed/error cases
retain separate containers.

`native_divergence` records the native unsupported classification where GDAL
ignores a semantic association or retains bytes outside the Unicode catalog.
The snapshots retain the independent catalog expectations with these stated
native classifications; the manifest retains the noncatalog observations.
Catalog snapshots include domain availability. Deep XML
crash controls construct input in subprocesses with core dumps disabled; raw
XML remains opaque, while structured parsing enforces resource limits.

Regenerate or verify from the raster directory using its uv project:

```console
uv run python scripts/generate_dataset_metadata.py
uv run python scripts/generate_dataset_metadata.py --check
```

The generator requires GDAL 3.8.4 Python bindings and OpenJPEG 2.5.0. It
removes obsolete files only when the previous manifest owns them
and their hashes still match; it preserves the README and unlisted user files.
The `--check` command rejects missing, changed or unexpected corpus files.
Checked-in fixtures and native metadata comparisons require no NVIDIA codec,
CUDA context, GPU transfer or external data. Codec execution qualification is
separate from these metadata-only comparisons.

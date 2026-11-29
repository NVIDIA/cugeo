<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Synthetic Sentinel-2 SAFE band fixtures

These first-party fixtures combine deterministic single-component UInt16 JP2
images with synthetic SAFE metadata. Some tests also write abbreviated product
and tile XML for parser cases.

Regenerate the images, their `.u16` pixel oracles, and `SOURCE_MANIFEST.json`
with GDAL 3.8.4:

```console
python3 scripts/generate_sentinel2_safe_fixtures.py
```

`band_10m`, `band_20m`, and `band_60m` are 12 x 6, 6 x 3, and 2 x 1 pixel
grids in EPSG:32619 with a GeoJP2 origin of (300000, 4700040).
`band_10m_plain` has the 10 m grid but no embedded georeference.

`SCHEMA_VALID` contains compact L1C and L2A products for each pinned ESA
schema version. Each product has three sample grids and one of three spectral
list variants: full, B02 only, or omitted. L2A also references B02 at multiple
stored resolutions. The validation covers the complete product and tile XML.
All values and imagery are synthetic, and optional previews and masks are
outside the schema check.

`L1B_SYNTHETIC` is a first-party standalone PSD15 granule, including its own
metadata XML and manifest. Its 13 bands have unsigned 13-bit samples and three
codec resolution levels. The nominal 10/20/60 classes are independently specified
as 1568 x 48, 784 x 24 and 261 x 8. Samples include 4096, 7001 and 8191 with no
source saturation semantics. Each full/reduced `.u16` oracle comes from GDAL
3.8.4 JP2OpenJPEG; the wide, short grids expose both internal reductions to
that reference without large fixture files. No authentic metadata or imagery
is redistributed here. `l1b_B10_12bit` and `l1b_B10_16bit` are valid unsigned
261 x 8 JP2s without georeferencing; they isolate selected-band precision
rejection from shape rejection. `l1b_class_TEST.xml` and `l1b_class_T3ST.xml`
exercise the PSD file-class grammar. `L1B_SOURCE_METADATA.tsv` records the
complete source text expected by native and public metadata tests.

## Prepare the ESA schemas

Get the four exact Product Specification Document (PSD) PDFs from the ESA
document index. The attachments stay external under the ESA terms.
[Sentinel-2 documents](https://sentiwiki.copernicus.eu/web/s2-documents),
[ESA SentiWiki terms](https://sentiwiki.copernicus.eu/web/terms-and-conditions).

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Save each PDF outside the checkout as `PSD-<version>.pdf`. Compare both the
PDF and its extracted schema ZIP with the pinned SHA-256 values.

| Resource | SHA-256 |
| --- | --- |
| PSD-14.9.pdf | `3f6456a05d7067b17f695e99173e7a8a9c1dca6fd14522d1b2db087198f991f9` |
| PSD-15.0.pdf | `72424fb2826c4d4f171171a668488cf682484bc5b98be35abb02bb555bdb26db` |
| PSD-15.1.pdf | `4acfc4eb4e7a199f1ebebd41a162b301bd82022ab5746a66ec9432bf9756b80e` |
| PSD-15.2.pdf | `8e7784899565decb9f917e70a8f7c775aee5ebedadf2bfe681f404740b06fcd4` |
| 14.9.zip | `d02c32d70fd3fc7688962b465ff335e858c7de554a35116c780d5bed67ed3c2e` |
| 15.0.zip | `e18d1f56d4eb336ad47cd35610c65684f605c142b7359d9ac4655d20f659cd35` |
| 15.1.zip | `384fa660fa5a35bfab3fb94b9c121fd64833b30d73cf32e3d03e6bc6a750e105` |
| 15.2.zip | `9b52406418a716be141d9db34d1b70c091889dbab44eeaf70ae66d185db91360` |

After verifying the PDFs with `sha256sum`, extract attachment 2 from each
with Poppler's `pdfdetach`.

```bash
ref=/path/to/external/schema
for psd in 14.9 15.0 15.1 15.2; do
  pdfdetach -save 2 -o "$ref/$psd.zip" "$ref/PSD-$psd.pdf"
  sha256sum "$ref/$psd.zip"
done
```

## Verify the L1C and L2A metadata

Use the original ZIPs and an offline uv cache containing xmlschema 3.4.3.
Run from `cugeo-raster/`.

```console
uv run --no-project --offline --with xmlschema==3.4.3 python \
  -m scripts.validate_sentinel2_safe_schema /path/to/external/schema
```

The validator verifies all four ZIP hashes, follows the complete local imports,
and checks the XML against each pinned product and tile schema.
`SAFE_SCHEMA_VALIDATION.json` records the import closure, the explicit L2A
`item2A.xsd` locations for product and tile namespaces, and the XML digests.
Pass `--update` when regenerating the record after an intentional fixture change.
Merge checks compare every generated XML document with its validated digest
using the ordinary fixture manifest verifier.

## Replay the grouped SAFE reference

`SUBDATASETS` holds two compact products with all eight L1C and L2A groups.
Each asset has distinct synthetic samples. The two JPEG 2000 tile shapes let
the recorded windows cross physical tile boundaries. The L2A catalog includes
B02 files at 10, 20 and 60 m, along with the auxiliary members and RGB TCI.

`ORACLE.json` records Rasterio's discovery order, group and band metadata,
and the shapes and digests of full, windowed and repeated-index reads.
The raw samples use band-major order and little-endian encoding. Separate
source digests preserve each JP2's original sample dtype before group widening.
Path probes record the reference's behavior on relative and absolute XML,
spaces and colons, the SAFE directory, a missing source and malformed XML.

Use Rasterio 1.4.4 built from source and linked to GDAL 3.8.4. The capture
used the GDAL 3.8.4 Ubuntu build with OpenJPEG 2.5.0. Its build information
is recorded with the samples. Replay checks the installed reference versions
and build information, then compares the packet byte for byte.
`--reference-sources` checks the SHA-256 hashes of two separately downloaded
upstream source files for provenance.
[Rasterio _base.pyx](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/_base.pyx),
[GDAL SENTINEL2 driver](https://github.com/OSGeo/gdal/blob/v3.8.4/frmts/sentinel2/sentinel2dataset.cpp).

```console
python -m scripts.generate_sentinel2_safe_fixtures --check-subdatasets \
  --reference-sources /path/to/_base.pyx /path/to/sentinel2dataset.cpp
```

Use `--subdatasets` to regenerate the reference packet under the same
environment. The fixture manifest verifier checks the recorded bytes
without importing Rasterio.

## Verify the L1B metadata

Unzip the verified `15.2.zip` and `15.1.zip` to `"$ref/15.2"` and
`"$ref/15.1"`, respectively. Use xmlschema 3.4.3 from the offline uv cache.

```console
uv run --no-project --offline --with xmlschema==3.4.3 python \
  scripts/validate_sentinel2_l1b_schema.py /path/to/external/schema --update
```

The external directory contains `15.2/S2-PDGS-CS-DI-PSD-V15.2_Schema` and the
corresponding `15.1` directory. `L1B_SCHEMA_VALIDATION.json` pins every imported
XSD and the exact primary and file-class-variant XML digests. Omitting `--update` checks
those pins against a fresh local-only validation. Schema bundles are external
resources; host tests need neither those resources, xmlschema nor CUDA.
Missing validation resources fail the validation command. Changed XML or missing
proof fails the ordinary manifest check. An unrelated generator or image edit
requires manifest regeneration, but unchanged XML digests retain their schema
proof without fetching schemas or binding validity to the generator source.

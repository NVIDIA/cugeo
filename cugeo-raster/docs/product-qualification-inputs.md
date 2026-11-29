<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Product qualification inputs

This document records the external data selected for the product
workflows. The byte contract is
[`benchmarks/data/product-qualification-inputs-v1.json`](../benchmarks/data/product-qualification-inputs-v1.json),
and [`scripts/product_fixture_acquisition.py`](../scripts/product_fixture_acquisition.py)
authenticates it without GDAL, Rasterio, or a network connection after
download.

Large third-party products are not repository fixtures. They belong in the
ignored `benchmarks/data/generated/product-qualification-inputs-v1/` directory
or in an explicit `CUGEO_RASTER_PRODUCT_DATA_DIR`. A successful acquisition does
not itself qualify a codec, an orthorectification route, or a product claim.
External regression inputs can likewise be cached as plain files under
ignored `benchmarks/data/generated/`; the focused checks below use those
local bytes and do not re-download them.

## Disposition

| Input | State | Product use |
| --- | --- | --- |
| Sentinel-2B L2A `S2B_MSIL2A_20200624T104629_N0500_R051_T31UDQ_20230507T071809.SAFE` | Ready as an external qualification input; exact bytes, product/tile identity, license, and notice are pinned | Native and reduced-resolution single-band JPEG2000 decode |
| Sentinel-2A L2A `S2A_MSIL2A_20260918T155701_N0512_R054_T18TWL_20260918T235909.SAFE` | Complete external SAFE with 95 files verified against the pinned corpus manifest | Stored spectral bands, 10 m, 20 m and 60 m groups, and TCI reference inputs |
| Sentinel-2A L1C `S2A_MSIL1C_20260918T155701_N0512_R054_T18TWL_20260918T224310.SAFE` | Complete external SAFE with all 66 files authenticated | Complete numeric groups and TCI |
| Sentinel-2A L1C `S2A_MSIL1C_20260912T153711_N0512_R111_T19TCG_20260912T204527.SAFE` | Ready as an external local qualification input; the local ZIP matches the authoritative ESA-origin CDSE catalog object's exact name, size, and MD5, and its SHA-256 and complete SAFE checksum inventory are pinned | Native and reduced-resolution B02 JPEG2000 decode against the actual L1C delivery profile |
| Sentinel-2B L1B detector D06, sensing 2026-09-15, baseline 05.12 | External local verification input; the original XML, manifest.safe and all 13 analytical images are required | Standalone granule raw-band qualification input; acquisition does not establish native or device correctness |

## Download availability

| Packet | Download supported by this guide |
| --- | --- |
| 31UDQ L2A slice | Public mirror URLs pinned in the contract; use `--download` below |
| T19TCG L1C archive | Public CDSE catalog and authenticated download endpoint below; supply the downloaded ZIP to `--verify-only` |
| T18TWL L2A complete SAFE and JSON inventory | No public download of the pinned packet is provided; verify an existing local copy |
| T18TWL L1C complete SAFE | No public download of the pinned bytes is provided; verify an existing local copy, including `manifest.safe` |
| D06 L1B granule and JSON inventory | No public download of the pinned packet is provided; verify an existing local copy |

For the three local-only packets, a matching product name alone is insufficient.
Supply the exact manifest and members pinned by the tracked contract. The
commands below authenticate them offline; they do not acquire missing files.

## Complete Sentinel-2 L2A New York input

Supply the original compact SAFE
`S2A_MSIL2A_20260918T155701_N0512_R054_T18TWL_20260918T235909.SAFE`
and the byte-pinned JSON inventory described below. The inventory covers all
95 files and 1,180,990,671 bytes, including product and tile XML, spectral bands,
TCI, AOT, WVP, SCL, and cloud and snow probability rasters. The source notice is
`Copernicus Sentinel data 2026` under the
[Copernicus Sentinel data licence](https://cds.climate.copernicus.eu/licences/ec-sentinel).
No public download of this pinned packet is provided.

Set `INPUTS` to a local directory containing `manifest.json` and the complete
SAFE directory side by side. Authenticate the packet offline from `cugeo-raster`:

```console
INPUTS=/absolute/path/to/l2a-inputs
uv run --no-sync --offline python scripts/product_fixture_acquisition.py \
  --verify-only --dataset sentinel2.l2a-s2a-t18twl-20260918-n0512 \
  --asset corpus-manifest --local-file "$INPUTS/manifest.json"
```

The JSON inventory must match the tracked asset's exact size and SHA-256.
The verifier then checks every required member's path, size and SHA-256.
A different inventory cannot authorize replacement files. Verification needs
only these local bytes and the tracked contract.

For qualification of this input, pass `--corpus-manifest` so the band
qualifier verifies every retained file before comparing metadata and pixels.
Use a cugeo-raster native library built with nvJPEG2000 and a Python
environment with the GDAL 3.8.4 bindings, NumPy and CuPy. Set
`UV_PROJECT_ENVIRONMENT` to that environment and `CUGEO_RASTER_LIBRARY` to
the native library before running the command.
The qualifier checks that the product and manifest remain unchanged through
the comparisons.

```console
../cugeo-geometry/tools/gpu_run -- \
  uv run --offline --no-sync python tools/qualify-sentinel2-safe.py \
  "$INPUTS/S2A_MSIL2A_20260918T155701_N0512_R054_T18TWL_20260918T235909.SAFE" \
  --corpus-manifest "$INPUTS/manifest.json" --conversion-memory-budget-bytes 1073741824 \
  --band B02:10 --band B05:20 --band B8A:20 --band B01:60
```

Use `--subdatasets` for the complete numeric and true-color groups. This
mode requires Rasterio 1.4.4 built from source against GDAL 3.8.4 and the
GDAL 3.8.4 Python bindings. Make both available to the Python environment
used for this command. The qualifier compares all group
metadata and pixels, repeats selected channels into padded output, and
reopens native typed and canonical identifiers after catalog close. The
qualifier uses a 2 GiB device pool and a 64 MiB pinned pool for every
group read.

```console
CUGEO_RASTER_LIBRARY=/absolute/path/to/nvjpeg2k/libcugeo_raster.so PYTHONPATH=. \
  ../cugeo-geometry/tools/gpu_run -- \
  uv run --offline --no-sync python tools/qualify-sentinel2-safe.py \
  "$INPUTS/S2A_MSIL2A_20260918T155701_N0512_R054_T18TWL_20260918T235909.SAFE" \
  --subdatasets --corpus-manifest "$INPUTS/manifest.json" --output /absolute/path/to/l2a-groups.json
```

The original T18TWL L2A input passed all four groups, with 4, 11, 7 and 3
bands at 10 m, 20 m, 60 m and TCI. The run compared 1,199,335,091 samples
across full planes, full-band windows, repeated indexed batches and
typed reopen batches. It also verified discovery order, metadata, padded
caller output and lifetime across catalog and reader close. It used
Rasterio 1.4.4 linked to GDAL 3.8.4, L40S, nvJPEG2000 0.12.0.58, a 2 GiB
decoder device pool and a 64 MiB pinned pool. The native library SHA-256
was `e83c0639d61384b3c875480eaef4911ad9a44978b21d613eb0fb22e83a6f194f`.

## Complete Sentinel-2 L1C New York input

Supply the complete original
`S2A_MSIL1C_20260918T155701_N0512_R054_T18TWL_20260918T224310.SAFE`
directory. The Level-1C SAFE_COMPACT product carries the notice
`Copernicus Sentinel data 2026` under the
[Copernicus Sentinel data licence](https://cds.climate.copernicus.eu/licences/ec-sentinel).
No public download of these pinned bytes is provided. From `cugeo-raster`,
set `INPUTS` to the directory containing the complete SAFE.

The qualifier authenticates all 66 files and 827,258,483 bytes before comparing
metadata and pixels. It uses the ESA manifest's SHA3-256 values for 59 payloads
and pinned SHA-256 hashes for the six files outside that manifest.

```console
INPUTS=/absolute/path/to/l1c-inputs
L1C_SCENE=S2A_MSIL1C_20260918T155701_N0512_R054_T18TWL_20260918T224310.SAFE
uv run --no-sync --offline python scripts/product_fixture_acquisition.py \
  --verify-only --dataset sentinel2.l1c-s2a-t18twl-20260918-n0512 \
  --asset esa-safe-manifest --local-file "$INPUTS/$L1C_SCENE/manifest.safe"
CUGEO_RASTER_LIBRARY=/absolute/path/to/nvjpeg2k/libcugeo_raster.so PYTHONPATH=. \
  ../cugeo-geometry/tools/gpu_run -- \
  uv run --offline --no-sync python tools/qualify-sentinel2-safe.py \
  "$INPUTS/$L1C_SCENE" --subdatasets \
  --corpus-manifest "$INPUTS/$L1C_SCENE/manifest.safe" \
  --output /absolute/path/to/l1c-groups.json
```

The authenticated T18TWL L1C input passed all four groups. The 10 m, 20 m,
60 m and TCI groups had 4, 6, 3 and 3 bands. All 1,035,195,620 samples from
full planes, windows, repeated indexed batches and typed reopen batches
matched Rasterio 1.4.4 linked to GDAL 3.8.4. The run used an L40S and
nvJPEG2000 0.12.0.58. The native library SHA-256 was
`e83c0639d61384b3c875480eaef4911ad9a44978b21d613eb0fb22e83a6f194f`.

The T19TCG archive remains pinned for the separate single-band qualification.

## Qualify standalone auxiliary assets

Use `--assets` in place of `--subdatasets` in either local-input command to
compare each stored auxiliary JP2 directly. L2A covers TCI at 10, 20 and 60 m
and SCL, CLD, SNW, AOT and WVP at 20 and 60 m. L1C covers TCI at 10 m. The
report records full and padded window comparisons, the native tile grid,
declared calibration and scene class facts, and the typed rejection of
fractional windows.

The authenticated T18TWL L2A product passed all 13 asset and resolution
pairs. The comparison checked 629,684,761 samples from full planes and
padded windows against their stored JP2s. The qualifier opened the readers
before closing the catalog and checked that every fractional window returned
code 2 with its destination unchanged. The run used Rasterio 1.4.4 linked to
GDAL 3.8.4, L40S, and nvJPEG2000 0.12.0.58. The native library SHA-256 was
`e83c0639d61384b3c875480eaef4911ad9a44978b21d613eb0fb22e83a6f194f`.

The authenticated T18TWL L1C 10 m TCI matched all 361,695,657 samples from
full RGB planes and a padded window against GDAL 3.8.4 JP2OpenJPEG. It passed
the same catalog lifetime and fractional-window checks on the same build.


## Sentinel-2 L2A public qualification slice

The selected product is a real Copernicus Sentinel-2B Level-2A product, not a
generated approximation of a product-sized image. Earth Search reports the
tile as 100% data coverage with 0.000733% cloud and the original product mirror
provides the JP2 bytes directly.

The acquisition slice contains:

- B02 at 10 m: 10,980 by 10,980, one unsigned 15-bit component in `UInt16`,
  reversible 5x3 JPEG2000, LRCP, one layer, five resolution levels;
- B05 at 20 m: 5,490 by 5,490 with the same sample and codestream profile;
- B01 at 60 m: 1,830 by 1,830 with the same sample and codestream profile;
- tile and product XML plus `productInfo.json`, which bind those files to the
  exact SAFE product, tile, datastrip, CRS, grid, radiometry, and acquisition;
  and
- the exact Copernicus legal-notice PDF.

B02 is the required native/reduced lane. Discard levels 1 through 4 produce
5,490 square, 2,745 square, 1,373 square, and 687 square reference grids. B05
and B01 preserve actual 20 m and 60 m product profiles; they are not substitutes
for codestream resolution selection from B02.

The raw decode contract preserves digital numbers. Product metadata declares
nodata DN 0, a BOA quantification value of 10,000, and BOA additive offset
-1,000. Scale, offset, nodata, and the B02/B05/B01 spectral meanings remain
metadata unless a later operation explicitly requests their application.

Copernicus Sentinel data are free, full, and open under the pinned legal
notice. Adapted results must carry:

> Contains modified Copernicus Sentinel data 2020

The source bytes are redistributable subject to those terms, but the selected
slice is about 159 MB and remains external by repository policy.

## Acquisition and offline verification

From `cugeo-raster`, validate the tracked contract without reading external data:

```console
uv run --no-sync --offline python scripts/product_fixture_acquisition.py --check-contract
uv run --no-sync --offline python scripts/product_fixture_acquisition.py --list
```

Acquire the complete Sentinel slice to the ignored default directory:

```console
uv run --no-sync python scripts/product_fixture_acquisition.py \
  --download \
  --dataset sentinel2.l2a-s2b-31udq-20200624-n0500
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Authenticate already acquired bytes without network access:

```console
uv run --no-sync --offline python scripts/product_fixture_acquisition.py \
  --verify-only \
  --dataset sentinel2.l2a-s2b-31udq-20200624-n0500
```

`--asset b02-10m-jp2` limits either operation to one named asset.
`--output-dir PATH` or `CUGEO_RASTER_PRODUCT_DATA_DIR=PATH` selects another external
location. The verifier checks size, SHA-256, optional MD5/S3 ETag identity, and
any pinned SIZ/COD structure using a bounded native Python JP2 parser. It
does not decode pixels or make a qualification claim.

In the manifest, `qualification_eligible: true` means only that the source
input packet is authenticated and ready to feed the qualification work named
by its claim boundary. It does not qualify a cugeo-raster route, decoded pixels,
performance, or an installed product workflow.

The JSON emitted by `--list`, `--verify-only`, and `--download` calls this
`source_input_ready` and carries the full
`source_input_readiness_semantics` string alongside it. Consumers must not
interpret that field as route or workflow qualification. `--list` also emits
the versioned `verification_receipt_schema`. Each verified asset has a
`verification_io` receipt containing the exact `temporary_snapshot_bytes`,
`source_passes: 1`, `temporary_snapshot_storage` set to
`private-unlinked-tempfile`, `temporary_snapshot_directory_policy` set to
`TMPDIR-or-system-default`, and `archive_extracted: false`. No temporary path
is reported. Each asset record from `--list` exposes the same policy and an
`expected_temporary_snapshot_bytes` value equal to the declared asset size.
That field is a capacity forecast for the asset itself. A materialized product
also verifies each required member, with a separate snapshot and receipt per
member. `--list` reads only the tracked contract and creates no snapshot.

The exact HTTP objects are a public mirror of the registry's
`s3://sentinel-s2-l2a` bucket. The product/tile metadata and content hashes are
the reproducibility anchors; a later catalog reindex cannot silently change
the accepted bytes.

## Prepare and authenticate the L1B granule offline

Supply standalone granule
`S2B_OPER_MSI_L1B_GR_2BPS_20260915T222237_S20260915T190402_D06_N05.12`
and its byte-pinned JSON inventory. The inventory is 84,261 bytes with SHA-256
`8652ce5d071cb8afc0ce44b229ce07199d654021b33c683d478ddd97c6ec386b`.
The authenticated manifest retains all 36 original member identities, sizes
and SHA-256 digests, totaling 26,532,155 bytes, including separate quality masks
and metadata. The required notice is `Copernicus Sentinel data 2026` under the
[Copernicus Sentinel data licence](https://cds.climate.copernicus.eu/licences/ec-sentinel).

Set `INPUTS` to a local directory containing `manifest.json` and the granule
directory side by side. No public download of this pinned packet is provided.

```console
INPUTS=/absolute/path/to/l1b-inputs
```

From `cugeo-raster`, authenticate the materialized packet without network,
GDAL, schema tools, CUDA or a native build:

```console
uv run --no-sync --offline python scripts/product_fixture_acquisition.py \
  --verify-only --dataset sentinel2.l1b-s2b-d06-20260915-n0512 \
  --asset corpus-manifest --local-file "$INPUTS/manifest.json"
```

The `--local-file` option selects the JSON inventory. Its product
directory must be adjacent to that file. The checker authenticates the
manifest against the tracked size and digest before interpreting its inventory;
a replacement manifest cannot authorize replacement imagery. It then checks
every path in `materialized_product.required_members`: the original granule
XML, `manifest.safe` and B01 through B12 plus B8A analytical images. Each member must be a
regular file with the original size and SHA-256. Unmaterialized LFS pointers,
missing members, changed bytes, unsafe paths and symlinks fail with exit 1.
`--download` refuses this local-only asset; fetching is always explicit.

The JSON receipt distinguishes `inventory_records` and
`inventory_payload_bytes` for the complete authenticated provenance from
`required_members` and `verified_payload_bytes` for the files actually checked.
The required set includes `manifest.safe` because the native catalog reads its
spectral references. It excludes quality masks, auxiliary schemas and datastrip data;
the referenced datastrip payload is absent. Those files are unnecessary for
raw-band reading and decoding qualification. Source imagery and schemas stay
external, and no source bytes are modified.

The source manifest records a user-provided POSIX TAR of 26,603,520 bytes,
SHA-256 `4bf614db07b480d54f7fa88044e6b14485ca339a8282f630da89159e82f12d3b`.
No public source URL was supplied. That archive digest is retained provenance;
the TAR is unavailable for redownload or rehashing here.

The original granule XML is 5,046 bytes, SHA-256
`54a3543f82899de5444ce30fcddd4035576d140f111a093a63acff8f063dd427`.
Independent preparation validated these exact XML bytes with xmlschema 3.4.3
against complete local PSD15.2 and PSD15.1 import closures. Both root L1B XSDs
have SHA-256 `fb97d1fe3bceaeb95ed93405ef3ca217f4c6611b71e3dc8af6a37ed1158db0bb`;
their complete closures differ. The checker does no schema validation or pixel
decoding. Neither schema validity nor acquisition establishes cuGeo raw-reader
or device qualification.

### Qualify the original L1B raw bands

Select a native library built with `nvjpeg2k` and a Python environment with
GDAL 3.8.4, NumPy and CuPy. Set `UV_PROJECT_ENVIRONMENT` to that environment
and use private `UV_CACHE_DIR`, `CUPY_CACHE_DIR` and `CUDA_CACHE_PATH` directories.
From `cugeo-raster`, run the ordinary reader qualifier through GPU admission:

```console
GRANULE="$INPUTS/S2B_OPER_MSI_L1B_GR_2BPS_20260915T222237_S20260915T190402_D06_N05.12"
CUGEO_RASTER_LIBRARY=/absolute/path/to/selected/libcugeo_raster.so PYTHONPATH=. \
  ../cugeo-geometry/tools/gpu_run -- \
  uv run --no-sync --offline python tools/qualify-sentinel2-safe.py "$GRANULE" \
  --corpus-manifest "$INPUTS/manifest.json" --output /absolute/path/to/l1b-result.json
```

The original granule XML is also a valid positional entry point. L1B defaults
select all 13 physical analytical bands, including B8A and B10. The qualifier
uses the existing acquisition owner and tracked trust pin before interpreting
the corpus inventory or comparing pixels. `--band BAND[:METRES]` selects an
explicit subset; a subset result does not establish all-band qualification.

JP2OpenJPEG supplies decoded samples, unsigned UInt16 storage and 13-bit
precision. Original XML supplies the three independent dimensions and source
identity, footprint, angles and POINT interpretation. GDAL's L1B catalog must
agree on applicable metadata, matching physical `BANDNAME` rather than RGB
position. Expected components come from authenticated physical-band member
identities; native descriptors must match those paths. The same independent
component supplies full, window, reduced, refreshed and retained-reader
expectations. The catalog's four footprint GCPs are outside the public map geometry
interface. No GCP becomes an affine, metric pixel spacing or calibration.
Native affine, CRS, Q, source offset, effective conversion and special codes
remain absent; numeric convenience scales and offsets remain 1 and 0.

The authenticated S2B/D06/PB05.12 packet passes 88 exact device comparisons,
totaling 49,247,566 UInt16 pixels: full images, odd windows, all 36 GDAL-exposed
reductions, windows after refresh and windows from all 13 readers retained
after catalog closure. Full, reduced, refreshed and retained reads check
padded caller output on a non-default stream. The selected debug `nvjpeg2k`
artifact has SHA-256
`7c2578c34f52e4dad89c56dcd80f83be71449b153c1eeca24e2a2231a88a6fa8`.
It uses Rust 1.85.1, CUDA toolkit 13.4.92 and nvJPEG2000 0.11.0.51 on NVIDIA
L40S with driver 615.71.10; the comparator is GDAL 3.8.4 JP2OpenJPEG with
Python 3.12.3 and CuPy 14.2.0 (CUDA runtime 13.2).

The 10/20/60 nominal classes use original width-by-height records
2552 by 2304, 1276 by 1152 and 425 by 384. No grid is inferred from another.
The qualified reduction levels are 1–3 for the 10/20 classes and 1–2 for
the 60 class. GDAL 3.8.4's
[overview size limit](https://github.com/OSGeo/gdal/blob/v3.8.4/frmts/opjlike/jp2opjlikedataset.cpp)
does not expose native level 3 for B01/B09/B10. The report lists these levels
under `unreferenced_native_levels`; they are unqualified. Original full-band
samples peak at 3709. The separate compact fixtures exercise values through
8191; authentic 13-bit storage does not imply authentic high-bit sample coverage.

Each read records its exact pixel count and shape alongside its execution
receipt. The report retains the authentication receipt, source/library hashes,
oracle/backend identities, source facts and GCP boundary. Empty evidence and
missing required comparisons fail. Missing optional product, corpus or device
resources print `SKIP` and exit 77. Present corrupt input, digest/identity
errors, missing required GDAL evidence or mismatched metadata/pixels exit 1.
This qualification establishes raw reading and decoding for this packet;
it does not establish sensor geolocation, radiance/reflectance conversion,
quality-mask decoding, mosaics or broader profile coverage.

## Sentinel-2 L1C local SAFE qualification archive

The second real Sentinel input is the complete 728,358,807-byte compact SAFE
archive
`S2A_MSIL1C_20260912T153711_N0512_R111_T19TCG_20260912T204527.SAFE.zip`.
It remains outside the repository. The supplied archive has SHA-256
`613f32927914f13e922c8e4b256e684b4b1da77b0e3414036cf15fc7793fcde3`
and MD5 `9dedc6ac4376145896457341adfa57c6`.

The authoritative Copernicus Data Space Ecosystem catalog resolves that exact
SAFE name to ESA-origin product UUID
`5c799cec-427d-4537-ad35-b015e30bca66`. On 2026-09-18 its
[catalog record](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(5c799cec-427d-4537-ad35-b015e30bca66)?$expand=Attributes)
reported the same 728,358,807-byte content length and MD5, along with the exact
tile, datastrip, acquisition, orbit, baseline, and product-level identity found
inside the archive. Its cloud-cover attribute is rounded to 3.186240257995%,
while the archive metadata records 3.18624025799516%. The matching name, size,
and catalog checksum bind the local bytes to that official product even though
the user's original download receipt is unavailable.

The source can be reacquired through CDSE's documented authenticated product
download endpoint. It requires a bearer token and is intentionally not wired
to the repository downloader:

`https://download.dataspace.copernicus.eu/odata/v1/Products(5c799cec-427d-4537-ad35-b015e30bca66)/$value`

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

This L1C packet supplements rather than replaces the separately pinned L2A
profile. Success against one processing level cannot be reported as
qualification of the other.

The native SAFE catalog opens the complete unpacked product: L1C, baseline
05.12, EPSG:32619, and 13 referenced spectral bands. B02 (10 m), B05 and B8A
(20 m), and B01 and B10 (60 m) open with 15-bit samples, the tile-metadata
grids, nodata 0, scale 0.0001, and offset -0.1. Each JP2's GMLJP2 georeference
agrees exactly with the tile metadata. A partial extraction holding only the
product XML, tile XML, and B02 reports the other 12 bands in
`missing_spectral_assets`. The opt-in checks are:

```console
CUGEO_RASTER_L1C_SAFE_DIRECTORY=/path/to/complete-product.SAFE \
CUGEO_RASTER_L1C_PARTIAL_SAFE_DIRECTORY=/path/to/partial-product.SAFE \
  python3 -m unittest -v python_tests.test_sentinel2_safe
```

`tools/qualify-sentinel2-safe.py` qualifies explicit band/stored-resolution
pairs using the `osgeo` bindings for GDAL 3.8.4. Repeat `--band BAND[:METRES]`
to choose pairs in request order, for example `--band B02:10 --band B02:20`
on an L2A product that references both files. A name without metres must
identify exactly one catalogued representation. Missing, ambiguous and
uncatalogued selections fail; the tool never substitutes another stored grid.

Without `--band`, L1C selects B02:10, B05:20, B8A:20, B01:60 and B10:60.
L2A selects B02:10, B05:20, B8A:20 and B01:60. An unavailable default prevents
a passing qualification.

The independent references serve different comparisons:

- GDAL JP2OpenJPEG opens the exact selected component for pixels, dimensions
  and sample type. Embedded georeferencing supplies geometry when present.
- Without embedded georeferencing, GDAL's SAFE dataset at the selected stored
  resolution supplies geometry. The tool first requires complete tile-grid
  evidence for that resolution; GDAL's default origin alone cannot qualify it.
- Product XML establishes product-wide radiometry and the selected image
  reference's applicability to the requested representation. The physical
  band's source-offset state and numeric value come from that XML. GDAL's
  SAFE view of the same physical band at native resolution must agree with
  its quantification and source-offset tags; special values are also compared
  with GDAL. Native-resolution pixels and geometry do not grade another
  stored representation.

An absent offset is a source state established from the product XML; GDAL
must also omit its offset tag. An explicit `Not applicable` entry must match
GDAL's literal tag. Both states can pass metadata comparison with no effective
conversion. For numeric source offset A and finite positive quantification Q,
the independent arithmetic model establishes the joint pair `(1/Q, A/Q)` only
when both coefficients are finite. Otherwise no conversion is available, and
the finite source values remain intact. GDAL/Rasterio identity defaults do not
establish calibration. The [source radiometry contract](sentinel2-safe-contract.md#source-radiometry-and-effective-conversion)
defines this distinction.

Each band report records `band`, `resolution_metres`, the component path and
SHA-256, and `gdal_metadata`. Its `surfaces` identify the component, geometry
and radiometry sources, including the radiometry reference pair and
applicability evidence. `gdal_metadata.source_offset_state` records `NUMERIC`,
`NOT_APPLICABLE` or `ABSENT`; `gdal_metadata.add_offset` is numeric only for `NUMERIC`,
otherwise JSON `null`. `gdal_metadata.conversion` contains finite `scale` and
`offset` together, or JSON `null` when conversion is unavailable. Source
state/value, source tags and conversion are compared separately. Surface
statuses distinguish `checked`, `unavailable` and `failed`; missing required
independent comparison evidence prevents overall success. An absent source
offset is distinct from unavailable comparison evidence. The report's
`identity.gdal` records the pinned GDAL version. Group reports also record
the Rasterio version and its linked GDAL build.

Each band is read into a caller-owned CuPy array on a non-default stream:
a full read into a pitched destination, an odd window, every GDAL-exposed
codestream reduction, a window after refresh, a clipped window and a Float32
window. The tool checks exact device results, no fallback or decoded-pixel
host round trip, and no hidden copies in the raw reads. A nonfinite window
must raise before changing the destination. Every selected reader retains its
asset after the catalog closes. The Float32 comparison uses the tool's
1 GiB read budget unless the command supplies another limit.

The recorded five-band L1C and isolated feature-wheel comparisons used an
earlier metadata path through Rasterio GDAL 3.12.4. They do not establish a
pass for the current GDAL 3.8.4 split-reference qualifier. Generated modern
L1C and L2A host tests exercise selection and metadata comparison without
device reads; they do not establish GPU or authentic-product qualification.
The original T18TWL L2A baseline 05.12 scene passed 40 comparisons of
307,093,210 samples against GDAL 3.8.4 on L40S with nvJPEG2000 0.12.0.58.
The four stored bands were B02 at 10 m, B05 and B8A at 20 m, and B01 at
60 m. Comparisons cover the full grid, in-bounds and clipped windows,
16 GDAL-exposed reductions, refresh, and reads after catalog close. The
Float32 window used a caller-supplied 1 GiB read budget. Raw reads used
the default budget. The run authenticated all 95 corpus members and used
CuPy 14.2.0, CUDA runtime API 13020, and driver API 13050. The loaded native
library's SHA-256 was
`476b986acbe05b81a3d1e1c6c6f8e5f58816b8283eaca8810ae7a2c5ef8b15f7`.

`tools/test-jpeg2000-feature-wheel.sh` invokes the qualifier when
`CUGEO_RASTER_L1C_SAFE_DIRECTORY` is set. Its runtime Python needs NumPy,
CuPy and the `osgeo` bindings for GDAL 3.8.4, plus a cugeo-raster build with
the admitted JPEG2000 device backend. These are requirements of the external
qualification environment, not additional runtime dependencies of the
cugeo-raster wheel. Without external data the script still builds and installs
the wheel and checks device reads of the checked-in synthetic SAFE.

Run GPU qualification through the repository's admission workflow described
in [GPU admission](../../cugeo-geometry/tools/AGENTS.md). For example, from
the raster directory:

```console
../cugeo-geometry/tools/gpu_run -- \
  uv run --no-sync python tools/qualify-sentinel2-safe.py /path/to/complete-product.SAFE \
  --band B02:10 --band B05:20 --output sentinel2-safe.json
```

The offline audit establishes all of the following without committing the
archive:

- all 66 stored ZIP entries pass CRC validation;
- the 59 payloads named by `manifest.safe`, totaling 728,125,449 bytes, match
  their declared sizes and SHA3-256 checksums;
- the remaining six presentation/schema members are pinned as the exact
  allowed set outside the SAFE checksum table;
- product and tile metadata identify Sentinel-2A MSI Level-1C, baseline 05.12,
  relative orbit 111, tile 19TCG, WGS 84 / UTM zone 19N, and 3.18624025799516%
  cloud; and
- B02 is 96,062,271 bytes with SHA-256
  `20cc8b4a5a81f91f83fdf2e1ed2acec1e27b18401bb38229c244ad3c71304ac0`.
  Its codestream is one unsigned 15-bit component, 10,980 square, tiled 1,024
  square, LRCP, one layer, five resolution levels, and reversible 5x3.

Authenticate a user-supplied copy at any local path with:

```console
uv run --no-sync --offline python scripts/product_fixture_acquisition.py \
  --verify-only \
  --dataset sentinel2.l1c-s2a-19tcg-20260912-n0512 \
  --asset safe-archive \
  --local-file /path/to/S2A_MSIL1C_20260912T153711_N0512_R111_T19TCG_20260912T204527.SAFE.zip
```

The verifier rejects symlinked path components and non-regular inputs. It reads
the source once into a private, unlinked regular-file snapshot while
authenticating the outer SHA-256 and catalog MD5, then checks the selected
metadata/B02 member hashes, B02 structure, complete SAFE SHA3-256 inventory,
and exact unlisted-member set only from those authenticated snapshot bytes.
Verification therefore needs temporary disk space equal to the asset size
(exactly 728,358,807 bytes for this archive), in the system temporary directory
or `TMPDIR`. This is a byte-for-byte temporary copy, not extraction; it is
closed and removed on success and every failure path, and is never copied into
the repository. The verifier never needs or prints CDSE credentials or bearer
tokens.

The archive's INSPIRE metadata says no conditions apply but leaves the
`otherRestrictions` text blank; it is not the license authority. The official
[Copernicus Sentinel Data Legal Notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice)
permits reproduction and distribution. Unmodified distribution requires
`Copernicus Sentinel data 2026`; adapted outputs require
`Contains modified Copernicus Sentinel data 2026`. The large archive remains
external by repository policy despite that permission.

## RPC image and DEM

No real sensor image with an RPC model is a repository fixture or a pinned
input, and the manifest holds no RPC dataset. Analytic RPC fixtures remain the
portable correctness package; the
[real fixture gate](../tests/data/ortho/REAL_FIXTURE_GATE.md) lists what a
real sensor image must establish before it lands.

The terrain side uses two public-domain products:

- a USGS 3DEP 1/3 arc-second tile, whose metadata declares the data public
  domain, NAD83 horizontal coordinates, NAVD88 orthometric metres, nodata, and
  the requirement to describe modifications; and
- the NOAA GEOID18 vertical grid `us_noaa_g2018u0.tif` (SHA-256
  `fa9a407ac7ee3f5a3694008e4bcd09ce9cc250452f0c3b11700a4960340abce2`), which
  the PROJ-data license manifest at commit
  `615a4686e505c705b84f19aa310d4c88e75a2d0e` declares public domain.

`scripts/preprocess_orthometric_dem.py` packages this development-only GEOID18
route for a scene. It verifies caller-supplied SHA-256 hashes
for the 3DEP DEM and GEOID18 grid before GDAL runs, writes an uncompressed
ellipsoidal GeoTIFF compatible with the current native file route, checks at
least three independently supplied height controls, and records input and
output hashes plus GDAL/PROJ versions. For example:

```console
python3 scripts/preprocess_orthometric_dem.py DEM_NAVD88.tif us_noaa_g2018u0.tif \
  /tmp/DEM_ellipsoid.tif --dem-sha256 DEM_SHA256 --geoid-sha256 GEOID_SHA256 \
  --control X1 Y1 H1 TOL1 --control X2 Y2 H2 TOL2 \
  --control X3 Y3 H3 TOL3 --receipt /tmp/dem-conversion.json
```

Control heights must come from an independent source. The NAD83 versus
NAD83(2011) realization assumption is recorded in the receipt. GEOID18 relates NAVD88 to NAD83(2011) ellipsoidal
heights, as specified by [NOAA's GEOID18 technical details](https://www.ngs.noaa.gov/GEOID/GEOID18/geoid18_tech_details.shtml).
The recipe requests EPSG:4979 output but does not record the selected PROJ
frame transformation or prohibit a ballpark operation. Its output checks
establish regression agreement within the supplied tolerances; WGS84 frame
accuracy requires a separate operation and control audit before this recipe
can qualify runtime vertical conversion.

### SpaceNet 4 Atlanta external RPC regression, 2026-09-23

The public SpaceNet 4 nadir-7 WorldView-2 P1BS delivery provides a local
regression source. The original 35,180 by 26,912 UInt16 PAN
TIFF is 1,894,248,023 bytes, SHA-256
`7f690191bc19dcb605ebcd8a53285d2af5fb7907792636ce7b844a191e4a7648`.
Its adjacent original `.RPB` has SHA-256
`bbcb6e799c75d970512d2eebcda71d79db4618768d472ecc9bfbad1b45564a60`.
The TIFF alone has no embedded RPC. GDAL reads all 16 RPC fields from that
sidecar, which ties the regression's RPC model to the uncropped public
product. `scripts/fetch_spacenet_rpc.py` pins the TIFF URL,
length, ETag, and SHA-256 and verifies every downloaded byte range.

An offline GDAL crop at source window `(16710, 12783, 1759, 1345)` has SHA-256
`d2dcbe1064e0b1b5fe773137369787356419561b71505d73ebfb3ee813860f42`.
Its embedded RPC keeps the original coefficients and changes only `SAMP_OFF`
to 879 and `LINE_OFF` to 672; cugeo-raster reads that RPC without a sidecar.
The independent [USGS 3DEP 1/3-arc-second Atlanta tile](https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/historical/n34w085/USGS_13_n34w085_20260326.tif)
is 476,448,190 bytes, SHA-256
`abdb608819746154b11b7d6c9643de4f5b48b5dee1b1cb111d15e6be34e12247`.
Its exact [USGS metadata XML](https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/historical/n34w085/USGS_13_n34w085_20260326.xml)
is 11,679 bytes, SHA-256
`0f3b16b22e94a223943d6ecd29238ca70bbba70d028a6682f45a4a6e1bcb0ffb`;
it declares public-domain status and NAD83/NAVD88 elevations in metres. A
`gdal_translate -projwin -84.55 33.75 -84.25 33.55` crop has SHA-256
`3710476e2005f112a41eef4c906a87618c1c65e7ecc20282598d52daa4521325`.
`scripts/preprocess_orthometric_dem.py` converted it with the GEOID18
grid to an uncompressed ellipsoidal DEM, SHA-256
`5475e725e9bda1dfad21d86f98a23fec8cce690ccaa39e284b63e95343f534d1`.
Three direct source-DEM-plus-geoid numerical checks differed by at most
0.32 m after conversion. They check the conversion sign and scale; they are
not surveyed height controls. The NAD83 realization assumption remains.

An external GDAL RPC warp used bilinear DEM lookup, nearest-neighbour UInt16
image sampling, `RPC_DEM_SRS=EPSG:4979`, no second vertical-datum shift,
and `errorThreshold=0`. It used EPSG:32616 and a 256-square grid with transform
`(741035.4183033155, 0.4735846925666193, 0, 3726276.668412734, 0,
-0.4735846925666193)`. Its raw pixel SHA-256 is
`72dcbab21d3b12cb84be668cb24981d2816f743617c2b5a7bc77ddc772308e67`.
`tools/check-external-rpc-oracle.py` matched all 65,536 pixels exactly on the
native host TIFF orthorectification route, with no fallback. The result receipt
stays outside the repository at `/tmp/cugeo-raster-atlanta-rpc-result.json`.
The new `plan_rpc_grid` also proposed a 605 by 945 EPSG:4326 grid at
0.00001-degree resolution for ellipsoidal heights `[100, 400]` m. All 108
crop-boundary points from GDAL's inverse RPC transformer lay inside its
snapped bounds.
Without caller-specified CRS or resolution, it selected EPSG:32616 from the
RPC center and estimated a roughly 0.47 m output pixel from center image steps.

[SpaceNet describes the collection](https://www.spacenet.ai/off-nadir-building-detection/)
under CC BY-SA 4.0. This evaluation keeps
the TIFF, sidecar, derived crop, DEM, and oracle external. It does not declare
this image redistributable in an Apache-2.0 repository.

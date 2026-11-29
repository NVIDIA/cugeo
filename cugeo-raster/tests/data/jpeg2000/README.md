<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# JPEG2000 qualification fixtures

The three legacy GeoJP2/raw-J2K fixtures are deterministic, lossless derivatives of
`../sentinel2_bgr_10m_1001x1001.tif`. They retain that fixture's Copernicus
terms and required notice:

> Contains modified Copernicus Sentinel data 2020

Those three legacy fixtures were generated with GDAL 3.8.4's explicitly
selected `JP2OpenJPEG` driver (OpenJPEG), not through a cugeo-raster runtime
dependency. All JP2 files
use reversible compression, one quality layer at 100, three resolutions,
`YCC=NO`, GeoJP2 enabled, and GMLJP2 disabled. The three-component fixture
declares RGB solely to produce a consistent JP2 colour box; the stored source
component order is unchanged and cugeo-raster does not attach GIS band meaning.

Generation commands, run at the repository root:

```console
gdal_translate -q -of JP2OpenJPEG -srcwin 7 11 32 24 -b 1 -ot Byte -co CODEC=JP2 -co REVERSIBLE=YES -co QUALITY=100 -co RESOLUTIONS=3 -co YCC=NO -co GeoJP2=YES -co GMLJP2=NO tests/data/sentinel2_bgr_10m_1001x1001.tif tests/data/jpeg2000/geojp2_u8_c1.jp2
gdal_translate -q -of JP2OpenJPEG -srcwin 17 23 40 28 -ot UInt16 -colorinterp red,green,blue -co CODEC=JP2 -co REVERSIBLE=YES -co QUALITY=100 -co RESOLUTIONS=3 -co YCC=NO -co GeoJP2=YES -co GMLJP2=NO tests/data/sentinel2_bgr_10m_1001x1001.tif tests/data/jpeg2000/geojp2_u16_c3.jp2
gdal_translate -q -of JP2OpenJPEG -srcwin 7 11 32 24 -b 1 -ot Byte -co CODEC=J2K -co REVERSIBLE=YES -co QUALITY=100 -co RESOLUTIONS=3 -co YCC=NO tests/data/sentinel2_bgr_10m_1001x1001.tif tests/data/jpeg2000/raw_u8_c1.j2k
```

Each `.oracle.bip` is the JP2OpenJPEG-decoded, tightly packed BIP byte stream.
`UInt16` samples use the generating host's little-endian representation. The
oracle command was `gdal_translate -q -of ENVI -co INTERLEAVE=BIP INPUT
/tmp/NAME.bin`; only the raw `.bin` payload was retained. Raw J2K has no
embedded georeferencing; PAM sidecars created by GDAL were deliberately not
retained.

Expected metadata, structural axes, recipes, source/license provenance,
oracle-driver identity, support classification, and immutable SHA-256 values
are in the versioned [`SOURCE_MANIFEST.json`](SOURCE_MANIFEST.json). The source
paths in each oracle's `producer_revision` identify the captured inputs.
Their SHA-256 values record the captured producer identity. Verify the
fixture bytes and recorded identities offline from the repository root with:

```console
python scripts/fixture_manifest.py --repository-root . \
  tests/data/jpeg2000/SOURCE_MANIFEST.json
```

The source fixture's full provenance and data terms are in
[`../README.md`](../README.md); the shared manifest contract and authoring
rules are in [`../FIXTURE_MANIFEST.md`](../FIXTURE_MANIFEST.md).

## Qualified optional runtime

The 2026-09-16 qualification used the `nvimagecodec` Python extra with
`nvidia-nvimgcodec-cu13==0.9.0.20` and
`nvidia-nvjpeg2k-cu13==0.11.0.51`. The installed extension and runtime files
were respectively
`nvidia/nvimgcodec/extensions/libnvjpeg2k_ext.so.0.9.0` and
`nvidia/nvjpeg2k/lib/libnvjpeg2k.so.0`. nvImageCodec inspection reported
library API version 900 and codec `jpeg2k`. The byte fixture reported sample
format 3, sample type `0x0802`, and precision 8; the three-component UInt16
fixture reported sample format 7, sample type `0x1004`, and precision 16.
Final successful processing status was 1.

The exact runtime rail used an NVIDIA RTX 6000 Ada Generation, driver
580.126.16, CUDA compiler 13.1, and GDAL 3.8.4's explicitly selected
JP2OpenJPEG oracle. `tools/test-jpeg2000.sh` records those identities and all
fixture/oracle hashes on every run. These facts qualify only the checked-in
lossless full-image and ROI lanes; they do not qualify lossy JPEG2000 or other
hardware/runtime combinations.

## JP0 representative qualification corpus

The canonical `SOURCE_MANIFEST.json` extends the original three-file correctness seed
with a deterministic first-party matrix. These new files are generated from a
closed-form integer pattern by the Apache-2.0-licensed cugeo-raster generator and
do not inherit the legacy fixture's Copernicus provenance or notice. The
positive fixture is raw lossless J2K, UInt8 C4, 130 x 98, with 64 x 48
codestream tiles, 16 x 16 code blocks, five
requested resolutions, and RPCL progression. The dimensions deliberately
leave partial edge tiles. The manifest freezes odd, tile/code-block-crossing,
and edge ROIs. Its tightly packed BIP oracle was decoded by GDAL 3.8.4's
explicitly selected `JP2OpenJPEG` driver with no color conversion; GDAL remains
an offline oracle and is not a cugeo-raster runtime dependency or fallback.
The compact 65 x 49 discard-one-resolution BIP oracle is read directly from
JP2OpenJPEG's codestream overview 0. It freezes independent expected bytes for
the still-unimplemented matched candidate resolution-selection probe.

The negative corpus contains complete JP2OpenJPEG-generated signed Int16 and
YCbCr 4:2:0 codestreams. It also contains deterministic mutations for a
corrupt SIZ length, a codestream truncated after its complete SIZ marker,
mixed component precision, and mixed component dimensions. The last two are
header mutations rather than valid complete compressed images: GDAL 3.8.4
cannot generate bands with distinct sample types or raster extents. This
limitation and the exact plan-time rejection evidence are recorded rather than
presented as codec-runtime qualification. Every negative record declares its
expected failure phase and that rejection must precede destination mutation.

Regenerate the compact corpus and canonical records only with the explicit
update switch. Verification invokes the shared offline manifest verifier and
does not require GDAL:

```console
python3 scripts/generate_jpeg2000_qualification.py --update-checked-in
python3 scripts/generate_jpeg2000_qualification.py --verify
```

The generator uses a closed-form integer pixel pattern and no PRNG. The
complete compact JPEG2000 matrix lives in `../f1/`; this older directory is
not the whole format claim. The small, medium, and product-native large
scalable recipes and hashes are in
`../../../benchmarks/data/f1-scalable-corpus-v1.json`; generated sources and
full oracles remain ignored.

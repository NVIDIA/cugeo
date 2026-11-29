<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Raster test data

New codec and geometry fixtures use the versioned
[`fixture-manifest.schema.json`](fixture-manifest.schema.json) contract. The
field guide, authoring rules, offline verification command, and complete
JPEG2000 template are described in
[`FIXTURE_MANIFEST.md`](FIXTURE_MANIFEST.md).

The real temporal-compositing qualification stack is documented separately in
[`temporal_landsat/README.md`](temporal_landsat/README.md). It uses three
traceable USGS Landsat Collection 2 scenes with QA, exact source multihashes,
reproducible crops, and offline GDAL/NumPy oracle outputs. RPC
orthorectification's real-sensor fixture remains gated by the redistribution
review in [`ortho/REAL_FIXTURE_GATE.md`](ortho/REAL_FIXTURE_GATE.md); the
analytic RPC package must not be described as real imagery.

The deterministic lossless JP2/J2K derivatives and their exact JP2OpenJPEG
oracle bytes are documented in [`jpeg2000/README.md`](jpeg2000/README.md).
The deterministic GT1 compressed-TIFF matrix and exact GDAL/libtiff oracle are
described by [`portable_tiff/SOURCE_MANIFEST.json`](portable_tiff/SOURCE_MANIFEST.json)
and reproduced by `experiments/portable-tiff-codec/generate_fixtures.py`.

## `sentinel2_bgr_10m_1001x1001.tif`

This byte-for-byte local fixture is a three-band crop derived from Copernicus
Sentinel-2A imagery. It is intended as the small correctness and CI seed for
cuRaster; larger benchmark inputs are generated from it and are not committed.
The 5.74 MiB TIFF exceeds this repository's 5 MiB per-blob limit, so the TIFF
itself is ignored and must be materialized after cloning:

```console
./scripts/fetch_test_fixture.sh
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

The acquisition script downloads the immutable upstream object and refuses to
publish it at the expected path unless its SHA-256 is exactly the pinned digest
below. Tests remain offline after this one-time acquisition.

### Provenance

- Upstream repository: <https://github.com/mommermi/geotiff_sample>
- Upstream commit: `52e65c3e5529d3c5bc51788cec60dc94ba92b80a`
- Immutable source: <https://raw.githubusercontent.com/mommermi/geotiff_sample/52e65c3e5529d3c5bc51788cec60dc94ba92b80a/sample.tif>
- Retrieved: 2026-09-11
- Local modification: renamed only; pixel and metadata content are unchanged
- SHA-256: `90e611b06752b44ddafd0259d12becd685ce10d0676bd533e4ede93bb7b655ce`
- Intended artifact: redistributable test fixture

The upstream repository does not identify the original Sentinel product or
scene ID, acquisition date, or the precise cropping/conversion command. That
limits scientific traceability, so this fixture must not be treated as an
authoritative remote-sensing product.

### Raster properties

- GeoTIFF, 1001 x 1001 pixels
- Three `UInt16` bands, pixel-interleaved
- EPSG:32631 (WGS 84 / UTM zone 31N)
- 10 m source pixel size
- No declared nodata value
- GDAL band checksums: `65096`, `22393`, `24427`

The upstream describes the bands, in order, as blue, green, and red, but the
file does not declare those color interpretations: GDAL reports the first band
as gray and the remaining bands as undefined. cuRaster should preserve and
expose this metadata for correctness tests. The generated benchmark variants
explicitly declare bands 1/2/3 as blue/green/red.

### Terms and attribution

Copernicus Sentinel data are provided on a free, full, and open basis. The
legal notice permits reproduction, distribution, public communication,
adaptation, modification, and combination, subject to its conditions:

<https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice>

Required source notice for this adapted fixture and generated variants:

> Contains modified Copernicus Sentinel data 2020

The TIFF itself is not tracked or distributed. The tracked derivatives, which
carry this notice, are the three legacy fixtures and their oracle bytes in
[`jpeg2000/`](jpeg2000/README.md): `geojp2_u8_c1`, `geojp2_u16_c3` and
`raw_u8_c1`, each as a `.jp2` or `.j2k` file and a `.oracle.bip` file.

The upstream repository states `Copyright: Copernicus data 2020` and links to
the same Sentinel data terms. This record is an engineering provenance review,
not legal advice or organizational release approval.

## Large benchmark variants

Run from the repository root:

```console
./scripts/generate_benchmark_data.sh
```

By default this creates uncompressed, pixel-interleaved, 512 x 512 tiled
GeoTIFFs at 2048, 4096, 8192, and 10980 pixels square beneath
`benchmarks/data/generated/`. The files retain the seed's geographic extent,
so their pixel resolution changes with size. They are synthetic scaling inputs,
not native-resolution Sentinel products. Each generated TIFF embeds the
required Copernicus source notice, immutable seed URL, and seed SHA-256 in its
dataset metadata.

Pass one or more dimensions to generate a smaller subset:

```console
./scripts/generate_benchmark_data.sh 2048 4096
```

Set `CURASTER_BENCHMARK_DATA_DIR` to select another output directory. Existing
outputs are replaced atomically after successful generation and validation.

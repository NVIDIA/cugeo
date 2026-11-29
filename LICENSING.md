<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Licensing

cuGeo's original code, documentation and test data are licensed under
Apache-2.0; see [LICENSE](LICENSE). Material from other projects keeps its own
license, recorded in the files below. This page lists every license, notice,
copying and third-party file in the repository, what each covers, and how test
data and releases are licensed.

## License and notice files

Every tracked file whose name contains `LICENSE`, `NOTICE`, `COPYING` or
`THIRD_PARTY`, or that sits below a `third_party` directory, has one row. The
License column gives SPDX identifiers; a file that records several licenses
lists each. A `LicenseRef-` identifier names terms that have no SPDX identifier;
the list below gives the file that carries each.

- `LicenseRef-NVIDIA-Software-License`: the "NVIDIA SOFTWARE LICENSE" section of
  [`cccl/LICENSE`](cugeo-geometry/backends/cuda/third_party/cccl/LICENSE),
  which governs some libcudacxx components.
- `LicenseRef-NVIDIA-CUDA-Toolkit`: the NVIDIA CUDA Toolkit license that
  [`cugeo-raster/THIRD_PARTY_NOTICES.md`](cugeo-raster/THIRD_PARTY_NOTICES.md)
  links; it governs the CUDA libraries cugeo-raster builds against and does not
  ship in the repository.

| Directory | License | Path | Covers |
| --- | --- | --- | --- |
| `.` | Apache-2.0 | [`LICENSE`](LICENSE) | The repository's original code and documentation |
| `cugeo-geometry` | Apache-2.0 | [`cugeo-geometry/LICENSE`](cugeo-geometry/LICENSE) | cugeo-geometry's original code and documentation |
| `cugeo-geometry` | Apache-2.0; BSL-1.0; MIT; PostgreSQL; PSF-2.0; Zlib | [`cugeo-geometry/NOTICE`](cugeo-geometry/NOTICE) | Attribution for nanoarrow, flatcc, the Arrow C Data and C Device declarations, the Velox patches, Apache Sedona SpatialBench query text and answers, and code adapted from Ryu, fast_float, PostgreSQL, zlib, GDAL, FlatGeobuf and CPython |
| `cugeo-geometry/backends/cuda` | Apache-2.0 | [`cugeo-geometry/backends/cuda/LICENSE`](cugeo-geometry/backends/cuda/LICENSE) | cugeo-geometry-cuda's code and documentation; a copy of `cugeo-geometry/LICENSE` that the component's CMake install ships |
| `cugeo-geometry/backends/cuda` | Apache-2.0; BSD-2-Clause; BSD-3-Clause; BSL-1.0; MIT; NCSA | [`cugeo-geometry/backends/cuda/NOTICE`](cugeo-geometry/backends/cuda/NOTICE) | cugeo-geometry-cuda's license, its pointer to the CCCL license, and attribution for the Apache Arrow declarations and for code adapted from Ryu, fast_float and GDAL |
| `cugeo-geometry/backends/cuda/third_party/cccl` | Apache-2.0; Apache-2.0 WITH LLVM-exception; BSD-2-Clause; BSD-3-Clause; BSL-1.0; MIT; NCSA; LicenseRef-NVIDIA-Software-License | [`cugeo-geometry/backends/cuda/third_party/cccl/LICENSE`](cugeo-geometry/backends/cuda/third_party/cccl/LICENSE) | CCCL's license file, unchanged. CCCL headers are not copied into the repository |
| `cugeo-geometry/backends/cuda/third_party/cccl` | Apache-2.0 | [`cugeo-geometry/backends/cuda/third_party/cccl/README.md`](cugeo-geometry/backends/cuda/third_party/cccl/README.md) | Provenance record: the CCCL versions cuGeo builds against |
| `cugeo-geometry/backends/cuda/third_party/ryu` | Apache-2.0 | [`cugeo-geometry/backends/cuda/third_party/ryu/LICENSE-Apache2`](cugeo-geometry/backends/cuda/third_party/ryu/LICENSE-Apache2) | Ryu, ported to device code in `src/io/shortest_decimal.cuh`; used under this license |
| `cugeo-geometry/backends/cuda/third_party/ryu` | BSL-1.0 | [`cugeo-geometry/backends/cuda/third_party/ryu/LICENSE-Boost`](cugeo-geometry/backends/cuda/third_party/ryu/LICENSE-Boost) | Ryu's alternative license; retained, not used |
| `cugeo-geometry/backends/cuda/third_party/ryu` | Apache-2.0; BSL-1.0 | [`cugeo-geometry/backends/cuda/third_party/ryu/README.md`](cugeo-geometry/backends/cuda/third_party/ryu/README.md) | Provenance record: Ryu's source identity and which code is ported |
| `cugeo-geometry/third_party/flatcc` | Apache-2.0 | [`cugeo-geometry/third_party/flatcc/LICENSE`](cugeo-geometry/third_party/flatcc/LICENSE) | The flatcc runtime that the nanoarrow source archive vendors and a native cugeo-geometry-cudf build compiles |
| `cugeo-geometry/third_party/flatcc` | Apache-2.0 | [`cugeo-geometry/third_party/flatcc/README.md`](cugeo-geometry/third_party/flatcc/README.md) | Provenance record: the flatcc commit and where the build gets it |
| `cugeo-geometry/third_party/nanoarrow` | Apache-2.0 | [`cugeo-geometry/third_party/nanoarrow/LICENSE.txt`](cugeo-geometry/third_party/nanoarrow/LICENSE.txt) | Apache Arrow nanoarrow, compiled by a native cugeo-geometry-cudf build from its source archive |
| `cugeo-geometry/third_party/nanoarrow` | Apache-2.0 | [`cugeo-geometry/third_party/nanoarrow/NOTICE.txt`](cugeo-geometry/third_party/nanoarrow/NOTICE.txt) | nanoarrow's notice |
| `cugeo-geometry/third_party/nanoarrow` | Apache-2.0 | [`cugeo-geometry/third_party/nanoarrow/README.md`](cugeo-geometry/third_party/nanoarrow/README.md) | Provenance record: the nanoarrow version and where the build gets it |
| `cugeo-geometry/third_party/sedona-spatialbench` | Apache-2.0 | [`cugeo-geometry/third_party/sedona-spatialbench/LICENSE`](cugeo-geometry/third_party/sedona-spatialbench/LICENSE) | Apache Sedona SpatialBench query text and answers that fixtures and the SQL cases of `cugeo-geometry/tools/spatialbench_generalization` copy or derive |
| `cugeo-geometry/third_party/sedona-spatialbench` | Apache-2.0 | [`cugeo-geometry/third_party/sedona-spatialbench/NOTICE`](cugeo-geometry/third_party/sedona-spatialbench/NOTICE) | SpatialBench's notice |
| `cugeo-geometry/third_party/sedona-spatialbench` | Apache-2.0 | [`cugeo-geometry/third_party/sedona-spatialbench/README.md`](cugeo-geometry/third_party/sedona-spatialbench/README.md) | Provenance record: the SpatialBench commits and the known tracked files that contain its material |
| `cugeo-geometry/tools/spatialbench_generalization` | Apache-2.0 | [`cugeo-geometry/tools/spatialbench_generalization/NOTICE`](cugeo-geometry/tools/spatialbench_generalization/NOTICE) | SpatialBench's notice, and which of the SQL cases under `cases/` copy or modify its queries |
| `cugeo-proj` | Apache-2.0 | [`cugeo-proj/LICENSE`](cugeo-proj/LICENSE) | cugeo-proj's original code and documentation |
| `cugeo-proj` | Apache-2.0 | [`cugeo-proj/NOTICE`](cugeo-proj/NOTICE) | cugeo-proj's license and its pointer to the third-party notices |
| `cugeo-proj` | Apache-2.0; MIT | [`cugeo-proj/THIRD_PARTY_NOTICES.md`](cugeo-proj/THIRD_PARTY_NOTICES.md) | Apache Arrow declarations, NVIDIA cuProj and PROJ code that cugeo-proj adapts |
| `cugeo-raster` | Apache-2.0 | [`cugeo-raster/LICENSE`](cugeo-raster/LICENSE) | cugeo-raster's original code and documentation, and the JPEG 2000 component fixtures its generator writes |
| `cugeo-raster` | Apache-2.0 | [`cugeo-raster/NOTICE`](cugeo-raster/NOTICE) | cugeo-raster's license and its pointer to the third-party notices |
| `cugeo-raster` | Apache-2.0; MIT; BSD-3-Clause; BSL-1.0; Zlib; 0BSD; Unlicense; LicenseRef-NVIDIA-CUDA-Toolkit | [`cugeo-raster/THIRD_PARTY_NOTICES.md`](cugeo-raster/THIRD_PARTY_NOTICES.md) | External components cugeo-raster builds against or adapts, and the Copernicus Sentinel and USGS Landsat test data |
| `cugeo-raster/extensions/sentinel2/physical` | Apache-2.0 | [`cugeo-raster/extensions/sentinel2/physical/LICENSE`](cugeo-raster/extensions/sentinel2/physical/LICENSE) | The optional Sentinel-2 physical model's original code and Apache-2.0 adaptations |
| `cugeo-raster/extensions/sentinel2/physical` | Apache-2.0; MIT | [`cugeo-raster/extensions/sentinel2/physical/NOTICE`](cugeo-raster/extensions/sentinel2/physical/NOTICE) | Attribution for Sen2VM, SXGeo, Rugged, Orekit, Hipparchus and GDAL adapted by the optional physical model |
| `cugeo-raster/extensions/sentinel2/physical/native/math` | BSD-3-Clause | [`cugeo-raster/extensions/sentinel2/physical/native/math/ERFA-LICENSE`](cugeo-raster/extensions/sentinel2/physical/native/math/ERFA-LICENSE) | ERFA, statically linked by the optional physical model |
| `cugeo-raster/experiments/native_ortho/physical` | Apache-2.0 | [`cugeo-raster/experiments/native_ortho/physical/LICENSE`](cugeo-raster/experiments/native_ortho/physical/LICENSE) | The orthorectification experiment's code, and the Apache-2.0 projects it adapts |
| `cugeo-raster/experiments/native_ortho/physical` | Apache-2.0; MIT | [`cugeo-raster/experiments/native_ortho/physical/NOTICE`](cugeo-raster/experiments/native_ortho/physical/NOTICE) | Attribution for Sen2VM, SXGeo, Rugged, Orekit, Hipparchus and GDAL, which the experiment adapts |
| `cugeo-raster/experiments/native_ortho/physical_native/math` | Apache-2.0; BSD-3-Clause | [`cugeo-raster/experiments/native_ortho/physical_native/math/NOTICE`](cugeo-raster/experiments/native_ortho/physical_native/math/NOTICE) | The experiment's Rust host geometry and its ERFA build helper |
| `cugeo-raster/experiments/native_ortho/physical_native/math` | BSD-3-Clause | [`cugeo-raster/experiments/native_ortho/physical_native/math/ERFA-LICENSE`](cugeo-raster/experiments/native_ortho/physical_native/math/ERFA-LICENSE) | ERFA, which the experiment's build statically links |

## Test data

cuGeo-authored fixtures, stored oracle outputs and SQL cases are Apache-2.0
under the `LICENSE` of the library whose directory holds them. A stored
reference output is a cuGeo input answered by the reference engine; it is
cuGeo-authored data. A data file that carries no header, such as a fixture a
manifest pins by SHA-256, has the license of its library.

Third-party test data keeps its own terms, recorded with the notice file:

| Data | Where | Terms and notice |
| --- | --- | --- |
| Apache Sedona SpatialBench queries and answers, from <https://github.com/apache/sedona-spatialbench> at the commits [its README](cugeo-geometry/third_party/sedona-spatialbench/README.md) records | Query text and answer-derived rows in cugeo-geometry fixtures and in the SQL cases under `cugeo-geometry/tools/spatialbench_generalization/cases`, listed in its README | Apache-2.0; [`LICENSE`](cugeo-geometry/third_party/sedona-spatialbench/LICENSE) and [`NOTICE`](cugeo-geometry/third_party/sedona-spatialbench/NOTICE); the cases also carry [`NOTICE`](cugeo-geometry/tools/spatialbench_generalization/NOTICE) |
| Copernicus Sentinel-2 | JPEG 2000 files derived from the Sentinel-2 crop, under `cugeo-raster/tests/data/jpeg2000`; the crop itself is fetched, not distributed | "Contains modified Copernicus Sentinel data 2020"; full legal notice in [`THIRD_PARTY_NOTICES.md`](cugeo-raster/THIRD_PARTY_NOTICES.md#copernicus-sentinel-data-legal-notice) |
| USGS Landsat 8 Collection 2 | Adapted crops in `cugeo-raster/tests/data/temporal_landsat` | Public domain; "Credit: U.S. Geological Survey"; acknowledgement "USGS/NASA Landsat Program"; USGS copyright statement in [`THIRD_PARTY_NOTICES.md`](cugeo-raster/THIRD_PARTY_NOTICES.md#landsat-copyright-and-credits) and distribution policy in [`THIRD_PARTY_NOTICES.md`](cugeo-raster/THIRD_PARTY_NOTICES.md#landsat-data-distribution-policy) |

## PostgreSQL and PostGIS

PostgreSQL and PostGIS (GPLv2) are separate programs that a user installs and
runs; cuGeo distributes neither. No PostGIS code is in the repository. The
only PostgreSQL code is the helpers adapted under the PostgreSQL License and
attributed in [`cugeo-geometry/NOTICE`](cugeo-geometry/NOTICE).
cugeo-geometry takes PostGIS's SQL behavior as its reference, and its stored
expected outputs record the PostGIS version that answered them
([Test data](#test-data)).

`cugeo-geometry/crates/execution/src/postgis/` is an optional data
source: a client that reads geometry from a PostgreSQL server the user runs
and names by connection string, through binary `COPY`, and decodes it on the
GPU. It is enabled only by the crate's `postgis` Cargo feature, which is off
by default and is enabled by no SDK or wheel build; the C SDK's dependency
test refuses it. The feature adds the `tokio-postgres` client (MIT or
Apache-2.0) and its dependencies, which a user who enables it obtains under
their own terms.

## Release artifacts

The v0.1 release is the source repository. NVIDIA builds and distributes no
binaries: no wheel, sdist, native SDK or other built artifact.

The tree includes build configuration: each library's `pyproject.toml`;
`cugeo-raster/setup.py`, with its feature wheel and the codec extras in
`cugeo-raster/pyproject.toml`; and the SDK builds. These files contain none of
the third-party components they name.

A user who builds a package obtains those dependencies, such as PROJ, libtiff,
NVIDIA nvImageCodec, nvJPEG2000 and nvTIFF, RMM and rapids-logger, and accepts
each component's terms. NVIDIA files a new open-source review before it
publishes any built package.

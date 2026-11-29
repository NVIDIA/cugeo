<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Third-party notices

cugeo-raster's original source is licensed under Apache-2.0. The following external
components or data are used or optionally linked and retain their own terms.

## GDAL

GDAL is used by isolated fixture-generation, correctness-oracle, and
benchmark tooling. It is not a Cargo feature, runtime dependency, fallback, or
link dependency of the cugeo-raster library and wheel. Oracle executables link the
locally installed GDAL directly and are not distributed as cugeo-raster artifacts.
GDAL is distributed under an MIT/X-style license; the exact development
installation and its optional dependencies retain their own terms.

The following sources adapt GDAL code. `src/raster_grid/suggestion.rs` adapts
`GDALSuggestedWarpOutput2` and its right- and bottom-border adjustment helpers
from GDAL v3.8.4 `alg/gdaltransformer.cpp` (Copyright (c) 2002, i3 - information
integration and imaging, Fort Collin, CO; Copyright (c) 2008-2013, Even Rouault
<even dot rouault at spatialys.com>; Copyright (c) 2021, CLS). That file is
licensed under Apache-2.0 AND MIT.

`src/rpc_transform.rs`, `src/rpc_transform/dem.rs` and `kernels/cuda/rpc.cu`
adapt inverse initialization, iteration and DEM interpolation from GDAL v3.8.4
`alg/gdal_rpc.cpp` (Copyright (c) 2003, Frank Warmerdam
<warmerdam@pobox.com>; Copyright (c) 2009-2013, Even Rouault
<even dot rouault at spatialys.com>). Their licence is Apache-2.0 AND MIT.
`kernels/cuda/geolocation_planning.cuh` adapts the planning forward chart,
seed construction and lookup rules from GDAL v3.8.4 `alg/gdalgeoloc.cpp`
(Copyright (c) 2006, Frank Warmerdam; Copyright (c) 2007-2013, Even Rouault;
Copyright (c) 2021, CLS; Copyright (c) 2022, Planet Labs), and the distance-three
fill and smoothing rules from `alg/rasterfill.cpp` (Copyright (c) 2008,
Frank Warmerdam; Copyright (c) 2009-2013, Even Rouault; Copyright (c) 2015,
Sean Gillies). Its bounded roots and coordinate certificates use the native
geolocation owner. This header is licensed under Apache-2.0 AND MIT.
The MIT license of GDAL follows:

> Permission is hereby granted, free of charge, to any person obtaining a
> copy of this software and associated documentation files (the "Software"),
> to deal in the Software without restriction, including without limitation
> the rights to use, copy, modify, merge, publish, distribute, sublicense,
> and/or sell copies of the Software, and to permit persons to whom the
> Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included
> in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
> OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
> THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
> FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
> DEALINGS IN THE SOFTWARE.

- Project: <https://gdal.org/>
- License: <https://github.com/OSGeo/gdal/blob/master/LICENSE.TXT>

## NVIDIA CUDA and NPP

The optional CUDA build uses CUDA toolkit headers and runtime libraries. The
optional NPP experiment dynamically links `nppc` and `nppig`. These components
are governed by the NVIDIA CUDA Toolkit license and are not vendored here.

- Documentation: <https://docs.nvidia.com/cuda/>
- License: <https://docs.nvidia.com/cuda/eula/index.html>

## RAPIDS RMM and rapids-logger

The separately gated `rmm` allocator experiment dynamically links caller-
supplied RMM 26.8.0 and rapids-logger 0.2.3 libraries. The evaluated RMM wheel
also supplies CCCL 3.4.3 headers. These components are Apache-2.0 licensed,
are not used by default builds, and are not vendored in this repository.

- RMM project: <https://github.com/rapidsai/rmm>
- rapids-logger project: <https://github.com/rapidsai/rapids-logger>
- CCCL project: <https://github.com/NVIDIA/cccl>

## NVIDIA nvImageCodec, nvJPEG2000, nvTIFF, and nvCOMP

The optional accelerated I/O features link nvImageCodec, nvJPEG2000, and/or
nvTIFF directly. The nvTIFF extra pins `nvidia-nvtiff-cu13` 0.9.0.86
and `nvidia-libnvcomp-cu13` 6.0.0.12; the nvCOMP extra uses the same nvCOMP
version. nvTIFF 0.9 requires nvCOMP 6 for Deflate and Zstandard.
nvImageCodec is Apache-2.0; packaged NVIDIA codec libraries retain their
distributed license notices and are not vendored by cugeo-raster.
The optional `nvimagecodec` extra pins `nvidia-nvimgcodec-cu13` 0.9.0.20 and
`nvidia-nvjpeg2k-cu13` 0.12.0.58. It deliberately selects nvTIFF 0.9.0.86 and
nvCOMP 6.0.0.12 directly instead of the vendor's
`nvidia-nvimgcodec-cu13[nvtiff]==0.9.0.20` extra, whose metadata requires
nvCOMP below 6. Installing that vendor extra together with
`cugeo-raster[nvimagecodec]` causes a dependency conflict.
The nvJPEG2000 runtime and nvImageCodec
extension remain NVIDIA-distributed optional dependencies. The production
`nvjpeg2k` feature links the nvJPEG2000 C API directly and its
feature-enabled wheel colocates `libnvjpeg2k.so.0`. Default artifacts include
neither codec dependency.

- Project: <https://github.com/NVIDIA/nvImageCodec>
- Documentation: <https://docs.nvidia.com/cuda/nvimagecodec/>
- nvJPEG2000 documentation: <https://docs.nvidia.com/cuda/nvjpeg2000/>
- nvTIFF documentation: <https://docs.nvidia.com/cuda/nvtiff/>
- nvCOMP documentation: <https://docs.nvidia.com/cuda/nvcomp/>

## NVIDIA cuFile

The optional `gds` native feature compiles against `cufile.h` and dynamically
links the NVIDIA cuFile library supplied by the selected CUDA toolkit. cuFile
is not vendored or included in the default or feature wheel. The explicit TIFF
GDS route rejects the driver's compatibility mode rather than presenting a
POSIX path as GPUDirect Storage.

- GPUDirect Storage documentation: <https://docs.nvidia.com/gpudirect-storage/>

## NVIDIA cuTile Python and cuda-oxide

The isolated kernel experiments optionally use cuTile Python and cuda-oxide.
Both projects are Apache-2.0 licensed. They are not dependencies of cugeo-raster's
normal build or wheel; their generated artifacts are not in release packages.

- cuTile Python: <https://github.com/NVIDIA/cutile-python>
- cuda-oxide: <https://github.com/NVlabs/cuda-oxide>

## Portable TIFF codecs and comparison

The production native TIFF host reader uses `weezl` 0.1.12 (MIT OR
Apache-2.0), `miniz_oxide` 0.9.1 (MIT OR Zlib OR Apache-2.0), and its `adler2`
2.0.1 dependency (0BSD OR MIT OR Apache-2.0).

- weezl: <https://github.com/image-rs/weezl>
- miniz_oxide: <https://github.com/Frommi/miniz_oxide>
- adler2: <https://github.com/oyvindln/adler2>
- image-tiff: <https://github.com/image-rs/image-tiff>

## Sentinel-2 product metadata

The native Sentinel-2 SAFE reader parses product and tile XML with
`roxmltree` 0.21.1 (MIT OR Apache-2.0) and its `memchr` 2.8.3 dependency
(Unlicense OR MIT).

- roxmltree: <https://github.com/RazrFalcon/roxmltree>
- memchr: <https://github.com/BurntSushi/memchr>

## Shared CRS metadata

The default native CRS metadata boundary uses `serde_json` 1.0.140, `serde`
1.0.219 and `itoa` 1.0.18 (MIT OR Apache-2.0), and `ryu` 1.0.23
(Apache-2.0 OR BSL-1.0).

- serde_json: <https://github.com/serde-rs/json>
- serde: <https://github.com/serde-rs/serde>
- itoa: <https://github.com/dtolnay/itoa>
- ryu: <https://github.com/dtolnay/ryu>

## Experimental Sentinel-2 physical model

The source-only [native orthorectification experiment](experiments/native_ortho/README.md)
adapts physical geometry from Sen2VM, SXGeo, Rugged, Orekit and Hipparchus
under Apache-2.0, and warp conventions from GDAL under its MIT license. Its
[notices](experiments/native_ortho/physical/NOTICE) and
[license](experiments/native_ortho/physical/LICENSE) accompany the adapted code.

The isolated physical build statically links native ERFA 2.0.1 from the
SHA-256-pinned pyerfa 2.0.1.5 source distribution. It builds no Python
extension. The [ERFA license](experiments/native_ortho/physical_native/math/ERFA-LICENSE)
and [native math notice](experiments/native_ortho/physical_native/math/NOTICE)
are retained in the repository; the build helper also preserves the source
archive, extracted source, license and compilation receipt beside its output.
Ordinary library and wheel builds do not link this experimental dependency.

## Optional Sentinel-2 physical artifact

The native source under `extensions/sentinel2/physical/` retains adaptations
from the experiment's Sen2VM, SXGeo, Rugged, Orekit and Hipparchus sources.
The shared terrain intersection source is
`include/cugeo/raster/detail/terrain_ray.cuh`. The retained
[physical notice](extensions/sentinel2/physical/NOTICE) and
[Apache license](extensions/sentinel2/physical/LICENSE) accompany these sources.
Exact SXGeo and orekit-tools source-to-binary correspondence for the retained
independent reference is not established.

The separately built `libcugeo_sentinel2_physical.so` statically owns native
ERFA 2.0.1. Its [license](extensions/sentinel2/physical/native/math/ERFA-LICENSE)
is retained and installed with an explicitly packaged artifact. The optional
builder consumes caller-supplied, pinned ERFA inputs; it acquires no sources
and builds no Python ERFA extension. Ordinary core builds do not link ERFA.
Native physical numerical qualification is not established.

## Copernicus Sentinel test data

The source Sentinel-2 GeoTIFF `tests/data/sentinel2_bgr_10m_1001x1001.tif` is
fetched by `scripts/fetch_test_fixture.sh` against a pinned SHA-256 and is not
distributed with cugeo-raster. Exact provenance, checksum, and known limitations
are recorded in [`tests/data/README.md`](tests/data/README.md).

The tracked files derived from it contain modified Copernicus Sentinel data 2020
and carry the required notice "Contains modified Copernicus Sentinel data 2020":

- `tests/data/jpeg2000/geojp2_u8_c1.jp2` and `geojp2_u8_c1.oracle.bip`
- `tests/data/jpeg2000/geojp2_u16_c3.jp2` and `geojp2_u16_c3.oracle.bip`
- `tests/data/jpeg2000/raw_u8_c1.j2k` and `raw_u8_c1.oracle.bip`

Their recipes and manifest are in
[`tests/data/jpeg2000/README.md`](tests/data/jpeg2000/README.md) and
[`tests/data/jpeg2000/SOURCE_MANIFEST.json`](tests/data/jpeg2000/SOURCE_MANIFEST.json).
The other tracked JPEG2000 files, and the synthetic Sentinel-2 SAFE fixtures
under `tests/data/sentinel2_safe/`, are generated without that GeoTIFF.
`tests/data/nvtiff_u16_c3_oracle_v1.json` and
`python_tests/test_device_read_gpu.py` record only SHA-256 digests of its pixel
windows, not its pixels.

The external product qualification contract also identifies a real Sentinel-2
Level-2A product slice and an authenticated complete Sentinel-2 Level-1C SAFE
archive. Their large bytes are not distributed with cugeo-raster. Exact catalog
identities, hashes, metadata, terms, and required Copernicus notices are
recorded in
[`docs/product-qualification-inputs.md`](docs/product-qualification-inputs.md).

### Copernicus Sentinel data legal notice

Required notice: "Contains modified Copernicus Sentinel data 2020".

The text below is the European Commission's "Legal notice on the use of
Copernicus Sentinel Data and Service Information", reproduced in full.

- Source: <https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice>
- Fetched: 2026-11-24 (UTC)

> EUROPEAN COMMISSION
>
> Directorate-General for Internal Market, Industry, Entrepreneurship and SMEs
>
> Space Policy, Copernicus and Defence
> Space Data for Societal Challenges and Growth
>
> **Legal notice on the use of Copernicus Sentinel Data and Service Information**
>
> The access and use of Copernicus Sentinel Data and Service Information is
> regulated under EU law.[1] In particular, the law provides that users shall
> have a free, full and open access to Copernicus Sentinel Data[2] and Service
> Information without any express or implied warranty, including as regards
> quality and suitability for any purpose.[3]
>
> EU law grants free access to Copernicus Sentinel Data and Service Information
> for the purpose of the following use in so far as it is lawful[4]:
>
> (a) reproduction;
>
> (b) distribution;
>
> (c) communication to the public;
>
> (d) adaptation, modification and combination with other data and information;
>
> (e) any combination of points (a) to (d).
>
> EU law allows for specific limitations of access and use in the rare cases of
> security concerns, protection of third party rights or risk of service
> disruption.
>
> By using Sentinel Data or Service Information the user acknowledges that these
> conditions are applicable to him/her and that the user renounces to any claims
> for damages against the European Union and the providers of the said Data and
> Information. The scope of this waiver encompasses any dispute, including
> contracts and torts claims, that might be filed in court, in arbitration or in
> any other form of dispute settlement.
>
> Where the user communicates to the public or distributes Copernicus Sentinel
> Data and Service Information, he/she shall inform the recipients of the source
> of that Data and Information by using the following notice[5]:
>
> (1) 'Copernicus Sentinel data [Year]' for Sentinel data; and/or
>
> (2) 'Copernicus Service information [Year]' for Copernicus Service
> Information.
>
> Where the Copernicus Sentinel Data and Service Information have been adapted or
> modified, the user shall provide the following notice:
>
> (1) 'Contains modified Copernicus Sentinel data [Year]' for Sentinel data;
> and/or
>
> (2) 'Contains modified Copernicus Service information [Year]' for Copernicus
> Service Information.
>
> The users' rights on their personal data are protected under European law[6].
> Such data will only be used by the European Commission and the providers of
> the said Data and Information for providing services to the user and for
> statistical as well as evaluation purposes.
>
> [1] Regulation (EU) No 377/2014 and Commission Delegated Regulation (EU) No
> 1159/2013.
>
> [2] In agreement with the Copernicus Sentinel Data Policy, ESA/PB-EO(2013)30,
> rev. 1.
>
> [3] See in particular Art. 3 and 9 of Regulation 1159/2013.
>
> [4] See in particular Art. 7 of Regulation 1159/2013
>
> [5] See in particular Art. 8 of Regulation 1159/2013.
>
> [6] Directive 95/46/EC of the European Parliament and of the Council of 24
> October 1995 on the protection of individuals with regard to the processing of
> personal data and on the free movement of such data; Regulation (EC) No
> 45/2001 (EC) No 45/2001 of the European Parliament and of the Council of 18
> December 2000 on the protection of individuals with regard to the processing of
> personal data by the Community institutions and bodies and on the free movement
> of such data.

## USGS Landsat test data

The temporal-compositing fixture contains adapted crops of public-domain USGS
Landsat 8 Collection 2 data. USGS requests the source acknowledgement
"USGS/NASA Landsat Program." Exact scene IDs, official STAC records, source
multihashes, generated-file hashes, crop windows, and oracle semantics are
recorded in
[`tests/data/temporal_landsat/README.md`](tests/data/temporal_landsat/README.md)
and its machine-readable manifest.

- Data-use policy: <https://www.usgs.gov/faqs/are-there-any-restrictions-use-or-redistribution-landsat-data>
- Official Landsat STAC service: <https://landsatlook.usgs.gov/stac-server/>

### Landsat copyright and credits

Credit: U.S. Geological Survey. Acknowledgement: "USGS/NASA Landsat Program".

The text below is the "Copyrights and Credits" section of NOAA's InPort
catalogue record for Landsat, quoting the USGS copyright statement. It is not a
usgs.gov page.

- Source: <https://www.fisheries.noaa.gov/inport/item/59574>
- Fetched: 2026-11-24 (UTC), by hand

> USGS-authored or produced data and information are considered to be in the
> U.S. Public Domain. While the content of most USGS websites are in the U.S.
> Public Domain, not all information, illustrations, or photographs on our site
> are. Some non USGS photographs, images, and/or graphics that appear on USGS
> websites are used by the USGS with permission from the copyright holder (as
> required by USGS policy on use of copyrighted material). These materials are
> generally marked as being copyrighted. To use these copyrighted materials, you
> must obtain permission from the copyright holder under the copyright law.
>
> When using information from USGS information products, publications, or
> websites, we ask that proper credit be given. Credit can be provided by
> including a citation such as the following:
>
> Credit: U.S. Geological Survey

### Landsat data distribution policy

Acknowledgement: "USGS/NASA Landsat Program".

The text below is Section IV, items A to E, of the USGS and NASA "Landsat Data
Distribution Policy", the policy the official Landsat STAC service names as the
license of its Collection 2 data. Items F to H and Sections I to III and V of the
policy concern agreements, government rights, scope, goals and pricing and are
not reproduced.

- Source: <https://d9-wret.s3.us-west-2.amazonaws.com/assets/palladium/production/s3fs-public/atoms/files/Landsat_Data_Policy.pdf>
- Named as the license by: <https://landsatlook.usgs.gov/stac-server/collections/landsat-c2l1>
- Fetched: 2026-11-24 (UTC)

> **IV. DATA DISTRIBUTION**
>
> A. The USGS provides non-discriminatory, unrestricted access to the NSLRSDA and
> disseminates, in Internet-accessible digital formats, selected data products
> generated from Landsat data and from Landsat-augmentation data. The USGS will
> use other dissemination technologies or methods as appropriate.
>
> B. USGS Landsat data products comply with recognized Federal Geographic Data
> Committee standards, formats, and metadata descriptions to ensure these
> products can be used by a broad range of users.
>
> C. The USGS promotes the open and unrestricted exchange and redistribution of
> Landsat data products and seeks to improve the availability and applications of
> the data.
>
> D. When Landsat images, or portions thereof, obtained from the USGS are
> published or electronically posted, the following attribution is to be used in
> a caption: "USGS/NASA Landsat Program."
>
> E. The USGS places no restrictions on users of Landsat data products obtained
> from the USGS or on users who create and sell or otherwise distribute products
> derived from Landsat products originally distributed by the USGS. However, such
> products are not to be licensed or placed under copyright unless the original
> Landsat data are digitally merged with other data or are otherwise altered
> significantly.

## NVIDIA CUB (CCCL)

DDV reductions and correction prefix scans instantiate CUB from the caller's
installed CUDA toolkit. CUB's BlockReduce and BlockScan components are
BSD-3-Clause licensed. Headers are not vendored.

Copyright (c) 2011, Duane Merrill. All rights reserved.
Copyright (c) 2011-2018, NVIDIA CORPORATION. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## Rasterio RGB byte sample previews

`docs/assets/quickstart-source.png`, `docs/assets/reprojected-rgb.png`,
`docs/assets/valid-footprint.png`, `docs/assets/window-source.png`,
`docs/assets/window-patch.png` and `docs/assets/window-scaled.png` are derived from
[Rasterio 1.4.4 RGB.byte.tif](https://raw.githubusercontent.com/rasterio/rasterio/1.4.4/tests/data/RGB.byte.tif).
The TIFF is downloaded into temporary or ignored local storage. Its SHA-256 is
`d7cbe932c7ed74a627706a9e9df99f706df3e5abc7d45a49e9d00677a6b09eb4`.
The preview generator is `scripts/generate_quickstart_previews.py`.
`scripts/generate_window_previews.py` generates the full-resolution window
previews with GDAL 3.8.4, marking the source window with a red rectangle and
preserving the crop's stored RGB values. The scaled window uses nearest-neighbour
sampling at half the width and height.

Rasterio's [test-data provenance](https://github.com/rasterio/rasterio/blob/1.4.4/tests/data/README.rst)
states that RGB.byte.tif is derived from USGS Landsat 7 ETM imagery and that
all test images are licensed under the
[CC0 1.0 Universal Public Domain Dedication](https://creativecommons.org/publicdomain/zero/1.0/).
This data dedication is distinct from Rasterio's BSD-3-Clause software licence.
The source and reprojected previews retain the stored 0–255 RGB display range;
the validity preview displays the intersection of the three band masks.

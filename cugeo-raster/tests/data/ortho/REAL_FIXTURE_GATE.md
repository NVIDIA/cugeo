<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Real RPC fixture qualification gate

The analytic RPC/DEM fixtures in this directory are fully redistributable and
exercise the numerical contract, but they do not satisfy OR0's separate real
sensor-image requirement. No third-party pixels have been copied into this
directory merely because they are publicly downloadable.

## Required evidence before landing a real fixture

A candidate is accepted only when all of the following are recorded and
reviewed:

1. an immutable upstream image URL and byte hash;
2. a license or public-domain statement that expressly permits redistribution,
   modification/cropping, commercial use, and repository distribution;
3. an authentic RPC00B model tied to the uncropped sensor image;
4. a traceable DEM with an explicit vertical datum and a reproducible path to
   WGS84 ellipsoidal metres;
5. a crop recipe that adjusts sample/line offsets without refitting the RPC;
6. independent GDAL ground-to-image and final-warp oracle artifacts, with GDAL
   restricted to offline generation and GTiff;
7. hashes for source files, adapted files, oracle pixels, status, and validity.

## Candidates investigated

| Candidate | RPC/image quality | Redistribution finding | Decision |
| --- | --- | --- | --- |
| ISPRS IKONOS Geo sample | Real commercial image; archive includes an RPC file | Bundled Space Imaging Company/Agency license limits use to the customer/project, forbids unapproved copying/transfer, and permits only constrained non-manipulable publication | Reject |
| IEEE GRSS 2019 Data Fusion Contest / US3D Track 3 | Real unrectified WorldView-3 images with adjusted RPC metadata | Contest terms say data-package dissemination or distribution by registered users is strictly forbidden | Reject |
| ISPRS Ziyuan-3 stereo samples | Real line-array stereo imagery | ISPRS states that the samples are for non-commercial scientific research and education only | Reject |
| Maxar Open Data Program | Real high-resolution disaster imagery | Published AWS registry license is CC BY-NC 4.0; distributed products are orthorectified ARD COGs rather than the required sensor/RPC pair | Reject |
| Planet Open Canada SkySat | Real SkySat imagery under CC BY-SA 4.0 | Public STAC exposes orthorectified SR/visual COGs and UDM only; inspected GeoTIFF has an affine EPSG:32612 grid and no RPC metadata domain | Reject for OR0; licensing is otherwise acceptable |
| GDAL `rpc.vrt` / `byte_rpc.tif` tests | Useful parser interop data | RPC metadata is attached to generic test pixels, so this is not a real sensor image even though GDAL is MIT-style licensed | Keep as interop reference only |

Primary evidence:

- ISPRS IKONOS download page:
  <https://www.isprs.org/resources/datasets/sample-datasets/ikonos/Default.aspx>
- IEEE GRSS 2019 contest and terms:
  <https://www.grss-ieee.org/community/technical-committees/2019-ieee-grss-data-fusion-contest/>
- ISPRS Ziyuan-3 Berlin terms:
  <https://www.isprs.org/resources/datasets/images/zy-3-Berlin/Default.aspx>
- Maxar Open Data AWS registry record:
  <https://registry.opendata.aws/maxar-open-data/>
- Planet Open Canada catalog and SkySat collection:
  <https://www.planet.com/data/stac/open-canada/catalog.json> and
  <https://www.planet.com/data/stac/open-canada/ft-mckay/skysat/collection.json>
- GDAL test metadata and license:
  <https://github.com/OSGeo/gdal/blob/master/autotest/gcore/data/rpc.vrt> and
  <https://github.com/OSGeo/gdal/blob/master/LICENSE.TXT>

## Remaining gate

No real sensor image with an RPC model has landed, so the real-sensor
requirement stays open. A candidate must meet every item under "Required
evidence before landing a real fixture", and the analytic fixtures remain the
redistributable correctness package until one does.

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Insurance flood screening reference fixture

The inputs are tiny GeoParquet layers in planar SRID 0. Coordinates and areas
use coordinate units and square coordinate units; the GeoParquet CRS is null.
`parcels` carries `parcel_id` and `policy_class`, `flood_zones` carries
`zone_id` and `zone_type`, and all `admin_boundary` rows form the clipping mask.
Source IDs distinguish parcels with identical geometry.

`complete.sql` is one statement. `staged.sql` creates the named views
`insurance_clipped`, `insurance_hits`, `insurance_candidates`,
`insurance_exposure`, `insurance_ratios`, `insurance_qualifying`, and
`insurance_risk`. Clipping rejects whole mixed-family collections. Exposure
extracts and dissolves polygonal pieces from mixed intersections, then retains
nonempty Polygon and MultiPolygon results. `parcel_area` uses the clipped polygon;
`wet_area` and `flood_ratio` are computed for each flood zone separately.
Candidate selection retains each intersecting source parcel once. Risk keeps
the greatest qualifying per-zone ratio per parcel. Boundary-only contact is
a hit without polygonal exposure; NULL, EMPTY, and zero-area geometry produces
no risk row.

The cases use thresholds 0.15, 0.20, and 0.60. The middle case retains risk
rows whose ratio equals the threshold; the last has a declared-empty
final answer. Each `*-answers.json` contains full stage schemas and unordered
row bags, with PostGIS WKB hex for geometry and exact PostGIS text for floating
values. Risk orders each parcel's qualifying rows by ratio, greatest first, then by
`zone_id`, so equal maximum ratios have one answer. Parcel 13 meets zones 14 and
15 with the same ratio 0.2 and takes zone 14, in `default` and `threshold20`.

Check from the repository root with the prepared Python/PyArrow environment:

```bash
uv run --offline --no-sync --project cugeo-geometry \
  python cugeo-geometry/tools/insurance_flood_file_fixture.py check
```

The manifest records the pinned donor revision and file hashes, common-input
identity, observed pinned reference fields, generating interpreter and PyArrow
versions, case parameters, and hashes of every owned SQL, input, and answer
asset. `check` reads the stored files only: it compares their hashes, the inputs
with the generator's rendering and the recorded identity with the pin. This fixture specifies reference answers; it does not
establish cuGeo GPU, notebook, scale, or benchmark execution.

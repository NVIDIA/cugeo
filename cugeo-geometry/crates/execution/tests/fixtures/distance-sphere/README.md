<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ST_DistanceSphere reference fixture

The pinned PostgreSQL/PostGIS answers of `ST_DistanceSphere(a, b)` and
`ST_DistanceSphere(a, b, r)` over the Point pairs of `pairs.parquet`, which
`tests/live/distance_sphere_live.rs` compares with cuGeo's.

`pairs` holds `id`, the WKB Points `a` and `b`, a radius `r` and a join key
`grp`: nearby and coincident Points, Points `1e-9` degrees apart, antipodes,
both poles, both sides of the antimeridian, ordinates out of range by a little
and by `1e300`, signed zeros, a Z Point, NULL and EMPTY operands, NULL,
negative, zero, infinite and NaN radii, and a duplicate pair. The
two-operand cases read the Points as SRID 4326, as SRID 0, and with one
operand of each label in either order. Rows from `id` 90 hold a NaN or
infinite ordinate; the two-operand cases leave them out, as PostGIS answers 0
there and cuGeo NaN
(`backends/cudf/contracts/point-pair-metric.md`). `shapes` holds a
Point, a LineString and a Polygon.

Each case is `<case>.sql` with its answer rows `<case>.tsv`, as
`psql -X -A -t` printed them (tab-separated, NULL as `\N`), or a recorded
PostgreSQL error in `manifest.json`. A case with a `refusal` is a capability
cuGeo refuses where PostGIS answers or raises: non-Point operands, and the
two-operand form over a projected SRID.

`manifest.json` records the reference that ran, each case's `tolerance` and
the sha256 of every file and of the capture SQL. Answers compare in row order:
integers, NULL and the text of NaN and infinities exactly, a finite float
within the case's tolerance plus `2^-50` times the larger magnitude. The
tolerance is `2^-50` times the largest radius of the case, the bound on the
angle, plus `1e-8` metres for the two-operand form, which PostGIS rounds to
`1e-8` metres and cuGeo does not.

The answers were captured outside this repository from the aarch64 build of
the pinned reference, in a private scratch database: the inputs loaded as
bytea WKB, then each case run once. Recapture only when a case's SQL or inputs
or the pin change.

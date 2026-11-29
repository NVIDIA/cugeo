-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q7; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

-- Trips whose reported distance is closest to the straight line
WITH trip_lengths AS (
   SELECT
       t.t_tripkey,
       t.t_distance AS reported_distance_m,
       ST_Length(ST_MakeLine(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc))) / 0.000009 AS line_distance_m
   FROM trip t
)
SELECT
   t.t_tripkey,
   t.reported_distance_m,
   t.line_distance_m,
   t.line_distance_m / NULLIF(t.reported_distance_m, 0) AS efficiency
FROM trip_lengths t
ORDER BY efficiency DESC NULLS LAST, reported_distance_m DESC, t_tripkey ASC
LIMIT 100

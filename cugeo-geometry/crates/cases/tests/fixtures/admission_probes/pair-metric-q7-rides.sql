-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Q7: Detect potential route detours by comparing reported vs. geometric distances
WITH ride_lengths AS (
   SELECT
       r.ride_id,
       r.reported_m AS reported_distance_m,
       ST_Length(
               ST_MakeLine(
                       ST_GeomFromWKB(r.start_wkb),
                       ST_GeomFromWKB(r.end_wkb)
               )
       ) / 0.000009 AS line_distance_m -- 1 meter = 0.000009 degree
   FROM rides r
)
SELECT
   t.ride_id,
   t.reported_distance_m,
   t.line_distance_m,
   t.reported_distance_m / NULLIF(t.line_distance_m, 0) AS detour_ratio
FROM ride_lengths t
ORDER BY detour_ratio DESC NULLS LAST, reported_distance_m DESC, ride_id ASC
LIMIT 100 -- Return only the top 100 highest-detour trips (bounded result set)

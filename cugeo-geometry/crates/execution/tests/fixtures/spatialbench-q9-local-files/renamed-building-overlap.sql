-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Isomorphic Q9 with unrelated names and reordered physical/result columns
WITH west_shapes AS (
   SELECT s.shape_key AS west_id, ST_GeomFromWKB(s.shape_blob) AS west_geom
   FROM structure s
),
east_shapes AS (
   SELECT s.shape_key AS east_id, ST_GeomFromWKB(s.shape_blob) AS east_geom
   FROM structure s
),
candidate_contacts AS (
   SELECT
       w.west_id AS first_id,
       e.east_id AS second_id,
       ST_Area(w.west_geom) AS west_area,
       ST_Area(e.east_geom) AS east_area,
       ST_Area(ST_Intersection(w.west_geom, e.east_geom)) AS common_area
   FROM west_shapes w
   JOIN east_shapes e
     ON w.west_id < e.east_id
    AND ST_Intersects(w.west_geom, e.east_geom)
)
SELECT
   common_area,
   second_id,
   CASE
       WHEN common_area = 0 THEN 0.0
       WHEN (west_area + east_area - common_area) = 0 THEN 1.0
       ELSE common_area / (west_area + east_area - common_area)
       END AS overlap_ratio,
   first_id,
   east_area,
   west_area
FROM candidate_contacts
ORDER BY overlap_ratio DESC, first_id ASC, second_id ASC
LIMIT 100

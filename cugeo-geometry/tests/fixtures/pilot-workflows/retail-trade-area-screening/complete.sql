-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH
candidates AS (
    SELECT parcel_id, ST_GeomFromWKB(geometry, 0) AS geom
    FROM parcels
    WHERE ST_GeometryType(ST_GeomFromWKB(geometry, 0)) IN ('ST_Polygon', 'ST_MultiPolygon')
      AND parcel_id % 5 IN (0, 1, 2)
),
transit_access AS (
    SELECT ST_Buffer(ST_GeomFromWKB(geometry, 0), 120.0, 'quad_segs=8') AS geom
    FROM transit WHERE geometry IS NOT NULL
),
frontage AS (
    SELECT ST_Union(ST_Buffer(ST_GeomFromWKB(geometry, 0), 45.0, 'quad_segs=8')) AS geom
    FROM network WHERE geometry IS NOT NULL
),
competitors AS (
    SELECT ST_Buffer(ST_GeomFromWKB(geometry, 0), 90.0, 'quad_segs=8') AS geom
    FROM pois WHERE poi_type = 1 AND geometry IS NOT NULL
),
safe_sites AS (
    SELECT c.parcel_id, c.geom
    FROM candidates c
    WHERE EXISTS (SELECT 1 FROM transit_access t WHERE ST_Intersects(c.geom, t.geom))
      AND EXISTS (SELECT 1 FROM frontage f WHERE ST_Intersects(c.geom, f.geom))
      AND NOT EXISTS (SELECT 1 FROM competitors k WHERE ST_Intersects(c.geom, k.geom))
)
SELECT (parcel_id / 250)::text AS submarket, count(*)::bigint AS parcel_count, ST_Union(geom) AS geom
FROM safe_sites
GROUP BY (parcel_id / 250)::text

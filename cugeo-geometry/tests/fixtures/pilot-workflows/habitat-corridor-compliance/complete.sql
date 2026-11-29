-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH admin_union AS (
    SELECT ST_Union(ST_GeomFromWKB(geometry, 0)) AS geom FROM admin_boundary
), admin_parcels AS (
    SELECT parcel_id, (parcel_id % 7)::text AS reporting_region, geom
    FROM (SELECT p.parcel_id, ST_Intersection(ST_GeomFromWKB(p.geometry, 0), a.geom) AS geom
          FROM parcels p CROSS JOIN admin_union a
          WHERE ST_Intersects(ST_GeomFromWKB(p.geometry, 0), a.geom)) clipped
    WHERE ST_GeometryType(geom) IN ('ST_Polygon', 'ST_MultiPolygon')
), riparian AS (
    SELECT 0::bigint AS corridor_id,
           ST_Union(ST_Buffer(ST_GeomFromWKB(geometry, 0), 35.0, 'quad_segs=8')) AS geom
    FROM waterways
    GROUP BY corridor_id
), corridor_parcels AS (
    SELECT parcel_id, reporting_region, geom
    FROM (SELECT p.parcel_id, p.reporting_region, ST_Intersection(p.geom, r.geom) AS geom
          FROM admin_parcels p CROSS JOIN riparian r
          WHERE ST_Intersects(p.geom, r.geom)) clipped
    WHERE ST_GeometryType(geom) IN ('ST_Polygon', 'ST_MultiPolygon')
), impacted AS (
    SELECT c.parcel_id, c.reporting_region, ST_Area(c.geom) AS impacted_area, c.geom
    FROM corridor_parcels c
    WHERE EXISTS (SELECT 1 FROM habitat h
                  WHERE ST_Intersects(c.geom, ST_GeomFromWKB(h.geometry, 0)))
      AND EXISTS (SELECT 1 FROM protected_areas z
                  WHERE ST_Intersects(c.geom, ST_GeomFromWKB(z.geometry, 0)))
)
SELECT reporting_region, count(parcel_id) AS parcel_count,
       sum(impacted_area) AS impacted_area, ST_Union(geom) AS geom
FROM impacted
GROUP BY reporting_region

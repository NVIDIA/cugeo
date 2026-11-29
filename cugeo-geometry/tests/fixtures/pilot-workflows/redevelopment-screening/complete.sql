-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH parameters AS (
    SELECT 0.15::double precision AS inset_fraction, 150.0::double precision AS station_radius
), bounds AS (
    SELECT count(*)::bigint AS parcel_count, ST_Envelope(ST_Collect(ST_GeomFromWKB(geometry, 0))) AS geom
    FROM parcels
    WHERE geometry IS NOT NULL AND NOT ST_IsEmpty(ST_GeomFromWKB(geometry, 0))
), study AS (
    SELECT b.parcel_count, ST_MakeEnvelope(
        ST_XMin(b.geom) + (ST_XMax(b.geom) - ST_XMin(b.geom)) * p.inset_fraction,
        ST_YMin(b.geom) + (ST_YMax(b.geom) - ST_YMin(b.geom)) * p.inset_fraction,
        ST_XMax(b.geom) - (ST_XMax(b.geom) - ST_XMin(b.geom)) * p.inset_fraction,
        ST_YMax(b.geom) - (ST_YMax(b.geom) - ST_YMin(b.geom)) * p.inset_fraction, 0) AS geom
    FROM bounds b CROSS JOIN parameters p
), clipped AS (
    SELECT parcel_id, ST_CollectionExtract(ST_Intersection(ST_GeomFromWKB(p.geometry, 0), s.geom), 3) AS geom
    FROM parcels p CROSS JOIN study s
    WHERE p.geometry IS NOT NULL AND ST_Intersects(ST_GeomFromWKB(p.geometry, 0), s.geom)
), exclusion_inputs AS (
    SELECT exclusion_id, exclusion_type, ST_GeomFromWKB(geometry, 0) AS geom
    FROM exclusion_zones
    WHERE geometry IS NOT NULL
), exclusion_union AS (
    SELECT count(*)::bigint AS exclusion_count, ST_Union(geom) AS geom
    FROM exclusion_inputs
), developable AS (
    SELECT c.parcel_id, ST_Difference(c.geom, e.geom) AS geom
    FROM clipped c CROSS JOIN exclusion_union e
), station_buffers AS (
    SELECT t.station_id, ST_Buffer(ST_GeomFromWKB(t.geometry, 0), p.station_radius, 'quad_segs=8') AS geom
    FROM transit t CROSS JOIN parameters p
    WHERE t.geometry IS NOT NULL
), candidates AS (
    SELECT d.parcel_id, d.geom
    FROM developable d
    WHERE NOT ST_IsEmpty(d.geom) AND EXISTS (
        SELECT 1 FROM station_buffers t WHERE ST_Intersects(d.geom, t.geom)
    )
), fragments AS (
    SELECT c.parcel_id, z.zone_id, z.zone_type,
           ST_CollectionExtract(ST_Intersection(c.geom, ST_GeomFromWKB(z.geometry, 0)), 3) AS geom
    FROM candidates c JOIN zones z
      ON z.geometry IS NOT NULL AND ST_Intersects(c.geom, ST_GeomFromWKB(z.geometry, 0))
)
SELECT zone_type::text AS zone_group, zone_type, ST_Union(geom) AS geom
FROM fragments
WHERE NOT ST_IsEmpty(geom)
GROUP BY zone_type

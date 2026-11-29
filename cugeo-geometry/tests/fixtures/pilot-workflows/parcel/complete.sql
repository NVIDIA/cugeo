-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH
parameters AS (SELECT 0.2::double precision AS inset_fraction),
bounds AS (
    SELECT ST_Envelope(ST_Collect(ST_GeomFromWKB(geometry, 0))) AS geom
    FROM parcels WHERE geometry IS NOT NULL AND NOT ST_IsEmpty(ST_GeomFromWKB(geometry, 0))
),
study AS (
    SELECT ST_MakeEnvelope(
        ST_XMin(geom) + (ST_XMax(geom) - ST_XMin(geom)) * inset_fraction,
        ST_YMin(geom) + (ST_YMax(geom) - ST_YMin(geom)) * inset_fraction,
        ST_XMax(geom) - (ST_XMax(geom) - ST_XMin(geom)) * inset_fraction,
        ST_YMax(geom) - (ST_YMax(geom) - ST_YMin(geom)) * inset_fraction, 0) AS geom
    FROM bounds CROSS JOIN parameters
),
clip_raw AS (
    SELECT p.parcel_id, ST_Intersection(ST_GeomFromWKB(p.geometry, 0), s.geom) AS geom
    FROM parcels p CROSS JOIN study s
    WHERE p.geometry IS NOT NULL AND ST_Intersects(ST_GeomFromWKB(p.geometry, 0), s.geom)
),
clipped AS (
    SELECT parcel_id, ST_CollectionExtract(geom, 3) AS geom FROM clip_raw
    WHERE NOT ST_IsEmpty(ST_CollectionExtract(geom, 3))
),
overlay_raw AS (
    SELECT c.parcel_id, z.zone_id, z.zone_type,
           ST_Intersection(c.geom, ST_GeomFromWKB(z.geometry, 0)) AS geom
    FROM clipped c JOIN zones z
      ON z.geometry IS NOT NULL AND ST_Intersects(c.geom, ST_GeomFromWKB(z.geometry, 0))
)
SELECT parcel_id, zone_id, zone_type, ST_CollectionExtract(geom, 3) AS geom
FROM overlay_raw WHERE NOT ST_IsEmpty(ST_CollectionExtract(geom, 3))

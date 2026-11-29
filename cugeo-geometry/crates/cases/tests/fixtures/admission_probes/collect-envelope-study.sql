-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare zone.z_boundary Polygon|MultiPolygon
WITH bounds AS (
    SELECT ST_Envelope(ST_Collect(ST_GeomFromWKB(z_boundary, 0))) AS geom FROM zone
    WHERE z_boundary IS NOT NULL AND NOT ST_IsEmpty(ST_GeomFromWKB(z_boundary, 0))),
study AS (
    SELECT ST_MakeEnvelope(ST_XMin(geom) + (ST_XMax(geom) - ST_XMin(geom)) * 0.2,
        ST_YMin(geom) + (ST_YMax(geom) - ST_YMin(geom)) * 0.2,
        ST_XMax(geom) - (ST_XMax(geom) - ST_XMin(geom)) * 0.2,
        ST_YMax(geom) - (ST_YMax(geom) - ST_YMin(geom)) * 0.2, 0) AS geom FROM bounds)
SELECT z.z_zonekey, ST_Intersection(ST_GeomFromWKB(z.z_boundary, 0), s.geom) AS geom
FROM zone z CROSS JOIN study s WHERE ST_Intersects(ST_GeomFromWKB(z.z_boundary, 0), s.geom);

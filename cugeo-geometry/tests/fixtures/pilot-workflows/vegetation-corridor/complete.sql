-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH buffered AS (
    SELECT line_id, 0::bigint AS corridor_id,
           ST_Buffer(ST_GeomFromWKB(geometry, 0), 10.0, 'quad_segs=8') AS geom
    FROM lines
), dissolved AS (
    SELECT corridor_id, ST_Union(geom) AS geom FROM buffered GROUP BY corridor_id
), corridor AS (
    SELECT corridor_id, ST_MakeValid(geom) AS geom FROM dissolved
), repaired AS (
    SELECT veg_id, veg_class, ST_MakeValid(ST_GeomFromWKB(geometry, 0)) AS geom
    FROM vegetation
), intersected AS (
    SELECT v.veg_id, v.veg_class,
           ST_CollectionExtract(ST_Intersection(v.geom, c.geom), 3) AS geom
    FROM repaired v CROSS JOIN corridor c
    WHERE ST_Intersects(v.geom, c.geom)
)
SELECT veg_id, veg_class, geom FROM intersected WHERE NOT ST_IsEmpty(geom);

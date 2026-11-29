-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH repaired AS (
    SELECT building_id, occupants, ST_MakeValid(ST_GeomFromWKB(geometry, 0)) AS geom
    FROM buildings
), joined AS (
    SELECT b.building_id, b.occupants, z.zone_id, z.severity, b.geom
    FROM repaired b JOIN flood_zones z
      ON z.geometry IS NOT NULL AND ST_Intersects(b.geom, ST_GeomFromWKB(z.geometry, 0))
), selected AS (
    SELECT b.building_id, b.occupants, b.geom FROM repaired b
    WHERE EXISTS (SELECT 1 FROM joined j WHERE j.building_id = b.building_id)
)
SELECT building_id, occupants, ST_Buffer(ST_Centroid(geom), 50.0, 'quad_segs=8') AS geom
FROM selected

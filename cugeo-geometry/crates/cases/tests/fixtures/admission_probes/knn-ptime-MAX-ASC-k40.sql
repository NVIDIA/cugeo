-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH trip_with_geom AS (
   SELECT t_pickuptime AS gkey, ST_GeomFromWKB(t_pickuploc) as pickup_geom
   FROM trip
),
    building_with_geom AS (
        SELECT ST_GeomFromWKB(b_boundary) as boundary_geom
        FROM building
    ),
    knn AS (
        SELECT
            t.gkey,
            ST_Distance(t.pickup_geom, b.boundary_geom) AS d
        FROM trip_with_geom t JOIN building_with_geom b
                                  ON ST_KNN(t.pickup_geom, b.boundary_geom, 40, FALSE)
    )
SELECT gkey, MAX(d) AS v
FROM knn
GROUP BY gkey
ORDER BY v ASC, gkey ASC
LIMIT 100

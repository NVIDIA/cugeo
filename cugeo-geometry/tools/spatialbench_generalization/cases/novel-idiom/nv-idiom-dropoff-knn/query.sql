-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q12; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

-- Rank dropoffs by the average distance to their 5 nearest buildings
WITH trip_with_geom AS (
   SELECT t_tripkey, ST_GeomFromWKB(t_dropoffloc) as dropoff_geom
   FROM trip
),
    building_with_geom AS (
        SELECT ST_GeomFromWKB(b_boundary) as boundary_geom
        FROM building
    ),
    knn AS (
        SELECT
            t.t_tripkey,
            ST_Distance(t.dropoff_geom, b.boundary_geom) AS distance_to_building
        FROM trip_with_geom t JOIN building_with_geom b
                                  ON ST_KNN(t.dropoff_geom, b.boundary_geom, 5, FALSE)
    )
SELECT
   t_tripkey,
   AVG(distance_to_building) AS avg_distance_to_5_nearest
FROM knn
GROUP BY t_tripkey
ORDER BY avg_distance_to_5_nearest DESC, t_tripkey ASC
LIMIT 100

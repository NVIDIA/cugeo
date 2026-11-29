-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q12; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

WITH tg AS (
   SELECT t_tripkey, ST_GeomFromWKB(t_pickuploc) as pickup_geom
   FROM trip
),
    bg AS (
        SELECT ST_GeomFromWKB(b_boundary) as boundary_geom
        FROM building
    ),
    knn AS (
        SELECT
            t.t_tripkey,
            ST_Distance(t.pickup_geom, b.boundary_geom) AS dist
        FROM tg t JOIN bg b
                                  ON ST_KNN(t.pickup_geom, b.boundary_geom, 5, FALSE)
    )
SELECT
   t_tripkey,
   AVG(dist) AS avg_distance_to_5_nearest
FROM knn
GROUP BY t_tripkey
ORDER BY avg_distance_to_5_nearest DESC, t_tripkey ASC
LIMIT 100

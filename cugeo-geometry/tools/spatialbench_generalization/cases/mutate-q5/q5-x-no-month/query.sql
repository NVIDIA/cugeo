-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q5; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

SELECT
   c.c_custkey, c.c_name AS customer_name,
   ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_dropoffloc))))) AS travel_hull_area,
   COUNT(*) as dropoff_count
FROM trip t JOIN customer c ON t.t_custkey = c.c_custkey
GROUP BY c.c_custkey, c.c_name
HAVING dropoff_count > 5
ORDER BY travel_hull_area DESC, c.c_custkey ASC
LIMIT 100

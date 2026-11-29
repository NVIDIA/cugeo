-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Yearly pickup-hull area per customer (at least 10 trips)
SELECT t.t_custkey, DATE_TRUNC('year', t.t_pickuptime) AS yr,
       ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_pickuploc))))) AS hull_area, COUNT(*) AS trips
FROM trip t
GROUP BY t.t_custkey, DATE_TRUNC('year', t.t_pickuptime)
HAVING COUNT(*) > 10
ORDER BY hull_area DESC, t.t_custkey ASC, yr ASC
LIMIT 50

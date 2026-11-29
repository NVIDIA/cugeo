-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Monthly pickup-coverage hull per driver
SELECT
   d.d_driverkey, d.d_name AS driver_name,
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month,
   ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_pickuploc))))) AS monthly_pickup_hull_area,
   COUNT(*) as pickup_count
FROM trip t JOIN driver d ON t.t_driverkey = d.d_driverkey
GROUP BY d.d_driverkey, d.d_name, pickup_month
HAVING pickup_count > 5
ORDER BY monthly_pickup_hull_area DESC, d.d_driverkey ASC, pickup_month ASC
LIMIT 100

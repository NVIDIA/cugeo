-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Pickup-hull area of each vehicle with more than 60000 trips, by vehicle
SELECT t.t_vehiclekey, ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_pickuploc))))) AS hull_area, COUNT(*) AS trips
FROM trip t
GROUP BY t.t_vehiclekey
HAVING COUNT(*) > 60000
ORDER BY t.t_vehiclekey

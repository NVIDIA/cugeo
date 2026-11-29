-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Number and total dropoff-hull area of the customer-months with more than five trips
SELECT COUNT(*) AS groups, SUM(a) AS area FROM (
  SELECT t.t_custkey, DATE_TRUNC('month', t.t_pickuptime) AS m,
         ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_dropoffloc))))) AS a
  FROM trip t GROUP BY t.t_custkey, m HAVING COUNT(*) > 5) s

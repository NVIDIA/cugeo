-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Numeric SORT above a spatially selected grouped aggregate (the Q3 shape ordered by an average instead of the month).
SELECT
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, AVG(t.t_distance) AS avg_distance, COUNT(*) AS trips
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((-114.8 31.3, -109.0 31.3, -109.0 37.0, -114.8 37.0, -114.8 31.3))'), 0.0)
GROUP BY pickup_month
ORDER BY avg_distance, pickup_month

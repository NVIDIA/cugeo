-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- SUM(float8) is float8 in PostgreSQL: the sums of the pickup longitudes (negative) and latitudes per Arizona month.
SELECT
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, SUM(ST_X(ST_GeomFromWKB(t.t_pickuploc))) AS x_sum,
   SUM(ST_Y(ST_GeomFromWKB(t.t_pickuploc))) AS y_sum
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((-114.8 31.3, -109.0 31.3, -109.0 37.0, -114.8 37.0, -114.8 31.3))'), 0.0)
GROUP BY pickup_month
ORDER BY pickup_month

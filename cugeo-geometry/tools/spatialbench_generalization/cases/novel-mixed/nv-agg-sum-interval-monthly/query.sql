-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- SUM(interval) is interval in PostgreSQL: the total ride time (dropoff - pickup, millisecond timestamps) per Arizona month.
SELECT
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, SUM(t.t_dropofftime - t.t_pickuptime) AS ride_sum
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((-114.8 31.3, -109.0 31.3, -109.0 37.0, -114.8 37.0, -114.8 31.3))'), 0.0)
GROUP BY pickup_month
ORDER BY pickup_month

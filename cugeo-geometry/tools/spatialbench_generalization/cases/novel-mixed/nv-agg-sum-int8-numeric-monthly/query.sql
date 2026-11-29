-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- SUM(int8) is numeric in PostgreSQL: the trip-key sum is data dependent, and 9e18 summed once per trip (about
-- 60 per month) is exact only as numeric (an int64 accumulator overflows).
SELECT
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, SUM(t.t_tripkey) AS key_sum,
   SUM(9000000000000000000) AS wide_sum
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((-114.8 31.3, -109.0 31.3, -109.0 37.0, -114.8 37.0, -114.8 31.3))'), 0.0)
GROUP BY pickup_month
ORDER BY pickup_month

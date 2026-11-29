-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- SUM(int4) is int8 in PostgreSQL: each Arizona month sums 2,000,000,000 once per trip (about 60 trips, so far
-- beyond the int32 range; an int32 accumulator wraps) and -3 once per trip (sign).
SELECT
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, SUM(2000000000) AS big_sum, SUM(-3) AS neg_sum
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((-114.8 31.3, -109.0 31.3, -109.0 37.0, -114.8 37.0, -114.8 31.3))'), 0.0)
GROUP BY pickup_month
ORDER BY pickup_month

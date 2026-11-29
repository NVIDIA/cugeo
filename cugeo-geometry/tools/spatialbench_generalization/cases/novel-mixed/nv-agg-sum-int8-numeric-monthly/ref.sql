-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- The reference engines sum int64 as int64 (overflow); the exact numeric sum needs an explicit decimal.
SELECT
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, SUM(t.t_tripkey) AS key_sum,
   SUM(CAST(9000000000000000000 AS DECIMAL(38, 0))) AS wide_sum
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((-114.8 31.3, -109.0 31.3, -109.0 37.0, -114.8 37.0, -114.8 31.3))'), 0.0)
GROUP BY pickup_month
ORDER BY pickup_month

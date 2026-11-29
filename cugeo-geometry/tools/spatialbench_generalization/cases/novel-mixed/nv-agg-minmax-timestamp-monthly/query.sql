-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- MIN/MAX(timestamp) are timestamp in PostgreSQL: the first pickup and the last dropoff of each Arizona month
-- (a dropoff may fall in the next month).
SELECT
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, MIN(t.t_pickuptime) AS first_pickup,
   MAX(t.t_dropofftime) AS last_dropoff
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((-114.8 31.3, -109.0 31.3, -109.0 37.0, -114.8 37.0, -114.8 31.3))'), 0.0)
GROUP BY pickup_month
ORDER BY pickup_month

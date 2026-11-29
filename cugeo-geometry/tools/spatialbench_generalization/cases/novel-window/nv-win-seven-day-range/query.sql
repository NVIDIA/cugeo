-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Daily pickups near Sedona beside the total of the trailing seven days
WITH daily AS (
  SELECT DATE_TRUNC('day', t.t_pickuptime) AS day, COUNT(*) AS pickups
  FROM trip t
  WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)
  GROUP BY DATE_TRUNC('day', t.t_pickuptime)
)
SELECT day, pickups,
       SUM(pickups) OVER (ORDER BY day RANGE BETWEEN INTERVAL '6 days' PRECEDING AND CURRENT ROW) AS week
FROM daily
ORDER BY day

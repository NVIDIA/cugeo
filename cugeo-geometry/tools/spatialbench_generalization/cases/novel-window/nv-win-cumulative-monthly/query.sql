-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Cumulative pickups near Sedona by month
WITH monthly AS (
  SELECT DATE_TRUNC('month', t.t_pickuptime) AS month, COUNT(*) AS pickups
  FROM trip t
  WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)
  GROUP BY DATE_TRUNC('month', t.t_pickuptime)
)
SELECT month, pickups, SUM(pickups) OVER (ORDER BY month) AS running
FROM monthly
ORDER BY month

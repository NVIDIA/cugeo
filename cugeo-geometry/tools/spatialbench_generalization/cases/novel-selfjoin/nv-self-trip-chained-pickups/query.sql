-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Trips that start exactly where a trip ended, by pickup year
SELECT EXTRACT(YEAR FROM a.t_pickuptime) AS pickup_year, COUNT(*) AS chained_trips
FROM trip a JOIN trip b
  ON ST_Intersects(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromWKB(b.t_dropoffloc))
GROUP BY EXTRACT(YEAR FROM a.t_pickuptime)
ORDER BY pickup_year

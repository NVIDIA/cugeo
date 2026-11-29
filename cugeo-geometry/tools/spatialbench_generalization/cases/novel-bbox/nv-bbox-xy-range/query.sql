-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Monthly pickups in a lon/lat window, via coordinate comparisons
SELECT DATE_TRUNC('month', t.t_pickuptime) AS month, COUNT(*) AS pickups
FROM trip t
WHERE ST_X(ST_GeomFromWKB(t.t_pickuploc)) > -114.8 AND ST_X(ST_GeomFromWKB(t.t_pickuploc)) < -109.0
  AND ST_Y(ST_GeomFromWKB(t.t_pickuploc)) > 31.3 AND ST_Y(ST_GeomFromWKB(t.t_pickuploc)) < 37.0
GROUP BY DATE_TRUNC('month', t.t_pickuptime)
ORDER BY month

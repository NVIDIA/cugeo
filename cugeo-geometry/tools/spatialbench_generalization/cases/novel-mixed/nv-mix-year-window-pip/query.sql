-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Monthly pickups in Maricopa County during 1995
SELECT DATE_TRUNC('month', t.t_pickuptime) AS month, COUNT(*) AS pickups
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
WHERE z.z_name = 'Maricopa County'
  AND t.t_pickuptime > TIMESTAMP '1995-01-01 00:00:00'
  AND t.t_pickuptime < TIMESTAMP '1996-01-01 00:00:00'
GROUP BY DATE_TRUNC('month', t.t_pickuptime)
ORDER BY month

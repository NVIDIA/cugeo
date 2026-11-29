-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Two busiest counties in each country
WITH counts AS (
  SELECT z.z_country, z.z_zonekey, COUNT(*) AS pickups
  FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
  WHERE z.z_subtype = 'county'
  GROUP BY z.z_country, z.z_zonekey
), ranked AS (
  SELECT z_country, z_zonekey, pickups,
         RANK() OVER (PARTITION BY z_country ORDER BY pickups DESC, z_zonekey ASC) AS rk
  FROM counts
)
SELECT z_country, z_zonekey, pickups, rk
FROM ranked
WHERE rk < 3
ORDER BY z_country, rk

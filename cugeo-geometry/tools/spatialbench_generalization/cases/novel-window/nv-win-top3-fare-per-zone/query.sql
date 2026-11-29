-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Three most expensive pickups in each Arizona county
WITH ranked AS (
  SELECT z.z_zonekey, t.t_tripkey, t.t_fare,
         ROW_NUMBER() OVER (PARTITION BY z.z_zonekey ORDER BY t.t_fare DESC, t.t_tripkey ASC) AS rn
  FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
  WHERE z.z_region = 'US-AZ' AND z.z_subtype = 'county'
)
SELECT z_zonekey, t_tripkey, t_fare, rn
FROM ranked
WHERE rn < 4
ORDER BY z_zonekey, rn

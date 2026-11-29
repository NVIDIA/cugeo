-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Busiest zone of each subtype
WITH counts AS (
  SELECT z.z_subtype, z.z_zonekey, COUNT(*) AS pickups
  FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
  GROUP BY z.z_subtype, z.z_zonekey
)
SELECT z_subtype, z_zonekey, pickups
FROM (SELECT counts.*, ROW_NUMBER() OVER (PARTITION BY z_subtype ORDER BY pickups DESC, z_zonekey ASC) AS rn FROM counts) r
WHERE rn = 1
ORDER BY z_subtype

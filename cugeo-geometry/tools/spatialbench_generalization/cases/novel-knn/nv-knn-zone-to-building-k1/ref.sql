-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- ST_KNN leaves which equidistant target fills the k-th place to the engine. cuGeo's nearest
-- search takes the smallest target row (backends/cuda/contracts/point-region-nearest.md),
-- and building rows are stored in b_buildingkey order, so the reference spells that choice out.
WITH d AS (
  SELECT z.z_zonekey, z.z_name, b.b_buildingkey,
         ST_Distance(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(b.b_boundary)) AS d
  FROM zone z CROSS JOIN building b
  WHERE z.z_region = 'US-AZ' AND z.z_subtype = 'county'
),
ranked AS (
  SELECT z_zonekey, z_name, b_buildingkey, d,
         ROW_NUMBER() OVER (PARTITION BY z_zonekey ORDER BY d ASC, b_buildingkey ASC) AS rn
  FROM d
)
SELECT z_zonekey, z_name, b_buildingkey, d
FROM ranked
WHERE rn = 1
ORDER BY z_zonekey

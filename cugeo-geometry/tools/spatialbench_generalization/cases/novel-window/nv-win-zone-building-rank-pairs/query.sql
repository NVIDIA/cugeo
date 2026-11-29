-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- The n-th zone and the n-th building by key, and the distance between them
WITH z AS (
  SELECT z_zonekey, z_boundary, ROW_NUMBER() OVER (ORDER BY z_zonekey) AS rn
  FROM zone
), b AS (
  SELECT b_buildingkey, b_boundary, ROW_NUMBER() OVER (ORDER BY b_buildingkey) AS rn
  FROM building
)
SELECT z.rn, z.z_zonekey, b.b_buildingkey,
       ST_Distance(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(b.b_boundary)) AS d
FROM z JOIN b ON z.rn = b.rn
ORDER BY z.rn

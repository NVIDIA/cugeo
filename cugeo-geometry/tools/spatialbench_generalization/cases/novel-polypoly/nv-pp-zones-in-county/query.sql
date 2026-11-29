-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Microhoods and macrohoods intersecting Coconino County
SELECT COUNT(*) AS intersecting_zones
FROM zone z
WHERE z.z_subtype <> 'county'
  AND ST_Intersects(ST_GeomFromWKB(z.z_boundary), (SELECT ST_GeomFromWKB(c.z_boundary) FROM zone c WHERE c.z_name = 'Coconino County' LIMIT 1))

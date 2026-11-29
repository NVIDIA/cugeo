-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Arizona county pairs within ~10 km of each other
SELECT a.z_name AS county_a, c.z_name AS county_b
FROM zone a JOIN zone c
  ON a.z_zonekey < c.z_zonekey
 AND ST_DWithin(ST_GeomFromWKB(a.z_boundary), ST_GeomFromWKB(c.z_boundary), 0.1)
WHERE a.z_region = 'US-AZ' AND c.z_region = 'US-AZ'
  AND a.z_subtype = 'county' AND c.z_subtype = 'county'
ORDER BY county_a, county_b

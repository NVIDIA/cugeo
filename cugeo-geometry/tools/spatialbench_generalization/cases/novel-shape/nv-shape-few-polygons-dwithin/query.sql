-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Pickups within ~1 km of each Arizona county
SELECT z.z_zonekey, z.z_name, COUNT(*) AS pickups
FROM trip t JOIN zone z ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary), 0.01)
WHERE z.z_region = 'US-AZ' AND z.z_subtype = 'county'
GROUP BY z.z_zonekey, z.z_name
ORDER BY pickups DESC, z.z_zonekey ASC

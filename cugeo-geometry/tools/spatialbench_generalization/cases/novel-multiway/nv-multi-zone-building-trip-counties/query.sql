-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Pickups within ~100 m of buildings located in any county (the Arizona chain has no pairs at SF1)
SELECT z.z_zonekey, COUNT(*) AS pickups_near_buildings
FROM zone z
JOIN building b ON ST_Intersects(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary))
JOIN trip t ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 0.001)
WHERE z.z_subtype = 'county'
GROUP BY z.z_zonekey
ORDER BY pickups_near_buildings DESC, z.z_zonekey ASC

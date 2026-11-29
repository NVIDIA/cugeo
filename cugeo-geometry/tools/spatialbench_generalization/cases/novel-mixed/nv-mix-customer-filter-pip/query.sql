-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Top zones for pickups by customers from EUROPE
SELECT z.z_zonekey, COUNT(*) AS pickups
FROM trip t
JOIN customer c ON t.t_custkey = c.c_custkey
JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
WHERE c.c_region = 'EUROPE'
GROUP BY z.z_zonekey
ORDER BY pickups DESC, z.z_zonekey ASC
LIMIT 20

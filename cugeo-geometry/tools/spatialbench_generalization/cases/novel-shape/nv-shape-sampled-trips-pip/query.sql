-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Sampled trip statistics per zone
SELECT z.z_zonekey, COUNT(t.t_tripkey) AS trips, AVG(t.t_fare) AS avg_fare
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
WHERE t.t_tripkey % 1000 = 0
GROUP BY z.z_zonekey
ORDER BY trips DESC, z.z_zonekey ASC
LIMIT 25

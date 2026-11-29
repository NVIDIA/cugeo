-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Zones with the most distinct customers picking up
SELECT z.z_zonekey, z.z_name, COUNT(DISTINCT t.t_custkey) AS customers
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_zonekey, z.z_name
ORDER BY customers DESC, z.z_zonekey ASC
LIMIT 20

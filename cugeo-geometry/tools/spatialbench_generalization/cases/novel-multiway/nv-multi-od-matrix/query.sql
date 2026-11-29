-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Busiest county-to-county flows
SELECT p.z_zonekey AS from_zone, d.z_zonekey AS to_zone, COUNT(*) AS trips
FROM trip t
JOIN zone p ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(p.z_boundary))
JOIN zone d ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(d.z_boundary))
WHERE p.z_subtype = 'county' AND d.z_subtype = 'county'
GROUP BY p.z_zonekey, d.z_zonekey
ORDER BY trips DESC, from_zone ASC, to_zone ASC
LIMIT 20

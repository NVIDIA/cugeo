-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Pickups per country, counted through county polygons
SELECT z.z_country, COUNT(*) AS pickups
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
WHERE z.z_subtype = 'county'
GROUP BY z.z_country
ORDER BY pickups DESC, z.z_country ASC
LIMIT 30

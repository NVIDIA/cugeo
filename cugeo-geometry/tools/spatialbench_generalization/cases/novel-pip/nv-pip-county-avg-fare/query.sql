-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Average fare and tip of trips picked up in each county
SELECT z.z_zonekey, z.z_name, AVG(t.t_fare) AS avg_fare, AVG(t.t_tip) AS avg_tip, COUNT(*) AS trips
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
WHERE z.z_subtype = 'county'
GROUP BY z.z_zonekey, z.z_name
ORDER BY trips DESC, z.z_zonekey ASC
LIMIT 25

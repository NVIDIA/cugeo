-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Coconino pickups by (customer region, driver region)
SELECT c.c_region, d.d_region, COUNT(*) AS pickups
FROM trip t
JOIN customer c ON t.t_custkey = c.c_custkey
JOIN driver d ON t.t_driverkey = d.d_driverkey
JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
WHERE z.z_name = 'Coconino County'
GROUP BY c.c_region, d.d_region
ORDER BY c.c_region, d.d_region

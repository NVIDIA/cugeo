-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Cross-county trips by driver region
SELECT d.d_region, COUNT(*) AS cross_trips
FROM trip t
JOIN driver d ON t.t_driverkey = d.d_driverkey
JOIN zone p ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(p.z_boundary))
JOIN zone q ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(q.z_boundary))
WHERE p.z_subtype = 'county' AND q.z_subtype = 'county' AND p.z_zonekey <> q.z_zonekey
GROUP BY d.d_region
ORDER BY d.d_region

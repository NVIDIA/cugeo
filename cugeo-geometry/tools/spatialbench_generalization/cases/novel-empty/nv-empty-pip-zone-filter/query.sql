-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Zone statistics for a region that does not exist
SELECT z.z_zonekey, AVG(t.t_distance) AS avg_distance, COUNT(t.t_tripkey) AS trips
FROM zone z LEFT JOIN trip t ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
WHERE z.z_region = 'XX-NONE'
GROUP BY z.z_zonekey
ORDER BY z.z_zonekey

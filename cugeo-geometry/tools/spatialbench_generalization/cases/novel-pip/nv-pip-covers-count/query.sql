-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Trip statistics per zone using the boundary-inclusive ST_Covers
SELECT z.z_zonekey, COUNT(t.t_tripkey) AS trips, AVG(t.t_distance) AS avg_distance
FROM zone z JOIN trip t ON ST_Covers(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(t.t_pickuploc))
GROUP BY z.z_zonekey
ORDER BY trips DESC, z.z_zonekey ASC
LIMIT 15

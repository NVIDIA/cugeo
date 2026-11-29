-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Top zones by pickups, written with ST_Contains
SELECT z.z_zonekey, COUNT(*) AS pickups
FROM zone z JOIN trip t ON ST_Contains(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(t.t_pickuploc))
GROUP BY z.z_zonekey
ORDER BY pickups DESC, z.z_zonekey ASC
LIMIT 10

-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Microhoods with more than 20 pickups
SELECT z.z_zonekey, COUNT(*) AS pickups
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
WHERE z.z_subtype = 'microhood'
GROUP BY z.z_zonekey
HAVING COUNT(*) > 20
ORDER BY z.z_zonekey

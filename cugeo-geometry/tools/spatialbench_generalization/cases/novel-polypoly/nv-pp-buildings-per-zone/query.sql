-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Zones touching the most buildings
SELECT z.z_zonekey, z.z_name, COUNT(*) AS buildings
FROM building b JOIN zone z ON ST_Intersects(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_zonekey, z.z_name
ORDER BY buildings DESC, z.z_zonekey ASC
LIMIT 20

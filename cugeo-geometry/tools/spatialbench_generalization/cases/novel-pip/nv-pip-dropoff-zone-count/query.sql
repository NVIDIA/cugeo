-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Busiest dropoff zones
SELECT z.z_zonekey, z.z_name, COUNT(*) AS dropoffs
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_zonekey, z.z_name
ORDER BY dropoffs DESC, z.z_zonekey ASC
LIMIT 50

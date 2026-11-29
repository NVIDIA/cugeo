-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Counties with the most trips that start and end inside them
SELECT z.z_zonekey, z.z_name, COUNT(*) AS intra_trips
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) AND ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(z.z_boundary))
WHERE z.z_subtype = 'county'
GROUP BY z.z_zonekey, z.z_name
ORDER BY intra_trips DESC, z.z_zonekey ASC
LIMIT 20

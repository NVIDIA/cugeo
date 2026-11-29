-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Average footprint area of buildings clipped to each county
SELECT z.z_zonekey, COUNT(*) AS buildings, AVG(ST_Area(ST_Intersection(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary)))) AS avg_clipped_area
FROM building b JOIN zone z ON ST_Intersects(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary))
WHERE z.z_subtype = 'county'
GROUP BY z.z_zonekey
ORDER BY buildings DESC, z.z_zonekey ASC
LIMIT 20

-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Largest building/zone overlaps
SELECT b.b_buildingkey, z.z_zonekey, ST_Area(ST_Intersection(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary))) AS overlap_area
FROM building b JOIN zone z ON ST_Intersects(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary))
ORDER BY overlap_area DESC, b.b_buildingkey ASC, z.z_zonekey ASC
LIMIT 50

-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare building.b_boundary Polygon|MultiPolygon
WITH p AS (SELECT z.z_zonekey AS k, b.b_buildingkey AS b, ST_GeomFromWKB(b.b_boundary) AS g,
ST_Buffer(ST_GeomFromWKB(z.z_boundary), 0.1) AS r FROM zone z JOIN building b ON z.z_zonekey = b.b_buildingkey)
SELECT k, b, ST_Intersects(g, r) FROM p WHERE ST_Contains(r, g);

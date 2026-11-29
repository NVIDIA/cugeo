-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare zone.z_boundary Polygon|MultiPolygon
-- declare building.b_boundary Point|LineString|Polygon|MultiPolygon
SELECT z.z_zonekey, COUNT(*) AS n FROM building bu JOIN zone z ON ST_Within(ST_GeomFromWKB(bu.b_boundary), ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 10;

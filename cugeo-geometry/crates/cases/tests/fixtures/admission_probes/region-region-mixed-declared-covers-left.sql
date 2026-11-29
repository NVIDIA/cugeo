-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare zone.z_boundary Point|LineString|Polygon|MultiPolygon
-- declare building.b_boundary Point|LineString|Polygon|MultiPolygon
SELECT z.z_zonekey, COUNT(bu.b_buildingkey) AS n FROM zone z LEFT JOIN building bu ON ST_Covers(ST_GeomFromWKB(bu.b_boundary), ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey ORDER BY z.z_zonekey;

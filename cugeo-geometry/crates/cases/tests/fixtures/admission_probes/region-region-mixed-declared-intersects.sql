-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare zone.z_boundary Point|LineString|Polygon|MultiPolygon
-- declare building.b_boundary Point|LineString|Polygon|MultiPolygon
SELECT bu.b_buildingkey, z.z_zonekey FROM building bu JOIN zone z ON ST_Intersects(ST_GeomFromWKB(bu.b_boundary), ST_GeomFromWKB(z.z_boundary)) ORDER BY bu.b_buildingkey, z.z_zonekey;

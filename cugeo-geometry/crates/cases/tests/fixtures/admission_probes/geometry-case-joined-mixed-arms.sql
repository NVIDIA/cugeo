-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare trip.t_pickuploc Point
-- declare zone.z_boundary Polygon|MultiPolygon
SELECT t.t_tripkey, z.z_zonekey, CASE WHEN t.t_fare > 10 THEN ST_GeomFromWKB(t.t_pickuploc) ELSE ST_GeomFromWKB(z.z_boundary) END AS g FROM trip t JOIN zone z ON ST_Contains(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(t.t_pickuploc)) ORDER BY t.t_tripkey, z.z_zonekey

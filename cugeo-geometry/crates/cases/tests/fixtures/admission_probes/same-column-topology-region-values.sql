-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare zone.z_boundary Polygon|MultiPolygon
SELECT z.z_zonekey, ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(z.z_boundary)) AS i, ST_CoveredBy(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(z.z_boundary)) AS cb, ST_Touches(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(z.z_boundary)) AS t FROM zone z ORDER BY z.z_zonekey;

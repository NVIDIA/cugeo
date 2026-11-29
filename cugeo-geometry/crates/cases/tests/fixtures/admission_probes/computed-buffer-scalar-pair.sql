-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare zone.z_boundary Polygon|MultiPolygon
SELECT z.z_zonekey, ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_Buffer(ST_GeomFromWKB(z.z_boundary), 0.1)),
ST_Contains(ST_Buffer(ST_GeomFromWKB(z.z_boundary), 0.1), ST_GeomFromWKB(z.z_boundary))
FROM zone z;

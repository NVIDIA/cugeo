-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare zone.z_boundary Polygon|MultiPolygon
SELECT z.z_zonekey FROM zone z WHERE ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_GeomFromText('POINT(-111.7 35.0)'));

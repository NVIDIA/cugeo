-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare zone.z_boundary Point|LineString|Polygon|MultiPolygon
-- declare building.b_boundary Point|LineString|Polygon|MultiPolygon
SELECT COUNT(*) AS n FROM zone z JOIN building bu ON ST_DWithin(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(bu.b_boundary), 0.01);

-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare trip.t_pickuploc Point
-- declare zone.z_boundary Polygon|MultiPolygon
SELECT t.t_tripkey, z.z_zonekey FROM trip t JOIN zone z
ON ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_Buffer(ST_GeomFromWKB(z.z_boundary), 0.1));

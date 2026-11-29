-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare trip.t_pickuploc Point
-- declare zone.z_boundary Polygon|MultiPolygon
SELECT DISTINCT ON (z.z_zonekey) z.z_zonekey, t.t_tripkey, t.t_fare
FROM trip t JOIN zone z
  ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
ORDER BY z.z_zonekey, t.t_fare DESC NULLS LAST

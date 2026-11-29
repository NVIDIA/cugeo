-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Largest zones and their centroids
SELECT z.z_zonekey, z.z_name, ST_Area(ST_GeomFromWKB(z.z_boundary)) AS area,
       ST_X(ST_Centroid(ST_GeomFromWKB(z.z_boundary))) AS cx, ST_Y(ST_Centroid(ST_GeomFromWKB(z.z_boundary))) AS cy
FROM zone z
ORDER BY area DESC, z.z_zonekey ASC
LIMIT 20

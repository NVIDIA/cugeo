-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Nearest building to each Arizona county
SELECT z.z_zonekey, z.z_name, b.b_buildingkey, ST_Distance(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(b.b_boundary)) AS d
FROM zone z JOIN building b ON ST_KNN(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(b.b_boundary), 1, FALSE)
WHERE z.z_region = 'US-AZ' AND z.z_subtype = 'county'
ORDER BY z.z_zonekey

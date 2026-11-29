-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Zones within ~55 km of Sedona, nearest first
SELECT z.z_zonekey, z.z_name, ST_Distance(ST_GeomFromWKB(z.z_boundary), ST_GeomFromText('POINT (-111.7610 34.8697)')) AS dist
FROM zone z
WHERE ST_DWithin(ST_GeomFromWKB(z.z_boundary), ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.5)
ORDER BY dist ASC, z.z_zonekey ASC
LIMIT 50

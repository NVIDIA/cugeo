-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Buildings in a western-US box and their mean footprint
SELECT COUNT(*) AS buildings, AVG(ST_Area(ST_GeomFromWKB(b.b_boundary))) AS avg_area
FROM building b
WHERE ST_Intersects(ST_GeomFromWKB(b.b_boundary), ST_GeomFromText('POLYGON((-125 30, -100 30, -100 50, -125 50, -125 30))'))

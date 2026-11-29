-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Area of a ~100 m buffer around the first 10 buildings
SELECT b.b_buildingkey, ST_Area(ST_Buffer(ST_GeomFromWKB(b.b_boundary), 0.001)) AS buffered_area
FROM building b
WHERE b.b_buildingkey < 11
ORDER BY b.b_buildingkey

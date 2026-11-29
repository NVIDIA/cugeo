-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Centroids of the first 10 buildings
SELECT b.b_buildingkey, ST_X(ST_Centroid(ST_GeomFromWKB(b.b_boundary))) AS cx, ST_Y(ST_Centroid(ST_GeomFromWKB(b.b_boundary))) AS cy
FROM building b
WHERE b.b_buildingkey < 11
ORDER BY b.b_buildingkey

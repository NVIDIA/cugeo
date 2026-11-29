-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Buildings whose footprint least fills its bounding box
SELECT b.b_buildingkey, ST_Area(ST_GeomFromWKB(b.b_boundary)) / ST_Area(ST_Envelope(ST_GeomFromWKB(b.b_boundary))) AS fill_ratio
FROM building b
ORDER BY fill_ratio ASC, b.b_buildingkey ASC
LIMIT 20

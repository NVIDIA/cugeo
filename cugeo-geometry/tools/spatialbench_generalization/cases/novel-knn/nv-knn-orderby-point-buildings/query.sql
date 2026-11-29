-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- 5 buildings closest to Sedona
SELECT b.b_buildingkey, b.b_name, ST_Distance(ST_GeomFromWKB(b.b_boundary), ST_GeomFromText('POINT (-111.7610 34.8697)')) AS d
FROM building b
ORDER BY d ASC, b.b_buildingkey ASC
LIMIT 5

-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Buildings farthest from any other building
WITH nn AS (
  SELECT a.b_buildingkey AS id, ST_Distance(ST_GeomFromWKB(a.b_boundary), ST_GeomFromWKB(c.b_boundary)) AS d
  FROM building a JOIN building c ON ST_KNN(ST_GeomFromWKB(a.b_boundary), ST_GeomFromWKB(c.b_boundary), 2, FALSE)
  WHERE a.b_buildingkey <> c.b_buildingkey
)
SELECT id, AVG(d) AS nearest_other
FROM nn
GROUP BY id
ORDER BY nearest_other DESC, id ASC
LIMIT 20

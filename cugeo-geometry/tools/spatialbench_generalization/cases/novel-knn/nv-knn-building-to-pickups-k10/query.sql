-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Buildings farthest from their 10 nearest pickups
WITH knn AS (
  SELECT b.b_buildingkey, ST_Distance(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(t.t_pickuploc)) AS d
  FROM building b JOIN trip t ON ST_KNN(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(t.t_pickuploc), 10, FALSE)
)
SELECT b_buildingkey, AVG(d) AS avg_d
FROM knn
GROUP BY b_buildingkey
ORDER BY avg_d DESC, b_buildingkey ASC
LIMIT 50

-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- KNN for trips that do not exist
WITH knn AS (
  SELECT t.t_tripkey, ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary)) AS d
  FROM trip t JOIN building b ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 5, FALSE)
  WHERE t.t_tripkey < 0
)
SELECT t_tripkey, AVG(d) AS avg_d
FROM knn
GROUP BY t_tripkey
ORDER BY avg_d DESC, t_tripkey ASC
LIMIT 100

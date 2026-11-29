-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Most isolated dropoffs by the mean distance to 3 nearest buildings
WITH knn AS (
  SELECT t.t_tripkey, ST_Distance(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(b.b_boundary)) AS d
  FROM trip t JOIN building b ON ST_KNN(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(b.b_boundary), 3, FALSE)
)
SELECT t_tripkey, AVG(d) AS avg_d
FROM knn
GROUP BY t_tripkey
ORDER BY avg_d DESC, t_tripkey ASC
LIMIT 20

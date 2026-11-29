-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Pickups near Sedona with the sparsest 50-building neighborhood
WITH near AS (
  SELECT t.t_tripkey, t.t_pickuploc FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)
), knn AS (
  SELECT n.t_tripkey, ST_Distance(ST_GeomFromWKB(n.t_pickuploc), ST_GeomFromWKB(b.b_boundary)) AS d
  FROM near n JOIN building b ON ST_KNN(ST_GeomFromWKB(n.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 50, FALSE)
)
SELECT t_tripkey, AVG(d) AS avg_d
FROM knn
GROUP BY t_tripkey
ORDER BY avg_d DESC, t_tripkey ASC
LIMIT 10

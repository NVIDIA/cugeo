-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Nearest building to each pickup near Sedona
WITH near AS (
  SELECT t.t_tripkey, t.t_pickuploc FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)
)
SELECT n.t_tripkey, b.b_buildingkey, ST_Distance(ST_GeomFromWKB(n.t_pickuploc), ST_GeomFromWKB(b.b_boundary)) AS d
FROM near n JOIN building b ON ST_KNN(ST_GeomFromWKB(n.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 1, FALSE)
ORDER BY d ASC, n.t_tripkey ASC
LIMIT 100

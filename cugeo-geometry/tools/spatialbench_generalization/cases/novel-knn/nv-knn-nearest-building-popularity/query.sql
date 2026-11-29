-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Buildings that are the nearest building for the most pickups
WITH nn AS (
  SELECT b.b_buildingkey
  FROM trip t JOIN building b ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 1, FALSE)
)
SELECT b_buildingkey, COUNT(*) AS pickups
FROM nn
GROUP BY b_buildingkey
ORDER BY pickups DESC, b_buildingkey ASC
LIMIT 20

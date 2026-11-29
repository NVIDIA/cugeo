-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Mean distance from a pickup to its nearest building
WITH nn AS (
  SELECT ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary)) AS d
  FROM trip t JOIN building b ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 1, FALSE)
)
SELECT COUNT(*) AS pickups, AVG(d) AS mean_nearest
FROM nn

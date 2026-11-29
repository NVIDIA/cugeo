-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH picked AS (
  SELECT t.t_tripkey AS key, t.t_custkey AS payload
  FROM trip t WHERE t.t_tripkey <= 3
), selector AS (
  SELECT CASE WHEN t.t_tripkey = 4 THEN 1 ELSE t.t_tripkey END AS key
  FROM trip t WHERE t.t_tripkey <= 4
), geometry_source AS (
  SELECT t.t_tripkey AS key, t.t_pickuploc AS geom
  FROM trip t WHERE t.t_tripkey <= 3 AND t.t_tripkey <> 2
)
SELECT p.key, p.payload,
       ST_Buffer(ST_GeomFromWKB(g.geom), 0.001, 'mitre_limit=garbage') AS buffered
FROM picked p JOIN selector s ON p.key = s.key
LEFT JOIN geometry_source g ON p.key = g.key

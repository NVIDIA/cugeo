-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH picked AS (
  SELECT b.b_buildingkey AS key, b.b_name AS payload
  FROM building b WHERE b.b_buildingkey <= 3
), selector AS (
  SELECT CASE WHEN b.b_buildingkey = 4 THEN 1 ELSE b.b_buildingkey END AS key
  FROM building b WHERE b.b_buildingkey <= 4
), geometry_source AS (
  SELECT b.b_buildingkey AS key, b.b_boundary AS geom
  FROM building b WHERE b.b_buildingkey <= 3 AND b.b_buildingkey <> 2
)
SELECT p.key, p.payload,
       UPPER(HEX(ST_AsWKB(ST_Buffer(ST_GeomFromWKB(g.geom), 0.001)))) AS buffered,
       UPPER(HEX(ST_AsWKB(ST_GeomFromWKB(g.geom)))) AS boundary
FROM picked p JOIN selector s ON p.key = s.key
LEFT JOIN geometry_source g ON p.key = g.key

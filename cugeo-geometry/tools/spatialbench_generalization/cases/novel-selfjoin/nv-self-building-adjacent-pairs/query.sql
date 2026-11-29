-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Buildings that touch or overlap a building with a larger key, each pair once:
-- touching pairs and overlapping pairs counted apart
SELECT ST_Touches(ST_GeomFromWKB(a.b_boundary), ST_GeomFromWKB(b.b_boundary)) AS touching,
       COUNT(*) AS pairs
FROM building a JOIN building b
  ON a.b_buildingkey < b.b_buildingkey
 AND ST_DWithin(ST_GeomFromWKB(a.b_boundary), ST_GeomFromWKB(b.b_boundary), 0.0)
GROUP BY ST_Touches(ST_GeomFromWKB(a.b_boundary), ST_GeomFromWKB(b.b_boundary))
ORDER BY touching
